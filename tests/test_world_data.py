"""World-model data helpers: shards, sampling weights, token-budget batching."""

import importlib.util
from pathlib import Path

import numpy as np

from batoken.world.dataset import Example, ShardWriter, WeightConfig, quality_weight, read_shards, sampling_weights

ROOT = Path(__file__).resolve().parents[1]


def _train_module():
    spec = importlib.util.spec_from_file_location("train_wm", ROOT / "benchmarks" / "core" / "train_world_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shard_roundtrip(tmp_path):
    w = ShardWriter(tmp_path, "train", shard_size=3)
    exs = [Example(np.arange(5 + i, dtype=np.int32), 2 + i, {"action": "mutate", "i": i}) for i in range(7)]
    for e in exs:
        w.add(e)
    w.flush()
    got = list(read_shards(tmp_path, "train"))
    assert len(got) == 7 and len(list(tmp_path.glob("train_*.npz"))) == 3
    for e, (t, s, m) in zip(exs, got):
        assert np.array_equal(t, e.tokens) and s == e.target_start and m == e.meta


def test_quality_weight_levels():
    cfg = WeightConfig()
    assert quality_weight({"far_dev": 0.2, "same_space_group": True}, cfg) == 1.0
    assert quality_weight({"far_dev": 0.2, "same_space_group": False}, cfg) == cfg.mid
    assert quality_weight({"far_dev": 0.9, "same_space_group": True}, cfg) == cfg.mid
    assert quality_weight({"far_dev": 0.9}, cfg) == cfg.low
    # protonation pairs have no action site: the global C-alpha RMSD is the background
    assert quality_weight({"far_dev": None, "ca_rmsd": 0.1, "same_space_group": True}, cfg) == 1.0


def test_sampling_weights_action_mixture_and_family():
    metas = [{"action": "a", "families": ["f1"]}] * 90 + [{"action": "a", "families": ["f2"]}] * 10 + \
            [{"action": "b", "families": ["f3"]}] * 25
    w = sampling_weights(metas, WeightConfig(action_temperature=0.5, mid=1.0, low=1.0))
    assert np.isclose(w.sum(), 1.0)
    pa, pb = w[:100].sum(), w[100:].sum()
    assert np.isclose(pa / pb, (100 / 25) ** 0.5)               # n_a ** 0.5
    # inside action a, family weight ~ 1/sqrt(count): f1 total / f2 total = sqrt(90)/sqrt(10)
    assert np.isclose(w[:90].sum() / w[90:100].sum(), np.sqrt(90) / np.sqrt(10))
    u = sampling_weights(metas, WeightConfig(action_temperature=0.0, mid=1.0, low=1.0))
    assert np.isclose(u[:100].sum(), 0.5)


def test_make_batches_respects_budget():
    mod = _train_module()
    rng = np.random.default_rng(0)
    lengths = rng.integers(50, 3000, 500)
    batches = mod.make_batches(lengths, np.arange(500), 8192, rng, bucket=128)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(500))
    for b in batches:
        assert len(b) == 1 or max(lengths[i] for i in b) * len(b) <= 8192


def test_backbone_fraction_flags_ca_trace():
    from batoken.structure import Structure
    from batoken.world.dataset import MIN_BACKBONE, backbone_fraction
    n = 5
    ca = Structure(np.zeros((n, 3)), np.array(["C"] * n), np.array(["CA"] * n), np.array(["ALA"] * n),
                   np.arange(1, n + 1), np.array(["A"] * n))
    assert backbone_fraction(ca) == 0.0 < MIN_BACKBONE
    names = ["N", "CA", "C", "O", "CB"] * n
    full = Structure(np.zeros((5 * n, 3)), np.array([x[0] for x in names]), np.array(names), np.array(["ALA"] * 5 * n),
                     np.repeat(np.arange(1, n + 1), 5), np.array(["A"] * 5 * n))
    assert backbone_fraction(full) == 1.0


def _pool(dictionary):
    from batoken.code import CodecConfig
    from batoken.world.dataset import CodecPool
    return CodecPool(dictionary, CodecConfig(trans_half_extent=32.0))


def test_anchored_tree_reproduces_reference_order(dictionary, peptide):
    """Same structure on both sides: the anchored s' serializes exactly like s."""
    import copy
    from batoken.world.dataset import encode_pair, order_agreement
    ch = str(peptide.chain_ids[0])
    ra, rb, anchor = encode_pair(_pool(dictionary), peptide, copy.deepcopy(peptide), 1.0, [(ch, ch)])
    assert anchor and order_agreement(rb, anchor) == 1.0
    assert ra.tokens == rb.tokens


def test_anchored_tree_keeps_order_under_perturbation(dictionary, peptide):
    """Coordinate noise and a truncated end: s' keeps most of the order of s, still certified.

    The anchored tree is a BFS over the 4.5 A contact graph of s'; noise that adds or removes a
    contact can legitimately reorder a few tiles (verified in smoke regression). The bound checks
    that the order is mostly kept, not exactly; the unperturbed case is tested to be exact above."""
    import copy
    from batoken.world.dataset import encode_pair, order_agreement
    rng = np.random.default_rng(1)
    b = copy.deepcopy(peptide)
    b.coords = b.coords + rng.normal(0, 0.15, b.coords.shape)
    keep = np.nonzero(b.res_ids <= b.res_ids.max() - 3)[0]
    b = b.subset(keep)
    ch = str(peptide.chain_ids[0])
    ra, rb, anchor = encode_pair(_pool(dictionary), peptide, b, 1.0, [(ch, ch)])
    assert order_agreement(rb, anchor) >= 0.8
    assert rb.certificate.rmsd_bound <= 1.0 + 1e-9 and ra.certificate.k == rb.certificate.k


def test_plain_encoding_unchanged_without_anchor(dictionary, peptide):
    """No anchor: the codec behaves exactly as before (graph-centre min_depth tree)."""
    from batoken.code import Codec, CodecConfig
    c = Codec(dictionary, CodecConfig(trans_half_extent=32.0))
    assert c.encode(peptide, epsilon=1.0).tokens == c.encode(peptide, epsilon=1.0, anchor={}).tokens
