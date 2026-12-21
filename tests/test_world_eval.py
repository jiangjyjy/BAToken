"""World-model evaluation: residue correspondence from decoded codes, token ownership, metrics."""

import numpy as np

from batoken.code.tokens import Action
from batoken.world import evaluate as E
from batoken.world.model import build_sequence


def _decoded(codec, structure):
    code = codec.encode(structure, epsilon=1.0).code
    return code, E.decoded_residues(codec, code)


def test_chain_order_recovered_from_geometry(codec, peptide):
    """The min_depth tree scrambles residue order; peptide links put the chain back together."""
    code, res = _decoded(codec, peptide)
    segs = E.segments(res, E.peptide_links(res))
    assert len(segs) == 1 and len(segs[0]) == len(res) == 40
    ref = E.structure_residues(peptide)
    assert "".join(res[i].one for i in segs[0]) == "".join(r.one for r in ref)


def test_match_and_floor_metrics(codec, peptide):
    code, res = _decoded(codec, peptide)
    ref = E.structure_residues(peptide)
    maps = E.match_residues(res, E.segments(res, E.peptide_links(res)), ref, E.chains_of(ref))
    m = E.best_map(res, maps, ref)
    assert len(m) == 40 and all(res[i].one == ref[j].one for i, j in m.items())
    P, Q, _ = E._pairs(res, ref, m)
    from batoken.geometry.se3 import kabsch
    assert E._rms(kabsch(P, Q).apply(P), Q) < 1.0              # certified at epsilon = 1 A
    Pc, Qc, _ = E._pairs(res, ref, m, names=("CA",))
    assert E.tm_score(Pc, Qc, 40) > 0.95


def test_token_owners_cover_the_body(codec, complex_ab):
    code = codec.encode(complex_ab, epsilon=1.0).code
    tile, rec = E.token_owners(codec.vocab, code)
    body = codec.vocab.serialize(code)[1:]
    assert len(tile) == len(body)
    assert tile.max() == code.n_tiles - 1 and (rec >= 0).sum() > 0
    for t, owner in zip(body, tile):                         # every <tile:..> token belongs to a tile
        if codec.vocab.lookup(t)[0] == "tile":
            assert owner >= 0


def test_split_example_roundtrip(codec, peptide):
    s = codec.encode(peptide, epsilon=1.0).code
    D = codec.dictionary
    old = D[s.entities[0].tiles[5].template]
    tgt = next(i for i, t in enumerate(D.templates) if t.kind == old.kind and t.component != old.component)
    a = Action("mutate", 0, 5, tgt)
    seq, start = build_sequence(codec, s, a, s)
    s2, acts, sp = E.split_example(codec.vocab, seq, start)
    assert codec.vocab.serialize(s2) == codec.vocab.serialize(s)
    assert len(acts) == 1 and (acts[0].entity, acts[0].tile, acts[0].template) == (0, 5, tgt)
    assert codec.vocab.serialize(sp) == codec.vocab.serialize(s)


def test_cluster_bootstrap_interval_contains_mean():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("t5", Path(__file__).resolve().parents[1] / "benchmarks" / "core" / "eval_table5.py")
    t5 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t5)
    rng = np.random.default_rng(0)
    x = rng.normal(1.0, 1.0, 200)
    m, lo, hi = t5.cluster_boot(x, [i // 4 for i in range(200)], n=2000)
    assert lo < m < hi and abs(m - x.mean()) < 1e-12
    d = t5.paired(x, x + 0.5, [i // 4 for i in range(200)])
    assert abs(d["diff"] + 0.5) < 1e-9 and d["p_not_lower"] < 0.01
