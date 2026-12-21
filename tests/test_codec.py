import numpy as np
import pytest

from batoken.code import Codec, CodecConfig, GrammarError, UncertifiableError
from batoken.geometry import rmsd
from batoken.synthetic import random_rigid_motion
from batoken.validity import structural_validity

TOLERANCES = [2.0, 1.0, 0.5, 0.25, 0.1]


@pytest.mark.parametrize("tree", ["fenwick", "chain", "min_depth"])
def test_certificate_is_never_violated(dictionary, peptide, tree):
    """Falsifiable prediction of Theorem 3.3 (Sec. 4.3): realized error <= certified bound."""
    codec = Codec(dictionary, CodecConfig(tree=tree, trans_half_extent=32.0))
    for eps in TOLERANCES:
        res = codec.encode(peptide, epsilon=eps)
        dec = codec.decode(res.tokens)
        err = np.linalg.norm(dec.coords - res.target_coords, axis=1)
        assert np.all(err <= res.bound_terms.bounds(res.certificate.k) + 1e-9)
        assert rmsd(dec.coords, res.target_coords) <= res.certificate.rmsd_bound + 1e-9 <= eps + 1e-9
        # corrected Eq. (2') is a valid, looser closed form of the per-atom bound
        assert res.certificate.rmsd_bound <= res.certificate.closed_form_bound + 1e-9
        assert res.certificate.met


def test_more_levels_cost_more_tokens_and_less_error(codec, peptide):
    prev_tokens, prev_err = 0, np.inf
    for k in [2, 5, 8, 11]:
        res = codec.encode(peptide, k=k)
        err = rmsd(codec.decode(res.tokens).coords, res.target_coords)
        assert res.certificate.n_tokens > prev_tokens and err < prev_err
        prev_tokens, prev_err = res.certificate.n_tokens, err


def test_decoded_structures_are_valid(codec, dictionary, peptide):
    res = codec.encode(peptide, epsilon=0.5)
    assert structural_validity(codec.decode(res.tokens), dictionary).valid


def test_code_is_invariant_to_global_pose(codec, peptide):
    moved = random_rigid_motion(peptide, np.random.default_rng(5))
    assert codec.encode(peptide, k=6).tokens == codec.encode(moved, k=6).tokens


def test_uncertifiable_when_residual_exceeds_tolerance(dictionary, peptide):
    noisy = peptide.subset(np.arange(peptide.n_atoms))
    noisy.coords = noisy.coords + np.random.default_rng(0).normal(scale=0.3, size=noisy.coords.shape)
    with pytest.raises(UncertifiableError):
        Codec(dictionary, CodecConfig(trans_half_extent=32.0)).encode(noisy, epsilon=0.1)


def test_complex_is_compositional(codec, dictionary, complex_ab):
    res = codec.encode(complex_ab, epsilon=0.5)
    code = res.code
    assert len(code.entities) == 3
    kinds = {(r.ent_a, r.ent_b): r.kind for r in code.records}
    assert kinds[(0, 1)] == "int"                     # contacting chains get interface tokens
    assert any(r.ent_b == 2 and r.kind == "link" for r in code.records)   # distant chain is linked
    dec = codec.decode(res.tokens)
    assert rmsd(dec.coords, res.target_coords) <= res.certificate.rmsd_bound <= 0.5
    # s(A:B) = s(A) + s(B) + s_int: each entity block serializes independently
    v = codec.vocab
    body = res.tokens[3:-1]
    blocks = sum((v.serialize_entity(e) for e in code.entities), [])
    assert body[: len(blocks)] == blocks


def test_grammar_rejects_and_masks(codec, peptide):
    v = codec.vocab
    tokens = codec.encode(peptide, k=3).tokens
    assert v.parse(tokens).n_tiles == 40
    bad = list(tokens)
    bad[3] = v.id("eos")                              # entity begin replaced by <eos>
    with pytest.raises(GrammarError):
        v.parse(bad)
    assert v.bits(tokens) > 0


@pytest.fixture
def fenwick_codec(dictionary):
    return Codec(dictionary, CodecConfig(trans_half_extent=32.0, tree="fenwick"))


def _tile_part(codec, code):
    """Identity and tree structure of each tile: what must not depend on coordinates."""
    return [(tc.template, tc.parent) for e in code.entities for tc in e.tiles]


def test_serialization_is_stable_under_coordinate_noise(fenwick_codec, peptide):
    """Fenwick option: the same chemistry always serializes to the same tile order and tree."""
    noisy = peptide.subset(np.arange(peptide.n_atoms))
    noisy.coords = noisy.coords + np.random.default_rng(1).normal(0, 0.3, noisy.coords.shape)
    a, b = fenwick_codec.encode(peptide, k=5), fenwick_codec.encode(noisy, k=5)
    assert _tile_part(fenwick_codec, a.code) == _tile_part(fenwick_codec, b.code)
    v = fenwick_codec.vocab
    tiles_a = [t for t in a.tokens if v.lookup(t)[0] == "tile"]
    tiles_b = [t for t in b.tokens if v.lookup(t)[0] == "tile"]
    assert tiles_a == tiles_b and not any(v.lookup(t)[0] == "ptr" for t in a.tokens)


def test_fenwick_parents_do_not_depend_on_chain_length(fenwick_codec, peptide):
    """Appending residues leaves the code of the existing prefix unchanged (prefix stability)."""
    short = peptide.subset(np.nonzero(peptide.res_ids <= 20)[0])
    a, b = fenwick_codec.encode(short, k=5), fenwick_codec.encode(peptide, k=5)
    ta, tb = a.code.entities[0].tiles, b.code.entities[0].tiles
    assert [(t.template, t.parent, t.rot, t.trans, t.far) for t in ta] == \
           [(t.template, t.parent, t.rot, t.trans, t.far) for t in tb[:len(ta)]]


def test_fenwick_depth_is_logarithmic(dictionary):
    from batoken.code.tree import implied_tree
    for n in (1, 2, 7, 64, 391, 1000):
        tree = implied_tree(["residue"] * n, "fenwick")
        assert tree.max_depth() == max(bin(i).count("1") for i in range(n)) <= np.log2(max(n, 2))
        assert all(tree.parent[i] < i for i in range(1, n))
    na = implied_tree(["sugar_phosphate", "base"] * 5, "fenwick")
    assert all(na.parent[2 * i + 1] == 2 * i for i in range(5))     # each base hangs on its own sugar


def test_far_translations_match_near_precision(fenwick_codec, dictionary):
    """A far-coded edge carries extra residual levels, so the certificate still holds."""
    from batoken.synthetic import build_peptide
    extended = build_peptide(dictionary, ["ALA"] * 70, phi=np.radians(np.full(70, -150.0)),
                             psi=np.radians(np.full(70, 150.0)))
    res = fenwick_codec.encode(extended, epsilon=0.5)
    fars = [tc for tc in res.code.entities[0].tiles if tc.far]
    assert fars and all(len(tc.trans[1]) == res.certificate.k + fenwick_codec.config.far_extra_levels for tc in fars)
    dec = fenwick_codec.decode(res.tokens)
    err = np.linalg.norm(dec.coords - res.target_coords, axis=1)
    assert np.all(err <= res.bound_terms.bounds(res.certificate.k) + 1e-9)


def test_closed_form_levels_meet_tolerance():
    from batoken.code.certificate import closed_form_bound, closed_form_levels
    args = dict(depth=9, rho=6.0, max_edge=40.0, delta0=4.0, theta0=0.68)
    assert closed_form_levels(residual_rms=0.2, epsilon=0.15, **args) is None      # below the intra-tile floor
    for eps in (2.0, 1.0, 0.5, 0.25):
        k = closed_form_levels(residual_rms=0.1, epsilon=eps, **args)
        assert closed_form_bound(residual_rms=0.1, k=k, **args) <= eps
        assert k == 0 or closed_form_bound(residual_rms=0.1, k=k - 1, **args) > eps
