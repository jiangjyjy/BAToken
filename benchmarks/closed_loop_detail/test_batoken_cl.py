# -*- coding: utf-8 -*-
"""
test_batoken_cl.py -- unit tests. Depends only on numpy; RDKit is not required.

  python -m pytest -q test_batoken_cl.py      or      python test_batoken_cl.py
"""
import os
import tempfile

import numpy as np

import batoken_cl as tc


# ---------------------------------------------------------------- toy residues
def place(a, b, c, bond, angle_deg, torsion_deg):
    """NeRF: place a fourth atom after a-b-c."""
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    th, ph = np.deg2rad(angle_deg), np.deg2rad(torsion_deg)
    d = np.array([-bond * np.cos(th), bond * np.sin(th) * np.cos(ph),
                  bond * np.sin(th) * np.sin(ph)])
    return c + d[0] * bc + d[1] * m + d[2] * n


NAMES = ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"]
BONDS = [("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"), ("CB", "CG"),
         ("CG", "CD1"), ("CG", "CD2"), ("CD1", "CE1"), ("CD2", "CE2"),
         ("CE1", "CZ"), ("CE2", "CZ")]
GROUP = [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8]


def phe(chi1, chi2):
    X = {"N": np.array([-0.52, 1.36, 0.0]), "CA": np.zeros(3),
         "C": np.array([1.52, 0.0, 0.0])}
    X["O"] = place(X["N"], X["CA"], X["C"], 1.23, 120.5, -40.0)
    X["CB"] = place(X["C"], X["N"], X["CA"], 1.53, 110.5, -122.5)
    X["CG"] = place(X["N"], X["CA"], X["CB"], 1.50, 113.8, chi1)
    X["CD1"] = place(X["CA"], X["CB"], X["CG"], 1.39, 120.0, chi2)
    X["CD2"] = place(X["CA"], X["CB"], X["CG"], 1.39, 120.0, chi2 + 180.0)
    X["CE1"] = place(X["CB"], X["CG"], X["CD1"], 1.39, 120.0, 180.0)
    X["CE2"] = place(X["CB"], X["CG"], X["CD2"], 1.39, 120.0, 180.0)
    X["CZ"] = place(X["CG"], X["CD1"], X["CE1"], 1.39, 120.0, 0.0)
    return np.array([X[n] for n in NAMES])


def rot(P, a, b, deg):
    k = (b - a) / np.linalg.norm(b - a)
    t = np.deg2rad(deg)
    v = P - a
    return a + v * np.cos(t) + np.cross(k, v) * np.sin(t) + np.outer(v @ k, k) * (1 - np.cos(t))


def make_structure(seed=0, n_res=6, flip_res=(), sigma=0.10):
    """n_res mutually unconnected phenylalanines. Target bond lengths and angles are measured on the ideal conformation."""
    rng = np.random.default_rng(seed)
    ideal = phe(-60.0, 90.0)
    ix = {n: i for i, n in enumerate(NAMES)}
    b0 = np.array([[ix[a], ix[b]] for a, b in BONDS])
    nb = {i: [] for i in range(len(NAMES))}
    for i, j in b0.tolist():
        nb[i].append(j); nb[j].append(i)
    a0 = np.array([[i, j, k] for j in nb for x, i in enumerate(sorted(nb[j]))
                   for k in sorted(nb[j])[x + 1:]])
    blen = np.linalg.norm(ideal[b0[:, 0]] - ideal[b0[:, 1]], axis=1)
    adeg = tc._angles_deg(ideal, a0)

    true, coarse, frames = [], [], []
    side = [ix[n] for n in NAMES[4:]]
    ring = [ix[n] for n in NAMES[6:]]
    for r in range(n_res):
        t = phe(rng.uniform(-180, 180), rng.uniform(0, 180)) + rng.normal(0, 0.01, (11, 3))
        t = t + np.array([20.0 * r, 0, 0])
        c = t.copy()
        c[:4] += rng.normal(0, 0.03, (4, 3))
        c[side] = rot(c[side], c[ix["CA"]], c[ix["CA"]] + rng.normal(size=3), rng.normal(0, 6))
        c[ring] = rot(c[ring], c[ix["CB"]], c[ix["CG"]],
                      rng.uniform(-5, 5) + (180.0 if r in flip_res else 0.0))
        e1 = c[ix["C"]] - c[ix["CA"]]; e1 /= np.linalg.norm(e1)
        v = c[ix["N"]] - c[ix["CA"]]
        e2 = v - (v @ e1) * e1; e2 /= np.linalg.norm(e2)
        frames.append(np.stack([e1, e2, np.cross(e1, e2)], axis=1))
        true.append(t); coarse.append(c)
    n = len(NAMES)
    S = tc.Structure(
        name="toy", coarse=np.concatenate(coarse), true=np.concatenate(true),
        res_id=np.repeat(np.arange(n_res), n), frame_R=np.array(frames),
        group=np.tile(GROUP, n_res), is_backbone=np.tile([True] * 4 + [False] * 7, n_res),
        bonds=np.concatenate([b0 + n * r for r in range(n_res)]),
        bond_len=np.tile(blen, n_res),
        angles=np.concatenate([a0 + n * r for r in range(n_res)]),
        angle_deg=np.tile(adeg, n_res),
        atom_name=np.tile(NAMES, n_res), res_name=np.array(["PHE"] * n * n_res),
        element=np.array([x[0] for x in NAMES] * n_res),
    )
    cb = rng.normal(0, sigma, (9, 64, 3))
    cb[:, 0] = 0.0
    cb[4:] *= np.array([1.5, 2.5, 4.0, 5.0, 6.0])[:, None, None]
    return S, cb


def sq_err(xyz, S):
    m = S.mobile_mask()
    return float(((xyz[m] - S.true[m]) ** 2).sum())


# ---------------------------------------------------------------- tests
def test_nearest_is_bruteforce_optimum():
    S, cb = make_structure(1)
    codes = tc.nearest_codes(S, cb)
    for a in range(S.n_atoms):
        d = ((tc.candidates(S, cb, a) - S.true[a]) ** 2).sum(1)
        assert codes[a] == int(d.argmin())
    raw = tc.decode_raw(S, cb, codes)
    assert np.allclose(raw[5], tc.candidates(S, cb, 5)[codes[5]])


def test_stage_restores_geometry_and_keeps_backbone():
    S, cb = make_structure(2)
    cfg = tc.StageConfig()
    codes = tc.nearest_codes(S, cb)
    raw = tc.decode_raw(S, cb, codes)
    out = tc.decode(S, cb, codes, None, cfg, stage=True)
    bb = S.is_backbone
    assert np.array_equal(out[bb], raw[bb]), "the backbone must be preserved exactly"
    before, after = tc.evaluate(raw, S), tc.evaluate(out, S)
    assert before["sc_bond_dev_max"] > 0.1
    assert after["sc_bond_dev_max"] < 0.02
    # Bond angles are enforced via 1–3 distance constraints whose windows are converted
    # using the target bond lengths. When all three atoms are mobile, the bond lengths
    # have already been pulled to their targets, so the angles should lie in the window.
    mob = S.mobile_mask()
    inner = mob[S.angles].all(1)
    dev = np.abs(tc._angles_deg(out, S.angles) - S.angle_deg)
    assert dev[inner].max() < cfg.angle_window_deg + 0.3
    # Angles that involve frozen backbone bonds (N–CA, CA–C) deviate by about 2° more:
    # the backbone bond lengths themselves carry errors.
    assert after["sc_angle_dev_max"] < cfg.angle_window_deg + 3.0
    assert after["chiral_mismatch"] == 0


def test_stage_is_noop_on_valid_geometry():
    S, cb = make_structure(3)
    S.true = None
    ideal = np.concatenate([phe(-60, 90) + [20.0 * r, 0, 0] for r in range(S.n_res)])
    units, _ = tc.build_units(S, tc.StageConfig())
    assert len(units) == S.n_res
    out = tc.apply_stage(ideal, units, tc.StageConfig())
    assert np.abs(out - ideal).max() < 1e-6


def test_closed_never_worse_than_nearest_plus_stage():
    for seed in range(4):
        S, cb = make_structure(10 + seed)
        cfg = tc.StageConfig()
        near = tc.encode(S, cb, cfg, "nearest")
        a = tc.decode(S, cb, near.codes, None, cfg, stage=True)
        # strict guarantee under the pure coordinate-error objective
        pure = tc.encode(S, cb, cfg, "closed", violation_weight=0.0)
        assert sq_err(pure.xyz, S) <= sq_err(a, S) + 1e-9
        assert pure.n_changed > 0
        # the default objective adds a penalty on the remaining violation; the coordinate error should still be clearly lower
        clo = tc.encode(S, cb, cfg, "closed")
        assert sq_err(clo.xyz, S) < 0.8 * sq_err(a, S)


def test_decode_reproduces_encoder_without_truth():
    S, cb = make_structure(4, flip_res=(1,))
    cfg = tc.StageConfig()
    enc = tc.encode(S, cb, cfg, "closed", allow_flip=True)
    blind = tc.Structure(**{**S.__dict__, "true": None})
    out = tc.decode(blind, cb, enc.codes, enc.flip, cfg, stage=True)
    assert np.abs(out - enc.xyz).max() < 1e-9
    # changing the experimental coordinates must not affect decoding
    S2 = tc.Structure(**{**S.__dict__, "true": S.true + 5.0})
    assert np.array_equal(tc.decode(S2, cb, enc.codes, enc.flip, cfg), out)


def test_flip_bit_detects_and_fixes_swapped_ring():
    S, cb = make_structure(5, flip_res=(0, 3))
    cfg = tc.StageConfig()
    plain = tc.encode(S, cb, cfg, "closed")
    flip = tc.encode(S, cb, cfg, "closed", allow_flip=True)
    assert flip.flip.tolist() == [True, False, False, True, False, False]
    assert sq_err(flip.xyz, S) < 0.5 * sq_err(plain.xyz, S)
    assert tc.diagnose(S, cb)["flip_suspects"] == 2
    S0, _ = make_structure(5)
    assert not tc.encode(S0, cb, cfg, "closed", allow_flip=True).flip.any()


def test_ring_para_constraint_is_built_and_holds():
    S, cb = make_structure(6)
    units, info = tc.build_units(S, tc.StageConfig())
    assert info["ring_para"] == 3 * S.n_res
    _, info_off = tc.build_units(S, tc.StageConfig(ring_para_tol=-1))
    assert info_off["ring_para"] == 0
    enc = tc.encode(S, cb, tc.StageConfig(), "closed")
    ix = {n: i for i, n in enumerate(NAMES)}
    d = np.linalg.norm(enc.xyz[ix["CD1"]] - enc.xyz[ix["CE2"]])
    assert abs(d - 2.78) < 0.12       # ideal para distance 2×1.39 Å


def test_mobile_mask_freezes_selected_atoms():
    S, cb = make_structure(7)
    mob = np.ones(S.n_atoms, dtype=bool)
    mob[10] = False                                   # freeze CZ of the first residue
    S.mobile = mob
    cfg = tc.StageConfig()
    codes = tc.nearest_codes(S, cb)
    raw = tc.decode_raw(S, cb, codes)
    out = tc.decode(S, cb, codes, None, cfg)
    assert np.array_equal(out[10], raw[10])
    assert not np.array_equal(out[9], raw[9])


def test_save_load_roundtrip_and_validation():
    S, cb = make_structure(8)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "toy.npz")
        tc.save_structure(p, coarse_xyz=S.coarse, true_xyz=S.true, res_id=S.res_id,
                          frame_R=S.frame_R, group=S.group, is_backbone=S.is_backbone,
                          bonds=S.bonds, bond_len=S.bond_len, angles=S.angles,
                          angle_deg=S.angle_deg, atom_name=S.atom_name,
                          res_name=S.res_name, element=S.element)
        L = tc.load_structure(p)
        assert L.name == "toy" and np.allclose(L.coarse, S.coarse)
        assert tc.load_structure(p, with_truth=False).true is None
        a = tc.encode(S, cb, tc.StageConfig(), "closed")
        b = tc.encode(L, cb, tc.StageConfig(), "closed")
        assert np.array_equal(a.codes, b.codes)
    bad = tc.Structure(**{**S.__dict__, "bond_len": S.bond_len * 10})
    try:
        tc.validate_structure(bad)
        raise AssertionError("expected a ValueError")
    except ValueError as e:
        assert "bond_len" in str(e)
    bad = tc.Structure(**{**S.__dict__, "frame_R": S.frame_R * 1.1})
    try:
        tc.validate_structure(bad)
        raise AssertionError("expected a ValueError")
    except ValueError as e:
        assert "frame_R" in str(e)


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print("passed", name)
    print(f"all {len(tests)} tests passed")
