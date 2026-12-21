"""Crystal-replicate reproducibility measures (batoken.world.replicates), on synthetic peptides."""

import copy

import numpy as np

import batoken.world.replicates as R
from batoken.geometry.se3 import frame_from_three_atoms
from batoken.geometry.so3 import rotvec_to_matrix
from batoken.world import evaluate as E


def _rigid(res, rv, t):
    out = copy.deepcopy(res)
    M = rotvec_to_matrix(np.asarray(rv, float))
    for r in out:
        for n in r.atoms:
            r.atoms[n] = M @ r.atoms[n] + np.asarray(t, float)
    return out


def _moved(res, i, v_local):
    """Residue i translated by v_local written in its own N-CA-C frame."""
    out = copy.deepcopy(res)
    a = out[i].atoms
    F = frame_from_three_atoms(a["N"], a["CA"], a["C"])
    for n in a:
        a[n] = a[n] + F.R @ np.asarray(v_local, float)
    return out


def _pair_vectors(a, b, site):
    A, B = R.Side([a], ["A"]), R.Side([b], ["A"])
    m = R.side_map(A, B)
    T = R.robust_superpose(A, B, m, site)
    return R.local_vectors(A, B, m, T)


def test_same_local_move_in_independent_crystals_is_reproducible(peptide):
    base = E.structure_residues(peptide)
    v = [0.8, 0.3, -0.4]
    a0 = base
    b0 = _rigid(_moved(base, 10, v), [0.3, 0.1, 0.0], [5, 0, 0])
    a1 = _rigid(base, [0.0, 0.7, 0.2], [-3, 2, 1])               # another crystal of the same state
    b1 = _rigid(_moved(a1, 10, v), [0.1, -0.2, 0.4], [1, 1, 1])
    b2 = _rigid(_moved(a1, 10, [-x for x in v]), [0.1, -0.2, 0.4], [1, 1, 1])
    v1, v2, v3 = _pair_vectors(a0, b0, {10}), _pair_vectors(a1, b1, {10}), _pair_vectors(a1, b2, {10})
    same, rev = R.compare(v1[10], v2[10]), R.compare(v1[10], v3[10])
    assert same["cos_atoms"] > 0.99 and same["cos_centroid"] > 0.99
    assert rev["cos_atoms"] < -0.99
    assert abs(same["rms1"] - np.linalg.norm(v)) < 1e-6
    assert R.rms(v1[20]) < 1e-6                                  # nothing else moved


def test_mutation_sites_and_classes(peptide):
    base = E.structure_residues(peptide)
    mut = copy.deepcopy(base)
    other = "TRP" if mut[15].comp != "TRP" else "ALA"
    mut[15].comp = other
    mut[0].comp = "TRP" if mut[0].comp != "TRP" else "ALA"     # an end difference is not a mutation
    A, B = R.Side([base], ["A"]), R.Side([mut], ["A"])
    assert R.mutation_sites(A, B) == {15}
    d = R.site_distances(A, np.array(list(base[15].atoms.values())))
    cls = [R.residue_class(i, x, {15}) for i, x in enumerate(d)]
    assert cls[15] == "site" and cls[16] == "near"
