import json

import numpy as np
import pytest

from batoken.world.diagnostic31_geometry import score_geometry


def pair():
    before = {(i, "CA"): np.array(x, float) for i, x in enumerate(
        [(0, 0, 0), (5, 0, 0), (0, 5, 0), (0, 0, 5), (8, 8, 8)])}
    before[4, "CB"] = np.array([8., 8., 9.])
    after = dict(before)
    after[4, "CA"] = before[4, "CA"] + [1., 0., 0.]
    after[4, "CB"] = before[4, "CB"] + [0., 1., 0.]
    after[4, "OG"] = np.array([8., 9., 10.])
    after[99, "CA"] = np.array([20., 10., 0.])
    return before, after


def rigid(state):
    return {key: np.array([xyz[1], -xyz[0], xyz[2]]) + [10., -5., 18.] for key, xyz in state.items()}


def score(before, after, cb, ca, **opts):
    return score_geometry(before, after, cb, ca, local_residues={4}, scaffold_residues=range(4),
                          partner_residues={99}, **opts)


def test_rigid_frames_new_atoms_and_unfitted_partner():
    before, after = pair()
    candidate = dict(after)
    candidate[99, "CA"] = after[99, "CA"] + [3., 4., 0.]
    candidate[4, "OG"] = after[4, "OG"] + [0., 2., 0.]
    result = score(rigid(before), after, before, rigid(candidate))
    assert result["status"] == "ok"
    assert result["true_move_rmsd"] == pytest.approx(1.)
    assert result["direction_cosine"] == pytest.approx(1.)
    assert result["vector_rmse"] == pytest.approx(0., abs=1e-8)
    assert result["new_atom_rmsd"] == pytest.approx(2.)
    assert result["partner_receptor_aligned_rmsd"] == pytest.approx(5.)
    assert result["n_shared"] == 2 and result["n_new_reference"] == 1


def test_partial_coverage_and_undefined_direction():
    before, after = pair()
    candidate = dict(before)
    candidate.pop((4, "CB"))
    result = score(before, after, before, candidate)
    assert result["n_shared"] == 1
    assert result["coverage"] == 0.5
    assert result["vector_rmse"] == pytest.approx(1.)
    assert result["new_atom_rmsd"] is None and result["n_new_matched"] == 0
    assert result["direction_cosine"] is None
    assert result["direction_reason"] == "zero_candidate_displacement"
    json.dumps(result, allow_nan=False)


def test_no_after_scaffold_does_not_fallback_to_fitting_edited_atoms():
    before, after = pair()
    candidate = {(i, name): xyz for (i, name), xyz in after.items() if i >= 4 or i < 2}
    result = score(before, after, before, candidate)
    assert result["status"] == "unmeasurable"
    assert result["reason"] == "insufficient_common_anchor_ca"
    assert result["n_anchor_ca"] == 2 and result["vector_rmse"] is None
    for i in range(4):
        candidate[i, "CA"] = np.array([float(i), 0., 0.])
    assert score(before, after, before, candidate)["reason"] == "degenerate_common_anchor_ca"


def test_incomplete_input_and_frozen_vector_support():
    before, after = pair()
    candidate = dict(after)
    candidate[4, "CA"] = np.array([np.nan, 0., 0.])
    result = score(before, after, before, candidate)
    assert result["n_reference_common"] == 2 and result["n_shared"] == 1
    result = score(before, after, before, after, comparison_atoms={(4, "CB")})
    assert result["n_eligible"] == 1 and result["coverage"] == 0.5
    assert result["local_after_coverage"] == 1.
    json.dumps(result, allow_nan=False)
