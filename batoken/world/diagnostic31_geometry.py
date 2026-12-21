"""Measure recovery of a paired structural change in a common receptor frame.

All four inputs map (canonical residue id, heavy-atom name) to XYZ coordinates
in angstroms. The caller supplies the same residue mapping, evaluation region
and receptor scaffold for every method and stage. Incoming partner atoms have
their own residue ids. No chain assignment or atom permutation is inferred here.
"""

from __future__ import annotations

import numpy as np

from batoken.geometry.se3 import kabsch


def _xyz(state, keys):
    return np.asarray([state[key] for key in keys], dtype=float).reshape(-1, 3)


def _common_finite(keys, states):
    present = [key for key in keys if all(key in state for state in states)]
    keep = np.ones(len(present), dtype=bool)
    for state in states:
        keep &= np.isfinite(_xyz(state, present)).all(axis=1)
    return [key for key, valid in zip(present, keep) if valid]


def _can_fit(points):
    if len(points) < 3:
        return False
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    return singular[1] > max(1e-5, 1e-6 * singular[0])


def _stable_anchors(before, after, scaffold, cutoff):
    keys = [key for key in before if key[1] == "CA" and key[0] in scaffold]
    keys = _common_finite(keys, (before, after))
    n_raw = len(keys)
    while len(keys) >= 3:
        x, y = _xyz(after, keys), _xyz(before, keys)
        if not (_can_fit(x) and _can_fit(y)):
            break
        residual = np.linalg.norm(kabsch(x, y).apply(x) - y, axis=1)
        keep = residual <= cutoff
        if keep.all():
            return n_raw, keys
        keys = [key for key, valid in zip(keys, keep) if valid]
    return n_raw, []


def _rms(displacement):
    if not len(displacement):
        return None
    return float(np.sqrt(np.mean(np.sum(displacement ** 2, axis=1))))


def _fraction(count, total):
    return count / total if total else None


def score_geometry(before, after, candidate_before, candidate_after, *,
                   local_residues, scaffold_residues, partner_residues=(),
                   comparison_atoms=None, anchor_cutoff=2.0):
    """Score one candidate pair against the raw experimental endpoints.

    For a round trip, pass the independently decoded before and after states.
    For edits, pass the decoded initial state and the edited result. Each of
    raw after, candidate before, and candidate after is fitted independently
    onto the same raw before receptor C-alphas. Reference anchors moving by
    more than anchor_cutoff angstroms are iteratively removed using only the
    experimental pair. Candidate geometry cannot redefine the stable core.

    local_residues covers receptor positions. Partner placement is scored
    after receptor superposition, without fitting the partner. new_atom_rmsd
    refers to reference after-only local atoms; the original before may simply
    lack a resolved atom. comparison_atoms optionally fixes the atom set for
    vector metrics across stages. Coverage always uses the full eligible
    reference count. Undefined values are None (JSON null).
    """
    if not np.isfinite(anchor_cutoff) or anchor_cutoff <= 0:
        raise ValueError("anchor_cutoff must be positive and finite")
    partner = set(partner_residues)
    local = set(local_residues) - partner
    scaffold = set(scaffold_residues) - local - partner
    local_after = _common_finite((key for key in after if key[0] in local), (after,))
    local_before = _common_finite((key for key in before if key[0] in local), (before,))
    common = _common_finite(local_after, (before,))
    after_only = [key for key in local_after if key not in before]
    partner_after = _common_finite((key for key in after if key[0] in partner), (after,))
    eligible = common if comparison_atoms is None else [key for key in common if key in comparison_atoms]
    shared = _common_finite(eligible, (candidate_before, candidate_after))
    after_matches = _common_finite(local_after, (candidate_after,))
    before_matches = _common_finite(local_before, (candidate_before,))
    new_matches = _common_finite(after_only, (candidate_after,))
    partner_matches = _common_finite(partner_after, (candidate_after,))
    n_ref_ca, ref_keys = _stable_anchors(before, after, scaffold, anchor_cutoff)
    anchors = _common_finite(ref_keys, (candidate_before, candidate_after))
    result = {
        "status": "unmeasurable", "reason": None,
        "n_reference_anchor_ca": n_ref_ca, "n_stable_ca": len(ref_keys), "n_anchor_ca": len(anchors),
        "n_reference_common": len(common), "n_eligible": len(eligible), "n_shared": len(shared),
        "coverage": _fraction(len(shared), len(common)),
        "n_local_before": len(local_before), "n_matched_local_before": len(before_matches),
        "n_local_after": len(local_after), "n_matched_local_after": len(after_matches),
        "local_after_coverage": _fraction(len(after_matches), len(local_after)),
        "n_new_reference": len(after_only), "n_new_matched": len(new_matches),
        "new_atom_coverage": _fraction(len(new_matches), len(after_only)),
        "n_partner_reference": len(partner_after), "n_partner_matched": len(partner_matches),
        "partner_coverage": _fraction(len(partner_matches), len(partner_after)),
        "anchor_reference_rmsd": None, "anchor_candidate_before_rmsd": None,
        "anchor_candidate_after_rmsd": None, "local_before_rmsd": None, "local_after_rmsd": None,
        "new_atom_rmsd": None, "partner_receptor_aligned_rmsd": None,
        "true_move_rmsd": None, "pred_move_rmsd": None, "vector_rmse": None,
        "direction_cosine": None, "direction_reason": None,
    }
    if not ref_keys:
        result["reason"] = "insufficient_noncollinear_stable_reference_ca"
        return result
    if len(anchors) < 3:
        result["reason"] = "insufficient_common_anchor_ca"
        return result
    states = (before, after, candidate_before, candidate_after)
    am, bm, cm, dm = (_xyz(state, anchors) for state in states)
    if not all(_can_fit(points) for points in (am, bm, cm, dm)):
        result["reason"] = "degenerate_common_anchor_ca"
        return result
    t_ref, t_cb, t_ca = [kabsch(points, am) for points in (bm, cm, dm)]
    result["anchor_reference_rmsd"] = _rms(t_ref.apply(bm) - am)
    result["anchor_candidate_before_rmsd"] = _rms(t_cb.apply(cm) - am)
    result["anchor_candidate_after_rmsd"] = _rms(t_ca.apply(dm) - am)
    result["local_before_rmsd"] = _rms(
        t_cb.apply(_xyz(candidate_before, before_matches)) - _xyz(before, before_matches))
    for label, keys in (("local_after_rmsd", after_matches), ("new_atom_rmsd", new_matches),
                        ("partner_receptor_aligned_rmsd", partner_matches)):
        result[label] = _rms(t_ca.apply(_xyz(candidate_after, keys)) - t_ref.apply(_xyz(after, keys)))
    if not shared:
        result["reason"] = "no_shared_local_displacement_atoms"
        if after_matches or before_matches or partner_matches:
            result["status"] = "partial"
        return result
    observed = t_ref.apply(_xyz(after, shared)) - _xyz(before, shared)
    predicted = t_ca.apply(_xyz(candidate_after, shared)) - t_cb.apply(_xyz(candidate_before, shared))
    result.update(status="ok", true_move_rmsd=_rms(observed), pred_move_rmsd=_rms(predicted),
                  vector_rmse=_rms(predicted - observed))
    if result["true_move_rmsd"] <= 1e-6:
        result["direction_reason"] = "zero_reference_displacement"
    elif result["pred_move_rmsd"] <= 1e-6:
        result["direction_reason"] = "zero_candidate_displacement"
    else:
        cosine = np.vdot(observed, predicted) / (np.linalg.norm(observed) * np.linalg.norm(predicted))
        result["direction_cosine"] = float(np.clip(cosine, -1, 1))
    return result
