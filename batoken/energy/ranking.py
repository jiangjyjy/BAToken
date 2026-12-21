"""Target-free candidate evaluation with explicit, comparable selection arms.

All comparisons are within one chemical identity/action/environment. MMFF is an
intramolecular potential; receptor/context terms are dimensionless repulsion.
Neither is a binding free energy, and no attractive binding term is implemented.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from numbers import Real
from typing import Any

import numpy as np

from .geometry import GeometryError, UnsupportedChemistryError, build_pose, validate_chemistry
from .potential import EnergyConfig, EnergyScorer


@dataclass(frozen=True)
class RankingConfig:
    baseline: str = "input_order"
    logp_length_exponent: float = 0.0
    logp_weight: float = 1.0
    energy_weight: float = 1.0
    repulsion_weight: float = 1.0
    energy_scale_kcal_mol: float = 10.0
    repulsion_scale: float = 1.0
    max_receptor_clashes: int = 0
    max_context_clashes: int = 0
    energy_tie_tolerance: float = 1e-8

    def __post_init__(self):
        if self.baseline not in {"input_order", "log_probability"}:
            raise ValueError("baseline must be input_order or log_probability")
        for key in ("logp_length_exponent", "logp_weight", "energy_weight", "repulsion_weight", "energy_tie_tolerance"):
            v = getattr(self, key)
            if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        for key in ("energy_scale_kcal_mol", "repulsion_scale"):
            v = getattr(self, key)
            if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"{key} must be finite and positive")
        for key in ("max_receptor_clashes", "max_context_clashes"):
            v = getattr(self, key)
            if type(v) is not int or v < 0:
                raise ValueError(f"{key} must be a nonnegative integer")


def _fields(obj: Any, allowed: set[str], required: set[str], label: str):
    if not isinstance(obj, dict):
        raise ValueError(f"{label} must be an object")
    if set(obj) - allowed:
        raise ValueError(f"{label}: unknown fields {sorted(set(obj) - allowed)}")
    if required - set(obj):
        raise ValueError(f"{label}: missing fields {sorted(required - set(obj))}")


def _xyz(value, label, n=None, allow_empty=False):
    try:
        x = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f"{label} must be finite Nx3 coordinates") from e
    if allow_empty and x.shape == (0,):
        x = x.reshape(0, 3)
    if x.ndim != 2 or x.shape[1] != 3 or (not allow_empty and not len(x)):
        raise ValueError(f"{label} must be Nx3 coordinates")
    if n is not None and len(x) != n:
        raise ValueError(f"{label}: atom count differs from expected {n}")
    if not np.isfinite(x).all():
        raise ValueError(f"{label}: nonfinite coordinates")
    return x


def _name(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _clash_count(record):
    # EnergyScorer returns a dedicated count and dimensionless penalty.
    return record["count"]


def _repulsion(record):
    return record["sum"]


def _displacement_stats(xyz, reference):
    """Stable RMS/max displacement; nonrepresentable distances remain unknown."""
    with np.errstate(over="ignore", invalid="ignore"):
        delta = np.asarray(xyz, dtype=float) - np.asarray(reference, dtype=float)
    if not np.isfinite(delta).all():
        return None, None
    scale = float(np.max(np.abs(delta)))
    if scale == 0:
        return 0.0, 0.0
    norms_squared = np.sum((delta / scale) ** 2, axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        rms = float(scale * np.sqrt(np.mean(norms_squared)))
        maximum = float(scale * np.sqrt(np.max(norms_squared)))
    return (rms if math.isfinite(rms) else None,
            maximum if math.isfinite(maximum) else None)


def select_candidates(candidates: list[dict], ranking: RankingConfig | None = None) -> dict:
    """Target-free selection, also usable with already computed score records.

    Tolerate tiny numerical noise between rigidly identical intramolecular
    potentials. Within the declared cost tolerance, preserve the baseline
    preference and input order; do not use target metrics as a tie breaker.
    """
    ranking = ranking or RankingConfig()
    def pick(pool, by_energy=False):
        if not pool:
            return None
        if by_energy:
            minimum = min(c["combined_cost"] for c in pool)
            pool = [c for c in pool if c["combined_cost"] <= minimum + ranking.energy_tie_tolerance]
        return min(pool, key=lambda c: (-c["baseline_value"], c["input_index"]))["candidate_id"]
    geometry_pool = [c for c in candidates if c["diagnostic_valid"]]
    energy_pool = [c for c in candidates if c["energy_eligible"]]
    return {"raw_baseline": pick(candidates), "geometry_baseline": pick(geometry_pool),
            "common_pool_baseline": pick(energy_pool), "energy_ranked": pick(energy_pool, True)}


def evaluate_problem(problem: dict, ranking: RankingConfig | None = None,
                     energy: EnergyConfig | None = None) -> dict:
    """Score and rank a case without accepting any target coordinates.

    Invalid candidates remain in the result. Malformed trusted inputs or schema
    mismatches are errors, rather than silently removing evaluation cases.
    """
    ranking = ranking or RankingConfig()
    energy = energy or EnergyConfig()
    required = {"schema", "key", "action", "chem", "receptor_xyz", "contexts",
                "replace_instance_id", "candidates"}
    _fields(problem, required | {"audit_cluster"}, required, "problem")
    if problem["schema"] != "energy15_candidates_v1":
        raise ValueError("unsupported candidate schema")
    key = _name(problem["key"], "key")
    cluster = problem.get("audit_cluster")
    if cluster is not None:
        _name(cluster, "audit_cluster")
    if problem["action"] not in {"bind_ligand", "ligand_sub"}:
        raise ValueError("first-stage energy diagnostics support only the two ligand actions")
    chem = problem["chem"]
    _fields(chem, {"id", "atom_names", "elements", "charges", "bonds", "ideal_coords",
                   "stereo", "source", "sha256"},
            {"id", "atom_names", "elements", "charges", "bonds", "ideal_coords"}, "chem")
    try:
        validate_chemistry(chem)
    except UnsupportedChemistryError:
        # Preserve scientific coverage failures; EnergyScorer records support.
        pass
    if chem.get("source") != "ccd_ideal":
        raise ValueError("chem.source must be ccd_ideal; bound target conformers are not inputs")
    receptor = _xyz(problem["receptor_xyz"], "receptor_xyz")
    if not isinstance(problem["contexts"], list):
        raise ValueError("contexts must be a list")
    contexts = {}
    for context in problem["contexts"]:
        _fields(context, {"instance_id", "xyz"}, {"instance_id", "xyz"}, "context")
        identity = _name(context["instance_id"], "instance_id")
        if identity in contexts:
            raise ValueError("duplicate context instance_id")
        contexts[identity] = _xyz(context["xyz"], "context.xyz")
    removal = problem["replace_instance_id"]
    if problem["action"] == "ligand_sub":
        if not isinstance(removal, str) or removal not in contexts:
            raise ValueError("ligand_sub needs an existing replace_instance_id")
    elif removal is not None:
        raise ValueError("bind_ligand must not remove a context")
    retained = sorted(set(contexts) - ({removal} if removal is not None else set()))
    environment = np.concatenate([contexts[i] for i in retained], axis=0) if retained else np.empty((0, 3))
    candidates = problem["candidates"]
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidates must be a nonempty list (failed generations use null ligand_xyz)")
    scorer = EnergyScorer(chem, energy)
    output = []
    seen = set()
    allowed = {"candidate_id", "ligand_xyz", "pose", "receptor_xyz", "retained_context_ids",
               "log_probability", "token_count", "source_error"}
    for index, candidate in enumerate(candidates):
        _fields(candidate, allowed, {"candidate_id", "retained_context_ids"}, "candidate")
        identity = _name(candidate["candidate_id"], "candidate_id")
        if identity in seen:
            raise ValueError("duplicate candidate_id in one problem")
        seen.add(identity)
        if ("ligand_xyz" in candidate) == ("pose" in candidate):
            raise ValueError("candidate requires exactly one of ligand_xyz or pose")
        lp = candidate.get("log_probability")
        if lp is not None and (isinstance(lp, bool) or not isinstance(lp, (int, float)) or
                               not math.isfinite(lp) or lp > 0):
            raise ValueError("log_probability must be a finite nonpositive number")
        length = candidate.get("token_count")
        if length is not None and (type(length) is not int or length <= 0):
            raise ValueError("token_count must be positive integer")
        if ranking.baseline == "log_probability" and (
            lp is None or (ranking.logp_length_exponent > 0 and length is None)
        ):
            raise ValueError("log_probability baseline requires logp (and length if normalized) for every candidate")
        baseline_value = float(lp / ((length or 1) ** ranking.logp_length_exponent)) if lp is not None else 0.0
        if ranking.baseline == "input_order":
            baseline_value = 0.0
        result = {"candidate_id": identity, "input_index": index, "baseline_value": baseline_value,
                  "representation": "constrained_pose" if "pose" in candidate else "cartesian",
                  "ligand_xyz": None, "score": None, "diagnostic_valid": False,
                  "candidate_receptor_rmsd_from_before_A": None,
                  "candidate_receptor_max_displacement_A": None,
                  "candidate_receptor_comparison_status": None,
                  "candidate_status": "input_invalid",
                  "energy_eligible": False, "combined_cost": None, "failure": None}
        try:
            if candidate.get("source_error"):
                raise ValueError(f"source failure: {str(candidate['source_error'])[:1000]}")
            ids = candidate["retained_context_ids"]
            if not isinstance(ids, list) or any(not isinstance(v, str) for v in ids) or sorted(ids) != retained:
                raise ValueError("retained_context_ids do not exactly match the action's required contexts")
            if "pose" in candidate:
                pose = candidate["pose"]
                _fields(pose, {"rotation", "translation", "torsions", "anchor_rotation", "anchor_origin"},
                        {"rotation", "translation"}, "pose")
                xyz = build_pose(chem, **pose)
            else:
                xyz = _xyz(candidate["ligand_xyz"], "ligand_xyz", len(chem["atom_names"]))
            local_receptor = _xyz(candidate.get("receptor_xyz", receptor), "candidate.receptor_xyz")
            if len(local_receptor) == len(receptor):
                rms, maximum = _displacement_stats(local_receptor, receptor)
                if rms is None or maximum is None:
                    raise ValueError("candidate receptor displacement exceeds numeric range")
                result["candidate_receptor_rmsd_from_before_A"] = rms
                result["candidate_receptor_max_displacement_A"] = maximum
                result["candidate_receptor_comparison_status"] = "same_count_index_order_only_not_atom_identity_verified"
            else:
                # Receptor identity/label edits can add/remove atoms.
                # This optional diagnostic must not reject a ligand scored in
                # the fixed before environment. No correspondence is invented.
                result["candidate_receptor_comparison_status"] = "atom_count_changed_not_comparable"
            result["ligand_xyz"] = xyz.tolist()
            # Isolate ligand-only diagnostics. An unconstrained receptor edit
            # must never improve ranking by moving the receptor out of the way.
            score = scorer.score(xyz, receptor, environment)
            result["score"] = score
            result["candidate_status"] = score["status"]
            valid = score["geometry_valid"] is True
            if valid:
                valid = (_clash_count(score["receptor_repulsion"]) <= ranking.max_receptor_clashes and
                         _clash_count(score["context_repulsion"]) <= ranking.max_context_clashes)
            result["diagnostic_valid"] = bool(valid)
            result["energy_eligible"] = bool(valid and score["status"] == "ok" and
                                               score["delta_from_ideal_kcal_mol"] is not None)
            if result["energy_eligible"]:
                cost = (-ranking.logp_weight * baseline_value +
                        ranking.energy_weight * score["delta_from_ideal_kcal_mol"] / ranking.energy_scale_kcal_mol +
                        ranking.repulsion_weight * (_repulsion(score["receptor_repulsion"]) +
                                                   _repulsion(score["context_repulsion"])) / ranking.repulsion_scale)
                if not math.isfinite(cost):
                    raise ValueError("nonfinite combined cost")
                result["combined_cost"] = cost
        except UnsupportedChemistryError as error:
            result["candidate_status"] = "unsupported"
            result["failure"] = str(error)
        except (ValueError, GeometryError) as error:
            result["candidate_status"] = "input_invalid"
            result["failure"] = str(error)
        output.append(result)

    return {"schema": "energy15_ranked_v1", "key": key, "action": problem["action"],
            "audit_cluster": problem.get("audit_cluster"),
            "atom_names": list(chem["atom_names"]), "candidate_count": len(output),
            "ranking_config": asdict(ranking), "energy_config": asdict(energy),
            "receptor_policy": "fixed_before_receptor_ligand_only",
            "selections": select_candidates(output, ranking),
            "candidates": output,
            "limitations": ["diagnostic_valid is a limited geometry screen, not full physical validity",
                            "fixed before receptor: generated receptor edits are recorded but not scored; not a full-complex evaluation",
                            "MMFF intramolecular energy plus repulsion; no binding attraction, solvent or free energy",
                            "energy-only selection cannot create a good pose absent from the candidate pool",
                            "weights/scales are diagnostic defaults and need development-only calibration"]}


def evaluate_target(ranked: dict, target: dict, rmsd_threshold: float = 2.0) -> dict:
    """Post-ranking metrics in the input receptor frame; never fit the ligand.

    The target must already share the before receptor gauge. Atom names are
    matched exactly; no symmetry correction or target-guided pose adjustment.
    """
    _fields(target, {"key", "atom_names", "xyz"}, {"key", "atom_names", "xyz"}, "target")
    if target["key"] != ranked["key"]:
        raise ValueError("target key mismatch")
    names = target["atom_names"]
    if not isinstance(names, list) or any(not isinstance(x, str) for x in names) or len(set(names)) != len(names):
        raise ValueError("target atom names must be unique strings")
    if set(names) != set(ranked["atom_names"]):
        raise ValueError("target atom mapping differs")
    xyz = _xyz(target["xyz"], "target.xyz", len(names))
    lookup = {name: i for i, name in enumerate(names)}
    xyz = xyz[[lookup[name] for name in ranked["atom_names"]]]
    if not math.isfinite(rmsd_threshold) or rmsd_threshold <= 0:
        raise ValueError("rmsd_threshold must be finite and positive")
    metrics = {}
    for candidate in ranked["candidates"]:
        coords = candidate["ligand_xyz"]
        rmsd = _displacement_stats(coords, xyz)[0] if coords is not None else None
        metrics[candidate["candidate_id"]] = {
            "rmsd_A": rmsd,
            "metric_failure": "missing or numerically nonrepresentable candidate coordinates" if rmsd is None else None,
            "diagnostic_success": bool(candidate["diagnostic_valid"] and rmsd is not None and rmsd <= rmsd_threshold)}
    selections = {}
    for arm, identity in ranked["selections"].items():
        selections[arm] = {"candidate_id": identity, **(metrics[identity] if identity is not None else
                             {"rmsd_A": None, "diagnostic_success": False})}
    values = [v["rmsd_A"] for v in metrics.values() if v["rmsd_A"] is not None]
    eligible = [metrics[c["candidate_id"]]["rmsd_A"] for c in ranked["candidates"]
                if c["energy_eligible"] and metrics[c["candidate_id"]]["rmsd_A"] is not None]
    return {"key": ranked["key"], "rmsd_threshold_A": rmsd_threshold,
            "selections": selections, "candidate_metrics": metrics,
            "oracle_best_rmsd_A": min(values) if values else None,
            "oracle_common_pool_best_rmsd_A": min(eligible) if eligible else None,
            "oracle_any_diagnostic_success": any(v["diagnostic_success"] for v in metrics.values()),
            "metric_scope": "before receptor frame; exact atom names; no ligand fitting or symmetry correction; oracle is diagnostic only"}
