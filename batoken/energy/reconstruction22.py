"""Shared original-topology audit for coordinate reconstructions.

Raw coordinates establish atom identities/topology and reconstruction RMSD only.
Every scored candidate supplies its own observed atom positions. The sole
permitted missing heavy atom is sequence-proven terminal OXT, constructed from
that candidate's C/O/CA; this is counted separately from decoder coverage.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass
import hashlib
import random

import numpy as np

from .raw_reference import RawReferenceEnergyPreparer, TERMS, json_hash
from .preparation18 import (EnergyPreparationFailure, PREPARATION_PROTOCOL,
                            prepare_hydrogens, validate_geometry, validate_formal_state)
from .protein17 import PreparedProteinScorer, ProteinEnergyConfig, topology_identity

SCHEMA = "reconstruction22_formal_audit_v1"
PROTOCOL = dict(schema=SCHEMA, topology="original observed source and explicit microstates",
    candidate_coordinates="all observed non-OXT atoms required; no ground-truth coordinate filling",
    terminal_OXT="sequence-proven C terminus; if missing use candidate C/O/CA planar bisector at 1.25 A",
    hydrogen_preparation=PREPARATION_PROTOCOL["schema"], heavy_relaxation=False,
    scoring="official ff14SB + GBn2/ACE, NoCutoff, fixed-heavy single point",
    geometry_failure="record rejected stage; downstream energy not attempted, not engine failure",
    force_units="kJ mol^-1 nm^-1")


def atom_identity(atom):
    r = atom.residue
    return (r.chain.id, int(r.id), r.insertionCode, r.name, atom.name, atom.element.symbol)


def _xyz_hash(xyz):
    return hashlib.sha256(np.asarray(xyz, dtype="<f8").tobytes()).hexdigest()


@dataclass
class ReconstructionReference:
    prep: RawReferenceEnergyPreparer
    meta: dict
    heavy_model: object
    variants: list
    audit: dict
    observed_identities: tuple
    observed_indices: tuple
    observed_xyz: np.ndarray
    topology_sha256: str

    @property
    def observed_heavy_indices(self):
        return self.observed_indices


def prepare_reference(prep, meta, role, labels, *, microstate_provenance):
    """Return an audited original-heavy reference, without geometry repair or H.

    Known unsupported raw topologies raise EnergyPreparationFailure. A benchmark
    can still run A/B reconstruction geometry for those rows without a scorer.
    """
    from openmm import unit
    if not isinstance(prep, RawReferenceEnergyPreparer):
        raise TypeError("prepare_reference requires RawReferenceEnergyPreparer")
    model, variants, audit = prep.prepare_heavy(meta, role, labels,
                                               microstate_provenance=microstate_provenance)
    atoms = list(model.topology.atoms())
    if any(a.element.symbol == "H" for a in atoms):
        raise RuntimeError("raw heavy reference unexpectedly contains hydrogen")
    indices = tuple(audit["observed_heavy_indices"])
    if (any(type(i) is not int or not 0 <= i < len(atoms) for i in indices)
            or len(set(indices)) != len(indices)):
        raise RuntimeError("raw observed atom indices are invalid")
    identities = tuple(atom_identity(atoms[i]) for i in indices)
    if len(set(identities)) != len(identities) or json_hash(identities) != audit["observed_atom_identity_sha256"]:
        raise RuntimeError("original observed atom identities do not match source audit")
    xyz = np.asarray(model.positions.value_in_unit(unit.angstrom), dtype=np.float64)[list(indices)].copy()
    if _xyz_hash(xyz) != audit["observed_heavy_xyz_sha256"]:
        raise RuntimeError("original observed atom coordinates do not match source audit")
    xyz.setflags(write=False)
    return ReconstructionReference(prep, copy.deepcopy(meta), model, variants, copy.deepcopy(audit),
                                   identities, indices, xyz, json_hash(topology_identity(model.topology)))


def _reject(code, details, stage="candidate_identity"):
    raise EnergyPreparationFailure(code, stage, details)


def _candidate_map(value):
    if not isinstance(value, Mapping):
        raise TypeError("candidate must map source atom identity tuples to XYZ in angstrom")
    result = {}
    for key, position in value.items():
        if not isinstance(key, tuple) or len(key) != 6:
            raise TypeError("source atom identity must be a six-field tuple")
        try:
            p = np.asarray(position, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            _reject("invalid_candidate_coordinate", {"atom": key, "error": str(exc)})
        if p.shape != (3,) or not np.isfinite(p).all():
            _reject("invalid_candidate_coordinate", {"atom": key, "shape": list(p.shape)})
        result[key] = p.copy()
    return result


def _clone_topology(topology):
    # OpenMM Bond is tuple-like: deepcopy can retain original Atom endpoints.
    # Rebuild explicitly so every bond references an atom in the new topology.
    from openmm import app
    clone = app.Topology()
    atoms = {}
    for chain in topology.chains():
        new_chain = clone.addChain(chain.id)
        for residue in chain.residues():
            new_residue = clone.addResidue(residue.name, new_chain, residue.id, residue.insertionCode)
            for atom in residue.atoms():
                atoms[atom] = clone.addAtom(atom.name, atom.element, new_residue, atom.id)
    for bond in topology.bonds():
        clone.addBond(atoms[bond[0]], atoms[bond[1]], type=bond.type, order=bond.order)
    box = topology.getPeriodicBoxVectors()
    if box is not None:
        clone.setPeriodicBoxVectors(box)
    return clone


def replace_candidate(reference, candidate_by_source_identity):
    """Preserve chemistry, require the same atoms, and never fill from raw XYZ."""
    from openmm import app, unit
    if not isinstance(reference, ReconstructionReference):
        raise TypeError("audited ReconstructionReference required")
    topology = reference.heavy_model.topology
    if json_hash(topology_identity(topology)) != reference.topology_sha256:
        raise RuntimeError("reference topology was modified after preparation")
    atoms = list(topology.atoms())
    identities = [atom_identity(a) for a in atoms]
    candidate = _candidate_map(candidate_by_source_identity)
    extra = set(candidate) - set(identities)
    if extra:
        _reject("unexpected_candidate_atom", {"count": len(extra), "atoms": sorted(extra)[:12]})
    cterm = {tuple(m["residue"]) for m in reference.audit["explicit_microstates"]
             if m["amber_template"].startswith("C") and m["amber_template"][1:] == m["microstate"]}
    fillable = {identity for identity in identities if identity[4] == "OXT" and identity[:3] in cterm}
    missing = set(identities) - set(candidate)
    forbidden = missing - fillable
    if forbidden:
        _reject("missing_candidate_heavy_atom", {"count": len(forbidden), "atoms": sorted(forbidden)[:12],
                                                "ground_truth_fill_used": False})
    # Allocate uninitialized coordinates: there is no raw-coordinate fallback.
    xyz = np.full((len(atoms), 3), np.nan)
    by_residue = {}
    for i, identity in enumerate(identities):
        by_residue.setdefault(identity[:4], {})[identity[4]] = i
        if identity in candidate:
            xyz[i] = candidate[identity]
    added = []
    observed = set(reference.observed_identities)
    for i, identity in enumerate(identities):
        if identity not in missing:
            continue
        idx = by_residue[identity[:4]]
        c, o, ca = (xyz[idx[n]] for n in ("C", "O", "CA"))
        u, v = o-c, ca-c
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if min(nu, nv) <= 1e-8:
            _reject("degenerate_terminal_geometry", {"residue": identity[:3]}, "candidate_construction")
        direction = -(u/nu+v/nv)
        if np.linalg.norm(direction) < .1:
            _reject("degenerate_terminal_geometry", {"residue": identity[:3]}, "candidate_construction")
        xyz[i] = c + 1.25*direction/np.linalg.norm(direction)
        added.append(dict(identity=list(identity), observed_in_source=identity in observed,
                          coordinates_from="candidate C/O/CA only", bond_length_A=1.25))
    if not np.isfinite(xyz).all():
        raise RuntimeError("candidate coordinate assignment did not cover declared topology")
    non_oxt = {k for k in observed if k[4] != "OXT"}
    supplied_observed = observed.intersection(candidate)
    audit = dict(coordinate_source="candidate_reconstruction", topology_source="original_experimental_mmcif",
        reference_source_fingerprint=reference.audit["reference_source_fingerprint"],
        observed_atom_identity_sha256=reference.audit["observed_atom_identity_sha256"],
        original_topology_sha256=reference.topology_sha256,
        n_observed=len(observed), n_observed_non_oxt=len(non_oxt),
        n_decoder_supplied_observed=len(supplied_observed),
        n_decoder_supplied_observed_non_oxt=len(non_oxt.intersection(candidate)),
        coverage_observed=len(supplied_observed)/len(observed),
        coverage_observed_non_oxt=len(non_oxt.intersection(candidate))/len(non_oxt) if non_oxt else None,
        n_source_observed_oxt=sum(k[4] == "OXT" for k in observed),
        n_decoder_supplied_observed_oxt=sum(k[4] == "OXT" for k in supplied_observed),
        constructed_oxt=added, ground_truth_coordinate_fill_used=False,
        heavy_xyz_sha256=_xyz_hash(xyz),
        observed_candidate_xyz_sha256=_xyz_hash(xyz[list(reference.observed_indices)]),
        heavy_atoms=len(atoms), heavy_coordinates_relaxed=False)
    return app.Modeller(_clone_topology(topology), xyz * unit.angstrom), audit


def _failure(exc):
    return dict(error_type=type(exc).__name__, code=exc.code, stage=exc.stage, details=exc.details)


def _parameterization_error(exc):
    return isinstance(exc, ValueError) and str(exc).startswith((
        "No template found for ", "No matching template ", "Illegal variant for ",
        "Amber ff14SB/GBn2 parameterization failed;"))


def _numerical_engine_error(exc):
    return (type(exc).__name__ == "OpenMMException" and type(exc).__module__.startswith("openmm")
            and any(x in str(exc).lower() for x in ("nan", "not finite", "nonfinite", "infinite")))


def _force_summary(forces, heavy):
    def describe(x):
        norms = np.linalg.norm(x, axis=1)
        return dict(n_atoms=len(x), max_abs_component=float(np.max(np.abs(x))),
                    max_atom_norm=float(norms.max()), rms_atom_norm=float(np.sqrt(np.mean(norms**2))))
    return dict(unit="kJ mol^-1 nm^-1", finite=True, all_atoms=describe(forces), heavy_atoms=describe(forces[heavy]))


def score_candidate(reference, candidate_by_source_identity, *, method="unspecified"):
    """Return separate geometry, H, parameterization, finite-energy and force stages.

    Catastrophic heavy geometry stops H construction. Its downstream status is
    explicitly not_attempted, never parameterization_failed. A finite official
    score is retained even if a later formal quality gate rejects the candidate.
    Unknown implementation/infrastructure exceptions propagate.
    """
    from openmm import unit
    stages = {k: dict(status="not_attempted") for k in
              ("candidate_identity", "heavy_geometry", "hydrogen_preparation", "parameterization",
               "formal_energy", "formal_forces", "formal_quality")}
    out = dict(schema=SCHEMA, method=str(method), status="not_attempted", supported=False,
               finite_energy=False, finite_forces=False, quality_passed=False, stages=stages,
               reason=None, formal_energy=None, force_summary=None,
               protocol=dict(PROTOCOL, reference_protocol_fingerprint=reference.prep.protocol_fingerprint),
               reference_source_fingerprint=reference.audit["reference_source_fingerprint"])
    def failed(stage, exc, status):
        stages[stage] = dict(status="failed", failure=_failure(exc))
        out.update(status=status, reason=str(exc), failure=_failure(exc))
        return out
    try:
        model, audit = replace_candidate(reference, candidate_by_source_identity)
    except EnergyPreparationFailure as exc:
        return failed("candidate_identity", exc, "candidate_rejected")
    out["candidate_audit"] = audit
    stages["candidate_identity"] = dict(status="passed")
    try:
        geometry = validate_geometry(model.topology, model.positions, stage="candidate_heavy")
    except EnergyPreparationFailure as exc:
        return failed("heavy_geometry", exc, "geometry_rejected")
    stages["heavy_geometry"] = dict(status="passed", audit=geometry)
    initial = np.asarray(model.positions.value_in_unit(unit.angstrom)).copy()
    # Identical coordinates share a seed across A/B/C; method names do not alter H.
    seed = int(json_hash(dict(candidate_xyz_sha256=audit["heavy_xyz_sha256"],
                              source=reference.audit["reference_source_fingerprint"]))[:8], 16)
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        random.seed(seed); np.random.seed(seed)
        model, h_audit = prepare_hydrogens(model, reference.prep.ff, reference.variants,
                                          platform=reference.prep.platform)
    except EnergyPreparationFailure as exc:
        return failed("hydrogen_preparation", exc, "hydrogen_preparation_rejected")
    except ValueError as exc:
        if not _parameterization_error(exc):
            raise
        e = EnergyPreparationFailure("official_parameterization_failed", "hydrogen_preparation",
                                     {"engine_error": str(exc)})
        stages["hydrogen_preparation"] = dict(status="failed", failure=_failure(e))
        return failed("parameterization", e, "parameterization_failed")
    finally:
        random.setstate(py_state); np.random.set_state(np_state)
    heavy = [a.index for a in model.topology.atoms() if a.element.symbol != "H"]
    positions = np.asarray(model.positions.value_in_unit(unit.angstrom))
    if len(heavy) != len(initial) or not np.allclose(positions[heavy], initial, rtol=0, atol=1e-7):
        raise RuntimeError("candidate heavy coordinates changed during hydrogen preparation")
    if len(positions) > reference.prep.max_atoms:
        e = EnergyPreparationFailure("atom_budget_exceeded", "hydrogen_preparation",
                                     {"all_atoms": len(positions), "max_atoms": reference.prep.max_atoms})
        return failed("hydrogen_preparation", e, "resource_limit")
    stages["hydrogen_preparation"] = dict(status="passed", seed=seed, audit=h_audit)
    try:
        scorer = PreparedProteinScorer(model.topology, model.positions,
            ProteinEnergyConfig(platform=reference.prep.platform), source_sha256=reference.audit["source_sha256"])
    except ValueError as exc:
        if not _parameterization_error(exc):
            raise
        e = EnergyPreparationFailure("official_parameterization_failed", "formal_parameterization",
                                     {"engine_error": str(exc)})
        return failed("parameterization", e, "parameterization_failed")
    stages["parameterization"] = dict(status="passed")
    with scorer:
        try:
            raw = scorer.score(task_key=reference.meta["key"], action=reference.meta["key"].split("|")[0])
        except ValueError as exc:
            if str(exc) != "Nonfinite formal energy; candidate is not a successful score":
                raise
            e = EnergyPreparationFailure("nonfinite_formal_energy", "formal_score")
            return failed("formal_energy", e, "nonfinite_energy")
        except Exception as exc:
            if not _numerical_engine_error(exc):
                raise
            e = EnergyPreparationFailure("numerical_engine_failure", "formal_score", {"engine_error": str(exc)})
            return failed("formal_energy", e, "numerical_engine_failure")
        if set(raw["terms_kj_mol"]) != set(TERMS):
            raise RuntimeError("official force-group schema changed")
        n = raw["provenance"]["atom_count"]
        provenance = {k: v for k, v in raw["provenance"].items() if k != "atom_order"}
        out["formal_energy"] = dict(energy_source="OpenMM", energy_unit="kJ/mol", atom_count=n,
            energy_kj_mol=raw["energy_kj_mol"], terms_kj_mol=raw["terms_kj_mol"],
            features=[raw["terms_kj_mol"][k]/n for k in TERMS]+[float(np.log1p(n))],
            system_fingerprint=raw["system_fingerprint"], protocol_fingerprint=raw["protocol_fingerprint"],
            topology_sha256=scorer.topology_sha256, microstate_fingerprint=raw["microstate_fingerprint"], provenance=provenance)
        out["finite_energy"] = True
        stages["formal_energy"] = dict(status="passed")
        try:
            forces = np.asarray(scorer.context.getState(getForces=True).getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole/unit.nanometer))
        except Exception as exc:
            if not _numerical_engine_error(exc):
                raise
            e = EnergyPreparationFailure("numerical_force_failure", "formal_forces", {"engine_error": str(exc)})
            return failed("formal_forces", e, "finite_energy_force_failed")
        if not np.isfinite(forces).all():
            return failed("formal_forces", EnergyPreparationFailure("nonfinite_force", "formal_forces"),
                          "finite_energy_force_failed")
        out["finite_forces"] = True
        out["force_summary"] = _force_summary(forces, heavy)
        stages["formal_forces"] = dict(status="passed")
        try:
            qa = validate_formal_state(scorer)
        except EnergyPreparationFailure as exc:
            return failed("formal_quality", exc, "finite_energy_quality_rejected")
        stages["formal_quality"] = dict(status="passed", audit=qa)
    out.update(status="ok", supported=True, quality_passed=True)
    return out
