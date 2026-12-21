"""Fixed-heavy, geometry-only H placement and catastrophic-geometry rejection.

OpenMM's no-forcefield initializer is followed by official H-bonded geometry
terms and non-attractive repulsion.  Neither construction potential is returned
as an energy feature.  The caller still evaluates the unchanged official
ff14SB + GBn2 single-point potential after these checks.
These broad gates reject unusable geometries; passing them is not a claim of
full stereochemical validity, relaxation, or experimental thermodynamic truth.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.spatial import cKDTree


# Explicit protocol constants, frozen before the repaired full-data run.  The
# fractions are deliberately broad catastrophic-contact gates, not vdW contact
# or hydrogen-bond definitions.  Graph-distance 1/2 pairs are checked as bonds/
# angles, and distance-3 pairs have separate, more permissive thresholds.
VDW_RADII_A = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
COVALENT_RADII_A = {"H": .31, "C": .76, "N": .71, "O": .66, "S": 1.05, "P": 1.07}
PREPARATION_PROTOCOL = {
    "schema": "energy18_fixed_heavy_h_geometry_v3",
    "hydrogen_placement": "OpenMM Modeller.addHydrogens(forcefield=None, explicit official-template H names/parents)",
    "construction_potential": "built-in repulsive initialization, then official H-containing bond/angle/torsion terms plus non-attractive soft repulsion; never an energy feature",
    "construction_optimization": "50-step OpenMM initialization, then bounded H-only bonded-geometry minimization; all heavy masses zero; no Coulomb or GB in construction",
    "bonded_geometry_max_iterations": 200,
    "bonded_geometry_tolerance_kj_mol_nm": 1.,
    "construction_repulsion_vdw_sum_fraction": .50,
    "construction_repulsion_k_kj_mol_nm2": 10000.,
    "construction_repulsion_cutoff_nm": 1.,
    "construction_repulsion_exclusions": "topological 1-2 and 1-3 pairs; H-containing pairs only",
    "formal_energy": "unchanged official ff14SB+GBn2/ACE, NoCutoff, no constraints, unminimized single point",
    "heavy_relaxation": False,
    "heavy_coordinate_tolerance_A": 1e-7,
    "vdw_radii_A": VDW_RADII_A,
    "covalent_radii_A": COVALENT_RADII_A,
    "heavy_nonlocal_min_fraction_vdw_sum": .60,
    "heavy_1_4_min_fraction_vdw_sum": .45,
    "hydrogen_nonlocal_min_fraction_vdw_sum": .45,
    "hydrogen_1_4_min_fraction_vdw_sum": .40,
    "covalent_bond_radius_sum_ratio_range": [.65, 1.45],
    "minimum_bond_angle_degrees": 35.,
    "h_parent_max_relative_bond_error_from_formal_equilibrium": .35,
    "h_angle_max_absolute_error_from_formal_equilibrium_degrees": 45.,
    "min_effective_nonbonded_distance_A": .60,
    "max_absolute_formal_force_component_kj_mol_nm": 1e8,
    "acceptance_meaning": "no detected catastrophic geometry/numerical failure; not complete physical validation",
    "failure_handling": "retain cohort sample with explicit energy-unavailable mask; no coordinate/source/platform fallback",
}


def _safe_details(value, depth=0):
    """Make bounded JSON diagnostics, including nonfinite values as strings."""
    if depth > 5:
        return "<depth limit>"
    if isinstance(value, dict):
        return {str(k)[:120]: _safe_details(v, depth+1) for k, v in list(value.items())[:24]}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_safe_details(x, depth+1) for x in list(value)[:24]]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else str(value)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    return str(value)[:600]


class EnergyPreparationFailure(ValueError):
    """An identified sample-specific preparation/geometry/numerical failure."""
    def __init__(self, code, stage, details=None):
        self.code, self.stage = str(code), str(stage)
        self.details = _safe_details(details or {})
        # Keep aggregate reason counters bounded; per-sample detail is separate.
        super().__init__(f"{self.stage}/{self.code}")

    def __reduce__(self):
        return type(self), (self.code, self.stage, self.details)


def _label(atom):
    r = atom.residue
    return f"{r.chain.id}:{r.name}{r.id}{r.insertionCode}:{atom.name}"


def _identity(atom):
    r = atom.residue
    return (r.chain.index, r.chain.id, r.index, r.id, r.insertionCode, r.name, atom.name, atom.element.symbol)


def _array(topology, positions, stage):
    from openmm import unit
    if hasattr(positions, "value_in_unit"):
        positions = positions.value_in_unit(unit.angstrom)
    xyz = np.asarray(positions, dtype=np.float64)
    if xyz.shape != (topology.getNumAtoms(), 3):
        raise ValueError("coordinate/topology shape mismatch in energy preparation")
    if not np.isfinite(xyz).all():
        bad = np.flatnonzero(~np.isfinite(xyz).all(axis=1))
        raise EnergyPreparationFailure("nonfinite_coordinates", stage, {"atom_indices": bad[:12].tolist()})
    return xyz


def _graph(topology):
    atoms = list(topology.atoms())
    if not atoms or any(a.element is None for a in atoms):
        raise ValueError("energy preparation needs nonempty, explicitly typed atoms")
    adj = [set() for _ in atoms]
    bonds = set()
    for a, b in topology.bonds():
        if a.index == b.index:
            raise ValueError("self bond in energy preparation")
        pair = tuple(sorted((a.index, b.index)))
        if pair in bonds:
            raise ValueError("duplicate bond in energy preparation")
        bonds.add(pair)
        adj[a.index].add(b.index)
        adj[b.index].add(a.index)
    near = []
    for i in range(len(atoms)):
        seen, frontier, distances = {i}, {i}, {}
        for depth in (1, 2, 3):
            frontier = {j for k in frontier for j in adj[k]} - seen
            for j in frontier:
                distances[j] = depth
            seen.update(frontier)
        near.append(distances)
    return atoms, adj, bonds, near


def validate_geometry(topology, positions, *, stage):
    """Reject catastrophic geometry without modifying any coordinate."""
    xyz = _array(topology, positions, stage)
    atoms, adj, bonds, near = _graph(topology)
    elements = [a.element.symbol for a in atoms]
    missing = sorted(set(elements) - set(VDW_RADII_A))
    if missing:
        raise EnergyPreparationFailure("undeclared_geometry_element", stage, {"elements": missing})
    minimum_bond = math.inf
    for i, j in sorted(bonds):
        distance = float(np.linalg.norm(xyz[i]-xyz[j]))
        radius_sum = COVALENT_RADII_A[elements[i]] + COVALENT_RADII_A[elements[j]]
        ratio = distance/radius_sum
        minimum_bond = min(minimum_bond, distance)
        lo, hi = PREPARATION_PROTOCOL["covalent_bond_radius_sum_ratio_range"]
        if not lo <= ratio <= hi:
            raise EnergyPreparationFailure("covalent_bond_geometry", stage,
                                           {"atoms": [_label(atoms[i]), _label(atoms[j])],
                                            "distance_A": distance, "covalent_radius_sum_ratio": ratio})
    minimum_angle = 180.
    for center, neighbors in enumerate(adj):
        for i, j in itertools.combinations(sorted(neighbors), 2):
            u, v = xyz[i]-xyz[center], xyz[j]-xyz[center]
            denominator = float(np.linalg.norm(u)*np.linalg.norm(v))
            if denominator <= 1e-12:
                raise EnergyPreparationFailure("degenerate_angle", stage, {"center": _label(atoms[center])})
            angle = float(np.degrees(np.arccos(np.clip(np.dot(u, v)/denominator, -1., 1.))))
            minimum_angle = min(minimum_angle, angle)
            if angle < PREPARATION_PROTOCOL["minimum_bond_angle_degrees"]:
                raise EnergyPreparationFailure("collapsed_bond_angle", stage,
                                               {"atoms": [_label(atoms[i]), _label(atoms[center]), _label(atoms[j])],
                                                "angle_degrees": angle})
    # Candidate radius follows the same protocol gates used to accept/reject.
    contact_count, minimum_ratio = 0, math.inf
    radius = 2*max(VDW_RADII_A[e] for e in elements)*max(
        PREPARATION_PROTOCOL[k] for k in ("heavy_nonlocal_min_fraction_vdw_sum", "heavy_1_4_min_fraction_vdw_sum",
                                         "hydrogen_nonlocal_min_fraction_vdw_sum", "hydrogen_1_4_min_fraction_vdw_sum"))
    for i, j in sorted(cKDTree(xyz).query_pairs(radius)):
        graph_distance = near[i].get(j)
        if graph_distance in (1, 2):
            continue
        includes_h = elements[i] == "H" or elements[j] == "H"
        kind = "hydrogen" if includes_h else "heavy"
        relation = "1_4" if graph_distance == 3 else "nonlocal"
        fraction = PREPARATION_PROTOCOL[f"{kind}_{relation}_min_fraction_vdw_sum"]
        radius_sum = VDW_RADII_A[elements[i]] + VDW_RADII_A[elements[j]]
        distance = float(np.linalg.norm(xyz[i]-xyz[j]))
        contact_count += 1
        minimum_ratio = min(minimum_ratio, distance/radius_sum)
        if distance < fraction*radius_sum:
            raise EnergyPreparationFailure("severe_nonbonded_contact", stage,
                                           {"atoms": [_label(atoms[i]), _label(atoms[j])],
                                            "distance_A": distance, "threshold_A": fraction*radius_sum,
                                            "graph_distance": graph_distance, "includes_hydrogen": includes_h})
    return {"n_atoms": len(atoms), "minimum_bond_A": None if not bonds else minimum_bond,
            "minimum_angle_degrees": minimum_angle, "near_nonlocal_pair_count": contact_count,
            "minimum_near_nonlocal_vdw_ratio": None if not contact_count else minimum_ratio}


def _numerical_openmm_error(exc):
    message = str(exc).lower()
    return any(token in message for token in ("nan", "not finite", "nonfinite", "non-finite", "infinite"))


def _refine_hydrogen_geometry(model, forcefield, platform):
    """Use exact official bonded parameters without attractive nonbonded forces.

    The public createSystem API resolves template-specific bonded parameters.
    A separate, short-lived construction System contains only terms involving
    H, plus bounded-below soft repulsion.  The official System is not edited or
    reused as the final scorer.  This prevents missing MET/CYS direction terms
    in OpenMM's generic no-forcefield initializer from defining final H poses.
    """
    import openmm as mm
    from openmm import app, unit
    atoms, _, _, near = _graph(model.topology)
    is_h = [a.element.symbol == "H" for a in atoms]
    official = forcefield.createSystem(model.topology, nonbondedMethod=app.NoCutoff,
                                      constraints=None, rigidWater=False, removeCMMotion=False,
                                      soluteDielectric=1., solventDielectric=78.5,
                                      implicitSolventKappa=0.)
    system = mm.System()
    for i, h in enumerate(is_h):
        system.addParticle(official.getParticleMass(i) if h else 0.)
    counts = {}
    for force in official.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            copied = mm.HarmonicBondForce()
            for n in range(force.getNumBonds()):
                parameters = force.getBondParameters(n)
                if any(is_h[int(i)] for i in parameters[:2]):
                    copied.addBond(*parameters)
            counts["hydrogen_bonds"] = copied.getNumBonds()
        elif isinstance(force, mm.HarmonicAngleForce):
            copied = mm.HarmonicAngleForce()
            for n in range(force.getNumAngles()):
                parameters = force.getAngleParameters(n)
                if any(is_h[int(i)] for i in parameters[:3]):
                    copied.addAngle(*parameters)
            counts["hydrogen_angles"] = copied.getNumAngles()
        elif isinstance(force, mm.PeriodicTorsionForce):
            copied = mm.PeriodicTorsionForce()
            for n in range(force.getNumTorsions()):
                parameters = force.getTorsionParameters(n)
                if any(is_h[int(i)] for i in parameters[:4]):
                    copied.addTorsion(*parameters)
            counts["hydrogen_torsions"] = copied.getNumTorsions()
        else:
            continue
        system.addForce(copied)
    if not counts.get("hydrogen_bonds") or not counts.get("hydrogen_angles"):
        raise RuntimeError("official preparation System has no required hydrogen bonded terms")
    repulsion = mm.CustomNonbondedForce("k*max(0, fraction*(radius1+radius2)-r)^2")
    repulsion.addGlobalParameter("k", PREPARATION_PROTOCOL["construction_repulsion_k_kj_mol_nm2"])
    repulsion.addGlobalParameter("fraction", PREPARATION_PROTOCOL["construction_repulsion_vdw_sum_fraction"])
    repulsion.addPerParticleParameter("radius")
    repulsion.setNonbondedMethod(mm.CustomNonbondedForce.CutoffNonPeriodic)
    repulsion.setCutoffDistance(PREPARATION_PROTOCOL["construction_repulsion_cutoff_nm"])
    for atom in atoms:
        repulsion.addParticle([VDW_RADII_A[atom.element.symbol]*.1])
    exclusions = 0
    for i, neighbors in enumerate(near):
        for j, distance in neighbors.items():
            if i < j and distance <= 2:
                repulsion.addExclusion(i, j)
                exclusions += 1
    repulsion.addInteractionGroup({i for i, h in enumerate(is_h) if h}, set(range(len(atoms))))
    system.addForce(repulsion)
    counts["repulsion_exclusions"] = exclusions
    # The initial and final construction energies are intentionally not exposed
    # to the caller, preventing accidental use as official energy features.
    integrator = mm.VerletIntegrator(0.)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName(platform))
    try:
        context.setPositions(model.positions)
        mm.LocalEnergyMinimizer.minimize(context,
                                        PREPARATION_PROTOCOL["bonded_geometry_tolerance_kj_mol_nm"],
                                        PREPARATION_PROTOCOL["bonded_geometry_max_iterations"])
        result = context.getState(getPositions=True, getForces=True)
        forces = np.asarray(result.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer))
        if not np.isfinite(forces).all():
            raise EnergyPreparationFailure("hydrogen_geometry_nonfinite_force", "hydrogen_bonded_refinement")
        model.positions = result.getPositions()
    except mm.OpenMMException as exc:
        if not _numerical_openmm_error(exc):
            raise
        raise EnergyPreparationFailure("hydrogen_geometry_numerical_failure", "hydrogen_bonded_refinement",
                                       {"engine_error": str(exc)}) from exc
    finally:
        del context, integrator
    return counts


def prepare_hydrogens(model, forcefield, variants, *, platform="CPU"):
    """Prepare explicit-template H geometry while preserving all heavy atoms.

    Exact official templates supply ``variants`` and H bonded parameters.  The
    full attractive potential is evaluated only by PreparedProteinScorer, not
    minimized during this fixed-heavy construction.
    """
    import openmm as mm
    if forcefield is None:
        raise ValueError("official forcefield must be declared by the caller")
    if platform not in {"CPU", "Reference"}:
        raise ValueError("hydrogen preparation must use an explicit CPU platform")
    before = _array(model.topology, model.positions, "before_hydrogens").copy()
    atoms, adj, _, _ = _graph(model.topology)
    if any(a.element.symbol == "H" for a in atoms):
        raise ValueError("hydrogen preparation expects heavy-only decoded input, not pre-existing hydrogens")
    identities = [_identity(a) for a in atoms]
    initial = validate_geometry(model.topology, before, stage="before_hydrogens")
    residues = list(model.topology.residues())
    if len(variants) != len(residues) or any(not isinstance(v, list) for v in variants):
        raise ValueError("explicit official-template H names and parents are mandatory for every residue")
    expected_h = set()
    for residue, specification in zip(residues, variants):
        names = {a.name: a for a in residue.atoms()}
        for name, parent in specification:
            if parent not in names or name in names or (residue.index, name) in expected_h:
                raise ValueError("invalid/duplicate explicit hydrogen specification")
            expected_h.add((residue.index, name))
            i = names[parent].index
            if adj[i]:
                delta = sum((before[i]-before[j] for j in adj[i]), np.zeros(3))
                if np.linalg.norm(delta) < 1e-8:
                    raise EnergyPreparationFailure("degenerate_hydrogen_direction", "before_hydrogens",
                                                   {"parent": _label(names[parent])})
    try:
        model.addHydrogens(None, variants=variants, platform=mm.Platform.getPlatformByName(platform))
    except mm.OpenMMException as exc:
        if not _numerical_openmm_error(exc):
            raise
        raise EnergyPreparationFailure("hydrogen_geometry_numerical_failure", "hydrogen_placement",
                                       {"engine_error": str(exc)}) from exc
    refinement = _refine_hydrogen_geometry(model, forcefield, platform)
    all_atoms = list(model.topology.atoms())
    after = _array(model.topology, model.positions, "after_hydrogens")
    heavy = [a for a in all_atoms if a.element.symbol != "H"]
    if [_identity(a) for a in heavy] != identities:
        raise RuntimeError("hydrogen preparation changed heavy atom identity/order")
    if not np.allclose(after[[a.index for a in heavy]], before, rtol=0.,
                       atol=PREPARATION_PROTOCOL["heavy_coordinate_tolerance_A"]):
        raise RuntimeError("hydrogen preparation changed decoded heavy coordinates")
    actual_h = {(a.residue.index, a.name) for a in all_atoms if a.element.symbol == "H"}
    if actual_h != expected_h:
        raise RuntimeError("hydrogen preparation did not preserve explicit official-template microstate")
    final = validate_geometry(model.topology, after, stage="after_hydrogens")
    return model, {"protocol": PREPARATION_PROTOCOL["schema"], "initial_geometry": initial,
                   "prepared_geometry": final, "added_hydrogens": len(actual_h),
                   "bonded_refinement": refinement,
                   "heavy_max_displacement_A": float(np.max(np.abs(after[[a.index for a in heavy]]-before))),
                   "geometry_potential_used_as_feature": False}


def validate_formal_state(scorer):
    """Audit the caller's already-scored official System, without altering it."""
    import openmm as mm
    from openmm import unit
    # Read the actual scored Context, not scorer.positions (the constructor's
    # coordinates can differ after score_coordinates is used by a caller).
    xyz = np.asarray(scorer.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom), dtype=np.float64)
    if not np.isfinite(xyz).all():
        raise EnergyPreparationFailure("nonfinite_coordinates", "formal_validation")
    atoms = scorer.identity["atoms"]
    hydrogen = np.asarray([a["element"] == "H" for a in atoms])
    def labels(indices):
        return [f"{atoms[i]['chain_id']}:{atoms[i]['residue_name']}{atoms[i]['residue_id']}:{atoms[i]['name']}" for i in indices]
    max_h_bond_error, max_h_angle_error = 0., 0.
    exceptions, nb = {}, None
    for force in scorer.system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            for n in range(force.getNumBonds()):
                i, j, length, _ = force.getBondParameters(n)
                if not (hydrogen[i] or hydrogen[j]):
                    continue
                target = length.value_in_unit(unit.angstrom)
                actual = float(np.linalg.norm(xyz[i]-xyz[j]))
                relative_error = abs(actual-target)/target
                max_h_bond_error = max(max_h_bond_error, relative_error)
                if relative_error > PREPARATION_PROTOCOL["h_parent_max_relative_bond_error_from_formal_equilibrium"]:
                    raise EnergyPreparationFailure("hydrogen_bond_geometry", "formal_validation",
                                                   {"atoms": labels([i, j]), "distance_A": actual,
                                                    "formal_equilibrium_A": target, "relative_error": relative_error})
        elif isinstance(force, mm.HarmonicAngleForce):
            for n in range(force.getNumAngles()):
                i, j, k, target, _ = force.getAngleParameters(n)
                if not (hydrogen[i] or hydrogen[j] or hydrogen[k]):
                    continue
                u, v = xyz[i]-xyz[j], xyz[k]-xyz[j]
                denominator = np.linalg.norm(u)*np.linalg.norm(v)
                if denominator <= 1e-12:
                    raise EnergyPreparationFailure("degenerate_hydrogen_angle", "formal_validation", {"atoms": labels([i, j, k])})
                actual = float(np.degrees(np.arccos(np.clip(np.dot(u,v)/denominator, -1., 1.))))
                target = float(target.value_in_unit(unit.degree))
                error = abs(actual-target)
                max_h_angle_error = max(max_h_angle_error, error)
                if error > PREPARATION_PROTOCOL["h_angle_max_absolute_error_from_formal_equilibrium_degrees"]:
                    raise EnergyPreparationFailure("hydrogen_angle_geometry", "formal_validation",
                                                   {"atoms": labels([i, j, k]), "angle_degrees": actual,
                                                    "formal_equilibrium_degrees": target})
        elif isinstance(force, mm.NonbondedForce):
            nb = force
            for n in range(force.getNumExceptions()):
                i, j, charge, _, epsilon = force.getExceptionParameters(n)
                exceptions[tuple(sorted((i,j)))] = (charge.value_in_unit(unit.elementary_charge**2),
                                                    epsilon.value_in_unit(unit.kilojoule_per_mole))
    if nb is None:
        raise RuntimeError("official scorer System has no NonbondedForce")
    for i, j in sorted(cKDTree(xyz).query_pairs(PREPARATION_PROTOCOL["min_effective_nonbonded_distance_A"])):
        if (i,j) in exceptions:
            charge, epsilon = exceptions[(i,j)]
        else:
            qi, _, ei = nb.getParticleParameters(i)
            qj, _, ej = nb.getParticleParameters(j)
            charge = (qi*qj).value_in_unit(unit.elementary_charge**2)
            epsilon = math.sqrt(ei.value_in_unit(unit.kilojoule_per_mole)*ej.value_in_unit(unit.kilojoule_per_mole))
        if charge != 0. or epsilon != 0.:
            raise EnergyPreparationFailure("effective_nonbonded_collapse", "formal_validation",
                                           {"atoms": labels([i,j]), "distance_A": float(np.linalg.norm(xyz[i]-xyz[j])),
                                            "charge_product": charge, "epsilon_kj_mol": epsilon})
    maximum_force, force_groups = 0., {}
    for group, name in scorer.force_groups:
        try:
            state = scorer.context.getState(getEnergy=True, getForces=True, groups=1 << group)
        except mm.OpenMMException as exc:
            if not _numerical_openmm_error(exc):
                raise
            raise EnergyPreparationFailure("nonfinite_formal_engine", "formal_validation",
                                           {"force_group": name, "engine_error": str(exc)}) from exc
        value = float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        forces = np.asarray(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer))
        if not np.isfinite(value) or not np.isfinite(forces).all():
            raise EnergyPreparationFailure("nonfinite_formal_force", "formal_validation", {"force_group": name})
        maximum = float(np.abs(forces).max())
        maximum_force = max(maximum_force, maximum)
        force_groups[name] = maximum
        if maximum > PREPARATION_PROTOCOL["max_absolute_formal_force_component_kj_mol_nm"]:
            raise EnergyPreparationFailure("extreme_formal_force", "formal_validation",
                                           {"force_group": name, "max_absolute_force_kj_mol_nm": maximum})
    return {"max_h_bond_relative_error": max_h_bond_error, "max_h_angle_error_degrees": max_h_angle_error,
            "max_absolute_force_kj_mol_nm": maximum_force, "force_group_maxima_kj_mol_nm": force_groups}
