"""Bounded, deterministic heavy-atom chemical geometry projection.

This is an untrained geometric prototype, not an OpenMM energy minimizer. Its
inputs are candidate coordinates and chemistry, never reference coordinates.
Bond/angle targets and steric radii come from official ff14SB parameters. The
dimensionless objective contains no electrostatics, GB, or torsional energy.

Bare coordinate arrays are in nm. A heavy-only topology requires an explicit
AMBER template name for EVERY residue (including terminal and protonation
identity). Missing H atoms are added to a temporary topology for parameter
lookup ONLY: no H coordinates or experimental coordinates are constructed.
Complete all-atom topologies also work. Only heavy atoms are optimized; their
hydrogens are translated with their bonded parent and must be prepared anew
before a formal single-point energy evaluation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree


PROTOCOL = "candidate_heavy_chemical_projection_v1"
FORCEFIELD_FILE = "amber14/protein.ff14SB.xml"


@dataclass(frozen=True)
class ChemicalProjectionConfig:
    max_iterations: int = 250
    max_displacement_nm: float = 0.10
    bond_sigma_nm: float = 0.003
    angle_sigma_rad: float = np.deg2rad(5.0)
    chirality_margin: float = 0.30
    chirality_sigma: float = 0.10
    repulsion_scale: float = 0.80
    repulsion_sigma_nm: float = 0.02
    restraint_sigma_nm: float = 0.05
    gradient_tolerance: float = 1e-5
    function_tolerance: float = 1e-10

    def __post_init__(self):
        if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int) or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        for key, value in asdict(self).items():
            if key == "max_iterations":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.chirality_margin >= 1 or self.repulsion_scale > 1:
            raise ValueError("chirality_margin must be < 1; repulsion_scale must be <= 1")


@dataclass
class ChemicalProjectionResult:
    positions_nm: np.ndarray
    report: dict[str, Any]


def _coordinates(positions, count: int) -> np.ndarray:
    if hasattr(positions, "value_in_unit"):
        from openmm import unit
        try:
            positions = positions.value_in_unit(unit.nanometer)
        except (TypeError, ValueError) as exc:
            raise ValueError("positions must have length units") from exc
    xyz = np.asarray(positions, dtype=np.float64)
    if xyz.shape != (count, 3) or not np.isfinite(xyz).all():
        raise ValueError("positions must be finite N x 3 coordinates in nm")
    return xyz.copy()


def _system_for_topology(topology, residue_templates, system):
    """Return a parameter-only System and input->system atom index mapping."""
    from openmm import app
    atoms, residues = list(topology.atoms()), list(topology.residues())
    if not atoms or any(a.element is None for a in atoms):
        raise ValueError("nonempty topology with explicit elements required")
    if len({(a.residue.index, a.name) for a in atoms}) != len(atoms):
        raise ValueError("duplicate atom names within a residue")
    if residue_templates is not None:
        if isinstance(residue_templates, (str, bytes)) or len(residue_templates) != len(residues):
            raise ValueError("residue_templates must give one explicit AMBER name per residue")
        residue_templates = list(residue_templates)
    if system is not None:
        if system.getNumParticles() != len(atoms) or system.getNumConstraints():
            raise ValueError("provided system must be unconstrained and have identical atom order/count")
        return system, np.arange(len(atoms)), {
            "source": "caller_supplied_unconstrained_system", "parameter_only_hydrogens_added": 0,
            "residue_templates": residue_templates}
    ff = app.ForceField(FORCEFIELD_FILE)
    ff_path = Path(app.__file__).parent / "data" / FORCEFIELD_FILE
    audit = {"source": FORCEFIELD_FILE, "forcefield_sha256": hashlib.sha256(ff_path.read_bytes()).hexdigest()}
    has_h = any(a.element.symbol == "H" for a in atoms)
    if has_h:
        explicit = {} if residue_templates is None else dict(zip(residues, residue_templates))
        system = ff.createSystem(topology, constraints=None, rigidWater=False,
                                 removeCMMotion=False, residueTemplates=explicit)
        audit.update(parameter_only_hydrogens_added=0, residue_templates=residue_templates)
        return system, np.arange(len(atoms)), audit
    if residue_templates is None:
        raise ValueError("heavy-only topology requires explicit residue_templates; no microstate inference")

    # Rebuild a separate all-atom topology. It has no positions and is never
    # passed to the energy/preparation pipeline. Original heavy bonds must
    # already agree with the requested templates; no missing bond is repaired.
    augmented = app.Topology()
    chain_map = {c.index: augmented.addChain(c.id) for c in topology.chains()}
    index_map = np.empty(len(atoms), dtype=int)
    new_atoms, template_map = {}, {}
    expected_internal = set()
    for residue, name in zip(residues, residue_templates):
        if name not in ff._templates:
            raise ValueError(f"unknown ff14SB template: {name}")
        template = ff._templates[name]
        actual = {a.name: a for a in residue.atoms()}
        expected = {a.name: a for a in template.atoms if a.element.symbol != "H"}
        if actual.keys() != expected.keys() or any(actual[n].element != expected[n].element for n in actual):
            raise ValueError(f"heavy atom identity mismatch for residue {residue.index}, template {name}")
        rr = augmented.addResidue(residue.name, chain_map[residue.chain.index],
                                  id=residue.id, insertionCode=residue.insertionCode)
        template_map[rr] = name
        local = {}
        for a in template.atoms:
            added = augmented.addAtom(a.name, a.element, rr)
            local[a.name] = added
            if a.element.symbol != "H":
                original = actual[a.name]
                index_map[original.index] = added.index
                new_atoms[original.index] = added
        for i, j in template.bonds:
            ai, aj = template.atoms[i], template.atoms[j]
            if ai.element.symbol == "H" or aj.element.symbol == "H":
                augmented.addBond(local[ai.name], local[aj.name])
            else:
                expected_internal.add(tuple(sorted((actual[ai.name].index, actual[aj.name].index))))
    actual_internal = {tuple(sorted((a.index, b.index))) for a, b in topology.bonds()
                       if a.residue.index == b.residue.index}
    if actual_internal != expected_internal:
        raise ValueError("heavy topology bonds disagree with official residue templates")
    for a, b in topology.bonds():
        augmented.addBond(new_atoms[a.index], new_atoms[b.index])
    system = ff.createSystem(augmented, constraints=None, rigidWater=False,
                             removeCMMotion=False, residueTemplates=template_map)
    audit.update(parameter_only_hydrogens_added=augmented.getNumAtoms() - len(atoms),
                 residue_templates=residue_templates)
    return system, index_map, audit


@dataclass
class _Constraints:
    bonds: np.ndarray
    bond_lengths: np.ndarray
    angles: np.ndarray
    angle_targets: np.ndarray
    chirals: np.ndarray
    chiral_scales: np.ndarray
    pairs: np.ndarray
    pair_minima: np.ndarray


def _constraints(topology, system, index_map: np.ndarray, heavy: np.ndarray,
                 xyz: np.ndarray, config: ChemicalProjectionConfig) -> _Constraints:
    from openmm import unit
    source_to_heavy = {int(source): i for i, source in enumerate(heavy)}
    system_to_heavy = {int(index_map[source]): i for i, source in enumerate(heavy)}
    bonds, lengths, angles, targets = [], [], [], []
    sigma = np.zeros(len(heavy))
    found_nonbonded = False
    for force in system.getForces():
        name = force.__class__.__name__
        if name == "HarmonicBondForce":
            for i in range(force.getNumBonds()):
                a, b, length, _ = force.getBondParameters(i)
                if a in system_to_heavy and b in system_to_heavy:
                    bonds.append((system_to_heavy[a], system_to_heavy[b]))
                    lengths.append(length.value_in_unit(unit.nanometer))
        elif name == "HarmonicAngleForce":
            for i in range(force.getNumAngles()):
                a, b, c, angle, _ = force.getAngleParameters(i)
                if all(j in system_to_heavy for j in (a, b, c)):
                    angles.append(tuple(system_to_heavy[j] for j in (a, b, c)))
                    targets.append(angle.value_in_unit(unit.radian))
        elif name == "NonbondedForce":
            if found_nonbonded:
                raise ValueError("one NonbondedForce required")
            found_nonbonded = True
            for particle, h in system_to_heavy.items():
                _, s, _ = force.getParticleParameters(particle)
                sigma[h] = s.value_in_unit(unit.nanometer)
    if not bonds or not angles or not found_nonbonded or np.any(sigma <= 0):
        raise ValueError("complete heavy bond, angle and nonbonded parameters required")
    expected_bonds = {tuple(sorted((source_to_heavy[a.index], source_to_heavy[b.index])))
                      for a, b in topology.bonds() if a.index in source_to_heavy and b.index in source_to_heavy}
    if {tuple(sorted(b)) for b in bonds} != expected_bonds:
        raise ValueError("system heavy bond parameters do not match topology")
    lengths = np.asarray(lengths)
    targets = np.asarray(targets)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0) or not np.isfinite(targets).all():
        raise ValueError("invalid equilibrium parameters")
    length_by_pair = {tuple(sorted(b)): length for b, length in zip(bonds, lengths)}
    chirals, scales = [], []
    # These atom orderings have positive signed volume for standard L amino
    # acids, including CYS (whose CIP label differs), L-THR and L-ILE. The
    # sign is chemical identity, never measured from the candidate or GT.
    for residue in topology.residues():
        atoms = {a.name: source_to_heavy[a.index] for a in residue.atoms() if a.index in source_to_heavy}
        definitions = [("CA", "N", "C", "CB")]
        if residue.name in {"THR", "NTHR", "CTHR"}:
            definitions.append(("CB", "CA", "OG1", "CG2"))
        elif residue.name in {"ILE", "NILE", "CILE"}:
            definitions.append(("CB", "CA", "CG1", "CG2"))
        for definition in definitions:
            if all(n in atoms for n in definition):
                indices = tuple(atoms[n] for n in definition)
                lengths_here = [length_by_pair.get(tuple(sorted((indices[0], j)))) for j in indices[1:]]
                if any(v is None for v in lengths_here):
                    raise ValueError("chiral center lacks bonded parameter")
                chirals.append(indices)
                scales.append(np.prod(lengths_here))

    adjacency = [set() for _ in heavy]
    for a, b in bonds:
        adjacency[a].add(b)
        adjacency[b].add(a)
    excluded = set()
    for atom in range(len(heavy)):
        reached, frontier = {atom}, {atom}
        for _ in range(3):  # exclude 1-2, 1-3 and 1-4 chemical neighbors
            frontier = set().union(*(adjacency[a] for a in frontier)) - reached if frontier else set()
            reached.update(frontier)
        excluded.update((atom, other) for other in reached if atom < other)
    # A fixed superset covers every possible new clash within the hard
    # displacement bound, avoiding discontinuous neighbor-list updates.
    radii = (2.0 ** (1.0 / 6.0)) * sigma * config.repulsion_scale
    cutoff = float(radii.max() + 2 * config.max_displacement_nm)
    pairs = sorted(pair for pair in cKDTree(xyz).query_pairs(cutoff) if pair not in excluded)
    pairs_array = np.asarray(pairs, dtype=int).reshape(-1, 2)
    minima = radii[pairs_array].mean(axis=1)
    return _Constraints(np.asarray(bonds, dtype=int).reshape(-1, 2), lengths,
                        np.asarray(angles, dtype=int).reshape(-1, 3), targets,
                        np.asarray(chirals, dtype=int).reshape(-1, 4), np.asarray(scales),
                        pairs_array, minima)


class _Objective:
    def __init__(self, candidate: np.ndarray, constraints: _Constraints, config: ChemicalProjectionConfig):
        self.candidate, self.constraints, self.config = candidate, constraints, config

    def evaluate(self, flat: np.ndarray, *, diagnostics: bool = False):
        x = np.asarray(flat).reshape(-1, 3)
        p, c = self.constraints, self.config
        grad = np.zeros_like(x)
        terms = {}
        a, b = p.bonds.T
        d = x[a] - x[b]
        r = np.sqrt(np.sum(d * d, axis=1) + 1e-24)
        error_bond = r - p.bond_lengths
        terms["bonds"] = 0.5 * np.sum((error_bond / c.bond_sigma_nm) ** 2)
        g = (error_bond / (c.bond_sigma_nm ** 2 * r))[:, None] * d
        np.add.at(grad, a, g)
        np.add.at(grad, b, -g)

        a, b, k = p.angles.T
        u, v = x[a] - x[b], x[k] - x[b]
        ru = np.sqrt(np.sum(u * u, axis=1) + 1e-24)
        rv = np.sqrt(np.sum(v * v, axis=1) + 1e-24)
        cosine = np.sum(u * v, axis=1) / (ru * rv)
        scale = np.maximum(np.abs(np.sin(p.angle_targets)), 0.1) * c.angle_sigma_rad
        error_cos = cosine - np.cos(p.angle_targets)
        terms["angles"] = 0.5 * np.sum((error_cos / scale) ** 2)
        coeff = (error_cos / scale ** 2)[:, None]
        gu = coeff * (v / (ru * rv)[:, None] - (cosine / ru ** 2)[:, None] * u)
        gv = coeff * (u / (ru * rv)[:, None] - (cosine / rv ** 2)[:, None] * v)
        np.add.at(grad, a, gu)
        np.add.at(grad, k, gv)
        np.add.at(grad, b, -gu - gv)

        center, a, b, k = p.chirals.T
        u, v, w = x[a] - x[center], x[b] - x[center], x[k] - x[center]
        volume = np.einsum("ij,ij->i", u, np.cross(v, w)) / p.chiral_scales
        violation = np.minimum(volume - c.chirality_margin, 0.0)
        terms["chirality"] = 0.5 * np.sum((violation / c.chirality_sigma) ** 2)
        coeff = (violation / (c.chirality_sigma ** 2 * p.chiral_scales))[:, None]
        ga, gb, gk = coeff * np.cross(v, w), coeff * np.cross(w, u), coeff * np.cross(u, v)
        np.add.at(grad, a, ga)
        np.add.at(grad, b, gb)
        np.add.at(grad, k, gk)
        np.add.at(grad, center, -ga - gb - gk)

        a, b = p.pairs.T
        d = x[a] - x[b]
        r = np.sqrt(np.sum(d * d, axis=1) + 1e-24)
        overlap = np.maximum(p.pair_minima - r, 0.0)
        terms["repulsion"] = 0.5 * np.sum((overlap / c.repulsion_sigma_nm) ** 2)
        g = -(overlap / (c.repulsion_sigma_nm ** 2 * r))[:, None] * d
        np.add.at(grad, a, g)
        np.add.at(grad, b, -g)

        displacement = x - self.candidate
        terms["candidate_restraint"] = 0.5 * np.sum((displacement / c.restraint_sigma_nm) ** 2)
        grad += displacement / c.restraint_sigma_nm ** 2
        total = float(sum(terms.values()))
        if not diagnostics:
            return total, grad.ravel()
        angle_error = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)) - p.angle_targets)
        return dict(objective=total, objective_terms={k: float(v) for k, v in terms.items()},
                    bond_rms_nm=float(np.sqrt(np.mean(error_bond ** 2))),
                    bond_max_abs_nm=float(np.max(np.abs(error_bond), initial=0.0)),
                    angle_rms_degrees=float(np.sqrt(np.mean(angle_error ** 2))),
                    angle_max_abs_degrees=float(np.max(np.abs(angle_error), initial=0.0)),
                    chirality_inverted_count=int(np.count_nonzero(volume <= 0)),
                    chirality_below_margin_count=int(np.count_nonzero(volume < c.chirality_margin)),
                    chirality_min_normalized_volume=float(volume.min()) if len(volume) else None,
                    clash_count=int(np.count_nonzero(overlap > 1e-6)),
                    clash_overlap_rms_nm=float(np.sqrt(np.mean(overlap ** 2))) if len(overlap) else 0.0,
                    clash_max_overlap_nm=float(np.max(overlap, initial=0.0)))


def measure_chemical_geometry(topology, positions_nm, *, residue_templates=None, system=None,
                             config=None):
    """Measure identical declared constraints without optimizing any coordinate."""
    c = config or ChemicalProjectionConfig()
    atoms = list(topology.atoms())
    xyz = _coordinates(positions_nm, len(atoms))
    system, index_map, _ = _system_for_topology(topology, residue_templates, system)
    heavy = np.asarray([a.index for a in atoms if a.element.symbol != 'H'], dtype=int)
    candidate = xyz[heavy].copy()
    constraints = _constraints(topology, system, index_map, heavy, candidate, c)
    diagnostics = _Objective(candidate, constraints, c).evaluate(candidate.ravel(), diagnostics=True)
    return dict(status='measured', protocol=PROTOCOL, coordinate_unit='nm',
                repulsion_exclusions='graph distances 1, 2 and 3', **diagnostics)


def project_chemical_geometry(topology, positions_nm, *, residue_templates: Sequence[str] | None = None,
                              system=None, config: ChemicalProjectionConfig | None = None) -> ChemicalProjectionResult:
    """Project candidate heavy geometry, returning same-order coordinates in nm.

    ``residue_templates`` lists explicit ff14SB names in topology residue order,
    e.g. ``["NALA", "HIE", "CALA"]``. It is mandatory for heavy-only inputs
    without ``system``. ``system``, when supplied, must be an unconstrained
    official ff14SB system with exactly the input topology's atom order.
    The bounded optimizer may stop with unresolved defects; inspect ``report``.
    No input topology or coordinate buffer is mutated.
    """
    import openmm
    c = config or ChemicalProjectionConfig()
    atoms = list(topology.atoms())
    xyz = _coordinates(positions_nm, len(atoms))
    system, index_map, parameter_audit = _system_for_topology(topology, residue_templates, system)
    heavy = np.asarray([a.index for a in atoms if a.element.symbol != "H"], dtype=int)
    candidate = xyz[heavy].copy()
    constraints = _constraints(topology, system, index_map, heavy, candidate, c)
    objective = _Objective(candidate, constraints, c)
    before = objective.evaluate(candidate.ravel(), diagnostics=True)
    half_width = c.max_displacement_nm / np.sqrt(3.0)
    lower, upper = candidate.ravel() - half_width, candidate.ravel() + half_width
    initial = candidate.copy()
    # Resolve exact coordinate coincidences deterministically. Without this,
    # differentiable distance penalties have zero direction at an overlap.
    coincident = sorted(cKDTree(candidate).query_pairs(1e-10))
    for i, j in coincident:
        direction = np.sin(np.array([1.7, 2.3, 3.1]) * (j + 1))
        direction /= np.linalg.norm(direction)
        initial[j] += min(1e-5, half_width / 100) * direction
    initial = np.clip(initial.ravel(), lower, upper)
    result = minimize(objective.evaluate, initial, method="L-BFGS-B", jac=True,
                      bounds=list(zip(lower, upper)), options={"maxiter": c.max_iterations,
                          "maxfun": max(200, c.max_iterations * 30), "maxls": 30,
                          "gtol": c.gradient_tolerance, "ftol": c.function_tolerance})
    proposed = np.asarray(result.x).reshape(-1, 3)
    accepted = bool(np.isfinite(proposed).all() and np.isfinite(result.fun) and result.fun <= before["objective"])
    projected = proposed if accepted else candidate
    after = objective.evaluate(projected.ravel(), diagnostics=True)
    displacement = np.linalg.norm(projected - candidate, axis=1)
    output = xyz.copy()
    output[heavy] = projected
    heavy_lookup = {int(source): i for i, source in enumerate(heavy)}
    h_parents = {}
    for a, b in topology.bonds():
        if a.element.symbol == "H" and b.index in heavy_lookup:
            h_parents.setdefault(a.index, []).append(b.index)
        if b.element.symbol == "H" and a.index in heavy_lookup:
            h_parents.setdefault(b.index, []).append(a.index)
    for atom in atoms:
        if atom.element.symbol == "H":
            parents = h_parents.get(atom.index, [])
            if len(parents) != 1:
                raise ValueError("each input hydrogen must have exactly one heavy-atom parent")
            parent = parents[0]
            output[atom.index] += output[parent] - xyz[parent]
    report = dict(protocol=PROTOCOL, method="deterministic_bounded_geometric_projection",
                  trained_decoder=False, uses_reference_coordinates=False,
                  coordinate_unit="nm", objective_unit="dimensionless", config=asdict(c),
                  openmm_version=openmm.__version__,
                  candidate_xyz_sha256=hashlib.sha256(xyz.astype("<f8").tobytes()).hexdigest(),
                  projected_xyz_sha256=hashlib.sha256(output.astype("<f8").tobytes()).hexdigest(),
                  parameterization=parameter_audit, input_atom_count=len(atoms), heavy_atom_count=len(heavy),
                  hydrogen_coordinates="translated_with_heavy_parent; reprepare_before_formal_scoring",
                  constraint_counts=dict(bonds=len(constraints.bonds), angles=len(constraints.angles),
                                         chirals=len(constraints.chirals), nonbonded_pairs=len(constraints.pairs)),
                  repulsion_exclusions="graph distances 1, 2 and 3", before=before, after=after,
                  accepted=accepted, optimizer_success=bool(result.success),
                  optimizer_status=int(result.status), optimizer_message=str(result.message),
                  iterations=int(result.nit), function_evaluations=int(result.nfev),
                  displacement_rms_nm=float(np.sqrt(np.mean(displacement ** 2))),
                  displacement_max_nm=float(np.max(displacement, initial=0.0)),
                  bound_active_coordinate_count=int(np.count_nonzero(
                      np.abs(projected - candidate) >= half_width - 1e-9)),
                  displacement_bound="per-coordinate box max_displacement_nm/sqrt(3); Euclidean bound guaranteed",
                  coincident_pair_count=len(coincident),
                  limitations=["soft penalties do not guarantee complete chemical validity",
                               "does not impose peptide cis/trans or ring planarity",
                               "formal ff14SB+GBn2 energy is evaluated separately"])
    return ChemicalProjectionResult(output, report)
