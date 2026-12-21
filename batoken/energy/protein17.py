"""Official Amber ff14SB + GBn2 single-point protein scoring.

Inputs MUST already be prepared, complete, all-atom protein systems. This module
does not add/delete atoms, choose protonation, repair geometry, minimize, or
silently fall back to another force field. The result is an implicit-solvent
conformational potential, NOT binding free energy or experimental ddG. All atoms
in the input system interact, including atoms on different partner chains.

OpenMM is an optional dependency; an absent engine is a hard error on use.
"""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np


FORCEFIELD_FILES = ("amber14/protein.ff14SB.xml", "implicit/gbn2.xml")


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _openmm():
    try:
        import openmm
        from openmm import app, unit
    except ImportError as exc:
        raise RuntimeError("protein scoring requires OpenMM; no simplified-energy fallback is permitted") from exc
    return openmm, app, unit


@dataclass(frozen=True)
class ProteinEnergyConfig:
    platform: str = "Reference"
    solute_dielectric: float = 1.0
    solvent_dielectric: float = 78.5
    implicit_solvent_kappa_per_nm: float = 0.0

    def __post_init__(self):
        if self.platform not in {"Reference", "CPU", "CUDA", "OpenCL"}:
            raise ValueError("Explicit supported OpenMM platform required")
        for key in ("solute_dielectric", "solvent_dielectric", "implicit_solvent_kappa_per_nm"):
            value = getattr(self, key)
            if isinstance(value, bool) or not np.isfinite(value):
                raise ValueError(f"{key} must be finite")
            if value < 0 or (key != "implicit_solvent_kappa_per_nm" and value == 0):
                raise ValueError(f"{key} is outside its domain")


def topology_identity(topology) -> dict:
    atoms = list(topology.atoms())
    if not atoms:
        raise ValueError("Empty topology")
    if any(a.element is None for a in atoms):
        raise ValueError("Every atom must have an explicit chemical element")
    identity = [dict(index=a.index, name=a.name, element=a.element.symbol,
                     residue_index=a.residue.index, residue_name=a.residue.name,
                     residue_id=str(a.residue.id), insertion_code=a.residue.insertionCode,
                     chain_index=a.residue.chain.index, chain_id=a.residue.chain.id)
                for a in atoms]
    unique = {(a.residue.index, a.name) for a in atoms}
    if len(unique) != len(atoms):
        raise ValueError("Duplicate atom names in a residue; resolve alternate conformers first")
    bonds = sorted((min(a.index, b.index), max(a.index, b.index), str(getattr(bond, "type", None)),
                    getattr(bond, "order", None)) for bond in topology.bonds() for a, b in [bond])
    return dict(atoms=identity, bonds=bonds)


def _positions(value, count):
    # np.asarray(Quantity) silently discards its unit, so convert BEFORE NumPy.
    if hasattr(value, "value_in_unit"):
        _, _, unit = _openmm()
        try:
            value = value.value_in_unit(unit.angstrom)
        except (TypeError, ValueError) as exc:
            raise ValueError("Coordinate quantities must have length units") from exc
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Coordinates must be a finite N x 3 array in angstrom") from exc
    if result.shape != (count, 3) or not np.isfinite(result).all():
        raise ValueError("Coordinates must be a finite N x 3 array in angstrom")
    return np.array(result, copy=True)


def load_prepared_structure(path):
    """Read one explicit model; unresolved alternate conformers are rejected."""
    _, app, _ = _openmm()
    path = Path(path)
    raw = path.read_text()
    if path.suffix.lower() in {".cif", ".mmcif"}:
        # Use the same bundled parser as PDBxFile to audit alternate locations.
        from openmm.app.internal.pdbx.reader.PdbxReader import PdbxReader
        blocks = []
        PdbxReader(io.StringIO(raw)).read(blocks)
        if len(blocks) != 1 or blocks[0].getObj("atom_site") is None:
            raise ValueError("Exactly one atom_site data block is required")
        table = blocks[0].getObj("atom_site")
        source_atom_count = len(table.getRowList())
        column = table.getAttributeIndex("label_alt_id")
        if column >= 0 and any(row[column] not in {".", "?", ""} for row in table.getRowList()):
            raise ValueError("Resolve alternate conformers before formal scoring")
        loaded = app.PDBxFile(io.StringIO(raw))
    elif path.suffix.lower() in {".pdb", ".ent"}:
        source_atom_count = sum(line[:6] in {"ATOM  ", "HETATM"} for line in raw.splitlines())
        if any(line[:6] in {"ATOM  ", "HETATM"} and line[16:17].strip() for line in raw.splitlines()):
            raise ValueError("Resolve alternate conformers before formal scoring")
        loaded = app.PDBFile(io.StringIO(raw))
    else:
        raise ValueError("Use an uncompressed prepared .pdb or .cif file")
    if loaded.getNumFrames() != 1:
        raise ValueError("Exactly one explicitly selected structural model is required")
    if source_atom_count != loaded.topology.getNumAtoms():
        raise ValueError("Parser did not preserve every atom record; resolve duplicate/ambiguous atoms first")
    return loaded, hashlib.sha256(path.read_bytes()).hexdigest()


class PreparedProteinScorer:
    """Score conformations of ONE fixed, fully parameterized chemical state.

    Unitless arrays are in angstrom; length Quantities are explicitly converted.
    Coordinates must follow atom_order. A different
    mutation/protonation/partner composition needs a new scorer and is not
    directly energy-comparable to this system.
    """

    def __init__(self, topology, coordinates_angstrom, config=None, *, source_sha256=None):
        self.config = config or ProteinEnergyConfig()
        if not isinstance(self.config, ProteinEnergyConfig):
            raise TypeError("config must be ProteinEnergyConfig")
        mm, app, unit = _openmm()
        self._mm, self._unit = mm, unit
        self.identity = topology_identity(topology)
        self.atom_order_sha256 = _hash(self.identity["atoms"])
        self.topology_sha256 = _hash(self.identity)
        self.positions = _positions(coordinates_angstrom, len(self.identity["atoms"]))
        if not any(a["element"] == "H" for a in self.identity["atoms"]):
            raise ValueError("Prepared all-atom input with explicit hydrogens is required")
        data = Path(app.__file__).resolve().parent / "data"
        self.forcefield_sha256 = {name: hashlib.sha256((data / name).read_bytes()).hexdigest()
                                 for name in FORCEFIELD_FILES}
        ff = app.ForceField(*FORCEFIELD_FILES)
        try:
            self.system = ff.createSystem(
                topology, nonbondedMethod=app.NoCutoff, constraints=None,
                rigidWater=False, removeCMMotion=False,
                soluteDielectric=self.config.solute_dielectric,
                solventDielectric=self.config.solvent_dielectric,
                implicitSolventKappa=self.config.implicit_solvent_kappa_per_nm)
        except Exception as exc:
            raise ValueError("Amber ff14SB/GBn2 parameterization failed; input must have complete "
                             "atoms, explicit microstate and supported components. No repair or "
                             f"component deletion was performed: {exc}") from exc
        allowed = {"HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce",
                   "NonbondedForce", "CustomGBForce"}
        self.force_groups = []
        for index, force in enumerate(self.system.getForces()):
            name = force.__class__.__name__
            if name not in allowed or index >= 32:
                raise ValueError(f"Unexpected force term in fixed protocol: {name}")
            force.setForceGroup(index)
            self.force_groups.append((index, name))
        names = {name for _, name in self.force_groups}
        if not {"NonbondedForce", "CustomGBForce"}.issubset(names):
            raise ValueError("Official nonbonded and implicit-solvent terms must both exist")
        nonbonded = next(f for f in self.system.getForces() if isinstance(f, mm.NonbondedForce))
        charges = [float(nonbonded.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge))
                   for i in range(self.system.getNumParticles())]
        self.microstate_fingerprint = _hash(dict(topology=self.identity, charges_e=charges))
        self.system_xml_sha256 = hashlib.sha256(mm.XmlSerializer.serialize(self.system).encode()).hexdigest()
        self.protocol = dict(openmm_version=mm.__version__, forcefield_sha256=self.forcefield_sha256,
                             configuration=asdict(self.config), nonbonded_method="NoCutoff",
                             constraints="none", preparation="caller_prepared_raw_singlepoint",
                             minimized=False, atoms_added=0, atoms_deleted=0)
        self.protocol_fingerprint = _hash(self.protocol)
        self.system_fingerprint = _hash(dict(system_xml=self.system_xml_sha256,
                                            topology=self.topology_sha256,
                                            openmm=mm.__version__, forcefields=self.forcefield_sha256,
                                            protocol=asdict(self.config)))
        self.provenance = dict(openmm_version=mm.__version__, platform=self.config.platform,
                               forcefield_sha256=self.forcefield_sha256,
                               topology_sha256=self.topology_sha256,
                               system_xml_sha256=self.system_xml_sha256,
                               source_sha256=source_sha256,
                               protocol=asdict(self.config), nonbonded_method="NoCutoff",
                               constraints="none", minimized=False, atoms_added=0, atoms_deleted=0,
                               net_charge_e=float(sum(charges)), atom_count=len(charges),
                               atom_order=self.identity["atoms"])
        self.provenance["scoring_protocol"] = self.protocol
        self.provenance["preparation_audit"] = (
            "Caller-prepared input only; a production exporter must add its own preparation fingerprint")
        self.integrator = mm.VerletIntegrator(0.001 * unit.picosecond)
        self.context = mm.Context(self.system, self.integrator,
                                  mm.Platform.getPlatformByName(self.config.platform))

    @classmethod
    def from_file(cls, path, config=None):
        loaded, source_hash = load_prepared_structure(path)
        _, _, unit = _openmm()
        return cls(loaded.topology, loaded.positions.value_in_unit(unit.angstrom), config,
                   source_sha256=source_hash)

    def score(self, *, task_key=None, action=None):
        return self.score_coordinates(self.positions, atom_order_sha256=self.atom_order_sha256,
                                      task_key=task_key, action=action)

    def score_file(self, path, *, task_key=None, action=None):
        loaded, source_hash = load_prepared_structure(path)
        if _hash(topology_identity(loaded.topology)) != self.topology_sha256:
            raise ValueError("Candidate topology/microstate/atom order differs from reference system")
        output = self.score_coordinates(loaded.positions.value_in_unit(self._unit.angstrom),
                                        atom_order_sha256=self.atom_order_sha256,
                                        task_key=task_key, action=action)
        output["candidate_source_sha256"] = source_hash
        return output

    def score_coordinates(self, coordinates_angstrom, *, atom_order_sha256, task_key=None, action=None):
        if self.context is None:
            raise RuntimeError("Scorer is closed")
        if atom_order_sha256 != self.atom_order_sha256:
            raise ValueError("Explicit atom order fingerprint must match the parameterized system")
        if action is not None and action not in {"mutate", "protonate", "bind_partner"}:
            raise ValueError("protein scorer supports only transition-model actions")
        xyz = _positions(coordinates_angstrom, len(self.positions))
        self.context.setPositions(xyz * self._unit.angstrom)
        total = float(self.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
            self._unit.kilojoule_per_mole))
        terms = {}
        for group, name in self.force_groups:
            value = float(self.context.getState(getEnergy=True, groups=1 << group).getPotentialEnergy().value_in_unit(
                self._unit.kilojoule_per_mole))
            terms[name] = terms.get(name, 0.0) + value
        if not np.isfinite(total) or not all(np.isfinite(x) for x in terms.values()):
            raise ValueError("Nonfinite formal energy; candidate is not a successful score")
        if not np.isclose(sum(terms.values()), total, rtol=1e-10, atol=1e-5):
            raise RuntimeError("Official force-group sum does not reproduce total energy")
        return dict(schema="batoken_protein_energy17_v1", status="ok", task_key=task_key, action=action,
                    energy_source="OpenMM", energy_unit="kJ/mol", energy_kj_mol=total,
                    terms_kj_mol=terms, system_fingerprint=self.system_fingerprint,
                    microstate_fingerprint=self.microstate_fingerprint,
                    protocol_fingerprint=self.protocol_fingerprint,
                    atom_order_sha256=self.atom_order_sha256,
                    coordinates_sha256=_hash(xyz.tolist()), provenance=self.provenance,
                    scope="Amber ff14SB + GBn2/ACE single-point conformational potential",
                    limitations=["not binding free energy or experimental ddG",
                                 "not comparable across different topology, protonation or composition",
                                 "fixed explicit input microstate; no pH/proton chemical potential model",
                                 "NonbondedForce includes official Coulomb and Lennard-Jones terms",
                                 "no automatic atom repair, component deletion or minimization",
                                 "token-to-coordinate correspondence must be verified by a separate exporter"])

    def close(self):
        self.context = None
        self.integrator = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def same_state_energy_difference(candidate, reference):
    """Return potential difference only for matching prepared chemical systems."""
    expected = {"schema": "batoken_protein_energy17_v1", "energy_source": "OpenMM", "energy_unit": "kJ/mol"}
    energies = []
    for record in (candidate, reference):
        for key, required in expected.items():
            if record.get(key) != required:
                raise ValueError(f"Unsupported formal energy record: {key} must be {required}")
        if record.get("status") != "ok":
            raise ValueError("Both formal energies must be successful")
        value = record.get("energy_kj_mol")
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError("Formal energy must be a finite real number, not a boolean")
        try:
            value = float(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError("Formal energy must be a finite real number") from exc
        if not np.isfinite(value):
            raise ValueError("Formal energy must be a finite real number")
        energies.append(value)
    for key in ("system_fingerprint", "microstate_fingerprint", "protocol_fingerprint"):
        value = candidate.get(key)
        if (not isinstance(value, str) or len(value) != 64 or
                any(c not in "0123456789abcdef" for c in value) or value != reference.get(key)):
            raise ValueError(f"Energy comparison is incompatible: {key}")
    delta = energies[0] - energies[1]
    if not np.isfinite(delta):
        raise ValueError("Energy difference must be finite")
    return delta
