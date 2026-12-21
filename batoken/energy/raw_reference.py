"""Reference potentials from original experimental mmCIF coordinates.

No codec, target edit, reconstructed geometry or candidate is accepted here.
This is a protein-subsystem single-point potential, not an experimental free
energy. Generated candidates must continue to be scored on THEIR coordinates.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np

from ..protonation import Protonation
from ..protonation_states import STATES
from .connections18 import CONNECTION_PROTOCOL, ConnectionNormalizationError, normalize_disulfides
from .preparation18 import (PREPARATION_PROTOCOL, EnergyPreparationFailure,
                            prepare_hydrogens, validate_formal_state)
from .protein17 import FORCEFIELD_FILES, PreparedProteinScorer, ProteinEnergyConfig

COORDINATE_SOURCE = "original_experimental_mmcif"
SCHEMA = "raw_reference_energy_v1"
TERMS = ("HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce",
         "NonbondedForce", "CustomGBForce")
FEATURE_NAMES = tuple(n + "_kj_mol_per_atom" for n in TERMS) + ("log1p_all_atom_count",)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def select_source(meta, role):
    """Access only the selected side; AFTER chains include the incoming partner."""
    if role not in {"before", "after"}:
        raise ValueError("reference role must be before or after")
    parts = str(meta["key"]).split("|")
    if len(parts) != 3 or parts[0] not in {"mutate", "protonate", "bind_partner"}:
        raise ValueError("invalid three-action key")
    side = 0 if role == "before" else 1
    pdb_id, chains = parts[side + 1], list(meta["chains"][side])
    if not pdb_id or Path(pdb_id).name != pdb_id or pdb_id in {".", ".."}:
        raise ValueError("invalid structure identifier")
    if not chains or any(not isinstance(c, str) or not c for c in chains) or len(set(chains)) != len(chains):
        raise ValueError("selected chains must be distinct nonempty strings")
    return pdb_id, chains


def unsupported(code, details):
    raise EnergyPreparationFailure(code, "raw_source_topology", details)


class RawReferenceEnergyPreparer:
    def __init__(self, mmcif_dir, *, platform="Reference", max_atoms=30000):
        import gemmi
        import openmm
        from openmm import app
        self.mmcif_dir = Path(mmcif_dir)
        self.platform, self.max_atoms = platform, int(max_atoms)
        if self.max_atoms <= 0:
            raise ValueError("max_atoms must be positive")
        self.ff = app.ForceField(*FORCEFIELD_FILES)
        self.protocol = dict(
            schema=SCHEMA, coordinates=COORDINATE_SOURCE,
            selection="first model; selected polymer chains; Gemmi first alternate conformer",
            heavy_coordinates="exact observed positions; no encode/decode or minimization",
            chemistry="explicit supplied microstates; original residue/element identities; no MSE conversion",
            missing_residues="complete entity sequence required; no imputed loops or gap termini",
            missing_atoms="only OXT at sequence-proven C terminus may be added; additions audited separately",
            termini="conventional charged AMBER N/C termini",
            bonds="official residue bonds; adjacent source C-N <=2 A; explicit selected disulfides",
            microstate_labels="provided explicitly; prediction/fallback provenance retained; no new default labels",
            source_scope="selected protein subsystem; excludes water/ions/nonpolymers outside the transition-model chains",
            hydrogen_preparation=PREPARATION_PROTOCOL, connections=CONNECTION_PROTOCOL,
            forcefield_files=list(FORCEFIELD_FILES),
            forcefield_sha256={n: file_hash(Path(app.__file__).parent / "data" / n) for n in FORCEFIELD_FILES},
            platform=platform, max_atoms=self.max_atoms, openmm_version=openmm.__version__,
            gemmi_version=gemmi.__version__, feature_names=list(FEATURE_NAMES))
        self.protocol_fingerprint = json_hash(self.protocol)

    def prepare_heavy(self, meta, role, protonation: Protonation, *, microstate_provenance):
        """Build official topology while copying observed heavy XYZ verbatim."""
        import gemmi
        from openmm import app, unit
        if not isinstance(protonation, Protonation):
            raise TypeError("explicit Protonation labels required")
        pdb_id, chains = select_source(meta, role)
        path = self.mmcif_dir / f"{pdb_id}.cif.gz"
        source_sha = file_hash(path)  # Missing files are infrastructure errors, not masked chemistry.
        expected = dict(pdb_id=pdb_id, chains=chains, source_sha256=source_sha,
                        labels_sha256=json_hash(protonation.to_json()))
        if any(microstate_provenance.get(k) != v for k, v in expected.items()):
            raise ValueError("microstate provenance does not match selected raw source and labels")
        block = gemmi.cif.read(str(path)).sole_block()
        structure = gemmi.make_structure_from_block(block)
        # mmCIF may interleave polymer/nonpolymer records of the same auth chain.
        # Match gemmi.read_structure's default before selecting its polymer.
        structure.merge_chain_parts()
        structure.setup_entities()
        if not len(structure):
            unsupported("missing_source_model", {})
        connection_audit = {}
        try:
            disulfides = normalize_disulfides(block, structure, chains, audit=connection_audit)
        except ConnectionNormalizationError as exc:
            unsupported("source_disulfide_unsupported", {"reason": str(exc), "audit": connection_audit})
        # Other explicit covalent connections cannot silently be dropped.
        for conn in structure.connections:
            if conn.type == gemmi.ConnectionType.Covale and (
                    conn.partner1.chain_name in chains or conn.partner2.chain_name in chains):
                unsupported("other_source_covalent_connection", {"connection": conn.name})
        structure.remove_hydrogens()
        structure.remove_alternative_conformations()
        top = app.Topology()
        positions, observed_xyz, observed_indices, observed_identity = [], [], [], []
        variants, mapping, terminal_added, residue_atoms = [], [], [], {}
        residue_labels = {}
        for cname in chains:
            matches = [c for c in structure[0] if c.name == cname]
            if len(matches) != 1:
                unsupported("missing_or_ambiguous_source_chain", {"chain": cname})
            polymer = matches[0].get_polymer()
            entity = structure.get_entity_of(polymer)
            if entity is None or not entity.full_sequence or not len(polymer):
                unsupported("missing_source_sequence", {"chain": cname})
            if [r.label_seq for r in polymer] != list(range(1, len(entity.full_sequence) + 1)):
                unsupported("incomplete_source_polymer", {"chain": cname, "observed": len(polymer),
                                                          "sequence_length": len(entity.full_sequence)})
            if len(polymer) < 2:
                unsupported("single_residue_chain", {"chain": cname})
            chain = top.addChain(cname)
            previous_c = None
            for index, residue in enumerate(polymer):
                rk = (cname, int(residue.seqid.num), residue.seqid.icode.strip())
                if rk in residue_atoms:
                    unsupported("duplicate_residue_identity", {"residue": rk})
                component = residue.name
                label = protonation.labels.get(rk, component)
                if component in STATES:
                    if rk not in protonation.labels or label not in STATES[component]:
                        unsupported("missing_or_invalid_microstate", {"residue": rk, "component": component})
                elif label != component:
                    unsupported("microstate_component_conflict", {"residue": rk, "component": component, "label": label})
                terminal = "N" if index == 0 else ("C" if index == len(polymer) - 1 else "")
                ff_name = terminal + label
                if ff_name not in self.ff._templates:
                    unsupported("official_template_unavailable", {"residue": rk, "template": ff_name})
                ft = self.ff._templates[ff_name]
                expected_atoms = {a.name: a.element.symbol for a in ft.atoms if a.element.symbol != "H"}
                source_atoms = list(residue)
                actual = {a.name: a.element.name for a in source_atoms}
                if len(actual) != len(source_atoms):
                    unsupported("ambiguous_atom_identity", {"residue": rk})
                missing, extra = set(expected_atoms) - set(actual), set(actual) - set(expected_atoms)
                can_add_oxt = terminal == "C" and missing == {"OXT"} and not extra
                if (missing or extra) and not can_add_oxt:
                    unsupported("official_heavy_atom_mismatch", {"residue": rk, "missing": sorted(missing), "extra": sorted(extra)})
                if any(actual[n] != expected_atoms[n] for n in actual):
                    unsupported("official_element_mismatch", {"residue": rk})
                rr = top.addResidue(component, chain, id=str(rk[1]), insertionCode=rk[2])
                amap, xyz = {}, {}
                for a in source_atoms:
                    p = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                    if not np.isfinite(p).all():
                        unsupported("nonfinite_raw_coordinate", {"residue": rk, "atom": a.name})
                    aa = top.addAtom(a.name, app.element.get_by_symbol(a.element.name), rr)
                    amap[a.name], xyz[a.name] = aa, p
                    observed_indices.append(aa.index)
                    observed_xyz.append(p)
                    observed_identity.append([*rk, component, a.name, a.element.name])
                    positions.append(p)
                if can_add_oxt:
                    c, o, ca = (xyz[n] for n in ("C", "O", "CA"))
                    u, v = o - c, ca - c
                    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
                    if min(nu, nv) <= 1e-8:
                        unsupported("degenerate_terminal_geometry", {"residue": rk})
                    direction = -(u / nu + v / nv)
                    if np.linalg.norm(direction) < .1:
                        unsupported("degenerate_terminal_geometry", {"residue": rk})
                    amap["OXT"] = top.addAtom("OXT", app.element.oxygen, rr)
                    positions.append(c + 1.25 * direction / np.linalg.norm(direction))
                    terminal_added.append(dict(residue=list(rk), atom="OXT", observed=False,
                                               protocol="planar source-proven carboxylate, 1.25 A"))
                hydrogen_list = []
                for i, j in ft.bonds:
                    a, b = ft.atoms[i], ft.atoms[j]
                    if a.element.symbol == "H":
                        hydrogen_list.append((a.name, b.name))
                    elif b.element.symbol == "H":
                        hydrogen_list.append((b.name, a.name))
                    else:
                        top.addBond(amap[a.name], amap[b.name])
                if previous_c is not None:
                    prev_atom, prev_xyz = previous_c
                    distance = float(np.linalg.norm(prev_xyz - xyz["N"]))
                    if distance > 2.0:
                        unsupported("source_peptide_break", {"residue": rk, "distance_angstrom": distance})
                    top.addBond(prev_atom, amap["N"])
                previous_c = (amap["C"], xyz["C"])
                variants.append(hydrogen_list)
                residue_atoms[rk], residue_labels[rk] = amap, label
                mapping.append(dict(residue=list(rk), component=component, microstate=label, amber_template=ff_name))
        linked = set()
        for a, b in disulfides:
            if residue_labels.get(a) != "CYX" or residue_labels.get(b) != "CYX":
                unsupported("disulfide_microstate_conflict", {"residues": [a, b]})
            top.addBond(residue_atoms[a]["SG"], residue_atoms[b]["SG"])
            linked.update((a, b))
        if {k for k, v in residue_labels.items() if v == "CYX"} != linked:
            unsupported("cyx_without_source_disulfide", {})
        unknown_labels = set(protonation.labels) - set(residue_atoms)
        if unknown_labels:
            unsupported("microstates_outside_selected_polymer", {"residues": sorted(unknown_labels)[:20]})
        if len(positions) > self.max_atoms:
            unsupported("atom_budget_exceeded", {"heavy_atoms": len(positions), "max_atoms": self.max_atoms})
        observed_xyz = np.asarray(observed_xyz, dtype="<f8")
        audit = dict(coordinate_source=COORDINATE_SOURCE, state_role=role, pdb_id=pdb_id, chains=chains,
                     source_sha256=source_sha, source_model=0, source_connections=connection_audit,
                     observed_heavy_atom_count=len(observed_xyz), observed_heavy_indices=observed_indices,
                     observed_heavy_xyz_sha256=hashlib.sha256(observed_xyz.tobytes()).hexdigest(),
                     observed_atom_identity_sha256=json_hash(observed_identity),
                     explicit_microstates=mapping, microstate_provenance=dict(microstate_provenance),
                     microstate_method=protonation.method, microstate_n_predicted=protonation.n_predicted,
                     microstate_n_fallback=protonation.n_fallback, ph=protonation.ph,
                     terminal_atoms_added=terminal_added, heavy_coordinates_relaxed=False,
                     reference_source_fingerprint=json_hash(dict(expected, protocol=self.protocol_fingerprint)))
        return app.Modeller(top, np.asarray(positions) * unit.angstrom), variants, audit

    def prepare(self, meta, role, protonation, *, microstate_provenance):
        from openmm import unit
        model, variants, audit = self.prepare_heavy(meta, role, protonation,
                                                   microstate_provenance=microstate_provenance)
        initial = np.asarray(model.positions.value_in_unit(unit.angstrom))
        seed = int(audit["reference_source_fingerprint"][:8], 16)
        py_state, np_state = random.getstate(), np.random.get_state()
        try:
            random.seed(seed)
            np.random.seed(seed)
            model, h_audit = prepare_hydrogens(model, self.ff, variants, platform=self.platform)
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
        heavy = [a.index for a in model.topology.atoms() if a.element.symbol != "H"]
        all_xyz = np.asarray(model.positions.value_in_unit(unit.angstrom))
        if len(all_xyz) > self.max_atoms:
            unsupported("atom_budget_exceeded", {"all_atoms": len(all_xyz), "max_atoms": self.max_atoms})
        delta = float(np.max(np.abs(all_xyz[heavy] - initial)))
        if delta > 1e-7:
            raise RuntimeError("hydrogen preparation moved original heavy coordinates")
        original_indices = audit.pop("observed_heavy_indices")
        if not np.allclose(all_xyz[heavy][original_indices], initial[original_indices], rtol=0., atol=1e-7):
            raise RuntimeError("observed source coordinates changed")
        audit.update(seed=seed, max_heavy_displacement_angstrom=delta,
                     hydrogen_atoms_added=len(all_xyz) - len(initial), hydrogen_preparation=h_audit)
        return model, audit

    def score(self, meta, role, protonation, *, microstate_provenance):
        model, audit = self.prepare(meta, role, protonation, microstate_provenance=microstate_provenance)
        with PreparedProteinScorer(model.topology, model.positions, ProteinEnergyConfig(platform=self.platform),
                                   source_sha256=audit["source_sha256"]) as scorer:
            try:
                raw = scorer.score(task_key=meta["key"], action=meta["key"].split("|")[0])
            except ValueError as exc:
                if str(exc) != "Nonfinite formal energy; candidate is not a successful score":
                    raise
                raise EnergyPreparationFailure("nonfinite_formal_energy", "formal_score", {}) from exc
            audit["formal_quality_audit"] = validate_formal_state(scorer)
        if set(raw["terms_kj_mol"]) != set(TERMS):
            raise ValueError("formal reference force terms changed")
        n = raw["provenance"]["atom_count"]
        features = [raw["terms_kj_mol"][t] / n for t in TERMS] + [float(np.log1p(n))]
        if not np.isfinite(features).all():
            raise EnergyPreparationFailure("nonfinite_energy_features", "formal_score", {})
        return dict(schema=SCHEMA, coordinate_source=COORDINATE_SOURCE, state_role=role,
                    supported=True, reason=None, features=features, atom_count=n,
                    energy_kj_mol=raw["energy_kj_mol"], terms_kj_mol=raw["terms_kj_mol"],
                    energy_source="OpenMM", energy_unit="kJ/mol", preparation=audit,
                    preparation_protocol_fingerprint=self.protocol_fingerprint,
                    formal_score_protocol_fingerprint=raw["protocol_fingerprint"],
                    system_fingerprint=raw["system_fingerprint"],
                    microstate_fingerprint=raw["microstate_fingerprint"])

    def score_or_mask(self, *args, **kwargs):
        # Only named physical/chemical rejections become missing energy. Bugs,
        # missing files and inconsistent source bindings remain fatal.
        try:
            return self.score(*args, **kwargs)
        except ValueError as exc:
            if isinstance(exc, EnergyPreparationFailure):
                failure = exc
            elif str(exc).startswith("Amber ff14SB/GBn2 parameterization failed;"):
                failure = EnergyPreparationFailure("official_parameterization", "parameterization",
                                                   {"reason": str(exc)[:1200]})
            else:
                raise
            return self._masked(failure, args, kwargs)

    def _masked(self, exc, args, kwargs):
        role = args[1] if len(args) >= 2 else kwargs["role"]
        return dict(schema=SCHEMA, coordinate_source=COORDINATE_SOURCE, state_role=role,
                    supported=False, features=[0.] * len(FEATURE_NAMES), reason=str(exc),
                    preparation_protocol_fingerprint=self.protocol_fingerprint,
                    failure=dict(code=exc.code, stage=exc.stage, details=exc.details))


def load_raw_reference_records(root, *, role):
    """Validate raw-only provenance; never relabel historical decoded caches."""
    if role not in {"before", "after"}:
        raise ValueError("role must be before or after")
    root = Path(root)
    m = json.loads((root / "manifest.json").read_text())
    if (m.get("schema") != "raw_reference_cache_v1" or m.get("status") != "complete"
            or m.get("coordinate_source") != COORDINATE_SOURCE or m.get("reference_schema") != SCHEMA
            or m.get("features_order") != list(FEATURE_NAMES) or role not in m.get("roles", [])):
        raise ValueError("expected complete original-coordinate reference cache with requested role")
    if json_hash(m["protocol"]) != m["protocol_fingerprint"]:
        raise ValueError("reference protocol fingerprint mismatch")
    if file_hash(root / "records.jsonl") != m["records_sha256"]:
        raise ValueError("reference record checksum mismatch")
    rows, seen = {}, set()
    for line in (root / "records.jsonl").read_text().splitlines():
        r = json.loads(line)
        identity = (r["key"], r["state_role"])
        if identity in seen:
            raise ValueError("duplicate reference key/role")
        seen.add(identity)
        if (r.get("schema") != SCHEMA or r.get("coordinate_source") != COORDINATE_SOURCE
                or r["state_role"] not in m["roles"]
                or r.get("preparation_protocol_fingerprint") != m["protocol_fingerprint"]):
            raise ValueError("mixed reference coordinate/protocol provenance")
        f = np.asarray(r["features"], dtype=float)
        if (type(r["supported"]) is not bool or f.shape != (len(FEATURE_NAMES),)
                or not np.isfinite(f).all() or (not r["supported"] and np.any(f != 0))):
            raise ValueError("invalid reference features or support mask")
        if r["state_role"] == role:
            rows[r["key"]] = r
    if len(seen) != m["n_records"] or len(seen) != m["n_scheduled"]:
        raise ValueError("reference cache denominator mismatch")
    keys = {k for k, _ in seen}
    if seen != {(k, rr) for k in keys for rr in m["roles"]}:
        raise ValueError("incomplete paired reference roles")
    return rows
