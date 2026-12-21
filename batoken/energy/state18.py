"""Input-only, source-audited transition-model energy-state preparation.

The min-depth token order is NOT polymer order. Original BEFORE mmCIF is used
only to recover chemical identity/connectivity. Re-encoding must reproduce the
before tokens exactly; the scored heavy coordinates are the decoded tokens.
No AFTER file, coordinate, action target, or supervision is read here.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np

from ..code.codec import Codec, CodecConfig
from ..tiles.dictionary import TileDictionary
from ..world.dataset import load_chains
from .protein17 import PreparedProteinScorer, ProteinEnergyConfig, FORCEFIELD_FILES
from .preparation18 import (EnergyPreparationFailure, PREPARATION_PROTOCOL,
                            prepare_hydrogens, validate_formal_state)
from .connections18 import (CONNECTION_PROTOCOL, ConnectionNormalizationError,
                            normalize_disulfides)

TERMS = ("HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce", "NonbondedForce", "CustomGBForce")
FEATURE_NAMES = tuple(x + "_kj_mol_per_atom" for x in TERMS) + ("log1p_all_atom_count",)
BEFORE_HASH_DEFINITION = "sha256_little_endian_int64_before_tokens_including_bos_excluding_first_sep"
PROTOCOL = {
    "schema": "energy18_before_preparation_v4",
    "coordinates": "decoded_before_tokens; original before mmCIF supplies audited topology mapping",
    "source_mapping": "exact re-encoding including microstate, atom/template naming and k/kt",
    "polymer_connectivity": "complete source label_seq 1..full_sequence length; consecutive source C-N links <=2A",
    "disulfides": "explicit source mmCIF struct_conn only, matching CYX token labels",
    "connection_normalization": CONNECTION_PROTOCOL,
    "heavy_atoms": "all token atoms preserved; only missing OXT at source-proven C terminus is added",
    "hydrogens": "explicit official ff14SB names/bonds; geometry-only fixed-heavy placement; audited before unchanged formal single-point scoring",
    "hydrogen_preparation": PREPARATION_PROTOCOL,
    "termini": "declared conventional charged AMBER N/C termini; experimental terminal protonation is not inferred",
    "heavy_coordinate_relaxation": False,
    "solvent": "GBn2/ACE, dielectric 1/78.5, kappa 0 per nm",
    "output": "official five force-group energies per all-atom count + log1p atom count",
    "experimental_interpretation": "protein-input subsystem potential; not full crystal or experimental free energy",
}


class UnsupportedBeforeState(ValueError):
    """Explicit missing chemical/parameter support; retained as a masked sample."""


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def before_token_hash(tokens, target_start, sep_id):
    prefix = np.asarray(tokens)[:int(target_start)]
    positions = np.flatnonzero(prefix == sep_id)
    if len(positions) != 2 or positions[0] < 3:
        raise ValueError("transition prefix must contain exactly two separators")
    return hashlib.sha256(np.asarray(prefix[:positions[0]], dtype="<i8").tobytes()).hexdigest()


def parse_before(codec, tokens, target_start):
    # Only the prefix slice is consumed; target/after token values are ignored.
    prefix = np.asarray(tokens)[:int(target_start)]
    sep = codec.vocab.id("sep")
    h = before_token_hash(prefix, len(prefix), sep)
    stop = int(np.flatnonzero(prefix == sep)[0])
    ids = [int(x) for x in prefix[:stop]] + [codec.vocab.id("eos")]
    return codec.vocab.parse(ids), ids, h


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _source_evidence(path, chains, *, audit=None):
    import gemmi
    block = gemmi.cif.read(str(path)).sole_block()
    st = gemmi.make_structure_from_block(block)
    st.setup_entities()
    try:
        disulfides = normalize_disulfides(block, st, chains, audit=audit)
    except ConnectionNormalizationError as exc:
        raise UnsupportedBeforeState(str(exc)) from exc
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    if not len(st):
        raise UnsupportedBeforeState("source has no structural model")
    evidence = {}
    for name in chains:
        try:
            chain = st[0][name]
        except (KeyError, IndexError, ValueError) as exc:
            raise UnsupportedBeforeState("source before chain missing") from exc
        polymer = chain.get_polymer()
        entity = st.get_entity_of(polymer)
        if entity is None or not entity.full_sequence or not len(polymer):
            raise UnsupportedBeforeState("source polymer sequence/terminal evidence missing")
        label = [r.label_seq for r in polymer]
        if label != list(range(1, len(entity.full_sequence) + 1)):
            raise UnsupportedBeforeState("incomplete source polymer; do not invent chain termini at missing residues")
        keys = [(name, int(r.seqid.num), r.seqid.icode.strip()) for r in polymer]
        if len(set(keys)) != len(keys):
            raise UnsupportedBeforeState("ambiguous source residue identifiers")
        evidence[name] = keys
    return evidence, disulfides


class BeforeEnergyPreparer:
    def __init__(self, dictionary, codec_config, mmcif_dir, *, platform="Reference", max_atoms=30000):
        import openmm
        from openmm import app
        self.dictionary = TileDictionary.load(dictionary)
        self.cfg = CodecConfig.from_yaml(codec_config)
        self.codec = Codec(self.dictionary, self.cfg)
        self.mmcif_dir = Path(mmcif_dir)
        self.platform, self.max_atoms = platform, int(max_atoms)
        if self.max_atoms <= 0:
            raise ValueError("max_atoms must be positive")
        self.ff = app.ForceField(*FORCEFIELD_FILES)
        self.dictionary_sha256 = digest_file(dictionary)
        self.codec_config_sha256 = digest_file(codec_config)
        ff_data = Path(app.__file__).resolve().parent / "data"
        forcefield_sha256 = {name: digest_file(ff_data / name) for name in FORCEFIELD_FILES}
        self.protocol = dict(PROTOCOL, platform=platform, max_atoms=self.max_atoms,
                             dictionary_sha256=self.dictionary_sha256, codec_config_sha256=self.codec_config_sha256,
                             openmm_version=openmm.__version__, forcefield_sha256=forcefield_sha256)
        self.protocol_fingerprint = _json_hash(self.protocol)

    def _map_source(self, state, ids, path, chains):
        source = load_chains(path, chains)
        cfg = CodecConfig.from_dict({**self.cfg.to_dict(), "torsion_levels": state.k_torsion})
        codec = Codec(self.dictionary, cfg)
        preliminary = codec.encode(source, k=state.k)
        if preliminary.tiling.uncovered.size:
            raise UnsupportedBeforeState("before source has atoms not represented by the input codec")
        if len(preliminary.code.entities) != len(state.entities):
            raise UnsupportedBeforeState("before entity identity cannot be mapped to source")
        labels = {}
        for ei, (encoded, target) in enumerate(zip(preliminary.code.entities, state.entities)):
            if target.kind != "protein" or encoded.kind != "protein" or len(encoded.tiles) != len(target.tiles):
                raise UnsupportedBeforeState("only complete protein input entities supported")
            for pos, (a, b) in enumerate(zip(encoded.tiles, target.tiles)):
                da, db = self.dictionary[a.template], self.dictionary[b.template]
                if da.base_name != db.base_name:
                    raise UnsupportedBeforeState("source-to-token template variant mapping differs")
                tile = preliminary.tiling.tiles[preliminary.serial_tiles[ei][pos]]
                j = int(tile.atoms[0])
                key = (source.chain_ids[j], int(source.res_ids[j]), source.ins_codes[j])
                if db.protonation:
                    labels[key] = db.protonation
        source.protonation = labels
        encoded = codec.encode(source, k=state.k)
        if list(encoded.tokens) != list(ids):
            raise UnsupportedBeforeState("exact source-before re-encoding mismatch; no guessed atom mapping")
        return source, encoded, codec.decode(state)

    def prepare(self, tokens, target_start, meta):
        import openmm as mm
        from openmm import app, unit
        state, ids, before_hash = parse_before(self.codec, tokens, target_start)
        # Only identity and BEFORE chains are selected from metadata.
        key = str(meta["key"])
        pieces = key.split("|")
        if len(pieces) != 3 or pieces[0] not in {"mutate", "protonate", "bind_partner"}:
            raise ValueError("invalid transition key")
        before_id = pieces[1]
        chains = list(meta["chains"][0])
        if not chains or len(set(chains)) != len(chains):
            raise ValueError("before chains must be distinct and nonempty")
        path = self.mmcif_dir / f"{before_id}.cif.gz"
        if not path.is_file():
            raise FileNotFoundError(f"BEFORE mmCIF missing: {path}")
        connection_audit = {}
        evidence, disulfides = _source_evidence(path, chains, audit=connection_audit)
        source, encoded, dec = self._map_source(state, ids, path, chains)
        tiling = encoded.tiling
        # Source order gives chemical topology; decoded order gives coordinates.
        source_to_dec = {}
        template_by_source = {}
        global_i = 0
        for ei, serial in enumerate(encoded.serial_tiles):
            for g in serial:
                source_to_dec[g] = global_i
                template_by_source[g] = self.dictionary[dec.tile_templates[global_i]]
                global_i += 1
        if sum(t.n_atoms for t in template_by_source.values()) != len(dec.coords):
            raise UnsupportedBeforeState("not all input heavy atoms were mapped")
        top = app.Topology()
        positions, variants, mapped_keys, terminal_added = [], [], [], []
        atoms, residues, key_to_g = {}, {}, {}
        for entity in tiling.entities:
            if entity.kind != "protein":
                raise UnsupportedBeforeState("nonprotein input entity has no declared formal parameters")
            chain = top.addChain(entity.chain)
            observed_keys = []
            for index, g in enumerate(entity.tiles):
                tile = tiling.tiles[g]
                t = template_by_source[g]
                j = int(tile.atoms[0])
                rk = (source.chain_ids[j], int(source.res_ids[j]), source.ins_codes[j])
                observed_keys.append(rk)
                key_to_g[rk] = g
                if t.kind != "residue":
                    raise UnsupportedBeforeState("non-residue protein template")
                label = t.protonation or t.component
                if t.component in {"HIS", "ASP", "GLU", "LYS", "CYS", "TYR"} and not t.protonation:
                    raise UnsupportedBeforeState("input titratable residue lacks an explicit microstate")
                terminal = "N" if index == 0 else ("C" if index == len(entity.tiles)-1 else "")
                if len(entity.tiles) < 2:
                    raise UnsupportedBeforeState("single-residue chain has no declared dual-terminal protocol")
                ff_name = terminal + label
                if ff_name not in self.ff._templates:
                    raise UnsupportedBeforeState(f"official ff14SB template unavailable: {ff_name}")
                ft = self.ff._templates[ff_name]
                residue = top.addResidue(t.component, chain, id=str(rk[1]), insertionCode=rk[2])
                residues[g] = residue
                xyz = dec.coords[dec.tile_slices[source_to_dec[g]]]
                amap = {}
                for local, (name, element, p) in enumerate(zip(t.atom_names, t.elements, xyz)):
                    if element == "H":
                        raise UnsupportedBeforeState("codec state must contain heavy atoms only")
                    atom = top.addAtom(name, app.element.get_by_symbol(element), residue)
                    amap[name] = atom
                    atoms[(g, local)] = atom
                    positions.append(p)
                for a, b in t.bonds:
                    top.addBond(atoms[g, a], atoms[g, b])
                expected_heavy = {a.name for a in ft.atoms if a.element.symbol != "H"}
                missing = expected_heavy - set(t.atom_names)
                extra = set(t.atom_names) - expected_heavy
                if terminal == "C" and missing == {"OXT"} and not extra:
                    # Only allowed because complete entity sequence evidence is checked below.
                    if not {"N", "CA", "C", "O"}.issubset(amap):
                        raise UnsupportedBeforeState("C terminus lacks backbone for OXT placement")
                    c, o, ca = (xyz[t.atom_index(n)] for n in ("C", "O", "CA"))
                    u, v = o-c, ca-c
                    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
                    if not np.isfinite([nu, nv]).all() or min(nu, nv) <= 1e-8:
                        raise EnergyPreparationFailure("degenerate_terminal_geometry", "terminal_placement",
                                                       {"residue": list(rk), "reason": "nonfinite or zero terminal bond"})
                    direction = -(u/nu + v/nv)
                    if not np.isfinite(direction).all() or np.linalg.norm(direction) < .1:
                        raise EnergyPreparationFailure("degenerate_terminal_geometry", "terminal_placement",
                                                       {"residue": list(rk), "reason": "degenerate OXT direction"})
                    oxt = c + 1.25 * direction / np.linalg.norm(direction)
                    aa = top.addAtom("OXT", app.element.oxygen, residue)
                    top.addBond(amap["C"], aa)
                    positions.append(oxt)
                    terminal_added.append(dict(residue=rk, atom="OXT", protocol="planar source-proven C-terminal carboxylate, 1.25A"))
                elif missing or extra:
                    raise UnsupportedBeforeState("input heavy atom set differs from official residue template")
                hydrogen_list = []
                for aa, bb in ft.bonds:
                    left, right = ft.atoms[aa], ft.atoms[bb]
                    if left.element.symbol == "H":
                        hydrogen_list.append((left.name, right.name))
                    if right.element.symbol == "H":
                        hydrogen_list.append((right.name, left.name))
                variants.append(hydrogen_list)
                mapped_keys.append(dict(residue=rk, source_tile=g, decoded_tile=source_to_dec[g],
                                         component=t.component, microstate=label, amber_template=ff_name))
            if observed_keys != evidence[entity.chain]:
                raise UnsupportedBeforeState("input residue coverage does not match complete source polymer")
        # Use only bonds observed between adjacent source residues, never the min-depth tree.
        expected_links = sum(len(e.tiles)-1 for e in tiling.entities)
        if len(tiling.inter_bonds) != expected_links:
            raise UnsupportedBeforeState("source has a chain break; do not invent peptide bonds")
        for ga, la, gb, lb in tiling.inter_bonds:
            ta, tb = template_by_source[ga], template_by_source[gb]
            if (ta.atom_names[la], tb.atom_names[lb]) != ("C", "N"):
                raise UnsupportedBeforeState("unsupported cross-residue source bond")
            top.addBond(atoms[ga, la], atoms[gb, lb])
        linked_cyx = set()
        for a, b in disulfides:
            if a not in key_to_g or b not in key_to_g:
                raise UnsupportedBeforeState("disulfide endpoint absent from input")
            ga, gb = key_to_g[a], key_to_g[b]
            ta, tb = template_by_source[ga], template_by_source[gb]
            if ta.protonation != "CYX" or tb.protonation != "CYX":
                raise UnsupportedBeforeState("source disulfide conflicts with input microstate")
            top.addBond(atoms[ga, ta.atom_index("SG")], atoms[gb, tb.atom_index("SG")])
            linked_cyx.update((ga, gb))
        if {g for g, t in template_by_source.items() if t.protonation == "CYX"} != linked_cyx:
            raise UnsupportedBeforeState("CYX input lacks explicit matching source disulfide")
        before_positions = np.asarray(positions, dtype=np.float64)
        if len(before_positions) * 3 > self.max_atoms * 2:
            raise UnsupportedBeforeState("input exceeds declared formal-energy atom budget")
        seed = int(before_hash[:8], 16)
        random.seed(seed)
        np.random.seed(seed)
        model = app.Modeller(top, before_positions * unit.angstrom)
        model, hydrogen_audit = prepare_hydrogens(model, self.ff, variants, platform=self.platform)
        heavy = [a.index for a in model.topology.atoms() if a.element.symbol != "H"]
        all_xyz = model.positions.value_in_unit(unit.angstrom)
        if len(all_xyz) > self.max_atoms:
            raise UnsupportedBeforeState("prepared state exceeds declared formal-energy atom budget")
        if not np.allclose(np.asarray(all_xyz)[heavy], before_positions, rtol=0., atol=1e-7):
            raise RuntimeError("OpenMM hydrogen preparation moved heavy coordinates")
        return model, dict(before_hash=before_hash, before_id=before_id, before_chains=chains,
                           source_before_sha256=digest_file(path), source_model=0,
                           mapping_sha256=_json_hash(mapped_keys), explicit_microstates=mapped_keys,
                           all_input_heavy_atoms_preserved=len(dec.coords), terminal_atoms_added=terminal_added,
                           hydrogen_atoms_added=len(all_xyz)-len(before_positions), seed=seed,
                           hydrogen_preparation=hydrogen_audit,
                           source_connections=connection_audit,
                           source_scope="same selected polymer chains as the transition data; no newly dropped components",
                           outside_task13_context="the transition data omit nonpolymer ligands; not full crystal energy")

    def score(self, tokens, target_start, meta):
        from openmm import unit
        model, prep = self.prepare(tokens, target_start, meta)
        with PreparedProteinScorer(model.topology, model.positions,
                                   ProteinEnergyConfig(platform=self.platform)) as scorer:
            try:
                raw = scorer.score(task_key=meta["key"], action=str(meta["key"]).split("|")[0])
            except ValueError as exc:
                if str(exc) != "Nonfinite formal energy; candidate is not a successful score":
                    raise
                raise EnergyPreparationFailure("nonfinite_formal_energy", "formal_score",
                                               {"error": str(exc)}) from exc
            prep["formal_quality_audit"] = validate_formal_state(scorer)
        count = raw["provenance"]["atom_count"]
        features = [raw["terms_kj_mol"].get(name, 0.) / count for name in TERMS] + [float(np.log1p(count))]
        if not np.isfinite(features).all():
            raise EnergyPreparationFailure("nonfinite_energy_features", "formal_score", {})
        prep["explicit_microstates_sha256"] = _json_hash(prep.pop("explicit_microstates"))
        return dict(supported=True, reason=None, features=features, before_hash=prep["before_hash"],
                    terms_kj_mol=raw["terms_kj_mol"], energy_kj_mol=raw["energy_kj_mol"],
                    atom_count=count, energy_source="OpenMM", energy_unit="kJ/mol",
                    system_fingerprint=raw["system_fingerprint"],
                    preparation_protocol_fingerprint=self.protocol_fingerprint,
                    formal_score_protocol_fingerprint=raw["protocol_fingerprint"],
                    openmm_version=raw["provenance"]["openmm_version"],
                    forcefield_sha256=raw["provenance"]["forcefield_sha256"],
                    preparation=prep)


def load_energy_records(path):
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema") == "raw_reference_cache_v1":
        raise ValueError("Original-coordinate reference cache needs explicit role-aware integration; not a historical decoded cache")
    if manifest.get("status") != "complete" or manifest.get("features_order") != list(FEATURE_NAMES):
        raise ValueError("Energy cache is incomplete or has different feature order")
    records_path = root / "records.jsonl"
    if digest_file(records_path) != manifest.get("records_sha256"):
        raise ValueError("Energy cache records hash differs")
    result = {}
    for line in records_path.read_text().splitlines():
        row = json.loads(line)
        if row["key"] in result:
            raise ValueError("duplicate energy cache key")
        if row["supported"] is not True and row["supported"] is not False:
            raise ValueError("energy support mask must be boolean")
        features = np.asarray(row["features"], dtype=float)
        if features.shape != (6,) or not np.isfinite(features).all():
            raise ValueError("invalid cached energy features")
        if not row["supported"] and np.any(features != 0):
            raise ValueError("unsupported cache row must contain only masked zero storage")
        result[row["key"]] = row
    if len(result) != manifest["n_records"]:
        raise ValueError("energy cache count mismatch")
    return result
