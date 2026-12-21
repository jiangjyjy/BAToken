"""Formal energy of the exact decoded result of a BAToken edit.

BEFORE source coordinates are used only to reproduce the input encoding and
recover chemical ordering. The incoming partner's isolated source chain may be
read only if it exactly reproduces the entity ALREADY GIVEN in the action. No
AFTER receptor coordinates or candidate-dependent source repair are used.
"""
from __future__ import annotations

import hashlib
import random
from pathlib import Path

import numpy as np

from ..code.tokens import CodeParser
from ..code.codec import TesseraCode
from ..world.edit import apply_edit, parse_edit, partner_of
from .state18 import (BeforeEnergyPreparer, UnsupportedBeforeState, TERMS,
                      _source_evidence, _json_hash, digest_file, parse_before)
from .protein17 import PreparedProteinScorer, ProteinEnergyConfig
from .preparation18 import EnergyPreparationFailure, prepare_hydrogens, validate_formal_state


class UnsupportedJointState(UnsupportedBeforeState):
    """Known chemical/provenance limitation, retained with an explicit mask."""


class InvalidCandidateEdit(ValueError):
    """A generated candidate does not satisfy the transition-model grammar."""


def token_hash(tokens):
    return hashlib.sha256(np.asarray(tokens, dtype="<i8").tobytes()).hexdigest()


def parse_input(codec, tokens, target_start):
    """Parse strictly the before/action prefix; target values are not accessed."""
    prefix = np.asarray(tokens)[:int(target_start)]
    state, before_ids, before_hash = parse_before(codec, prefix, len(prefix))
    sep = codec.vocab.id("sep")
    positions = np.flatnonzero(prefix == sep)
    if int(positions[-1]) != len(prefix) - 1:
        raise ValueError("joint-energy input must end at its second separator")
    actions, parser = [], None
    for tid in prefix[int(positions[0])+1:-1]:
        if parser is None:
            parser = CodeParser(codec.vocab, mode="action", k=state.k, kt=state.k_torsion, context=state)
        parser.feed(int(tid))
        if parser.done:
            actions.append(parser.result)
            parser = None
    if parser is not None or not actions:
        raise ValueError("joint energy requires complete nonempty input actions")
    return state, before_ids, before_hash, actions


class JointEnergyPreparer(BeforeEnergyPreparer):
    """Prepare/score an applied target or generated edit with source-audited chemistry."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.protocol = dict(self.protocol,
            schema="energy19_applied_edit_preparation_v1",
            coordinates="exact codec.decode(apply_edit(before, candidate_edit, input_partner))",
            topology="BEFORE source polymer order; updated residue templates from applied edit",
            partner="only isolated source chain exactly re-encoding to the supplied action entity",
            target_energy="applied local-edit target, not raw experimental AFTER structure",
            candidate_repair="none; fixed-heavy terminal/H protocol inherited unchanged",
            comparison="same-composition candidate potentials; not cross-action thermodynamic ddG")
        self.protocol_fingerprint = _json_hash(self.protocol)

    def _source_map(self, state, ids, path, chains, *, entity_offset, source_role):
        audit = {}
        evidence, disulfides = _source_evidence(path, chains, audit=audit)
        source, encoded, _ = self._map_source(state, ids, path, chains)
        owner_by_g = {g: (entity_offset+ei, ti)
                      for ei, serial in enumerate(encoded.serial_tiles) for ti, g in enumerate(serial)}
        if set(owner_by_g) != {g for ent in encoded.tiling.entities for g in ent.tiles}:
            raise UnsupportedJointState("source residue/owner mapping incomplete")
        chain_rows, key_to_owner, template_by_g = [], {}, {}
        for ent in encoded.tiling.entities:
            rows = []
            if ent.kind != "protein" or len(ent.tiles) < 2:
                raise UnsupportedJointState("only complete multi-residue protein chains supported")
            for g in ent.tiles:
                tile = encoded.tiling.tiles[g]
                j = int(tile.atoms[0])
                key = (str(source.chain_ids[j]), int(source.res_ids[j]), str(source.ins_codes[j]))
                owner = owner_by_g[g]
                template = self.dictionary[state.entities[owner[0]-entity_offset].tiles[owner[1]].template]
                template_by_g[g] = template
                if key in key_to_owner:
                    raise UnsupportedJointState("multiple tiles per source residue have no declared scoring mapping")
                key_to_owner[key] = owner
                rows.append(dict(owner=owner, residue=key, source_role=source_role))
            if [r["residue"] for r in rows] != evidence[ent.chain]:
                raise UnsupportedJointState("candidate source does not have complete polymer coverage")
            chain_rows.append(rows)
        if len(encoded.tiling.inter_bonds) != sum(len(r)-1 for r in chain_rows):
            raise UnsupportedJointState("source chain break; no invented peptide links")
        links = []
        for ga, la, gb, lb in encoded.tiling.inter_bonds:
            names = (template_by_g[ga].atom_names[la], template_by_g[gb].atom_names[lb])
            if names != ("C", "N"):
                raise UnsupportedJointState("unsupported source cross-residue bond")
            links.append((owner_by_g[ga], names[0], owner_by_g[gb], names[1]))
        disulfide_owners = []
        for a, b in disulfides:
            if a not in key_to_owner or b not in key_to_owner:
                raise UnsupportedJointState("source disulfide endpoint absent from input")
            disulfide_owners.append((key_to_owner[a], key_to_owner[b]))
        provenance = dict(source_role=source_role, source_sha256=digest_file(path), chains=list(chains),
                          mapping_sha256=_json_hash(chain_rows), source_connections=audit,
                          input_tokens_sha256=token_hash(ids))
        return chain_rows, links, disulfide_owners, provenance

    def reconstruct(self, tokens, target_start, meta, edit_tokens=None):
        before, ids, before_hash, actions = parse_input(self.codec, tokens, target_start)
        candidate = list(map(int, tokens[int(target_start):] if edit_tokens is None else edit_tokens))
        edit = parse_edit(self.codec, before, actions, candidate)
        if edit is None:
            raise InvalidCandidateEdit("candidate fails the local-edit grammar")
        after = apply_edit(self.codec, before, edit, partner_of(actions))
        return before, ids, before_hash, actions, candidate, after

    def prepare(self, tokens, target_start, meta, edit_tokens=None):
        from openmm import app, unit
        before, ids, before_hash, actions, candidate, after = self.reconstruct(tokens, target_start, meta, edit_tokens)
        pieces = str(meta["key"]).split("|")
        if len(pieces) != 3 or pieces[0] not in ("mutate", "protonate", "bind_partner"):
            raise ValueError("invalid transition sample key")
        chains = list(meta["chains"][0])
        if not chains or len(set(chains)) != len(chains):
            raise ValueError("invalid BEFORE chain metadata")
        source = self.mmcif_dir / (pieces[1] + ".cif.gz")
        if not source.is_file():
            raise FileNotFoundError(f"BEFORE source missing: {source}")
        chain_rows, links, disulfides, prov = self._source_map(
            before, ids, source, chains, entity_offset=0, source_role="before")
        sources = [prov]
        partner = partner_of(actions)
        if partner is not None:
            if pieces[0] != "bind_partner" or len(actions) != 1:
                raise UnsupportedJointState("unsupported multiple-partner action")
            # Dataset construction appends the input partner chain last. This
            # source chain only audits the input action entity's chemistry; the
            # placed coordinates below come exclusively from apply_edit.
            incoming_chains = list(meta["chains"][1])
            if len(incoming_chains) != len(chains)+1 or len(set(incoming_chains)) != len(incoming_chains):
                raise UnsupportedJointState("incoming action source-chain provenance ambiguous")
            pchain = incoming_chains[-1]
            ppath = self.mmcif_dir / (pieces[2] + ".cif.gz")
            if not ppath.is_file():
                raise FileNotFoundError(f"INPUT partner source missing: {ppath}")
            alone = TesseraCode(before.k, before.k_torsion, [partner], [])
            prows, plinks, pdisulfides, pprov = self._source_map(
                alone, self.codec.vocab.serialize(alone), ppath, [pchain],
                entity_offset=len(before.entities), source_role="input_partner")
            chain_rows += prows; links += plinks; disulfides += pdisulfides; sources.append(pprov)
        if len(after.entities) != len(before.entities) + int(partner is not None):
            raise RuntimeError("unexpected candidate entity count")
        decoded = self.codec.decode(after)
        offsets = np.cumsum([0] + [len(e.tiles) for e in after.entities])
        all_owners = {(ei, ti) for ei, e in enumerate(after.entities) for ti in range(len(e.tiles))}
        if {tuple(row["owner"]) for rows in chain_rows for row in rows} != all_owners:
            raise UnsupportedJointState("candidate atom mapping leaves untracked owners")
        top = app.Topology()
        positions, variants, mapped, terminal_added = [], [], [], []
        atoms, labels = {}, {}
        for ci, rows in enumerate(chain_rows):
            chain = top.addChain(f"T{ci}")
            for ri, row in enumerate(rows):
                e, t = owner = tuple(row["owner"])
                template = self.dictionary[after.entities[e].tiles[t].template]
                if template.kind != "residue":
                    raise UnsupportedJointState("candidate has non-residue protein template")
                label = template.protonation or template.component
                if template.component in {"HIS", "ASP", "GLU", "LYS", "CYS", "TYR"} and not template.protonation:
                    raise UnsupportedJointState("candidate titratable residue lacks explicit microstate")
                labels[owner] = label
                terminal = "N" if ri == 0 else ("C" if ri == len(rows)-1 else "")
                ff_name = terminal + label
                if ff_name not in self.ff._templates:
                    raise UnsupportedJointState(f"official ff14SB template unavailable: {ff_name}")
                ft = self.ff._templates[ff_name]
                residue = top.addResidue(template.component, chain, id=str(row["residue"][1]), insertionCode=row["residue"][2])
                xyz = decoded.coords[decoded.tile_slices[int(offsets[e])+t]]
                if len(xyz) != template.n_atoms:
                    raise RuntimeError("decoded candidate/template atom count differs")
                amap = {}
                for name, element, p in zip(template.atom_names, template.elements, xyz):
                    if element == "H":
                        raise UnsupportedJointState("codec candidate must contain heavy atoms only")
                    atom = top.addAtom(name, app.element.get_by_symbol(element), residue)
                    amap[name] = atom; atoms[owner, name] = atom; positions.append(p)
                for a, b in template.bonds:
                    top.addBond(amap[template.atom_names[a]], amap[template.atom_names[b]])
                expected = {a.name for a in ft.atoms if a.element.symbol != "H"}
                missing, extra = expected-set(amap), set(amap)-expected
                if terminal == "C" and missing == {"OXT"} and not extra:
                    if not {"N", "CA", "C", "O"}.issubset(amap):
                        raise UnsupportedJointState("C terminus lacks atoms needed for OXT placement")
                    c, o, ca = (xyz[template.atom_index(n)] for n in ("C", "O", "CA"))
                    u, v = o-c, ca-c
                    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
                    if not np.isfinite([nu, nv]).all() or min(nu, nv) <= 1e-8:
                        raise EnergyPreparationFailure("degenerate_terminal_geometry", "terminal_placement")
                    direction = -(u/nu+v/nv)
                    if not np.isfinite(direction).all() or np.linalg.norm(direction) < .1:
                        raise EnergyPreparationFailure("degenerate_terminal_geometry", "terminal_placement")
                    aa = top.addAtom("OXT", app.element.oxygen, residue)
                    top.addBond(amap["C"], aa)
                    positions.append(c + 1.25*direction/np.linalg.norm(direction))
                    terminal_added.append(dict(owner=owner, atom="OXT", protocol="source-proven C terminus, 1.25A planar carboxylate"))
                elif missing or extra:
                    raise UnsupportedJointState("candidate heavy atoms differ from official residue template")
                hlist = []
                for a, b in ft.bonds:
                    left, right = ft.atoms[a], ft.atoms[b]
                    if left.element.symbol == "H": hlist.append((left.name, right.name))
                    if right.element.symbol == "H": hlist.append((right.name, left.name))
                variants.append(hlist)
                mapped.append(dict(row, component=template.component, microstate=label, amber_template=ff_name))
        for a, na, b, nb in links:
            if (a, na) not in atoms or (b, nb) not in atoms:
                raise UnsupportedJointState("candidate lost source peptide bond atoms")
            top.addBond(atoms[a, na], atoms[b, nb])
        linked = set()
        for a, b in disulfides:
            if labels[a] != "CYX" or labels[b] != "CYX":
                raise UnsupportedJointState("candidate microstates conflict with explicit source disulfide")
            top.addBond(atoms[a, "SG"], atoms[b, "SG"])
            linked.update((a, b))
        if {o for o, label in labels.items() if label == "CYX"} != linked:
            raise UnsupportedJointState("candidate CYX lacks explicit matching source disulfide")
        heavy_xyz = np.asarray(positions, dtype=np.float64)
        if len(heavy_xyz)*3 > self.max_atoms*2:
            raise UnsupportedJointState("candidate exceeds formal-energy atom budget")
        state_hash = token_hash(self.codec.vocab.serialize(after))
        seed = int(state_hash[:8], 16)
        # Match the energy-state identity-case H preparation exactly, useful for auditing.
        if self.codec.vocab.serialize(after) == self.codec.vocab.serialize(before):
            seed = int(before_hash[:8], 16)
        random.seed(seed); np.random.seed(seed)
        model = app.Modeller(top, heavy_xyz*unit.angstrom)
        model, hydrogen_audit = prepare_hydrogens(model, self.ff, variants, platform=self.platform)
        all_xyz = np.asarray(model.positions.value_in_unit(unit.angstrom))
        heavy = [a.index for a in model.topology.atoms() if a.element.symbol != "H"]
        if len(all_xyz) > self.max_atoms:
            raise UnsupportedJointState("prepared candidate exceeds formal-energy atom budget")
        if not np.allclose(all_xyz[heavy], heavy_xyz, rtol=0, atol=1e-7):
            raise RuntimeError("candidate H preparation moved heavy coordinates")
        return model, dict(before_hash=before_hash, edit_hash=token_hash(candidate), state_hash=state_hash,
                           source_evidence=sources, mapping_sha256=_json_hash(mapped),
                           all_candidate_heavy_atoms_preserved=len(decoded.coords), terminal_atoms_added=terminal_added,
                           hydrogen_atoms_added=len(all_xyz)-len(heavy_xyz), seed=seed,
                           hydrogen_preparation=hydrogen_audit,
                           coordinate_sha256=hashlib.sha256(np.asarray(decoded.coords,dtype="<f8").tobytes()).hexdigest(),
                           target_source="applied edit only", partner_source_use="exact input entity topology only")

    def score(self, tokens, target_start, meta, edit_tokens=None):
        model, prep = self.prepare(tokens, target_start, meta, edit_tokens)
        with PreparedProteinScorer(model.topology, model.positions, ProteinEnergyConfig(platform=self.platform)) as scorer:
            raw = scorer.score(task_key=meta["key"], action=str(meta["key"]).split("|")[0])
            prep["formal_quality_audit"] = validate_formal_state(scorer)
        count = raw["provenance"]["atom_count"]
        if set(raw["terms_kj_mol"]) != set(TERMS):
            raise RuntimeError("formal force-group energy schema changed")
        features = [raw["terms_kj_mol"][n]/count for n in TERMS] + [float(np.log1p(count))]
        if not np.isfinite(features).all():
            raise EnergyPreparationFailure("nonfinite_energy_features", "formal_score")
        return dict(supported=True, reason=None, features=features, before_hash=prep["before_hash"],
                    edit_hash=prep["edit_hash"], state_hash=prep["state_hash"],
                    terms_kj_mol=raw["terms_kj_mol"], energy_kj_mol=raw["energy_kj_mol"], atom_count=count,
                    energy_source="OpenMM", energy_unit="kJ/mol", system_fingerprint=raw["system_fingerprint"],
                    preparation_protocol_fingerprint=self.protocol_fingerprint,
                    formal_score_protocol_fingerprint=raw["protocol_fingerprint"],
                    openmm_version=raw["provenance"]["openmm_version"], forcefield_sha256=raw["provenance"]["forcefield_sha256"],
                    preparation=prep)

    def score_candidate(self, tokens, target_start, meta, edit_tokens):
        """Known candidate failures become unavailable; unknown bugs propagate."""
        try:
            return self.score(tokens, target_start, meta, edit_tokens)
        except (UnsupportedBeforeState, EnergyPreparationFailure, InvalidCandidateEdit) as exc:
            return unavailable_candidate(exc, edit_tokens)
        except ValueError as exc:
            if not str(exc).startswith(("No template found for ", "No matching template ", "Illegal variant for ",
                                        "Amber ff14SB/GBn2 parameterization failed;", "Nonfinite formal energy;")):
                raise
            return unavailable_candidate(exc, edit_tokens)
        except Exception as exc:
            if not (type(exc).__name__ == "OpenMMException" and type(exc).__module__.startswith("openmm")
                    and any(s in str(exc).lower() for s in ("coordinate is nan", "position is nan", "energy is nan", "force is nan"))):
                raise
            return unavailable_candidate(exc, edit_tokens)


def unavailable_candidate(exc, edit_tokens):
    return dict(supported=False, features=[0.]*6, reason=str(exc)[:1200], edit_hash=token_hash(edit_tokens),
                failure=dict(error_type=type(exc).__name__, code=getattr(exc,"code","unsupported_candidate"),
                             stage=getattr(exc,"stage","candidate_decode_or_parameterization"),
                             details=getattr(exc,"details",{})))
