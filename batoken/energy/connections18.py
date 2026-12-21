"""Normalize explicit BEFORE disulfides for the codec's selected conformer.

Only records referring to the exact Gemmi-selected atoms are active. Crystal
symmetry mates, ambiguous endpoints and competing SG partners are unsupported;
this module never invents a bond, edits a source file or moves an atom.
"""
from __future__ import annotations

CONNECTION_PROTOCOL = {
    "schema": "energy18_selected_conformer_connections_v1",
    "conformer": "same Gemmi remove_hydrogens/remove_alternative_conformations as load_chains; tagged clone preserves selected original altloc",
    "active_records": "explicit matching selected altloc, or unspecified altloc; unselected alternatives excluded",
    "symmetry": "both explicit source partner symmetry operators must be 1_555",
    "normalization": "unique unordered selected SG endpoint pairs; reverse/duplicate active records counted once",
    "unsupported": "missing/ambiguous endpoints, non-SG sulfur, nonidentity/unknown symmetry, self bonds, absent partner chains, multiple partners per SG",
    "source_mutation": False,
}


class ConnectionNormalizationError(ValueError):
    """A source connection cannot be interpreted in the selected input state."""


def _blank(value):
    return "" if value in (None, "", "\x00", " ", ".", "?") else str(value)


def _atom_key(chain, residue, atom):
    return (chain.name, int(residue.seqid.num), residue.seqid.icode.strip(), residue.name, atom.name)


def _selected_atoms(structure):
    """Identify retained atoms by temporary serial tags, including equal XYZs.

    The exact public Gemmi operation used by load_chains makes the selection.
    Serial is metadata and has no role in that operation. Tagging the clone
    avoids guessing a retained altloc after Gemmi clears that atom's altloc.
    """
    clone = structure.clone()
    originals, by_key = {}, {}
    serial = 0
    for model_index, model in enumerate(clone):
        for chain in model:
            for residue in chain:
                for atom in residue:
                    serial += 1
                    atom.serial = serial
                    if model_index != 0:
                        continue
                    key = _atom_key(chain, residue, atom)
                    originals[serial] = (key, _blank(atom.altloc), atom.element.name)
                    by_key.setdefault(key, []).append(serial)
    clone.remove_hydrogens()
    clone.remove_alternative_conformations()
    selected = {}
    for chain in clone[0]:
        for residue in chain:
            for atom in residue:
                item = originals.get(atom.serial)
                if item is None:
                    raise RuntimeError("Gemmi did not preserve selected atom serial provenance")
                key, alt, element = item
                if key != _atom_key(chain, residue, atom):
                    raise RuntimeError("Gemmi selected atom identity differs from tagged provenance")
                selected.setdefault(key, []).append((alt, element))
    return originals, by_key, selected


def normalize_disulfides(block, structure, chains, *, audit=None):
    """Return unique residue-key pairs for active asymmetric-unit disulfides.

    ``structure`` must be the unfiltered structure created from ``block``.
    ``audit`` is filled even if a later record raises a known support error.
    """
    import gemmi
    if not len(structure):
        raise ConnectionNormalizationError("source has no structural model")
    selected_chains = set(chains)
    result = audit if audit is not None else {}
    result.update(connection_protocol=CONNECTION_PROTOCOL["schema"], source_disulfide_records=0,
                  relevant_records=0, active_records=0, excluded_alternative_records=0,
                  deduplicated_records=0, normalized_disulfide_bonds=0, events=[])

    def event(kind, record, **detail):
        if len(result["events"]) < 24:
            result["events"].append(dict(kind=kind, record_id=record, **detail))

    def reject(reason, record, **detail):
        result["failure"] = dict(reason=reason, record_id=record, **detail)
        raise ConnectionNormalizationError(reason)

    table = block.find_mmcif_category("_struct_conn.")
    rows = {}
    if table:
        tags = list(table.tags)
        for row in table:
            values = {tag: gemmi.cif.as_string(value) for tag, value in zip(tags, row)}
            if values.get("_struct_conn.conn_type_id", "").lower() != "disulf":
                continue
            record = values.get("_struct_conn.id", "")
            if not record or record in rows:
                reject("ambiguous source disulfide record identifiers", record)
            rows[record] = values
    links = [link for link in structure.connections if link.type == gemmi.ConnectionType.Disulf]
    result["source_disulfide_records"] = len(rows)
    if len(links) != len(rows) or {link.name for link in links} != set(rows):
        reject("source disulfide records differ from parsed connections", "")
    if not links:
        return []
    originals, by_key, selected = _selected_atoms(structure)

    def endpoint(address, record):
        key = (address.chain_name, int(address.res_id.seqid.num),
               address.res_id.seqid.icode.strip(), address.res_id.name, address.atom_name)
        candidates = [originals[i] for i in by_key.get(key, [])]
        target = _blank(address.altloc)
        if not candidates or (target and not any(alt == target for _, alt, _ in candidates)):
            reject("source disulfide endpoint absent from first model", record, endpoint=list(key), altloc=target)
        kept = selected.get(key, [])
        if len(kept) != 1:
            reject("ambiguous selected disulfide endpoint", record, endpoint=list(key))
        alt, element = kept[0]
        if element != "S" or address.atom_name != "SG":
            reject("unsupported non-SG disulfide", record, endpoint=list(key))
        if sum(1 for _, a, _ in candidates if a == alt) != 1:
            reject("ambiguous source disulfide atom identity", record, endpoint=list(key), altloc=alt)
        return key[:3], (not target or target == alt), alt

    pairs, partners = set(), {}
    for link in links:
        record = link.name
        addresses = (link.partner1, link.partner2)
        if not ({a.chain_name for a in addresses} & selected_chains):
            continue
        result["relevant_records"] += 1
        resolved = [endpoint(a, record) if a.chain_name in selected_chains else None for a in addresses]
        # An inactive selected endpoint makes this an alternative-conformer
        # record, including a record whose other endpoint is outside the input.
        if any(x is not None and not x[1] for x in resolved):
            result["excluded_alternative_records"] += 1
            event("excluded_alternative", record, selected_altlocs=[x[2] if x else None for x in resolved])
            continue
        if any(x is None for x in resolved):
            reject("input chain has disulfide to an absent environment chain", record)
        symmetries = [rows[record].get(f"_struct_conn.ptnr{i}_symmetry") for i in (1, 2)]
        if symmetries != ["1_555", "1_555"]:
            reject("source disulfide requires unsupported or unspecified symmetry", record, symmetries=symmetries)
        a, b = (x[0] for x in resolved)
        if a == b:
            reject("source disulfide self connection", record, endpoint=list(a))
        result["active_records"] += 1
        pair = tuple(sorted((a, b)))
        if pair in pairs:
            result["deduplicated_records"] += 1
            event("deduplicated_active_record", record, endpoints=[list(a), list(b)])
            continue
        if (a in partners and partners[a] != b) or (b in partners and partners[b] != a):
            reject("selected SG has multiple disulfide partners", record, endpoints=[list(a), list(b)])
        pairs.add(pair)
        partners[a], partners[b] = b, a
        result["normalized_disulfide_bonds"] = len(pairs)
    return sorted(pairs)
