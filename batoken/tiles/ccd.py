"""Tile templates from the Chemical Component Dictionary (ideal coordinates).

Residues become one tile; nucleotides are split into a sugar-phosphate tile and
a base tile. Hydrogens and leaving atoms (OXT, OP3) are dropped; variants that
keep them, or that lack atoms (5' terminal nucleotides without a phosphate),
are derived from training structures with ``subset_variant``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .template import TileTemplate
from .torsions import (
    CARBONYL_TORSION,
    CHI_ANGLES,
    RESIDUE_FRAME,
    SUGAR_PHOSPHATE_ATOMS,
    SUGAR_PHOSPHATE_FRAME,
    SUGAR_PHOSPHATE_TORSIONS,
    base_frame,
)

_TOKEN = re.compile(r"""'(?:[^']|'(?!\s|$))*'|"(?:[^"]|"(?!\s|$))*"|\S+""")


def _unquote(tok: str) -> str:
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "'\"":
        return tok[1:-1]
    return tok


def parse_cif(text: str) -> dict[str, list[dict[str, str]]]:
    """Minimal mmCIF reader: returns category -> rows (key-value pairs become one row)."""
    tokens, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(";"):
            buf = [line[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(";"):
                buf.append(lines[i])
                i += 1
            tokens.append("\n".join(buf).strip())
        elif not line.startswith("#"):
            tokens += [_unquote(t) for t in _TOKEN.findall(line)]
        i += 1
    out: dict[str, list[dict[str, str]]] = {}
    j = 0
    while j < len(tokens):
        tok = tokens[j]
        if tok == "loop_":
            j += 1
            keys = []
            while j < len(tokens) and tokens[j].startswith("_"):
                keys.append(tokens[j])
                j += 1
            values = []
            while j < len(tokens) and not tokens[j].startswith("_") and tokens[j] != "loop_" \
                    and not tokens[j].startswith("data_"):
                values.append(tokens[j])
                j += 1
            cat = keys[0].split(".")[0]
            for r in range(0, len(values) - len(keys) + 1, len(keys)):
                out.setdefault(cat, []).append(
                    {k.split(".")[1]: v for k, v in zip(keys, values[r:r + len(keys)])})
        elif tok.startswith("_") and j + 1 < len(tokens):
            cat, key = tok.split(".", 1)
            rows = out.setdefault(cat, [{}])
            rows[0][key] = tokens[j + 1]
            j += 2
        else:
            j += 1
    return out


def _coord(row: dict[str, str], axis: str) -> float:
    v = row.get(f"pdbx_model_Cartn_{axis}_ideal", "?")
    if v in ("?", "."):
        v = row.get(f"model_Cartn_{axis}", "?")
    if v in ("?", "."):
        raise ValueError(f"no coordinates for atom {row.get('atom_id')}")
    return float(v)


def _auto_torsions(names, bonds_with_order, frame) -> list[tuple[str, tuple[str, str, str, str]]]:
    """Single, non-terminal, non-ring bonds as torsions (for non-standard components)."""
    adj = {n: set() for n in names}
    for a, b, _ in bonds_with_order:
        adj[a].add(b)
        adj[b].add(a)
    out = []
    for a, b, order in bonds_with_order:
        if order != "SING" or len(adj[a]) < 2 or len(adj[b]) < 2:
            continue
        # ring test: is b reachable from a without the a-b bond?
        seen, stack = {a}, [a]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if {u, v} != {a, b} and v not in seen:
                    seen.add(v)
                    stack.append(v)
        if b in seen:
            continue
        p = sorted(adj[a] - {b})[0]
        q = sorted(adj[b] - {a})[0]
        out.append((f"tor_{a}_{b}", (p, a, b, q)))
    # keep only torsions whose moving side excludes the frame
    return [t for t in out if not ({t[1][1], t[1][2]} >= set(frame))]


def templates_from_ccd(text: str, keep_hydrogens: bool = False, keep_leaving: bool = False) -> list[TileTemplate]:
    """Templates of one component. ``keep_leaving`` keeps leaving heavy atoms (OXT, OP3),
    which appear at chain termini; those templates are named with a ``[+atoms]`` suffix."""
    cif = parse_cif(text)
    comp = cif["_chem_comp"][0]
    comp_id = comp["id"]
    ctype = comp.get("type", "").upper()
    heavy = [r for r in cif["_chem_comp_atom"] if keep_hydrogens or r["type_symbol"].upper() not in ("H", "D")]
    leaving = [r["atom_id"] for r in heavy if r.get("pdbx_leaving_atom_flag", "N") == "Y"]
    atoms = [r for r in heavy if keep_leaving or r["atom_id"] not in leaving]
    names = [r["atom_id"] for r in atoms]
    elements = [r["type_symbol"].capitalize() for r in atoms]
    coords = np.array([[_coord(r, a) for a in "xyz"] for r in atoms])
    present = set(names)
    bonds = [(r["atom_id_1"], r["atom_id_2"], r.get("value_order", "SING").upper())
             for r in cif.get("_chem_comp_bond", [])
             if r["atom_id_1"] in present and r["atom_id_2"] in present]

    def make(kind, subset, frame, torsions, name):
        idx = [names.index(n) for n in subset]
        sub = set(subset)
        b = [(x, y) for x, y, _ in bonds if x in sub and y in sub]
        extra = sorted(sub & set(leaving)) if keep_leaving else []
        variant = "+" + ",".join(extra) if extra else ""
        return TileTemplate.create(f"{name}[{variant}]" if variant else name, comp_id, kind,
                                   [names[i] for i in idx], [elements[i] for i in idx],
                                   coords[idx], b, frame, torsions, variant=variant)

    if "PEPTIDE" in ctype and set(RESIDUE_FRAME) <= present:
        if comp_id in CHI_ANGLES:
            tors = [(f"chi{i + 1}", c) for i, c in enumerate(CHI_ANGLES[comp_id])]
        else:
            tors = [t for t in _auto_torsions(names, bonds, RESIDUE_FRAME) if t[1][1:3] != ("CA", "C")]
        if "O" in present:
            tors = [CARBONYL_TORSION] + tors
        return [make("residue", names, RESIDUE_FRAME, tors, comp_id)]

    if ("RNA" in ctype or "DNA" in ctype) and set(SUGAR_PHOSPHATE_FRAME) <= present:
        # The base is the non-backbone component reached through the glycosidic bond;
        # other non-standard atoms (e.g. a 2'-O-methyl) stay with the sugar-phosphate tile.
        adj = {n: set() for n in names}
        for a, b, _ in bonds:
            adj[a].add(b)
            adj[b].add(a)
        seeds = [n for n in adj.get("C1'", ()) if n not in SUGAR_PHOSPHATE_ATOMS]
        base_set, stack = set(seeds), list(seeds)
        while stack:
            for v in adj[stack.pop()]:
                if v not in SUGAR_PHOSPHATE_ATOMS and v not in base_set:
                    base_set.add(v)
                    stack.append(v)
        sp = [n for n in names if n not in base_set]
        base = [n for n in names if n in base_set]
        extra = [(a, b, o) for a, b, o in bonds if a in sp and b in sp]
        sp_tors = [t for t in SUGAR_PHOSPHATE_TORSIONS if set(t[1]) <= set(sp)] + [
            t for t in _auto_torsions(sp, extra, SUGAR_PHOSPHATE_FRAME)
            if not {t[1][1], t[1][2]} <= SUGAR_PHOSPHATE_ATOMS]
        out = [make("sugar_phosphate", sp, SUGAR_PHOSPHATE_FRAME, sp_tors, f"{comp_id}:sp")]
        if base:
            out.append(make("base", base, base_frame(base), [], f"{comp_id}:base"))
        return out

    raise ValueError(f"{comp_id}: type {ctype!r} is not a polymer residue; ligands use the fragment library")


def templates_from_ccd_file(path: str | Path, keep_hydrogens: bool = False,
                            keep_leaving: bool = False) -> list[TileTemplate]:
    return templates_from_ccd(Path(path).read_text(encoding="utf-8"), keep_hydrogens, keep_leaving)


def subset_variant(template: TileTemplate, atom_names, suffix: str | None = None) -> TileTemplate:
    """A variant of ``template`` restricted to ``atom_names`` (e.g. a 5' nucleotide without P)."""
    keep = [n for n in template.atom_names if n in set(atom_names)]
    missing_frame = {template.atom_names[i] for i in template.frame_atoms} - set(keep)
    if missing_frame:
        raise ValueError(f"cannot drop frame atoms {missing_frame}")
    idx = [template.atom_index(n) for n in keep]
    sub = set(idx)
    bonds = [(template.atom_names[i], template.atom_names[j]) for i, j in template.bonds if i in sub and j in sub]
    tors = [(t.name, tuple(template.atom_names[a] for a in t.atoms))
            for t in template.torsions if set(t.atoms) <= sub]
    dropped = sorted(set(template.atom_names) - set(keep))
    suffix = suffix or "".join(x for x in (template.variant, "-" + ",".join(dropped)) if x)
    base = template.name.split("[")[0]
    return TileTemplate.create(f"{base}[{suffix}]", template.component, template.kind, keep,
                               [template.elements[i] for i in idx], template.coords[idx], bonds,
                               tuple(template.atom_names[i] for i in template.frame_atoms), tors,
                               variant=suffix)
