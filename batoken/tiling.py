"""Cut a structure into dictionary tiles (Algorithm 1, line 1).

Polymer residues are matched by component name and exact heavy-atom set;
nucleotides are split into sugar-phosphate and base tiles; ligands are cut
into fragments when a fragmenter is supplied. Atoms that no dictionary tile
covers are reported, never silently dropped: coverage is measured, not assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .structure import WATER, Structure
from .protonation_states import DEFAULT_PH, STATES, default_state
from .tiles.dictionary import TileDictionary
from .tiles.torsions import (
    DNA_NUCLEOTIDES,
    PEPTIDE_LINK,
    PHOSPHODIESTER_LINK,
    PHOSPHATE_SWAPS,
    SYMMETRIC_SWAPS,
)

ENTITY_KINDS = ("protein", "rna", "dna", "ligand")
LINK_MAX_DISTANCE = 2.0


@dataclass
class TileInstance:
    template: int                  # dictionary index
    atoms: np.ndarray              # structure atom indices, in template atom order
    entity: int
    label: str


@dataclass
class Entity:
    kind: str
    chain: str
    tiles: list[int] = field(default_factory=list)   # indices into Tiling.tiles


@dataclass
class Tiling:
    structure: Structure
    tiles: list[TileInstance]
    entities: list[Entity]
    # covalent bonds of G between two tiles: (tile_u, local atom u, tile_v, local atom v)
    inter_bonds: list[tuple[int, int, int, int]]
    uncovered: np.ndarray          # structure atom indices not covered by any tile
    # titratable residues whose protonation label came from Structure.protonation / from the pKa fallback
    protonation_given: int = 0
    protonation_default: int = 0

    @property
    def coverage(self) -> float:
        covered = sum(len(t.atoms) for t in self.tiles)
        total = covered + len(self.uncovered)
        return covered / total if total else 1.0


def _residue_tiles(names: list[str], coords: np.ndarray, resname: str, dictionary: TileDictionary,
                   protonation: str | None = None):
    """Return [(kind, template index, local atom positions)] or None if uncovered.

    May rename chemically equivalent atoms in ``names`` (in place) to the naming that fits best.
    When the dictionary has protonation identities for this component, only those with the
    label ``protonation`` are candidates.
    """
    swaps = [p for p in SYMMETRIC_SWAPS.get(resname, []) if p[0] in names and p[1] in names]

    def pick(kind, local):
        sub = [names[i] for i in local]
        cands = dictionary.lookup_all(resname, kind, sub)
        if cands and any(dictionary[c].protonation for c in cands):
            cands = [c for c in cands if dictionary[c].protonation == protonation]
        if not cands:
            return None
        if kind == "sugar_phosphate":
            local_swaps = [p for p in PHOSPHATE_SWAPS if p[0] in sub and p[1] in sub]
        else:
            local_swaps = swaps if kind == "residue" else []
        t, new = dictionary.best_variant(cands, sub, coords[local], local_swaps)
        for i, n in zip(local, new):
            names[i] = n
        return t

    kinds = dictionary.kinds_for(resname)
    if "residue" in kinds:
        local = list(range(len(names)))
        t = pick("residue", local)
        return None if t is None else [("residue", t, local)]
    if "sugar_phosphate" in kinds:
        base_names = {a for t in dictionary.variants(resname, "base") for a in dictionary[t].atom_names}
        sp = [i for i, n in enumerate(names) if n not in base_names]
        base = [i for i, n in enumerate(names) if n in base_names]
        t_sp = pick("sugar_phosphate", sp)
        t_b = pick("base", base) if base else None
        if t_sp is None or (base and t_b is None):
            return None
        return [("sugar_phosphate", t_sp, sp)] + ([("base", t_b, base)] if base else [])
    return None


def tile_structure(structure: Structure, dictionary: TileDictionary, ligand_fragmenter=None) -> Tiling:
    s = structure.heavy_atoms()
    tiles: list[TileInstance] = []
    entities: list[Entity] = []
    inter: list[tuple[int, int, int, int]] = []
    uncovered: list[int] = []
    chain_entity: dict[tuple[str, str], int] = {}
    prev_link: dict[str, tuple[int, int, str] | None] = {}   # chain -> (tile, local atom, kind)

    def place(template: int, atoms: np.ndarray, entity: int, label: str) -> int:
        tiles.append(TileInstance(template, atoms, entity, label))
        entities[entity].tiles.append(len(tiles) - 1)
        return len(tiles) - 1

    ligand_residues = []
    prot_given = prot_default = 0
    for (chain, resid, icode, resname), idx in s.residues():
        if resname in WATER:
            continue
        names = [s.atom_names[i] for i in idx]
        label = None
        if resname in STATES:
            label = (s.protonation or {}).get((chain, resid, icode))
            if label in STATES[resname]:
                prot_given += 1
            else:
                label = default_state(resname, s.ph if s.ph is not None else DEFAULT_PH)
                prot_default += 1
        parts = _residue_tiles(names, s.coords[idx], resname, dictionary, label)
        if parts is None:
            if dictionary.has_component(resname) or not s.hetero[idx[0]]:
                uncovered += list(idx)
                prev_link[chain] = None
            else:
                ligand_residues.append(((chain, resid, icode, resname), idx))
            continue
        kind = "protein" if parts[0][0] == "residue" else ("dna" if resname in DNA_NUCLEOTIDES or
                                                            resname.startswith("D") else "rna")
        key = (chain, "protein" if kind == "protein" else "na")
        if key not in chain_entity:
            chain_entity[key] = len(entities)
            entities.append(Entity(kind, chain))
        ent = chain_entity[key]
        label = f"{chain}:{resid}{icode}:{resname}"
        placed = {}
        for tkind, t, local in parts:
            local_names = [names[i] for i in local]
            order = [local[local_names.index(a)] for a in dictionary[t].atom_names]
            placed[tkind] = place(t, idx[order], ent, f"{label}:{tkind}")
        # covalent links inside the residue (glycosidic) and to the previous residue
        if "base" in placed:
            # glycosidic bond: the base atom closest to C1' (N9, N1, or C5 in pseudouridine)
            tb_i, tsp_i = placed["base"], placed["sugar_phosphate"]
            tsp = dictionary[tiles[tsp_i].template]
            if "C1'" in tsp.atom_names:
                c1 = s.coords[tiles[tsp_i].atoms[tsp.atom_index("C1'")]]
                d = np.linalg.norm(s.coords[tiles[tb_i].atoms] - c1, axis=1)
                if d.min() < LINK_MAX_DISTANCE:
                    inter.append((tsp_i, tsp.atom_index("C1'"), tb_i, int(np.argmin(d))))
        head_tile = placed.get("residue", placed.get("sugar_phosphate"))
        head_t = dictionary[tiles[head_tile].template]
        head_atom, tail_atom = (PEPTIDE_LINK[1], PEPTIDE_LINK[0]) if kind == "protein" else \
            (PHOSPHODIESTER_LINK[1], PHOSPHODIESTER_LINK[0])
        prev = prev_link.get(chain)
        if prev is not None and prev[2] == kind and head_atom in head_t.atom_names:
            pt, pa, _ = prev
            xa = s.coords[tiles[pt].atoms[pa]]
            xb = s.coords[tiles[head_tile].atoms[head_t.atom_index(head_atom)]]
            if np.linalg.norm(xa - xb) < LINK_MAX_DISTANCE:
                inter.append((pt, pa, head_tile, head_t.atom_index(head_atom)))
        prev_link[chain] = (head_tile, head_t.atom_index(tail_atom), kind) if tail_atom in head_t.atom_names else None

    for (chain, resid, icode, resname), idx in ligand_residues:
        if ligand_fragmenter is None:
            uncovered += list(idx)
            continue
        result = ligand_fragmenter(s, idx, dictionary)
        if result is None:
            uncovered += list(idx)
            continue
        frag_tiles, frag_bonds = result      # [(template, structure atom idx)], [(fi, la, fj, lb)]
        entities.append(Entity("ligand", chain))
        ent = len(entities) - 1
        base = len(tiles)
        for k, (t, atoms) in enumerate(frag_tiles):
            place(t, np.asarray(atoms), ent, f"{chain}:{resid}{icode}:{resname}:frag{k}")
        inter += [(base + fi, la, base + fj, lb) for fi, la, fj, lb in frag_bonds]

    if not any(dictionary[t.template].protonation for t in tiles):
        prot_given = prot_default = 0         # dictionary without protonation identities
    return Tiling(s, tiles, entities, inter, np.array(sorted(uncovered), dtype=int), prot_given, prot_default)


def rdkit_ligand_fragmenter(s: Structure, idx: np.ndarray, dictionary: TileDictionary):
    """Fragment a ligand residue with RDKit and match fragments to dictionary tiles."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    from .tiles.fragments import fragment_molecule

    block = "\n".join(f"{s.elements[i]} {x:.4f} {y:.4f} {z:.4f}" for i, (x, y, z) in zip(idx, s.coords[idx]))
    mol = Chem.MolFromXYZBlock(f"{len(idx)}\n\n{block}\n")
    try:
        rdDetermineBonds.DetermineBonds(mol, charge=0)
    except Exception:
        return None
    frags, cuts = fragment_molecule(mol)
    out, where = [], {}
    for k, f in enumerate(frags):
        t = dictionary.lookup(f.key, "fragment", [f"{mol.GetAtomWithIdx(a).GetSymbol()}{j}"
                                                  for j, a in enumerate(f.atoms)])
        if t is None:
            return None
        out.append((t, idx[f.atoms]))
        for j, a in enumerate(f.atoms):
            where[a] = (k, j)
    bonds = [(*where[i], *where[j]) for i, j in cuts]
    return out, bonds
