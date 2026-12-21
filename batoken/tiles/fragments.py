"""Ligand fragment tiles: cut at rotatable bonds, keep fragments above a frequency threshold.

Fragments with fewer than three heavy atoms cannot carry a frame, so they are
merged into a bonded neighbour; the bond they were cut at then becomes an
internal fragment torsion. Requires RDKit (``pip install rdkit``).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..geometry.se3 import kabsch, rmsd
from .template import TileTemplate

ROTATABLE_SMARTS = "[!$([NH])&!$([NH2])&!$(C(=O)N)&!D1&!$(*#*)]-&!@[!$([NH])&!$([NH2])&!D1&!$(*#*)]"
MIN_FRAGMENT_ATOMS = 3


def _rdkit():
    try:
        from rdkit import Chem
        return Chem
    except ImportError as e:  # pragma: no cover
        raise ImportError("ligand tiles need `pip install rdkit`") from e


@dataclass
class Fragment:
    key: str                       # canonical SMILES of the fragment (attachment points as [*])
    atoms: list[int]               # molecule atom indices, in canonical order
    internal_torsions: list[tuple[int, int, int, int]]


def fragment_molecule(mol) -> tuple[list[Fragment], list[tuple[int, int]]]:
    """Cut ``mol`` (heavy atoms, with bond orders) into fragments; return fragments and cut bonds."""
    Chem = _rdkit()
    patt = Chem.MolFromSmarts(ROTATABLE_SMARTS)
    cut = {tuple(sorted(m)) for m in mol.GetSubstructMatches(patt)}
    parent = list(range(mol.GetNumAtoms()))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if tuple(sorted((i, j))) not in cut:
            parent[find(i)] = find(j)
    merged = set()
    changed = True
    while changed:  # merge undersized fragments across a cut bond
        changed = False
        groups = defaultdict(list)
        for a in range(mol.GetNumAtoms()):
            groups[find(a)].append(a)
        for i, j in sorted(cut - merged):
            gi, gj = find(i), find(j)
            if gi != gj and min(len(groups[gi]), len(groups[gj])) < MIN_FRAGMENT_ATOMS:
                parent[gi] = gj
                merged.add((i, j))
                changed = True
                break
    groups = defaultdict(list)
    for a in range(mol.GetNumAtoms()):
        groups[find(a)].append(a)
    frags = []
    for atoms in groups.values():
        key = Chem.MolFragmentToSmiles(mol, atomsToUse=atoms, canonical=True)
        ranks = list(Chem.CanonicalRankAtomsInFragment(mol, atomsToUse=atoms))
        atoms = sorted(atoms, key=lambda a: ranks[a])
        aset = set(atoms)
        tors = []
        for i, j in merged:
            if i in aset and j in aset:
                p = min(n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() != j)
                q = min(n.GetIdx() for n in mol.GetAtomWithIdx(j).GetNeighbors() if n.GetIdx() != i)
                tors.append((p, i, j, q))
        frags.append(Fragment(key, atoms, tors))
    return frags, sorted(cut - merged)


def _frame_atoms(mol, atoms: list[int], coords: np.ndarray) -> tuple[int, int, int]:
    """Central atom and two of its neighbours that are not collinear with it."""
    aset = set(atoms)
    centroid = coords[atoms].mean(0)
    for b in sorted(atoms, key=lambda a: np.linalg.norm(coords[a] - centroid)):
        nbrs = sorted(n.GetIdx() for n in mol.GetAtomWithIdx(b).GetNeighbors() if n.GetIdx() in aset)
        for x in range(len(nbrs)):
            for y in range(x + 1, len(nbrs)):
                u, v = coords[nbrs[x]] - coords[b], coords[nbrs[y]] - coords[b]
                if np.linalg.norm(np.cross(u, v)) > 1e-2 * np.linalg.norm(u) * np.linalg.norm(v):
                    return nbrs[x], b, nbrs[y]
    raise ValueError("fragment has no non-collinear frame triple")


def fragment_template(mol, frag: Fragment, coords: np.ndarray, name: str | None = None) -> TileTemplate:
    names = [f"{mol.GetAtomWithIdx(a).GetSymbol()}{k}" for k, a in enumerate(frag.atoms)]
    local = {a: names[k] for k, a in enumerate(frag.atoms)}
    aset = set(frag.atoms)
    bonds = [(local[b.GetBeginAtomIdx()], local[b.GetEndAtomIdx()]) for b in mol.GetBonds()
             if b.GetBeginAtomIdx() in aset and b.GetEndAtomIdx() in aset]
    fa = tuple(local[a] for a in _frame_atoms(mol, frag.atoms, coords))
    tors = [(f"frag_tor{k}", tuple(local[a] for a in t)) for k, t in enumerate(frag.internal_torsions)]
    return TileTemplate.create(name or f"frag:{frag.key}", frag.key, "fragment", names,
                               [mol.GetAtomWithIdx(a).GetSymbol() for a in frag.atoms],
                               coords[frag.atoms], bonds, fa, tors)


class FragmentLibraryBuilder:
    """Accumulate fragments over a ligand corpus; keep those seen at least ``min_count`` times.

    The template geometry of a fragment is the medoid of its observed instances
    after rigid superposition, so it is always a real, chemically sensible conformer.
    """

    def __init__(self, min_count: int = 10, max_instances: int = 50):
        self.min_count = min_count
        self.max_instances = max_instances
        self.counts: dict[str, int] = defaultdict(int)
        self.instances: dict[str, list[tuple[object, Fragment, np.ndarray]]] = defaultdict(list)

    def add(self, mol, coords: np.ndarray) -> None:
        frags, _ = fragment_molecule(mol)
        for f in frags:
            self.counts[f.key] += 1
            if len(self.instances[f.key]) < self.max_instances:
                self.instances[f.key].append((mol, f, coords))

    def build(self) -> list[TileTemplate]:
        out = []
        for key, n in sorted(self.counts.items()):
            if n < self.min_count:
                continue
            inst = self.instances[key]
            xs = [c[f.atoms] for _, f, c in inst]
            if any(x.shape != xs[0].shape for x in xs):
                continue
            d = np.array([[rmsd(kabsch(a, b).apply(a), b) for b in xs] for a in xs])
            mol, frag, coords = inst[int(np.argmin(d.sum(1)))]
            out.append(fragment_template(mol, frag, coords))
        return out
