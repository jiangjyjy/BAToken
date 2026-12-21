"""Tile templates (Definition 3.1).

A template is the dictionary entry kappa: a rigid chemical unit with ideal
heavy-atom coordinates expressed in its own local frame, its bond graph, the
three atoms that define the frame, and the torsions its identity leaves open.
Bond lengths and bond angles are functions of the template alone; torsions
rotate a side of a non-ring bond and therefore only change dihedrals, which is
what makes Proposition 3.2 hold by construction.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..geometry.se3 import bond_angle, dihedral, frame_from_three_atoms

TILE_KINDS = ("residue", "base", "sugar_phosphate", "fragment")


@dataclass(frozen=True)
class TorsionDef:
    name: str
    atoms: tuple[int, int, int, int]
    moving: tuple[int, ...]        # atoms rotated about the (atoms[1], atoms[2]) bond
    moving_contains_last: bool     # True if atoms[3] is on the moving side


def _rotate_about_axis(x: np.ndarray, origin: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    v = x - origin
    c, s = np.cos(angle), np.sin(angle)
    return origin + v * c + np.cross(k, v) * s + np.outer(v @ k, k) * (1.0 - c)


@dataclass
class TileTemplate:
    name: str                      # unique identity key, e.g. "ALA", "HIS:HIP", "A:base"
    component: str                 # chemical component it instantiates
    kind: str
    atom_names: list[str]
    elements: list[str]
    coords: np.ndarray             # (n, 3) ideal coordinates in the local frame
    bonds: list[tuple[int, int]]
    frame_atoms: tuple[int, int, int]
    torsions: list[TorsionDef] = field(default_factory=list)
    variant: str = ""
    protonation: str = ""          # protonation state label (AMBER name, e.g. "HIE"); part of the identity

    # ---------------------------------------------------------------- creation
    @staticmethod
    def create(name: str, component: str, kind: str, atom_names: list[str], elements: list[str],
               coords: np.ndarray, bonds: list[tuple[str, str]] | list[tuple[int, int]],
               frame_atoms: tuple[str, str, str], torsions: list[tuple[str, tuple[str, str, str, str]]] = (),
               variant: str = "") -> "TileTemplate":
        if kind not in TILE_KINDS:
            raise ValueError(f"unknown tile kind {kind}")
        index = {a: i for i, a in enumerate(atom_names)}
        bonds_i = sorted({tuple(sorted((index[a], index[b]) if isinstance(a, str) else (a, b)))
                          for a, b in bonds})
        fa = tuple(index[a] for a in frame_atoms)
        coords = np.asarray(coords, dtype=float)
        frame = frame_from_three_atoms(*coords[list(fa)])
        local = frame.apply_inverse(coords)
        adj = _adjacency(len(atom_names), bonds_i)
        tdefs = [_make_torsion(tname, tuple(index[a] for a in t), adj, fa) for tname, t in torsions]
        return TileTemplate(name, component, kind, list(atom_names), list(elements), local,
                            bonds_i, fa, tdefs, variant)

    # -------------------------------------------------------------- properties
    @property
    def n_atoms(self) -> int:
        return len(self.atom_names)

    @property
    def n_torsions(self) -> int:
        return len(self.torsions)

    def atom_index(self, name: str) -> int:
        return self.atom_names.index(name)

    def reference_torsions(self) -> np.ndarray:
        return self.measure_torsions(self.coords)

    def bond_angles(self) -> list[tuple[int, int, int]]:
        adj = _adjacency(self.n_atoms, self.bonds)
        return [(a, j, c) for j in range(self.n_atoms) for a in adj[j] for c in adj[j] if a < c]

    def radius_bound(self) -> float:
        """Upper bound on |atom - frame origin| over every torsion setting.

        Bond lengths are fixed, so the bond-path length from the origin atom
        bounds the distance by the triangle inequality.
        """
        adj = _adjacency(self.n_atoms, self.bonds)
        lengths = {(i, j): float(np.linalg.norm(self.coords[i] - self.coords[j])) for i, j in self.bonds}
        dist = np.full(self.n_atoms, np.inf)
        dist[self.frame_atoms[1]] = 0.0
        frontier = [self.frame_atoms[1]]
        while frontier:  # Bellman-Ford style relaxation, tiles are tiny
            nxt = []
            for i in frontier:
                for j in adj[i]:
                    d = dist[i] + lengths[tuple(sorted((i, j)))]
                    if d < dist[j] - 1e-12:
                        dist[j] = d
                        nxt.append(j)
            frontier = nxt
        return float(np.max(dist))

    # ---------------------------------------------------------------- geometry
    def measure_torsions(self, local: np.ndarray) -> np.ndarray:
        return np.array([dihedral(*local[list(t.atoms)]) for t in self.torsions])

    def build(self, torsions: np.ndarray | None = None) -> np.ndarray:
        """Local coordinates of the tile with the given torsion values."""
        x = self.coords.copy()
        if torsions is None or self.n_torsions == 0:
            return x
        for t, target in zip(self.torsions, torsions):
            a, b, c, d = t.atoms
            current = dihedral(x[a], x[b], x[c], x[d])
            delta = (target - current) if t.moving_contains_last else (current - target)
            m = list(t.moving)
            x[m] = _rotate_about_axis(x[m], x[b], x[c] - x[b], delta)
        return x

    def check_internal(self, local: np.ndarray) -> tuple[float, float]:
        """Max absolute deviation of bond lengths and bond angles from the template."""
        ref, cur = self.coords, local
        db = max((abs(np.linalg.norm(cur[i] - cur[j]) - np.linalg.norm(ref[i] - ref[j]))
                  for i, j in self.bonds), default=0.0)
        da = max((abs(bond_angle(cur[a], cur[j], cur[c]) - bond_angle(ref[a], ref[j], ref[c]))
                  for a, j, c in self.bond_angles()), default=0.0)
        return float(db), float(da)

    # ----------------------------------------------------------- serialization
    def to_dict(self) -> dict:
        return {
            "name": self.name, "component": self.component, "kind": self.kind, "variant": self.variant,
            "protonation": self.protonation,
            "atom_names": self.atom_names, "elements": self.elements,
            "coords": np.round(self.coords, 6).tolist(), "bonds": [list(b) for b in self.bonds],
            "frame_atoms": list(self.frame_atoms),
            "torsions": [{"name": t.name, "atoms": list(t.atoms), "moving": list(t.moving),
                          "moving_contains_last": t.moving_contains_last} for t in self.torsions],
        }

    @staticmethod
    def from_dict(d: dict) -> "TileTemplate":
        return TileTemplate(
            d["name"], d["component"], d["kind"], list(d["atom_names"]), list(d["elements"]),
            np.array(d["coords"], dtype=float), [tuple(b) for b in d["bonds"]], tuple(d["frame_atoms"]),
            [TorsionDef(t["name"], tuple(t["atoms"]), tuple(t["moving"]), t["moving_contains_last"])
             for t in d["torsions"]], d.get("variant", ""), d.get("protonation", ""))

    def with_protonation(self, label: str) -> "TileTemplate":
        """Same heavy-atom geometry under another protonation identity (name gains ``:label``)."""
        return TileTemplate(f"{self.name}:{label}", self.component, self.kind, list(self.atom_names),
                            list(self.elements), self.coords.copy(), list(self.bonds), self.frame_atoms,
                            list(self.torsions), self.variant, label)

    @property
    def base_name(self) -> str:
        """Name without the protonation label: templates that differ only in protonation share it."""
        return self.name[: -len(self.protonation) - 1] if self.protonation else self.name


def _adjacency(n: int, bonds) -> list[set[int]]:
    adj = [set() for _ in range(n)]
    for i, j in bonds:
        adj[i].add(j)
        adj[j].add(i)
    return adj


def _component(adj: list[set[int]], start: int, cut: tuple[int, int]) -> set[int]:
    seen, queue = {start}, deque([start])
    while queue:
        i = queue.popleft()
        for j in adj[i]:
            if {i, j} == set(cut) or j in seen:
                continue
            seen.add(j)
            queue.append(j)
    return seen


def _make_torsion(name: str, atoms: tuple[int, int, int, int], adj, frame_atoms) -> TorsionDef:
    _, b, c, d = atoms
    if c not in adj[b]:
        raise ValueError(f"torsion {name}: atoms {b},{c} are not bonded")
    side_c = _component(adj, c, (b, c))
    if b in side_c:
        raise ValueError(f"torsion {name}: bond is in a ring and cannot rotate")
    side_b = _component(adj, b, (b, c))
    # Atoms on the rotation axis never move, so only off-axis frame atoms decide the side.
    fa = set(frame_atoms) - {b, c}
    if fa <= side_b:
        moving = side_c - {c}
    elif fa <= side_c:
        moving = side_b - {b}
    else:
        raise ValueError(f"torsion {name}: frame atoms lie on both sides of the rotatable bond")
    return TorsionDef(name, atoms, tuple(sorted(moving)), d in moving)
