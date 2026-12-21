"""Refine template geometry on training structures and derive ring-conformer variants.

CCD ideal coordinates come from generic geometry generation, not from the
refinement restraints the paper specifies (Engh & Huber, 1991). Refined
crystal structures track those restraint targets, so the template's internal
coordinates (bond lengths, bond angles and the dihedrals that the open
torsions do not control) are set to their mean over training instances.

Ring conformations that a single rigid tile cannot express (sugar pucker,
proline pucker) are separated by clustering instances on ring dihedrals; each
populated cluster becomes its own dictionary entry with the same atom set,
and tiling picks the variant with the smallest residual. Only training
structures are used.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ..geometry.se3 import bond_angle, dihedral, place_atom
from .template import TileTemplate, _adjacency, _component


@dataclass
class ZEntry:
    atom: int
    parent: int
    grand: int
    ref: int
    torsion_dependent: bool        # the dihedral crosses an open torsion axis (set later by build)
    ring: bool                     # the dihedral is about a ring bond


@dataclass
class ZMatrix:
    frame: tuple[int, int, int]    # (a, b, c): b at the origin, c on +x, a in the xy plane
    entries: list[ZEntry]

    def measure(self, x: np.ndarray) -> np.ndarray:
        a, b, c = self.frame
        vals = [np.linalg.norm(x[c] - x[b]), np.linalg.norm(x[a] - x[b]), bond_angle(x[a], x[b], x[c])]
        for e in self.entries:
            vals += [np.linalg.norm(x[e.atom] - x[e.parent]), bond_angle(x[e.atom], x[e.parent], x[e.grand]),
                     dihedral(x[e.ref], x[e.grand], x[e.parent], x[e.atom])]
        return np.array(vals)

    def dihedral_slots(self) -> np.ndarray:
        return np.array([3 + 3 * i + 2 for i in range(len(self.entries))], dtype=int)

    def build(self, vals: np.ndarray, n_atoms: int) -> np.ndarray:
        a, b, c = self.frame
        x = np.zeros((n_atoms, 3))
        x[c] = [vals[0], 0.0, 0.0]
        x[a] = [vals[1] * np.cos(vals[2]), vals[1] * np.sin(vals[2]), 0.0]
        for i, e in enumerate(self.entries):
            bond, angle, dih = vals[3 + 3 * i: 6 + 3 * i]
            x[e.atom] = place_atom(x[e.ref], x[e.grand], x[e.parent], bond, angle, dih)
        return x


def _ring_bonds(n: int, bonds) -> set[frozenset]:
    adj = _adjacency(n, bonds)
    return {frozenset((i, j)) for i, j in bonds if j in _component(adj, i, (i, j))}


def zmatrix(t: TileTemplate) -> ZMatrix | None:
    """Z-matrix over the bond graph, rooted at the frame atoms; None if the frame atoms are not a bonded path."""
    a, b, c = t.frame_atoms
    adj = _adjacency(t.n_atoms, t.bonds)
    if b not in adj[a] or c not in adj[b]:
        return None
    rings = _ring_bonds(t.n_atoms, t.bonds)
    axes = {frozenset(tor.atoms[1:3]) for tor in t.torsions}
    parent = {b: c, c: b, a: b}
    children: dict[int, list[int]] = {b: [a], c: [], a: []}
    entries, queue = [], deque([b, c, a])
    while queue:
        p = queue.popleft()
        for j in sorted(adj[p]):
            if j in parent:
                continue
            g = parent[p]
            sib = [s for s in children[p] if s != g]
            if sib:
                ref, dep = sib[0], False
            else:
                cand = [h for h in sorted(adj[g]) if h != p and h in parent]
                cand = cand or [h for h in sorted(adj[p]) if h not in (g, j) and h in parent]
                cand = cand or [h for h in parent if h not in (p, g)]
                ref = cand[0]
                dep = frozenset((g, p)) in axes
            entries.append(ZEntry(j, p, g, ref, dep, frozenset((g, p)) in rings))
            parent[j] = p
            children[p].append(j)
            children[j] = []
            queue.append(j)
    if len(parent) != t.n_atoms:
        return None
    return ZMatrix((a, b, c), entries)


def _circ_mean(a: np.ndarray, axis=0) -> np.ndarray:
    return np.arctan2(np.sin(a).mean(axis), np.cos(a).mean(axis))


def _circ_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def cluster_rings(features: np.ndarray, threshold: float, min_count: int, n_iter: int = 5) -> np.ndarray:
    """Leader clustering on ring dihedrals (max circular distance), refined by circular means.

    Returns a label per instance; clusters below ``min_count`` are merged into the nearest one.
    """
    n = len(features)
    if features.shape[1] == 0 or n == 0:
        return np.zeros(n, dtype=int)
    centers = []
    for f in features:
        if not centers or min(_circ_dist(f, c).max() for c in centers) > threshold:
            centers.append(f.copy())
    centers = np.array(centers)
    for _ in range(n_iter):
        d = np.stack([_circ_dist(features, c).max(1) for c in centers], axis=1)
        labels = d.argmin(1)
        counts = np.bincount(labels, minlength=len(centers))
        keep = counts >= min_count
        if not keep.any():
            return np.zeros(n, dtype=int)
        centers = np.array([_circ_mean(features[labels == k]) for k in np.nonzero(keep)[0]])
    d = np.stack([_circ_dist(features, c).max(1) for c in centers], axis=1)
    labels = d.argmin(1)
    order = np.argsort(-np.bincount(labels, minlength=len(centers)))     # cluster 0 = most populated
    return np.argsort(order)[labels]


def refine_template(t: TileTemplate, instances: list[np.ndarray], min_instances: int = 10,
                    ring_threshold: float = np.radians(25.0), min_cluster: int = 20,
                    min_cluster_frac: float = 0.02) -> list[TileTemplate]:
    """Refined template(s): one per populated ring-conformer cluster; [t] if refinement is not possible.

    A conformer needs at least ``max(min_cluster, min_cluster_frac * n)`` instances, so that
    distorted low-resolution geometry does not become dictionary entries.
    """
    z = zmatrix(t)
    if z is None or len(instances) < min_instances:
        return [t]
    vals = np.array([z.measure(x) for x in instances])
    slots = z.dihedral_slots()
    ring_slots = np.array([s for s, e in zip(slots, z.entries) if e.ring and not e.torsion_dependent], dtype=int)
    labels = cluster_rings(vals[:, ring_slots], ring_threshold,
                           max(min_cluster, int(np.ceil(min_cluster_frac * len(instances)))))
    is_dih = np.zeros(vals.shape[1], dtype=bool)
    is_dih[2] = False
    is_dih[slots] = True
    out = []
    for k in range(labels.max() + 1):
        v = vals[labels == k]
        mean = v.mean(0)
        mean[is_dih] = _circ_mean(v[:, is_dih])
        coords = z.build(mean, t.n_atoms)
        variant = "~c%d" % k if k else ""
        name = t.name + variant
        tors = [(tor.name, tuple(t.atom_names[i] for i in tor.atoms)) for tor in t.torsions]
        out.append(TileTemplate.create(
            name, t.component, t.kind, t.atom_names, t.elements, coords,
            [(t.atom_names[i], t.atom_names[j]) for i, j in t.bonds],
            tuple(t.atom_names[i] for i in t.frame_atoms), tors, variant=t.variant + variant))
    return out


# ------------------------------------------------------------------- chirality
MIRROR_SUFFIX = "@mirror"          # L-ribose for nucleotides, D-amino acid for residues
ACHIRAL_TOLERANCE = 0.05           # A: a mirror image this close to an existing variant adds nothing


def torsion_fit_residual(t: TileTemplate, local: np.ndarray) -> float:
    """RMS deviation of ``local`` (in the tile frame) from ``t`` built at the observed torsions."""
    return float(np.sqrt(np.mean(np.sum((t.build(t.measure_torsions(local)) - local) ** 2, axis=1))))


def mirror_template(t: TileTemplate) -> TileTemplate:
    """The enantiomer of ``t`` (e.g. an L-ribose sugar-phosphate tile from a D one).

    Reflection keeps every bond length and bond angle, so the mirror tile is as
    valid as the original; its frame is rebuilt from the same three atoms.
    """
    tors = [(tor.name, tuple(t.atom_names[i] for i in tor.atoms)) for tor in t.torsions]
    return TileTemplate.create(
        t.name + MIRROR_SUFFIX, t.component, t.kind, t.atom_names, t.elements, t.coords * np.array([-1.0, 1, 1]),
        [(t.atom_names[i], t.atom_names[j]) for i, j in t.bonds],
        tuple(t.atom_names[i] for i in t.frame_atoms), tors, variant=t.variant + MIRROR_SUFFIX)


def prefers_mirror(t: TileTemplate, local: np.ndarray) -> bool:
    """True if an instance fits the enantiomer of ``t`` better (it has the opposite chirality)."""
    return torsion_fit_residual(mirror_template(t), local) < torsion_fit_residual(t, local)


def mirror_variants(templates: list[TileTemplate], kinds: tuple[str, ...]) -> list[TileTemplate]:
    """Enantiomers of the chiral templates of the given kinds.

    A mirror image that some existing variant of the same identity already
    reproduces by changing torsions (planar bases, glycine) is skipped, so
    tiling never has two equally good choices.
    """
    out = []
    for t in templates:
        if t.kind not in kinds or t.variant.endswith(MIRROR_SUFFIX):
            continue
        m = mirror_template(t)
        same = [u for u in templates if u.component == t.component and u.kind == t.kind
                and u.atom_names == t.atom_names]
        if min(torsion_fit_residual(u, m.coords) for u in same) > ACHIRAL_TOLERANCE:
            out.append(m)
    return out
