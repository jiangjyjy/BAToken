"""Spanning trees over the tiles of an entity (Sec. 3.2, Algorithm 1 line 2).

Two families:

* Implied trees (``fenwick``, ``chain``). Tiles are serialized in chemical
  order (chain, residue, then sugar-phosphate before base) and each tile's
  parent is a function of that order alone, so the tree never depends on
  coordinates and no parent pointer is emitted. ``fenwick`` attaches the i-th
  backbone tile (residue, sugar-phosphate or ligand fragment) to backbone tile
  ``i & (i - 1)`` and a base tile to its own sugar-phosphate tile: depth is the
  number of set bits of i, at most log2 of the chain length, and a tile's
  parent does not depend on how many tiles follow it. ``chain`` attaches every
  tile to its predecessor (the sequence-ordered ablation of Table 6).

* Contact tree (``min_depth``). BFS from a centre of the graph of covalent and
  spatial contacts, the minimum-depth spanning tree of that graph. It is
  shallower on compact structures but depends on coordinates, so the same
  system can serialize differently; it is kept for comparison.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial import cKDTree


@dataclass
class SpanningTree:
    order: list[int]               # nodes in serialization (BFS) order; order[0] is the root
    parent: dict[int, int]         # node -> parent node (root -> -1)

    @property
    def root(self) -> int:
        return self.order[0]

    def depth(self) -> dict[int, int]:
        d = {self.root: 0}
        for v in self.order[1:]:
            d[v] = d[self.parent[v]] + 1
        return d

    def max_depth(self) -> int:
        return max(self.depth().values())

    def path_to_root(self, v: int) -> list[int]:
        out = [v]
        while self.parent[out[-1]] != -1:
            out.append(self.parent[out[-1]])
        return out

    def path_edges(self, u: int, v: int) -> list[int]:
        """Tree edges on the path between u and v, each identified by its child node."""
        pu, pv = self.path_to_root(u), self.path_to_root(v)
        su = set(pu)
        lca = next(x for x in pv if x in su)
        return pu[:pu.index(lca)] + pv[:pv.index(lca)]


def contact_pairs(groups: list[np.ndarray], coords: np.ndarray, cutoff: float) -> set[tuple[int, int]]:
    """Pairs of groups (tiles) with a heavy-atom pair closer than ``cutoff``."""
    owner = np.concatenate([np.full(len(g), k) for k, g in enumerate(groups)]) if groups else np.zeros(0, int)
    pts = coords[np.concatenate(groups)] if groups else np.zeros((0, 3))
    out = set()
    for i, j in cKDTree(pts).query_pairs(cutoff):
        a, b = owner[i], owner[j]
        if a != b:
            out.add((min(a, b), max(a, b)))
    return out


def tile_graph(n: int, bonded: set[tuple[int, int]], contacts: set[tuple[int, int]],
               origins: np.ndarray) -> list[set[int]]:
    adj = [set() for _ in range(n)]
    for a, b in bonded | contacts:
        adj[a].add(b)
        adj[b].add(a)
    _connect_components(adj, origins)
    return adj


def _connect_components(adj: list[set[int]], origins: np.ndarray) -> None:
    """Join disconnected components by their closest pair of tile origins."""
    n = len(adj)
    while True:
        ncomp, label = connected_components(_sparse(adj), directed=False)
        if ncomp <= 1:
            return
        a_nodes = np.nonzero(label == 0)[0]
        b_nodes = np.nonzero(label != 0)[0]
        d = np.linalg.norm(origins[a_nodes, None] - origins[None, b_nodes], axis=-1)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        adj[a_nodes[i]].add(b_nodes[j])
        adj[b_nodes[j]].add(a_nodes[i])


def _sparse(adj: list[set[int]]):
    rows = [i for i, nb in enumerate(adj) for _ in nb]
    cols = [j for nb in adj for j in nb]
    n = len(adj)
    return coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()


def bfs_tree(adj: list[set[int]], root: int) -> SpanningTree:
    parent, order, queue = {root: -1}, [root], deque([root])
    while queue:
        u = queue.popleft()
        for v in sorted(adj[u]):
            if v not in parent:
                parent[v] = u
                order.append(v)
                queue.append(v)
    return SpanningTree(order, parent)


def anchored_bfs_tree(adj: list[set[int]], rank: dict[int, float]) -> SpanningTree:
    """BFS over the same contact graph, anchored to a reference serialization (the s of a pair).

    ``rank`` gives, for tiles that correspond to a tile of the reference, that tile's serialization
    position there. The root is the lowest-ranked tile (the reference's root when it is present) and
    neighbours are visited in rank order, unranked tiles last by index. On an unchanged graph this
    reproduces the reference order exactly; a local change only perturbs the order locally. The tree
    is still a BFS tree of the contact graph, so its depth stays close to the graph radius.
    """
    if not rank:
        return min_depth_tree(adj)
    inf = float("inf")
    key = lambda v: (rank.get(v, inf), v)  # noqa: E731
    root = min(rank, key=key)
    parent, order, queue = {root: -1}, [root], deque([root])
    while queue:
        u = queue.popleft()
        for v in sorted(adj[u], key=key):
            if v not in parent:
                parent[v] = u
                order.append(v)
                queue.append(v)
    return SpanningTree(order, parent)


def min_depth_tree(adj: list[set[int]]) -> SpanningTree:
    """BFS from a graph centre: the depth equals the graph radius, which is optimal."""
    if len(adj) == 1:
        return SpanningTree([0], {0: -1})
    g, n = _sparse(adj), len(adj)
    ecc = np.empty(n)
    for start in range(0, n, 512):                 # chunked: memory linear in n
        rows = np.arange(start, min(start + 512, n))
        ecc[rows] = shortest_path(g, unweighted=True, directed=False, indices=rows).max(axis=1)
    return bfs_tree(adj, int(np.argmin(ecc)))


def chain_tree(n: int) -> SpanningTree:
    return SpanningTree(list(range(n)), {i: i - 1 for i in range(n)})


IMPLIED_TREES = ("fenwick", "chain")
CONTACT_TREES = ("min_depth",)


class ImpliedTree:
    """Incremental parent rule of an implied tree; shared by the encoder and the grammar.

    ``add(kind)`` registers the next tile in serialization order and returns the
    serialization index of its parent (-1 for the root). Every parent precedes its
    child, so any sequence of tile kinds yields a valid tree. ``last_separation``
    is the backbone-index distance of the edge just added (0 for a base tile or
    the root); the code uses it to fix the translation lattice of the edge from
    chemistry alone.
    """

    def __init__(self, mode: str):
        if mode not in IMPLIED_TREES:
            raise ValueError(f"{mode} is not an implied tree")
        self.mode = mode
        self.n = 0
        self.backbone: list[int] = []      # serialization index of each backbone tile
        self.last_separation = 0

    def add(self, kind: str) -> int:
        i = self.n
        self.n += 1
        self.last_separation = 0
        if i == 0:
            self.backbone.append(0)
            return -1
        if self.mode == "chain":
            if kind != "base":
                self.backbone.append(i)
                self.last_separation = 1
            return i - 1
        if kind == "base":
            return i - 1
        k = len(self.backbone)
        self.backbone.append(i)
        p = k & (k - 1)
        self.last_separation = k - p
        return self.backbone[p]


def implied_tree(kinds: list[str], mode: str) -> SpanningTree:
    rule = ImpliedTree(mode)
    return SpanningTree(list(range(len(kinds))), {i: rule.add(kind) for i, kind in enumerate(kinds)})


def build_tree(adj: list[set[int]], mode: str = "min_depth") -> SpanningTree:
    if mode == "min_depth":
        return min_depth_tree(adj)
    if mode == "chain":
        return chain_tree(len(adj))
    raise ValueError(f"unknown tree mode {mode}")
