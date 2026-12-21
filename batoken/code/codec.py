"""BAToken encoding and certified decoding (Algorithm 1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from ..geometry.quantize import (
    OutOfRangeError,
    ProgressiveRotationCode,
    ProgressiveTorsionCode,
    ProgressiveTranslationCode,
)
from ..geometry.se3 import Frame, frame_from_three_atoms, relative_transform
from ..structure import Structure
from ..tiles.dictionary import TileDictionary
from ..tiling import Tiling, tile_structure
from .certificate import AtomBoundTerms, Certificate, closed_form_bound, paper_bound
from .tree import IMPLIED_TREES, ImpliedTree, SpanningTree, anchored_bfs_tree, build_tree, contact_pairs, tile_graph

Q = tuple[int, tuple[int, ...]]    # a progressive code: base index and residual indices


@dataclass
class CodecConfig:
    rot_n_base: int = 8                # base partition of SO(3): rot_n_base^3 cells
    trans_half_extent: float = 24.0    # tree and interface translations, Angstrom
    trans_n_base: int = 12
    far_half_extent: float = 256.0     # any transform whose translation exceeds the near range;
    far_n_base: int = 16               # written with extra residual levels to match near precision
    torsion_n_base: int = 36
    torsion_levels: int | str = "auto"
    auto_torsion_fraction: float = 0.5  # auto: residual RMS <= fraction * epsilon
    max_levels: int = 24
    tree: str = "min_depth"            # min_depth (contacts, default) | fenwick | chain (implied by chemical order)
    # implied trees: a tree edge spanning at least this many backbone tiles always uses the far lattice,
    # so the token layout follows from chemistry; shorter edges use it only when out of the near range
    far_min_separation: dict = field(default_factory=lambda: {"residue": 16, "sugar_phosphate": 8,
                                                              "fragment": 4})
    tree_contact_cutoff: float = 4.5   # heavy-atom distance for tile-graph contact edges
    interface_cutoff: float = 5.0      # heavy-atom distance for interface tokens
    max_tiles: int = 16384             # pointer vocabulary per entity (large rRNA chains)
    max_entities: int = 64

    @staticmethod
    def from_dict(d: dict) -> "CodecConfig":
        names = {f.name for f in fields(CodecConfig)}
        return CodecConfig(**{k: v for k, v in d.items() if k in names})

    @staticmethod
    def from_yaml(path: str | Path, section: str = "codec") -> "CodecConfig":
        import yaml
        return CodecConfig.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")).get(section, {}))

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def far_extra_levels(self) -> int:
        """Residual levels a far translation carries beyond k, so its cell is no larger than a near one.

        Only the implied trees use this; the default contact tree keeps the original
        serialization, where a far translation carries k levels like any other.
        """
        if not self.implied_tree:
            return 0
        near = 2.0 * self.trans_half_extent / self.trans_n_base
        far = 2.0 * self.far_half_extent / self.far_n_base
        return max(0, int(np.ceil(np.log2(far / near) - 1e-9)))

    @property
    def implied_tree(self) -> bool:
        return self.tree in IMPLIED_TREES

    def force_far(self, kind: str, separation: int) -> bool:
        s = self.far_min_separation.get(kind)
        return self.implied_tree and s is not None and separation >= s


# --------------------------------------------------------------------- code
@dataclass
class TileCode:
    template: int
    torsions: list[Q]
    parent: int = -1                   # serialization index of the parent tile (root: -1); implied or <ptr>
    rot: Q | None = None
    trans: Q | None = None
    far: bool = False                  # translation written with the far code


@dataclass
class EntityCode:
    kind: str
    tiles: list[TileCode] = field(default_factory=list)


@dataclass
class PairRecord:
    kind: str                          # "int": interface contact, "link": placement without contact
    ent_a: int
    tile_a: int
    ent_b: int
    tile_b: int
    rot: Q
    trans: Q
    far: bool = False


@dataclass
class TesseraCode:
    k: int
    k_torsion: int
    entities: list[EntityCode]
    records: list[PairRecord] = field(default_factory=list)

    @property
    def n_tiles(self) -> int:
        return sum(len(e.tiles) for e in self.entities)


@dataclass
class Decoded:
    coords: np.ndarray
    elements: list[str]
    atom_names: list[str]
    tile_of_atom: np.ndarray
    entity_of_tile: list[int]
    tile_templates: list[int]
    tile_frames: list[Frame]
    tile_slices: list[slice]

    def to_structure(self, dictionary: TileDictionary) -> Structure:
        chains = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
        res_names, res_ids, chain_ids, het = [], [], [], []
        for t, sl in enumerate(self.tile_slices):
            tmpl = dictionary[self.tile_templates[t]]
            n = sl.stop - sl.start
            res_names += [tmpl.component[:3]] * n
            res_ids += [t + 1] * n
            chain_ids += [chains[self.entity_of_tile[t] % len(chains)]] * n
            het += [tmpl.kind == "fragment"] * n
        return Structure(self.coords, self.elements, self.atom_names, res_names, res_ids, chain_ids,
                         hetero=np.array(het, dtype=bool))


@dataclass
class EncodeResult:
    code: TesseraCode
    tokens: list[int]
    certificate: Certificate
    tiling: Tiling
    target_coords: np.ndarray          # true coordinates in the decoded frame, decoded atom order
    ideal_coords: np.ndarray           # x~: decoded tiles placed by the exact frames (frame error = |x^ - x~|)
    atom_index: np.ndarray             # tiling.structure atom index of each decoded atom
    bound_terms: AtomBoundTerms
    serial_tiles: list[list[int]] = field(default_factory=list)  # per entity: tiling tile index at each code position


class UncertifiableError(ValueError):
    pass


# -------------------------------------------------------------------- codec
class Codec:
    def __init__(self, dictionary: TileDictionary, config: CodecConfig | None = None, ligand_fragmenter=None):
        from .tokens import Vocabulary
        self.dictionary = dictionary
        self.config = config or CodecConfig()
        c = self.config
        self.rot_code = ProgressiveRotationCode(c.rot_n_base)
        self.trans_code = ProgressiveTranslationCode(c.trans_half_extent, c.trans_n_base)
        self.far_code = ProgressiveTranslationCode(c.far_half_extent, c.far_n_base)
        self.torsion_code = ProgressiveTorsionCode(c.torsion_n_base)
        self.vocab = Vocabulary(dictionary, c)
        self.ligand_fragmenter = ligand_fragmenter

    # ---------------------------------------------------------------- encode
    def encode(self, structure: Structure | None = None, epsilon: float | None = None, k: int | None = None,
               tiling: Tiling | None = None, anchor: dict[int, dict[int, float]] | None = None) -> EncodeResult:
        """``anchor`` (min_depth tree only): entity index -> {tile index within the entity: rank}, the
        serialization position of the corresponding tile in a reference code; that entity's tree is
        then the BFS anchored to the reference (tree.anchored_bfs_tree) instead of the BFS from the
        graph centre. Used for the after state s' of a world-model pair, anchored to s."""
        if tiling is None:
            tiling = tile_structure(structure, self.dictionary, self.ligand_fragmenter)
        if not tiling.tiles:
            raise ValueError("no atom of the structure is covered by the tile dictionary")
        if epsilon is None and k is None:
            raise ValueError("give a tolerance epsilon or a level k")
        c, D, s = self.config, self.dictionary, tiling.structure

        # 1. tile frames and torsions
        frames, local_obs, tor_true = [], [], []
        for ti in tiling.tiles:
            t = D[ti.template]
            x = s.coords[ti.atoms]
            F = frame_from_three_atoms(*x[list(t.frame_atoms)])
            loc = F.apply_inverse(x)
            frames.append(F)
            local_obs.append(loc)
            tor_true.append(t.measure_torsions(loc))
        kt = self._torsion_levels(tiling, local_obs, tor_true, epsilon)
        tor_codes = [[self.torsion_code.encode(a, kt) for a in tor] for tor in tor_true]
        p_hat = [D[ti.template].build(np.array([self.torsion_code.decode(b, r) for b, r in tc]))
                 for ti, tc in zip(tiling.tiles, tor_codes)]

        # 2. one low-depth spanning tree per entity
        trees, serial, forced = self._entity_trees(tiling, frames, anchor)
        records = self._pair_records(tiling, frames, serial)

        # exact transforms of every tree edge (keyed by child tile) and record
        edge_T = {}
        for ei, ent in enumerate(tiling.entities):
            for v in trees[ei].order[1:]:
                edge_T[ent.tiles[v]] = relative_transform(frames[ent.tiles[trees[ei].parent[v]]], frames[ent.tiles[v]])
        ent_tiles = [[e.tiles[v] for v in trees[ei].order] for ei, e in enumerate(tiling.entities)]
        rec_T = [relative_transform(frames[ent_tiles[r.ent_a][r.tile_a]], frames[ent_tiles[r.ent_b][r.tile_b]])
                 for r in records]
        def code_of(T: Frame, force: bool = False) -> str:
            return "far" if force or not self.trans_code.contains(T.t) else "near"

        # 3. certificate terms along each decoding path
        theta0 = self.rot_code.theta(0)
        tau0 = {"near": self.trans_code.error_bound(0),
                "far": self.far_code.error_bound(0) * 2.0 ** -c.far_extra_levels}
        paths: dict[int, list[tuple[str, int]]] = {}      # global tile -> [(code, child tile)]
        for ei, ent in enumerate(tiling.entities):
            tree = trees[ei]
            if ei == 0:
                prefix, start = [], tree.root
            else:
                ri = next(n for n, r in enumerate(records) if r.ent_b == ei)
                rec = records[ri]
                ta = ent_tiles[rec.ent_a][rec.tile_a]
                start = trees[ei].order[rec.tile_b]
                prefix = paths[ta] + [(code_of(rec_T[ri]), ent.tiles[start])]
            for v in tree.order:
                paths[ent.tiles[v]] = prefix + [(code_of(edge_T[ent.tiles[ch]], forced.get(ent.tiles[ch], False)),
                                                 ent.tiles[ch]) for ch in tree.path_edges(start, v)]

        order = [g for tiles in ent_tiles for g in tiles]
        residual, slope, targets, ideals, atom_index = [], [], [], [], []
        for g in order:
            ti = tiling.tiles[g]
            x_tilde = frames[g].apply(p_hat[g])
            x_true = s.coords[ti.atoms]
            residual.append(np.linalg.norm(x_tilde - x_true, axis=1))
            sl = np.zeros(len(x_true))
            for code, child in paths[g]:
                sl += tau0[code] + theta0 * np.linalg.norm(x_tilde - frames[child].t, axis=1)
            slope.append(sl)
            targets.append(x_true)
            ideals.append(x_tilde)
            atom_index.append(ti.atoms)
        terms = AtomBoundTerms(np.concatenate(residual), np.concatenate(slope))

        if k is None:
            k = terms.choose_levels(epsilon, c.max_levels)
            if k is None:
                raise UncertifiableError(
                    f"intra-tile residual RMS {np.sqrt(np.mean(terms.residual ** 2)):.3f} A exceeds "
                    f"epsilon={epsilon}; raise torsion levels or extend the dictionary")

        # 4. quantize transforms at level k
        root0 = order[0]
        entities = []
        for ei, ent in enumerate(tiling.entities):
            tree = trees[ei]
            pos = {v: n for n, v in enumerate(tree.order)}
            tcs = []
            for v in tree.order:
                g = ent.tiles[v]
                tc = TileCode(tiling.tiles[g].template, tor_codes[g])
                if tree.parent[v] != -1:
                    tc.parent = pos[tree.parent[v]]
                    tc.rot, tc.trans, tc.far = self._quantize(edge_T[g], k, forced.get(g, False))
                tcs.append(tc)
            entities.append(EntityCode(ent.kind, tcs))
        for r, T in zip(records, rec_T):
            r.rot, r.trans, r.far = self._quantize(T, k)
        code = TesseraCode(k, kt, entities, records)
        tokens = self.vocab.serialize(code)

        depth = max(len(p) for p in paths.values())
        rho = max(float(np.linalg.norm(p, axis=1).max()) for p in p_hat)
        on_path = {child for p in paths.values() for _, child in p}
        rec_child = {ent_tiles[r.ent_b][r.tile_b]: T for r, T in zip(records, rec_T)}
        max_edge = max([float(np.linalg.norm(edge_T[g].t)) for g in on_path if g in edge_T]
                       + [float(np.linalg.norm(T.t)) for g, T in rec_child.items() if g in on_path] + [0.0])
        residual_rms = float(np.sqrt(np.mean(terms.residual ** 2)))
        pts = np.concatenate(ideals + [np.array([frames[g].t for g in order])])
        diameter = 2.0 * float(np.linalg.norm(pts - pts.mean(0), axis=1).max())
        cert = Certificate(
            epsilon=epsilon, k=k, k_torsion=kt, rmsd_bound=terms.rms(k), max_atom_bound=terms.max(k),
            residual_rms=float(np.sqrt(np.mean(terms.residual ** 2))),
            paper_bound=paper_bound(depth, rho, k, self.trans_code.delta(0), theta0),
            closed_form_bound=closed_form_bound(depth, rho, max_edge, residual_rms, k,
                                                self.trans_code.delta(0), theta0, diameter),
            max_edge=max_edge, diameter=diameter,
            depth=depth, rho=rho, n_tokens=len(tokens), n_tiles=len(order), n_atoms=len(terms.residual))
        G = frames[root0].inverse()
        return EncodeResult(code, tokens, cert, tiling, G.apply(np.concatenate(targets)),
                            G.apply(np.concatenate(ideals)), np.concatenate(atom_index), terms, ent_tiles)

    def _torsion_levels(self, tiling, local_obs, tor_true, epsilon) -> int:
        c = self.config
        if isinstance(c.torsion_levels, int):
            return c.torsion_levels
        if epsilon is None:
            return 4
        prev = np.inf
        for kt in range(c.max_levels + 1):
            res = []
            for ti, loc, tor in zip(tiling.tiles, local_obs, tor_true):
                q = [self.torsion_code.decode(*self.torsion_code.encode(a, kt)) for a in tor]
                res.append(np.linalg.norm(self.dictionary[ti.template].build(np.array(q)) - loc, axis=1))
            rms = float(np.sqrt(np.mean(np.concatenate(res) ** 2)))
            if rms <= c.auto_torsion_fraction * epsilon or prev - rms < 1e-3:
                return kt
            prev = rms
        return c.max_levels

    def _entity_trees(self, tiling: Tiling, frames, anchor: dict[int, dict[int, float]] | None = None):
        """Trees per entity, serialization positions, and tree edges forced onto the far lattice."""
        trees, serial, forced = [], {}, {}
        local_of = {g: (ei, n) for ei, e in enumerate(tiling.entities) for n, g in enumerate(e.tiles)}
        for ei, ent in enumerate(tiling.entities):
            if self.config.implied_tree:
                rule = ImpliedTree(self.config.tree)
                parent = {}
                for v, g in enumerate(ent.tiles):
                    kind = self.dictionary[tiling.tiles[g].template].kind
                    parent[v] = rule.add(kind)
                    forced[g] = self.config.force_far(kind, rule.last_separation)
                    serial[g] = (ei, v)
                trees.append(SpanningTree(list(range(len(ent.tiles))), parent))
                continue
            bonded = {tuple(sorted((local_of[u][1], local_of[v][1]))) for u, _, v, _ in tiling.inter_bonds
                      if local_of[u][0] == ei and local_of[v][0] == ei}
            groups = [tiling.tiles[g].atoms for g in ent.tiles]
            contacts = contact_pairs(groups, tiling.structure.coords, self.config.tree_contact_cutoff)
            origins = np.array([frames[g].t for g in ent.tiles])
            adj = tile_graph(len(ent.tiles), bonded, contacts, origins)
            if anchor and anchor.get(ei) and self.config.tree == "min_depth":
                tree = anchored_bfs_tree(adj, anchor[ei])
            else:
                tree = build_tree(adj, self.config.tree)
            trees.append(tree)
            for n, v in enumerate(tree.order):
                serial[ent.tiles[v]] = (ei, n)
        return trees, serial, forced

    def _pair_records(self, tiling: Tiling, frames, serial) -> list[PairRecord]:
        ents = tiling.entities
        records = []
        for b in range(1, len(ents)):
            for a in range(b):
                groups = [tiling.tiles[g].atoms for g in ents[a].tiles + ents[b].tiles]
                na = len(ents[a].tiles)
                for i, j in sorted(contact_pairs(groups, tiling.structure.coords, self.config.interface_cutoff)):
                    if i < na <= j:
                        ga, gb = ents[a].tiles[i], ents[b].tiles[j - na]
                        records.append(PairRecord("int", a, serial[ga][1], b, serial[gb][1], (0, ()), (0, ())))
            if not any(r.ent_b == b for r in records):
                best = min(((np.linalg.norm(frames[ga].t - frames[gb].t), ga, gb)
                            for a in range(b) for ga in ents[a].tiles for gb in ents[b].tiles))
                _, ga, gb = best
                records.append(PairRecord("link", serial[ga][0], serial[ga][1], b, serial[gb][1], (0, ()), (0, ())))
        records.sort(key=lambda r: (r.ent_b, r.ent_a, r.tile_a, r.tile_b))
        return records

    def _quantize(self, T: Frame, k: int, force_far: bool = False) -> tuple[Q, Q, bool]:
        far = force_far or not self.trans_code.contains(T.t)
        code = self.far_code if far else self.trans_code
        if not code.contains(T.t):
            raise OutOfRangeError(f"relative translation {np.linalg.norm(T.t):.1f} A exceeds the far code range; "
                                  f"increase far_half_extent")
        rb, rr = self.rot_code.encode(T.R, k)
        tb, tr = code.encode(T.t, k + self.config.far_extra_levels if far else k)
        return (rb, tuple(rr)), (tb, tuple(tr)), far

    # ---------------------------------------------------------------- decode
    def dequantize(self, rot: Q, trans: Q, far: bool = False) -> Frame:
        tc = self.far_code if far else self.trans_code
        return Frame(self.rot_code.decode(rot[0], list(rot[1])), tc.decode(trans[0], list(trans[1])))

    def decode(self, code: TesseraCode | list[int]) -> Decoded:
        if not isinstance(code, TesseraCode):
            code = self.vocab.parse(code)
        D = self.dictionary
        local_frames = []
        for ent in code.entities:
            fr = []
            for n, tc in enumerate(ent.tiles):
                if n == 0:
                    fr.append(Frame.identity())
                else:
                    fr.append(fr[tc.parent].compose(self.dequantize(tc.rot, tc.trans, far=tc.far)))
            local_frames.append(fr)
        placement = {0: Frame.identity()}
        for r in code.records:
            if r.ent_b not in placement and r.ent_a in placement:
                T = self.dequantize(r.rot, r.trans, far=r.far)
                placement[r.ent_b] = (placement[r.ent_a].compose(local_frames[r.ent_a][r.tile_a])
                                      .compose(T).compose(local_frames[r.ent_b][r.tile_b].inverse()))
        missing = set(range(len(code.entities))) - set(placement)
        if missing:
            raise ValueError(f"entities {sorted(missing)} have no placement record")

        coords, elements, names, tile_of_atom, ent_of_tile, tmpls, gframes, slices = [], [], [], [], [], [], [], []
        start = 0
        for ei, ent in enumerate(code.entities):
            for n, tc in enumerate(ent.tiles):
                t = D[tc.template]
                F = placement[ei].compose(local_frames[ei][n])
                tor = np.array([self.torsion_code.decode(b, list(r)) for b, r in tc.torsions])
                coords.append(F.apply(t.build(tor)))
                elements += t.elements
                names += t.atom_names
                tile_of_atom += [len(tmpls)] * t.n_atoms
                ent_of_tile.append(ei)
                tmpls.append(tc.template)
                gframes.append(F)
                slices.append(slice(start, start + t.n_atoms))
                start += t.n_atoms
        return Decoded(np.concatenate(coords), elements, names, np.array(tile_of_atom), ent_of_tile,
                       tmpls, gframes, slices)
