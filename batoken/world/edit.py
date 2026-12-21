"""The after state of a transition written as a local edit of the before state (update 01, #11-12).

The world model does not rewrite s' from scratch. It writes which tiles of s near the action change
and how; s' is s with those tiles rewritten:

    <bos> s <sep> a <sep> EDIT <eos>
    EDIT = [(<int>|<link>) PLACEMENT] (<eref:e> <ptr:i> <tile:id> TOR* DROT DTRANS)* <eos>

* Local: only tiles of residues within ALLOW_RADIUS of the action site may be edited (grammar).
  The site is the residues the action names; for partner arrival, the partner as placed by the
  PLACEMENT record, which comes first. The allowed set depends on s and a only.
* Increments: DROT DTRANS is the move of the tile as an increment of its own frame in s,
  F_new = F_old o Delta, on lattices whose centre cell is "no move" (DELTA_* in tokens.py; the
  near translation lattice has 1 A base cells over +-5.5 A, the far one 4 A cells over +-30 A).
  An unedited tile keeps its absolute position whatever its parent does (apply_edit re-quantizes
  the edges of s accordingly). The placement record is relative to the frame tile (a, i) has in s.
* The tiles an action names are required items with their identity fixed by the action; other
  edited tiles keep their component and protonation label.

The training target (extract_edit) edits the action's residues and the residues within RADIUS of
the site that moved more than ``tau`` (heavy-atom RMSD of the residue after superposing s' on s by
its background). Residues farther away are crystal-to-crystal variation, not the action's effect,
and are not targets. A consistency closure then adds (within ALLOW_RADIUS) unedited residues that
the partial edit would leave overlapping an edited residue or the partner, or bonded to one
through a bond stretched beyond its length in s'.

Every token of the sequence also carries the (entity, tile) it belongs to (sequence_owners); the
model adds the <eref:e> and <ptr:i> embeddings to those tokens, so an item's <ptr:i> can find
tile i of s by attention instead of counting tiles.
"""

from __future__ import annotations

import copy

import numpy as np

from ..code.codec import Codec, EncodeResult, PairRecord, TesseraCode
from ..code.tokens import DELTA_FAR_BASE, DELTA_NEAR_BASE, DELTA_ROT_BASE, Action, CodeParser, Edit, TileEdit
from ..geometry.quantize import ProgressiveCubeCode
from ..geometry.se3 import Frame, frame_from_three_atoms, kabsch, relative_transform
from ..geometry.so3 import matrix_to_rotvec, rotvec_to_matrix

TAU = 1.0                 # A: residue heavy-atom RMSD above which a residue counts as changed
RADIUS = 8.0              # A: target residues lie within this distance of the action site
ALLOW_RADIUS = 12.0       # A: the grammar allows edits within this distance (closure margin)
CLOSURE_CLASH = 1.6       # A: closure adds an unedited residue this close to an edited one (validity: 1.5)
CLOSURE_STRETCH = 0.5     # A: closure adds an unedited residue whose bond to an edited one is this much
                          #    longer than in s' (2.0 A absolute when s' lacks the atoms)
CLOSURE_ROUNDS = 10
CORE_DEV = 2.0            # A: residues deviating more are excluded from the background superposition
BACKBONE_NAMES = ("N", "CA", "C", "O", "P", "C4'", "C1'", "O3'")

DELTA_ROT = ProgressiveCubeCode(np.pi, DELTA_ROT_BASE)        # rotation vector; identity = centre cell
DELTA_NEAR = ProgressiveCubeCode(5.5, DELTA_NEAR_BASE)        # 1 A base cells
DELTA_FAR = ProgressiveCubeCode(30.0, DELTA_FAR_BASE)         # 4 A base cells


class EditRangeError(ValueError):
    """A tile moves farther than the increment lattice covers (30 A)."""


# ---------------------------------------------------------------- increments
def encode_delta(D: Frame, k: int, far_extra: int):
    """(rot, trans, far) codes of an increment: k residual levels, k + far_extra on the far lattice."""
    rv = matrix_to_rotvec(D.R)
    rot = DELTA_ROT.encode(np.clip(rv, -np.pi, np.pi), k)
    if DELTA_NEAR.contains(D.t):
        return (rot[0], tuple(rot[1])), (*_t(DELTA_NEAR.encode(D.t, k)),), False
    if DELTA_FAR.contains(D.t):
        return (rot[0], tuple(rot[1])), (*_t(DELTA_FAR.encode(D.t, k + far_extra)),), True
    raise EditRangeError(f"tile moves {np.linalg.norm(D.t):.1f} A")


def _t(code):
    return code[0], tuple(code[1])


def decode_delta(rot, trans, far: bool) -> Frame:
    R = rotvec_to_matrix(DELTA_ROT.decode(rot[0], list(rot[1])))
    t = (DELTA_FAR if far else DELTA_NEAR).decode(trans[0], list(trans[1]))
    return Frame(R, t)


# ------------------------------------------------------------------ frames
def global_frames(codec: Codec, code: TesseraCode) -> list[list[Frame]]:
    """Decoded global frame of every tile (the frames Codec.decode places templates with)."""
    local = []
    for ent in code.entities:
        fr = []
        for n, tc in enumerate(ent.tiles):
            fr.append(Frame.identity() if n == 0 else fr[tc.parent].compose(codec.dequantize(tc.rot, tc.trans, tc.far)))
        local.append(fr)
    placement = {0: Frame.identity()}
    for r in code.records:
        if r.ent_b not in placement and r.ent_a in placement:
            T = codec.dequantize(r.rot, r.trans, far=r.far)
            placement[r.ent_b] = (placement[r.ent_a].compose(local[r.ent_a][r.tile_a])
                                  .compose(T).compose(local[r.ent_b][r.tile_b].inverse()))
    return [[placement[e].compose(F) for F in local[e]] for e in range(len(code.entities))]


def _walk(codec: Codec, s: TesseraCode, decide):
    """Rewrite s tile by tile in serialization order.

    ``decide(e, n, F_old)`` returns the TileEdit for tile (e, n) or None (F_old: the tile's frame in
    s). An edited tile moves to F_old o Delta (its edge to its parent re-quantized); an unedited tile
    whose parent moved gets its edge re-quantized so it stays where it was. A moved root has no edge:
    its children's edges carry the move, so the decoded result differs from the frames below by one
    rigid motion. Returns (new code, frames in s, current frames, moved tiles, items)."""
    new = copy.deepcopy(s)
    old = global_frames(codec, s)
    cur = [list(f) for f in old]
    moved, items = set(), []
    for e, ent in enumerate(new.entities):
        for n, tc in enumerate(ent.tiles):
            p = tc.parent if n > 0 else None
            it = decide(e, n, old[e][n])
            if it is not None:
                items.append(it)
                tc.template, tc.torsions = it.template, list(it.torsions)
                target = old[e][n].compose(decode_delta(it.rot, it.trans, it.far))
                if n > 0:
                    tc.rot, tc.trans, tc.far = codec._quantize(relative_transform(cur[e][p], target), s.k)
                    cur[e][n] = cur[e][p].compose(codec.dequantize(tc.rot, tc.trans, tc.far))
                else:
                    cur[e][n] = target
                moved.add((e, n))
            elif n > 0 and (e, p) in moved:
                tc.rot, tc.trans, tc.far = codec._quantize(relative_transform(cur[e][p], old[e][n]), s.k)
                cur[e][n] = cur[e][p].compose(codec.dequantize(tc.rot, tc.trans, tc.far))
                moved.add((e, n))
    for r in new.records:                      # keep entities in place when a tile they hang on moved
        if (r.ent_a, r.tile_a) in moved or (r.ent_b, r.tile_b) in moved:
            r.rot, r.trans, r.far = codec._quantize(relative_transform(cur[r.ent_a][r.tile_a], cur[r.ent_b][r.tile_b]), s.k)
    return new, old, cur, moved, items


def _partner_frame(codec: Codec, old, place: PairRecord) -> Frame:
    """Frame of partner tile ``place.tile_b`` as placed by the record (relative to s)."""
    return old[place.ent_a][place.tile_a].compose(codec.dequantize(place.rot, place.trans, place.far))


def apply_edit(codec: Codec, s: TesseraCode, edit: Edit, partner=None) -> TesseraCode:
    """The after state: s with the edit applied (and the partner entity placed, for partner arrival).
    The result keeps the serialization of s, so positions stay valid across multi-step rollouts."""
    by = {(it.entity, it.tile): it for it in edit.items}
    new, old, cur, _, _ = _walk(codec, s, lambda e, n, F: by.get((e, n)))
    if edit.place is not None:
        if partner is None:
            raise ValueError("the edit places a partner but none was given")
        pl = edit.place
        P = _partner_frame(codec, old, pl)
        rot, trans, far = codec._quantize(relative_transform(cur[pl.ent_a][pl.tile_a], P), s.k)
        new.entities.append(copy.deepcopy(partner))
        new.records.append(PairRecord(pl.kind, pl.ent_a, pl.tile_a, len(s.entities), pl.tile_b, rot, trans, far))
    return new


# --------------------------------------------------------------- local sets
def required_tiles(actions: list[Action]) -> dict[tuple[int, int], int]:
    return {(a.entity, a.tile): a.template for a in actions if a.kind in ("mutate", "protonate")}


def partner_of(actions: list[Action]):
    return next((a.new_entity for a in actions if a.kind == "bind"), None)


def placed_partner_coords(codec: Codec, s: TesseraCode, place: PairRecord, partner) -> np.ndarray:
    """Heavy-atom coordinates of the partner entity as placed by ``place`` (frame of decoded s)."""
    alone = TesseraCode(s.k, s.k_torsion, [partner], [])
    dec = codec.decode(alone)
    Lj = global_frames(codec, alone)[0][place.tile_b]
    P = _partner_frame(codec, global_frames(codec, s), place)
    return P.compose(Lj.inverse()).apply(dec.coords)


class LocalSets:
    """Residues of decoded s and their distance to the action site (computed once per (s, a))."""

    def __init__(self, codec: Codec, s: TesseraCode, actions: list[Action]):
        from .evaluate import decoded_residues
        self.codec, self.s, self.actions = codec, s, actions
        self.res = decoded_residues(codec, s)
        self.xyz = [np.array(list(r.atoms.values())) for r in self.res]
        self.req = required_tiles(actions)
        self.partner = partner_of(actions)

    def site_coords(self, place: PairRecord | None = None) -> np.ndarray:
        """Heavy atoms of the action site: the residues the action names, or the partner as placed."""
        if self.partner is not None:
            if place is None:
                return np.zeros((0, 3))
            return placed_partner_coords(self.codec, self.s, place, self.partner)
        site = [x for r, x in zip(self.res, self.xyz) if any(t in self.req for t in r.tiles)]
        return np.concatenate(site) if site else np.zeros((0, 3))

    def tiles(self, radius: float, place: PairRecord | None = None) -> set[tuple[int, int]]:
        """Tiles of the residues with a heavy atom within ``radius`` of the site, plus required tiles."""
        from scipy.spatial import cKDTree
        if self.partner is not None and place is None:
            return set()
        site = self.site_coords(place)
        out = set(self.req)
        if len(site) == 0:
            return out
        tree = cKDTree(site)
        for r, x in zip(self.res, self.xyz):
            if len(x) and np.isfinite(tree.query(x, k=1, distance_upper_bound=radius)[0]).any():
                out |= set(r.tiles)
        return out

    def distances(self, place: PairRecord | None = None) -> dict[tuple[int, int], float]:
        """(entity, tile) -> smallest heavy-atom distance of its residue to the site (missing: no site)."""
        from scipy.spatial import cKDTree
        site = self.site_coords(place)
        if len(site) == 0:
            return {}
        tree = cKDTree(site)
        out = {}
        for r, x in zip(self.res, self.xyz):
            d = float(tree.query(x, k=1)[0].min()) if len(x) else float("inf")
            for t in r.tiles:
                out[t] = d
        return out


# ------------------------------------------------------------- diagnostics
FRAME_ROLES = ("other", "rot_base", "rot_res1", "rot_rest", "tr_base", "tr_res1", "tr_rest")
VARIANTS = ("zero", "reversed", "half", "double")


def frame_roles(vocab, edit_tokens) -> np.ndarray:
    """Per token of an edit string, its index in FRAME_ROLES: the base and residual tokens of each
    item's DROT / DTRANS. The placement record of partner arrival (<int>|<link> <eref> <ptr> <eref>
    <ptr> ROT TRANS, first in the string) and all non-frame tokens are "other".

    The record also contains <eref> tokens, so items cannot be recognised by the first <eref>
    (verified in smoke regression). The record is skipped by
    its structure: 5 head tokens, then one ROT and one TRANS block."""
    out = np.zeros(len(edit_tokens), dtype=np.int8)
    cls_of = [vocab.lookup(int(x))[0] for x in edit_tokens]
    i = 0
    if cls_of and cls_of[0] in ("int", "link"):
        i = 5                                            # <int|link> <eref:a> <ptr:i> <eref:b> <ptr:j>
        for base, res in (("rot", ("rotr",)), (("tr", "ftr"), ("trr",))):
            if i < len(cls_of) and cls_of[i] in ((base,) if isinstance(base, str) else base):
                i += 1
                while i < len(cls_of) and cls_of[i] in res:
                    i += 1
    block, depth = None, 0
    for j in range(i, len(cls_of)):
        cls = cls_of[j]
        if cls == "rot":
            block, depth, out[j] = "rot", 0, 1
        elif cls in ("tr", "ftr"):
            block, depth, out[j] = "tr", 0, 4
        elif cls == "rotr" and block == "rot":
            depth += 1
            out[j] = 2 if depth == 1 else 3
        elif cls == "trr" and block == "tr":
            depth += 1
            out[j] = 5 if depth == 1 else 6
        else:
            block = None
    return out


def vary_edit(codec: Codec, edit: Edit, how: str) -> Edit:
    """The same edit with every item's increment replaced (identity, template and torsions kept):
    zero = no move, reversed = the inverse move, half / double = rotation vector and translation
    scaled by 0.5 / 2. Raises EditRangeError when a scaled move leaves the increment lattice."""
    out = copy.deepcopy(edit)
    for it in out.items:
        D = decode_delta(it.rot, it.trans, it.far)
        if how == "zero":
            N = Frame.identity()
        elif how == "reversed":
            N = D.inverse()
        elif how in ("half", "double"):
            f = 0.5 if how == "half" else 2.0
            rv = matrix_to_rotvec(D.R) * f
            ang = float(np.linalg.norm(rv))
            if ang > 0.999 * np.pi:
                rv = rv * (0.999 * np.pi / ang)
            N = Frame(rotvec_to_matrix(rv), D.t * f)
        else:
            raise ValueError(f"unknown variant {how}")
        it.rot, it.trans, it.far = encode_delta(N, len(it.rot[1]), codec.config.far_extra_levels)
    return out


def edit_parser(codec: Codec, s: TesseraCode, actions: list[Action], local: LocalSets | None = None) -> CodeParser:
    local = local or LocalSets(codec, s, actions)
    # field names: edit_tiles / edit_tiles_fn. NOT "allowed": that is CodeParser.allowed(), the
    # grammar's method, and a same-named dataclass field shadows it (verified in smoke regression).
    kw = {"edit_tiles_fn": lambda place: local.tiles(ALLOW_RADIUS, place)} if local.partner is not None \
        else {"edit_tiles": local.tiles(ALLOW_RADIUS)}
    return CodeParser(codec.vocab, mode="edit", context=s, required=local.req, partner=local.partner, **kw)


def parse_edit(codec: Codec, s: TesseraCode, actions: list[Action], tokens,
               raise_errors: bool = False) -> Edit | None:
    """Parsed edit, or None when the string is not a valid edit of s; with ``raise_errors`` the
    underlying exception propagates (tests and debugging: errors used to be swallowed here)."""
    p = edit_parser(codec, s, actions)
    try:
        for t in tokens:
            p.feed(int(t))
    except Exception:  # noqa: BLE001
        if raise_errors:
            raise
        return None
    return p.result if p.done else None


def split_edit_example(codec: Codec, tokens, start: int) -> tuple[TesseraCode, list[Action], Edit]:
    """(s, actions, edit) of a training sequence <bos> s <sep> a... <sep> EDIT <eos>."""
    vocab = codec.vocab
    tokens = [int(t) for t in tokens]
    sep = vocab.id("sep")
    i1 = tokens.index(sep)
    s = vocab.parse(tokens[:i1] + [vocab.id("eos")])
    acts, p = [], None
    for t in tokens[i1 + 1:start - 1]:
        if p is None:
            p = CodeParser(vocab, mode="action", k=s.k, kt=s.k_torsion, context=s)
        p.feed(t)
        if p.done:
            acts.append(p.result)
            p = None
    edit = parse_edit(codec, s, acts, tokens[start:])
    if edit is None:
        raise ValueError("target is not a valid edit of s")
    return s, acts, edit


def edit_token_roles(vocab, edit: Edit, k: int, kt: int) -> list[tuple]:
    """Per token of serialize_edit(edit): ("place",), ("item", entity, tile, field) with field in
    eref / ptr / tile / tor / frame, or ("eos",)."""
    F = vocab.config.far_extra_levels
    out = []
    if edit.place is not None:
        out += [("place",)] * (5 + (1 + k) + (1 + k + (F if edit.place.far else 0)))
    for it in edit.items:
        key = ("item", it.entity, it.tile)
        out += [key + ("eref",), key + ("ptr",), key + ("tile",)]
        out += [key + ("tor",)] * (len(it.torsions) * (1 + kt))
        out += [key + ("frame",)] * ((1 + k) + (1 + k + (F if it.far else 0)))
    return out + [("eos",)]


# ------------------------------------------------------------------ owners
NONE = (-1, -1)


def s_owners(vocab, s: TesseraCode) -> list[tuple[int, int]]:
    """Owners of <bos> s <sep>: (entity, position) for the tokens of a tile, (-1, -1) otherwise."""
    from .evaluate import token_owners
    tile, _ = token_owners(vocab, s)                     # for serialize(s)[1:], i.e. <k> ... <eos>
    offs = np.cumsum([0] + [len(e.tiles) for e in s.entities])
    ent = np.searchsorted(offs, tile, side="right") - 1
    body = [(int(e), int(g - offs[e])) if g >= 0 else NONE for g, e in zip(tile[:-1], ent[:-1])]
    return [NONE] + body + [NONE]


def action_owners(vocab, actions: list[Action], n_entities: int, k: int, kt: int) -> list[tuple[int, int]]:
    """Owners of the action tokens: mutate / protonate <act> <eref:e> <ptr:i> <tile> ->
    none, (e, -1), (e, i), (e, i); bind <act> ENTITY -> none, then (n_entities, j) for the tokens of
    the partner's tile j."""
    from .evaluate import token_owners
    out = []
    for a in actions:
        if a.kind in ("mutate", "protonate"):
            out += [NONE, (a.entity, -1), (a.entity, a.tile), (a.entity, a.tile)]
        elif a.kind == "bind":
            tile, _ = token_owners(vocab, TesseraCode(k, kt, [a.new_entity], []))
            out += [NONE] + [(n_entities, int(g)) if g >= 0 else NONE for g in tile[2:-1]]
        else:
            raise ValueError(f"owners of a {a.kind} action are not defined")
    return out


def edit_owners(vocab, edit: Edit, k: int, kt: int) -> list[tuple[int, int]]:
    """Owners of the edit tokens, matching CodeParser(mode="edit").owner token by token."""
    out = []
    for r in edit_token_roles(vocab, edit, k, kt):
        if r[0] == "item":
            out.append((r[1], -1) if r[3] == "eref" else (r[1], r[2]))
        else:
            out.append(NONE)
    return out


def prefix_owners(vocab, s: TesseraCode, actions: list[Action]) -> np.ndarray:
    """Owners of <bos> s <sep> a... <sep>, as an (L, 2) int array."""
    return np.array(s_owners(vocab, s) + action_owners(vocab, actions, len(s.entities), s.k, s.k_torsion) + [NONE],
                    dtype=np.int32)


# --------------------------------------------------------------- extraction
def _entity_residues(tiling, ei: int):
    """Residues of one tiling entity in chemical order: (key, tile indices within the entity, component)."""
    s, out, last = tiling.structure, [], None
    for v, g in enumerate(tiling.entities[ei].tiles):
        a0 = tiling.tiles[g].atoms[0]
        key = (s.chain_ids[a0], int(s.res_ids[a0]), s.ins_codes[a0])
        if key != last:
            out.append((key, [], s.res_names[a0]))
            last = key
        out[-1][1].append(v)
    return out


def _atoms(tiling, coords, tiles) -> dict[str, np.ndarray]:
    names = tiling.structure.atom_names
    d = {}
    for g in tiles:
        for a in tiling.tiles[g].atoms:
            d[str(names[a])] = coords[a]
    return d


def _robust_superpose(pairs: list[tuple[dict, dict]], exclude: set[int]) -> Frame:
    """Transform taking after coordinates onto before coordinates, fitted on backbone atoms of the
    residue pairs not in ``exclude``, dropping residues deviating more than CORE_DEV (3 rounds)."""
    keep = [i for i in range(len(pairs)) if i not in exclude]
    T = None
    for _ in range(3):
        P, Q, owner = [], [], []
        for i in keep:
            b, a = pairs[i]
            for n in BACKBONE_NAMES:
                if n in a and n in b:
                    P.append(a[n])
                    Q.append(b[n])
                    owner.append(i)
        if len(P) < 3:
            break
        P, Q, owner = np.array(P), np.array(Q), np.array(owner)
        T = kabsch(P, Q)
        d = np.linalg.norm(T.apply(P) - Q, axis=1)
        dev = {i: float(np.sqrt(np.mean(d[owner == i] ** 2))) for i in set(owner.tolist())}
        new = [i for i in keep if dev.get(i, np.inf) <= CORE_DEV]
        if len(new) < 3 or new == keep:
            break
        keep = new
    if T is None:
        raise ValueError("too few backbone atoms to superpose after onto before")
    return T


def extract_edit(codec: Codec, ra: EncodeResult, rb: EncodeResult, actions: list[Action],
                 chain_pairs: list[tuple[str, str]], partner_chain: str | None = None,
                 tau: float = TAU, radius: float = RADIUS) -> tuple[Edit, dict]:
    """The edit taking the before code ra.code to the after structure rb (both encoded at the same
    k and torsion levels), and statistics for the example metadata."""
    from .dataset import align
    D, s = codec.dictionary, ra.code
    k, kt = s.k, s.k_torsion
    F_extra = codec.config.far_extra_levels
    ta, tb = ra.tiling, rb.tiling
    Xs = np.zeros_like(ta.structure.coords)
    Xs[ra.atom_index] = ra.target_coords                     # true before coordinates, decoded frame
    pos_a = {g: (e, n) for e, tiles in enumerate(ra.serial_tiles) for n, g in enumerate(tiles)}
    req = required_tiles(actions)

    # residue correspondence, per compared chain
    res = []                                                 # (s tiles, s' tiles, comp_s, comp_s')
    for ca, cb in chain_pairs:
        ia = next((i for i, e in enumerate(ta.entities) if e.chain == ca), None)
        ib = next((i for i, e in enumerate(tb.entities) if e.chain == cb), None)
        if ia is None or ib is None:
            continue
        A, B = _entity_residues(ta, ia), _entity_residues(tb, ib)
        for i, j in align([(None, None, x[2]) for x in A], [(None, None, x[2]) for x in B]):
            res.append(([ta.entities[ia].tiles[v] for v in A[i][1]], [tb.entities[ib].tiles[v] for v in B[j][1]],
                        A[i][2], B[j][2]))
    if not res:
        raise ValueError("no residue of the before state corresponds to the after state")
    act_res = {r for r, (gs, _, _, _) in enumerate(res) if any(pos_a[g] in req for g in gs)}
    pairs_atoms = [(_atoms(ta, Xs, gs), _atoms(tb, tb.structure.coords, gw)) for gs, gw, _, _ in res]
    M = _robust_superpose(pairs_atoms, act_res)
    Y = M.apply(tb.structure.coords)                          # after coordinates in the decoded frame of s

    old = global_frames(codec, s)
    partner = partner_of(actions)
    ej = next((i for i, ent in enumerate(tb.entities) if ent.chain == partner_chain), None) if partner_chain else None

    # 1. partner arrival: the placement record, relative to the frames of s
    place = None
    if ej is not None:
        g0 = rb.serial_tiles[ej][0]
        t0 = D[tb.tiles[g0].template]
        x0 = Y[tb.tiles[g0].atoms]
        Fp = frame_from_three_atoms(*x0[list(t0.frame_atoms)])
        part_xyz = Y[np.concatenate([tb.tiles[g].atoms for g in tb.entities[ej].tiles])]
        _, e, n = min(((float(np.linalg.norm(old[e][n].t - Fp.t)), e, n) for e in range(len(s.entities))
                       for n in range(len(s.entities[e].tiles))))
        tile_xyz = Xs[ta.tiles[ra.serial_tiles[e][n]].atoms]
        dmin = float(np.min(np.linalg.norm(part_xyz[:, None] - tile_xyz[None], axis=-1)))
        kind = "int" if dmin <= codec.config.interface_cutoff else "link"
        rot, trans, far = codec._quantize(relative_transform(old[e][n], Fp), k)
        place = PairRecord(kind, e, n, len(s.entities), 0, rot, trans, far)

    # 2. local sets, on decoded s exactly as the grammar computes them
    local = LocalSets(codec, s, actions)
    target_tiles = local.tiles(radius, place)
    allow_tiles = local.tiles(ALLOW_RADIUS, place)
    in_target = [any(pos_a[g] in target_tiles for g in gs) for gs, _, _, _ in res]
    in_allow = [all(pos_a[g] in allow_tiles for g in gs) for gs, _, _, _ in res]

    # 3. which residues change: the action's, and those near the site that moved more than tau
    devs, changed, far_moves = [], set(), 0
    for r, (gs, gw, cs, cw) in enumerate(res):
        b, a = _atoms(ta, Xs, gs), _atoms(tb, Y, gw)
        common = [n for n in b if n in a]
        d = float(np.sqrt(np.mean([np.sum((b[n] - a[n]) ** 2) for n in common]))) if common else np.nan
        devs.append(d)
        moved = cs == cw and np.isfinite(d) and d > tau
        if r in act_res or (moved and in_target[r]):
            changed.add(r)
        elif moved:
            far_moves += 1

    def make_specs(changed):
        """Tile position -> (template, torsion codes, target frame) for the residues in ``changed``."""
        specs = {}
        for r in sorted(changed):
            gs, gw, cs, cw = res[r]
            after_atoms = _atoms(tb, Y, gw)
            for role, g in enumerate(gs):
                e, n = pos_a[g]
                tu = s.entities[e].tiles[n].template
                if (e, n) in req:
                    t = req[(e, n)]
                elif role < len(gw):
                    tw = tb.tiles[gw[role]].template
                    name = f"{D[tw].base_name}:{D[tu].protonation}" if D[tu].protonation else D[tw].base_name
                    t = D.index(name) if name in D else tu
                    if (D[t].kind, D[t].component, D[t].protonation) != (D[tu].kind, D[tu].component, D[tu].protonation):
                        t = tu
                else:
                    continue
                tm = D[t]
                x = [after_atoms.get(nm) for nm in tm.atom_names]
                if all(v is not None for v in x):
                    x = np.array(x)
                    F = frame_from_three_atoms(*x[list(tm.frame_atoms)])
                    tors = [codec.torsion_code.encode(float(v), kt) for v in tm.measure_torsions(F.apply_inverse(x))]
                elif (e, n) in req:                           # identity-only edit (e.g. a protonation label)
                    F = old[e][n]
                    same = tm.atom_names == D[tu].atom_names and tm.n_torsions == len(s.entities[e].tiles[n].torsions)
                    tors = (list(s.entities[e].tiles[n].torsions) if same else
                            [codec.torsion_code.encode(float(v), kt) for v in tm.reference_torsions()])
                else:
                    continue                                  # geometry not measurable: leave the tile as it is
                specs[(e, n)] = (t, [(b, tuple(bits)) for b, bits in tors], F)
        return specs

    def build(changed):
        specs, errs = make_specs(changed), []

        def decide(e, n, Fold):
            sp = specs.get((e, n))
            if sp is None:
                return None
            t, tors, F = sp
            it = TileEdit(e, n, t, tors)
            it.rot, it.trans, it.far = encode_delta(relative_transform(Fold, F), k, F_extra)
            errs.append(float(np.linalg.norm(Fold.compose(decode_delta(it.rot, it.trans, it.far)).t - F.t)))
            return it
        _, _, _, _, items = _walk(codec, s, decide)
        return Edit(items, place), errs

    # residue owner of every decoded tile of the edited state: matched residue index r, or a key for
    # residues of s without a counterpart in s' and for the partner's residues
    tile_r = {g: r for r, (gs, _, _, _) in enumerate(res) for g in gs}
    sa, sbs = ta.structure, tb.structure

    def owner_s(g):
        if g in tile_r:
            return tile_r[g]
        a0 = ta.tiles[g].atoms[0]
        return ("u", sa.chain_ids[a0], int(sa.res_ids[a0]), sa.ins_codes[a0])

    def owner_p(g):
        a0 = tb.tiles[g].atoms[0]
        return ("p", sbs.chain_ids[a0], int(sbs.res_ids[a0]), sbs.ins_codes[a0])

    owners = [owner_s(g) for tiles in ra.serial_tiles for g in tiles]
    if ej is not None:
        owners += [owner_p(g) for g in rb.serial_tiles[ej]]
    offs = np.cumsum([0] + [len(x.tiles) for x in s.entities])
    dec_of_g = {g: int(offs[e] + n) for g, (e, n) in pos_a.items()}
    bonds = []                                         # (decoded tile, atom name, decoded tile, atom name, length in s')
    for tu_, la, tv_, lb in ta.inter_bonds:
        if tu_ not in dec_of_g or tv_ not in dec_of_g:
            continue
        na, nb = str(sa.atom_names[ta.tiles[tu_].atoms[la]]), str(sa.atom_names[ta.tiles[tv_].atoms[lb]])
        ru, rv = owner_s(tu_), owner_s(tv_)
        length = None
        if isinstance(ru, int) and isinstance(rv, int):
            au, av = pairs_atoms[ru][1], pairs_atoms[rv][1]
            if na in au and nb in av:
                length = float(np.linalg.norm(au[na] - av[nb]))
        bonds.append((dec_of_g[tu_], na, dec_of_g[tv_], nb, length))
    bonded = set()
    for u, _, v, _, _ in bonds:
        bonded |= {(owners[u], owners[v]), (owners[v], owners[u])}
    if ej is not None:
        base = int(offs[-1])
        pdec = {g: base + n for n, g in enumerate(rb.serial_tiles[ej])}
        for tu_, _, tv_, _ in tb.inter_bonds:
            if tu_ in pdec and tv_ in pdec:
                bonded |= {(owners[pdec[tu_]], owners[pdec[tv_]]), (owners[pdec[tv_]], owners[pdec[tu_]])}

    def is_edited(o, changed):
        return (isinstance(o, int) and o in changed) or (isinstance(o, tuple) and o[0] == "p")

    def defects(edit, changed):
        """Unedited matched residues (within the allowed set) to add, and the overlaps / stretched
        bonds no allowed edit can resolve."""
        from scipy.spatial import cKDTree
        dec = codec.decode(apply_edit(codec, s, edit, partner))
        own = [owners[t] for t in dec.tile_of_atom]
        names = dec.atom_names
        add, n_clash, n_bond = set(), 0, 0
        for p_, q_ in cKDTree(dec.coords).query_pairs(CLOSURE_CLASH):
            a, b = own[p_], own[q_]
            if a == b or (a, b) in bonded or (names[p_] == "SG" and names[q_] == "SG"):
                continue
            ea, eb = is_edited(a, changed), is_edited(b, changed)
            if ea == eb:
                continue
            other = b if ea else a
            if isinstance(other, int) and in_allow[other]:
                add.add(other)
            else:
                n_clash += 1
        for tu_, na, tv_, nb, length in bonds:
            ou, ov = owners[tu_], owners[tv_]
            eu, ev = is_edited(ou, changed), is_edited(ov, changed)
            if eu == ev:
                continue
            su, sv = dec.tile_slices[tu_], dec.tile_slices[tv_]
            iu = [i for i in range(su.start, su.stop) if names[i] == na]
            iv = [i for i in range(sv.start, sv.stop) if names[i] == nb]
            if not iu or not iv:
                continue
            h = float(np.linalg.norm(dec.coords[iu[0]] - dec.coords[iv[0]]))
            limit = (length + CLOSURE_STRETCH) if length is not None else 2.0
            if h > limit:
                other = ov if eu else ou
                if isinstance(other, int) and in_allow[other]:
                    add.add(other)
                else:
                    n_bond += 1
        return add - changed, n_clash, n_bond

    initial = set(changed)
    rounds = 0
    while True:
        rounds += 1
        edit, errs = build(changed)
        add, n_clash, n_bond = defects(edit, changed)
        if not add or rounds >= CLOSURE_ROUNDS:
            break
        changed |= add

    n_tiles = sum(len(x.tiles) for x in s.entities)
    finite = np.array([d for d in devs if np.isfinite(d)])
    stats = {
        "n_items": len(edit.items), "n_edit_residues": len(changed), "n_action_residues": len(act_res),
        "n_background_edits": len(changed - act_res), "edit_frac": round(len(edit.items) / max(n_tiles, 1), 4),
        "n_allowed_tiles": len(allow_tiles), "n_far_moves": int(far_moves), "radius": radius,
        "closure_added": len(changed - initial), "closure_rounds": rounds, "closure_converged": not add,
        "unresolved_clashes": int(n_clash), "unresolved_bonds": int(n_bond),
        "matched_residues": len(res), "bg_dev_median": round(float(np.median(finite)), 3) if len(finite) else None,
        "oracle_frame_err": round(float(np.median(errs)), 4) if errs else 0.0,
        "placed": edit.place is not None,
    }
    return edit, stats
