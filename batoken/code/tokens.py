"""The token vocabulary, serialization, and an incremental grammar.

String layout (Eq. 3: s(A:B) = s(A) + s(B) + s_int(A, B)):

    <bos> <k:K> <kt:KT>
    <E:kind> TILE* <E_end>                         one block per entity
    (<int> | <link>) <eref:a> <ptr:i> <eref:b> <ptr:j> ROT TRANS     a < b
    <eos>

    TILE  = <tile:id> (<tor:b> <torb:x>^KT)^n_torsions(id) [[<ptr:parent>] ROT TRANS]   (no frame for the root)
    ROT   = <rot:b> <rotr:x>^K
    TRANS = <tr:b> <trr:x>^K | <ftr:b> <trr:x>^(K+F)    far lattice when out of near range; F extra
                                                        levels give it the same precision. With an
                                                        implied tree, edges spanning many backbone
                                                        tiles must use the far lattice.

Tiles are in chemical order. With an implied tree (``fenwick``, ``chain``) the
parent of each tile follows from the kinds of the tiles before it and no
<ptr:parent> is written; only the coordinate-dependent ``min_depth`` tree
writes it.

The grammar is a generator that yields the set of admissible next tokens, so
the same object parses strings, masks a sequence model during sampling, and
measures code length in bits. Any string it accepts decodes to a structure
(Proposition 3.2): every tile id names a dictionary entry, every pointer refers
to an earlier tile, and every entity is placed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..tiles.dictionary import TileDictionary
from ..tiling import ENTITY_KINDS
from .codec import CodecConfig, EntityCode, PairRecord, TesseraCode, TileCode
from .tree import ImpliedTree

ACTION_KINDS = ("mutate", "protonate", "ligand_sub", "bind")
# Edit items write a tile's move as an increment of its own frame in s (batoken.world.edit). The
# increment lattices have an odd number of base cells so that "no move" is the centre of a cell,
# and fit in the existing token classes: rot 7^3 <= 8^3, tr 11^3 <= 12^3, ftr 15^3 <= 16^3.
DELTA_ROT_BASE, DELTA_NEAR_BASE, DELTA_FAR_BASE = 7, 11, 15
SPECIALS = ("pad", "bos", "eos", "sep", "unk", "E_end", "int", "link")


class GrammarError(ValueError):
    pass


class Vocabulary:
    def __init__(self, dictionary: TileDictionary, config: CodecConfig):
        self.dictionary = dictionary
        self.config = config
        c = config
        sizes = [(s, 1) for s in SPECIALS] + [
            ("k", c.max_levels + 1), ("kt", c.max_levels + 1), ("E", len(ENTITY_KINDS)),
            ("act", len(ACTION_KINDS)), ("tile", len(dictionary)), ("ptr", c.max_tiles),
            ("eref", c.max_entities), ("tor", c.torsion_n_base), ("torb", 2),
            ("rot", c.rot_n_base ** 3), ("rotr", 8), ("tr", c.trans_n_base ** 3), ("ftr", c.far_n_base ** 3),
            ("trr", 8),
        ]
        self.offsets: dict[str, int] = {}
        self.sizes: dict[str, int] = {}
        n = 0
        for name, size in sizes:
            self.offsets[name], self.sizes[name] = n, size
            n += size
        self.size = n
        self._starts = np.array([self.offsets[s] for s, _ in sizes])
        self._names = [s for s, _ in sizes]

    def __len__(self) -> int:
        return self.size

    def id(self, cls: str, v: int = 0) -> int:
        if not 0 <= v < self.sizes[cls]:
            raise GrammarError(f"value {v} out of range for token class {cls}")
        return self.offsets[cls] + v

    def lookup(self, token_id: int) -> tuple[str, int]:
        i = int(np.searchsorted(self._starts, token_id, side="right") - 1)
        return self._names[i], int(token_id - self._starts[i])

    def to_string(self, token_id: int) -> str:
        cls, v = self.lookup(token_id)
        if cls == "tile":
            return f"<tile:{self.dictionary[v].name}>"
        if cls == "E":
            return f"<E:{ENTITY_KINDS[v]}>"
        if cls == "act":
            return f"<act:{ACTION_KINDS[v]}>"
        return f"<{cls}>" if self.sizes[cls] == 1 else f"<{cls}:{v}>"

    # ------------------------------------------------------------ serialize
    def _q(self, base_cls: str, res_cls: str, q) -> list[int]:
        return [self.id(base_cls, q[0])] + [self.id(res_cls, x) for x in q[1]]

    def serialize_entity(self, ent: EntityCode) -> list[int]:
        out = [self.id("E", ENTITY_KINDS.index(ent.kind))]
        rule = ImpliedTree(self.config.tree) if self.config.implied_tree else None
        for n, tc in enumerate(ent.tiles):
            out.append(self.id("tile", tc.template))
            for q in tc.torsions:
                out += self._q("tor", "torb", q)
            if rule is not None:
                kind = self.dictionary[tc.template].kind
                if rule.add(kind) != tc.parent:
                    raise GrammarError(f"tile {n}: parent {tc.parent} differs from the implied {self.config.tree} tree")
                if self.config.force_far(kind, rule.last_separation) and not tc.far:
                    raise GrammarError(f"tile {n}: a long tree edge must use the far lattice")
            if n > 0 and rule is None:
                out.append(self.id("ptr", tc.parent))
            if n > 0:
                out += self._q("rot", "rotr", tc.rot) + self._q("ftr" if tc.far else "tr", "trr", tc.trans)
        return out + [self.id("E_end")]

    def serialize_record(self, r: PairRecord) -> list[int]:
        return ([self.id(r.kind), self.id("eref", r.ent_a), self.id("ptr", r.tile_a),
                 self.id("eref", r.ent_b), self.id("ptr", r.tile_b)]
                + self._q("rot", "rotr", r.rot) + self._q("ftr" if r.far else "tr", "trr", r.trans))

    def serialize_edit(self, edit: "Edit") -> list[int]:
        """EDIT = [(<int>|<link>) PLACEMENT] (<eref:e> <ptr:i> <tile:id> TOR* DROT DTRANS)* <eos>."""
        out = self.serialize_record(edit.place) if edit.place is not None else []
        for it in edit.items:
            out += [self.id("eref", it.entity), self.id("ptr", it.tile), self.id("tile", it.template)]
            for q in it.torsions:
                out += self._q("tor", "torb", q)
            out += self._q("rot", "rotr", it.rot) + self._q("ftr" if it.far else "tr", "trr", it.trans)
        return out + [self.id("eos")]

    def identity_groups(self) -> dict[int, list[tuple[int, int]]]:
        """Template -> id ranges of the templates a non-action edit may give that tile: same kind,
        component and protonation label (atom-set and ring-conformer variants may change)."""
        if getattr(self, "_groups", None) is None:
            by: dict[tuple, list[int]] = {}
            for j, t in enumerate(self.dictionary.templates):
                by.setdefault((t.kind, t.component, t.protonation), []).append(j)
            ranges = {}
            for key, ids in by.items():
                r, start, prev = [], ids[0], ids[0]
                for x in ids[1:]:
                    if x != prev + 1:
                        r.append((start, prev + 1))
                        start = x
                    prev = x
                r.append((start, prev + 1))
                ranges[key] = r
            self._groups = {j: ranges[(t.kind, t.component, t.protonation)]
                            for j, t in enumerate(self.dictionary.templates)}
        return self._groups

    def serialize(self, code: TesseraCode) -> list[int]:
        out = [self.id("bos"), self.id("k", code.k), self.id("kt", code.k_torsion)]
        for ent in code.entities:
            out += self.serialize_entity(ent)
        for r in code.records:
            out += self.serialize_record(r)
        return out + [self.id("eos")]

    # ---------------------------------------------------------------- parse
    def parse(self, ids) -> TesseraCode:
        p = CodeParser(self)
        for t in ids:
            p.feed(int(t))
        if not p.done:
            raise GrammarError("token string ended before <eos>")
        return p.result

    def bits(self, ids, mode: str = "code", **kw) -> float:
        """Code length in bits: sum of log2(number of admissible tokens) at each position."""
        p = CodeParser(self, mode=mode, **kw)
        total = 0.0
        for t in ids:
            total += np.log2(p.n_allowed())
            p.feed(int(t))
        return total


Spec = list[tuple[str, int, int]]      # admissible (class, lo, hi) value ranges


@dataclass
class Action:
    kind: str
    entity: int = -1
    tile: int = -1
    template: int = -1
    new_entity: EntityCode | None = None


@dataclass
class TileEdit:
    """One tile of the before state rewritten by a transition: new identity, torsions, and its move
    as an increment of its own frame in the before state (F_new = F_old o Delta; rot / trans / far
    are the Delta codes, see batoken.world.edit)."""
    entity: int
    tile: int
    template: int
    torsions: list = field(default_factory=list)
    rot: tuple | None = None
    trans: tuple | None = None
    far: bool = False


@dataclass
class Edit:
    """The after state as an edit of the before state (world-model target, update 01 issues #11-12):
    for partner arrival first the record placing the arriving entity (``ent_b`` = number of before
    entities; relative to the frame tile (ent_a, tile_a) has in the before state), then the tiles
    that change, in increasing (entity, position) order."""
    items: list[TileEdit] = field(default_factory=list)
    place: PairRecord | None = None


@dataclass
class CodeParser:
    vocab: Vocabulary
    mode: str = "code"                 # code: full string | body: string without <bos> | action | edit
    k: int | None = None               # for action mode: header of the state the action applies to
    kt: int | None = None
    context: TesseraCode | None = None
    required: dict | None = None       # edit mode: (entity, tile) -> template every edit must contain
    partner: EntityCode | None = None  # edit mode: arriving entity that the edit must place
    # NB: not "allowed" - that is the grammar's allowed() method (2026-10-22: a same-named dataclass
    # field shadowed the method and broke every user of the grammar).
    edit_tiles: set | None = None      # edit mode: tiles that may be edited (None: all)
    edit_tiles_fn: object = None       # edit mode, partner arrival: placement record -> tiles
    owner: tuple = (-1, -1)            # edit mode: (entity, tile) of the token fed last (-1: none)
    done: bool = False
    result: object = None
    _spec: Spec = field(default_factory=list)

    def __post_init__(self):
        self._gen = {"action": self._action, "edit": self._edit}.get(self.mode, self._code)()
        self._spec = next(self._gen)

    # ------------------------------------------------------------- protocol
    def allowed(self) -> Spec:
        return [] if self.done else self._spec

    def allowed_ids(self) -> np.ndarray:
        return np.concatenate([np.arange(lo, hi) + self.vocab.offsets[c] for c, lo, hi in self.allowed()]
                              or [np.zeros(0, dtype=int)])

    def n_allowed(self) -> int:
        return sum(hi - lo for _, lo, hi in self.allowed())

    def feed(self, token_id: int) -> None:
        if self.done:
            raise GrammarError("string already complete")
        cls, v = self.vocab.lookup(token_id)
        if not any(c == cls and lo <= v < hi for c, lo, hi in self._spec):
            raise GrammarError(f"unexpected token {self.vocab.to_string(token_id)}; expected {self._spec}")
        try:
            self._spec = self._gen.send((cls, v))
        except StopIteration as stop:
            self.done, self.result = True, stop.value

    # -------------------------------------------------------------- grammar
    def _quant(self, base_cls: str, res_cls: str, k: int):
        _, b = yield [(base_cls, 0, self.vocab.sizes[base_cls])]
        r = []
        for _ in range(k):
            _, x = yield [(res_cls, 0, 8)]
            r.append(x)
        return b, tuple(r)

    def _trans(self, k: int, force_far: bool = False):
        spec = [("ftr", 0, self.vocab.sizes["ftr"])]
        if not force_far:
            spec.insert(0, ("tr", 0, self.vocab.sizes["tr"]))
        cls, b = yield spec
        r = []
        for _ in range(k + self.vocab.config.far_extra_levels if cls == "ftr" else k):
            _, x = yield [("trr", 0, 8)]
            r.append(x)
        return (b, tuple(r)), cls == "ftr"

    def _entity(self, kind: str, k: int, kt: int):
        D, c = self.vocab.dictionary, self.vocab.config
        tiles: list[TileCode] = []
        rule = ImpliedTree(c.tree) if c.implied_tree else None
        while True:
            spec = [("tile", 0, len(D))] if len(tiles) < c.max_tiles else []
            if tiles:
                spec.append(("E_end", 0, 1))
            cls, v = yield spec
            if cls == "E_end":
                return EntityCode(kind, tiles)
            tors = []
            for _ in range(D[v].n_torsions):
                _, b = yield [("tor", 0, c.torsion_n_base)]
                bits = []
                for _ in range(kt):
                    _, x = yield [("torb", 0, 2)]
                    bits.append(x)
                tors.append((b, tuple(bits)))
            tc = TileCode(v, tors)
            force = False
            if rule is not None:
                tc.parent = rule.add(D[v].kind)
                force = c.force_far(D[v].kind, rule.last_separation)
            if tiles:
                if rule is None:
                    _, tc.parent = yield [("ptr", 0, len(tiles))]
                tc.rot = yield from self._quant("rot", "rotr", k)
                tc.trans, tc.far = yield from self._trans(k, force)
            tiles.append(tc)

    def _code(self):
        c = self.vocab.config
        if self.mode == "code":
            yield [("bos", 0, 1)]
        _, k = yield [("k", 0, c.max_levels + 1)]
        _, kt = yield [("kt", 0, c.max_levels + 1)]
        entities: list[EntityCode] = []
        records: list[PairRecord] = []
        placed: set[int] = set()
        while True:
            n = len(entities)
            spec = []
            if not records and n < c.max_entities:
                spec.append(("E", 0, len(ENTITY_KINDS)))
            if n >= 2:
                spec += [("int", 0, 1), ("link", 0, 1)]
            if n >= 1 and len(placed) == n:
                spec.append(("eos", 0, 1))
            cls, v = yield spec
            if cls == "E":
                entities.append((yield from self._entity(ENTITY_KINDS[v], k, kt)))
                if n == 0:
                    placed.add(0)
            elif cls in ("int", "link"):
                _, a = yield [("eref", 0, n - 1)]
                _, i = yield [("ptr", 0, len(entities[a].tiles))]
                _, b = yield [("eref", a + 1, n)]
                _, j = yield [("ptr", 0, len(entities[b].tiles))]
                rot = yield from self._quant("rot", "rotr", k)
                trans, far = yield from self._trans(k)
                records.append(PairRecord(cls, a, i, b, j, rot, trans, far))
                if a in placed:
                    placed.add(b)
            else:
                return TesseraCode(k, kt, entities, records)

    def _edit(self):
        """Edit of ``context``. Partner arrival: the placement record first. Then items strictly
        increasing in (entity, position), restricted to the allowed tiles (``allowed``, or
        ``edit_tiles_fn(placement)``), never skipping a required tile (whose identity is forced).
        ``self.owner`` tracks the tile each fed token belongs to: an item's <eref> is (e, -1), its
        <ptr> and later tokens (e, i); placement tokens and <eos> (-1, -1)."""
        D, s = self.vocab.dictionary, self.context
        k, kt = s.k, s.k_torsion
        req = dict(self.required or {})
        n_ent = len(s.entities)
        sizes = [len(e.tiles) for e in s.entities]
        groups = self.vocab.identity_groups()
        self.owner = (-1, -1)
        place = None
        if self.partner is not None:
            cls, _ = yield [("int", 0, 1), ("link", 0, 1)]
            _, a = yield [("eref", 0, n_ent)]
            _, i = yield [("ptr", 0, sizes[a])]
            yield [("eref", n_ent, n_ent + 1)]
            _, j = yield [("ptr", 0, len(self.partner.tiles))]
            rot = yield from self._quant("rot", "rotr", k)
            trans, far = yield from self._trans(k)
            place = PairRecord(cls, a, i, n_ent, j, rot, trans, far)
        unrestricted = self.edit_tiles is None and self.edit_tiles_fn is None
        allowed = set(self.edit_tiles or ())
        if self.edit_tiles_fn is not None and place is not None:
            allowed = set(self.edit_tiles_fn(place))
        allowed |= set(req)
        by_ent: dict[int, list[int]] = {}
        for e, i in sorted(allowed):
            by_ent.setdefault(e, []).append(i)

        def ranges(xs):
            out = []
            for x in xs:
                if out and out[-1][1] == x:
                    out[-1][1] = x + 1
                else:
                    out.append([x, x + 1])
            return [tuple(r) for r in out]

        items, last = [], (-1, -1)
        while True:
            pend = sorted(r for r in req if r > last)

            def positions(e):
                if e < last[0] or (pend and e > pend[0][0]):
                    return []
                lo = last[1] + 1 if e == last[0] else 0
                hi = min(sizes[e] - 1, pend[0][1]) if pend and e == pend[0][0] else sizes[e] - 1
                if lo > hi:
                    return []
                if unrestricted:
                    return [(lo, hi + 1)]
                return ranges([i for i in by_ent.get(e, ()) if lo <= i <= hi])

            ents = [e for e in range(max(last[0], 0), n_ent) if positions(e)]
            spec = [("eref", lo, hi) for lo, hi in ranges(ents)]
            if not pend:
                spec.append(("eos", 0, 1))
            cls, v = yield spec
            if cls == "eos":
                self.owner = (-1, -1)
                return Edit(items, place)
            e = v
            self.owner = (e, -1)
            _, i = yield [("ptr", lo, hi) for lo, hi in positions(e)]
            self.owner = (e, i)
            forced = req.get((e, i))
            old = s.entities[e].tiles[i].template
            _, t = yield ([("tile", forced, forced + 1)] if forced is not None
                          else [("tile", lo, hi) for lo, hi in groups[old]])
            tors = []
            for _ in range(D[t].n_torsions):
                _, b = yield [("tor", 0, self.vocab.config.torsion_n_base)]
                bits = []
                for _ in range(kt):
                    _, x = yield [("torb", 0, 2)]
                    bits.append(x)
                tors.append((b, tuple(bits)))
            it = TileEdit(e, i, t, tors)
            _, rb = yield [("rot", 0, DELTA_ROT_BASE ** 3)]
            rr = []
            for _ in range(k):
                _, x = yield [("rotr", 0, 8)]
                rr.append(x)
            it.rot = (rb, tuple(rr))
            tcls, tbase = yield [("tr", 0, DELTA_NEAR_BASE ** 3), ("ftr", 0, DELTA_FAR_BASE ** 3)]
            tr = []
            for _ in range(k + self.vocab.config.far_extra_levels if tcls == "ftr" else k):
                _, x = yield [("trr", 0, 8)]
                tr.append(x)
            it.trans, it.far = (tbase, tuple(tr)), tcls == "ftr"
            items.append(it)
            last = (e, i)

    def _action(self):
        c, D = self.vocab.config, self.vocab.dictionary
        k = self.k if self.k is not None else 0
        kt = self.kt if self.kt is not None else 0
        n_ent = len(self.context.entities) if self.context else c.max_entities
        _, v = yield [("act", 0, len(ACTION_KINDS))]
        kind = ACTION_KINDS[v]
        if kind in ("mutate", "protonate", "ligand_sub"):
            _, e = yield [("eref", 0, n_ent)]
        if kind in ("mutate", "protonate"):
            n_tiles = len(self.context.entities[e].tiles) if self.context else c.max_tiles
            _, i = yield [("ptr", 0, n_tiles)]
            _, t = yield [("tile", 0, len(D))]
            return Action(kind, e, i, t)
        if kind == "ligand_sub":
            yield [("E", ENTITY_KINDS.index("ligand"), ENTITY_KINDS.index("ligand") + 1)]
            return Action(kind, e, new_entity=(yield from self._entity("ligand", k, kt)))
        _, ek = yield [("E", 0, len(ENTITY_KINDS))]
        return Action(kind, new_entity=(yield from self._entity(ENTITY_KINDS[ek], k, kt)))
