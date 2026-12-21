"""Local edit targets: s' written as an edit of s near the action (batoken.world.edit)."""

import copy

import numpy as np
import pytest

from batoken.code import CodecConfig
from batoken.code.tokens import Action, Edit, GrammarError, TileEdit
from batoken.geometry.se3 import Frame
from batoken.world.dataset import CodecPool, encode_pair
from batoken.world.edit import (
    LocalSets,
    apply_edit,
    decode_delta,
    edit_owners,
    edit_parser,
    edit_token_roles,
    encode_delta,
    extract_edit,
    parse_edit,
    prefix_owners,
)


def _pool(dictionary):
    return CodecPool(dictionary, CodecConfig(trans_half_extent=32.0))


def _pair(dictionary, a, b):
    pool = _pool(dictionary)
    ra, rb, _ = encode_pair(pool, a, b, 1.0)
    return pool.fixed(ra.certificate.k_torsion), ra, rb


def _root_resid(dictionary, structure):
    r0 = _pool(dictionary).base.encode(structure, epsilon=1.0)
    return int(structure.res_ids[r0.tiling.tiles[r0.serial_tiles[0][0]].atoms[0]])


def _shift(structure, shifts):
    b = copy.deepcopy(structure)
    for rid, v in shifts.items():
        sel = b.res_ids == rid
        b.coords[sel] = b.coords[sel] + np.asarray(v, float)
    return b


def _tile_of_resid(ra, resid):
    """(entity, position) of the first tile of residue ``resid`` in the code of s."""
    st = ra.tiling.structure
    for e, tiles in enumerate(ra.serial_tiles):
        for n, g in enumerate(tiles):
            if int(st.res_ids[ra.tiling.tiles[g].atoms[0]]) == resid:
                return e, n
    raise KeyError(resid)


def _protonate_action(codec, s, e, n):
    """An action on tile (e, n) that keeps its template (enough to anchor the local set in tests)."""
    return Action("protonate", e, n, s.entities[e].tiles[n].template)


def test_delta_identity_and_roundtrip():
    code = encode_delta(Frame.identity(), 6, 3)
    D = decode_delta(*code)
    assert np.allclose(D.R, np.eye(3), atol=0.02) and np.linalg.norm(D.t) < 0.02 and not code[2]
    R = Frame(np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]), np.array([0.7, -2.3, 1.1]))
    D = decode_delta(*encode_delta(R, 6, 3))
    assert np.linalg.norm(D.t - R.t) < 0.05 and np.abs(D.R - R.R).max() < 0.05
    far = Frame(np.eye(3), np.array([12.0, 0, 0]))
    code = encode_delta(far, 6, 3)
    assert code[2] and np.linalg.norm(decode_delta(*code).t - far.t) < 0.1


def test_empty_edit_is_identity(dictionary, peptide):
    codec, ra, _ = _pair(dictionary, peptide, copy.deepcopy(peptide))
    s = ra.code
    assert codec.vocab.serialize(apply_edit(codec, s, Edit())) == codec.vocab.serialize(s)


def test_grammar_requires_action_tile_and_stays_local(dictionary, peptide):
    codec, ra, _ = _pair(dictionary, peptide, copy.deepcopy(peptide))
    s, v = ra.code, codec.vocab
    e, n = _tile_of_resid(ra, 20)
    acts = [_protonate_action(codec, s, e, n)]
    local = LocalSets(codec, s, acts)
    allowed = local.tiles(12.0)
    assert (e, n) in allowed and len(allowed) < sum(len(x.tiles) for x in s.entities)
    p = edit_parser(codec, s, acts)
    with pytest.raises(GrammarError):                          # <eos> before the required tile
        p.feed(v.id("eos"))
    p = edit_parser(codec, s, acts)
    p.feed(v.id("eref", e))
    # every position the grammar offers lies in the local set (no assumption on tile numbering:
    # Regression guard: no out-of-range tile numbered below the action tile.
    offered = {i for c, lo, hi in p.allowed() if c == "ptr" for i in range(lo, hi)}
    assert offered and offered <= {i for ee, i in allowed if ee == e}
    outside = [i for i in range(len(s.entities[e].tiles)) if (e, i) not in allowed and i <= n]
    if outside:                                                # and a tile outside it is rejected
        with pytest.raises(GrammarError):
            p.feed(v.id("ptr", outside[0]))
    tc = s.entities[e].tiles[n]
    rot, trans, fr = encode_delta(Frame.identity(), s.k, codec.config.far_extra_levels)
    it = TileEdit(e, n, tc.template, list(tc.torsions), rot, trans, fr)
    toks = v.serialize_edit(Edit([it]))
    got = parse_edit(codec, s, acts, toks)
    assert got is not None and v.serialize_edit(got) == toks
    assert len(edit_token_roles(v, got, s.k, s.k_torsion)) == len(toks) == len(edit_owners(v, got, s.k, s.k_torsion))
    p = edit_parser(codec, s, acts)                            # the parser's owners match edit_owners
    seen = []
    for t in toks:
        p.feed(t)
        seen.append(p.owner)
    assert seen == edit_owners(v, got, s.k, s.k_torsion)
    assert len(prefix_owners(v, s, acts)) == 1 + len(v.serialize(s)) - 2 + 1 + 4 + 1


def test_local_edit_ignores_far_moves(dictionary, peptide):
    """A residue next to the action that moved is edited; one far away that moved is not."""
    root = _root_resid(dictionary, peptide)
    near, far = (20, 36) if root not in (20, 21, 36) else (24, 4)
    codec, ra, rb = _pair(dictionary, peptide, _shift(peptide, {near + 1: [1.6, 0, 0], far: [0, 1.6, 0]}))
    s = ra.code
    e, n = _tile_of_resid(ra, near)
    acts = [_protonate_action(codec, s, e, n)]
    ch = str(peptide.chain_ids[0])
    edit, stats = extract_edit(codec, ra, rb, acts, [(ch, ch)])
    edited = {(it.entity, it.tile) for it in edit.items}
    assert _tile_of_resid(ra, near + 1) in edited and _tile_of_resid(ra, far) not in edited
    assert stats["n_far_moves"] >= 1
    v = codec.vocab
    assert v.serialize_edit(parse_edit(codec, s, acts, v.serialize_edit(edit))) == v.serialize_edit(edit)
    d0, d1 = codec.decode(s), codec.decode(apply_edit(codec, s, edit))
    tg = _tile_of_resid(ra, near + 1)
    offs = np.cumsum([0] + [len(x.tiles) for x in s.entities])
    g = int(offs[tg[0]] + tg[1])
    moved = [float(np.sqrt(np.mean(np.sum((d1.coords[sl] - d0.coords[sl]) ** 2, axis=1)))) for sl in d0.tile_slices]
    assert 1.2 < moved[g] < 2.0
    assert sorted(moved)[-3] < 0.3                              # nothing else moves (but the closure's few)


def test_root_residue_can_move(dictionary, peptide):
    from batoken.geometry.se3 import kabsch
    root = _root_resid(dictionary, peptide)
    codec, ra, rb = _pair(dictionary, peptide, _shift(peptide, {root: [0.0, 1.5, 0.0]}))
    s = ra.code
    acts = [_protonate_action(codec, s, 0, 0)]
    ch = str(peptide.chain_ids[0])
    edit, _ = extract_edit(codec, ra, rb, acts, [(ch, ch)])
    assert (0, 0) in {(it.entity, it.tile) for it in edit.items}
    d0, d1 = codec.decode(s), codec.decode(apply_edit(codec, s, edit))
    others = np.ones(len(d0.coords), bool)
    others[d0.tile_slices[0]] = False
    T = kabsch(d1.coords[others], d0.coords[others])
    x1 = T.apply(d1.coords)
    rest = float(np.sqrt(np.mean(np.sum((x1[others] - d0.coords[others]) ** 2, axis=1))))
    sl = d0.tile_slices[0]
    shift = float(np.sqrt(np.mean(np.sum((x1[sl] - d0.coords[sl]) ** 2, axis=1))))
    assert rest < 0.2 and 1.2 < shift < 1.8


def test_closure_resolves_partial_edit(dictionary, peptide):
    root = _root_resid(dictionary, peptide)
    mid = 20 if abs(root - 20) > 4 else 30
    block = {r: [0.9, 0.0, 0.0] for r in range(mid - 2, mid + 3)}
    block[mid] = [2.9, 0.0, 0.0]
    codec, ra, rb = _pair(dictionary, peptide, _shift(peptide, block))
    s = ra.code
    e, n = _tile_of_resid(ra, mid)
    acts = [_protonate_action(codec, s, e, n)]
    ch = str(peptide.chain_ids[0])
    edit, stats = extract_edit(codec, ra, rb, acts, [(ch, ch)])
    assert stats["closure_added"] >= 2 and stats["closure_converged"]
    assert stats["unresolved_bonds"] == 0 and stats["unresolved_clashes"] == 0


def test_partner_is_placed_first_and_edits_are_local(dictionary, complex_ab):
    ab = complex_ab.subset(np.nonzero(np.isin(complex_ab.chain_ids.astype(str), ["A", "B"]))[0])
    a = complex_ab.subset(np.nonzero(complex_ab.chain_ids.astype(str) == "A")[0])
    codec, ra, rb = _pair(dictionary, a, ab)
    ej = next(i for i, e in enumerate(rb.tiling.entities) if e.chain == "B")
    acts = [Action("bind", new_entity=rb.code.entities[ej])]
    edit, stats = extract_edit(codec, ra, rb, acts, [("A", "A")], partner_chain="B")
    v = codec.vocab
    toks = v.serialize_edit(edit)
    assert edit.place is not None and stats["placed"] and v.lookup(toks[0])[0] in ("int", "link")
    got = parse_edit(codec, ra.code, acts, toks, raise_errors=True)    # surface the real error, if any
    assert got is not None and v.serialize_edit(got) == toks
    from batoken.world.edit import FRAME_ROLES, edit_token_roles, frame_roles
    roles = frame_roles(v, toks)                                   # the placement record is not an item frame
    kinds = edit_token_roles(v, got, ra.code.k, ra.code.k_torsion)
    n_place = sum(r[0] == "place" for r in kinds)                  # the record's length, from the grammar
    assert n_place > 0 and (roles[:n_place] == 0).all()
    for name in ("rot_base", "tr_base"):
        assert (roles == FRAME_ROLES.index(name)).sum() == len(got.items)
    frame_tok = {i for i, r in enumerate(kinds) if r[0] == "item" and r[3] == "frame"}
    assert {i for i in range(len(toks)) if roles[i]} == frame_tok   # exactly the items' DROT / DTRANS tokens
    for it in got.items:                                           # edits stay near the placed partner
        assert (it.entity, it.tile) in LocalSets(codec, ra.code, acts).tiles(12.0, got.place)
    new = codec.decode(apply_edit(codec, ra.code, edit, acts[0].new_entity))
    ent = np.array(new.entity_of_tile)[new.tile_of_atom]
    d_new = np.linalg.norm(new.coords[ent == 1].mean(0) - new.coords[ent == 0].mean(0))
    cb = ab.chain_ids.astype(str)
    d_true = np.linalg.norm(ab.coords[cb == "B"].mean(0) - ab.coords[cb == "A"].mean(0))
    assert abs(d_new - d_true) < 0.5
    from batoken.world.actions import action_tokens
    # <bos> body(s) <sep> ACTION <sep>: len(serialize(s)) - 2 + 3 + len(action)
    assert len(prefix_owners(v, ra.code, acts)) == len(v.serialize(ra.code)) + len(action_tokens(codec, acts[0])) + 1


def test_tile_embedding_and_owner_batching():
    torch = pytest.importorskip("torch")
    from batoken.world.model import ModelConfig, TransitionModel, collate
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, dropout=0.0, tile_embed=True,
                      eref_offset=60, ptr_offset=70)
    m = TransitionModel(100, cfg).eval()
    ids = torch.randint(4, 50, (1, 12))
    none = torch.full((1, 12, 2), -1)
    own = none.clone()
    own[0, 3:6] = torch.tensor([0, 2])
    assert torch.allclose(m.embed(ids, none), m.embed(ids))     # no owner: plain embeddings
    diff = (m.embed(ids, own) - m.embed(ids)).abs().sum(-1)[0]
    assert (diff[3:6] > 0).all() and (diff[:3] == 0).all() and (diff[6:] == 0).all()
    toks = [np.arange(5, 15), np.arange(5, 12)]
    owners = [np.full((10, 2), -1), np.full((7, 2), -1)]
    ids2, tgt, pad, own2 = collate([(toks[0], 6, owners[0]), (toks[1], 4, owners[1])], 0)
    assert own2.shape == (2, 10, 2) and (own2 == -1).all()
    assert len(collate([(toks[0], 6), (toks[1], 4)], 0)) == 3


def test_aux_state_loss():
    torch = pytest.importorskip("torch")
    from batoken.world.model import ModelConfig, TransitionModel
    torch.manual_seed(0)
    m = TransitionModel(50, ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, dropout=0.0))
    ids = torch.randint(4, 50, (2, 30))
    tgt = torch.zeros_like(ids, dtype=torch.bool)
    tgt[:, 20:] = True
    aux = torch.zeros_like(tgt)
    aux[:, 1:15] = True
    base = m.loss(ids, tgt)
    assert torch.allclose(m.loss(ids, tgt, aux_mask=aux, aux_weight=0.0), base)
    assert m.loss(ids, tgt, aux_mask=aux, aux_weight=0.1) > base


def test_intrinsic_check_flags_overlap_but_not_identity(dictionary, peptide):
    """Judged from s alone: the empty edit is valid; moving a residue onto its neighbour is not."""
    from batoken.world.evaluate import intrinsic_check
    codec, ra, _ = _pair(dictionary, peptide, copy.deepcopy(peptide))
    s, v = ra.code, codec.vocab
    e, n = _tile_of_resid(ra, 20)
    acts = [_protonate_action(codec, s, e, n)]
    tc = s.entities[e].tiles[n]
    ident = encode_delta(Frame.identity(), s.k, codec.config.far_extra_levels)
    ok = intrinsic_check(codec, s, acts, v.serialize_edit(Edit([TileEdit(e, n, tc.template, list(tc.torsions), *ident)])))
    assert ok["valid"] and ok["clashes"] == 0 and ok["broken"] == 0
    from batoken.world.edit import global_frames
    F = global_frames(codec, s)
    e2, n2 = _tile_of_resid(ra, 22)
    onto = F[e][n].inverse().compose(F[e2][n2])                 # move residue 20 onto residue 22
    bad_it = TileEdit(e, n, tc.template, list(tc.torsions), *encode_delta(onto, s.k, codec.config.far_extra_levels))
    bad = intrinsic_check(codec, s, acts, v.serialize_edit(Edit([bad_it])))
    assert not bad["valid"] and (bad["clashes"] > 0 or bad["broken"] > 0)
    assert intrinsic_check(codec, s, acts, [v.id("eos")])["valid"] is False   # misses the required tile


def test_generate_reports_log_probability(codec, peptide):
    torch = pytest.importorskip("torch")
    from batoken.world.model import ModelConfig, TransitionModel, build_sequence
    torch.manual_seed(0)
    m = TransitionModel(len(codec.vocab), ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, dropout=0.0)).eval()
    state = codec.encode(peptide, epsilon=1.0).code
    D = codec.dictionary
    old = D[state.entities[0].tiles[2].template]
    tgt = next(i for i, t in enumerate(D.templates) if t.kind == old.kind and t.component != old.component)
    prefix = build_sequence(codec, state, Action("mutate", 0, 2, tgt))[0]
    g = m.generate(codec.vocab, [prefix], temperature=0.0, budgets=[40], max_new=[300], dtype=torch.float32)[0]
    assert g.logp < 0 and np.isfinite(g.logp)


def test_vary_edit_and_frame_roles(dictionary, peptide):
    """Diagnostic variants stay valid edits and change the move as named; frame roles count items."""
    from batoken.world.edit import FRAME_ROLES, VARIANTS, frame_roles, vary_edit
    root = _root_resid(dictionary, peptide)
    near = 20 if root not in (20, 21) else 24
    codec, ra, rb = _pair(dictionary, peptide, _shift(peptide, {near + 1: [1.2, 0.4, 0.0]}))
    s, v = ra.code, codec.vocab
    e, n = _tile_of_resid(ra, near)
    acts = [_protonate_action(codec, s, e, n)]
    ch = str(peptide.chain_ids[0])
    edit, _ = extract_edit(codec, ra, rb, acts, [(ch, ch)])
    roles = frame_roles(v, v.serialize_edit(edit))
    for name in ("rot_base", "tr_base", "tr_res1"):
        assert (roles == FRAME_ROLES.index(name)).sum() == len(edit.items)
    moved = max(edit.items, key=lambda it: np.linalg.norm(decode_delta(it.rot, it.trans, it.far).t))
    D0 = decode_delta(moved.rot, moved.trans, moved.far)
    assert np.linalg.norm(D0.t) > 0.8
    for how in VARIANTS:
        var = vary_edit(codec, edit, how)
        assert parse_edit(codec, s, acts, v.serialize_edit(var), raise_errors=True) is not None
        it = next(x for x in var.items if (x.entity, x.tile) == (moved.entity, moved.tile))
        D1 = decode_delta(it.rot, it.trans, it.far)
        if how == "zero":
            assert np.linalg.norm(D1.t) < 0.15
        elif how == "reversed":
            assert np.linalg.norm(D1.t + D0.R.T @ D0.t) < 0.15
        elif how == "double":
            assert abs(np.linalg.norm(D1.t) - 2 * np.linalg.norm(D0.t)) < 0.25
        else:
            assert abs(np.linalg.norm(D1.t) - 0.5 * np.linalg.norm(D0.t)) < 0.15
