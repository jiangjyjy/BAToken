"""Actions written in the code vocabulary (Sec. 3.5).

A mutation replaces a tile identity, a protonation change selects another
variant of the same component, a ligand substitution replaces a ligand entity,
and a binding event appends a partner (its interface tokens appear in s').
``apply_symbolic`` gives the naive edited state, used as the no-change
baseline and as a sanity check that every action keeps the string grammatical.
"""

from __future__ import annotations

import copy

import numpy as np

from ..code.codec import Codec, TesseraCode
from ..code.tokens import ACTION_KINDS, Action, CodeParser


def action_tokens(codec: Codec, a: Action) -> list[int]:
    v = codec.vocab
    out = [v.id("act", ACTION_KINDS.index(a.kind))]
    if a.kind in ("mutate", "protonate", "ligand_sub"):
        out.append(v.id("eref", a.entity))
    if a.kind in ("mutate", "protonate"):
        return out + [v.id("ptr", a.tile), v.id("tile", a.template)]
    return out + v.serialize_entity(a.new_entity)


def parse_action(codec: Codec, ids, context: TesseraCode) -> Action:
    p = CodeParser(codec.vocab, mode="action", k=context.k, kt=context.k_torsion, context=context)
    for t in ids:
        p.feed(int(t))
    if not p.done:
        raise ValueError("incomplete action")
    return p.result


def check_action(codec: Codec, state: TesseraCode, a: Action) -> None:
    D = codec.dictionary
    if a.kind in ("mutate", "protonate"):
        old = D[state.entities[a.entity].tiles[a.tile].template]
        new = D[a.template]
        if new.kind != old.kind:
            raise ValueError(f"{a.kind}: tile kind {old.kind} cannot become {new.kind}")
        if a.kind == "protonate" and (new.base_name != old.base_name or new.protonation == old.protonation):
            raise ValueError("a protonation change selects another protonation identity of the same tile")
        if a.kind == "mutate" and new.component == old.component:
            raise ValueError("a mutation changes the chemical component")
    if a.kind == "ligand_sub" and state.entities[a.entity].kind != "ligand":
        raise ValueError("ligand substitution targets a ligand entity")


def apply_symbolic(codec: Codec, state: TesseraCode, a: Action) -> TesseraCode:
    """Edit the code directly; geometry the action cannot determine keeps its old value."""
    check_action(codec, state, a)
    out = copy.deepcopy(state)
    if a.kind == "protonate":
        # protonation identities share heavy-atom geometry: only the identity token changes
        out.entities[a.entity].tiles[a.tile].template = a.template
    elif a.kind == "mutate":
        tc = out.entities[a.entity].tiles[a.tile]
        new = codec.dictionary[a.template]
        ref = new.reference_torsions()
        tc.template = a.template
        tc.torsions = [(b, tuple(r)) for b, r in
                       (codec.torsion_code.encode(float(x), state.k_torsion) for x in ref)]
    elif a.kind == "ligand_sub":
        out.entities[a.entity] = copy.deepcopy(a.new_entity)
        n = len(a.new_entity.tiles)
        for r in out.records:
            if r.ent_a == a.entity:
                r.tile_a = min(r.tile_a, n - 1)
            if r.ent_b == a.entity:
                r.tile_b = min(r.tile_b, n - 1)
    elif a.kind == "bind":
        raise NotImplementedError("partner placement is predicted by the world model, not derivable")
    return out


def random_mutation(codec: Codec, state: TesseraCode, rng: np.random.Generator) -> Action:
    D = codec.dictionary
    e = int(rng.integers(len(state.entities)))
    i = int(rng.integers(len(state.entities[e].tiles)))
    old = D[state.entities[e].tiles[i].template]
    choices = [j for j, t in enumerate(D.templates) if t.kind == old.kind and t.component != old.component]
    return Action("mutate", e, i, int(rng.choice(choices)))
