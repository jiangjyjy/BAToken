import numpy as np
import pytest

from batoken.code.tokens import Action
from batoken.validity import structural_validity
from batoken.world import Entry, action_tokens, apply_symbolic, find_pairs, parse_action, random_mutation, split_pairs


def test_action_roundtrip_and_symbolic_edit(codec, dictionary, peptide):
    state = codec.encode(peptide, k=4).code
    a = random_mutation(codec, state, np.random.default_rng(0))
    assert parse_action(codec, action_tokens(codec, a), state) == a
    after = apply_symbolic(codec, state, a)
    tokens = codec.vocab.serialize(after)
    assert codec.vocab.parse(tokens).entities[0].tiles[a.tile].template == a.template
    assert structural_validity(codec.decode(tokens), dictionary).valid


def test_protonation_must_keep_component(codec, dictionary, peptide):
    state = codec.encode(peptide, k=2).code
    t = state.entities[0].tiles[0].template
    other = next(i for i, x in enumerate(dictionary.templates) if x.component != dictionary[t].component)
    with pytest.raises(ValueError):
        apply_symbolic(codec, state, Action("protonate", 0, 0, other))


def test_pairs_and_system_split():
    wt = "MKTAYIAKQRQISFVKSHFSRQ"
    mut = wt[:5] + "W" + wt[6:]
    entries = [Entry("1abc", (wt,), ("ATP",)), Entry("2abc", (mut,), ("ATP",)),
               Entry("3abc", (wt,), ("ADP",)), Entry("4abc", (wt,)), Entry("5abc", (wt, "KLMN")),
               Entry("6xyz", ("GGGSGGGSGGGSPPPPLLLL",))]
    pairs = find_pairs(entries)
    kinds = {p.action for p in pairs}
    assert {"mutate", "ligand_sub", "bind"} <= kinds
    train, test = split_pairs(pairs, test_fraction=0.5, held_out_actions=("bind",))
    assert not any(p.action == "bind" for p in train)
    assert not {p.system for p in train} & {p.system for p in test}


def test_transition_model_rollouts_always_parse(codec, peptide):
    torch = pytest.importorskip("torch")
    from batoken.world.model import ModelConfig, TransitionModel, build_sequence, collate

    small = peptide.subset(np.nonzero(peptide.res_ids <= 4)[0])
    state = codec.encode(small, k=1).code
    a = random_mutation(codec, state, np.random.default_rng(1))
    after = apply_symbolic(codec, state, a)
    model = TransitionModel(len(codec.vocab), ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64,
                                                          dropout=0.0, max_len=1024))
    ids, target, pad = collate([build_sequence(codec, state, a, after)], codec.vocab.id("pad"))
    loss = model.loss(ids, target, pad)
    loss.backward()
    assert torch.isfinite(loss)
    g = torch.Generator().manual_seed(0)
    out = model.rollout(codec, state, a, generator=g)
    codec.decode(codec.vocab.serialize(out))          # an untrained model still emits a decodable string


def test_kv_cache_matches_full_forward():
    torch = pytest.importorskip("torch")
    from batoken.world.model import ModelConfig, TransitionModel
    torch.manual_seed(0)
    m = TransitionModel(97, ModelConfig(d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0)).eval()
    ids = torch.randint(0, 97, (1, 23))
    full = m.head(m.hidden(ids))[0]
    caches = [[] for _ in m.blocks]
    h = m.hidden(ids[:, :10], caches, 0)
    steps = [m.head(h[0, -1])]
    for p in range(10, 23):
        h = m.hidden(ids[:, p:p + 1], caches, p)
        steps.append(m.head(h[0, -1]))
    assert torch.allclose(torch.stack(steps), full[9:], atol=1e-4)


def test_chunked_loss_matches_cross_entropy():
    torch = pytest.importorskip("torch")
    from torch.nn import functional as F
    from batoken.world.model import ModelConfig, TransitionModel
    torch.manual_seed(1)
    m = TransitionModel(50, ModelConfig(d_model=16, n_layers=1, n_heads=2, d_ff=32, dropout=0.0)).eval()
    ids = torch.randint(0, 50, (2, 30))
    tgt = torch.zeros_like(ids, dtype=torch.bool)
    tgt[0, 12:] = True
    tgt[1, 20:25] = True
    logits = m(ids[:, :-1])
    ref = [F.cross_entropy(logits[b][tgt[b, 1:]], ids[b, 1:][tgt[b, 1:]]) for b in range(2)]
    assert torch.allclose(m.loss(ids, tgt, chunk=7), torch.stack(ref).mean(), atol=1e-5)
    s, c = m.loss(ids, tgt, reduction="none")
    assert c.tolist() == [18.0, 5.0]          # positions 12..29 and 20..24


def test_batched_generate_matches_single_greedy(codec, peptide):
    torch = pytest.importorskip("torch")
    from batoken.code.tokens import Action
    from batoken.world.model import ModelConfig, TransitionModel, build_sequence
    torch.manual_seed(0)
    m = TransitionModel(len(codec.vocab), ModelConfig(d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0)).eval()
    state = codec.encode(peptide, epsilon=1.0).code
    D = codec.dictionary
    acts = []
    for n in (1, 2, 3):
        old = D[state.entities[0].tiles[n].template]
        tgt = next(i for i, t in enumerate(D.templates) if t.kind == old.kind and t.component != old.component)
        acts.append(Action("mutate", 0, n, tgt))
    prefixes = [build_sequence(codec, state, a)[0] for a in acts]
    single = [m.generate(codec.vocab, [p], temperature=0.0, budgets=[60], max_new=[400], dtype=torch.float32)[0]
              for p in prefixes]
    batch = m.generate(codec.vocab, prefixes, temperature=0.0, budgets=[60] * 3, max_new=[400] * 3,
                       dtype=torch.float32)
    for a, b in zip(single, batch):
        assert a.tokens == b.tokens and a.done == b.done


def test_batched_generate_handles_ragged_prefixes():
    torch = pytest.importorskip("torch")
    from batoken.world.model import ModelConfig, TransitionModel
    torch.manual_seed(0)
    m = TransitionModel(97, ModelConfig(d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0)).eval()
    a, b = torch.randint(0, 97, (1, 15)), torch.randint(0, 97, (1, 9))
    from batoken.world.model import StaticCache
    # padded batched prefill + one decode step equals each sequence alone
    nxt = torch.tensor([[5], [7]])
    ref = []
    for x, t in ((a, nxt[0:1]), (b, nxt[1:2])):
        c = [[] for _ in m.blocks]
        m.hidden(x, c, 0)
        ref.append(m.head(m.hidden(t, c, x.shape[1])[0, -1]))
    ids = torch.zeros(2, 15, dtype=torch.long)
    ids[0], ids[1, :9] = a[0], b[0]
    valid = torch.ones(2, 17, dtype=torch.bool)
    valid[1, 9:15] = False
    caches = [StaticCache(2, 4, 17, 8, valid, torch.float32, "cpu") for _ in m.blocks]
    m.hidden(ids, caches, 0)
    h = m.hidden(nxt, caches, torch.tensor([15, 9]))
    assert torch.allclose(m.head(h[:, 0]), torch.stack(ref), atol=1e-4)
