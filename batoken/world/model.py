"""Autoregressive transition model p(s' | s, a): a decoder-only transformer.

Training sequence: ``<bos> s <sep> a <sep> s' <eos>``, loss on s' only. Sampling is masked by the
code grammar, so every rollout is a string the decoder accepts and therefore a chemically
admissible structure.

Implementation notes: pre-norm GPT blocks with rotary position embeddings and PyTorch's fused
scaled-dot-product attention (memory linear in length, so whole-structure contexts of ~32k tokens
fit); the output head is evaluated only on target positions and in chunks, because a full
vocabulary x length logit matrix would dominate memory; rollout keeps a KV cache.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..code.codec import Codec, TesseraCode
from ..code.tokens import Action, CodeParser
from .actions import action_tokens


@dataclass
class ModelConfig:
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_len: int = 32768            # longest context used at rollout
    rope_base: float = 100000.0
    checkpoint_activations: bool = False
    tile_embed: bool = False        # add the <eref:e> + <ptr:i> embeddings to the tokens of tile (e, i)
    eref_offset: int = 0            # vocabulary offsets of the eref / ptr classes (tile_embed only)
    ptr_offset: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def build_sequence(codec: Codec, before: TesseraCode, action: Action | list[Action],
                   after: TesseraCode | None = None) -> tuple[list[int], int]:
    """Token ids and the index where the target s' starts; several actions are concatenated."""
    v = codec.vocab
    actions = action if isinstance(action, list) else [action]
    seq = [v.id("bos")] + v.serialize(before)[1:-1] + [v.id("sep")]
    for a in actions:
        seq += action_tokens(codec, a)
    seq.append(v.id("sep"))
    start = len(seq)
    if after is not None:
        seq += v.serialize(after)[1:]          # body of s' ending with <eos>
    return seq, start


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class StaticCache:
    """Preallocated key/value cache of one layer for batched generation.

    Prefixes are right-padded to a common length; ``valid[b, j]`` marks the key columns sequence b
    may attend to (its own prefix and every generated column), so padding never takes part.
    """

    def __init__(self, B: int, n_heads: int, max_len: int, head_dim: int, valid: torch.Tensor, dtype, device):
        self.k = torch.zeros(B, n_heads, max_len, head_dim, dtype=dtype, device=device)
        self.v = torch.zeros_like(self.k)
        self.valid = valid                      # (B, max_len) bool, shared by all layers
        self.n = 0


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h, self.hd = cfg.n_heads, cfg.d_model // cfg.n_heads
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.fc = nn.Linear(cfg.d_model, cfg.d_ff)
        self.out = nn.Linear(cfg.d_ff, cfg.d_model)
        self.drop = cfg.dropout

    def forward(self, x, cos, sin, cache: list | StaticCache | None = None):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        if isinstance(cache, StaticCache):             # generation: keep q, k in the cache dtype (bf16), so the
            cos, sin = cos.to(q.dtype), sin.to(q.dtype)  # cache is not promoted to fp32 at every step
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        causal, mask = True, None
        if isinstance(cache, StaticCache):
            n = cache.n
            cache.k[:, :, n:n + L], cache.v[:, :, n:n + L] = k.to(cache.k.dtype), v.to(cache.v.dtype)
            cache.n = n + L
            if n:                       # decoding: one new token per sequence over its valid columns
                assert L == 1, "a static cache decodes one token at a time after the prefill"
                k, v = cache.k[:, :, :n + 1], cache.v[:, :, :n + 1]
                causal, mask = False, cache.valid[:, None, None, :n + 1]
        elif cache is not None:
            if cache:
                k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
                causal = L > 1          # one new token attends to the whole cache
            cache[:] = [k, v]
        if mask is not None:
            # single-query decoding: two GEMVs read the cache at full bandwidth, ~2x faster than the
            # fused kernels, which are tuned for long query blocks
            att = torch.matmul(q, k.transpose(-1, -2)).float() * (1.0 / math.sqrt(self.hd))
            att = torch.softmax(att.masked_fill(~mask, -math.inf), -1)
            y = torch.matmul(att.to(v.dtype), v)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=causal,
                                               dropout_p=self.drop if self.training else 0.0)
        x = x + F.dropout(self.proj(y.transpose(1, 2).reshape(B, L, D)), self.drop, self.training)
        return x + F.dropout(self.out(F.gelu(self.fc(self.ln2(x)))), self.drop, self.training)


class TransitionModel(nn.Module):
    def __init__(self, vocab_size: int, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0 and (cfg.d_model // cfg.n_heads) % 2 == 0
        self.cfg, self.vocab_size = cfg, vocab_size
        self.tok = nn.Embedding(vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight
        hd = cfg.d_model // cfg.n_heads
        self.register_buffer("inv_freq", 1.0 / cfg.rope_base ** (torch.arange(0, hd, 2).float() / hd), persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def _rope_tables(self, start, L: int, device, dtype):
        """Rotary tables for positions start .. start+L-1; ``start`` may be a (B,) tensor of offsets."""
        if isinstance(start, torch.Tensor):
            t = start.to(device=device, dtype=torch.float32)[:, None] + torch.arange(L, device=device)
            f = t[..., None] * self.inv_freq                       # (B, L, hd/2)
            return f.cos().to(dtype)[:, None], f.sin().to(dtype)[:, None]
        t = torch.arange(start, start + L, device=device, dtype=torch.float32)
        f = torch.outer(t, self.inv_freq)
        return f.cos().to(dtype)[None, None], f.sin().to(dtype)[None, None]

    def embed(self, ids: torch.Tensor, owner: torch.Tensor | None = None) -> torch.Tensor:
        """Token embeddings; with ``tile_embed`` and ``owner`` ((..., 2): entity, tile; -1 = none),
        every token of tile (e, i) also gets the embeddings of <eref:e> and <ptr:i> (tied with the
        token table), so a pointer token and the tile it names share a feature attention can match
        (batoken.world.edit.sequence owners)."""
        x = self.tok(ids)
        if self.cfg.tile_embed and owner is not None:
            e, i = owner[..., 0].long(), owner[..., 1].long()
            x = x + self.tok(self.cfg.eref_offset + e.clamp(min=0)) * (e >= 0).unsqueeze(-1).to(x.dtype)
            x = x + self.tok(self.cfg.ptr_offset + i.clamp(min=0)) * (i >= 0).unsqueeze(-1).to(x.dtype)
        return x

    def hidden(self, ids: torch.Tensor, caches: list | None = None, start=0,
               owner: torch.Tensor | None = None) -> torch.Tensor:
        x = F.dropout(self.embed(ids, owner), self.cfg.dropout, self.training)
        cos, sin = self._rope_tables(start, ids.shape[1], ids.device, x.dtype)
        for i, blk in enumerate(self.blocks):
            if self.cfg.checkpoint_activations and self.training and caches is None:
                x = checkpoint(blk, x, cos, sin, use_reentrant=False)
            else:
                x = blk(x, cos, sin, None if caches is None else caches[i])
        return self.norm(x)

    def forward(self, ids: torch.Tensor, target_mask: torch.Tensor | None = None,
                pad_mask: torch.Tensor | None = None, owner: torch.Tensor | None = None, **kw) -> torch.Tensor:
        """With ``target_mask``: the training loss (``loss``), so DDP wrappers can call the module.
        Without: full logits (small inputs only). Padding is at the end and the causal mask already
        keeps real tokens from attending to it."""
        if target_mask is not None:
            return self.loss(ids, target_mask, pad_mask, owner=owner, **kw)
        return self.head(self.hidden(ids, owner=owner))

    def loss(self, ids: torch.Tensor, target_mask: torch.Tensor, pad_mask: torch.Tensor | None = None,
             chunk: int = 4096, reduction: str = "example", aux_mask: torch.Tensor | None = None,
             aux_weight: float = 0.0, owner: torch.Tensor | None = None) -> torch.Tensor:
        """Next-token NLL on positions flagged by ``target_mask`` (the target segment).

        ``reduction="example"`` averages within each sequence and then over the batch, so every
        example counts once whatever its length; ``"token"`` averages over all target tokens;
        ``"none"`` returns per-example (sum, count) for evaluation. With ``aux_mask`` (the tokens
        of s) and ``aux_weight`` > 0, the per-example mean NLL on those positions is added with that
        weight: a state language-model term that keeps the model fluent in the structure grammar
        when the target itself is short (edit targets). One forward pass serves both terms.
        """
        h = self.hidden(ids[:, :-1], owner=None if owner is None else owner[:, :-1])
        tgt = ids[:, 1:]

        def part(mask):
            m = mask[:, 1:]
            if pad_mask is not None:
                m = m & ~pad_mask[:, 1:]
            b_idx, t_idx = m.nonzero(as_tuple=True)
            sums = torch.zeros(ids.shape[0], device=ids.device, dtype=torch.float32)
            for s in range(0, len(b_idx), chunk):
                bi, ti = b_idx[s:s + chunk], t_idx[s:s + chunk]
                logits = self.head(h[bi, ti]).float()
                sums.index_add_(0, bi, F.cross_entropy(logits, tgt[bi, ti], reduction="none"))
            return sums, m.sum(1).float()

        sums, counts = part(target_mask)
        if reduction == "none":
            return sums, counts
        if reduction == "token":
            out = sums.sum() / counts.sum().clamp(min=1.0)
        else:
            valid = counts > 0
            out = (sums[valid] / counts[valid]).mean() if valid.any() else sums.sum() * 0.0
        if aux_mask is not None and aux_weight > 0:
            a_s, a_c = part(aux_mask)
            ok = a_c > 0
            if ok.any():
                out = out + aux_weight * (a_s[ok] / a_c[ok]).mean()
        return out

    @torch.no_grad()
    def rollout(self, codec: Codec, before: TesseraCode, action: Action | list[Action], temperature: float = 1.0,
                budget: int | None = None, generator: torch.Generator | None = None) -> TesseraCode:
        """Sample s' under the grammar mask; the result always parses and decodes."""
        prefix, _ = build_sequence(codec, before, action)
        n_body = len(codec.vocab.serialize(before))
        budget = budget or 2 * n_body
        g = self.generate(codec.vocab, [prefix], temperature=temperature, budgets=[budget],
                          max_new=[min(8 * budget, max(1, self.cfg.max_len - len(prefix)))], generator=generator)[0]
        if not g.done:
            raise RuntimeError("rollout did not terminate")
        return g.code

    @torch.no_grad()
    def generate(self, vocab, prefixes: list[list[int]], temperature: float = 0.0, budgets: list[int] | None = None,
                 max_new: list[int] | None = None, generator: torch.Generator | None = None,
                 dtype=None, parsers: list | None = None, owners: list | None = None) -> list["Generation"]:
        """Batched grammar-masked decoding of s' for each prefix ``<bos> s <sep> a <sep>``.

        temperature 0 is greedy. ``parsers`` (one per prefix) replaces the default s' body grammar,
        e.g. the edit grammar (batoken.world.edit.edit_parser). ``owners`` ((L, 2) per prefix) feeds
        the tile embedding; generated tokens take the owner their parser reports. Past ``budgets[b]`` generated tokens
        the mask also forbids opening new tiles, entities, records or edit items whenever a closing
        token is admissible, so every sequence ends; one still open after ``max_new[b]`` tokens is
        returned with done=False.
        """
        self.eval()
        dev = next(self.parameters()).device
        dtype = dtype or (torch.bfloat16 if dev.type == "cuda" else torch.float32)
        B = len(prefixes)
        lens = [len(p) for p in prefixes]
        budgets = budgets or [2 * L for L in lens]
        max_new = max_new or [4 * b for b in budgets]
        Lp, total = max(lens), max(lens) + max(max_new)
        if total > self.cfg.max_len * 2:
            raise ValueError(f"context {total} exceeds twice the trained length {self.cfg.max_len}")
        ids = torch.zeros(B, Lp, dtype=torch.long, device=dev)
        for b, p in enumerate(prefixes):
            ids[b, :lens[b]] = torch.as_tensor(p, device=dev)
        valid = torch.ones(B, total, dtype=torch.bool, device=dev)
        for b, L in enumerate(lens):
            valid[b, L:Lp] = False
        hd = self.cfg.d_model // self.cfg.n_heads
        caches = [StaticCache(B, self.cfg.n_heads, total, hd, valid, dtype, dev) for _ in self.blocks]
        use_owner = self.cfg.tile_embed and owners is not None
        own = None
        if use_owner:
            own = torch.full((B, Lp, 2), -1, dtype=torch.long, device=dev)
            for b, o in enumerate(owners):
                own[b, :lens[b]] = torch.as_tensor(np.asarray(o), device=dev)
        with torch.autocast(dev.type, dtype=dtype, enabled=dtype != torch.float32):
            h = self.hidden(ids, caches, 0, owner=own)
        last = h[torch.arange(B, device=dev), torch.as_tensor(lens, device=dev) - 1]
        pos = torch.as_tensor(lens, device=dev)
        parsers = parsers if parsers is not None else [CodeParser(vocab, mode="body") for _ in range(B)]
        out = [[] for _ in range(B)]
        logp = [0.0] * B                                # log-probability of each sequence (masked, temperature 1)
        live = np.ones(B, dtype=bool)
        V, offsets = len(vocab), vocab.offsets
        for step in range(max(max_new)):
            mask = np.zeros((B, V), dtype=bool)
            for b in np.nonzero(live)[0]:
                if step >= max_new[b]:
                    live[b] = False
                    continue
                spec = parsers[b].allowed()
                if step >= budgets[b]:
                    classes = {c for c, _, _ in spec}
                    if "E_end" in classes:
                        spec = [x for x in spec if x[0] != "tile"]
                    if "eos" in classes:
                        spec = [x for x in spec if x[0] not in ("int", "link", "eref")]
                    spec = [x for x in spec if x[0] != "E" or len(spec) == 1]
                for c, lo, hi in spec:
                    mask[b, offsets[c] + lo:offsets[c] + hi] = True
            if not live.any():
                break
            mask[~live, 0] = True                       # finished sequences emit <pad> (ignored)
            logits = self.head(last).float()
            logits = logits.masked_fill(~torch.as_tensor(mask, device=dev), -math.inf)
            if temperature <= 0:
                nxt = logits.argmax(-1)
            else:
                probs = F.softmax(logits / temperature, -1)
                nxt = torch.multinomial(probs.cpu() if generator is not None and generator.device.type == "cpu"
                                        else probs, 1, generator=generator).view(-1).to(dev)
            nl = nxt.tolist()
            lp = F.log_softmax(logits, -1).gather(1, nxt.view(-1, 1)).view(-1).tolist()
            for b in np.nonzero(live)[0]:
                parsers[b].feed(nl[b])
                out[b].append(nl[b])
                logp[b] += lp[b]
                if parsers[b].done:
                    live[b] = False
            if not live.any():
                break
            step_own = None
            if use_owner:
                step_own = torch.as_tensor([getattr(p, "owner", (-1, -1)) for p in parsers],
                                           dtype=torch.long, device=dev).view(B, 1, 2)
            with torch.autocast(dev.type, dtype=dtype, enabled=dtype != torch.float32):
                h = self.hidden(nxt.view(B, 1), caches, pos, owner=step_own)
            last = h[:, 0]
            pos = pos + 1
        return [Generation(out[b], parsers[b].done, parsers[b].result if parsers[b].done else None, logp[b])
                for b in range(B)]


@dataclass
class Generation:
    tokens: list[int]               # generated s' body, ending with <eos> when done
    done: bool
    code: TesseraCode | None
    logp: float = 0.0               # sum of token log-probabilities under the grammar-masked model


def collate(batch: list[tuple], pad_id: int):
    """(tokens, target start[, owner (L, 2)]) items -> ids, target mask, pad mask[, owner (-1 padded)]."""
    L = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    target = torch.zeros((len(batch), L), dtype=torch.bool)
    pad = torch.ones((len(batch), L), dtype=torch.bool)
    with_owner = all(len(x) > 2 and x[2] is not None for x in batch)
    owner = torch.full((len(batch), L, 2), -1, dtype=torch.long) if with_owner else None
    for b, x in enumerate(batch):
        s, start = x[0], x[1]
        ids[b, :len(s)] = torch.as_tensor(np.asarray(s, dtype=np.int64))
        target[b, start:len(s)] = True
        pad[b, :len(s)] = False
        if with_owner:
            owner[b, :len(s)] = torch.as_tensor(np.asarray(x[2], dtype=np.int64))
    return (ids, target, pad, owner) if with_owner else (ids, target, pad)


def multi_step_rollout(model: TransitionModel, codec: Codec, state: TesseraCode, actions: list[Action],
                       **kw) -> list[TesseraCode]:
    out = []
    for a in actions:
        state = model.rollout(codec, state, a, **kw)
        out.append(state)
    return out
