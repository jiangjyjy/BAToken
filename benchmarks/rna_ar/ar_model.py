"""Standalone verbatim mirror of `batoken.world.model` core AR components (`ModelConfig`, `StaticCache`, `TransitionModel`).

Used as a seamless fallback on remote GPU hosts whose older `batoken` runtime snapshot
predates `batoken/world/model.py`. Mathematically and architecturally byte-for-byte
identical to `batoken.world.model.TransitionModel` (Pre-Norm RoPE GPT + StaticCache).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_len: int = 32768
    rope_base: float = 100000.0
    checkpoint_activations: bool = False
    tile_embed: bool = False
    eref_offset: int = 0
    ptr_offset: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class StaticCache:
    """Preallocated key/value cache of one layer for batched generation."""

    def __init__(self, B: int, n_heads: int, max_len: int, head_dim: int, valid: torch.Tensor, dtype, device):
        self.k = torch.zeros(B, n_heads, max_len, head_dim, dtype=dtype, device=device)
        self.v = torch.zeros_like(self.k)
        self.valid = valid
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
        if isinstance(cache, StaticCache):
            cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        causal, mask = True, None
        if isinstance(cache, StaticCache):
            n = cache.n
            cache.k[:, :, n : n + L], cache.v[:, :, n : n + L] = k.to(cache.k.dtype), v.to(cache.v.dtype)
            cache.n = n + L
            if n:
                assert L == 1, "a static cache decodes one token at a time after the prefill"
                k, v = cache.k[:, :, : n + 1], cache.v[:, :, : n + 1]
                causal, mask = False, cache.valid[:, None, None, : n + 1]
        elif cache is not None:
            if cache:
                k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
                causal = L > 1
            cache[:] = [k, v]
        if mask is not None:
            att = torch.matmul(q, k.transpose(-1, -2)).float() * (1.0 / math.sqrt(self.hd))
            att = torch.softmax(att.masked_fill(~mask, -math.inf), -1)
            y = torch.matmul(att.to(v.dtype), v)
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=causal, dropout_p=self.drop if self.training else 0.0
            )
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
        if isinstance(start, torch.Tensor):
            t = start.to(device=device, dtype=torch.float32)[:, None] + torch.arange(L, device=device)
            f = t[..., None] * self.inv_freq
            return f.cos().to(dtype)[:, None], f.sin().to(dtype)[:, None]
        t = torch.arange(start, start + L, device=device, dtype=torch.float32)
        f = torch.outer(t, self.inv_freq)
        return f.cos().to(dtype)[None, None], f.sin().to(dtype)[None, None]

    def embed(self, ids: torch.Tensor, owner: torch.Tensor | None = None) -> torch.Tensor:
        x = self.tok(ids)
        if self.cfg.tile_embed and owner is not None:
            e, i = owner[..., 0].long(), owner[..., 1].long()
            x = x + self.tok(self.cfg.eref_offset + e.clamp(min=0)) * (e >= 0).unsqueeze(-1).to(x.dtype)
            x = x + self.tok(self.cfg.ptr_offset + i.clamp(min=0)) * (i >= 0).unsqueeze(-1).to(x.dtype)
        return x

    def hidden(self, ids: torch.Tensor, caches: list | None = None, start=0, owner: torch.Tensor | None = None) -> torch.Tensor:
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
        if target_mask is not None:
            return self.loss(ids, target_mask, pad_mask, owner=owner, **kw)
        return self.head(self.hidden(ids, owner=owner))

    def loss(self, ids: torch.Tensor, target_mask: torch.Tensor, pad_mask: torch.Tensor | None = None,
             chunk: int = 4096, reduction: str = "example", aux_mask: torch.Tensor | None = None,
             aux_weight: float = 0.0, owner: torch.Tensor | None = None):
        h = self.hidden(ids[:, :-1], owner=None if owner is None else owner[:, :-1])
        tgt = ids[:, 1:]

        def part(mask):
            m = mask[:, 1:]
            if pad_mask is not None:
                m = m & ~pad_mask[:, 1:]
            b_idx, t_idx = m.nonzero(as_tuple=True)
            sums = torch.zeros(ids.shape[0], device=ids.device, dtype=torch.float32)
            for s in range(0, len(b_idx), chunk):
                bi, ti = b_idx[s : s + chunk], t_idx[s : s + chunk]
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
