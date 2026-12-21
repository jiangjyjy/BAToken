"""Prefix-only translation supervision on the unchanged transition model.

The auxiliary queries see only ``s, a``.  Their candidate owners must be constructed
from ``s, a`` by the caller; after-state edit support may mask supervision, never
select the inference query set.  The ordinary autoregressive output is unchanged.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .model import ModelConfig, TransitionModel


class PrefixTranslationHead(nn.Module):
    """One cross-attention block and a three-coordinate local-frame readout."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.query_norm = nn.LayerNorm(cfg.d_model)
        self.source_norm = nn.LayerNorm(cfg.d_model)
        self.q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.output_norm = nn.LayerNorm(cfg.d_model)
        self.readout = nn.Linear(cfg.d_model, 3)

    def forward(self, source, query, source_mask, query_mask):
        batch, length, width = source.shape
        n_query = query.shape[1]
        qs = self.query_norm(query)
        ss = self.source_norm(source)
        q = self.q(qs).view(batch, n_query, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(ss).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v(ss).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=source_mask[:, None, None, :], dropout_p=0.0,
        ).transpose(1, 2).reshape(batch, n_query, width)
        result = self.readout(self.output_norm(query + self.proj(attended)))
        return result.masked_fill(~query_mask[..., None], 0.0)


class TranslationTransitionModel(TransitionModel):
    """Same base parameter names and generation, with ``translation_head.*`` added."""

    def __init__(self, vocab_size: int, cfg: ModelConfig = ModelConfig()):
        # Initialize the base first: under the same seed its weights exactly match
        # TransitionModel, regardless of the subsequently added head parameters.
        super().__init__(vocab_size, cfg)
        self.translation_head = PrefixTranslationHead(cfg)
        self.translation_head.apply(self._init)
        self.last_loss_parts: dict[str, torch.Tensor] = {}

    def _translation_from_hidden(self, hidden, starts, query_owner, query_mask, pad_mask=None):
        batch, length, _ = hidden.shape
        if starts.shape != (batch,) or starts.dtype not in (torch.int32, torch.int64):
            raise ValueError("starts must be an integer tensor of shape (B,)")
        if bool(((starts < 1) | (starts > length)).any()):
            raise ValueError("every prefix must contain at least one token and fit the hidden sequence")
        if query_owner.ndim != 3 or query_owner.shape[0] != batch or query_owner.shape[2] != 2:
            raise ValueError("query_owner must have shape (B, Q, 2)")
        if query_owner.dtype not in (torch.int32, torch.int64):
            raise ValueError("query_owner must be integer")
        if query_mask.shape != query_owner.shape[:2] or query_mask.dtype != torch.bool:
            raise ValueError("query_mask must be boolean with shape (B, Q)")
        if query_owner.shape[1] == 0:
            raise ValueError("pad an empty query set to at least one masked query")
        prefix = torch.arange(length, device=hidden.device)[None, :] < starts[:, None]
        if pad_mask is not None:
            if pad_mask.shape != (batch, length) or pad_mask.dtype != torch.bool:
                raise ValueError("pad_mask must be boolean and match the hidden sequence")
            # Base hidden() is causal and assumes right padding. An internal pad
            # could already contaminate prefix hidden states before this mask.
            if bool((prefix & pad_mask).any()):
                raise ValueError("prefix tokens must be contiguous; padding is only allowed after starts")
            prefix = prefix & ~pad_mask
        safe_owner = query_owner.masked_fill(~query_mask[..., None], 0).long()
        if bool((safe_owner < 0).any()):
            raise ValueError("active queries need nonnegative entity and tile owners")
        e = safe_owner[..., 0] + self.cfg.eref_offset
        i = safe_owner[..., 1] + self.cfg.ptr_offset
        if bool(((e >= self.vocab_size) | (i >= self.vocab_size)).any()):
            raise ValueError("query owner embedding index exceeds the vocabulary")
        owner_features = self.tok(e) + self.tok(i)
        last = hidden[torch.arange(batch, device=hidden.device), starts.long() - 1]
        query = owner_features + last[:, None, :]
        # Truncate suffix columns too, so after states are not even projected into
        # K/V. Per-example masks exclude shorter prefixes within this rectangle.
        limit = int(starts.max().item())
        return self.translation_head(hidden[:, :limit], query, prefix[:, :limit], query_mask)

    def predict_translation(self, ids, pad_mask, owner, starts, query_owner, query_mask):
        """Return (B,Q,3) local translations using only prefix inputs.

        Right padding is permitted.  If an input rectangle contains additional
        tokens beyond starts they are sliced/masked and cannot affect a prediction.
        No after-state, target coordinates, or target edit support is accepted.
        """
        if ids.ndim != 2 or starts.shape != (ids.shape[0],):
            raise ValueError("ids and starts must have shapes (B,L) and (B,)")
        if bool(((starts < 1) | (starts > ids.shape[1])).any()):
            raise ValueError("starts outside input sequence")
        limit = int(starts.max().item())
        hidden = self.hidden(ids[:, :limit], owner=None if owner is None else owner[:, :limit])
        return self._translation_from_hidden(
            hidden, starts, query_owner, query_mask,
            None if pad_mask is None else pad_mask[:, :limit],
        )

    @staticmethod
    def translation_loss(prediction, delta_target, delta_mask, query_mask):
        """Mean over XYZ, labelled queries per example, then labelled examples."""
        if delta_target.shape != prediction.shape:
            raise ValueError("delta_target must have shape (B,Q,3)")
        if delta_mask.shape != prediction.shape[:2] or delta_mask.dtype != torch.bool:
            raise ValueError("delta_mask must be boolean with shape (B,Q)")
        if bool((delta_mask & ~query_mask).any()):
            raise ValueError("delta_mask cannot supervise an inactive query")
        if bool((delta_mask[..., None] & ~torch.isfinite(delta_target)).any()):
            raise ValueError("supervised translation targets must be finite")
        # Unlabelled slots may carry NaN; remove them before evaluating the loss.
        safe = torch.where(delta_mask[..., None], delta_target, prediction.detach())
        errors = F.smooth_l1_loss(prediction.float(), safe.float(), beta=1.0, reduction="none").mean(-1)
        counts = delta_mask.sum(-1)
        sums = (errors * delta_mask).sum(-1)
        valid = counts > 0
        return (sums[valid] / counts[valid]).mean() if bool(valid.any()) else prediction.sum() * 0.0

    def loss(self, ids, target_mask, pad_mask=None, chunk=4096, reduction="example",
             aux_mask=None, aux_weight=0.0, owner=None, *, starts=None,
             query_owner=None, query_mask=None, delta_target=None, delta_mask=None,
             translation_weight=0.0):
        """Original CE/state LM plus auxiliary loss; a single base hidden pass.

        Both A0 and A1 must supply all translation arguments.  The A0 weight is
        zero but the full head executes, retaining a DDP gradient path for it.
        With no translation arguments this also supports the base loss API.
        """
        supplied = (starts, query_owner, query_mask, delta_target, delta_mask)
        has_translation = any(x is not None for x in supplied)
        if has_translation and not all(x is not None for x in supplied):
            raise ValueError("all five translation tensors are required together")
        if translation_weight != 0 and not has_translation:
            raise ValueError("nonzero translation_weight requires translation tensors")
        if reduction not in ("example", "token", "none"):
            raise ValueError("unknown CE reduction")
        if chunk < 1:
            raise ValueError("chunk must be positive")
        hidden = self.hidden(ids[:, :-1], owner=None if owner is None else owner[:, :-1])
        target = ids[:, 1:]

        def part(mask):
            chosen = mask[:, 1:]
            if pad_mask is not None:
                chosen = chosen & ~pad_mask[:, 1:]
            b_idx, t_idx = chosen.nonzero(as_tuple=True)
            sums = torch.zeros(ids.shape[0], device=ids.device, dtype=torch.float32)
            for start in range(0, len(b_idx), chunk):
                bi, ti = b_idx[start:start + chunk], t_idx[start:start + chunk]
                logits = self.head(hidden[bi, ti]).float()
                sums.index_add_(0, bi, F.cross_entropy(logits, target[bi, ti], reduction="none"))
            return sums, chosen.sum(1).float()

        sums, counts = part(target_mask)
        if reduction == "none":
            if has_translation:
                raise ValueError("reduction='none' is reserved for base token-NLL evaluation")
            return sums, counts
        if reduction == "token":
            ce = sums.sum() / counts.sum().clamp(min=1.0)
        else:
            valid = counts > 0
            ce = (sums[valid] / counts[valid]).mean() if bool(valid.any()) else hidden.sum() * 0.0
        state = hidden.sum() * 0.0
        if aux_mask is not None and aux_weight > 0:
            a_s, a_c = part(aux_mask)
            valid = a_c > 0
            if bool(valid.any()):
                state = (a_s[valid] / a_c[valid]).mean()
        trans = hidden.sum() * 0.0
        if has_translation:
            prediction = self._translation_from_hidden(
                hidden, starts, query_owner, query_mask,
                None if pad_mask is None else pad_mask[:, :-1],
            )
            trans = self.translation_loss(prediction, delta_target, delta_mask, query_mask)
        total = ce + aux_weight * state + translation_weight * trans
        self.last_loss_parts = {
            "ce": ce.detach(), "state": state.detach(), "translation": trans.detach(), "total": total.detach(),
        }
        return total
