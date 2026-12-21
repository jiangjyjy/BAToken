"""Explicit BEFORE energy slots and a candidate-conditioned energy output.

The original vocabulary and tied V-way output head are unchanged. Nine input-only
IDs V..V+8 form a typed state block immediately before the EDIT target. Numeric
features occupy their own slots rather than being broadcast over structural tokens.
The next-state readout sees the completed candidate (including EOS), never the
target energy values. Official scoring remains an external, audited operation.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import ModelConfig
from .translation_model import TranslationTransitionModel
from .energy_state18 import ENERGY_FEATURE_NAMES, ENERGY_FEATURE_DIM, transform_energy_features

ENERGY_SLOT_NAMES = ("energy_begin", *ENERGY_FEATURE_NAMES, "energy_supported", "energy_end")
ENERGY_SLOT_COUNT = len(ENERGY_SLOT_NAMES)
JOINT_STATE_SCHEMA = "batoken_joint_state19_v1"


def augment_sequence(tokens, target_start: int, owner, vocab_size: int):
    """Insert the nine state slots before EDIT; return tokens, new start, owner.

    Original BEFORE/action positions (including the first SEP and auxiliary LM
    mask) are unchanged. Every inserted slot has owner (-1,-1). No target-energy
    number or target support bit is accepted by this function.
    """
    tokens = np.asarray(tokens)
    if tokens.ndim != 1 or not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError("tokens must be a one-dimensional integer array")
    if type(vocab_size) is not int or vocab_size < 4:
        raise ValueError("vocab_size must be an integer >=4")
    if not isinstance(target_start, (int, np.integer)) or not 1 <= target_start <= len(tokens):
        raise ValueError("target_start must split a nonempty prefix from the target")
    if np.any((tokens < 0) | (tokens >= vocab_size)):
        raise ValueError("expected original tokens, not an already augmented sequence")
    if tokens[target_start - 1] != 3 or np.count_nonzero(tokens[:target_start] == 3) != 2:
        raise ValueError("transition prefix must end at its second SEP")
    if owner is None:
        own = np.full((len(tokens), 2), -1, dtype=np.int64)
    else:
        own = np.asarray(owner)
        if own.shape != (len(tokens), 2) or not np.issubdtype(own.dtype, np.integer):
            raise ValueError("owner must be an integer array of shape (L,2)")
    slots = np.arange(vocab_size, vocab_size + ENERGY_SLOT_COUNT, dtype=np.int64)
    seq = np.concatenate((tokens[:target_start], slots, tokens[target_start:])).astype(np.int64)
    owners = np.concatenate((own[:target_start], np.full((ENERGY_SLOT_COUNT, 2), -1), own[target_start:])).astype(np.int64)
    return seq, int(target_start) + ENERGY_SLOT_COUNT, owners


def augment_prefix(prefix, owner, vocab_size: int):
    tokens, _, owners = augment_sequence(prefix, len(prefix), owner, vocab_size)
    return tokens.tolist(), owners


def fit_normalization(features, supported):
    """Fit one TRAIN side of the signed-log normalization (caller audits split)."""
    x = np.asarray(features, dtype=np.float64)
    m = np.asarray(supported)
    if x.ndim != 2 or x.shape[1] != ENERGY_FEATURE_DIM or m.shape != (len(x),) or m.dtype != np.bool_:
        raise ValueError("expected (N,6) features and (N,) boolean support")
    if not m.any() or not np.isfinite(x[m]).all():
        raise ValueError("normalization requires finite supported training states")
    y = transform_energy_features(torch.from_numpy(x[m])).numpy()
    return y.mean(0).astype(np.float32), np.maximum(y.std(0), 1e-6).astype(np.float32)


class JointStateTransitionModel(TranslationTransitionModel):
    """Shared AR edit backbone with typed numeric input slots and energy readout.

    All three pilot arms instantiate exactly the same parameters and slots.
    baseline: energy_enabled=False, energy_output_enabled=False
    input:    energy_enabled=True,  energy_output_enabled=False
    joint:    energy_enabled=True,  energy_output_enabled=True

    Numeric slot value vectors start at zero, so paired arms start from identical
    logits, although inserting slots is not identical to the unmodified transition model.
    """
    def __init__(self, vocab_size: int, cfg: ModelConfig = ModelConfig(), *,
                 energy_enabled: bool = True, energy_output_enabled: bool = True):
        super().__init__(vocab_size, cfg)
        if type(energy_enabled) is not bool or type(energy_output_enabled) is not bool:
            raise ValueError("energy switches must be booleans")
        self.energy_enabled = energy_enabled
        self.energy_output_enabled = energy_output_enabled
        self.joint_slot_embedding = nn.Embedding(ENERGY_SLOT_COUNT, cfg.d_model)
        self.joint_value_embedding = nn.Embedding(7, cfg.d_model)
        self.joint_energy_head = nn.Sequential(nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, cfg.d_model // 2),
                                               nn.SiLU(), nn.Linear(cfg.d_model // 2, ENERGY_FEATURE_DIM))
        self.joint_slot_embedding.apply(self._init)
        nn.init.zeros_(self.joint_value_embedding.weight)
        self.joint_energy_head.apply(self._init)
        self.joint_value_embedding.requires_grad_(energy_enabled)
        self.joint_energy_head.requires_grad_(energy_output_enabled)
        self.translation_head.requires_grad_(False)
        for side in ("before", "after"):
            self.register_buffer(f"joint_{side}_mean", torch.zeros(ENERGY_FEATURE_DIM))
            self.register_buffer(f"joint_{side}_scale", torch.ones(ENERGY_FEATURE_DIM))
        self.register_buffer("joint_normalization_ready", torch.tensor(False))
        self._joint_condition = None

    def load_task13_state_dict(self, state: Mapping[str, torch.Tensor]):
        new = {k for k in self.state_dict() if k.startswith("joint_")}
        original = set(self.state_dict()) - new
        if set(state) != original:
            raise ValueError(f"transition-model state mismatch: missing={sorted(original-set(state))}; unexpected={sorted(set(state)-original)}")
        if not torch.equal(state["tok.weight"], state["head.weight"]):
            raise ValueError("transition-model token and output weights must be tied")
        result = self.load_state_dict(state, strict=False)
        if set(result.missing_keys) != new or result.unexpected_keys:
            raise RuntimeError("Unexpected transition-model warm-start mismatch")
        return result

    def set_energy_normalization(self, before_mean, before_scale, after_mean, after_scale, *, source_split: str):
        if source_split != "train":
            raise ValueError("normalization must be fitted using the training split only")
        for side, mean, scale in (("before", before_mean, before_scale), ("after", after_mean, after_scale)):
            mean = torch.as_tensor(mean, device=self.tok.weight.device, dtype=torch.float32)
            scale = torch.as_tensor(scale, device=self.tok.weight.device, dtype=torch.float32)
            if mean.shape != (6,) or scale.shape != (6,) or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError("normalization requires finite six-vectors and positive scales")
            getattr(self, f"joint_{side}_mean").copy_(mean)
            getattr(self, f"joint_{side}_scale").copy_(scale)
        self.joint_normalization_ready.fill_(True)

    def _normalized(self, features, supported, batch_size, side):
        if not bool(self.joint_normalization_ready):
            raise ValueError("install training-only energy normalization first")
        if not isinstance(features, torch.Tensor) or not isinstance(supported, torch.Tensor):
            raise ValueError("energy calls require explicit feature and support tensors")
        if features.shape != (batch_size, 6) or not features.is_floating_point() or supported.shape != (batch_size,) or supported.dtype != torch.bool:
            raise ValueError("features/support must have shapes (B,6)/(B,) and floating/bool dtype")
        if features.device != self.tok.weight.device or supported.device != features.device:
            raise ValueError("model and energy tensors must share a device")
        if not bool(torch.isfinite(features[supported]).all()):
            raise ValueError("supported energy features must be finite")
        safe = torch.where(supported[:, None], features, torch.zeros_like(features))
        z = transform_energy_features(safe).float()
        z = (z - getattr(self, f"joint_{side}_mean")) / getattr(self, f"joint_{side}_scale")
        z = torch.where(supported[:, None], z, torch.zeros_like(z))
        if not bool(torch.isfinite(z).all()):
            raise ValueError("normalized energy is not finite")
        return z

    @contextmanager
    def energy_context(self, features, supported, *, batch_size: int):
        if self._joint_condition is not None:
            raise RuntimeError("nested energy contexts are forbidden")
        if self.energy_enabled:
            z = self._normalized(features, supported, batch_size, "before")
            condition = torch.cat((z, supported[:, None].to(z.dtype)), dim=1)
        else:
            condition = self.tok.weight.new_zeros((batch_size, 7))
        self._joint_condition = condition
        try:
            yield
        finally:
            self._joint_condition = None

    def embed(self, ids, owner=None):
        if self._joint_condition is None or self._joint_condition.shape[0] != ids.shape[0]:
            raise RuntimeError("joint embedding requires a matching call-scoped energy context")
        if bool(((ids < 0) | (ids >= self.vocab_size + ENERGY_SLOT_COUNT)).any()):
            raise ValueError("input token is outside the structure vocabulary and typed energy slots")
        slots = ids >= self.vocab_size
        if owner is not None and bool((owner[slots] != -1).any()):
            raise ValueError("energy slots cannot have structural owners")
        x = super().embed(ids.masked_fill(slots, 0), owner)
        # Only nine positions per example need typed-value embeddings. Avoid
        # allocating two extra (B,L,D) tensors for long structural sequences.
        b, t = slots.nonzero(as_tuple=True)
        slot_idx = ids[b, t] - self.vocab_size
        types = self.joint_slot_embedding(slot_idx)
        # Slot 0/8 are delimiters. Slots 1..6 hold scalar features, slot 7 support.
        value_idx = (slot_idx - 1).clamp(0, 6)
        scalar = self._joint_condition[b, value_idx]
        numeric = (slot_idx >= 1) & (slot_idx <= 7)
        typed = types + self.joint_value_embedding(value_idx) * (scalar * numeric).unsqueeze(-1)
        x[b, t] = typed.to(x.dtype)
        return x

    def _validate_complete_slots(self, ids):
        if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("ids must be an integer tensor of shape (B,L)")
        is_slot = ids >= self.vocab_size
        if bool((is_slot.sum(1) != ENERGY_SLOT_COUNT).any()):
            raise ValueError("each complete prefix/candidate must contain exactly one typed energy block")
        expected = torch.arange(self.vocab_size, self.vocab_size + ENERGY_SLOT_COUNT, device=ids.device)
        for row in range(ids.shape[0]):
            positions = is_slot[row].nonzero().flatten()
            if not torch.equal(ids[row, positions].long(), expected) or not bool((positions[1:] - positions[:-1] == 1).all()):
                raise ValueError("typed energy block must be contiguous and in schema order")

    def _energy_from_hidden(self, hidden, ids, pad_mask=None):
        if pad_mask is None:
            lengths = torch.full((ids.shape[0],), ids.shape[1], device=ids.device, dtype=torch.long)
        else:
            if pad_mask.shape != ids.shape or pad_mask.dtype != torch.bool:
                raise ValueError("pad_mask must be boolean and match ids")
            lengths = (~pad_mask).sum(1)
            expected = torch.arange(ids.shape[1], device=ids.device)[None, :] >= lengths[:, None]
            if not torch.equal(pad_mask, expected):
                raise ValueError("only contiguous right padding is supported")
        if bool((lengths < 1).any()):
            raise ValueError("energy output needs a completed nonempty candidate")
        b = torch.arange(ids.shape[0], device=ids.device)
        if bool((ids[b, lengths - 1] != 2).any()):
            raise ValueError("candidate energy readout requires complete EDIT ending in EOS")
        return self.joint_energy_head(hidden[b, lengths - 1]).float()

    def _loss_from_hidden(self, hidden, ids, target_mask, pad_mask, owner, aux_mask, aux_weight,
                          after_energy_features, after_energy_supported, energy_weight, chunk, reduction):
        if reduction not in ("example", "token", "none") or chunk < 1:
            raise ValueError("invalid CE reduction or chunk size")
        if target_mask.shape != ids.shape or target_mask.dtype != torch.bool:
            raise ValueError("target_mask must match ids and be boolean")
        if energy_weight < 0 or (energy_weight and not self.energy_output_enabled):
            raise ValueError("energy weight requires an enabled output head and nonnegative value")
        effective_pad = torch.zeros_like(ids, dtype=torch.bool) if pad_mask is None else pad_mask
        if effective_pad.shape != ids.shape or effective_pad.dtype != torch.bool:
            raise ValueError("pad_mask must match ids and be boolean")
        for mask in (target_mask, aux_mask):
            if mask is not None:
                if mask.shape != ids.shape or mask.dtype != torch.bool:
                    raise ValueError("LM masks must match ids and be boolean")
                if bool((mask & ~effective_pad & (ids >= self.vocab_size)).any()):
                    raise ValueError("input-only energy slots must be excluded from all token CE masks")
        def part(mask):
            chosen = mask[:, 1:] & ~effective_pad[:, 1:]
            bi, ti = chosen.nonzero(as_tuple=True)
            sums = hidden.new_zeros((ids.shape[0],), dtype=torch.float32)
            for start in range(0, len(bi), chunk):
                b, t = bi[start:start+chunk], ti[start:start+chunk]
                logits = self.head(hidden[b, t]).float()
                sums.index_add_(0, b, F.cross_entropy(logits, ids[b, t+1], reduction="none"))
            return sums, chosen.sum(1).float()
        sums, counts = part(target_mask)
        if reduction == "none":
            if energy_weight:
                raise ValueError("reduction=none only returns token NLL")
            return sums, counts
        if reduction == "token":
            ce = sums.sum() / counts.sum().clamp_min(1)
        else:
            present = counts > 0
            ce = (sums[present] / counts[present]).mean() if bool(present.any()) else hidden.sum()*0
        state = hidden.sum()*0
        if aux_mask is not None and aux_weight:
            a, n = part(aux_mask)
            present = n > 0
            if bool(present.any()):
                state = (a[present] / n[present]).mean()
        energy = hidden.sum()*0
        prediction = None
        n_energy = 0
        if energy_weight:
            target = self._normalized(after_energy_features, after_energy_supported, ids.shape[0], "after")
            prediction = self._energy_from_hidden(hidden, ids, effective_pad)
            n_energy = int(after_energy_supported.sum().item())
            error = F.smooth_l1_loss(prediction, target, beta=1., reduction="none").mean(1)
            # Missing rows keep their original denominator, avoiding batch-composition
            # dependent amplification of scarce supported labels.
            energy = (error * after_energy_supported).mean()
        total = ce + aux_weight*state + energy_weight*energy
        return dict(total=total, ce=ce, state=state, energy=energy, n_energy=n_energy,
                    energy_prediction_normalized=prediction)

    def forward(self, ids, target_mask=None, pad_mask=None, owner=None, *,
                energy_features=None, energy_supported=None, after_energy_features=None,
                after_energy_supported=None, energy_weight=0., aux_mask=None, aux_weight=0.,
                chunk=4096, reduction="example", return_components=False, translation_weight=0.):
        if translation_weight:
            raise ValueError("the joint energy model does not enable the historical translation auxiliary head")
        self._validate_complete_slots(ids)
        with self.energy_context(energy_features, energy_supported, batch_size=ids.shape[0]):
            hidden = self.hidden(ids, owner=owner)
            if target_mask is None:
                if after_energy_features is not None or after_energy_supported is not None or energy_weight:
                    raise ValueError("after energy labels are only accepted as supervised loss targets")
                return self.head(hidden)
            parts = self._loss_from_hidden(hidden, ids, target_mask, pad_mask, owner, aux_mask, aux_weight,
                                           after_energy_features, after_energy_supported, energy_weight, chunk, reduction)
            if reduction == "none":
                return parts
            self.last_loss_parts = {k: v.detach() if isinstance(v, torch.Tensor) else v for k,v in parts.items() if k != "energy_prediction_normalized"}
            return parts if return_components else parts["total"]

    @torch.no_grad()
    def predict_energy(self, ids, pad_mask=None, owner=None, *, energy_features=None, energy_supported=None):
        """Read energy for the exact completed candidate supplied by the caller.

        This is a learned estimate, not a formal score. `finite` rejects numerical
        overflow; physical validity and formal support are audited externally.
        """
        if not bool(self.joint_normalization_ready):
            raise ValueError("install training-only energy normalization first")
        self._validate_complete_slots(ids)
        self.eval()
        with self.energy_context(energy_features, energy_supported, batch_size=ids.shape[0]):
            prediction = self._energy_from_hidden(self.hidden(ids, owner=owner), ids, pad_mask)
        transformed = prediction * self.joint_after_scale + self.joint_after_mean
        terms = transformed[:, :5]
        raw = torch.cat((terms.sign() * torch.expm1(terms.abs()), transformed[:, 5:]), dim=1)
        finite = torch.isfinite(raw).all(1) & torch.isfinite(prediction).all(1)
        return dict(normalized=prediction, transformed=transformed, features=raw, finite=finite,
                    energy_output_enabled=self.energy_output_enabled, source="model_prediction")

    @torch.no_grad()
    def generate(self, vocab, prefixes, *args, energy_features=None, energy_supported=None, **kwargs):
        """Original grammar decoding with ALREADY augmented input prefixes."""
        if not prefixes or len(vocab) != self.vocab_size:
            raise ValueError("generation requires nonempty prefixes and the original vocabulary")
        expected = list(range(self.vocab_size, self.vocab_size + ENERGY_SLOT_COUNT))
        if any(list(p[-ENERGY_SLOT_COUNT:]) != expected for p in prefixes):
            raise ValueError("generate requires the typed energy block at the end of each prefix")
        with self.energy_context(energy_features, energy_supported, batch_size=len(prefixes)):
            return super().generate(vocab, prefixes, *args, **kwargs)
