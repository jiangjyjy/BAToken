"""Before-state formal-energy conditioning of the unchanged transition LM.

Energy is an external state descriptor, not a new text token and not an output
label leaked into the prefix.  Six raw features comprise the five official
OpenMM force-group energies per ALL atom and log1p(all-atom count).  The caller
must construct them using the before state only, apply transform_energy_features,
then fit mean/scale on supported TRAIN states only. Missing energies have an explicit support bit, never an
invented measured zero.  This module does not calculate or approximate energy.

Every public forward/generate call binds its own condition and releases it even
on failure.  The condition is injected at embedding time in prefill AND each
KV-cache decoding step.  Transition-model token IDs, owner embeddings and grammar stay
unchanged.  The adapter's output starts at zero for an exact warm-start.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Mapping

import torch
from torch import nn

from .model import ModelConfig
from .translation_model import TranslationTransitionModel


ENERGY_FEATURE_NAMES = (
    "HarmonicBondForce_kj_mol_per_atom",
    "HarmonicAngleForce_kj_mol_per_atom",
    "PeriodicTorsionForce_kj_mol_per_atom",
    "NonbondedForce_kj_mol_per_atom",
    "CustomGBForce_kj_mol_per_atom",
    "log1p_all_atom_count",
)
ENERGY_FEATURE_DIM = len(ENERGY_FEATURE_NAMES)
ENERGY_TRANSFORM = "signed_log1p_force_terms_v1"


def transform_energy_features(raw):
    """Stable numerical encoding, NOT a change to the formal force-field score.

    Returns a Tensor: sign(x)*log1p(abs(x)) for the five per-atom force terms;
    the sixth feature is already log1p(atom_count) and remains unchanged.
    Training statistics must be fitted on this exact transform of supported
    TRAIN rows. Callers still pass raw six-vectors to the model.
    """
    raw = torch.as_tensor(raw)
    if raw.ndim < 1 or raw.shape[-1] != ENERGY_FEATURE_DIM or not raw.is_floating_point():
        raise ValueError("Raw energy features must be floating point with final dimension six")
    if not bool(torch.isfinite(raw).all()):
        raise ValueError("Numerical energy transform requires finite supported features")
    terms = raw[..., :5]
    return torch.cat((terms.sign() * torch.log1p(terms.abs()), raw[..., 5:]), dim=-1)


class EnergyStateTransitionModel(TranslationTransitionModel):
    """Transition model plus a global before-energy condition in token embeddings.

    ``forward`` and ``generate`` take ``energy_features: (B,6)`` and
    ``energy_supported: (B,) bool``.  Pass raw (not standardized) features; frozen
    training-only normalization of the signed-log transform lives in the checkpoint. A false support bit
    masks all six numerical values before normalization and reaches the adapter
    as a separate indicator.  Missing inputs cannot silently reuse prior calls.

    ``energy_enabled=False`` is an exact disabled-adapter control. It freezes
    adapter parameters, and needs neither features nor normalization. The
    original, unused translation head is kept for checkpoint compatibility;
    a trainer must freeze it or explicitly retain its zero-gradient DDP path.
    """

    def __init__(self, vocab_size: int, cfg: ModelConfig = ModelConfig(), *,
                 energy_hidden: int = 64, energy_enabled: bool = True):
        if type(energy_hidden) is not int or energy_hidden < 1:
            raise ValueError("energy_hidden must be a positive integer")
        if type(energy_enabled) is not bool:
            raise ValueError("energy_enabled must be boolean")
        super().__init__(vocab_size, cfg)
        self.energy_hidden = energy_hidden
        self.energy_enabled = energy_enabled
        self.energy_encoder = nn.Sequential(
            nn.Linear(ENERGY_FEATURE_DIM + 1, energy_hidden),
            nn.SiLU(),
            nn.Linear(energy_hidden, cfg.d_model),
        )
        self.energy_encoder.apply(self._init)
        nn.init.zeros_(self.energy_encoder[-1].weight)
        nn.init.zeros_(self.energy_encoder[-1].bias)
        self.energy_encoder.requires_grad_(energy_enabled)
        self.register_buffer("energy_mean", torch.zeros(ENERGY_FEATURE_DIM))
        self.register_buffer("energy_scale", torch.ones(ENERGY_FEATURE_DIM))
        self.register_buffer("energy_normalization_ready", torch.tensor(False))
        # Not a buffer: transient call-scoped tensors must never enter a ckpt.
        self._active_energy = None

    def set_energy_enabled(self, enabled: bool):
        if type(enabled) is not bool:
            raise ValueError("enabled must be boolean")
        if self._active_energy is not None:
            raise RuntimeError("Cannot change energy mode during an active call")
        self.energy_enabled = enabled
        self.energy_encoder.requires_grad_(enabled)

    def set_energy_normalization(self, mean, scale, *, source_split: str):
        """Install transformed-feature TRAIN statistics; never fit inside model."""
        if source_split != "train":
            raise ValueError("Energy normalization must come from the training split")
        if self._active_energy is not None:
            raise RuntimeError("Cannot change normalization during an active call")
        mean = torch.as_tensor(mean, device=self.energy_mean.device, dtype=self.energy_mean.dtype)
        scale = torch.as_tensor(scale, device=self.energy_scale.device, dtype=self.energy_scale.dtype)
        if mean.shape != (ENERGY_FEATURE_DIM,) or scale.shape != (ENERGY_FEATURE_DIM,):
            raise ValueError("Energy mean/scale must each contain exactly six features")
        if not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
            raise ValueError("Energy normalization requires finite mean and positive finite scale")
        with torch.no_grad():
            self.energy_mean.copy_(mean)
            self.energy_scale.copy_(scale)
            self.energy_normalization_ready.fill_(True)

    def load_task13_state_dict(self, state: Mapping[str, torch.Tensor]):
        """Strictly load all original transition-model tensors, preserving fresh adapter.

        This is for original transition-model checkpoints only. Energy-conditioned resumes must use
        ordinary ``load_state_dict(..., strict=True)`` including normalization.
        """
        new = {k for k in self.state_dict() if k.startswith("energy_")}
        original = set(self.state_dict()) - new
        if set(state) != original:
            raise ValueError(f"transition-model checkpoint key mismatch; missing={sorted(original-set(state))}, "
                             f"unexpected={sorted(set(state)-original)}")
        if not torch.equal(state["tok.weight"], state["head.weight"]):
            raise ValueError("transition-model checkpoint token/output weights must be tied")
        result = self.load_state_dict(state, strict=False)
        if set(result.missing_keys) != new or result.unexpected_keys:
            raise RuntimeError("Unexpected transition-model warm-start mismatch")
        return result

    def _validate_energy(self, features, supported, batch_size: int):
        if not bool(self.energy_normalization_ready):
            raise ValueError("Install training-only energy normalization before enabling energy input")
        if not isinstance(features, torch.Tensor) or not isinstance(supported, torch.Tensor):
            raise ValueError("Energy-enabled calls require explicit energy_features and energy_supported tensors")
        if features.shape != (batch_size, ENERGY_FEATURE_DIM) or not features.is_floating_point():
            raise ValueError("energy_features must be floating point with shape (B,6)")
        if supported.shape != (batch_size,) or supported.dtype != torch.bool:
            raise ValueError("energy_supported must be boolean with shape (B,)")
        device = self.tok.weight.device
        if features.device != device or supported.device != device:
            raise ValueError("Energy tensors and model must be on the same device")
        if not bool(torch.isfinite(features[supported]).all()):
            raise ValueError("Supported energy features must be finite")
        # Remove NaN/Inf placeholders before arithmetic. Missingness is separate.
        safe = torch.where(supported[:, None], features, torch.zeros_like(features))
        transformed = transform_energy_features(safe).to(self.energy_mean.dtype)
        normalized = (transformed - self.energy_mean) / self.energy_scale
        normalized = torch.where(supported[:, None], normalized, torch.zeros_like(normalized))
        if not bool(torch.isfinite(normalized).all()):
            raise ValueError("Normalized energy features exceed numeric range")
        return torch.cat((normalized, supported[:, None].to(normalized.dtype)), dim=-1)

    @contextmanager
    def energy_context(self, features, supported, *, batch_size: int):
        """Advanced direct-hidden/translation API; no nested/shared conditions."""
        if self._active_energy is not None:
            raise RuntimeError("Nested energy calls are forbidden; pass each batch its own condition")
        if not self.energy_enabled:
            # Deliberate control: features are not inspected or consumed.
            yield
            return
        condition = self._validate_energy(features, supported, batch_size)
        self._active_energy = condition
        try:
            yield
        finally:
            self._active_energy = None

    def embed(self, ids, owner=None):
        x = super().embed(ids, owner)
        if not self.energy_enabled:
            return x
        if self._active_energy is None:
            raise RuntimeError("Energy-enabled embedding requires an explicit per-call energy condition")
        if self._active_energy.shape[0] != ids.shape[0]:
            raise ValueError("Energy batch does not match token batch")
        condition = self.energy_encoder(self._active_energy)
        return x + condition.to(x.dtype)[:, None, :]

    def forward(self, ids, target_mask=None, pad_mask=None, owner=None, *,
                energy_features=None, energy_supported=None, **kw):
        with self.energy_context(energy_features, energy_supported, batch_size=ids.shape[0]):
            return super().forward(ids, target_mask, pad_mask, owner=owner, **kw)

    @torch.no_grad()
    def generate(self, vocab, prefixes, *args, energy_features=None, energy_supported=None, **kw):
        if not prefixes:
            raise ValueError("Generation requires a nonempty prefix batch")
        with self.energy_context(energy_features, energy_supported, batch_size=len(prefixes)):
            return super().generate(vocab, prefixes, *args, **kw)

    def predict_translation(self, ids, pad_mask, owner, starts, query_owner, query_mask, *,
                            energy_features=None, energy_supported=None):
        with self.energy_context(energy_features, energy_supported, batch_size=ids.shape[0]):
            return super().predict_translation(ids, pad_mask, owner, starts, query_owner, query_mask)
