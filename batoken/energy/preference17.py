"""Train transition-model token probabilities from audited, offline OpenMM preferences.

This is a loss/step integration API, not a candidate exporter or a force-field
implementation. The producer must parse candidate edits, reconstruct chemistry,
check action realization/geometry, and compute formal energies first. Hashes
below bind supplied metadata to token/owner arrays; they do NOT establish that
the supplied chemistry or owner semantics are correct.

Both policy and frozen reference use full-vocabulary teacher-forced SUM logp.
The transition model's grammar-masked ``Generation.logp`` is deliberately never consumed.
OpenMM energies supply offline pair ordering; gradients flow through token NLL,
not through discrete decoding or an alleged differentiable force-field path.
Beta is a preference-training scale, not a physical inverse temperature.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Real
from typing import Any, Mapping, Sequence

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class TokenBatch:
    ids: torch.Tensor
    target_mask: torch.Tensor
    pad_mask: torch.Tensor
    owner: torch.Tensor


@dataclass(frozen=True)
class CandidateBatch(TokenBatch):
    records: Sequence[Mapping[str, Any]]


@dataclass
class PreferenceResult:
    loss: torch.Tensor
    metrics: dict[str, Any]


@dataclass
class Task13EnergyResult:
    loss: torch.Tensor
    supervised_loss: torch.Tensor
    preference_loss: torch.Tensor | None
    metrics: dict[str, Any]


class NoComparableEnergyPairs(ValueError):
    """All otherwise valid energy gaps are below the declared threshold."""


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def candidate_digests(batch: TokenBatch, row: int) -> dict[str, str]:
    """Bind unpadded token/owner records; this is not chemical validation."""
    keep = ~batch.pad_mask[row]
    return {"sequence_sha256": _digest(batch.ids[row, keep].detach().cpu().tolist()),
            "owners_sha256": _digest(batch.owner[row, keep].detach().cpu().tolist())}


def _validate_batch(batch: TokenBatch) -> list[tuple[int, int]]:
    ids, target, pad, owner = batch.ids, batch.target_mask, batch.pad_mask, batch.owner
    if ids.ndim != 2 or ids.shape[0] == 0 or ids.shape[1] < 2:
        raise ValueError("ids must be a nonempty B x L tensor, L >= 2")
    if ids.dtype not in (torch.int32, torch.int64) or bool((ids < 0).any()):
        raise ValueError("ids must contain nonnegative integers")
    if target.shape != ids.shape or pad.shape != ids.shape or target.dtype != torch.bool or pad.dtype != torch.bool:
        raise ValueError("target_mask and pad_mask must be boolean B x L tensors")
    if owner.shape != (*ids.shape, 2) or owner.dtype not in (torch.int32, torch.int64):
        raise ValueError("owner must contain integer B x L x 2 metadata")
    if len({ids.device, target.device, pad.device, owner.device}) != 1:
        raise ValueError("all batch tensors must be on the same device")
    if bool((owner < -1).any()) or bool(((owner[..., 0] == -1) != (owner[..., 1] == -1)).any()):
        raise ValueError("owner must be an entity/tile pair or (-1, -1)")
    if bool((owner[pad] != -1).any()):
        raise ValueError("padded owners must be (-1, -1)")
    if bool((target & pad).any()) or bool(target[:, 0].any()):
        raise ValueError("target must exclude padding and the first token")
    spans = []
    for i in range(len(ids)):
        length = int((~pad[i]).sum())
        indices = target[i].nonzero(as_tuple=True)[0]
        if length < 2 or not len(indices):
            raise ValueError("every sequence requires a prefix and a nonempty edit target")
        start = int(indices[0])
        if bool(pad[i, :length].any()) or not bool(pad[i, length:].all()):
            raise ValueError("padding must be a contiguous right suffix")
        if start < 1 or not bool(target[i, start:length].all()) or bool(target[i, :start].any()):
            raise ValueError("edit target must be a contiguous suffix of the unpadded sequence")
        spans.append((start, length))
    return spans


def _positive(value: float, name: str, *, zero_ok: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0 or (not zero_ok and value == 0):
        raise ValueError(f"{name} must be {'nonnegative' if zero_ok else 'positive'}")
    return float(value)


def _validate_record(record: Mapping[str, Any], batch: CandidateBatch, row: int) -> float:
    if record.get("admissible") is not True:
        raise ValueError("candidate requires explicit upstream admissible=True")
    if record.get("energy_source") != "OpenMM" or record.get("energy_unit") != "kJ/mol":
        raise ValueError("candidate requires formal OpenMM energy with unit kJ/mol")
    value = record.get("energy_kj_mol")
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("energy_kj_mol must be finite")
    for name in ("candidate_id", "task_key", "action"):
        if not isinstance(record.get(name), str) or not record[name].strip():
            raise ValueError(f"candidate needs nonempty {name}")
    if record["action"] not in {"mutate", "protonate", "bind_partner"}:
        raise ValueError("energy preferences support only the three transition-model actions")
    for name in ("system_fingerprint", "microstate_fingerprint", "protocol_fingerprint"):
        v = record.get(name)
        if not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
            raise ValueError(f"{name} must be a lowercase SHA256 digest")
    for name, value_digest in candidate_digests(batch, row).items():
        if record.get(name) != value_digest:
            raise ValueError(f"candidate {name} does not match supplied tokens/owners")
    return float(value)


def _validate_models(model: torch.nn.Module, reference: torch.nn.Module) -> None:
    current = dict(model.named_parameters())
    frozen = dict(reference.named_parameters())
    if model is reference or current.keys() != frozen.keys() or not current:
        raise ValueError("reference must be an independent compatible transition model")
    if any(m.training for m in reference.modules()) or any(p.requires_grad for p in frozen.values()):
        raise ValueError("reference must be frozen and entirely in eval mode")
    if any(p.grad is not None for p in frozen.values()):
        raise ValueError("reference must not retain stale gradients")
    for name, p in current.items():
        q = frozen[name]
        if p.shape != q.shape or p.device != q.device or p.dtype != q.dtype:
            raise ValueError(f"reference parameter mismatch: {name}")
        if p.untyped_storage().data_ptr() == q.untyped_storage().data_ptr():
            raise ValueError(f"reference shares policy parameter storage: {name}")


def frozen_reference(model: torch.nn.Module) -> torch.nn.Module:
    """Clone once at the declared baseline checkpoint, outside optimizer steps."""
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    for parameter in reference.parameters():
        parameter.grad = None
    _validate_models(model, reference)
    return reference


@contextmanager
def _deterministic_policy(model: torch.nn.Module):
    # Eval disables transition-model dropout while retaining autograd for the current
    # policy. Restore individual modes rather than resetting mixed-mode modules.
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in modes:
            module.training = training


def _logp(model: torch.nn.Module, batch: CandidateBatch, chunk: int) -> tuple[torch.Tensor, torch.Tensor]:
    sums, counts = model(batch.ids, batch.target_mask, batch.pad_mask, owner=batch.owner,
                         reduction="none", chunk=chunk)
    expected = batch.target_mask.sum(1)
    if sums.shape != expected.shape or counts.shape != expected.shape or not torch.equal(counts, expected.to(counts)):
        raise ValueError("transition-model per-example NLL/count interface mismatch")
    if not bool(torch.isfinite(sums).all()) or bool((counts <= 0).any()):
        raise FloatingPointError("nonfinite candidate NLL or empty target")
    return -sums, counts


def energy_preference_loss(model: torch.nn.Module, reference: torch.nn.Module,
                           first: CandidateBatch, second: CandidateBatch, *,
                           beta: float = .1, min_gap_kj_mol: float = 1., chunk: int = 4096) -> PreferenceResult:
    """Reference-anchored logistic loss, preferring lower formal potential energy.

    Pairs are independent examples. Incomparable/invalid metadata raises before
    model evaluation. Sub-threshold gaps are explicitly excluded and counted;
    if every gap is excluded, raise ``NoComparableEnergyPairs``. This software
    threshold is not validated biological confidence. Unequal target lengths
    retain SUM logp consistently for both models and are reported, not hidden.
    """
    beta = _positive(beta, "beta")
    min_gap_kj_mol = _positive(min_gap_kj_mol, "min_gap_kj_mol")
    if type(chunk) is not int or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    spans_a, spans_b = _validate_batch(first), _validate_batch(second)
    n = len(spans_a)
    if len(spans_b) != n or len(first.records) != n or len(second.records) != n:
        raise ValueError("candidate batches and metadata must contain the same pair count")
    if first.ids.device != second.ids.device:
        raise ValueError("paired batches must share a device")
    _validate_models(model, reference)
    energies_a, energies_b = [], []
    for i, (a, b) in enumerate(zip(first.records, second.records)):
        energies_a.append(_validate_record(a, first, i))
        energies_b.append(_validate_record(b, second, i))
        for key in ("task_key", "action", "system_fingerprint", "microstate_fingerprint", "protocol_fingerprint"):
            if a[key] != b[key]:
                raise ValueError(f"incomparable candidates: {key} differs")
        if a["candidate_id"] == b["candidate_id"] or a["sequence_sha256"] == b["sequence_sha256"]:
            raise ValueError("preference pair must contain distinct candidate edits")
        start_a, _ = spans_a[i]
        start_b, _ = spans_b[i]
        if start_a != start_b or not torch.equal(first.ids[i, :start_a], second.ids[i, :start_b]):
            raise ValueError("paired candidates must have exactly the same before/action prefix")
        if not torch.equal(first.owner[i, :start_a], second.owner[i, :start_b]):
            raise ValueError("paired prefix owner metadata differs")
    gap = torch.tensor(energies_b, dtype=torch.float64) - torch.tensor(energies_a, dtype=torch.float64)
    if not bool(torch.isfinite(gap).all()):
        raise ValueError("energy differences exceed numeric range")
    usable = gap.abs() >= min_gap_kj_mol
    if not bool(usable.any()):
        raise NoComparableEnergyPairs(f"all {n} energy gaps are below {min_gap_kj_mol} kJ/mol")
    with _deterministic_policy(model):
        logp_a, counts_a = _logp(model, first, chunk)
        logp_b, counts_b = _logp(model, second, chunk)
    with torch.no_grad():
        ref_a, _ = _logp(reference, first, chunk)
        ref_b, _ = _logp(reference, second, chunk)
    orientation = gap.sign().to(device=logp_a.device, dtype=logp_a.dtype)
    advantage = orientation * ((logp_a - logp_b) - (ref_a - ref_b))
    chosen = usable.to(logp_a.device)
    loss = -F.logsigmoid(beta * advantage[chosen]).mean()
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("nonfinite energy preference loss")
    metrics = dict(n_pairs=n, n_used=int(usable.sum()), n_gap_excluded=int((~usable).sum()),
                   beta=beta, min_gap_kj_mol=min_gap_kj_mol,
                   energy_unit="kJ/mol", energy_source="OpenMM",
                   probability_definition="full_vocabulary_teacher_forced_sum_logp",
                   target_token_counts_first=counts_a.detach().cpu().tolist(),
                   target_token_counts_second=counts_b.detach().cpu().tolist(),
                   mean_abs_energy_gap_kj_mol=float(gap[usable].abs().mean()),
                   mean_reference_anchored_advantage=float(advantage[chosen].detach().mean()),
                   preference_loss=float(loss.detach()),
                   score_scope="same-action same-system fixed-microstate potential energy; not experimental ddG")
    return PreferenceResult(loss, metrics)


def task13_energy_loss(model: torch.nn.Module, supervised: TokenBatch, aux_mask: torch.Tensor, *,
                       reference: torch.nn.Module | None = None,
                       first: CandidateBatch | None = None, second: CandidateBatch | None = None,
                       energy_weight: float = .1, beta: float = .1,
                       min_gap_kj_mol: float = 1., chunk: int = 4096) -> Task13EnergyResult:
    """Transition-model A0 CE + 0.1 before-state LM + weighted offline energy preference.

    This callable supplies a differentiable scalar for ``loss.backward()``.
    It does not launch training, select checkpoints, reconstruct candidates, or
    implement distributed scheduling. At weight zero it takes only the original
    A0 loss path; the unused translation head is neither optimized nor removed.
    A distributed caller must handle that unused head explicitly.
    """
    energy_weight = _positive(energy_weight, "energy_weight", zero_ok=True)
    _validate_batch(supervised)
    if aux_mask.shape != supervised.ids.shape or aux_mask.dtype != torch.bool or aux_mask.device != supervised.ids.device:
        raise ValueError("aux_mask must be a boolean tensor matching supervised ids")
    if bool((aux_mask & (supervised.target_mask | supervised.pad_mask)).any()) or bool(aux_mask[:, 0].any()):
        raise ValueError("before-state LM mask must exclude target, padding and first token")
    if energy_weight > 0 and (reference is None or first is None or second is None):
        raise ValueError("nonzero energy weight requires reference and both audited candidate batches")
    preference = None
    if energy_weight > 0:
        preference = energy_preference_loss(model, reference, first, second,
                                            beta=beta, min_gap_kj_mol=min_gap_kj_mol, chunk=chunk)
    original = model(supervised.ids, supervised.target_mask, supervised.pad_mask, owner=supervised.owner,
                     aux_mask=aux_mask, aux_weight=.1, translation_weight=0., chunk=chunk)
    if original.ndim != 0 or not bool(torch.isfinite(original)):
        raise FloatingPointError("invalid original transition-model loss")
    total = original if preference is None else original + energy_weight * preference.loss
    metrics = dict(energy_enabled=preference is not None, energy_weight=energy_weight,
                   supervised_loss=float(original.detach()), total_loss=float(total.detach()),
                   objective="transition-model A0 target CE + 0.1 before LM + energy_weight * offline OpenMM preference")
    if preference is not None:
        metrics["preference"] = preference.metrics
    return Task13EnergyResult(total, original, None if preference is None else preference.loss, metrics)
