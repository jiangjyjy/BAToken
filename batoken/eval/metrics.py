"""Metrics of Sec. 4.4."""

from __future__ import annotations

from collections import Counter

import numpy as np

from ..geometry.se3 import kabsch, rmsd


def all_atom_rmsd(pred: np.ndarray, target: np.ndarray, superpose: bool = False) -> float:
    return rmsd(pred, target, superpose=superpose)


def tm_score(pred_ca: np.ndarray, target_ca: np.ndarray) -> float:
    """TM-score on matched C-alpha atoms after optimal superposition (no alignment search)."""
    L = len(target_ca)
    d0 = max(1.24 * np.cbrt(max(L - 15, 1)) - 1.8, 0.5)
    x = kabsch(pred_ca, target_ca).apply(pred_ca)
    d = np.linalg.norm(x - target_ca, axis=1)
    return float(np.mean(1.0 / (1.0 + (d / d0) ** 2)))


def interface_rmsd(pred: np.ndarray, target: np.ndarray, entity: np.ndarray, cutoff: float = 10.0) -> float:
    """RMSD over atoms within ``cutoff`` of another entity in the target, after superposition."""
    from scipy.spatial import cKDTree
    tree = cKDTree(target)
    mask = np.zeros(len(target), dtype=bool)
    for i, nbrs in enumerate(tree.query_ball_point(target, cutoff)):
        mask[i] = any(entity[j] != entity[i] for j in nbrs)
    return rmsd(pred[mask], target[mask], superpose=True) if mask.any() else float("nan")


def bits_per_atom(n_bits: float, n_atoms: int) -> float:
    return n_bits / max(n_atoms, 1)


def tokens_per_tile(n_tokens: int, n_tiles: int) -> float:
    return n_tokens / max(n_tiles, 1)


def bound_gap(bound: float, realized: float) -> float:
    return bound - realized


def usage_entropy(token_ids, vocab_size: int) -> float:
    """Entropy of token usage normalised by log(vocab size): 1 means perfectly even occupancy."""
    counts = np.array(list(Counter(token_ids).values()), dtype=float)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum() / np.log(vocab_size))


def dead_token_fraction(token_ids, vocab_size: int) -> float:
    return 1.0 - len(set(token_ids)) / vocab_size


def synonym_rate(geometries: list[np.ndarray], threshold: float = 0.1) -> float:
    """Fraction of distinct-token pairs whose decoded local geometries agree within ``threshold`` A RMSD.

    ``geometries[i]`` is the local geometry token i decodes to (same atom count
    within a comparison group); following Liu et al. (2025).
    """
    n, hits, total = len(geometries), 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            if geometries[i].shape != geometries[j].shape:
                continue
            total += 1
            hits += rmsd(geometries[i], geometries[j], superpose=True) <= threshold
    return hits / total if total else 0.0


def steps_stable(valid_per_step: list[bool]) -> int:
    """Number of rollout steps before the first invalid state."""
    for i, ok in enumerate(valid_per_step):
        if not ok:
            return i
    return len(valid_per_step)
