"""Paired bootstrap over structures (10,000 resamples) and seed aggregation."""

from __future__ import annotations

import numpy as np


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_resamples: int = 10_000, seed: int = 0,
                     lower_is_better: bool = True) -> dict:
    """Bootstrap the mean difference a - b over paired per-structure scores.

    Returns the observed difference, a 95% interval, and the one-sided p-value
    that ``a`` is not better than ``b``.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_resamples, len(d)))
    means = d[idx].mean(axis=1)
    worse = (means >= 0).mean() if lower_is_better else (means <= 0).mean()
    return {"diff": float(d.mean()), "ci95": (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))),
            "p": float(worse)}


def aggregate_seeds(values_per_seed: list[float]) -> tuple[float, float]:
    v = np.asarray(values_per_seed, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
