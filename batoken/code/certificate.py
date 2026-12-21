"""Reconstruction certificates (Theorem 3.3, corrected; see docs/theorem_3_3_revision.md).

Three bounds are computed.

``paper_bound`` is Eq. (2) as stated: eps_k = d (delta_k sqrt(3)/2 + rho theta_k).
It omits the intra-tile residual and under-counts rotation lever arms, and is
reported only for comparison.

``closed_form_bound`` is the corrected Eq. (2'):

    RMSD <= r_rms + d 2^-k [ delta_0 sqrt(3)/2 + theta_0 Lambda ],
    Lambda = min(rho + L (d-1)/2, D),

i.e. Eq. (2) with the tile radius rho replaced by the true rotation lever arm
Lambda, plus the intra-tile residual r_rms. L is the longest translation on a
decoding path and D bounds the distance between any atom and any frame origin.
It follows from the per-atom bound below: the lever arm of edge m is at most
rho plus the lengths of the d - m edges below it, and at most D; summing over
the path and applying Minkowski's inequality to the RMS gives Eq. (2').

``atom_bounds`` is the bound the codec actually certifies with. Telescoping the
composition of quantized transforms along the decoding path of atom a gives

    |x^_a - x_a| <= r_a + sum_{e on path(a)} (tau_e(k) + theta_k * |x~_a - o_c(e)|),

where o_c(e) is the origin of the child frame of edge e, x~_a is the decoded
(template) atom placed by the exact frames, r_a = |x~_a - x_a| is the intra
tile residual (template idealisation + torsion quantization), and
tau_e(k) = delta_k sqrt(3)/2 for the translation code that edge uses. The
lever arm of a rotation error is the distance to the child frame of that edge,
which equals rho only for the last edge on the path, so Eq. (2) is exact for a
depth-one tree and is otherwise not an upper bound in general. Both are reported
so that the tightness of each is visible (Sec. 4.3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def paper_bound(depth: int, rho: float, k: int, delta0: float, theta0: float) -> float:
    return depth * (delta0 * 2.0 ** -k * np.sqrt(3.0) / 2.0 + rho * theta0 * 2.0 ** -k)


def lever_arm(depth: int, rho: float, max_edge: float, diameter: float = np.inf) -> float:
    """Lambda = min(rho + L (d-1)/2, D): mean bound on the rotation lever arm along a path of d edges."""
    return min(rho + max_edge * max(depth - 1, 0) / 2.0, diameter)


def closed_form_bound(depth: int, rho: float, max_edge: float, residual_rms: float, k: int,
                      delta0: float, theta0: float, diameter: float = np.inf) -> float:
    """Corrected Eq. (2'): an RMSD bound from a few scalars of the structure (see module docstring)."""
    lam = lever_arm(depth, rho, max_edge, diameter)
    return residual_rms + depth * 2.0 ** -k * (delta0 * np.sqrt(3.0) / 2.0 + theta0 * lam)


def closed_form_levels(depth: int, rho: float, max_edge: float, residual_rms: float, epsilon: float,
                       delta0: float, theta0: float, diameter: float = np.inf) -> int | None:
    """Smallest k with closed_form_bound <= epsilon; None when epsilon <= r_rms (no k suffices)."""
    if epsilon <= residual_rms:
        return None
    slope = closed_form_bound(depth, rho, max_edge, 0.0, 0, delta0, theta0, diameter)
    return max(0, int(np.ceil(np.log2(slope / (epsilon - residual_rms)))))


def paper_levels(depth: int, rho: float, epsilon: float, delta0: float, theta0: float) -> int:
    """k = ceil(log2(d (delta0 sqrt(3)/2 + rho theta0) / eps)), as in Theorem 3.3."""
    return max(0, int(np.ceil(np.log2(depth * (delta0 * np.sqrt(3.0) / 2.0 + rho * theta0) / epsilon))))


@dataclass
class AtomBoundTerms:
    """Per-atom pieces: bound_a(k) = residual_a + 2^-k * slope_a."""

    residual: np.ndarray           # r_a
    slope: np.ndarray              # sum_e (tau_e(0) + theta0 * lever_{a,e})

    def bounds(self, k: int) -> np.ndarray:
        return self.residual + 2.0 ** -k * self.slope

    def rms(self, k: int) -> float:
        b = self.bounds(k)
        return float(np.sqrt(np.mean(b ** 2))) if len(b) else 0.0

    def max(self, k: int) -> float:
        b = self.bounds(k)
        return float(b.max()) if len(b) else 0.0

    def choose_levels(self, epsilon: float, max_levels: int) -> int | None:
        """Smallest k whose RMSD bound meets epsilon, or None if the residual alone exceeds it."""
        for k in range(max_levels + 1):
            if self.rms(k) <= epsilon:
                return k
        return None


@dataclass
class Certificate:
    epsilon: float | None          # requested tolerance
    k: int                         # frame residual levels
    k_torsion: int                 # torsion residual levels
    rmsd_bound: float              # certified RMSD bound (rigorous)
    max_atom_bound: float          # certified per-atom bound (rigorous)
    residual_rms: float            # intra-tile part of the bound
    paper_bound: float             # Eq. (2) with the realized d and rho, for comparison
    closed_form_bound: float       # corrected Eq. (2'), rigorous but looser than rmsd_bound
    max_edge: float                # L: longest translation on a decoding path
    diameter: float                # D: bound on any atom-to-frame-origin distance
    depth: int                     # longest decoding path, in transforms
    rho: float                     # largest decoded tile radius
    n_tokens: int
    n_tiles: int
    n_atoms: int

    @property
    def met(self) -> bool:
        return self.epsilon is None or self.rmsd_bound <= self.epsilon + 1e-12
