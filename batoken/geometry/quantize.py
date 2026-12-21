"""Progressive quantizers for frames and torsions (Sec. 3.3).

Every code is a base index followed by k residual indices; each residual level
halves the cell, so the decoder knows the worst-case error after k levels
without consulting the data:

* translation: cubic lattice of spacing delta_0, error <= delta_k * sqrt(3)/2,
  delta_k = delta_0 2^-k;
* rotation: an octree over rotation vectors in [-pi, pi]^3. The exponential map
  is 1-Lipschitz, so the geodesic error is bounded by the rotation-vector
  error, theta_k = theta_0 2^-k with theta_0 the base cell covering radius;
* torsion: a circular grid of n bins with binary residuals,
  error <= (pi / n) 2^-k.

The rotation base partition is a cube grid over rotation vectors. It has the
covering guarantee the certificate needs but is not Haar-uniform; a
Yershova / HEALPix grid can replace it behind the same interface.
"""

from __future__ import annotations

import numpy as np

from .so3 import matrix_to_rotvec, rotvec_to_matrix


class OutOfRangeError(ValueError):
    """The value lies outside the region the code covers."""


class ProgressiveCubeCode:
    """Octree code on the cube [-h, h]^3: n_base^3 base cells, 8 subcells per level."""

    n_residual_tokens = 8

    def __init__(self, half_extent: float, n_base: int):
        self.half_extent = float(half_extent)
        self.n_base = int(n_base)

    @property
    def n_base_tokens(self) -> int:
        return self.n_base ** 3

    @property
    def base_side(self) -> float:
        return 2.0 * self.half_extent / self.n_base

    def side(self, k: int) -> float:
        return self.base_side * 2.0 ** -k

    def covering_radius(self, k: int) -> float:
        return self.side(k) * np.sqrt(3.0) / 2.0

    def contains(self, v: np.ndarray) -> bool:
        return bool(np.all(np.abs(v) <= self.half_extent))

    def encode(self, v: np.ndarray, k: int) -> tuple[int, list[int]]:
        v = np.asarray(v, dtype=float)
        if not self.contains(v):
            raise OutOfRangeError(f"{v} outside cube of half extent {self.half_extent}")
        u = (v + self.half_extent) / self.base_side
        cell = np.clip(np.floor(u).astype(int), 0, self.n_base - 1)
        frac = u - cell
        n = self.n_base
        base = int((cell[0] * n + cell[1]) * n + cell[2])
        residuals = []
        for _ in range(k):
            bits = (frac >= 0.5).astype(int)
            residuals.append(int(bits[0] * 4 + bits[1] * 2 + bits[2]))
            frac = frac * 2.0 - bits
        return base, residuals

    def decode(self, base: int, residuals: list[int]) -> np.ndarray:
        n = self.n_base
        pos = np.array([base // (n * n), (base // n) % n, base % n], dtype=float)
        scale = 1.0
        for r in residuals:
            scale *= 0.5
            pos += scale * np.array([(r >> 2) & 1, (r >> 1) & 1, r & 1], dtype=float)
        return (pos + scale / 2.0) * self.base_side - self.half_extent


class ProgressiveTranslationCode:
    """Cubic lattice with spacing delta_0 = 2h / n_base and binary refinement."""

    def __init__(self, half_extent: float, n_base: int):
        self.cube = ProgressiveCubeCode(half_extent, n_base)

    @property
    def n_base_tokens(self) -> int:
        return self.cube.n_base_tokens

    def delta(self, k: int) -> float:
        return self.cube.side(k)

    def error_bound(self, k: int) -> float:
        return self.cube.covering_radius(k)

    def contains(self, t: np.ndarray) -> bool:
        return self.cube.contains(t)

    def encode(self, t: np.ndarray, k: int) -> tuple[int, list[int]]:
        return self.cube.encode(t, k)

    def decode(self, base: int, residuals: list[int]) -> np.ndarray:
        return self.cube.decode(base, residuals)


class ProgressiveRotationCode:
    """Octree over rotation vectors; geodesic error <= theta_k."""

    def __init__(self, n_base: int):
        self.cube = ProgressiveCubeCode(np.pi, n_base)

    @property
    def n_base_tokens(self) -> int:
        return self.cube.n_base_tokens

    def theta(self, k: int) -> float:
        return self.cube.covering_radius(k)

    def encode(self, R: np.ndarray, k: int) -> tuple[int, list[int]]:
        return self.cube.encode(matrix_to_rotvec(R), k)

    def decode(self, base: int, residuals: list[int]) -> np.ndarray:
        return rotvec_to_matrix(self.cube.decode(base, residuals))


class ProgressiveTorsionCode:
    """n_base bins on the circle, then binary residuals."""

    n_residual_tokens = 2

    def __init__(self, n_base: int):
        self.n_base = int(n_base)

    def half_width(self, k: int) -> float:
        return np.pi / self.n_base * 2.0 ** -k

    def encode(self, angle: float, k: int) -> tuple[int, list[int]]:
        u = ((angle + np.pi) % (2.0 * np.pi)) / (2.0 * np.pi / self.n_base)
        cell = min(int(np.floor(u)), self.n_base - 1)
        frac = u - cell
        residuals = []
        for _ in range(k):
            bit = int(frac >= 0.5)
            residuals.append(bit)
            frac = frac * 2.0 - bit
        return cell, residuals

    def decode(self, base: int, residuals: list[int]) -> float:
        pos, scale = float(base), 1.0
        for r in residuals:
            scale *= 0.5
            pos += scale * r
        return (pos + scale / 2.0) * (2.0 * np.pi / self.n_base) - np.pi


def circular_difference(a: float | np.ndarray, b: float | np.ndarray):
    return (np.asarray(a) - np.asarray(b) + np.pi) % (2.0 * np.pi) - np.pi
