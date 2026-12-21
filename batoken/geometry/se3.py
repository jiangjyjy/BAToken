"""Rigid frames, relative transforms (Eq. 1) and internal-coordinate geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Frame:
    """A rigid transform T = (R, t) in SE(3) acting as x -> R x + t."""

    R: np.ndarray
    t: np.ndarray

    @staticmethod
    def identity() -> "Frame":
        return Frame(np.eye(3), np.zeros(3))

    def compose(self, other: "Frame") -> "Frame":
        return Frame(self.R @ other.R, self.R @ other.t + self.t)

    def inverse(self) -> "Frame":
        Rt = self.R.T
        return Frame(Rt, -Rt @ self.t)

    def apply(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=float) @ self.R.T + self.t

    def apply_inverse(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=float) - self.t) @ self.R


def relative_transform(Ti: Frame, Tj: Frame) -> Frame:
    """T_ij = T_i^{-1} T_j (Eq. 1), invariant to any global rigid motion."""
    return Ti.inverse().compose(Tj)


def frame_from_three_atoms(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Frame:
    """Local frame of a tile from three of its own atoms (Sec. 3.2).

    Origin at b, x axis along b->c, a in the xy plane with positive y.
    """
    e1 = c - b
    e1 = e1 / np.linalg.norm(e1)
    u = a - b
    e2 = u - (u @ e1) * e1
    e2 = e2 / np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    return Frame(np.stack([e1, e2, e3], axis=1), np.array(b, dtype=float))


def bond_angle(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    u, v = p0 - p1, p2 - p1
    c = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """IUPAC dihedral angle p0-p1-p2-p3 in (-pi, pi]."""
    b0 = p0 - p1
    b1 = p2 - p1
    b1 = b1 / np.linalg.norm(b1)
    b2 = p3 - p2
    v = b0 - (b0 @ b1) * b1
    w = b2 - (b2 @ b1) * b1
    return float(np.arctan2(np.cross(b1, v) @ w, v @ w))


def place_atom(a: np.ndarray, b: np.ndarray, c: np.ndarray,
               bond: float, angle: float, torsion: float) -> np.ndarray:
    """NeRF: place d with |cd| = bond, angle(b, c, d) = angle, dihedral(a, b, c, d) = torsion."""
    bc = c - b
    bc = bc / np.linalg.norm(bc)
    n = np.cross(b - a, bc)
    n = n / np.linalg.norm(n)
    m = np.stack([bc, np.cross(n, bc), n], axis=1)
    d2 = np.array([-bond * np.cos(angle),
                   bond * np.sin(angle) * np.cos(torsion),
                   bond * np.sin(angle) * np.sin(torsion)])
    return c + m @ d2


def kabsch(P: np.ndarray, Q: np.ndarray) -> Frame:
    """Rigid transform minimising ||T(P) - Q||."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return Frame(R, qc - R @ pc)


def rmsd(P: np.ndarray, Q: np.ndarray, superpose: bool = False) -> float:
    if superpose:
        P = kabsch(P, Q).apply(P)
    return float(np.sqrt(np.mean(np.sum((P - Q) ** 2, axis=-1))))
