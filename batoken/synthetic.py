"""Synthetic peptides built from dictionary templates, for tests and smoke runs."""

from __future__ import annotations

import numpy as np

from .geometry.se3 import Frame, frame_from_three_atoms, place_atom
from .structure import Structure
from .tiles.dictionary import TileDictionary

C_N, CA_C_N, C_N_CA = 1.329, np.radians(116.2), np.radians(121.7)


def build_peptide(dictionary: TileDictionary, sequence: list[str], phi=None, psi=None, omega=None,
                  rng: np.random.Generator | None = None, chain: str = "A", noise: float = 0.0) -> Structure:
    """Place residues with standard peptide geometry and the given (or random) backbone torsions."""
    rng = rng or np.random.default_rng(0)
    n = len(sequence)
    phi = np.radians(rng.uniform(-160, -50, n)) if phi is None else np.asarray(phi)
    psi = np.radians(rng.uniform(-60, 160, n)) if psi is None else np.asarray(psi)
    omega = np.full(n, np.pi) if omega is None else np.asarray(omega)
    coords, elements, names, resn, resi = [], [], [], [], []
    prev = None
    for r, aa in enumerate(sequence):
        t = dictionary[dictionary.lookup(aa, "residue", dictionary[dictionary.index(aa)].atom_names)]
        local = t.build(np.concatenate([[psi[r] + np.pi], rng.uniform(-np.pi, np.pi, t.n_torsions - 1)]))
        iN, iCA, iC = t.frame_atoms
        if prev is None:
            F = Frame.identity()
        else:
            pN, pCA, pC = prev
            N = place_atom(pN, pCA, pC, C_N, CA_C_N, psi[r - 1])
            CA = place_atom(pCA, pC, N, np.linalg.norm(local[iCA] - local[iN]), C_N_CA, omega[r])
            C = place_atom(pC, N, CA, np.linalg.norm(local[iC] - local[iCA]),
                           _angle(local[iN], local[iCA], local[iC]), phi[r])
            F = frame_from_three_atoms(N, CA, C)
        x = F.apply(local)
        prev = (x[iN], x[iCA], x[iC])
        coords.append(x)
        elements += t.elements
        names += t.atom_names
        resn += [aa] * t.n_atoms
        resi += [r + 1] * t.n_atoms
    xyz = np.concatenate(coords)
    if noise:
        xyz = xyz + rng.normal(scale=noise, size=xyz.shape)
    return Structure(xyz, elements, names, resn, resi, [chain] * len(xyz))


def _angle(a, b, c) -> float:
    u, v = a - b, c - b
    return float(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))


def random_rigid_motion(s: Structure, rng: np.random.Generator) -> Structure:
    from .geometry.so3 import random_rotation
    R, t = random_rotation(rng), rng.normal(scale=20.0, size=3)
    out = s.subset(np.arange(s.n_atoms))
    out.coords = s.coords @ R.T + t
    return out
