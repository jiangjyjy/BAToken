"""A small offline residue set built from Engh & Huber (1991) internal coordinates.

These templates exist so the codec runs and is tested without network access.
The production dictionary is built from the ideal coordinates of the Chemical
Component Dictionary (``batoken.tiles.ccd`` / ``scripts/build_dictionary.py``).
"""

from __future__ import annotations

import numpy as np

from ..geometry.se3 import place_atom
from .template import TileTemplate
from .torsions import CARBONYL_TORSION, CHI_ANGLES, RESIDUE_FRAME

# (atom, element, (bond_ref, angle_ref, dihedral_ref), bond A, angle deg, dihedral deg)
_ZMAT_SIDECHAIN = {
    "GLY": [],
    "ALA": [("CB", "C", ("CA", "N", "C"), 1.521, 110.4, -122.6)],
    "SER": [("CB", "C", ("CA", "N", "C"), 1.530, 110.5, -122.6),
            ("OG", "O", ("CB", "CA", "N"), 1.417, 111.1, -60.0)],
    "CYS": [("CB", "C", ("CA", "N", "C"), 1.530, 110.5, -122.6),
            ("SG", "S", ("CB", "CA", "N"), 1.808, 114.0, -60.0)],
    "ASP": [("CB", "C", ("CA", "N", "C"), 1.530, 110.5, -122.6),
            ("CG", "C", ("CB", "CA", "N"), 1.516, 112.6, -60.0),
            ("OD1", "O", ("CG", "CB", "CA"), 1.249, 118.4, 0.0),
            ("OD2", "O", ("CG", "CB", "CA"), 1.249, 118.4, 180.0)],
    "PHE": [("CB", "C", ("CA", "N", "C"), 1.530, 110.5, -122.6),
            ("CG", "C", ("CB", "CA", "N"), 1.502, 113.8, -60.0),
            ("CD1", "C", ("CG", "CB", "CA"), 1.390, 120.0, 90.0),
            ("CD2", "C", ("CG", "CB", "CA"), 1.390, 120.0, -90.0),
            ("CE1", "C", ("CD1", "CG", "CB"), 1.390, 120.0, 180.0),
            ("CE2", "C", ("CD2", "CG", "CB"), 1.390, 120.0, 180.0),
            ("CZ", "C", ("CE1", "CD1", "CG"), 1.390, 120.0, 0.0)],
    "PRO": [("CB", "C", ("CA", "N", "C"), 1.530, 103.0, -120.0),
            ("CG", "C", ("CB", "CA", "N"), 1.495, 104.5, 30.0),
            ("CD", "C", ("CG", "CB", "CA"), 1.507, 106.1, -35.0)],
}

_BONDS_SIDECHAIN = {
    "GLY": [], "ALA": [("CA", "CB")],
    "SER": [("CA", "CB"), ("CB", "OG")],
    "CYS": [("CA", "CB"), ("CB", "SG")],
    "ASP": [("CA", "CB"), ("CB", "CG"), ("CG", "OD1"), ("CG", "OD2")],
    "PHE": [("CA", "CB"), ("CB", "CG"), ("CG", "CD1"), ("CG", "CD2"), ("CD1", "CE1"),
            ("CD2", "CE2"), ("CE1", "CZ"), ("CE2", "CZ")],
    "PRO": [("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "N")],
}

N_CA, CA_C, C_O = 1.458, 1.525, 1.231
N_CA_C, CA_C_O = 111.2, 120.8


def _build(entries, start: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    pos = dict(start)
    for name, _, (b, a, d), bond, angle, dih in entries:
        pos[name] = place_atom(pos[d], pos[a], pos[b], bond, np.radians(angle), np.radians(dih))
    return pos


def residue_template(resname: str) -> TileTemplate:
    t = np.radians(N_CA_C)
    pos = {"CA": np.zeros(3), "C": np.array([CA_C, 0.0, 0.0]),
           "N": np.array([N_CA * np.cos(t), N_CA * np.sin(t), 0.0])}
    pos = _build([("O", "O", ("C", "CA", "N"), C_O, CA_C_O, 180.0)], pos)
    pos = _build(_ZMAT_SIDECHAIN[resname], pos)
    names = ["N", "CA", "C", "O"] + [e[0] for e in _ZMAT_SIDECHAIN[resname]]
    elements = ["N", "C", "C", "O"] + [e[1] for e in _ZMAT_SIDECHAIN[resname]]
    bonds = [("N", "CA"), ("CA", "C"), ("C", "O")] + _BONDS_SIDECHAIN[resname]
    torsions = [CARBONYL_TORSION] + [(f"chi{i + 1}", chi) for i, chi in enumerate(CHI_ANGLES[resname])]
    return TileTemplate.create(resname, resname, "residue", names, elements,
                               np.stack([pos[n] for n in names]), bonds, RESIDUE_FRAME, torsions)


BUILTIN_RESIDUES = tuple(_ZMAT_SIDECHAIN)


def builtin_templates() -> list[TileTemplate]:
    return [residue_template(r) for r in BUILTIN_RESIDUES]
