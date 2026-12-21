"""Validity checks on decoded structures.

``structural_validity`` verifies Proposition 3.2 (intra-tile bond lengths and
angles equal the dictionary values; decoded bonds are a subset of G). It holds
by construction and is checked anyway. Steric clashes between distant tiles
are not covered by the proposition (Sec. B), so ``clash_report`` measures them
separately. ``posebusters_report`` runs the PoseBusters suite when installed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .code.codec import Decoded
from .tiles.dictionary import TileDictionary

COVALENT_RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "P": 1.07, "F": 0.57,
                  "Cl": 1.02, "Br": 1.20, "I": 1.39, "Se": 1.20, "B": 0.84, "Si": 1.11}
VDW_RADII = {"H": 1.10, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "F": 1.47,
             "Cl": 1.75, "Br": 1.85, "I": 1.98, "Se": 1.90, "B": 1.92, "Si": 2.10}


@dataclass
class ValidityReport:
    max_bond_deviation: float      # A, over intra-tile bonds
    max_angle_deviation: float     # rad, over intra-tile bond angles
    tolerance: float

    @property
    def valid(self) -> bool:
        return self.max_bond_deviation <= self.tolerance and self.max_angle_deviation <= self.tolerance


def structural_validity(decoded: Decoded, dictionary: TileDictionary, tolerance: float = 1e-6) -> ValidityReport:
    db = da = 0.0
    for t, F, sl in zip(decoded.tile_templates, decoded.tile_frames, decoded.tile_slices):
        b, a = dictionary[t].check_internal(F.apply_inverse(decoded.coords[sl]))
        db, da = max(db, b), max(da, a)
    return ValidityReport(db, da, tolerance)


@dataclass
class ClashReport:
    n_clashes: int
    n_extra_bonds: int             # non-bonded pairs at covalent distance: bonds absent from G
    min_ratio: float               # smallest distance / (sum of vdW radii) over non-bonded pairs

    @property
    def clash_free(self) -> bool:
        return self.n_clashes == 0


def decoded_bond_graph(decoded: Decoded, dictionary: TileDictionary,
                       inter_bonds: list[tuple[int, int]] = ()) -> set[tuple[int, int]]:
    """Bonds of G in decoded atom indices: template bonds plus the given inter-tile bonds."""
    bonds = set()
    for t, sl in zip(decoded.tile_templates, decoded.tile_slices):
        bonds |= {(sl.start + i, sl.start + j) for i, j in dictionary[t].bonds}
    return bonds | {tuple(sorted(b)) for b in inter_bonds}


def clash_report(coords: np.ndarray, elements: list[str], bonds: set[tuple[int, int]],
                 overlap: float = 0.75, covalent_slack: float = 0.4) -> ClashReport:
    """Clash: non-bonded pair (beyond 1-3) closer than ``overlap`` x sum of vdW radii."""
    n = len(coords)
    adj = [set() for _ in range(n)]
    for i, j in bonds:
        adj[i].add(j)
        adj[j].add(i)
    vdw = np.array([VDW_RADII.get(e, 1.8) for e in elements])
    cov = np.array([COVALENT_RADII.get(e, 0.8) for e in elements])
    clashes = extra = 0
    min_ratio = np.inf
    for i, j in cKDTree(coords).query_pairs(2.0 * vdw.max() * overlap):
        if j in adj[i] or adj[i] & adj[j]:
            continue
        d = np.linalg.norm(coords[i] - coords[j])
        ratio = d / (vdw[i] + vdw[j])
        min_ratio = min(min_ratio, ratio)
        clashes += ratio < overlap
        extra += d < cov[i] + cov[j] + covalent_slack
    return ClashReport(int(clashes), int(extra), float(min_ratio))


def posebusters_report(pred_sdf: str, protein_pdb: str | None = None):  # pragma: no cover
    try:
        from posebusters import PoseBusters
    except ImportError as e:
        raise ImportError("`pip install posebusters` for the physical validity suite") from e
    config = "dock" if protein_pdb else "mol"
    return PoseBusters(config=config).bust(mol_pred=pred_sdf, mol_cond=protein_pdb)
