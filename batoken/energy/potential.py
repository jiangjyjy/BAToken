"""Auditable *intramolecular* MMFF and separate geometric clash penalties.

This module is not a binding-energy or free-energy model. The receptor and
retained context contribute only a dimensionless soft overlap diagnostic; no
attractive, solvent, receptor electrostatic, or receptor-strain terms exist.
Hydrogens are inferred by RDKit from the fixed graph/charges and placed with
AddHs. Neither hydrogens nor heavy atoms are minimized. All energies compare
the same graph and hydrogen protocol with its supplied ideal conformer.
"""
from __future__ import annotations

import copy
import itertools
import json
from dataclasses import asdict, dataclass
from numbers import Real
from typing import Any, Mapping

import numpy as np
from scipy.spatial import cKDTree

from .geometry import UnsupportedChemistryError, molecule_from_chem, validate_chemistry


@dataclass(frozen=True)
class EnergyConfig:
    """Diagnostic tolerances, not calibrated biological decision boundaries."""

    mmff_variant: str = "MMFF94s"
    bond_tolerance_A: float = 0.25
    angle_tolerance_deg: float = 20.0
    internal_clash_cutoff_A: float = 0.8
    repulsion_cutoff_A: float = 1.5
    soft_repulsion_cutoff_A: float = 2.5
    stereo_volume_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        if self.mmff_variant not in ("MMFF94", "MMFF94s"):
            raise ValueError("mmff_variant must be MMFF94 or MMFF94s; no fallback")
        for name in ("bond_tolerance_A", "angle_tolerance_deg", "internal_clash_cutoff_A",
                     "repulsion_cutoff_A", "soft_repulsion_cutoff_A", "stereo_volume_tolerance"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
            # JSON output must not depend on a caller's numpy scalar types.
            object.__setattr__(self, name, float(value))
        if self.angle_tolerance_deg > 180 or self.stereo_volume_tolerance >= 1:
            raise ValueError("angle/stereo tolerance is outside its domain")
        if self.soft_repulsion_cutoff_A < self.repulsion_cutoff_A:
            raise ValueError("soft_repulsion_cutoff_A must be at least repulsion_cutoff_A")


def _xyz(value: Any, name: str, *, empty: bool = False) -> np.ndarray:
    try:
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain numeric coordinates") from exc
    if empty and a.shape == (0,):
        a = a.reshape(0, 3)
    if a.ndim != 2 or a.shape[1] != 3 or (not empty and len(a) == 0):
        raise ValueError(f"{name} must be an {'optionally empty' if empty else 'nonempty'} (N, 3) array")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains nonfinite coordinates")
    return a


def _soft_repulsion(xyz: np.ndarray, other: np.ndarray, cutoff: float,
                    soft_cutoff: float) -> dict[str, Any]:
    """Hard severe-overlap count and longer-range heuristic soft penalty.

    Cutoffs are fixed across atom types; this is not a van der Waals potential.
    """
    if not len(other):
        return {"count": 0, "sum": 0.0, "unit": "dimensionless", "cutoff_A": cutoff,
                "soft_cutoff_A": soft_cutoff}
    tree = cKDTree(other)
    count, total = 0, 0.0
    # Query a cutoff cube first; exact Euclidean filtering below gives the
    # stated spherical penalty without overflow for distant finite coordinates.
    for p, ids in zip(xyz, tree.query_ball_point(xyz, soft_cutoff, p=np.inf)):
        if ids:
            distances = np.linalg.norm(other[ids] - p, axis=1)
            count += int(np.count_nonzero(distances < cutoff))
            distances = distances[distances < soft_cutoff]
            total += float(np.square(1.0 - distances / soft_cutoff).sum())
    return {"count": count, "sum": total, "unit": "dimensionless", "cutoff_A": cutoff,
            "soft_cutoff_A": soft_cutoff}


def _angles(xyz: np.ndarray, triples: list[tuple[int, int, int]]) -> np.ndarray:
    values = []
    for i, j, k in triples:
        u, v = xyz[i] - xyz[j], xyz[k] - xyz[j]
        denom = float(np.linalg.norm(u) * np.linalg.norm(v))
        if denom <= 1e-12:
            values.append(np.nan)
        else:
            values.append(np.degrees(np.arccos(np.clip(np.dot(u, v) / denom, -1., 1.))))
    return np.asarray(values)


def _tetra(xyz: np.ndarray, center: int, neighbors: list[int]) -> float:
    v = xyz[neighbors] - xyz[center] if len(neighbors) == 3 else xyz[neighbors[:3]] - xyz[neighbors[3]]
    denom = float(np.prod(np.linalg.norm(v, axis=1)))
    return float(np.linalg.det(v) / denom) if denom > 1e-12 else 0.0


def _double(xyz: np.ndarray, i: int, j: int, left: int, right: int) -> float:
    axis = xyz[j] - xyz[i]
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-12:
        return 0.0
    axis /= norm
    u, v = xyz[left] - xyz[i], xyz[right] - xyz[j]
    u -= axis * np.dot(u, axis)
    v -= axis * np.dot(v, axis)
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.dot(u, v) / denom) if denom > 1e-12 else 0.0


class EnergyScorer:
    """Score only candidate coordinates, input chemistry, and before context.

    ``status == 'ok'`` means the numerical score was computed, not that a
    structure is physical. ``geometry_valid`` concerns the listed internal
    tests only and is None when declared stereochemistry cannot be checked.
    Invalid/missing candidate coordinates are recorded, never scored as zero.
    Malformed trusted chemistry/receptor/context raises ValueError.
    """

    def __init__(self, chem: Mapping[str, Any], config: EnergyConfig | None = None):
        self.config = EnergyConfig() if config is None else config
        if not isinstance(self.config, EnergyConfig):
            raise TypeError("config must be EnergyConfig")
        self.chem = copy.deepcopy(dict(chem))
        chemistry_reason = None
        try:
            validate_chemistry(self.chem)
        except UnsupportedChemistryError as exc:
            chemistry_reason = str(exc)
        self.ideal = _xyz(self.chem["ideal_coords"], "ideal_coords").copy()
        self.n = len(self.chem["atom_names"])
        self.edges = sorted({tuple(sorted((int(i), int(j)))) for i, j, _ in self.chem["bonds"]})
        neighbors: dict[int, list[int]] = {i: [] for i in range(self.n)}
        for i, j in self.edges:
            neighbors[i].append(j)
            neighbors[j].append(i)
        self.angles = [(i, j, k) for j in range(self.n)
                       for i, k in itertools.combinations(sorted(neighbors[j]), 2)]
        self.ideal_bonds = np.array([np.linalg.norm(self.ideal[i]-self.ideal[j]) for i, j in self.edges])
        self.ideal_angles = _angles(self.ideal, self.angles)
        if not np.isfinite(self.ideal_bonds).all() or np.any(self.ideal_bonds <= 1e-8) or not np.isfinite(self.ideal_angles).all():
            raise ValueError("degenerate bond geometry in ideal reference")
        self.nonbonded = [(i, j) for i in range(self.n) for j in range(i+1, self.n)
                          if (i, j) not in self.edges]
        self.stereo = self._prepare_stereo(neighbors)
        if chemistry_reason is None:
            self.reference_energy, self.unsupported_reason = self._mmff(self.ideal)
        else:
            self.reference_energy, self.unsupported_reason = None, chemistry_reason

    def _prepare_stereo(self, neighbors: dict[int, list[int]]) -> dict[str, Any]:
        stereo = copy.deepcopy(self.chem.get("stereo", {}))
        if not isinstance(stereo, Mapping):
            raise ValueError("stereo must be a mapping")
        centers = list(stereo.get("centers", []))
        doubles = list(stereo.get("double_bonds", []))
        unchecked = list(stereo.get("uncheckable_centers", [])) + list(stereo.get("uncheckable_bonds", []))
        def index(value: Any) -> int:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= value < self.n:
                raise ValueError("invalid stereo atom index")
            return int(value)
        for c in centers:
            i = index(c["center"])
            ns = [index(v) for v in c["neighbors"]]
            if len(ns) not in (3, 4) or len(set(ns)) != len(ns) or sorted(ns) != sorted(neighbors[i]):
                raise ValueError("stereo neighbors must match the heavy-atom graph")
            sign = c["ideal_sign"]
            if isinstance(sign, bool) or sign not in (-1, 1):
                raise ValueError("invalid stereo ideal_sign")
            if _tetra(self.ideal, i, ns)*sign <= self.config.stereo_volume_tolerance:
                raise ValueError("defined tetrahedral reference is degenerate or inconsistent")
        for d in doubles:
            i, j, left, right = (index(d[k]) for k in ("i", "j", "left", "right"))
            order = next((o for a, b, o in self.chem['bonds'] if {a, b} == {i, j}), None)
            if order != 2 or left not in neighbors[i] or right not in neighbors[j] or len({i,j,left,right}) != 4:
                raise ValueError("defined E/Z indices do not match a substituted double bond")
            if isinstance(d['ideal_sign'], bool) or d['ideal_sign'] not in (-1, 1):
                raise ValueError("invalid double-bond ideal_sign")
            if _double(self.ideal, i, j, left, right)*d['ideal_sign'] < 0.5:
                raise ValueError("defined E/Z reference is degenerate or inconsistent")
        center_ids = {c['center'] for c in centers}
        double_ids = {tuple(sorted((d['i'],d['j']))) for d in doubles}
        for a in stereo.get('atoms', []):
            if a.get('label') in ('R','S') and index(a['index']) not in center_ids:
                unchecked.append({'reason':'defined_center_without_checkable_geometry','index':int(a['index'])})
        for b in stereo.get('bonds', []):
            if b.get('label') in ('E','Z') and tuple(sorted((index(b['i']),index(b['j'])))) not in double_ids:
                unchecked.append({'reason':'defined_double_bond_without_checkable_geometry','bond':[int(b['i']),int(b['j'])]})
        try:
            json.dumps(unchecked, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError('uncheckable stereo metadata must be finite JSON data') from exc
        return {'centers':centers,'double_bonds':doubles,'unchecked':unchecked}

    def _canonical(self, xyz: np.ndarray) -> np.ndarray:
        """Rigidly superpose for reproducible H placement, not pose evaluation."""
        a, b = xyz-xyz.mean(0), self.ideal-self.ideal.mean(0)
        u, _, vt = np.linalg.svd(a.T@b)
        correction = np.eye(3)
        correction[2,2] = 1. if np.linalg.det(u@vt) >= 0 else -1.
        return a@u@correction@vt

    def _mmff(self, xyz: np.ndarray) -> tuple[float | None, str | None]:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        mol = molecule_from_chem(self.chem, self._canonical(xyz))
        mol = Chem.AddHs(mol, addCoords=True)
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant=self.config.mmff_variant)
        if props is None:
            return None, "MMFF parameters unavailable for the fixed input graph"
        ff = AllChem.MMFFGetMoleculeForceField(mol, props, nonBondedThresh=100.0,
                                               confId=0, ignoreInterfragInteractions=False)
        if ff is None:
            return None, "MMFF force field unavailable for the fixed input graph"
        energy = float(ff.CalcEnergy())  # No Optimize/Minimize call: original heavy geometry is evaluated.
        if not np.isfinite(energy):
            return None, "MMFF energy is nonfinite for these coordinates"
        return energy, None

    def _geometry(self, xyz: np.ndarray) -> dict[str, Any]:
        errors = np.abs(np.array([np.linalg.norm(xyz[i]-xyz[j]) for i,j in self.edges])-self.ideal_bonds)
        if not np.isfinite(errors).all():
            raise FloatingPointError('bond-distance arithmetic overflow')
        angle_errors = np.abs(_angles(xyz,self.angles)-self.ideal_angles)
        bond_bad = int(np.sum(errors > self.config.bond_tolerance_A))
        angle_bad = int(np.sum(~np.isfinite(angle_errors) | (angle_errors > self.config.angle_tolerance_deg)))
        internal_bad = sum(np.linalg.norm(xyz[i]-xyz[j]) < self.config.internal_clash_cutoff_A for i,j in self.nonbonded)
        tetra_bad = sum(_tetra(xyz,c['center'],c['neighbors'])*c['ideal_sign'] <= self.config.stereo_volume_tolerance
                        for c in self.stereo['centers'])
        double_bad = sum(_double(xyz,d['i'],d['j'],d['left'],d['right'])*d['ideal_sign'] < .5
                         for d in self.stereo['double_bonds'])
        finite_angles = angle_errors[np.isfinite(angle_errors)]
        tests_pass = not (bond_bad or angle_bad or internal_bad or tetra_bad or double_bad)
        valid = False if not tests_pass else (None if self.stereo['unchecked'] else True)
        stereo_status = ('mismatch' if tetra_bad or double_bad else
                         'incomplete' if self.stereo['unchecked'] else
                         'matches_defined_ideal' if self.stereo['centers'] or self.stereo['double_bonds'] else
                         'no_defined_constraints')
        return {'bond_lengths_checked':len(errors),'bond_length_failures':bond_bad,
                'max_bond_length_error_A':float(errors.max()) if len(errors) else None,
                'angles_checked':len(angle_errors),'angle_failures':angle_bad,
                'max_angle_error_deg':float(finite_angles.max()) if len(finite_angles) else None,
                'nonbonded_pairs_checked':len(self.nonbonded),'internal_clashes':int(internal_bad),
                'tetrahedral_checked':len(self.stereo['centers']),'tetrahedral_failures':int(tetra_bad),
                'double_bond_checked':len(self.stereo['double_bonds']),'double_bond_failures':int(double_bad),
                'stereo_unchecked':copy.deepcopy(self.stereo['unchecked']),
                'stereochemistry_status':stereo_status,'valid':valid,
                'definition':'listed internal geometry checks; not complete molecular/complex validity'}

    def score(self, xyz: Any, receptor_xyz: Any, context_xyz: Any = None) -> dict[str, Any]:
        try:
            from rdkit import rdBase
            rdkit_version = rdBase.rdkitVersion
        except ImportError:
            rdkit_version = None  # Missing optional backend was classified in __init__.
        receptor = _xyz(receptor_xyz, 'receptor_xyz', empty=True)
        context = _xyz([] if context_xyz is None else context_xyz, 'context_xyz', empty=True)
        result: dict[str, Any] = {
            'status':'invalid','reason':None,'energy_kcal_mol':None,'reference_energy_kcal_mol':self.reference_energy,
            'delta_from_ideal_kcal_mol':None,'geometry_valid':False,'geometry':None,
            'receptor_repulsion':None,'context_repulsion':None,
            'backend':self.config.mmff_variant,'rdkit_version':rdkit_version,'config':asdict(self.config),
            'scope':'intramolecular MMFF plus separate dimensionless overlap penalties',
            'hydrogen_protocol':'RDKit AddHs on rigidly canonicalized heavy atoms; inferred H; no minimization',
            'limitations':['not binding energy or free energy','delta may be negative; reference is not a minimum',
                           'no receptor attraction/electrostatics/solvation or receptor internal strain',
                           'no pH/proton reservoir, metal/covalent interface parameterization',
                           'fixed-cutoff soft overlap is heuristic, not atom-typed van der Waals energy',
                           'unspecified stereochemistry not inferred as verified','no heavy-atom relaxation'],
        }
        if xyz is None:
            result['reason']='missing_prediction'
            return result
        try:
            candidate = _xyz(xyz,'candidate_xyz')
            if candidate.shape != (self.n,3):
                raise ValueError('candidate atom count differs from fixed graph')
        except (ValueError, TypeError) as exc:
            result['reason']=str(exc)
            return result
        try:
            with np.errstate(over='raise', invalid='raise'):
                result['geometry']=self._geometry(candidate)
        except FloatingPointError:
            result['reason']='candidate geometry arithmetic is outside the finite numerical domain'
            return result
        result['geometry_valid']=result['geometry']['valid']
        result['receptor_repulsion']=_soft_repulsion(candidate,receptor,self.config.repulsion_cutoff_A,
                                                    self.config.soft_repulsion_cutoff_A)
        result['context_repulsion']=_soft_repulsion(candidate,context,self.config.repulsion_cutoff_A,
                                                   self.config.soft_repulsion_cutoff_A)
        # Zero-distance atoms can make AddHs/force-field construction singular.
        if self.n > 1:
            pairs=cKDTree(candidate).query_pairs(1e-8)
            if pairs:
                result['reason']='degenerate coincident heavy-atom coordinates'
                result['geometry_valid']=False
                return result
        if self.unsupported_reason is not None:
            result.update(status='unsupported',reason=self.unsupported_reason)
            return result
        energy, reason = self._mmff(candidate)
        if reason is not None:
            result.update(status='invalid',reason=reason)
            return result
        result.update(status='ok',energy_kcal_mol=energy,
                      delta_from_ideal_kcal_mol=float(energy-self.reference_energy))
        return result
