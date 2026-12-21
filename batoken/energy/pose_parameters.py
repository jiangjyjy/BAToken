"""Supervised pose parameters; target coordinates are label-only.

The input CCD geometry fixes lengths, angles and rings. Only the conservative
single-bond bridges from the ligand ranking rotate. Unsupported RDKit chemistry explicitly
uses a rigid CCD template, never a chemically repaired or target conformer.
This fallback preserves data coverage, not a claim of chemical validity.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .geometry import UnsupportedChemistryError, _fields, _side, _torsions, molecule_from_chem


@dataclass
class PoseTemplate:
    ideal: np.ndarray
    bonds: list
    sides: list
    quads: list
    chemistry_status: str
    unsupported_reason: str | None = None

    @classmethod
    def from_chem(cls, chem):
        # Schema/coordinate errors do not become unsupported-chemistry fallback.
        ideal = _fields(chem)[-1].copy()
        try:
            mol = molecule_from_chem(chem)
        except UnsupportedChemistryError as exc:
            return cls(ideal, [], [], [], 'rigid_only_unsupported_chemistry', str(exc))
        bonds, sides, quads = [], [], []
        for i, j in _torsions(mol):
            left = sorted(n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() != j)
            right = sorted(n.GetIdx() for n in mol.GetAtomWithIdx(j).GetNeighbors() if n.GetIdx() != i)
            # Select a non-collinear defining quadruplet using INPUT only.
            candidates = [(min(dihedral_strength(ideal, (a,i,j,b))), (a,i,j,b)) for a in left for b in right]
            strength, quad = max(candidates)
            if strength < 1e-8:
                continue
            bonds.append((i,j)); sides.append(np.asarray(_side(mol,i,j),dtype=int)); quads.append(quad)
        return cls(ideal, bonds, sides, quads, 'supported')

    def coordinates(self, angles):
        angles = np.asarray(angles,dtype=float)
        if angles.shape != (len(self.bonds),) or not np.isfinite(angles).all():
            raise ValueError('one finite torsion increment is required per input-defined bond')
        xyz = self.ideal.copy()
        for (i,j), side, angle in zip(self.bonds,self.sides,angles):
            axis = xyz[j]-xyz[i]; axis /= np.linalg.norm(axis)
            relative = xyz[side]-xyz[i]
            c,s = np.cos(angle),np.sin(angle)
            xyz[side] = xyz[i]+relative*c+np.cross(axis,relative)*s+np.outer(relative@axis,axis)*(1-c)
        # Explicit centered conformer convention: translation is its centroid.
        return xyz-xyz.mean(0)


def dihedral_strength(xyz, quad):
    a,i,j,b=quad
    axis=xyz[j]-xyz[i]; axis=axis/np.linalg.norm(axis)
    u,v=xyz[a]-xyz[i],xyz[b]-xyz[j]
    return np.linalg.norm(u-(u@axis)*axis),np.linalg.norm(v-(v@axis)*axis)


def dihedral(xyz,quad):
    a,i,j,b=quad
    axis=xyz[j]-xyz[i];axis=axis/np.linalg.norm(axis)
    u,v=xyz[a]-xyz[i],xyz[b]-xyz[j]
    u=u-(u@axis)*axis;v=v-(v@axis)*axis
    return float(np.arctan2(np.cross(axis,u)@v,u@v))


def rigid_fit(xyz,target):
    a,b=xyz-xyz.mean(0),target-target.mean(0)
    u,_,vt=np.linalg.svd(a.T@b)
    correction=np.eye(3);correction[2,2]=np.sign(np.linalg.det(u@vt))
    rotation=(u@correction@vt).T
    translation=target.mean(0)-rotation@xyz.mean(0)
    predicted=xyz@rotation.T+translation
    rmsd=float(np.sqrt(np.mean(np.sum((predicted-target)**2,axis=1))))
    return rotation,translation,rmsd


def project_target(template, target):
    """Deterministic training projection, not global optimization or inference.

Match native dihedrals in the input-defined order; compare this conformer with
the original ideal after proper rigid fitting. Retain the better projection.
Never drop a row because its native projection error is large.
"""
    target=np.asarray(target,float)
    if target.shape!=template.ideal.shape or not np.isfinite(target).all():
        raise ValueError('invalid target coordinates')
    angles=np.zeros(len(template.bonds))
    degenerate=0
    for k,quad in enumerate(template.quads):
        if min(dihedral_strength(target,quad)) < 1e-8:
            degenerate+=1
            continue
        xyz=template.coordinates(angles)
        angles[k]=(dihedral(target,quad)-dihedral(xyz,quad)+np.pi)%(2*np.pi)-np.pi
    zero=np.zeros(len(angles))
    fitted=[]
    for label,value in [('ideal',zero),('native_dihedrals',angles)]:
        r,t,error=rigid_fit(template.coordinates(value),target)
        fitted.append((error,label,value,r,t))
    error,label,angles,r,t=min(fitted,key=lambda x:x[0])
    return dict(angles=angles,rotation=r,translation=t,projection_rmsd_A=error,
                projection_method=label,target_degenerate_dihedrals=degenerate)
