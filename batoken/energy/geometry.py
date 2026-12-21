"""Fixed-graph ligand poses from CCD ideal geometry.

Coordinates use Angstrom and angles use radians. Pose construction translates
the *initial* ideal-conformer centroid to the local origin, rotates allowed
single-bond torsions in the caller's order, then applies ``R @ x + t``. The
optional anchor maps local coordinates to world coordinates with the same
column-vector convention. Returned arrays store one atom per row.

This is a conservative geometric parameterization, not a conformer generator
or a chemistry repair procedure. Ring puckers, bond lengths and bond angles
remain fixed. Chemistry that cannot be sanitized from the supplied heavy-atom
graph is rejected; missing aromatic hydrogen/protonation information is never
guessed. RDKit is imported only when one of the public functions is called.
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np


class GeometryError(ValueError):
    """The supplied chemistry or pose is outside this module's contract."""


class UnsupportedChemistryError(GeometryError):
    """RDKit is unavailable or cannot sanitize the supplied fixed graph.

    This subclass lets diagnostics report a scored case as unsupported while
    still raising ordinary GeometryError for a malformed input schema.
    """


def _rdkit():
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise UnsupportedChemistryError("RDKit is required for CCD geometry; install the local RDKit dependency") from exc
    return Chem


def _array(value, shape, name):
    try:
        result = np.array(value, dtype=np.float64, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise GeometryError(f"{name} must be a finite numeric array of shape {shape}") from exc
    if result.shape != shape or not np.isfinite(result).all():
        raise GeometryError(f"{name} must be a finite numeric array of shape {shape}")
    return result


def _index(value, n, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or not 0 <= int(value) < n:
        raise GeometryError(f"{name} must be an integer atom index in [0, {n})")
    return int(value)


def _sequence(value, name):
    if isinstance(value, (str, bytes, Mapping)):
        raise GeometryError(f"{name} must be a sequence")
    try:
        return list(value)
    except TypeError as exc:
        raise GeometryError(f"{name} must be a sequence") from exc


def _fields(chem):
    if not isinstance(chem, Mapping):
        raise GeometryError("chem must be a CCD chemistry mapping")
    component = chem.get("id")
    if not isinstance(component, str) or component.strip() in ("", "?", "."):
        raise GeometryError("chem.id must be a nonempty component identifier")
    try:
        names = _sequence(chem["atom_names"], "atom_names")
        elements = _sequence(chem["elements"], "elements")
        charges = _sequence(chem["charges"], "charges")
        bonds = _sequence(chem["bonds"], "bonds")
        ideal_value = chem["ideal_coords"]
    except (KeyError, TypeError) as exc:
        raise GeometryError("chem requires atom_names, elements, charges, bonds and ideal_coords") from exc
    n = len(names)
    if not n or any(not isinstance(x, str) or x.strip() in ("", "?", ".") for x in names):
        raise GeometryError("atom_names must contain nonempty heavy-atom names")
    if len(set(names)) != n:
        raise GeometryError("heavy-atom names must be unique")
    if len(elements) != n or len(charges) != n:
        raise GeometryError("elements and charges must match atom_names length")
    if any(not isinstance(e, str) or not e.isalpha() or e.upper() in ("H", "D", "T") for e in elements):
        raise GeometryError("elements must identify heavy atoms; H/D/T and wildcards are unsupported")
    if any(isinstance(q, (bool, np.bool_)) or not isinstance(q, Integral) for q in charges):
        raise GeometryError("formal charges must be integers (not floats or booleans)")
    xyz = _array(ideal_value, (n, 3), "ideal_coords")
    edges, seen = [], set()
    adjacency = [set() for _ in names]
    for k, edge in enumerate(bonds):
        edge = _sequence(edge, f"bond {k}")
        if len(edge) != 3:
            raise GeometryError(f"bond {k} must be [atom_i, atom_j, order]")
        i, j = _index(edge[0], n, "bond endpoint"), _index(edge[1], n, "bond endpoint")
        if i == j:
            raise GeometryError("self bonds are invalid")
        pair = tuple(sorted((i, j)))
        if pair in seen:
            raise GeometryError(f"duplicate bond: {pair}")
        order = edge[2]
        if isinstance(order, (bool, np.bool_)) or not isinstance(order, Real) or order not in (1, 1.5, 2, 3, 4):
            raise GeometryError(f"unsupported bond order: {order!r}")
        if np.linalg.norm(xyz[i] - xyz[j]) <= 1e-10:
            raise GeometryError(f"ideal coordinates contain a zero-length bond: {pair}")
        seen.add(pair)
        edges.append((pair[0], pair[1], float(order)))
        adjacency[i].add(j)
        adjacency[j].add(i)
    visited, pending = set(), [0]
    while pending:
        node = pending.pop()
        if node not in visited:
            visited.add(node)
            pending.extend(adjacency[node] - visited)
    if len(visited) != n:
        raise GeometryError("ligand heavy-atom graph must be connected; disconnected salts are unsupported")
    return component, names, elements, charges, edges, xyz


def _molecule(fields, xyz):
    Chem = _rdkit()
    component, names, elements, charges, edges, _ = fields
    bond_types = {1: Chem.BondType.SINGLE, 1.5: Chem.BondType.AROMATIC,
                  2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE, 4: Chem.BondType.QUADRUPLE}
    builder = Chem.RWMol()
    for name, element, charge in zip(names, elements, charges):
        symbol = element[0].upper() + element[1:].lower()
        try:
            atomic_number = Chem.GetPeriodicTable().GetAtomicNumber(symbol)
        except (RuntimeError, ValueError) as exc:
            raise GeometryError(f"unknown heavy-atom element: {element}") from exc
        if atomic_number <= 1:
            raise GeometryError(f"unsupported heavy-atom element: {element}")
        atom = Chem.Atom(atomic_number)
        try:
            atom.SetFormalCharge(int(charge))
        except (OverflowError, ValueError) as exc:
            raise GeometryError(f"formal charge is outside the supported integer range: {charge}") from exc
        atom.SetProp("_CCD_atom_name", name)
        builder.AddAtom(atom)
    for i, j, order in edges:
        builder.AddBond(i, j, bond_types[order])
        if order == 1.5:
            builder.GetAtomWithIdx(i).SetIsAromatic(True)
            builder.GetAtomWithIdx(j).SetIsAromatic(True)
    mol = builder.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except (ValueError, RuntimeError) as exc:
        raise UnsupportedChemistryError(f"{component}: CCD heavy-atom graph cannot be sanitized without repair: {exc}") from exc
    # RDKit's cleanup can silently rewrite neutral hypervalent nitro groups or
    # organometallic bonds. Such changes are repairs, not acceptable inference.
    if [atom.GetFormalCharge() for atom in mol.GetAtoms()] != [int(q) for q in charges]:
        raise UnsupportedChemistryError(f"{component}: sanitization would change fixed CCD formal charges")
    for i, j, order in edges:
        bond = mol.GetBondBetweenAtoms(i, j)
        actual_order = bond.GetBondTypeAsDouble()
        # Kekule-to-aromatic perception is an equivalent representation, not a
        # new chemical graph; all other bond-order rewrites are unsupported.
        equivalent_aromatic = order in (1, 2) and actual_order == 1.5 and bond.GetIsAromatic()
        if actual_order != order and not equivalent_aromatic:
            raise UnsupportedChemistryError(f"{component}: sanitization would change fixed CCD bond {(i, j)}")
    conformer = Chem.Conformer(len(names))
    conformer.Set3D(True)
    for i, point in enumerate(xyz):
        conformer.SetAtomPosition(i, tuple(float(v) for v in point))
    mol.AddConformer(conformer, assignId=True)
    mol.SetProp("_Name", component)
    # Do not assign stereochemistry from a candidate: that could turn an
    # inverted candidate into a different molecule and mask a geometry error.
    return mol


def validate_chemistry(chem) -> None:
    """Validate the fixed graph and ideal conformer without mutating ``chem``.

    RDKit valence/aromaticity checks are applied. Optional CCD stereo metadata
    remains untouched; stereochemical validity of candidate coordinates must be
    checked separately against that metadata by the scoring layer.
    """
    fields = _fields(chem)
    _molecule(fields, fields[-1])


def molecule_from_chem(chem, xyz=None):
    """Return one sanitized, heavy-atom-only RDKit molecule in CCD atom order.

    Its single conformer uses ``xyz`` or the independent CCD ideal conformer.
    No hydrogen addition, geometry minimization or stereo inference is done.
    RDKit may perceive aromaticity from an equivalent Kekule representation;
    formal charge or other bond-order repairs are explicitly rejected.
    """
    fields = _fields(chem)
    positions = fields[-1] if xyz is None else _array(xyz, (len(fields[1]), 3), "xyz")
    return _molecule(fields, positions)


def _side(mol, i, j):
    """Indices in j's component after removing edge i--j, or None for a ring."""
    visited, pending = set(), [j]
    while pending:
        node = pending.pop()
        if node in visited:
            continue
        visited.add(node)
        for neighbor in mol.GetAtomWithIdx(node).GetNeighbors():
            other = neighbor.GetIdx()
            if {node, other} != {i, j} and other not in visited:
                pending.append(other)
    return None if i in visited else sorted(visited)


def _torsions(mol):
    Chem = _rdkit()
    result = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.GetIsAromatic() or bond.GetIsConjugated() or bond.IsInRing():
            continue
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if a.GetDegree() <= 1 or b.GetDegree() <= 1:
            continue
        # Avoid ill-defined axial rotations next to linear triple-bond centers.
        if any(edge.GetBondType() == Chem.BondType.TRIPLE for atom in (a, b) for edge in atom.GetBonds()):
            continue
        i, j = sorted((a.GetIdx(), b.GetIdx()))
        if _side(mol, i, j) is not None:
            result.append((i, j))
    return sorted(result)


def available_torsions(chem) -> list[tuple[int, int]]:
    """Return canonical rotatable single-bond bridges, conservatively filtered.

    Ring, aromatic, terminal-heavy-atom, conjugated (including amide), and
    triple-bond-adjacent bonds are excluded. These are allowed geometry controls,
    not a claim that all torsion settings are energetically accessible.
    """
    return _torsions(molecule_from_chem(chem))


def _rotation(value, name):
    rotation = _array(value, (3, 3), name)
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-7, rtol=0):
        raise GeometryError(f"{name} must be a proper SO(3) rotation (orthogonal with determinant +1)")
    return rotation


def build_pose(chem, *, rotation, translation, torsions=(), anchor_rotation=None, anchor_origin=None) -> np.ndarray:
    """Construct a constrained pose without altering the graph or the input.

    Each torsion is ``{'bond': [i, j], 'angle_rad': angle}``, with canonical
    ``i < j`` from :func:`available_torsions`. Angles are *increments* relative
    to the current conformer, applied in record order to j's graph component
    about the i-to-j axis by the right-hand rule. A bond may appear only once.
    """
    mol = molecule_from_chem(chem)
    xyz = np.array(mol.GetConformer().GetPositions(), dtype=np.float64, copy=True)
    xyz -= xyz.mean(axis=0)
    rotation = _rotation(rotation, "rotation")
    translation = _array(translation, (3,), "translation")
    anchor_rotation = np.eye(3) if anchor_rotation is None else _rotation(anchor_rotation, "anchor_rotation")
    anchor_origin = np.zeros(3) if anchor_origin is None else _array(anchor_origin, (3,), "anchor_origin")
    allowed, used = set(_torsions(mol)), set()
    records = _sequence(torsions, "torsions")
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {"bond", "angle_rad"}:
            raise GeometryError("torsion records must contain exactly bond and angle_rad")
        edge = _sequence(record["bond"], "torsion bond")
        if len(edge) != 2:
            raise GeometryError("torsion bond must be a canonical [i, j] pair")
        i, j = (_index(v, len(xyz), "torsion endpoint") for v in edge)
        if (i, j) not in allowed:
            raise GeometryError(f"torsion bond {(i, j)} is not an allowed canonical single-bond bridge")
        if (i, j) in used:
            raise GeometryError(f"duplicate torsion bond: {(i, j)}")
        used.add((i, j))
        angle = record["angle_rad"]
        if isinstance(angle, (bool, np.bool_)) or not isinstance(angle, Real) or not np.isfinite(angle):
            raise GeometryError("angle_rad must be a finite real number")
        side = _side(mol, i, j)
        axis = xyz[j] - xyz[i]
        axis /= np.linalg.norm(axis)
        relative = xyz[side] - xyz[i]
        cosine, sine = np.cos(angle), np.sin(angle)
        # Rodrigues' formula, evaluated for row-stored vectors.
        xyz[side] = xyz[i] + relative * cosine + np.cross(axis, relative) * sine + np.outer(relative @ axis, axis) * (1 - cosine)
    result = (xyz @ rotation.T + translation) @ anchor_rotation.T + anchor_origin
    if not np.isfinite(result).all():
        raise GeometryError("pose construction produced nonfinite coordinates")
    return result
