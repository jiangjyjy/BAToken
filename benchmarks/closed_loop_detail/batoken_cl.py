# -*- coding: utf-8 -*-
"""
batoken_cl.py -- closed-loop detail-code selection + intra-residue geometric
projection (backbone frozen)

Depends only on numpy, not on the BAToken code base. The codebooks, the bits per
atom and the bitstream format are unchanged; only two things change:

  decoder  raw = coarse + R·codeword           (identical to the existing detail codes)
           xyz = stage(raw)                     (new: deterministic intra-residue
                                                 geometric projection; the backbone
                                                 stays fixed, only side chains move)
  encoder  the code-selection target changes from "raw closest to the experimental
           coordinates" to "stage(raw) closest to the experimental coordinates"
           (the decoder is placed inside the code-selection loop)

stage pulls bond lengths back to their targets and clamps bond angles into
[target - window, target + window]. It absorbs the part of the quantization error
that is orthogonal to the "valid-geometry manifold", so the encoder no longer has
to spend codewords on that part; the same 64-codeword 3D codebook is effectively
denser on the manifold.

Main entry points:
  load_structure / save_structure   read/write the NPZ exchange format (see the README in this directory)
  encode(S, codebooks, cfg, mode)   mode ∈ nearest / closed / penalty
  decode(S, codebooks, codes, flip, cfg, stage)   does not read experimental coordinates
  evaluate(xyz, S)                  RMSD and bond-length / bond-angle statistics
  diagnose(S, codebooks)            codebook saturation and symmetric-atom flip diagnostics
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

__all__ = [
    "StageConfig", "Structure", "Unit", "EncodeResult",
    "load_structure", "save_structure", "validate_structure",
    "nearest_codes", "decode_raw", "candidates", "build_units", "project",
    "apply_stage", "encode", "decode", "evaluate", "diagnose", "kabsch_align",
]

# Cordero covalent radii (Å). Used to reproduce the generic bond-length check from the
# design discussion: a bond length must lie within 0.65–1.45x the sum of the two
# covalent radii (C–C lower bound 0.988 Å).
COVALENT_RADIUS = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05,
    "P": 1.07, "SE": 1.20, "F": 0.57, "CL": 1.02, "BR": 1.20, "I": 1.39,
}

# Side-chain atom pairs that are chemically equivalent in ff14SB and differ only in
# naming. Swapping them does not change the energy.
SYMMETRIC_SWAPS = {
    "PHE": [("CD1", "CD2"), ("CE1", "CE2")],
    "TYR": [("CD1", "CD2"), ("CE1", "CE2")],
    "ASP": [("OD1", "OD2")],
    "GLU": [("OE1", "OE2")],
    "ARG": [("NH1", "NH2")],
}

# sp2 centres in side chains. Bond angles with one of these as the vertex use a
# narrower window (planar groups are nearly rigid).
_RING6 = ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")
_IMID = ("CG", "ND1", "CD2", "CE1", "NE2")
PLANAR_CENTERS = {
    "PHE": _RING6, "TYR": _RING6,
    "TRP": ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    "HIS": _IMID, "HID": _IMID, "HIE": _IMID, "HIP": _IMID,
    "ARG": ("CZ",), "ASP": ("CG",), "ASH": ("CG",), "GLU": ("CD",), "GLH": ("CD",),
    "ASN": ("CG",), "GLN": ("CD",),
}

# Para-position atoms of six-membered aromatic rings, written as a four-atom ring
# path a-b-c-d; the a–d distance is constrained. In the design discussion the
# CD1–CE2 distance of PHE413 collapsed to 1.37–1.48 Å because this kind of distance
# was not constrained.
_PARA6 = [("CG", "CD1", "CE1", "CZ"), ("CD1", "CE1", "CZ", "CE2"),
          ("CD2", "CG", "CD1", "CE1")]
RING_PARA = {
    "PHE": _PARA6, "TYR": _PARA6,
    "TRP": [("CD2", "CE2", "CZ2", "CH2"), ("CE2", "CZ2", "CH2", "CZ3"),
            ("CZ2", "CH2", "CZ3", "CE3")],
}


# --------------------------------------------------------------------------
# Configuration and data containers
# --------------------------------------------------------------------------
@dataclass
class StageConfig:
    """Parameters of the geometric projection (stage). Encoder and decoder must use the same values."""
    angle_window_deg: float = 3.0   # half-width of the flat-bottom bond-angle window; >=180 disables angle constraints
    planar_window_deg: float = 1.5  # angle window at sp2 centres (needs atom and residue names)
    ring_para_tol: float = 0.04     # half-width of the aromatic para-distance window (Å); <0 disables it
    bond_tol: float = 0.0           # flat-bottom half-width for bond lengths (Å); 0 pulls to the target value
    angle_weight: float = 0.3       # weight of angle terms relative to bond-length terms
    iters: int = 12                 # maximum number of LM iterations
    damping: float = 1e-3           # initial LM damping
    converged: float = 1e-10        # stop once the violation is below this value (Å²)
    max_step: float = 0.5           # maximum per-atom displacement per iteration (Å)
    max_unit_atoms: int = 48        # units larger than this are not projected, only counted


@dataclass
class Structure:
    name: str
    coarse: np.ndarray                    # (N,3) heavy-atom coordinates decoded from the base bitstream
    res_id: np.ndarray                    # (N,)  residue index of each atom, 0..R-1
    frame_R: np.ndarray                   # (R,3,3) rotation matrices, local frame -> global
    group: np.ndarray                     # (N,)  codebook group id; -1 means no detail code
    is_backbone: np.ndarray               # (N,)  True for N, CA, C, O
    bonds: np.ndarray                     # (B,2)
    bond_len: np.ndarray                  # (B,)  target bond lengths (Å)
    angles: np.ndarray                    # (A,3) i-j-k, j is the vertex
    angle_deg: np.ndarray                 # (A,)  target bond angles (degrees)
    true: Optional[np.ndarray] = None     # (N,3) experimental coordinates, used only for encoding and evaluation
    angle_tol_deg: Optional[np.ndarray] = None   # (A,) per-angle window; NaN means use the global window
    extra_pairs: Optional[np.ndarray] = None     # (E,2) extra distance-interval constraints
    extra_lo: Optional[np.ndarray] = None        # (E,)  e.g. distances between aromatic para atoms
    extra_hi: Optional[np.ndarray] = None        # (E,)
    mobile: Optional[np.ndarray] = None   # (N,)  atoms allowed to move during projection
    codes_ref: Optional[np.ndarray] = None       # (N,) codes from the existing encoder, for cross-checking
    decoded_ref: Optional[np.ndarray] = None     # (N,3) existing decoder output before projection
    atom_name: Optional[np.ndarray] = None       # (N,) atom names
    res_name: Optional[np.ndarray] = None        # (N,) residue names (per atom)
    element: Optional[np.ndarray] = None         # (N,) element symbols

    @property
    def n_atoms(self) -> int:
        return int(self.coarse.shape[0])

    @property
    def n_res(self) -> int:
        return int(self.frame_R.shape[0])

    def mobile_mask(self) -> np.ndarray:
        """Default: non-backbone atoms that have a detail code are mobile."""
        if self.mobile is not None:
            return self.mobile.astype(bool) & ~self.is_backbone.astype(bool)
        return (self.group >= 0) & ~self.is_backbone.astype(bool)


@dataclass
class Unit:
    """A group of mutually bonded mobile atoms (usually one side chain), with its constraints and fixed neighbours."""
    mob: np.ndarray           # (n,) global indices
    fix: np.ndarray           # (F,) global indices of fixed atoms that appear in the constraints
    ia: np.ndarray            # (C,) local indices (0..n-1 mobile, n.. fixed)
    ib: np.ndarray            # (C,)
    lo: np.ndarray            # (C,) distance lower bounds
    hi: np.ndarray            # (C,) distance upper bounds
    w: np.ndarray             # (C,) weights
    order: np.ndarray         # local indices of coded atoms, ordered by bond count from the backbone, nearest first
    swaps: List[Tuple[int, List[Tuple[int, int]]]] = field(default_factory=list)


@dataclass
class EncodeResult:
    codes: np.ndarray         # (N,) int16, -1 means no code
    flip: np.ndarray          # (R,) bool, whether the names of symmetric atoms are swapped
    xyz: np.ndarray           # (N,3) decoded coordinates expected by the encoder
    n_changed: int = 0        # number of codes changed relative to the nearest codes
    n_units: int = 0
    n_skipped_units: int = 0
    noflip: Optional["EncodeResult"] = None   # no-flip result, also returned when allow_flip=True


# --------------------------------------------------------------------------
# I/O and validation
# --------------------------------------------------------------------------
_REQUIRED = ["coarse_xyz", "res_id", "frame_R", "group", "is_backbone",
             "bonds", "bond_len", "angles", "angle_deg"]
_OPTIONAL = ["true_xyz", "angle_tol_deg", "extra_pairs", "extra_lo", "extra_hi",
             "mobile", "codes_ref", "decoded_ref", "atom_name", "res_name", "element"]


def save_structure(path: str, **fields) -> None:
    """Write one structure to an NPZ file. Field names are listed in the README in this directory."""
    missing = [k for k in _REQUIRED if k not in fields]
    if missing:
        raise ValueError(f"missing required fields: {missing}")
    unknown = [k for k in fields if k not in _REQUIRED + _OPTIONAL]
    if unknown:
        raise ValueError(f"unknown fields: {unknown}")
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in fields.items()
                                 if v is not None})


def load_structure(path: str, with_truth: bool = True) -> Structure:
    """Load an NPZ file. With with_truth=False the experimental coordinates are not read, which shows that decoding does not depend on the ground truth."""
    z = np.load(path, allow_pickle=False)
    missing = [k for k in _REQUIRED if k not in z.files]
    if missing:
        raise ValueError(f"{path}: missing required fields {missing}")

    def opt(key, dtype=None):
        if key not in z.files:
            return None
        a = z[key]
        return a.astype(dtype) if dtype is not None else a

    name = str(path).replace("\\", "/").split("/")[-1]
    name = name[:-4] if name.endswith(".npz") else name
    S = Structure(
        name=name,
        coarse=z["coarse_xyz"].astype(np.float64),
        res_id=z["res_id"].astype(np.int64),
        frame_R=z["frame_R"].astype(np.float64),
        group=z["group"].astype(np.int64),
        is_backbone=z["is_backbone"].astype(bool),
        bonds=z["bonds"].astype(np.int64).reshape(-1, 2),
        bond_len=z["bond_len"].astype(np.float64),
        angles=z["angles"].astype(np.int64).reshape(-1, 3),
        angle_deg=z["angle_deg"].astype(np.float64),
        true=opt("true_xyz", np.float64) if with_truth else None,
        angle_tol_deg=opt("angle_tol_deg", np.float64),
        extra_pairs=opt("extra_pairs", np.int64),
        extra_lo=opt("extra_lo", np.float64),
        extra_hi=opt("extra_hi", np.float64),
        mobile=opt("mobile", bool),
        codes_ref=opt("codes_ref", np.int64),
        decoded_ref=opt("decoded_ref", np.float64),
        atom_name=opt("atom_name"),
        res_name=opt("res_name"),
        element=opt("element"),
    )
    validate_structure(S)
    return S


def validate_structure(S: Structure, codebooks: Optional[np.ndarray] = None) -> None:
    """Check shapes and value ranges. Raises ValueError whose message names the offending field."""
    N = S.n_atoms

    def need(cond, msg):
        if not cond:
            raise ValueError(f"[{S.name}] {msg}")

    need(S.coarse.shape == (N, 3), "coarse_xyz must have shape (N,3)")
    for key, arr in [("res_id", S.res_id), ("group", S.group),
                     ("is_backbone", S.is_backbone)]:
        need(arr.shape == (N,), f"{key} must have shape (N,)")
    need(S.frame_R.ndim == 3 and S.frame_R.shape[1:] == (3, 3),
         "frame_R must have shape (R,3,3)")
    need(S.res_id.min() >= 0 and S.res_id.max() < S.n_res,
         "res_id exceeds the number of residues in frame_R")
    ortho = np.einsum("rij,rkj->rik", S.frame_R, S.frame_R)
    need(np.allclose(ortho, np.eye(3), atol=1e-4), "frame_R is not orthogonal")
    need(S.bonds.shape[0] == S.bond_len.shape[0], "bonds and bond_len have different numbers of rows")
    need(S.angles.shape[0] == S.angle_deg.shape[0], "angles and angle_deg have different numbers of rows")
    if S.bonds.size:
        need(S.bonds.min() >= 0 and S.bonds.max() < N, "bonds index out of range")
        need(np.all(S.bond_len > 0.5) and np.all(S.bond_len < 3.5),
             "bond_len must be in Å (0.5–3.5)")
    if S.angles.size:
        need(S.angles.min() >= 0 and S.angles.max() < N, "angles index out of range")
        need(np.all(S.angle_deg > 30) and np.all(S.angle_deg <= 180),
             "angle_deg must be in degrees (30–180)")
    for key, arr, shape in [("true_xyz", S.true, (N, 3)),
                            ("decoded_ref", S.decoded_ref, (N, 3)),
                            ("codes_ref", S.codes_ref, (N,)),
                            ("mobile", S.mobile, (N,)),
                            ("atom_name", S.atom_name, (N,)),
                            ("res_name", S.res_name, (N,)),
                            ("element", S.element, (N,)),
                            ("angle_tol_deg", S.angle_tol_deg, (S.angles.shape[0],))]:
        if arr is not None:
            need(arr.shape == shape, f"{key} must have shape {shape}")
    if S.extra_pairs is not None:
        E = S.extra_pairs.shape[0]
        need(S.extra_pairs.shape == (E, 2), "extra_pairs must have shape (E,2)")
        need(S.extra_lo is not None and S.extra_hi is not None
             and S.extra_lo.shape == (E,) and S.extra_hi.shape == (E,),
             "extra_pairs requires extra_lo and extra_hi of the same length")
        need(E == 0 or (S.extra_pairs.min() >= 0 and S.extra_pairs.max() < N),
             "extra_pairs index out of range")
        need(np.all(S.extra_lo <= S.extra_hi), "extra_lo must not exceed extra_hi")
    for key, arr in [("coarse_xyz", S.coarse), ("true_xyz", S.true)]:
        if arr is not None:
            need(np.all(np.isfinite(arr)), f"{key} contains NaN or Inf")
    if codebooks is not None:
        need(codebooks.ndim == 3 and codebooks.shape[2] == 3,
             "codebooks must have shape (G,K,3)")
        need(S.group.max() < codebooks.shape[0], "group exceeds the number of codebook groups")


# --------------------------------------------------------------------------
# Basic detail-code operations (equivalent to the existing implementation)
# --------------------------------------------------------------------------
def nearest_codes(S: Structure, codebooks: np.ndarray) -> np.ndarray:
    """Existing approach: each atom independently picks the codeword closest to its true offset."""
    if S.true is None:
        raise ValueError("nearest_codes requires experimental coordinates")
    resid = S.true - S.coarse
    local = np.einsum("nji,nj->ni", S.frame_R[S.res_id], resid)   # R^T · resid
    codes = np.full(S.n_atoms, -1, dtype=np.int16)
    for g in np.unique(S.group[S.group >= 0]):
        idx = np.nonzero(S.group == g)[0]
        d2 = ((local[idx][:, None, :] - codebooks[g][None, :, :]) ** 2).sum(-1)
        codes[idx] = d2.argmin(1)
    return codes


def decode_raw(S: Structure, codebooks: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Existing decoder: coarse coordinates + R·codeword. Atoms without a detail code keep their coarse coordinates."""
    xyz = S.coarse.copy()
    idx = np.nonzero((S.group >= 0) & (codes >= 0))[0]
    if idx.size:
        off = codebooks[S.group[idx], codes[idx]]
        xyz[idx] += np.einsum("nij,nj->ni", S.frame_R[S.res_id[idx]], off)
    return xyz


def candidates(S: Structure, codebooks: np.ndarray, atom: int) -> np.ndarray:
    """Global coordinates for all K codewords of one atom, (K,3)."""
    R = S.frame_R[S.res_id[atom]]
    cb = codebooks[S.group[atom]]
    # Same summation as decode_raw, so encoder and decoder inputs are bit-identical
    return S.coarse[atom] + np.einsum("nij,nj->ni", np.broadcast_to(R, (cb.shape[0], 3, 3)), cb)


# --------------------------------------------------------------------------
# Unit partitioning and constraints
# --------------------------------------------------------------------------
def _d13(b1: float, b2: float, theta_deg: float) -> float:
    t = np.deg2rad(theta_deg)
    return float(np.sqrt(max(b1 * b1 + b2 * b2 - 2.0 * b1 * b2 * np.cos(t), 1e-12)))


def build_units(S: Structure, cfg: StageConfig) -> Tuple[List[Unit], Dict[str, int]]:
    """Partition mobile atoms into units by constraint connectivity and collect each unit's constraints.

    A bond angle i-j-k is expressed as an interval on the 1–3 distance |x_i - x_k|;
    the interval ends correspond to target angle ± window. When atom and residue
    names are available, sp2 centres automatically get the narrower window and
    six-membered aromatic rings get para-distance constraints. extra_pairs can add
    distance intervals for arbitrary atom pairs.
    """
    N = S.n_atoms
    mobile = S.mobile_mask()
    info = {"angles_without_bond_len": 0, "oversized_units": 0}

    blen: Dict[Tuple[int, int], float] = {}
    cons = []          # (p, q, lo, hi, w, is_bond)
    for (i, j), b0 in zip(S.bonds.tolist(), S.bond_len.tolist()):
        blen[(min(i, j), max(i, j))] = b0
        if mobile[i] or mobile[j]:
            cons.append((i, j, b0 - cfg.bond_tol, b0 + cfg.bond_tol, 1.0, True))
    tol_arr = S.angle_tol_deg
    have_names = S.atom_name is not None and S.res_name is not None
    planar = np.zeros(N, dtype=bool)
    if have_names:
        for g in range(N):
            centers = PLANAR_CENTERS.get(str(S.res_name[g]).strip().upper())
            if centers and str(S.atom_name[g]).strip() in centers:
                planar[g] = True
    ang_target: Dict[Tuple[int, int, int], float] = {}
    for a, (i, j, k) in enumerate(S.angles.tolist()):
        ang_target[(min(i, k), j, max(i, k))] = float(S.angle_deg[a])
        if not (mobile[i] or mobile[k]):
            continue
        tol = cfg.planar_window_deg if planar[j] else cfg.angle_window_deg
        if tol_arr is not None and np.isfinite(tol_arr[a]):
            tol = float(tol_arr[a])
        if tol >= 180.0:
            continue
        b1 = blen.get((min(i, j), max(i, j)))
        b2 = blen.get((min(j, k), max(j, k)))
        if b1 is None or b2 is None:
            info["angles_without_bond_len"] += 1
            continue
        th = float(S.angle_deg[a])
        lo = _d13(b1, b2, max(th - tol, 1.0))
        hi = _d13(b1, b2, min(th + tol, 179.0))
        cons.append((i, k, lo, hi, cfg.angle_weight, False))
    if S.extra_pairs is not None:
        for (i, k), lo, hi in zip(S.extra_pairs.tolist(), S.extra_lo.tolist(),
                                  S.extra_hi.tolist()):
            if mobile[i] or mobile[k]:
                cons.append((i, k, lo, hi, cfg.angle_weight, False))
    info["ring_para"] = 0
    if have_names and cfg.ring_para_tol >= 0:
        for r in range(S.n_res):
            idx = np.nonzero(S.res_id == r)[0]
            if idx.size == 0:
                continue
            paths = RING_PARA.get(str(S.res_name[idx[0]]).strip().upper())
            if not paths:
                continue
            nm = {str(S.atom_name[g]).strip(): int(g) for g in idx.tolist()}
            for path in paths:
                if not all(x in nm for x in path):
                    continue
                a_, b_, c_, d_ = (nm[x] for x in path)
                if not (mobile[a_] or mobile[d_]):
                    continue
                b1 = blen.get((min(a_, b_), max(a_, b_)))
                b2 = blen.get((min(b_, c_), max(b_, c_)))
                b3 = blen.get((min(c_, d_), max(c_, d_)))
                t1 = ang_target.get((min(a_, c_), b_, max(a_, c_)))
                t2 = ang_target.get((min(b_, d_), c_, max(b_, d_)))
                if None in (b1, b2, b3, t1, t2):
                    continue
                t1, t2 = np.deg2rad(t1), np.deg2rad(t2)
                # 1–4 distance in the planar cis arrangement
                d14 = float(np.hypot(b2 - b3 * np.cos(t2) - b1 * np.cos(t1),
                                     b3 * np.sin(t2) - b1 * np.sin(t1)))
                cons.append((a_, d_, d14 - cfg.ring_para_tol, d14 + cfg.ring_para_tol,
                             cfg.angle_weight, False))
                info["ring_para"] += 1

    # Union-find: mobile atoms that share a constraint go into the same unit
    parent = np.arange(N)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p, q, *_ in cons:
        if mobile[p] and mobile[q]:
            rp, rq = find(p), find(q)
            if rp != rq:
                parent[rq] = rp

    members: Dict[int, List[int]] = {}
    for a in np.nonzero(mobile)[0].tolist():
        members.setdefault(find(a), []).append(a)
    ucons: Dict[int, list] = {r: [] for r in members}
    for c in cons:
        p, q = c[0], c[1]
        ucons[find(p) if mobile[p] else find(q)].append(c)

    units: List[Unit] = []
    for root in sorted(members):
        mob = np.array(sorted(members[root]), dtype=np.int64)
        cl = ucons[root]
        if not cl:
            continue
        if mob.size > cfg.max_unit_atoms:
            info["oversized_units"] += 1
            continue
        fixset = sorted({x for c in cl for x in (c[0], c[1]) if not mobile[x]})
        loc = {int(g): l for l, g in enumerate(mob.tolist())}
        n = mob.size
        loc.update({int(g): n + l for l, g in enumerate(fixset)})
        ia = np.array([loc[c[0]] for c in cl], dtype=np.int64)
        ib = np.array([loc[c[1]] for c in cl], dtype=np.int64)
        lo = np.array([c[2] for c in cl]); hi = np.array([c[3] for c in cl])
        w = np.array([c[4] for c in cl])

        # Breadth-first search: bond count from the fixed atoms
        depth = np.full(n, 10 ** 6)
        adj: Dict[int, List[int]] = {l: [] for l in range(n)}
        for c in cl:
            if not c[5]:
                continue
            a, b = loc[c[0]], loc[c[1]]
            if a < n and b < n:
                adj[a].append(b); adj[b].append(a)
            elif a < n:
                depth[a] = 0
            elif b < n:
                depth[b] = 0
        frontier = [l for l in range(n) if depth[l] == 0]
        while frontier:
            nxt = []
            for a in frontier:
                for b in adj[a]:
                    if depth[b] > depth[a] + 1:
                        depth[b] = depth[a] + 1
                        nxt.append(b)
            frontier = nxt
        coded = [l for l in range(n) if S.group[mob[l]] >= 0]
        order = np.array(sorted(coded, key=lambda l: (depth[l], l)), dtype=np.int64)

        swaps = []
        if have_names:
            by_res: Dict[int, Dict[str, int]] = {}
            for l, g in enumerate(mob.tolist()):
                by_res.setdefault(int(S.res_id[g]), {})[str(S.atom_name[g]).strip()] = l
            for r, names in by_res.items():
                g0 = mob[next(iter(names.values()))]
                pairs = SYMMETRIC_SWAPS.get(str(S.res_name[g0]).strip().upper())
                if pairs and all(a in names and b in names for a, b in pairs):
                    swaps.append((r, [(names[a], names[b]) for a, b in pairs]))
        units.append(Unit(mob, np.array(fixset, dtype=np.int64), ia, ib, lo, hi, w,
                          order, swaps))
    return units, info


# --------------------------------------------------------------------------
# Geometric projection (stage)
# --------------------------------------------------------------------------
def _residual(P: np.ndarray, Xfix: np.ndarray, U: Unit):
    """Residuals of the flat-bottom distance constraints. P:(M,n,3). Returns r:(M,C) and unit directions u:(M,C,3)."""
    M = P.shape[0]
    X = np.concatenate([P, np.broadcast_to(Xfix, (M,) + Xfix.shape)], axis=1)
    d = X[:, U.ia] - X[:, U.ib]
    L = np.sqrt((d * d).sum(-1))
    r = L - np.clip(L, U.lo, U.hi)
    u = d / np.maximum(L, 1e-9)[..., None]
    return r, u


def project(P0: np.ndarray, Xfix: np.ndarray, U: Unit, cfg: StageConfig) -> np.ndarray:
    """Project a batch of conformations onto nearby conformations that satisfy the bond-length and bond-angle windows.

    P0: (M,n,3) coordinates of the unit's mobile atoms; M candidate conformations are processed together.
    Xfix: (F,3) coordinates of the fixed neighbours (backbone etc.), shared by all candidates.

    Levenberg–Marquardt: a step is accepted only if the violation E = Σ w·r² does
    not increase; otherwise the damping is increased and the step retried, so E is
    monotonically non-increasing. Each candidate iterates and stops independently,
    so the same input goes through exactly the same steps in the encoder (batched)
    and in the decoder (single).
    """
    M, n, _ = P0.shape
    C = U.ia.shape[0]
    if n == 0 or C == 0:
        return P0.copy()
    P = P0.astype(np.float64).copy()
    sw = np.sqrt(U.w)
    ca = np.nonzero(U.ia < n)[0]
    cb = np.nonzero(U.ib < n)[0]
    eye = np.eye(3 * n)
    mu = np.full(M, cfg.damping)
    r, u = _residual(P, Xfix, U)
    E = (U.w * r * r).sum(1)
    for _ in range(cfg.iters):
        act = np.nonzero(E > cfg.converged)[0]     # converged candidates are no longer updated
        if act.size == 0:
            break
        ra, ua = r[act], u[act]
        uw = ua * ((ra != 0.0) * sw)[..., None]    # constraints inside their window do not contribute
        J = np.zeros((act.size, C, n, 3))
        J[:, ca, U.ia[ca]] = uw[:, ca]
        J[:, cb, U.ib[cb]] = -uw[:, cb]
        J = J.reshape(act.size, C, 3 * n)
        Jt = J.transpose(0, 2, 1)
        g = Jt @ (ra * sw)[..., None]
        dx = -np.linalg.solve(Jt @ J + mu[act, None, None] * eye, g)[..., 0]
        dx = dx.reshape(act.size, n, 3)
        step = np.sqrt((dx * dx).sum(-1, keepdims=True))
        dx *= np.minimum(1.0, cfg.max_step / np.maximum(step, 1e-12))
        Pn = P[act] + dx
        rn, un = _residual(Pn, Xfix, U)
        En = (U.w * rn * rn).sum(1)
        ok = En <= E[act]
        acc = act[ok]
        P[acc], r[acc], u[acc], E[acc] = Pn[ok], rn[ok], un[ok], En[ok]
        mu[act] = np.where(ok, np.maximum(mu[act] * 0.3, 1e-7),
                           np.minimum(mu[act] * 5.0, 1e4))
    return P


def apply_stage(xyz: np.ndarray, units: List[Unit], cfg: StageConfig) -> np.ndarray:
    """Apply the projection once to the whole structure. The backbone and other fixed atoms do not move."""
    out = xyz.copy()
    for U in units:
        out[U.mob] = project(xyz[U.mob][None], xyz[U.fix], U, cfg)[0]
    return out


# --------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------
def _closed_cost(ob, target, Xfix, U, vw):
    """Squared error after projection + vw × constraint violation remaining after projection.

    The second term stops the encoder from picking codes for which the projection
    did not converge just to get closer to the experimental coordinates.
    """
    cost = ((ob - target) ** 2).sum((1, 2))
    if vw > 0:
        r, _ = _residual(ob, Xfix, U)
        cost = cost + vw * (U.w * r * r).sum(1)
    return cost


def _search_closed(U, raw0, cand, target, Xfix, cfg, sweeps, vw):
    """Closed-loop coordinate descent: try all K codewords atom by atom, minimising the
    distance to the experimental coordinates after projection.

    Every step includes the option "keep the current code", so the objective is
    monotonically non-increasing and the final objective is never higher than
    "nearest codes + the same projection".
    """
    n = raw0.shape[0]
    cur = raw0.copy()
    code = {}
    out = project(cur[None], Xfix, U, cfg)[0]
    best = float(_closed_cost(out[None], target, Xfix, U, vw)[0])
    for _ in range(sweeps):
        changed = False
        for li in U.order.tolist():
            c = cand[li]
            batch = np.broadcast_to(cur, (c.shape[0], n, 3)).copy()
            batch[:, li] = c
            ob = project(batch, Xfix, U, cfg)
            cost = _closed_cost(ob, target, Xfix, U, vw)
            k = int(cost.argmin())
            if cost[k] < best - 1e-12:
                best = float(cost[k]); cur[li] = c[k]; code[li] = k
                out = ob[k]; changed = True
        if not changed:
            break
    return code, out, best


def _search_penalty(U, raw0, cand, target, Xfix, lam, sweeps):
    """Baseline: no projection; bond-length and bond-angle penalties are only added to the code-selection objective (the scheme from the previous discussion round)."""
    n = raw0.shape[0]
    cur = raw0.copy()
    code = {}

    def cost_of(P):
        r, _ = _residual(P, Xfix, U)
        return ((P - target) ** 2).sum((1, 2)) + lam * (U.w * r * r).sum(1)

    best = float(cost_of(cur[None])[0])
    for _ in range(sweeps):
        changed = False
        for li in U.order.tolist():
            c = cand[li]
            batch = np.broadcast_to(cur, (c.shape[0], n, 3)).copy()
            batch[:, li] = c
            cost = cost_of(batch)
            k = int(cost.argmin())
            if cost[k] < best - 1e-12:
                best = float(cost[k]); cur[li] = c[k]; code[li] = k; changed = True
        if not changed:
            break
    return code, cur, best


def encode(S: Structure, codebooks: np.ndarray, cfg: StageConfig,
           mode: str = "closed", allow_flip: bool = False, sweeps: int = 3,
           penalty_lambda: float = 4.0, violation_weight: float = 4.0,
           units: Optional[List[Unit]] = None) -> EncodeResult:
    """Select detail codes.

    mode="nearest"  existing approach, per-atom nearest code (xyz is unprojected)
    mode="closed"   closed loop: minimise the error after projection (xyz is projected)
    mode="penalty"  baseline: joint code selection with penalty terms, no projection
    allow_flip      allow swapping the names of equivalent atoms; costs 1 extra bit per
                    symmetric residue
    violation_weight  weight of the "violation remaining after projection" term in the
                      closed-loop objective; affects code selection only, not decoding;
                      0 gives the pure coordinate error
    """
    if S.true is None:
        raise ValueError("encode requires experimental coordinates")
    if mode not in ("nearest", "closed", "penalty"):
        raise ValueError(f"unknown mode: {mode}")
    codes = nearest_codes(S, codebooks)
    raw = decode_raw(S, codebooks, codes)
    flip = np.zeros(S.n_res, dtype=bool)
    if mode == "nearest":
        return EncodeResult(codes, flip, raw)

    info = {}
    if units is None:
        units, info = build_units(S, cfg)
    xyz = raw.copy()
    nearest = codes.copy()
    codes_nf, xyz_nf = (codes.copy(), raw.copy()) if allow_flip else (None, None)
    for U in units:
        if U.order.size == 0:
            xyz[U.mob] = project(raw[U.mob][None], raw[U.fix], U, cfg)[0]
            if allow_flip:
                xyz_nf[U.mob] = xyz[U.mob]
            continue
        cand = {int(l): candidates(S, codebooks, int(U.mob[l])) for l in U.order}
        Xfix = raw[U.fix]
        target = S.true[U.mob]
        raw0 = raw[U.mob]

        def run(tgt, start):
            if mode == "closed":
                return _search_closed(U, start, cand, tgt, Xfix, cfg, sweeps,
                                      violation_weight)
            return _search_penalty(U, start, cand, tgt, Xfix, penalty_lambda, sweeps)

        code, out, best = run(target, raw0)
        if allow_flip:
            for l, k in code.items():
                codes_nf[U.mob[l]] = k
            xyz_nf[U.mob] = out
            for r, pairs in U.swaps:
                perm = np.arange(U.mob.size)
                for a, b in pairs:
                    perm[a], perm[b] = perm[b], perm[a]
                t2 = target[perm]
                # Cheap pre-filter: re-search only if the nearest-code error is smaller after renaming
                start2 = raw0.copy()
                e1 = e2 = 0.0
                for l, c in cand.items():
                    d1 = ((c - target[l]) ** 2).sum(1)
                    d2 = ((c - t2[l]) ** 2).sum(1)
                    e1 += d1.min(); e2 += d2.min()
                    start2[l] = c[int(d2.argmin())]
                if e2 >= e1:
                    continue
                code2, out2, best2 = run(t2, start2)
                if best2 < best:
                    for l, c in cand.items():      # start point changed; record codes that were not changed again
                        code2.setdefault(l, int(((c - t2[l]) ** 2).sum(1).argmin()))
                    code, out, best, target = code2, out2, best2, t2
                    flip[r] = True
        for l, k in code.items():
            codes[U.mob[l]] = k
        xyz[U.mob] = out
    xyz = _apply_flip(xyz, S, flip)
    skipped = int(info.get("oversized_units", 0))
    res = EncodeResult(codes, flip, xyz, int((codes != nearest).sum()), len(units), skipped)
    if allow_flip:
        res.noflip = EncodeResult(codes_nf, np.zeros(S.n_res, dtype=bool), xyz_nf,
                                  int((codes_nf != nearest).sum()), len(units), skipped)
    return res


def _apply_flip(xyz: np.ndarray, S: Structure, flip: np.ndarray) -> np.ndarray:
    """For residues with flip=True, swap the coordinates of equivalent atoms back to the original naming."""
    if not flip.any() or S.atom_name is None or S.res_name is None:
        return xyz
    out = xyz.copy()
    for r in np.nonzero(flip)[0].tolist():
        idx = np.nonzero(S.res_id == r)[0]
        names = {str(S.atom_name[g]).strip(): int(g) for g in idx.tolist()}
        pairs = SYMMETRIC_SWAPS.get(str(S.res_name[idx[0]]).strip().upper(), [])
        for a, b in pairs:
            if a in names and b in names:
                out[[names[a], names[b]]] = out[[names[b], names[a]]]
    return out


# --------------------------------------------------------------------------
# Decoding (does not read experimental coordinates)
# --------------------------------------------------------------------------
def decode(S: Structure, codebooks: np.ndarray, codes: np.ndarray,
           flip: Optional[np.ndarray], cfg: StageConfig, stage: bool = True,
           units: Optional[List[Unit]] = None) -> np.ndarray:
    """Reconstruct coordinates from codes: existing detail decoding -> intra-residue projection (optional) -> restore equivalent-atom naming."""
    xyz = decode_raw(S, codebooks, codes)
    if stage:
        if units is None:
            units, _ = build_units(S, cfg)
        xyz = apply_stage(xyz, units, cfg)
    if flip is not None:
        xyz = _apply_flip(xyz, S, np.asarray(flip, dtype=bool))
    return xyz


# --------------------------------------------------------------------------
# Evaluation and diagnostics
# --------------------------------------------------------------------------
def kabsch_align(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Rigidly superimpose P onto Q and return the superimposed P."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    Uh, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ Uh.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ Uh.T
    return (P - pc) @ R.T + qc


def _angles_deg(xyz: np.ndarray, angles: np.ndarray) -> np.ndarray:
    v1 = xyz[angles[:, 0]] - xyz[angles[:, 1]]
    v2 = xyz[angles[:, 2]] - xyz[angles[:, 1]]
    c = (v1 * v2).sum(1) / np.maximum(
        np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-12)
    return np.rad2deg(np.arccos(np.clip(c, -1.0, 1.0)))


def evaluate(xyz: np.ndarray, S: Structure, align: bool = True,
             strict_lo: float = 0.65, strict_hi: float = 1.45) -> Dict[str, float]:
    """Per-structure metrics. RMSD follows the design discussion: superimpose on all heavy atoms first, then compute per atom class."""
    if S.true is None:
        raise ValueError("evaluate requires experimental coordinates")
    A = kabsch_align(xyz, S.true) if align else xyz
    d2 = ((A - S.true) ** 2).sum(1)
    bb = S.is_backbone.astype(bool)
    sc = ~bb
    out = {
        "rmsd_bb": float(np.sqrt(d2[bb].mean())) if bb.any() else float("nan"),
        "rmsd_sc": float(np.sqrt(d2[sc].mean())) if sc.any() else float("nan"),
        "rmsd_heavy": float(np.sqrt(d2.mean())),
        "max_atom_err": float(np.sqrt(d2.max())),
    }
    mobile = S.mobile_mask()
    if S.bonds.size:
        L = np.linalg.norm(xyz[S.bonds[:, 0]] - xyz[S.bonds[:, 1]], axis=1)
        dev = np.abs(L - S.bond_len)
        side = mobile[S.bonds[:, 0]] | mobile[S.bonds[:, 1]]
        out["sc_bonds"] = int(side.sum())
        out["sc_bond_dev_max"] = float(dev[side].max()) if side.any() else 0.0
        out["sc_bond_bad_0.05"] = int((dev[side] > 0.05).sum())
        out["bond_strain"] = float((dev ** 2).sum())      # Å²; times a force constant gives the bond-energy scale
        if S.element is not None:
            rad = np.array([COVALENT_RADIUS.get(str(e).strip().upper(), 0.76)
                            for e in S.element])
            rs = rad[S.bonds[:, 0]] + rad[S.bonds[:, 1]]
            out["strict_bond_fail"] = int(((L < strict_lo * rs) |
                                           (L > strict_hi * rs)).sum())
    if S.angles.size:
        ang = _angles_deg(xyz, S.angles)
        adev = np.abs(ang - S.angle_deg)
        side = mobile[S.angles[:, 0]] | mobile[S.angles[:, 2]]
        out["sc_angle_dev_max"] = float(adev[side].max()) if side.any() else 0.0
        out["sc_angle_bad_10"] = int((adev[side] > 10.0).sum())
        out["angle_lt_35"] = int((ang < 35.0).sum())
    out["chiral_mismatch"] = _chiral_mismatch(xyz, S)
    return out


def _chiral_mismatch(xyz: np.ndarray, S: Structure, min_volume: float = 0.7) -> int:
    """Number of centres with inverted chirality.

    Only centres with at least three bonded neighbours that are clearly non-planar in
    the experimental structure are considered (only carbons when element information
    is available). A centre counts as inverted only if its sign is opposite in the
    decoded structure and it is equally clearly non-planar there. Flattened centres
    are not counted here; they show up in the bond-angle deviations.
    """
    nb: Dict[int, List[int]] = {}
    for i, j in S.bonds.tolist():
        nb.setdefault(i, []).append(j); nb.setdefault(j, []).append(i)
    is_c = (np.array([str(e).strip().upper() == "C" for e in S.element])
            if S.element is not None else np.ones(S.n_atoms, dtype=bool))
    quad = [(j, *sorted(v)[:3]) for j, v in nb.items() if len(v) >= 3 and is_c[j]]
    if not quad:
        return 0
    q = np.array(quad)

    def vol(X):
        a, b, c = (X[q[:, k]] - X[q[:, 0]] for k in (1, 2, 3))
        return (a * np.cross(b, c)).sum(1)

    vt, vx = vol(S.true), vol(xyz)
    return int(((np.abs(vt) > min_volume) & (vt * vx < 0)
                & (np.abs(vx) > 0.5 * min_volume)).sum())


def diagnose(S: Structure, codebooks: np.ndarray) -> Dict[str, object]:
    """Codebook saturation and symmetric-flip diagnostics. Returns additive counts for the caller to aggregate.

    saturation[g] = [number of atoms,
                     number of atoms whose true offset exceeds the group's maximum codebook radius,
                     sum of nearest-code squared errors over all atoms,
                     sum of squared errors over the saturated atoms]
    """
    if S.true is None:
        raise ValueError("diagnose requires experimental coordinates")
    local = np.einsum("nji,nj->ni", S.frame_R[S.res_id], S.true - S.coarse)
    sat: Dict[int, List[float]] = {}
    for g in np.unique(S.group[S.group >= 0]).tolist():
        idx = np.nonzero(S.group == g)[0]
        rmax = float(np.linalg.norm(codebooks[g], axis=1).max())
        norm = np.linalg.norm(local[idx], axis=1)
        d2 = ((local[idx][:, None, :] - codebooks[g][None]) ** 2).sum(-1).min(1)
        over = norm > rmax
        sat[g] = [int(idx.size), int(over.sum()), float(d2.sum()), float(d2[over].sum())]
    n_sym = n_flip = 0
    if S.atom_name is not None and S.res_name is not None:
        for r in range(S.n_res):
            idx = np.nonzero((S.res_id == r) & (S.group >= 0))[0]
            if idx.size == 0:
                continue
            pairs = SYMMETRIC_SWAPS.get(str(S.res_name[idx[0]]).strip().upper())
            if not pairs:
                continue
            names = {str(S.atom_name[g]).strip(): int(g) for g in idx.tolist()}
            if not all(a in names and b in names for a, b in pairs):
                continue
            n_sym += 1
            keep = swap = 0.0
            for a, b in pairs:
                ga, gb = names[a], names[b]
                ca, cb_ = candidates(S, codebooks, ga), candidates(S, codebooks, gb)
                keep += ((ca - S.true[ga]) ** 2).sum(1).min() + \
                        ((cb_ - S.true[gb]) ** 2).sum(1).min()
                swap += ((ca - S.true[gb]) ** 2).sum(1).min() + \
                        ((cb_ - S.true[ga]) ** 2).sum(1).min()
            if swap < 0.5 * keep:
                n_flip += 1
    out = {"saturation": sat, "sym_residues": n_sym, "flip_suspects": n_flip}
    if S.angles.size:
        out["true_angle_dev"] = np.abs(_angles_deg(S.true, S.angles) - S.angle_deg)
    if S.bonds.size:
        L = np.linalg.norm(S.true[S.bonds[:, 0]] - S.true[S.bonds[:, 1]], axis=1)
        out["true_bond_dev"] = np.abs(L - S.bond_len)
    return out
