"""Comprehensive all-atom physical, geometric, fold-realism, diversity, and novelty evaluator for RNA generation.

Uses exact US-align RNA length scaling for TM-score, official BAToken template bond/angle checks,
glycosidic (C1'-N9/N1) and phosphodiester (O3'-P) covalent continuity, non-bonded steric clash
auditing, base stacking, tertiary/base-pair 3D contact density, and compactness (Rg / L^0.4).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from batoken.code.codec import Decoded
from batoken.geometry.se3 import kabsch, rmsd
from batoken.tiles.dictionary import TileDictionary

# Standard ideal RNA inter-tile covalent lengths (Angstrom)
IDEAL_O3P_A = 1.607          # O3'(i) - P(i+1) phosphodiester bond
IDEAL_GLYCOSIDIC_A = 1.462   # C1'(i) - N9(A/G) or N1(C/U) glycosidic bond
BOND_TOL_A = 0.25
CLASH_CUTOFF_A = 1.60        # Severe non-bonded heavy-atom overlap (excluding covalently linked neighbors)
IDEAL_C4_STEP_A = 5.90       # Typical consecutive C4'(i)-C4'(i+1) distance in RNA (~5.2-6.6 A)


def rna_tm_d0(L: int) -> float:
    """US-align RNA length-dependent d0 scale (Zhang et al., Nature Methods 2022)."""
    if L <= 11:
        return 0.3
    if L <= 15:
        return 0.4
    if L <= 19:
        return 0.5
    if L <= 23:
        return 0.6
    if L <= 29:
        return 0.7
    return max(0.6 * np.sqrt(max(L - 0.5, 1.0)) - 2.5, 0.5)


def rna_fixed_tm_score(p: np.ndarray, q: np.ndarray, ref_len: int | None = None, fast: bool = False) -> float:
    """Iterative weighted Kabsch TM-score on matched C4' points (order-preserving)."""
    n = min(len(p), len(q))
    if n < 3:
        return 0.0
    p, q = np.asarray(p[:n], dtype=float), np.asarray(q[:n], dtype=float)
    L_ref = int(ref_len) if ref_len is not None else max(len(p), len(q))
    d0 = rna_tm_d0(L_ref)
    d0_sq = d0 * d0

    def score_from_rot(x_aligned: np.ndarray) -> float:
        d2 = np.sum((x_aligned - q) ** 2, axis=1)
        return float(np.sum(1.0 / (1.0 + d2 / d0_sq)) / L_ref)

    best = 0.0
    starts = [(0, n)]
    if n >= 8:
        h = n // 2
        starts += [(0, h), (n - h, n)] if fast else [(0, h), (n - h, n), (n // 4, n // 4 + h)]
    n_ref = 1 if fast else 3
    for a, b in starts:
        try:
            F = kabsch(p[a:b], q[a:b])
        except Exception:
            continue
        x = F.apply(p)
        sc = score_from_rot(x)
        if sc > best:
            best = sc
        for _ in range(n_ref):
            d2 = np.sum((x - q) ** 2, axis=1)
            keep = d2 <= (2.5 * d0) ** 2
            if keep.sum() < 3:
                keep = np.argsort(d2)[: max(3, n // 3)]
            try:
                F = kabsch(p[keep], q[keep])
            except Exception:
                break
            x = F.apply(p)
            sc = score_from_rot(x)
            if sc > best:
                best = sc
    return float(best)


def rna_unaligned_tm_score(p: np.ndarray, q: np.ndarray) -> float:
    """Fast length-agnostic ungapped sliding-window RNA TM-score for diversity & novelty search."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    Lp, Lq = len(p), len(q)
    if Lp < 4 or Lq < 4:
        return 0.0
    L_ref = max(Lp, Lq)
    if Lp <= Lq:
        short, long_ = p, q
    else:
        short, long_ = q, p
    Ls, Ll = len(short), len(long_)
    span = Ll - Ls
    if span == 0:
        return rna_fixed_tm_score(short, long_, ref_len=L_ref, fast=False)
    # Coarse fast scan across offsets, then full 3-round refinement on best offset + immediate neighbors
    stride = max(1, span // 6)
    offsets = list(range(0, span + 1, stride))
    if offsets[-1] != span:
        offsets.append(span)
    best_off = 0
    best_fast = -1.0
    for off in offsets:
        sc = rna_fixed_tm_score(short, long_[off : off + Ls], ref_len=L_ref, fast=True)
        if sc > best_fast:
            best_fast = sc
            best_off = off
    best = best_fast
    lo = max(0, best_off - stride)
    hi = min(span, best_off + stride)
    refine_offs = sorted({best_off, lo, hi, (best_off + lo) // 2, (best_off + hi) // 2})
    for off in refine_offs:
        sc = rna_fixed_tm_score(short, long_[off : off + Ls], ref_len=L_ref, fast=False)
        if sc > best:
            best = sc
    return float(best)


def worker_novelty_one(args: tuple[np.ndarray, list[np.ndarray]]) -> float:
    c4, refs = args
    best_tm = 0.0
    for ref in refs:
        tm = rna_unaligned_tm_score(c4, ref)
        if tm > best_tm:
            best_tm = tm
    return float(best_tm)


def worker_div_chunk(args: tuple[list[tuple[int, int]], list[np.ndarray]]) -> list[tuple[int, int, float]]:
    pairs, bank = args
    return [(i, j, float(rna_unaligned_tm_score(bank[i], bank[j]))) for i, j in pairs]


def extract_rna_nucleotides(decoded: Decoded, dictionary: TileDictionary) -> list[dict]:
    """Group decoded RNA tiles into ordered nucleotide records (each with sp & base atom dicts)."""
    nts = []
    n_tiles = len(decoded.tile_templates)
    i = 0
    while i < n_tiles:
        tpl = dictionary[decoded.tile_templates[i]]
        sl = decoded.tile_slices[i]
        atoms_sp = {decoded.atom_names[k]: decoded.coords[k] for k in range(sl.start, sl.stop)}
        atom_idx_sp = {decoded.atom_names[k]: k for k in range(sl.start, sl.stop)}
        if tpl.kind == "sugar_phosphate":
            rec = {
                "comp": tpl.component,
                "sp_tile": i,
                "base_tile": None,
                "sp_atoms": atoms_sp,
                "sp_idx": atom_idx_sp,
                "base_atoms": {},
                "base_idx": {},
            }
            if i + 1 < n_tiles and dictionary[decoded.tile_templates[i + 1]].kind == "base":
                sl_b = decoded.tile_slices[i + 1]
                rec["base_tile"] = i + 1
                rec["base_comp"] = dictionary[decoded.tile_templates[i + 1]].component
                rec["base_atoms"] = {decoded.atom_names[k]: decoded.coords[k] for k in range(sl_b.start, sl_b.stop)}
                rec["base_idx"] = {decoded.atom_names[k]: k for k in range(sl_b.start, sl_b.stop)}
                i += 2
            else:
                rec["base_comp"] = None
                i += 1
            nts.append(rec)
        else:
            i += 1
    return nts


def check_intra_tile_geometry(decoded: Decoded, dictionary: TileDictionary, tol_bond: float = 1e-4, tol_angle: float = 1e-4) -> tuple[int, int, int, int]:
    """Verify Proposition 3.2 intra-tile bond lengths & bond angles against dictionary template references."""
    b_pass = b_tot = a_pass = a_tot = 0
    for ti, tpl_id in enumerate(decoded.tile_templates):
        tmpl = dictionary[tpl_id]
        sl = decoded.tile_slices[ti]
        x = decoded.coords[sl]
        ref = tmpl.coords
        bonds = np.asarray(tmpl.bonds, dtype=int)
        if len(bonds) == 0:
            continue
        d_obs = np.linalg.norm(x[bonds[:, 0]] - x[bonds[:, 1]], axis=1)
        d_ref = np.linalg.norm(ref[bonds[:, 0]] - ref[bonds[:, 1]], axis=1)
        b_tot += len(bonds)
        b_pass += int(np.sum(np.abs(d_obs - d_ref) <= tol_bond))

        # Build adjacency for angles
        adj: dict[int, list[int]] = {}
        for u, v in bonds:
            adj.setdefault(int(u), []).append(int(v))
            adj.setdefault(int(v), []).append(int(u))
        for c, nbrs in adj.items():
            for ii in range(len(nbrs)):
                for jj in range(ii + 1, len(nbrs)):
                    u, v = nbrs[ii], nbrs[jj]
                    vu1, vv1 = x[u] - x[c], x[v] - x[c]
                    vu0, vv0 = ref[u] - ref[c], ref[v] - ref[c]
                    n1 = np.linalg.norm(vu1) * np.linalg.norm(vv1)
                    n0 = np.linalg.norm(vu0) * np.linalg.norm(vv0)
                    if n1 < 1e-8 or n0 < 1e-8:
                        continue
                    ang1 = np.arccos(np.clip(np.dot(vu1, vv1) / n1, -1.0, 1.0))
                    ang0 = np.arccos(np.clip(np.dot(vu0, vv0) / n0, -1.0, 1.0))
                    a_tot += 1
                    if abs(ang1 - ang0) <= tol_angle:
                        a_pass += 1
    return b_pass, b_tot, a_pass, a_tot


def evaluate_rna_structure(decoded: Decoded, dictionary: TileDictionary) -> dict:
    """Compute all physical, covalent, clash, and 3D fold-realism metrics for one decoded RNA."""
    coords = np.asarray(decoded.coords, dtype=float)
    n_atoms = len(coords)
    nts = extract_rna_nucleotides(decoded, dictionary)
    n_nt = len(nts)
    seq = "".join(nt["comp"] for nt in nts)
    paired_ok = all(nt["base_tile"] is not None and nt["base_comp"] == nt["comp"] for nt in nts)

    # 1. Intra-tile bond & angle audit (Prop 3.2)
    ib_pass, ib_tot, ia_pass, ia_tot = check_intra_tile_geometry(decoded, dictionary)

    # 2. Inter-tile covalent bonds: glycosidic C1'-N9/N1 and phosphodiester O3'-P
    gly_errs, o3p_errs = [], []
    excluded_pairs: set[tuple[int, int]] = set()
    # Exclude all intra-tile pairs from non-bonded clash check
    for sl in decoded.tile_slices:
        for a in range(sl.start, sl.stop):
            for b in range(a + 1, sl.stop):
                excluded_pairs.add((a, b))

    for nt in nts:
        sp_a, b_a = nt["sp_atoms"], nt["base_atoms"]
        anchor = "N9" if nt["comp"] in ("A", "G") else "N1"
        if "C1'" in sp_a and anchor in b_a:
            d = float(np.linalg.norm(sp_a["C1'"] - b_a[anchor]))
            gly_errs.append(abs(d - IDEAL_GLYCOSIDIC_A))
            # Exclude covalent glycosidic 1-2 & 1-3 pairs around C1'-anchor
            for sp_n in ("C1'", "O4'", "C2'"):
                if sp_n in nt["sp_idx"]:
                    for b_n in (anchor, "C4", "C8", "C2", "C6"):
                        if b_n in nt["base_idx"]:
                            u, v = nt["sp_idx"][sp_n], nt["base_idx"][b_n]
                            excluded_pairs.add((min(u, v), max(u, v)))

    for nt_a, nt_b in zip(nts[:-1], nts[1:]):
        if "O3'" in nt_a["sp_atoms"] and "P" in nt_b["sp_atoms"]:
            d = float(np.linalg.norm(nt_a["sp_atoms"]["O3'"] - nt_b["sp_atoms"]["P"]))
            o3p_errs.append(abs(d - IDEAL_O3P_A))
            # Exclude phosphodiester 1-2 & 1-3 pairs around O3'-P
            for an in ("O3'", "C3'"):
                if an in nt_a["sp_idx"]:
                    for bn in ("P", "OP1", "OP2", "O5'"):
                        if bn in nt_b["sp_idx"]:
                            u, v = nt_a["sp_idx"][an], nt_b["sp_idx"][bn]
                            excluded_pairs.add((min(u, v), max(u, v)))

    # 3. Non-bonded severe steric clashes (< 1.60 A)
    n_clashes = 0
    if n_atoms >= 2 and np.isfinite(coords).all():
        tree = cKDTree(coords)
        for u, v in tree.query_pairs(CLASH_CUTOFF_A):
            if (u, v) not in excluded_pairs:
                n_clashes += 1

    # 4. 3D fold geometry: C4' trace, Rg, consecutive C4' step, base stacking, non-local 3D contacts
    c4_pts = np.array([nt["sp_atoms"]["C4'"] for nt in nts if "C4'" in nt["sp_atoms"]], dtype=float)
    if len(c4_pts) >= 2:
        c4_steps = np.linalg.norm(np.diff(c4_pts, axis=0), axis=1)
        c4_step_ok = float(np.mean((c4_steps >= 4.5) & (c4_steps <= 7.2)))
        c4_step_med = float(np.median(c4_steps))
        rg = float(np.sqrt(np.mean(np.sum((c4_pts - c4_pts.mean(axis=0)) ** 2, axis=1))))
        rg_norm = rg / (len(c4_pts) ** 0.4)
    else:
        c4_step_ok, c4_step_med, rg, rg_norm = 0.0, float("nan"), float("nan"), float("nan")

    # Base centroids for stacking (|i-j|=1, dist <= 4.8 A) and long-range contacts (|i-j|>=4, dist <= 8.5 A)
    base_cents = []
    for nt in nts:
        if nt["base_atoms"]:
            base_cents.append(np.mean(list(nt["base_atoms"].values()), axis=0))
        else:
            base_cents.append(np.full(3, np.nan))
    base_cents = np.asarray(base_cents, dtype=float)
    stack_frac = 0.0
    nonlocal_contacts_per_nt = 0.0
    if len(base_cents) >= 2 and np.isfinite(base_cents).all():
        stack_d = np.linalg.norm(np.diff(base_cents, axis=0), axis=1)
        stack_frac = float(np.mean((stack_d >= 2.8) & (stack_d <= 4.8)))
        if len(base_cents) >= 5:
            diff = base_cents[:, None, :] - base_cents[None, :, :]
            dmat = np.linalg.norm(diff, axis=-1)
            ii, jj = np.triu_indices(len(base_cents), k=4)
            nonlocal_contacts_per_nt = float(np.sum(dmat[ii, jj] <= 8.5) / len(base_cents))

    gly_pass = float(np.mean([e <= BOND_TOL_A for e in gly_errs])) if gly_errs else 0.0
    o3p_pass = float(np.mean([e <= BOND_TOL_A for e in o3p_errs])) if o3p_errs else 0.0
    clash_per_100 = 100.0 * n_clashes / max(n_atoms, 1)

    return {
        "n_nt": n_nt,
        "n_atoms": n_atoms,
        "sequence": seq,
        "paired_canonical": bool(paired_ok),
        "intra_bond_pass": ib_pass,
        "intra_bond_total": ib_tot,
        "intra_bond_rate": ib_pass / max(ib_tot, 1),
        "intra_angle_pass": ia_pass,
        "intra_angle_total": ia_tot,
        "intra_angle_rate": ia_pass / max(ia_tot, 1),
        "glycosidic_pass_rate": gly_pass,
        "glycosidic_med_err_A": float(np.median(gly_errs)) if gly_errs else float("nan"),
        "o3p_pass_rate": o3p_pass,
        "o3p_med_err_A": float(np.median(o3p_errs)) if o3p_errs else float("nan"),
        "n_clashes": int(n_clashes),
        "clash_free": bool(n_clashes == 0),
        "clash_per_100_atoms": float(clash_per_100),
        "c4_step_ok_rate": c4_step_ok,
        "c4_step_med_A": c4_step_med,
        "rg_A": rg,
        "rg_norm": rg_norm,
        "base_stack_frac": stack_frac,
        "nonlocal_contacts_per_nt": nonlocal_contacts_per_nt,
        "c4_coords": c4_pts,
    }
