# -*- coding: utf-8 -*-
"""
run_closedloop.py -- command-line entry point for the closed-loop detail-code experiments

  python run_closedloop.py check  --data DIR --codebooks codebooks.npy
  python run_closedloop.py tune   --data DIR --codebooks codebooks.npy --limit 100
  python run_closedloop.py run    --data DIR --codebooks codebooks.npy --out OUT
  python run_closedloop.py decode --data DIR --codebooks codebooks.npy --codes CODES --out OUT

DIR contains one NPZ file per structure; the fields are described in the README in this directory.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")     # one thread per process; parallelism comes from --workers

import argparse
import csv
import glob
import json
import multiprocessing as mp
import sys
import time
from dataclasses import asdict

import numpy as np

import batoken_cl as tc

SETTINGS = [
    ("base", "base bitstream"),
    ("nearest", "nearest code (existing two-stream)"),
    ("nearest_stage", "nearest code + intra-residue projection"),
    ("penalty", "joint selection with penalty (baseline)"),
    ("closed_stage", "closed-loop selection + intra-residue projection"),
    ("closed_flip_stage", "closed loop + flip bit + intra-residue projection"),
]
COUNT_KEYS = ["sc_bond_bad_0.05", "sc_angle_bad_10", "strict_bond_fail",
              "angle_lt_35", "chiral_mismatch"]
MEDIAN_KEYS = ["rmsd_bb", "rmsd_sc", "rmsd_heavy", "sc_bond_dev_max",
               "sc_angle_dev_max", "bond_strain"]

_CB = None


def _init(cb_path):
    global _CB
    _CB = np.load(cb_path).astype(np.float64)


def list_files(data, limit=0):
    files = sorted(glob.glob(os.path.join(data, "*.npz")))
    if not files:
        sys.exit(f"no .npz files in {data}")
    return files[:limit] if limit else files


def cfg_from_args(a) -> tc.StageConfig:
    return tc.StageConfig(angle_window_deg=a.angle_window, planar_window_deg=a.planar_window,
                          ring_para_tol=a.ring_para_tol, bond_tol=a.bond_tol,
                          angle_weight=a.angle_weight, iters=a.iters)


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
def _run_one(job):
    path, cfg_dict, opts = job
    cfg = tc.StageConfig(**cfg_dict)
    t0 = time.time()
    try:
        S = tc.load_structure(path)
        tc.validate_structure(S, _CB)
        if S.true is None:
            return {"name": S.name, "error": "missing true_xyz"}
        blind = tc.load_structure(path, with_truth=False)   # decoding uses only this copy
        units, info = tc.build_units(blind, cfg)
        res, coords = {}, {}

        def put(key, xyz):
            res[key] = tc.evaluate(xyz, S)
            coords["xyz_" + key] = xyz.astype(np.float32)

        put("base", S.coarse)
        near = tc.encode(S, _CB, cfg, "nearest")
        put("nearest", tc.decode(blind, _CB, near.codes, None, cfg, stage=False))
        put("nearest_stage", tc.decode(blind, _CB, near.codes, None, cfg, units=units))
        if opts["penalty"]:
            pen = tc.encode(S, _CB, cfg, "penalty", sweeps=opts["sweeps"], units=units)
            put("penalty", tc.decode(blind, _CB, pen.codes, None, cfg, stage=False))
        enc = tc.encode(S, _CB, cfg, "closed", allow_flip=opts["flip"],
                        sweeps=opts["sweeps"], units=units)
        clo = enc.noflip if opts["flip"] else enc
        dec = tc.decode(blind, _CB, clo.codes, clo.flip, cfg, units=units)
        put("closed_stage", dec)
        extra = {"codes_changed": clo.n_changed, "n_coded": int((S.group >= 0).sum()),
                 "decode_gap": float(np.abs(dec - clo.xyz).max())}
        coords.update(codes_nearest=near.codes, codes_closed=clo.codes)
        if opts["flip"]:
            dec = tc.decode(blind, _CB, enc.codes, enc.flip, cfg, units=units)
            put("closed_flip_stage", dec)
            extra["flips"] = int(enc.flip.sum())
            extra["decode_gap"] = max(extra["decode_gap"],
                                      float(np.abs(dec - enc.xyz).max()))
            coords.update(codes_closed_flip=enc.codes, flip_closed_flip=enc.flip)
        if opts["coords_dir"]:
            np.savez_compressed(os.path.join(opts["coords_dir"], S.name + ".npz"), **coords)
        return {"name": S.name, "n_atoms": S.n_atoms, "n_res": S.n_res, "res": res,
                "extra": extra, "info": info, "sec": time.time() - t0}
    except Exception as e:                      # one failing structure does not abort the batch
        return {"name": os.path.basename(path), "error": f"{type(e).__name__}: {e}"}


def summarize(rows, keys):
    lines = ["| Setting | Backbone RMSD | Side-chain RMSD | Heavy-atom RMSD | SC bond dev >0.05 Å | "
             "SC angle dev >10° | Generic bond check failed | Chirality mismatch | Bond strain Å² |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    stats = {}
    for key, label in SETTINGS:
        if key not in keys:
            continue
        rs = [r["res"][key] for r in rows]
        med = {k: float(np.median([x[k] for x in rs])) for k in MEDIAN_KEYS if k in rs[0]}
        tot = {k: int(sum(x.get(k, 0) for x in rs)) for k in COUNT_KEYS}
        n_bond = int(sum(x.get("sc_bonds", 0) for x in rs))
        stats[key] = {"median": med, "total": tot, "sc_bonds": n_bond}
        lines.append(f"| {label} | {med['rmsd_bb']:.4f} | {med['rmsd_sc']:.4f} | "
                     f"{med['rmsd_heavy']:.4f} | {tot['sc_bond_bad_0.05']}/{n_bond} | "
                     f"{tot['sc_angle_bad_10']} | {tot['strict_bond_fail']} | "
                     f"{tot['chiral_mismatch']} | {med.get('bond_strain', float('nan')):.4f} |")
    return "\n".join(lines), stats


def cmd_run(a):
    files = list_files(a.data, a.limit)
    os.makedirs(a.out, exist_ok=True)
    coords_dir = ""
    if a.save_coords:
        coords_dir = os.path.join(a.out, "coords")
        os.makedirs(coords_dir, exist_ok=True)
    cfg = cfg_from_args(a)
    opts = {"penalty": a.with_penalty, "flip": not a.no_flip, "sweeps": a.sweeps,
            "coords_dir": coords_dir}
    jobs = [(f, asdict(cfg), opts) for f in files]
    t0 = time.time()
    rows, errors = [], []
    with mp.Pool(a.workers, initializer=_init, initargs=(a.codebooks,)) as pool:
        for i, r in enumerate(pool.imap_unordered(_run_one, jobs), 1):
            (errors if "error" in r else rows).append(r)
            if i % max(1, len(jobs) // 20) == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  elapsed {time.time() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: r["name"])
    if not rows:
        sys.exit("no structure was processed successfully: " + "; ".join(e["error"] for e in errors[:3]))
    keys = list(rows[0]["res"].keys())

    with open(os.path.join(a.out, "per_structure.csv"), "w", newline="",
              encoding="utf-8") as f:
        cols = sorted({k for r in rows for v in r["res"].values() for k in v})
        w = csv.writer(f)
        w.writerow(["name", "n_atoms", "n_res", "setting"] + cols)
        for r in rows:
            for key in keys:
                w.writerow([r["name"], r["n_atoms"], r["n_res"], key] +
                           [r["res"][key].get(c, "") for c in cols])

    table, stats = summarize(rows, keys)
    paired = {}
    if "closed_stage" in keys:
        d = np.array([r["res"]["closed_stage"]["rmsd_sc"] -
                      r["res"]["nearest_stage"]["rmsd_sc"] for r in rows])
        paired = {"closed_better": int((d < 0).sum()), "tied": int((d == 0).sum()),
                  "closed_worse": int((d > 0).sum())}
    changed = sum(r["extra"]["codes_changed"] for r in rows)
    coded = sum(r["extra"]["n_coded"] for r in rows)
    flips = sum(r["extra"].get("flips", 0) for r in rows)
    info = {k: sum(r["info"].get(k, 0) for r in rows) for k in rows[0]["info"]}
    n_res = sum(r["n_res"] for r in rows)
    sec = sum(r["sec"] for r in rows)
    notes = [
        f"{len(rows)} structures ({len(errors)} failed), {n_res} residues; RMSD values are per-structure medians (Å), counts are totals.",
        f"The closed loop changed {changed}/{coded} codes relative to the nearest codes ({100 * changed / max(coded, 1):.1f}%).",
    ]
    if paired:
        notes.append(f"Paired per-structure side-chain RMSD (closed loop + projection vs nearest code + projection): "
                     f"better {paired['closed_better']}, tied {paired['tied']}, worse {paired['closed_worse']}.")
    if not a.no_flip:
        notes.append(f"Residues with the flip bit set: {flips}.")
    gap = max(r["extra"]["decode_gap"] for r in rows)
    notes.append(f"Max difference between the blind decode (no experimental coordinates) and the encoder's expected coordinates: {gap:.1e} Å (should be close to 0).")
    notes.append(f"Aromatic para constraints: {info.get('ring_para', 0)}; angles skipped for a missing bond length: "
                 f"{info.get('angles_without_bond_len', 0)}; oversized units: {info.get('oversized_units', 0)}.")
    notes.append(f"Total single-core time {sec:.0f} s, {1000 * sec / max(n_res, 1):.1f} ms per residue on average.")
    text = "# Closed-loop detail-code experiment summary\n\n" + table + "\n\n" + "\n".join("- " + n for n in notes) + "\n"
    if errors:
        text += "\n## Failed structures\n\n" + "\n".join(f"- {e['name']}: {e['error']}" for e in errors) + "\n"
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": asdict(cfg), "n_structures": len(rows), "stats": stats,
                   "paired_rmsd_sc": paired, "codes_changed": changed, "n_coded": coded,
                   "flips": flips, "decode_gap": gap, "info": info, "errors": errors},
                  f, ensure_ascii=False, indent=1)
    print("\n" + text)
    print(f"Results written to {a.out}/")


# --------------------------------------------------------------------------
# check
# --------------------------------------------------------------------------
def _check_one(path):
    try:
        S = tc.load_structure(path)
        tc.validate_structure(S, _CB)
        out = {"name": S.name, "n_atoms": S.n_atoms}
        if S.true is None:
            out["error"] = "missing true_xyz"
            return out
        near = tc.nearest_codes(S, _CB)
        coded = S.group >= 0
        if S.codes_ref is not None:
            out["code_agree"] = [int((near[coded] == S.codes_ref[coded]).sum()),
                                 int(coded.sum())]
        if S.decoded_ref is not None:
            codes = S.codes_ref if S.codes_ref is not None else near
            raw = tc.decode_raw(S, _CB, codes)
            out["decode_diff"] = float(np.abs(raw - S.decoded_ref).max())
            St = tc.Structure(**{**S.__dict__, "frame_R": S.frame_R.transpose(0, 2, 1)})
            out["decode_diff_T"] = float(np.abs(tc.decode_raw(St, _CB, codes)
                                                - S.decoded_ref).max())
        d = tc.diagnose(S, _CB)
        out["sat"] = d["saturation"]
        out["sym"] = [d["sym_residues"], d["flip_suspects"]]
        mob = S.mobile_mask()
        if "true_angle_dev" in d:
            side = mob[S.angles[:, 0]] | mob[S.angles[:, 2]]
            out["angle_dev"] = d["true_angle_dev"][side].astype(np.float32)
        if "true_bond_dev" in d:
            side = mob[S.bonds[:, 0]] | mob[S.bonds[:, 1]]
            out["bond_dev"] = d["true_bond_dev"][side].astype(np.float32)
        out["has_names"] = S.atom_name is not None and S.res_name is not None
        out["has_element"] = S.element is not None
        return out
    except Exception as e:
        return {"name": os.path.basename(path), "error": f"{type(e).__name__}: {e}"}


def cmd_check(a):
    files = list_files(a.data, a.limit)
    with mp.Pool(a.workers, initializer=_init, initargs=(a.codebooks,)) as pool:
        rows = pool.map(_check_one, files)
    bad = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    print(f"{len(rows)} structures: {len(ok)} passed the format check, {len(bad)} failed")
    for r in bad[:10]:
        print(f"  ✗ {r['name']}: {r['error']}")
    if not ok:
        sys.exit(1)
    if not all(r["has_names"] for r in ok):
        print("Note: some structures lack atom_name / res_name; the narrow planar-group window, aromatic para constraints and flip bits will not be enabled.")
    if not all(r["has_element"] for r in ok):
        print("Note: some structures lack element; the generic bond-length check (0.65–1.45x the sum of covalent radii) will not be reported.")

    ag = [r["code_agree"] for r in ok if "code_agree" in r]
    if ag:
        n, tot = sum(x[0] for x in ag), sum(x[1] for x in ag)
        print(f"\n[1] Nearest-code reproduction: {n}/{tot} ({100 * n / max(tot, 1):.2f}%) agree with codes_ref. "
              "This should be close to 100%; otherwise check the export of frame_R, group and the codebooks first.")
    else:
        print("\n[1] No codes_ref; skipping the nearest-code reproduction check. Exporting it is recommended: it is the most direct interface check.")
    dd = [r for r in ok if "decode_diff" in r]
    if dd:
        m, mt = max(r["decode_diff"] for r in dd), max(r["decode_diff_T"] for r in dd)
        print(f"[2] Decoder reproduction: max coordinate difference from decoded_ref {m:.2e} Å (should be below 1e-3).")
        if m > 1e-3 and mt < 1e-3:
            print("    The transposed frame_R matches: the exported matrices are global -> local; transpose them and export again.")
    else:
        print("[2] No decoded_ref; skipping the decoder reproduction check.")

    print("\n[3] Codebook saturation (atoms whose true offset exceeds the group's maximum codebook radius)")
    print("    grp  max_r Å     atoms  saturated   share of nearest-code squared error from saturated atoms")
    sat = {}
    for r in ok:
        for g, v in r["sat"].items():
            acc = sat.setdefault(int(g), [0, 0, 0.0, 0.0])
            for i in range(4):
                acc[i] += v[i]
    cb = np.load(a.codebooks)
    for g in sorted(sat):
        n, o, e, eo = sat[g]
        rmax = float(np.linalg.norm(cb[g], axis=1).max())
        print(f"    {g:<4d} {rmax:8.3f}  {n:8d}   {100 * o / max(n, 1):6.2f}%   {100 * eo / max(e, 1e-12):6.1f}%")

    ns, nf = sum(r["sym"][0] for r in ok), sum(r["sym"][1] for r in ok)
    print(f"\n[4] {ns} symmetric residues, of which {nf} are suspected flips ({100 * nf / max(ns, 1):.2f}%). "
          "Criterion: swapping the equivalent atoms reduces the nearest-code squared error to less than half.")
    for key, unit, label in [("bond_dev", "Å", "bond lengths"), ("angle_dev", "°", "bond angles")]:
        arr = [r[key] for r in ok if key in r and r[key].size]
        if arr:
            x = np.concatenate(arr)
            q = np.percentile(x, [50, 90, 95, 99])
            print(f"[5] Deviation of experimental side-chain {label} from their targets: median {q[0]:.3f}{unit}, "
                  f"90% {q[1]:.3f}{unit}, 95% {q[2]:.3f}{unit}, 99% {q[3]:.3f}{unit}")
    print("    Start with a bond-angle window near the 90th percentile, then confirm it with the tune subcommand.")


# --------------------------------------------------------------------------
# tune
# --------------------------------------------------------------------------
def _tune_one(job):
    path, cfg_dict, sweeps = job
    try:
        cfg = tc.StageConfig(**cfg_dict)
        S = tc.load_structure(path)
        units, _ = tc.build_units(S, cfg)
        e = tc.encode(S, _CB, cfg, "closed", sweeps=sweeps, units=units)
        return tc.evaluate(e.xyz, S)
    except Exception:
        return None


def cmd_tune(a):
    files = list_files(a.data, a.limit)
    base = cfg_from_args(a)
    grid = [(aw, pw) for aw in a.angle_windows for pw in a.planar_windows]
    print(f"Scanning {len(grid)} window settings on {len(files)} structures (closed-loop selection + intra-residue projection)\n")
    print("  angle_w°  planar_w°   SC RMSD   heavy RMSD  bond>0.05Å  angle>10°  max angle dev°")
    with mp.Pool(a.workers, initializer=_init, initargs=(a.codebooks,)) as pool:
        for aw, pw in grid:
            cfg = asdict(base)
            cfg.update(angle_window_deg=aw, planar_window_deg=pw)
            rs = [r for r in pool.map(_tune_one, [(f, cfg, a.sweeps) for f in files]) if r]
            med = lambda k: float(np.median([r[k] for r in rs]))
            tot = lambda k: int(sum(r[k] for r in rs))
            print(f"  {aw:8.1f}  {pw:8.1f}   {med('rmsd_sc'):8.4f}   {med('rmsd_heavy'):9.4f}   "
                  f"{tot('sc_bond_bad_0.05'):9d}   {tot('sc_angle_bad_10'):7d}   "
                  f"{max(r['sc_angle_dev_max'] for r in rs):10.2f}", flush=True)
    print("\nA window that is too narrow erases genuine bond-angle variation; one that is too wide lets the projection "
          "absorb less quantization error and increases angle deviations, so RMSD is usually lowest somewhere in between. "
          "Choose the window on a development set only and freeze it afterwards.")


# --------------------------------------------------------------------------
# decode
# --------------------------------------------------------------------------
def cmd_decode(a):
    """Reconstruct coordinates from codes without reading experimental coordinates. Used for the predicted output of detail head D."""
    _init(a.codebooks)
    cfg = cfg_from_args(a)
    os.makedirs(a.out, exist_ok=True)
    n = 0
    for path in list_files(a.data, a.limit):
        S = tc.load_structure(path, with_truth=False)
        cpath = os.path.join(a.codes, S.name + ".npz")
        if not os.path.exists(cpath):
            print(f"  skipping {S.name}: {cpath} not found")
            continue
        z = np.load(cpath)
        flip = z[a.flip_key] if a.flip_key in z.files else None
        xyz = tc.decode(S, _CB, z[a.codes_key].astype(np.int64), flip, cfg,
                        stage=not a.no_stage)
        np.savez_compressed(os.path.join(a.out, S.name + ".npz"),
                            xyz=xyz.astype(np.float32))
        n += 1
    print(f"Decoded {n} structures -> {a.out}/")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--data", required=True, help="directory containing the NPZ files")
        p.add_argument("--codebooks", required=True, help="codebooks .npy file of shape (G,K,3)")
        p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
        p.add_argument("--limit", type=int, default=0, help="process only the first N files; 0 means all")

    def stage(p):
        p.add_argument("--angle-window", type=float, default=3.0)
        p.add_argument("--planar-window", type=float, default=1.5)
        p.add_argument("--ring-para-tol", type=float, default=0.04)
        p.add_argument("--bond-tol", type=float, default=0.0)
        p.add_argument("--angle-weight", type=float, default=0.3)
        p.add_argument("--iters", type=int, default=12)

    p = sub.add_parser("check", help="check the export format and run saturation / flip diagnostics")
    common(p); p.set_defaults(func=cmd_check)

    p = sub.add_parser("run", help="compare all settings and write a summary")
    common(p); stage(p)
    p.add_argument("--out", required=True)
    p.add_argument("--sweeps", type=int, default=3)
    p.add_argument("--no-flip", action="store_true", help="do not evaluate the flip bit")
    p.add_argument("--with-penalty", action="store_true", help="also evaluate joint code selection with penalty terms")
    p.add_argument("--save-coords", action="store_true", help="save coordinates and codes for each setting")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("tune", help="scan bond-angle windows on a development set")
    common(p); stage(p)
    p.add_argument("--sweeps", type=int, default=3)
    p.add_argument("--angle-windows", type=float, nargs="+", default=[1.5, 3.0, 5.0, 180.0])
    p.add_argument("--planar-windows", type=float, nargs="+", default=[1.5])
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("decode", help="reconstruct coordinates from codes (does not read experimental coordinates)")
    common(p); stage(p)
    p.add_argument("--codes", required=True, help="directory of code files, one NPZ per structure with the same file name")
    p.add_argument("--codes-key", default="codes_closed_flip")
    p.add_argument("--flip-key", default="flip_closed_flip")
    p.add_argument("--no-stage", action="store_true")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_decode)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
