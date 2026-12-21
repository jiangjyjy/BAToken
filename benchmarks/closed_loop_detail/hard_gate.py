"""Machine-readable gates for the unmodified closed-loop experiment commands."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import run_closedloop as cli
import numpy as np
import batoken_cl as tc


def selected(args):
    files = sorted(Path(args.data).glob("*.npz"))
    if getattr(args, "limit", 0):
        files = files[:args.limit]
    if len(files) != args.expect or not files:
        raise ValueError(f"{args.data}: expected {args.expect} input states, found {len(files)}")
    return files


def write_report(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def check(args):
    files = selected(args)
    book = np.load(args.codebooks, allow_pickle=False)
    if book.ndim != 3 or book.shape[1:] != (64, 3) or not np.isfinite(book).all():
        raise ValueError("A finite (G,64,3) codebook is required")
    with mp.Pool(args.workers, initializer=cli._init, initargs=(args.codebooks,)) as pool:
        rows = pool.map(cli._check_one, files)
    problems = []
    details = []
    group_sums = {}
    total_match = total_coded = sym_count = suspect_count = 0
    maximum = 0.0
    for row in rows:
        name = row["name"]
        if row.get("error"):
            problems.append(f'{name}: {row["error"]}')
            continue
        if not (row["has_element"] and row["has_names"]):
            problems.append(f"{name}: expected atom names, residue names and elements")
        if "code_agree" not in row or "decode_diff" not in row:
            problems.append(f"{name}: missing codes_ref or decoded_ref")
            continue
        match, coded = row["code_agree"]
        diff = row["decode_diff"]
        if coded == 0 or not np.isfinite(diff) or diff >= 1e-3:
            problems.append(f"{name}: coded={coded}, max_abs_decoder_delta_A={diff}")
        if np.isfinite(diff):
            maximum = max(maximum, diff)
        details.append({"name": name, "coded_atoms": coded, "matching_codes": match,
                        "max_abs_decoder_delta_A": diff if np.isfinite(diff) else None})
        total_match += match
        total_coded += coded
        sym_count += row["sym"][0]
        suspect_count += row["sym"][1]
        for group, values in row["sat"].items():
            if group not in group_sums:
                group_sums[group] = np.zeros(4, dtype=np.float64)
            group_sums[group] += values
    agreement = total_match / total_coded if total_coded else 0.0
    if agreement < args.min_code_agreement:
        problems.append(f"code agreement {agreement:.9f} below limit {args.min_code_agreement}")
    saturation = []
    for group, sums in sorted(group_sums.items()):
        count, over, sse, over_sse = sums
        saturation.append({"group": int(group), "max_radius_A": float(np.linalg.norm(
            book[group], axis=1).max()), "atoms": int(count), "saturated_atoms": int(over),
            "saturated_fraction": float(over/count), "total_squared_error_A2": float(sse),
            "saturated_squared_error_A2": float(over_sse),
            "saturated_share_of_squared_error": float(over_sse/sse) if sse else None})
    quantiles = {}
    for key in ["bond_dev", "angle_dev"]:
        values = [r[key] for r in rows if key in r and len(r[key])]
        if values:
            quantiles[key] = dict(zip(["p50", "p90", "p95", "p99"],
                                      np.percentile(np.concatenate(values), [50,90,95,99]).tolist()))
    result = {"passed": not problems, "n_inputs": len(files), "n_with_references": len(details),
              "codebook_sha256": hashlib.sha256(Path(args.codebooks).read_bytes()).hexdigest(),
              "matching_codes": total_match, "coded_atoms": total_coded, "code_agreement": agreement,
              "min_code_agreement": args.min_code_agreement, "max_abs_decoder_delta_A": maximum,
              "saturation": saturation, "symmetric_residues": sym_count, "suspected_flips": suspect_count,
              "truth_deviation_quantiles": quantiles, "structures": details, "errors": problems}
    write_report(args.out, result)
    print(f"check {len(details)}/{len(files)} states with references; code agreement "
          f"{agreement:.8%}, max decoder coordinate delta {maximum:.3g} A; {args.out}", flush=True)
    if problems:
        raise ValueError("; ".join(problems[:8]))


def tune_one(job):
    path, config, sweeps = job
    try:
        structure = tc.load_structure(path)
        cfg = tc.StageConfig(**config)
        units, _ = tc.build_units(structure, cfg)
        result = tc.encode(structure, cli._CB, cfg, "closed", sweeps=sweeps, units=units)
        metrics = tc.evaluate(result.xyz, structure)
        # The historical common-state benchmark excludes OXT before its rigid fit.
        names = np.char.strip(structure.atom_name.astype(str))
        elements = np.char.upper(np.char.strip(structure.element.astype(str)))
        heavy = (names != "OXT") & ~np.isin(elements, ["H", "D", "T"])
        target = structure.true[heavy]
        fitted = tc.kabsch_align(result.xyz[heavy], target)
        squared_errors = ((fitted - target) ** 2).sum(axis=1)
        sidechains = ~structure.is_backbone[heavy]
        if not sidechains.any():
            raise ValueError("no sidechain atoms in development structure")
        metrics["rmsd_sc"] = float(np.sqrt(squared_errors[sidechains].mean()))
        metrics["rmsd_heavy"] = float(np.sqrt(squared_errors.mean()))
        return metrics
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def tune(args):
    files = selected(args)
    entries = []
    with mp.Pool(args.workers, initializer=cli._init, initargs=(args.codebooks,)) as pool:
        for aw in args.angle_windows:
            cfg = asdict(tc.StageConfig(angle_window_deg=aw, planar_window_deg=args.planar_window))
            jobs = [(f, cfg, args.sweeps) for f in files]
            metrics = pool.map(tune_one, jobs)
            failed = {f.stem: m.get("error", "nonfinite tuning metric")
                      for f, m in zip(files, metrics) if "error" in m or not all(
                          np.isfinite(m[key]) for key in ("rmsd_sc", "rmsd_heavy", "sc_angle_dev_max"))}
            if failed:
                write_report(args.out, {"passed": False, "angle_window_tested": aw,
                                        "failed_or_nonfinite": failed, "completed_grid_rows": entries})
                raise ValueError(f"tune failed for {len(failed)} states at {aw} degrees: {list(failed.items())[:8]}")
            entry = {"angle_window": aw, "planar_window": args.planar_window, "n_states": len(metrics),
                     "median_rmsd_sc": float(np.median([m["rmsd_sc"] for m in metrics])),
                     "median_rmsd_heavy": float(np.median([m["rmsd_heavy"] for m in metrics])),
                     "sc_bond_bad_0.05": sum(m["sc_bond_bad_0.05"] for m in metrics),
                     "sc_angle_bad_10": sum(m["sc_angle_bad_10"] for m in metrics),
                     "max_sc_angle_dev_deg": max(m["sc_angle_dev_max"] for m in metrics)}
            entries.append(entry)
            print(json.dumps(entry, ensure_ascii=False), flush=True)
    winner = min(entries, key=lambda item: (item["median_rmsd_sc"], item["median_rmsd_heavy"],
                                            item["angle_window"]))
    cfg = tc.StageConfig(angle_window_deg=winner["angle_window"], planar_window_deg=winner["planar_window"])
    write_report(args.out, {"passed": True, "angle_window": winner["angle_window"],
                            "planar_window": winner["planar_window"], "sweeps": args.sweeps,
                            "stage_config": asdict(cfg), "selection": "min median sidechain RMSD; "
                            "ties: min median heavy RMSD, then smaller angle window; "
                            "single all-heavy fit excluding OXT for both RMSDs",
                            "codebook_sha256": hashlib.sha256(Path(args.codebooks).read_bytes()).hexdigest(),
                            "development_states": [f.stem for f in files], "grid": entries})
    print(f"frozen angle window {winner['angle_window']} degrees; {args.out}", flush=True)


def verify(args):
    files = selected(args)
    out = Path(args.out_dir)
    summary = json.loads((out / "summary.json").read_text())
    frozen = json.loads(Path(args.frozen).read_text())
    if not frozen.get("passed") or summary["config"] != frozen["stage_config"]:
        raise ValueError("run config differs from frozen development selection")
    if summary["n_structures"] != len(files) or summary["errors"]:
        raise ValueError(f'incomplete run: {summary["n_structures"]} states, {summary["errors"][:5]}')
    if not np.isfinite(summary["decode_gap"]) or summary["decode_gap"] >= 1e-6:
        raise ValueError(f'encoder/blind decoder delta {summary["decode_gap"]}')
    required = {"base", "nearest", "nearest_stage", "closed_stage", "closed_flip_stage"}
    settings = set(summary["stats"])
    if not required <= settings:
        raise ValueError(f"missing settings {required - settings}")
    counts = Counter()
    with (out / "per_structure.csv").open() as f:
        for row in csv.DictReader(f):
            if not np.isfinite([float(row[k]) for k in ("rmsd_bb", "rmsd_sc", "rmsd_heavy")]).all():
                raise ValueError(f"nonfinite RMSD for {row['name']} {row['setting']}")
            counts[row["name"], row["setting"]] += 1
    expected = Counter((f.stem, method) for f in files for method in settings)
    if counts != expected:
        raise ValueError("per_structure.csv names, methods or counts disagree with the input set")
    coords = out / "coords"
    if set(p.stem for p in coords.glob("*.npz")) != set(p.stem for p in files):
        raise ValueError("saved coordinate filenames disagree with the input set")
    for path in files:
        with np.load(coords / path.name, allow_pickle=False) as decoded, np.load(path, allow_pickle=False) as original:
            backbone = original["is_backbone"].astype(bool)
            ref = decoded["xyz_nearest"]
            if ref.shape != (len(backbone),3) or not np.isfinite(ref).all():
                raise ValueError(f"{path.stem}: invalid nearest coordinates")
            for setting in ("nearest_stage", "closed_stage", "closed_flip_stage"):
                xyz = decoded["xyz_" + setting]
                if xyz.shape != ref.shape or not np.isfinite(xyz).all() or not np.array_equal(xyz[backbone], ref[backbone]):
                    raise ValueError(f"{path.stem}: invalid coordinates or changed backbone for {setting}")
    result = {"passed": True, "verified_states": len(files), "settings": sorted(settings),
              "decode_gap_A": summary["decode_gap"], "saved_backbone_identical": True}
    write_report(out / "verification.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    for name, fn in [("check", check), ("tune", tune), ("verify", verify)]:
        p = subs.add_parser(name)
        p.set_defaults(function=fn)
        p.add_argument("--data", required=True)
        p.add_argument("--expect", required=True, type=int)
        if name != "verify":
            p.add_argument("--workers", type=int, required=True)
            p.add_argument("--codebooks", required=True)
            p.add_argument("--out", required=True)
        if name == "check":
            p.add_argument("--min-code-agreement", type=float, default=0.9999)
        elif name == "tune":
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--angle-windows", nargs="+", type=float, default=[1.5, 3., 5., 180.])
            p.add_argument("--planar-window", type=float, default=1.5)
            p.add_argument("--sweeps", type=int, default=3)
        else:
            p.add_argument("--out-dir", required=True)
            p.add_argument("--frozen", required=True)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
