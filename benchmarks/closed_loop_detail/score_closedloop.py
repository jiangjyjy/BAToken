"""Compare a closed-loop reconstruction with the archived closed-loop validation assay."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ARCHIVE = {
    "validation/summary.json": "fff6a1a476954153cb643842aada4fb2108921fbac59e103ab835cf35bfac50e",
    "validation_energy/config.json": "b4a8ce4ee641452935a64f2fd2d43b9e6db4dfbc775c29b0d05f19bd7e9cfd95",
    "validation_energy/per_state.jsonl": "820961ba9b5a3dc164b38f9d8385f85ee1238d8f3a4a2e6253f9c27b9243e68e",
    "validation_energy/paired_energy.jsonl": "f5df78724c42db343c8a087714952860cf0ed3d7ad991763276b6f8f4bb91e39",
}
NEW = ("nearest", "nearest_stage", "closed_stage", "closed_flip_stage")
METRICS = {"backbone": "backbone_rmsd", "heavy": "rmsd", "sidechain": "sidechain_rmsd"}
HISTORICAL = ("new", "projected", "foldcomp")


def hashed(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if hashed(path) != expected:
        raise ValueError(f"Archive fingerprint changed: {path}")


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def indexed(rows, key="id"):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate {key}")
    return result


def dump(path, contents):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(contents, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def six_ids(table):
    if table.dtype.kind != "U" or table.ndim != 2 or table.shape[1] != 6:
        raise ValueError("Expected six author-identity columns")
    keys = [(c, int(n), i.strip(), r, a, e.upper()) for c, n, i, r, a, e in table.tolist()]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Empty or duplicate named atoms")
    return keys


def atom_map(keys, values):
    if values.shape != (len(keys), 3) or not np.isfinite(values).all():
        raise ValueError("Incomplete or nonfinite named coordinates")
    return dict(zip(keys, values, strict=True))


def candidates(args, row, methods):
    """Check identity/order against the archived decoded coordinates, including OXT."""
    from outputs35 import load_coords

    uid = row["id"]
    with np.load(args.data / (uid + ".npz"), allow_pickle=False) as source:
        keys = six_ids(source["atom_ids"])
    with np.load(args.coords / (uid + ".npz"), allow_pickle=False) as output:
        predicted = {m: atom_map(keys, output["xyz_" + m]) for m in set(methods) | {"nearest"}}
    old = row["methods"]["new"]
    path = args.prior / "validation" / old["coordinate_file"]
    verify(path, old["coordinate_sha256"])
    archive = load_coords(path)
    if set(keys) != archive.keys():
        raise ValueError(f"{uid} decoded atom identities differ from the validation assay")
    gap = float(np.abs(np.array([archive[k] for k in keys]) -
                       np.array([predicted["nearest"][k] for k in keys])).max())
    if gap >= 1e-3:
        raise ValueError(f"{uid} nearest-code baseline differs from the validation assay by {gap} Å")
    return predicted, gap


def geometry_one(row, args):
    from score import rigid_rmsd
    from val_six35 import aliases, core_ids

    uid = row["id"]
    path = args.stage / "validation_heavy_20261130_full/references" / (uid + ".npz")
    reverse = {v: k for k, v in aliases(row["chains"]).items()}
    with np.load(path, allow_pickle=False) as frozen:
        keys = [(reverse[c], n, ins, res, a, e) for c, n, ins, res, a, e in six_ids(frozen["ids"])]
        raw = atom_map(keys, frozen["xyz"])
    pred, gap = candidates(args, row, NEW)
    if set(keys) != core_ids(pred["nearest"]) or len(keys) != row["atom_counts"]["heavy"]:
        raise ValueError(f"{uid} common named non-OXT mask changed")
    keys = sorted(keys)
    results = {name: row["methods"][name]["rmsd_A"] for name in HISTORICAL}
    for m in NEW:
        measured = rigid_rmsd(raw, pred[m], keys)
        results[m] = {name: measured[col] for name, col in METRICS.items()}
    for m in METRICS:
        old, new = results["new"][m], results["nearest"][m]
        if (old is None) != (new is None) or (old is not None and abs(old - new) > 1e-4):
            raise ValueError(f"{uid} frozen {m} RMSD baseline not reproduced")
    return dict(id=uid, named_non_oxt_atoms=len(keys), nearest_max_delta_A=gap, methods=results)


def distribution(values):
    return dict(n=len(values), median=float(np.median(values)) if values else None,
                p90=float(np.quantile(values, .9)) if values else None)


def summarize_geometry(rows):
    methods = {}
    for method in (*HISTORICAL, *NEW):
        methods[method] = {m: distribution([r["methods"][method][m] for r in rows
                                            if r["methods"][method][m] is not None]) for m in METRICS}
    return dict(n=len(rows), methods=methods)


def render_geometry(summary):
    names = {"new": "archived two-stream", "projected": "archived two-stream + original geometric projection",
             "foldcomp": "Foldcomp", "nearest": "nearest code", "nearest_stage": "nearest code + intra-residue projection",
             "closed_stage": "closed loop + intra-residue projection",
             "closed_flip_stage": "closed loop + intra-residue projection + flip bit"}
    lines = ["# Reconstruction error on the same set of structures", "",
             f"The comparison includes {summary['n']} states. Each state is superimposed once on the archived list of "
             "non-OXT heavy atoms; all three columns use this superposition. Values are medians of per-state RMSD (Å).", "",
             "| Method | Backbone | Side chain | All heavy atoms |", "|---|---:|---:|---:|"]
    for method, label in names.items():
        values = [summary["methods"][method][m]["median"] for m in ("backbone", "sidechain", "heavy")]
        lines.append("| " + " | ".join([label] + ["—" if v is None else f"{v:.5f}" for v in values]) + " |")
    return "\n".join(lines) + "\n"


def energy_one(job, args):
    from energy_candidate_atoms import CandidatePDBError
    from energy_state_physics import summarize_score
    from energy_val35 import blocked, normalize, repeat_stats
    from batoken.energy.reconstruction22 import score_candidate
    import val34

    row, archived, ref_pair, side = job
    uid = row["id"]
    if any(row[k] != archived[k] for k in ("frozen_ref", "source_sha256", "pdb_id", "chains")):
        raise ValueError("Mismatched archived formal energy state " + uid)
    path = args.coords / (uid + ".npz")
    evidence = archived["microstates"]
    if evidence.get("path"):
        verify(Path(evidence["path"]), evidence["sha256"])
    reference = SimpleNamespace(id=row["frozen_ref"], pdb_id=row["pdb_id"],
                                chains=row["chains"], meta=ref_pair, role=side)
    formal, _, current, issue = val34.get_ref(reference, row["source_sha256"])
    if issue or formal is None or current != evidence:
        raise ValueError("Cannot reproduce original formal topology and fixed microstates: " + uid)
    raw = archived["methods"]["raw"]
    pred, gap = candidates(args, row, ["closed_flip_stage"])
    try:
        xyz = normalize(pred["closed_flip_stage"], formal)
    except CandidatePDBError as exc:
        score = blocked(exc.code, "candidate_input", detail=str(exc))
        second = None
    else:
        def run():
            return summarize_score(score_candidate(formal, xyz, method="closed_flip_stage"), raw)
        score = run()
        second = run() if score["finite_energy"] else None
    score.update(repeat_stats(score, second))
    item = dict(id=uid, source_sha256=row["source_sha256"], coordinates_sha256=hashed(path),
                nearest_max_delta_A=gap, raw_energy_kj_mol=raw["energy_kj_mol"], closed=score)
    if score["finite_energy"]:
        error = score["energy_kj_mol"] - raw["energy_kj_mol"]
        item.update(closed_minus_raw_kj_mol=error, closed_minus_raw_kj_mol_atom=error/raw["atom_count"])
    return item


def energy_jobs(args, geom, available):
    from val_project import EVAL_SEALS

    edir = args.prior / "validation_energy"
    state = indexed(records(edir / "per_state.jsonl"))
    all_pairs = records(edir / "paired_energy.jsonl")
    indexed(all_pairs, key="key")
    pairs = [p for p in all_pairs if p["both"]["raw"]["ok"]]
    if len(pairs) != 53 or len(all_pairs) != 1332 or len(state) != 1582:
        raise ValueError("Historical validation energy allocation changed")
    if args.smoke:
        pairs = [p for p in pairs if {p["before"], p["after"]} <= available]
    if not pairs:
        raise ValueError("No complete raw-strict pair in the closed-loop outputs")
    ids = {p[side] for p in pairs for side in ("before", "after")}
    require_coverage(ids, available)
    conf = args.stage.parent / "full_scale_20261128/formal01/eval/val_pairs.jsonl"
    verify(conf, EVAL_SEALS["val_pairs.jsonl"])
    # Choose the original canonical frozen state reference and first matching role,
    # exactly as the published validation scorer selected its atom topology.
    frozen_ref = {geom[uid]["frozen_ref"]: uid for uid in ids}
    jobs = {}
    for pair in records(conf):
        for side in ("before", "after"):
            uid = frozen_ref.get(pair[side])
            if uid and uid not in jobs:
                if not state[uid]["methods"]["raw"]["ok"]:
                    raise ValueError("Raw pair and endpoint disagree: " + uid)
                jobs[uid] = geom[uid], state[uid], pair, side
    require_coverage(ids, jobs.keys())
    return [jobs[i] for i in sorted(ids)], pairs


def summarize_pairs(rows, pairs):
    states = indexed(rows)
    details = []
    for p in pairs:
        b, a = (states[p[k]] for k in ("before", "after"))
        retain = all(s["closed"]["ok"] for s in (b, a))
        row = dict(key=p["key"], action=p["action"], before=b["id"], after=a["id"],
                   retained=retain, stable=all(s["closed"]["stable_numeric"] for s in (b, a)),
                   historical_retained={m: p["both"][m]["ok"] for m in HISTORICAL})
        if retain:
            raw = a["raw_energy_kj_mol"] - b["raw_energy_kj_mol"]
            pred = a["closed"]["energy_kj_mol"] - b["closed"]["energy_kj_mol"]
            row.update(raw_after_minus_before_kj_mol=raw, closed_after_minus_before_kj_mol=pred,
                       pair_energy_error_kj_mol=pred - raw)
        details.append(row)
    errors = [abs(r["closed_minus_raw_kj_mol_atom"]) for r in rows if r["closed"]["ok"]]
    retained = [r for r in details if r["retained"]]
    summary = dict(raw_strict_pairs=len(pairs), strict_pairs_retained=len(retained),
                   stable_pairs_retained=sum(r["stable"] for r in details),
                   unique_pair_endpoints=len(rows), strict_endpoints_retained=sum(r["closed"]["ok"] for r in rows),
                   endpoint_abs_closed_minus_raw_kj_mol_atom=distribution(errors),
                   abs_pair_energy_error_kj_mol=distribution([abs(r["pair_energy_error_kj_mol"]) for r in retained]),
                   historical_pairs_retained={m: sum(r["historical_retained"][m] for r in details)
                                              for m in HISTORICAL},
                   failure_reasons=dict(Counter(r["closed"]["reason"] for r in rows if not r["closed"]["ok"])))
    return details, summary


def render_energy(summary):
    count = summary["raw_strict_pairs"]
    lines = ["# Closed-loop energy check on originally scorable structure pairs", "",
             f"The denominator is the {count} pairs whose original before and after states both pass strictly, "
             f"covering {summary['unique_pair_endpoints']} deduplicated endpoints.", "",
             "| Method | Both states pass strictly |", "|---|---:|"]
    for m, label in zip(HISTORICAL, ("archived two-stream", "archived two-stream + original geometric projection",
                                     "Foldcomp"), strict=True):
        lines.append(f"| {label} | {summary['historical_pairs_retained'][m]}/{count} |")
    lines.extend([f"| closed loop + intra-residue projection + flip bit | {summary['strict_pairs_retained']}/{count} |", "",
                  f"In an independent recomputation, {summary['stable_pairs_retained']} pairs have both states passing "
                  "strictly and within the original numerical-drift threshold."])
    for key, label in (("endpoint_abs_closed_minus_raw_kj_mol_atom",
                        "Absolute difference between single-state reconstructed and original potential energy (kJ/mol/atom)"),
                       ("abs_pair_energy_error_kj_mol",
                        "Absolute reconstruction error of the before/after potential-energy difference (kJ/mol)")):
        d = summary[key]
        if d["n"]:
            lines.extend(["", f"{label}: median {d['median']:.5g}, P90 {d['p90']:.5g} over {d['n']} strictly passing samples."])
    lines.extend(["", "The per-state ledger keeps potential energies and the first failure reason; the per-pair ledger keeps "
                  "signed energy differences and errors. Before/after states with different chemical compositions are "
                  "computed on their own frozen topologies; the difference only compares the fixed-conformation potential "
                  "energies given by the reconstructed and the original coordinates."])
    return "\n".join(lines) + "\n"


def require_coverage(required, available):
    missing = sorted(set(required) - set(available))
    if missing:
        raise ValueError(f"{len(missing)} required states missing, beginning with {missing[:5]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["geometry", "energy"])
    for opt in ("stage", "data", "coords", "out"):
        parser.add_argument("--" + opt, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("workers must be 1–32")
    args.stage = args.stage.resolve()
    args.prior = args.stage / "projection35_20261201/formal01"
    args.out.mkdir(parents=True, exist_ok=True)
    for name, digest in ARCHIVE.items():
        verify(args.prior / name, digest)
    config = json.loads((args.prior / "validation_energy/config.json").read_text())
    ledger = args.prior / "validation/per_state.jsonl"
    verify(ledger, config["inputs"][str(ledger)])
    geom = indexed(records(ledger))
    available = {p.stem for p in args.coords.glob("*.npz")}
    ctx = multiprocessing.get_context("spawn")
    if args.mode == "geometry":
        common = [r for r in geom.values() if all(x["rmsd_ok"] for x in r["methods"].values())]
        if len(common) != 791 or len(geom) != 1582:
            raise ValueError("Historical common cohort changed")
        if args.smoke:
            common = [r for r in common if r["id"] in available]
        if not common:
            raise ValueError("No common validation state present in the closed-loop outputs")
        require_coverage({r["id"] for r in common}, available)
        with ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
            rows = list(pool.map(partial(geometry_one, args=args), common))
        summary = summarize_geometry(rows)
        dump(args.out / "geometry_per_state.json", rows)
    else:
        import openmm
        import energy_state_physics
        import energy_candidate_atoms
        import energy_val35
        import val34
        from energy_val35 import init
        from batoken.energy import raw_reference, reconstruction22
        if os.environ.get("OPENMM_CPU_THREADS") != "1" or openmm.__version__ != config["openmm"]:
            raise ValueError("The formal assay requires the archived OpenMM version and one CPU thread")
        for mod in (energy_state_physics, energy_candidate_atoms, val34, raw_reference, reconstruction22):
            verify(Path(mod.__file__), config["code"][mod.__name__])
        verify(Path(energy_val35.__file__), config["code"]["energy_val35.py"])
        cif = args.stage.parent.parent / "worldrna_full13_20261101/work_full/mmcif"
        if energy_state_physics.preparer(str(cif), "CPU").protocol_fingerprint != config["forcefield_sha256"]:
            raise ValueError("The archived force-field protocol no longer matches the active environment")
        jobs, pairs = energy_jobs(args, geom, available)
        with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init, initargs=(args.stage,)) as pool:
            rows = []
            for row in pool.map(partial(energy_one, args=args), jobs):
                rows.append(row)
                print(f"OpenMM {len(rows)}/{len(jobs)} {row['id']} strict={row['closed']['ok']}", flush=True)
        details, summary = summarize_pairs(rows, pairs)
        dump(args.out / "energy_per_state.json", rows)
        dump(args.out / "energy_per_pair.json", details)
    summary.update(smoke=args.smoke, source_validation_ledger_sha256=hashed(ledger), prior_sha256=ARCHIVE,
                   score_script_sha256=hashed(Path(__file__)))
    dump(args.out / (args.mode + "_summary.json"), summary)
    report = render_geometry(summary) if args.mode == "geometry" else render_energy(summary)
    if args.smoke:
        report = report.replace("\n\n", "\n\nThis page is a small-sample pipeline check (smoke run).\n\n", 1)
    (args.out / (args.mode + ".md")).write_text(report)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
