"""Frozen Table 12 native-backbone and completed-heavy-atom two-run assay."""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("rigid", "fixer")
METHODS = ("native", *ARMS)
BB3 = ("N", "CA", "C")
SECONDARY = {"N", "CA", "C", "O", "OXT"}
FINGERPRINT = "b756023442132b2083c3075cfbeb09f4b25be8e1fa2fce8a92a9ca80eb37dce7"
ROSTER = "5d4633d470bbece494a7f27d1d998252c3f6ebe5905273bed34bf910559f59d1"
INPUT_MANIFEST = "da13fd1ecfe07d2800c11745cf6f1bb179ad7f1432ef6b993811ac138ed75b90"
SCORER_FILE = "25d43366534a9ba5595779eba687098cf5dc8a430fe153db23644b3b6ed54206"


def save(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def aligned_rmsd(original, decoded):
    if len(original) == 0:
        return None
    original, decoded = map(lambda v: np.asarray(v, dtype=np.float64), (original, decoded))
    if original.shape != decoded.shape or original.shape[1] != 3 or not np.isfinite(decoded).all():
        raise ValueError("Incomplete or nonfinite named-atom array")
    x = decoded - decoded.mean(axis=0)
    y = original - original.mean(axis=0)
    u, _, vt = np.linalg.svd(x.T @ y)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return float(np.sqrt(np.mean(np.sum((x @ (u @ vt) - y)**2, axis=1))))


def bridge_input(source, chain_map):
    identities = list(source)
    locations = list(dict.fromkeys(k[:4] for k in identities))
    numbering = {}
    counts = Counter()
    for k in locations:
        chain = k[0]
        counts[chain] += 1
        numbering[k] = counts[chain]
    keys = [(chain_map[k[0]], numbering[k[:4]], k[3], k[4], k[5].upper()) for k in identities]
    if len(keys) != len(set(keys)):
        raise ValueError("Ambiguous bridge identities")
    return identities, keys, np.asarray([source[k] for k in identities]), locations


def verify_native(meta, keys, xyz, locations):
    payload = Path(meta["payload_path"])
    size = payload.stat().st_size
    if meta["token_sha256"] != sha(payload) or not meta["token_readback_verified"]:
        raise ValueError("Serialized tokens or readback changed")
    rate = 8 * size / len(locations)
    if not np.isclose(meta["bit_per_res"], rate, atol=1e-9, rtol=0):
        raise ValueError("Billed bytes differ from on-disk archive size")
    indices = np.asarray(meta["native_indices"], dtype=int)
    positions = np.load(meta["native_bb_path"], allow_pickle=False)
    if indices.shape != (len(locations), 3) or positions.shape != (*indices.shape, 3):
        raise ValueError("Incomplete decoded backbone")
    if indices.min() < 0 or indices.max() >= len(keys) or len(set(indices.flat)) != indices.size:
        raise ValueError("Invalid native atom index map")
    for row in indices:
        atoms = [keys[i] for i in row]
        if tuple(k[3] for k in atoms) != BB3 or len({k[:3] for k in atoms}) != 1:
            raise ValueError("Native coordinates are not contiguous N-CA-C triplets")
    native = positions.reshape(-1, 3)
    idx = indices.ravel()
    return idx, native, aligned_rmsd(xyz[idx], native), rate


def summarize_score_pair(model, raw, coords, name):
    from energy_state_physics import summarize_score
    from energy_val35 import repeat_stats
    from batoken.energy.reconstruction22 import score_candidate

    def one():
        return summarize_score(score_candidate(model, coords, method=name), raw)
    first = one()
    second = one() if first["finite_energy"] else None
    return dict(first, **repeat_stats(first, second))


def score_job(job, out, smoke):
    import val34
    from energy_candidate_atoms import read_candidate_atoms
    from stage7_bridge import reconstruct, CompletionUnavailable

    row, pair, side, archived = job
    uid = row["id"]
    work = out / "states" / uid
    work.mkdir(parents=True, exist_ok=False)
    ref = SimpleNamespace(id=row["frozen_ref"], pdb_id=row["pdb_id"], chains=row["chains"], meta=pair, role=side)
    model, labels, evidence, issue = val34.get_ref(ref, row["source_sha256"])
    if issue or model is None or labels is None or evidence != archived["microstates"]:
        raise ValueError(f"Failed to recover frozen reference for {uid}")
    source = read_candidate_atoms(Path(row["pdb"]), row, reference=model)
    ids, keys, xyz, sites = bridge_input(source, row["chain_map"])
    raw = archived["methods"]["raw"]
    results, previous = {}, None
    for arm in ARMS:
        arm_dir = work / arm
        try:
            candidate, meta = reconstruct(keys, xyz, arm_dir, arm, billing_sites=sites)
            status, reason = "decoded", None
        except CompletionUnavailable as exc:
            if smoke:
                raise
            candidate, meta = None, exc.meta
            status, reason = "unavailable", str(exc)
        native_rate = native_rmsd = None
        if meta.get("native_bb_path"):
            idx, native, native_rmsd, native_rate = verify_native(meta, keys, xyz, sites)
            if previous is None:
                native_map = dict(zip([ids[i] for i in idx], native, strict=True))
                score = summarize_score_pair(model, raw, native_map, "esm3_native")
                if score["ok"] or score["formal_energy_attempted"] or score["reason"] != "missing_candidate_heavy_atom":
                    raise RuntimeError(f"Unexpected native full-atom control result for {uid}: {score}")
                results["native"] = dict(status="backbone_only", reason=score["reason"],
                    three_A=native_rmsd, heavy_A=None, sidechain_A=None,
                    bits_per_res=native_rate, supplied_heavy=len(native_map), score=score,
                    token_sha256=meta["token_sha256"], audit=meta)
                previous = (meta["token_sha256"], native)
            else:
                if meta["token_sha256"] != previous[0] or not np.allclose(native, previous[1], rtol=0, atol=1e-5):
                    raise ValueError(f"Table 12 arms decoded distinct backbones for {uid}")
        elif candidate is not None:
            raise ValueError("Decoded output missing mandatory native receipt")
        heavy = side_rmsd = None
        score = {}
        if candidate is not None:
            candidate = np.asarray(candidate)
            heavy = aligned_rmsd(xyz, candidate)
            sc = [i for i,k in enumerate(keys) if k[3] not in SECONDARY]
            side_rmsd = aligned_rmsd(xyz[sc], candidate[sc])
            full_map = dict(zip(ids, candidate, strict=True))
            score = summarize_score_pair(model, raw, full_map, f"esm3_{arm}")
            reason = score.get("reason")
        results[arm] = dict(status=status, reason=reason, three_A=native_rmsd, heavy_A=heavy,
            sidechain_A=side_rmsd, bits_per_res=native_rate,
            supplied_heavy=len(candidate) if candidate is not None else None,
            score=score, token_sha256=meta.get("token_sha256"), audit=meta)
    results.setdefault("native", dict(status="unavailable", reason="no_native_output",
                       three_A=None, heavy_A=None, sidechain_A=None, bits_per_res=None,
                       supplied_heavy=None, score={}, token_sha256=None, audit=None))
    record = dict(id=uid, chains=row["chains"], n_res=len(sites), observed_heavy=len(ids),
        pdb=row["pdb_id"], cif_sha256=row["source_sha256"], pdb_sha256=row["pdb_sha256"], arms=results)
    save(work / "result.json", record)
    print(f"Table 12 completed {uid} ({len(sites)} residues)", flush=True)
    return record


def summary(records, directory, expected):
    if set(expected) != {r["id"] for r in records} or len(expected) != len(records):
        raise ValueError("Incomplete or duplicate result roster")
    detail = []
    methods = {}
    for arm in METHODS:
        members = [r["arms"][arm] for r in records]
        filled = dict(scheduled=len(records), decoded=sum(m["three_A"] is not None for m in members),
                      full_heavy_outputs=sum(m["heavy_A"] is not None for m in members))
        for key in ("three_A", "heavy_A", "sidechain_A", "bits_per_res"):
            values = [m[key] for m in members if m[key] is not None]
            filled["median_"+key] = float(np.median(values)) if values else None
            filled["n_"+key] = len(values)
        for key in ("repeat_strict", "stable_numeric", "ok", "formal_energy_attempted"):
            filled[key] = sum(bool(m["score"].get(key)) for m in members)
        filled["failures"] = dict(Counter(m["reason"] or "repeat_or_stability" for m in members if not m["score"].get("stable_numeric")))
        methods[arm] = filled
        for r,m in zip(records,members,strict=True):
            detail.append(dict(id=r["id"], pdb=r["pdb"], n_res=r["n_res"], arm=arm,
                **{k:m[k] for k in ("status","reason","three_A","heavy_A","sidechain_A","bits_per_res","supplied_heavy","token_sha256")},
                **{k:m["score"].get(k) for k in ("ok","energy_kj_mol","repeat_energy_kj_mol","repeat_attempted",
                   "repeat_strict","stable_numeric","abs_repeat_delta_kj_mol_atom","formal_energy_attempted")}))
    with (directory / "rows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=detail[0]);writer.writeheader();writer.writerows(detail)
    save(directory/"summary.json", dict(roster_sha256=ROSTER, methods=methods,
         rmsd_convention="Per-state Kabsch on each named atom mask. Side chain excludes N, CA, C, O, OXT.",
         bitrate_convention="Serialized structural token payload including archived per-residue side information. Rigid donor O/side-chain coordinates are external and unbilled.",
         fail_denominator="All scheduled states. Null metrics excluded only from that metric's median; counts are reported."))
    lines = ["| Arm | Native 3-at RMSD (Å) | Side-chain RMSD (Å) | Heavy RMSD (Å) | Token archive bit/res | Strict repeats | Strict and stable |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm,m in methods.items():
        cells = []
        for key in ("three_A", "sidechain_A", "heavy_A", "bits_per_res"):
            v = m["median_"+key]
            cells.append(f"{v:.4f} (n={m['n_'+key]})" if v is not None else "n/a")
        cells.extend(f"{m[key]}/{m['scheduled']}" for key in ("repeat_strict","stable_numeric"))
        lines.append("| "+" | ".join([arm, *cells])+" |")
    lines.append("\nRows with native backbone only fail the full-heavy-atom coverage check before energy evaluation. Rigid-frame transfer uses external donor coordinates. The bit/res column bills the structural archive.\n")
    (directory/"table.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke", "full"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    stage=Path(os.environ.get("STAGE7_ROOT",HERE.parents[1])).resolve()
    out=(args.out or HERE/args.mode/"table12").resolve()
    if not out.is_relative_to(HERE) or out == HERE or not 1<=args.workers<=8:
        parser.error("Set a fresh output subdirectory and 1–8 workers")
    if os.environ.get("OPENMM_CPU_THREADS")!="1":
        raise RuntimeError("OpenMM repeat assay requires OPENMM_CPU_THREADS=1")
    import forcefield116 as frozen
    from energy_val35 import init
    if sha(frozen.__file__) != SCORER_FILE or frozen.STATE_ID_SEAL != ROSTER:
        raise ValueError("Historical Table 12 selector/scorer changed")
    config=frozen.verified_environment(stage)
    if (config["openmm_version"],config["forcefield_sha256"],config["repeat_tolerance_kj_mol_atom"]) != ("8.3.1",FINGERPRINT,.01):
        raise ValueError("OpenMM audit fingerprint mismatch")
    jobs,_,manifest=frozen.selection(stage)
    if len(jobs)!=116 or sha(manifest)!=INPUT_MANIFEST:
        raise ValueError("Frozen full Table 12 input manifest mismatch")
    if args.mode=="smoke":
        ranked=sorted(jobs,key=lambda job: (Path(job[0]["pdb"]).stat().st_size,job[0]["id"]))
        seen=set()
        jobs=[]
        for job in ranked:
            if job[0]["pdb_id"] not in seen:
                jobs.append(job)
                seen.add(job[0]["pdb_id"])
            if len(jobs)==3:
                break
    expected=[j[0]["id"] for j in jobs]
    config.update(mode=args.mode, ids=expected, population=116, roster_sha256=ROSTER, manifest_sha256=INPUT_MANIFEST)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"config.json", config)
    evaluate=partial(score_job,out=out,smoke=args.mode=="smoke")
    if args.workers==1:
        init(stage)
        results=[evaluate(j) for j in jobs]
    else:
        with ProcessPoolExecutor(args.workers,initializer=init,initargs=(stage,)) as pool:
            results=list(pool.map(evaluate,jobs))
    summary(results,out,expected)


if __name__ == "__main__":
    main()
