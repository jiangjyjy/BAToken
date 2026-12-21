"""Repeat the frozen, source-verified structural geometry replay of the rollout benchmark with ESM3."""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("STAGE7_ROOT", HERE.parents[1]))
A2 = ROOT / "outputs/benchmarks/A2"
P03 = ROOT / "outputs/benchmarks/P03/full"
sys.path.extend([str(A2), str(A2 / "resume_9400a3f1")])
import aggregate_resume as agg
import geometry
from score_resume import score_state, check_score

ARMS = ("rigid", "fixer")
NAMES = {"rigid": "ESM3 + rigid-frame transfer", "fixer": "ESM3 + PDBFixer", "batoken": "BAToken (frozen)"}
DIGESTS = {
    P03 / "action_plan.json": "075d5be2d68a02c9ee797de61f680c7c203cb24337cb0c326a6ae0af46707c2f",
    P03 / "start_disulfides.json": "d7d16375372d1635314b63760f8fb7ec89d54256965c61080e469f707794d38e",
    P03 / "steps.csv": "e99e78d77eeb492f35bd572858d9285d6f43345bbdac23ea473a7fcf0e25074a",
    P03 / "t0.json": "6b3556bca33173ce4d410b42f108f4454bb471b0a99e842bb841e7e27713e9f3",
    A2 / "geometry.py": "ee386c5e2bc5bbbe9678405e0ddebbc53e5678df99c014db00587aa89c8733c0",
    A2 / "templates.json": "9daadf250e1eb13a469b8d315b90947a60269cb788c378e67b56dd9ca37fc4ee",
    A2 / "resume_9400a3f1/aggregate_resume.py": "d98bd2548b4724af3cce63987508a89d23b1ac3430b07e9277c2a7f9cd10c311",
    A2 / "resume_9400a3f1/score_resume.py": "3845390b93e4bfb61a2320089d18bbd068b1629438aa7f83a560ae17e2744f12",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Frozen SHA-256 mismatch for {path}")


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    agg.replace_text(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def csv_output(path, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    agg.replace_text(path, buf.getvalue())


def inputs(panel):
    for item, expected in DIGESTS.items():
        verify(item, expected)
    plan = read(P03 / "action_plan.json")["paths"]
    starts = {r["id"]: r for r in read(P03 / "t0.json")["rows"]}
    links = read(P03 / "start_disulfides.json")
    assert len(plan) == len(links) == len({p["id"] for p in plan}) == 31
    assert len({p["cluster"] for p in plan}) == 18
    for p in plan:
        s = starts[p["id"]]
        assert p["id"] in links and s["eligible"] and s["model_verified"] and s["T0_pass"]
        assert (p["cluster"], p["origin"], p["chain"]) == (s["stage2_cluster"], s["pdb"], s["chain"])
        assert len(p["operations"]) == 5
    if panel == "smoke":
        # Bound smoke time using input size and ID independently of any ESM3 result.
        picked = []
        for p in sorted(plan, key=lambda p: (starts[p["id"]]["geometry"]["bonds"], p["id"])):
            if not picked or p["cluster"] != picked[0]["cluster"]:
                picked.append(dict(p, operations=p["operations"][:2]))
            if len(picked) == 2:
                break
        plan = picked
    return plan, starts, links


def seed_state(path, row):
    raw = P03 / "seeds" / (path["origin"] + ".cif.gz")
    if not raw.exists():
        raw = ROOT.parent.parent / "worldrna_full13_20261101/work_full/mmcif" / raw.name
    verify(raw, row["source_sha256"])
    state = geometry.read_seed(raw, path["chain"])
    if geometry.state_hash(state) != row["seed_sha256"]:
        raise ValueError(f"State SHA mismatch for {path['id']}")
    return state


def run_path(out, path, row, links, initial, arm, panel):
    from stage7_bridge import reconstruct, CompletionUnavailable
    uid = path["id"]
    state = initial
    for step, action in enumerate(path["operations"], 1):
        work = out / "rollout" / arm / uid / str(step)
        work.mkdir(parents=True, exist_ok=True)
        candidate = geometry.prescribed(state, action)
        receipt = dict(input=geometry.state_hash(state), prescribed=geometry.state_hash(candidate),
                       source_sha256=row["source_sha256"], method=arm, t=step, action=action)
        keys = list(candidate)
        coords = np.asarray([candidate[k] for k in keys])
        try:
            decoded, audit = reconstruct(keys, coords, work, arm)
        except CompletionUnavailable as exc:
            if panel == "smoke":
                raise
            save(work / "infer.json", dict(receipt, ok=False, reason=str(exc), codec=exc.meta))
            print("table3 completion unavailable", uid, arm, step, str(exc), flush=True)
            break
        if not audit.get("token_readback_verified") or not audit.get("token_sha256"):
            raise ValueError(f"Missing ESM3 readback proof for {uid}.{step}")
        if decoded.shape != coords.shape or not np.isfinite(decoded).all():
            raise ValueError(f"Incomplete, nonfinite or unexpected {arm} output at {uid}.{step}")
        output = work / "prediction.npz"
        signature = geometry.store_state(output, dict(zip(keys, decoded, strict=True)))
        state = geometry.load_state(output)
        if geometry.state_hash(state) != signature:
            raise ValueError(f"Coordinate readback mismatch for {uid}.{step}")
        save(work / "infer.json", dict(receipt, ok=True, prediction=signature, codec=audit))
        score = score_state(state, uid, step, links)
        check_score(score, signature)
        if panel == "smoke" and score["physical_score_status"] != "available":
            raise ValueError(f"Unevaluable smoke state {uid}.{step}: {score['ff_reason']}")
        save(work / "score.json", score)
        print(f"table3 {panel} {uid} {arm} step {step} scored; ff={score['ff']} {score['ff_reason']}", flush=True)


def reference_rows(plan):
    want = {(p["id"], t): p["cluster"] for p in plan for t in range(1, len(p["operations"]) + 1)}
    rows = []
    with (P03 / "steps.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["id"], int(row["t"])
            if row["method"] != "batoken" or key not in want:
                continue
            assert want.pop(key) == row["cluster"] and row["physical_score_status"] == "available"
            for field in ("decoded", "survived", "ff", "clash_free"):
                assert row[field] in {"True", "False"}
                row[field] = row[field] == "True"
            for field in ("bond_pass", "angle_pass", "bonds", "angles", "stable", "stable_max", "stable_min", "t"):
                row[field] = int(row[field])
            for field in ("angle_fraction", "bond_fraction"):
                row[field] = float(row[field])
            row["method"] = "batoken"
            rows.append(row)
    if want:
        raise ValueError("Missing frozen comparator rows")
    return rows


def main_table(summary, pooled, steps):
    out = []
    for arm in ("batoken", *ARMS):
        active = [summary[f"{arm}/{t}"] for t in range(1, steps + 1)]
        first, last = active[0], active[-1]
        delta = next((p for p in pooled if p["method"] == arm and p["t"] == steps), None)

        def endpoints(k):
            if first[k] is None or last[k] is None:
                return "NA"
            return f"{100*first[k]:.3f} → {100*last[k]:.3f}"

        def clash(g):
            return f"{g['clash_free_n']}/{g['physical_evaluable']}"

        ci = "Reference"
        if delta and delta["paired_ci"] is not None:
            v = [100*n for n in [delta["ff_at_t_delta"], *delta["paired_ci"]]]
            ci = f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
        elif delta:
            ci = "NA"
        stable = last["mean_stable_steps_through_t"]
        out.append({
            "Method": NAMES[arm], f"Bond % T1→{steps}": endpoints("bond_valid_fraction"),
            f"Angle % T1→{steps}": endpoints("angle_valid_fraction"),
            "Clash-free (first → last)": f"{clash(first)} → {clash(last)}",
            "Continuous FF passes by step": " / ".join(str(g["ff_at_t_n"]) for g in active),
            f"Verified FF@{steps} % (all planned)": round(100*last["verified_ff_at_t_per_planned"], 3),
            "Mean stable steps": round(stable, 4) if stable is not None else "NA",
            "BAToken − method (pp, paired 95% CI)": ci,
        })
    return out


def verified_interval(reference, arm, method, t):
    """Paired difference in verified yield, over all scheduled starts (including missing)."""
    pairs = {r["id"]: r for r in reference}
    groups = defaultdict(list)
    for row in arm:
        other = pairs.pop(row["id"])
        if other["cluster"] != row["cluster"]:
            raise ValueError("Paired cluster mismatch")
        delta = int(other["survived"] is True) - int(row["survived"] is True)
        groups[row["cluster"]].append(delta)
    if pairs:
        raise ValueError("Incomplete planned denominator")
    point, ci = agg.bootstrap(groups, equal_weight=False)
    return dict(method=method, t=t, n=len(arm), clusters=len(groups),
                ff_at_t_delta=point, paired_ci=ci)


def finish(out, plan, panel):
    rows = reference_rows(plan)
    for p in plan:
        for arm in ARMS:
            rows.extend(agg.path_rows(out / "rollout", p, arm))
    totals, pairs, pooled, verified = {}, [], [], []
    steps = len(plan[0]["operations"])
    for t in range(1, steps+1):
        groups = {arm: [r for r in rows if r["method"] == arm and r["t"] == t] for arm in ("batoken", *ARMS)}
        for arm, group in groups.items():
            assert len(group) == len(plan)
            totals[f"{arm}/{t}"] = agg.summarize(group)
            if arm != "batoken":
                metrics, survival = agg.paired_rows(groups["batoken"], group, arm, t)
                pairs.extend(metrics)
                pooled.append(survival)
                verified.append(verified_interval(groups["batoken"], group, arm, t))
    table = main_table(totals, verified, steps)
    keys = list(table[0])
    md = ["# Table 3 · ESM3 recurrent all-atom lift", "",
          f"{len(plan)} starts, {len({p['cluster'] for p in plan})} structural clusters, {steps} steps. "
          "Continuous FF counts require a measured pass at every step through T. "
          "Yield CIs resample paired structural clusters, pooling all scheduled starts within each draw. "
          "Clash counts use evaluable steps. Mean stable steps use determinate cases, "
          "with separate unknown counts in summary.json.", "",
          "| " + " | ".join(keys) + " |", "| " + " | ".join(["---"]*len(keys)) + " |"]
    md.extend("| " + " | ".join(str(r[k]) for k in keys) + " |" for r in table)
    agg.replace_text(out / "table3.md", "\n".join(md) + "\n")
    csv_output(out / "steps.csv", rows)
    csv_output(out / "table3.csv", table)
    reports = ["table3.md", "steps.csv", "table3.csv"]
    save(out / "summary.json", dict(panel=panel, counts=dict(starts=len(plan), steps=steps, clusters=len({p["cluster"] for p in plan})),
        methods=table, by_method_step=totals, paired_cluster_equal_weight=pairs, paired_survival_determinate=pooled, paired_verified_survival_all_starts=verified,
        bootstrap=dict(draws=agg.DRAWS,seed=agg.RNG_SEED,unit="structural cluster",direction="BAToken minus ESM3 arm"),
        frozen_sha256={str(p.relative_to(ROOT)): h for p,h in DIGESTS.items()},
        output_sha256={name:digest(out / name) for name in reports}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("smoke", "full"))
    args = parser.parse_args()
    plan, starts, links = inputs(args.panel)
    out = HERE / args.panel / "table3"
    if (out / "summary.json").exists():
        raise FileExistsError(f"Completed results already present: {out}")
    out.mkdir(parents=True, exist_ok=True)
    save(out / "plan.json", dict(paths=plan))
    for p in plan:
        uid = p["id"]
        original = seed_state(p, starts[uid])
        for arm in ARMS:
            run_path(out, p, starts[uid], links[uid], original, arm, args.panel)
    finish(out, plan, args.panel)
    print(f"table3 {args.panel} complete: {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
