"""World-model evaluation: Table 5 and its appendix from the inference outputs (CPU, seconds).

Per action (strict subset) and candidate (models, then the no_change / symbolic / floor baselines):

    RMSD to after   site RMSD and all-atom RMSD to the experimental after structure, median (mean)
    Valid rollouts  decodable, no broken backbone bond, no atom overlap, the expected residues with the
                    expected types (coverage >= 95%, extra <= 2%), and the action realised
    Direction       fraction of rollouts whose predicted site displacement points along the observed
                    one (cosine > 0; 50% = no information)
    Steps stable    median steps before a multi-step rollout leaves the valid set (cycle / random)
    partner arrival also DockQ, iRMSD, LRMSD, fnat

Intervals: paired bootstrap over structures with 10,000 resamples (§4.4), resampling whole connected
components of the frozen split so that related structures move together. The appendix adds the
isomorphous, low-background subset (same space group, background <= 0.3 A), the held-out-type
contrasts, and the action-control NLL differences.

    python scripts/eval_wm/05_table5.py --eval work_full/wm_eval --split test --models main heldout_mutate \
        heldout_protonate heldout_bind_partner --out work_full/wm_eval/table5_test
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from batoken.world.evaluate import read_jsonl  # noqa: E402

ACTIONS = ("mutate", "protonate", "bind_partner")
LABEL = {"mutate": "Point mutation", "protonate": "Protonation change", "ligand_sub": "Ligand substitution",
         "bind_partner": "Partner arrival"}
BASELINES = ("no_change", "symbolic", "oracle", "floor")
HELDOUT = {"heldout_mutate": "mutate", "heldout_protonate": "protonate", "heldout_bind_partner": "bind_partner"}
N_BOOT = 10_000


def valid(c: dict) -> bool:
    if not c.get("decodable"):
        return False
    n = max(c.get("n_ref", 0), 1)
    return (c.get("broken_bonds", 1) == 0 and c.get("clashes", 1) == 0 and c.get("seq_errors", 1) == 0
            and c.get("coverage", 0) >= 0.95 and c.get("extra_excess", c.get("extra", 1e9)) <= max(2, 0.02 * n)
            and bool(c.get("site_ok")))


def iso_lowbg(meta: dict) -> bool:
    bg = meta.get("far_dev")
    bg = meta.get("ca_rmsd") if bg is None else bg
    return bool(meta.get("same_space_group")) and bg is not None and bg <= 0.3


def cluster_boot(x: np.ndarray, clusters: list, n: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """Mean of x with a 95% interval from resampling clusters (NaNs dropped)."""
    ok = np.isfinite(x)
    x, cl = x[ok], np.asarray(clusters, dtype=object)[ok]
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    keys = {c: i for i, c in enumerate(dict.fromkeys(cl))}
    idx = np.array([keys[c] for c in cl])
    sums, cnt = np.bincount(idx, x), np.bincount(idx).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(sums), size=(n, len(sums)))
    means = sums[pick].sum(1) / np.maximum(cnt[pick].sum(1), 1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(a: np.ndarray, b: np.ndarray, clusters: list) -> dict:
    """a - b with a cluster bootstrap interval and the one-sided p that a is not lower."""
    d = a - b
    ok = np.isfinite(d)
    if not ok.any():
        return {"n": 0}
    m, lo, hi = cluster_boot(d, clusters)
    dd, cl = d[ok], np.asarray(clusters, dtype=object)[ok]
    keys = {c: i for i, c in enumerate(dict.fromkeys(cl))}
    idx = np.array([keys[c] for c in cl])
    sums, cnt = np.bincount(idx, dd), np.bincount(idx).astype(float)
    pick = np.random.default_rng(1).integers(0, len(sums), size=(N_BOOT, len(sums)))
    means = sums[pick].sum(1) / np.maximum(cnt[pick].sum(1), 1)
    return {"n": int(ok.sum()), "diff": m, "ci95": [lo, hi], "p_not_lower": float((means >= 0).mean())}


def fmt(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="directory with the inference outputs")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--models", nargs="*", default=[], help="model names (none: baselines and oracle only)")
    ap.add_argument("--main", default="main")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ev, out = Path(args.eval), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    recs = {}
    for r in read_jsonl(ev / f"scores_{args.split}.jsonl.gz"):
        recs[r["key"]] = r                                    # a later line (re-scored) wins
    errors = [k for k, r in recs.items() if "error" in r]
    rows = [r for r in recs.values() if "error" not in r]
    cands = list(args.models) + list(BASELINES)
    res: dict = {"split": args.split, "n_examples": len(rows), "scoring_errors": len(errors), "actions": {}}

    def collect(rs, name):
        C = [r["candidates"].get(name) for r in rs]
        have = [c is not None for c in C]
        C = [c or {"decodable": False} for c in C]
        f = lambda k: np.array([float(c.get(k, np.nan)) if c.get(k) is not None else np.nan for c in C])  # noqa: E731
        return C, have, f

    for a in ACTIONS:
        rs = [r for r in rows if r["action"] == a]
        if not rs:
            continue
        cl = [r["meta"].get("component") or r["key"] for r in rs]
        A = res["actions"][a] = {"n": len(rs), "candidates": {}, "iso_lowbg": {}, "paired": {}}
        for name in cands:
            C, have, f = collect(rs, name)
            if not any(have):
                continue
            v = np.array([valid(c) for c in C], float)
            cos = f("direction_cos")
            d = {"n": int(sum(have)), "decodable": float(np.mean([c.get("decodable", False) for c in C])),
                 "valid": cluster_boot(v, cl), "rmsd_site_median": float(np.nanmedian(f("rmsd_site"))),
                 "rmsd_site": cluster_boot(f("rmsd_site"), cl), "rmsd_all_median": float(np.nanmedian(f("rmsd_all"))),
                 "rmsd_all": cluster_boot(f("rmsd_all"), cl), "tm": cluster_boot(f("tm"), cl),
                 "direction": cluster_boot((cos > 0).astype(float) + np.where(np.isfinite(cos), 0, np.nan), cl),
                 "direction_cos": cluster_boot(cos, cl), "label_acc": cluster_boot(f("label_acc"), cl),
                 "components": {k: float(np.mean([bool(fn(c)) for c in C])) for k, fn in {
                     "clash_free": lambda c: c.get("clashes", 1) == 0,
                     "bonds_intact": lambda c: c.get("broken_bonds", 1) == 0,
                     "sequence_consistent": lambda c: c.get("seq_errors", 1) == 0 and c.get("coverage", 0) >= 0.95,
                     "action_realised": lambda c: bool(c.get("site_ok"))}.items()}}
            if a == "bind_partner":
                dq = f("dockq")
                d.update({"dockq": cluster_boot(dq, cl), "irmsd_median": float(np.nanmedian(f("irmsd"))),
                          "lrmsd_median": float(np.nanmedian(f("lrmsd"))), "fnat": cluster_boot(f("fnat"), cl),
                          "acceptable": cluster_boot((dq >= 0.23).astype(float) + np.where(np.isfinite(dq), 0, np.nan), cl)})
            A["candidates"][name] = d
            sub = [i for i, r in enumerate(rs) if iso_lowbg(r["meta"])]
            if sub:
                A["iso_lowbg"][name] = {"n": len(sub), "rmsd_site_median": float(np.nanmedian(f("rmsd_site")[sub])),
                                        "direction": float(np.nanmean(np.where(np.isfinite(cos[sub]), cos[sub] > 0, np.nan)))
                                        if np.isfinite(cos[sub]).any() else float("nan"),
                                        "valid": float(v[sub].mean())}
        # paired contrasts
        def metric(name, k):
            return collect(rs, name)[2](k)
        for name in args.models:
            if name not in A["candidates"]:
                continue
            for base in ("no_change", "symbolic"):
                if base in A["candidates"]:
                    A["paired"][f"{name}-{base}"] = {k: paired(metric(name, k), metric(base, k), cl)
                                                     for k in ("rmsd_site", "rmsd_all")}
        for name, act in HELDOUT.items():
            if act == a and name in A["candidates"] and args.main in A["candidates"]:
                A["paired"][f"{name}-{args.main}"] = {k: paired(metric(name, k), metric(args.main, k), cl)
                                                      for k in ("rmsd_site", "rmsd_all")}

    # steps stable
    ms = defaultdict(list)
    for f in glob.glob(str(ev / f"multistep_{args.split}_*_rank*.jsonl.gz")):
        for r in read_jsonl(f):
            if r.get("placeable", True):
                ms[(r["model"], r["action"], r["policy"])].append(r)
    res["multistep"] = {}
    for (m, a, p), rr in sorted(ms.items()):
        st = np.array([r["steps_stable"] for r in rr], float)
        K = rr[0]["K"]
        drift = defaultdict(list)
        for r in rr:
            for s in r["steps"]:
                if s.get("valid") and np.isfinite(s.get("rmsd", np.nan)):
                    drift[s["t"]].append(s["rmsd"])
        res["multistep"][f"{m}/{a}/{p}"] = {"n": len(rr), "K": K, "median": float(np.median(st)), "mean": float(st.mean()),
                                            "reached_K": float((st >= K).mean()),
                                            "rmsd_by_step": {t: float(np.median(v)) for t, v in sorted(drift.items())}}

    # action controls
    ctrl = defaultdict(list)
    for f in glob.glob(str(ev / f"action_controls_{args.split}_*_rank*.jsonl.gz")):
        for r in read_jsonl(f):
            ctrl[(r["model"], r["action"])].append(r)
    res["action_controls"] = {}
    for (m, a), rr in sorted(ctrl.items()):
        cl = [r["meta"].get("component") or r["key"] for r in rr]
        out_a = {"n": len(rr), "true_nll": {}, "delta": {}}
        cats = ("site", "background", "partner", "placement", "all")
        for c in cats:
            out_a["true_nll"][c] = cluster_boot(np.array([r["nll"]["true"].get(c) or np.nan for r in rr], float), cl)
        variants = sorted({v for r in rr for v in r["nll"] if v != "true"})
        for v in variants:
            out_a["delta"][v] = {}
            for c in cats:
                x = np.array([(r["nll"][v].get(c) - r["nll"]["true"].get(c)) if v in r["nll"] and
                              r["nll"][v].get(c) is not None and r["nll"]["true"].get(c) is not None else np.nan
                              for r in rr], float)
                out_a["delta"][v][c] = cluster_boot(x, cl)
        pr = [(q, r["meta"].get("component") or r["key"]) for r in rr for q in (r.get("probe") or {}).get("true", [])]
        if pr:
            pcl = [c for _, c in pr]
            key = ("p_new", "p_old") if a == "mutate" else ("p_new_label", "p_old_label")
            pn = np.array([q[key[0]] for q, _ in pr])
            po = np.array([q[key[1]] for q, _ in pr])
            out_a["site_probe"] = {"n": len(pr), "p_new": cluster_boot(pn, pcl), "p_old": cluster_boot(po, pcl),
                                   "new_preferred": cluster_boot((pn > po).astype(float), pcl)}
        res["action_controls"][f"{m}/{a}"] = out_a

    (out / f"table5_{args.split}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (out / f"table5_{args.split}.md").write_text(render(res, args), encoding="utf-8")
    print((out / f"table5_{args.split}.md").read_text(encoding="utf-8"))


def render(res: dict, args) -> str:
    L = [f"# Table 5 ({res['split']} split, strict subset)", "",
         f"{res['n_examples']} examples scored; {res['scoring_errors']} scoring errors.", "",
         "| Action | Model | n | RMSD to after: site / all, median Å | Valid rollouts | Direction accuracy | Steps stable (cycle / random) |",
         "|---|---|---:|---|---|---|---|"]
    ms = res.get("multistep", {})
    for a, A in res["actions"].items():
        for name, d in A["candidates"].items():
            if name in HELDOUT and HELDOUT[name] != a:
                continue
            v, dr = d["valid"], d["direction"]
            steps = " / ".join(fmt(ms.get(f"{name}/{a}/{p}", {}).get("median"), 1) for p in ("cycle", "random"))
            L.append(f"| {LABEL[a]} | {name} | {d['n']} | {fmt(d['rmsd_site_median'])} / {fmt(d['rmsd_all_median'])} | "
                     f"{fmt(100 * v[0], 1)}% [{fmt(100 * v[1], 1)}, {fmt(100 * v[2], 1)}] | "
                     f"{fmt(100 * dr[0], 1)}% [{fmt(100 * dr[1], 1)}, {fmt(100 * dr[2], 1)}] | {steps} |")
    L.append(f"| {LABEL['ligand_sub']} | – | – | phase B | | | |")
    L += ["", "Valid = decodable, no broken backbone bond, no atom overlap (< 1.5 Å), expected residues with expected types, "
          "action realised. Direction: 50% = no information; no_change has no direction. Brackets: 95% interval, "
          "10,000 bootstrap resamples of split components.", ""]
    # partner arrival
    if "bind_partner" in res["actions"]:
        L += ["## Partner arrival: docking", "", "| Model | DockQ | acceptable (DockQ ≥ 0.23) | iRMSD median | LRMSD median | fnat |",
              "|---|---|---|---|---|---|"]
        for name, d in res["actions"]["bind_partner"]["candidates"].items():
            if "dockq" in d:
                L.append(f"| {name} | {fmt(d['dockq'][0])} | {fmt(100 * d['acceptable'][0], 1)}% | {fmt(d['irmsd_median'])} | "
                         f"{fmt(d['lrmsd_median'])} | {fmt(d['fnat'][0])} |")
        L.append("")
    # paired
    L += ["## Paired contrasts (mean difference, 95% interval; negative = first is closer to after)", "",
          "| Action | Contrast | site RMSD | all-atom RMSD | p (first not lower, site) |", "|---|---|---|---|---|"]
    for a, A in res["actions"].items():
        for k, d in A["paired"].items():
            s_, g = d["rmsd_site"], d["rmsd_all"]
            if s_.get("n"):
                L.append(f"| {LABEL[a]} | {k} | {fmt(s_['diff'], 3)} [{fmt(s_['ci95'][0], 3)}, {fmt(s_['ci95'][1], 3)}] | "
                         f"{fmt(g['diff'], 3)} [{fmt(g['ci95'][0], 3)}, {fmt(g['ci95'][1], 3)}] | {fmt(s_['p_not_lower'], 4)} |")
    L.append("")
    # validity components and iso subset
    L += ["## Valid rollouts by check, and the isomorphous low-background subset", "",
          "| Action | Model | clash-free | bonds intact | sequence consistent | action realised | iso/low-bg n | site RMSD | direction |",
          "|---|---|---|---|---|---|---|---|---|"]
    for a, A in res["actions"].items():
        for name, d in A["candidates"].items():
            c, iso = d["components"], A["iso_lowbg"].get(name, {})
            L.append(f"| {LABEL[a]} | {name} | {fmt(100 * c['clash_free'], 1)}% | {fmt(100 * c['bonds_intact'], 1)}% | "
                     f"{fmt(100 * c['sequence_consistent'], 1)}% | {fmt(100 * c['action_realised'], 1)}% | {iso.get('n', 0)} | "
                     f"{fmt(iso.get('rmsd_site_median'))} | {fmt(100 * iso['direction'], 1) + '%' if iso.get('direction') is not None and math.isfinite(iso.get('direction', float('nan'))) else '–'} |")
    L.append("")
    if res.get("multistep"):
        L += ["## Multi-step rollouts", "", "| Model / action / policy | n | median steps | reached K | median RMSD to reference by step |",
              "|---|---|---|---|---|"]
        for k, d in res["multistep"].items():
            L.append(f"| {k} | {d['n']} | {fmt(d['median'], 1)} of {d['K']} | {fmt(100 * d['reached_K'], 1)}% | "
                     + ", ".join(f"{t}: {fmt(x)}" for t, x in d["rmsd_by_step"].items()) + " |")
        L.append("")
    if res.get("action_controls"):
        L += ["## Action controls (teacher-forced NLL of the true s′ under a counterfactual action minus under the true one)", "",
              "Positive = the true action makes the true s′ more likely, i.e. the model uses the action.", "",
              "| Model / action | variant | site | background | partner | placement | all |", "|---|---|---|---|---|---|---|"]
        for k, d in res["action_controls"].items():
            for v, dd in d["delta"].items():
                L.append(f"| {k} (n={d['n']}) | {v} | " + " | ".join(
                    f"{fmt(dd[c][0], 3)} [{fmt(dd[c][1], 3)}, {fmt(dd[c][2], 3)}]" for c in
                    ("site", "background", "partner", "placement", "all")) + " |")
        L.append("")
        probes = {k: d["site_probe"] for k, d in res["action_controls"].items() if "site_probe" in d}
        if probes:
            L += ["## Site probe (true action, teacher forced): probability of the new vs the old residue / label "
                  "at the acted-on residue", "", "| Model / action | n residues | P(new) | P(old) | new preferred |",
                  "|---|---|---|---|---|"]
            for k, d in probes.items():
                L.append(f"| {k} | {d['n']} | {fmt(d['p_new'][0], 3)} | {fmt(d['p_old'][0], 3)} | "
                         f"{fmt(100 * d['new_preferred'][0], 1)}% [{fmt(100 * d['new_preferred'][1], 1)}, "
                         f"{fmt(100 * d['new_preferred'][2], 1)}] |")
            L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
