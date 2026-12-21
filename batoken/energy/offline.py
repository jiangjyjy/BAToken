"""File-based diagnostics. Targets are read only after target-free ranking.

This module neither generates model samples nor runs training. It operates on
pre-existing candidates, and keeps failure cases in all reported denominators.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import gzip
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import time
import tempfile

from .potential import EnergyConfig
from .ranking import RankingConfig, evaluate_problem, evaluate_target


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _reject_constant(value):
    raise ValueError(f"nonstandard/nonfinite JSON constant: {value}")


def _object(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"duplicate JSON object key: {k}")
        result[k] = v
    return result


def strict_json(text):
    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"nonfinite JSON number: {value}")
        return result
    return json.loads(text, parse_float=finite_float, parse_constant=_reject_constant, object_pairs_hook=_object)


def read_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = strict_json(line)
            except (ValueError, json.JSONDecodeError) as e:
                raise ValueError(f"{path.name}:{i}: invalid JSON: {e}") from e
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{i}: expected object")
            yield row


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _summary(rows, metrics):
    total = len(rows)
    count = sum(len(row["candidates"]) for row in rows)
    arms = list(rows[0]["selections"]) if rows else []
    failure_counts = Counter()
    status_counts = Counter()
    for row in rows:
        for candidate in row["candidates"]:
            status_counts[candidate["candidate_status"]] += 1
            if candidate["failure"]:
                failure_counts[candidate["failure"]] += 1
    result = {"cases": total, "candidates": count,
              "candidate_count_distribution": dict(Counter(str(r["candidate_count"]) for r in rows)),
              "score_status_counts": dict(status_counts), "input_failure_counts": dict(failure_counts),
              "diagnostic_valid_candidates": sum(c["diagnostic_valid"] for r in rows for c in r["candidates"]),
              "energy_eligible_candidates": sum(c["energy_eligible"] for r in rows for c in r["candidates"]),
              "selections": {arm: {"selected_cases": sum(r["selections"][arm] is not None for r in rows),
                                   "no_selection_cases": sum(r["selections"][arm] is None for r in rows)} for arm in arms}}
    if metrics is not None:
        lookup = {m["key"]: m for m in metrics}
        selected_metrics = [lookup[r["key"]] for r in rows]
        for arm in arms:
            successes = sum(m["selections"][arm]["diagnostic_success"] for m in selected_metrics)
            available = [m["selections"][arm]["rmsd_A"] for m in selected_metrics
                         if m["selections"][arm]["rmsd_A"] is not None]
            scale = max(available, default=0.0)
            mean_rmsd = scale * (math.fsum(v / scale for v in available) / len(available)) if scale else (0.0 if available else None)
            result["selections"][arm].update({"diagnostic_success_cases": successes,
                                                "diagnostic_success_rate_all_cases": successes / total if total else None,
                                                "rmsd_available_cases": len(available),
                                                "mean_rmsd_A_available_only": mean_rmsd})
        result["oracle_any_diagnostic_success_cases"] = sum(m["oracle_any_diagnostic_success"] for m in selected_metrics)
        result["oracle_note"] = "Candidate coverage diagnostic, not a deployable selection method."
    return result


def run_offline(candidates_path, out_dir, *, config_path=None, targets_path=None):
    """Run one immutable local diagnostic artifact bundle; refuse overwrites."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("output directory must be absent or empty")
    candidates_path = Path(candidates_path).resolve(strict=True)
    targets_path = Path(targets_path).resolve(strict=True) if targets_path else None
    if targets_path == candidates_path:
        raise ValueError("candidates and targets must be separate files")
    config = strict_json(Path(config_path).read_text(encoding="utf-8")) if config_path else {}
    if not isinstance(config, dict) or set(config) - {"ranking", "energy", "rmsd_threshold_A"}:
        raise ValueError("config permits only ranking, energy, rmsd_threshold_A")
    ranking = RankingConfig(**config.get("ranking", {}))
    energy = EnergyConfig(**config.get("energy", {}))
    threshold = config.get("rmsd_threshold_A", 2.0)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("rmsd_threshold_A must be finite and positive")
    input_hash = sha256(candidates_path)
    start = time.perf_counter()
    rows, seen = [], set()
    for problem in read_jsonl(candidates_path):
        key = problem.get("key")
        if not isinstance(key, str) or key in seen:
            raise ValueError("each problem requires a unique string key")
        seen.add(key)
        rows.append(evaluate_problem(problem, ranking, energy))
    if not rows:
        raise ValueError("empty candidates input")
    rank_seconds = time.perf_counter() - start
    if sha256(candidates_path) != input_hash:
        raise RuntimeError("candidate file changed during evaluation")
    # Deliberate API boundary: no target file is opened before rankings finish.
    metrics, target_hash = None, None
    if targets_path:
        target_hash = sha256(targets_path)
        targets = {}
        for target in read_jsonl(targets_path):
            key = target.get("key")
            if not isinstance(key, str) or key in targets:
                raise ValueError("targets require unique string keys")
            targets[key] = target
        if set(targets) != seen:
            raise ValueError("target/candidate key sets must exactly match; do not silently drop missing cases")
        metrics = [evaluate_target(row, targets[row["key"]], threshold) for row in rows]
        if sha256(targets_path) != target_hash:
            raise RuntimeError("target file changed during evaluation")
    summary = _summary(rows, metrics)
    summary["by_action"] = {action: _summary([r for r in rows if r["action"] == action], metrics)
                             for action in sorted({r["action"] for r in rows})}
    clusters = [r["audit_cluster"] for r in rows]
    summary.update({"schema": "energy15_summary_v1", "targets_evaluated": targets_path is not None,
                    "audit_clusters_available": sum(c is not None for c in clusters),
                    "unique_audit_clusters": len({str(c) for c in clusters if c is not None}),
                    "rank_and_score_wall_seconds": rank_seconds,
                    "total_wall_seconds_before_writing": time.perf_counter() - start,
                    "comparison": "energy_ranked versus common_pool_baseline isolates reranking on the same eligible candidates",
                    "budget_note": "One shared scoring pass for diagnostics; arm deployment costs are not benchmarked here.",
                    "single_candidate_cases": sum(r["candidate_count"] == 1 for r in rows),
                    "limitations": rows[0]["limitations"]})
    versions = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "rdkit"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    provenance = {"candidates": {"path": str(candidates_path), "sha256": input_hash},
                  "targets": {"path": str(targets_path), "sha256": target_hash} if targets_path else None,
                  "config": {"ranking": asdict(ranking), "energy": asdict(energy), "rmsd_threshold_A": threshold},
                  "versions": versions, "target_access": "read after all candidate scores and selections are fixed",
                  "module_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete bundle. Failed writes leave no partial final run.
    with tempfile.TemporaryDirectory(prefix=".energy15-", dir=out.parent) as temp:
        stage = Path(temp)
        with (stage / "ranked.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if metrics is not None:
            with (stage / "metrics.jsonl").open("x", encoding="utf-8") as stream:
                for row in metrics:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        write_json(stage / "summary.json", summary)
        write_json(stage / "provenance.json", provenance)
        write_json(stage / "checksums.json", {p.name: sha256(p) for p in sorted(stage.iterdir()) if p.is_file()})
        stage.rename(out)
    return summary
