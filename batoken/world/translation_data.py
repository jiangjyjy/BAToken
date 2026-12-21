"""Immutable-shard selection and before-only local translation supervision.

The cache targets are the translations decoded from EXISTING edit labels.  A
candidate omitted from the sparse edit is unlabelled, not a measured zero move.
Only train/val shard metadata and selected train/val token arrays are opened.
The full frozen pair/state metadata graph includes test identifiers solely to
detect dependencies; no test shard, structure or target coordinate is read.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .mutation_decompose import UnionFind


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pair_key(pair):
    return f"{pair['action']}|{pair['before']}|{pair['after']}"


def audit_dependencies(pairs, states):
    """Full graph closure BEFORE assigning clusters/split contamination.

    Stable names hash every node in a connected component, independent of input
    order and union-find root. State members can merge components transitively.
    """
    uf, labels, by_key = UnionFind(), [], {}
    pair_count = state_count = 0
    for pair in pairs:
        key = pair_key(pair)
        if key in by_key:
            raise ValueError(f"Duplicate frozen pair: {key}")
        if pair.get("component") is None or not pair.get("split"):
            raise ValueError(f"Missing frozen component/split: {key}")
        nodes = ["component:" + str(pair["component"]),
                 "entry:" + str(pair["before"]), "entry:" + str(pair["after"])]
        nodes += ["state:" + str(pair[k]) for k in ("before_state", "after_state")
                  if pair.get(k)]
        nodes += ["family:" + str(f) for f in pair.get("families", [])]
        uf.union(*nodes)
        labels.append((nodes[0], pair["split"]))
        by_key[key] = dict(pair)
        pair_count += 1
    for state in states:
        uf.union("state:" + str(state["state"]),
                 *["entry:" + str(member) for member in state["members"]])
        state_count += 1
    splits, members = collections.defaultdict(set), collections.defaultdict(list)
    for node, split in labels:
        splits[uf.find(node)].add(split)
    for node in list(uf.parent):
        members[uf.find(node)].append(node)
    names = {root: hashlib.sha256("\n".join(sorted(nodes)).encode()).hexdigest()[:24]
             for root, nodes in members.items()}
    for key, pair in by_key.items():
        root = uf.find("component:" + str(pair["component"]))
        pair["audit_cluster"] = names[root]
        pair["audit_splits"] = sorted(splits[root])
        pair["clean_split"] = pair["audit_splits"] == [pair["split"]]
    info = {"pairs": pair_count, "states": state_count,
            "components": len({p["component"] for p in by_key.values()}),
            "audit_clusters": len({p["audit_cluster"] for p in by_key.values()}),
            "cross_split_pairs": sum(not p["clean_split"] for p in by_key.values()),
            "full_graph_closed_before_cluster_assignment": True,
            "test_identifier_metadata_only": True}
    return by_key, info


def _rank(seed, value):
    return hashlib.sha256(f"{seed}|{value}".encode()).hexdigest()


def cluster_balanced_order(rows, seed=1200):
    """Deterministic round robin across clusters, then examples within cluster."""
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["audit_cluster"]].append(row)
    clusters = sorted(groups, key=lambda key: (_rank(seed, key), key))
    for cluster in clusters:
        groups[cluster].sort(key=lambda row: (_rank(seed, row["key"]), row["key"]))
    result, depth = [], 0
    while True:
        current = [groups[c][depth] for c in clusters if depth < len(groups[c])]
        if not current:
            return result
        result.extend(current)
        depth += 1


def make_panels(rows, seed=1200, dev_size=16):
    """Reserve development clusters, never put their other rows in reporting.

    Use whole clusters and prefer smaller clusters, with a seeded tie break.
    Consequently the target size can be exceeded. No validation row is dropped.
    With >=20 clusters reserve >=10 for each side where coverage permits.
    """
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["audit_cluster"]].append(row)
    clusters = sorted(groups, key=lambda c: (len(groups[c]), _rank(seed + 1, c), c))
    if len(clusters) < 2:
        chosen = set(clusters)
    else:
        min_dev = 10 if len(clusters) >= 20 else max(1, len(clusters) // 2)
        max_dev = len(clusters) - (10 if len(clusters) >= 20 else 1)
        chosen, n = set(), 0
        for cluster in clusters[:max_dev]:
            chosen.add(cluster)
            n += len(groups[cluster])
            if len(chosen) >= min_dev and n >= dev_size:
                break
    dev_pool = [r for r in rows if r["audit_cluster"] in chosen]
    dev = cluster_balanced_order(dev_pool, seed + 2)
    report = [r for r in rows if r["audit_cluster"] not in chosen]
    dc = {r["audit_cluster"] for r in dev}
    rc = {r["audit_cluster"] for r in report}
    warnings = []
    if min(len(dc), len(rc)) < 10:
        warnings.append("Fewer than 10 independent audit clusters in development or report panel; exploratory only.")
    if len(dev) < dev_size:
        warnings.append(f"Development panel contains {len(dev)}, fewer than the requested {dev_size} examples.")
    return {"dev_keys": [r["key"] for r in dev],
            "report_keys": [r["key"] for r in report],
            "unused_val_keys": [], "target_dev_size": dev_size,
            "dev_clusters": sorted(dc), "report_clusters": sorted(rc),
            "cluster_disjoint": not bool(dc & rc), "warnings": warnings,
            "purpose": "exploratory model selection/reporting; historical val is not a fresh confirmation set"}


def collect_eligible(data_dir, pair_map, excluded, allowed_actions=("mutate",)):
    """Scan train/val metadata only; keep full qualified populations before caps."""
    data_dir = Path(data_dir)
    rows, reasons, source_files, seen = {"train": [], "val": []}, collections.Counter(), [], set()
    for split in ("train", "val"):
        for path in sorted(data_dir.glob(f"{split}_*.meta.jsonl.gz")):
            source_files.append(path)
            shard = path.name.removesuffix(".meta.jsonl.gz") + ".npz"
            if not (data_dir / shard).is_file():
                raise FileNotFoundError(data_dir / shard)
            for index, meta in enumerate(read_jsonl(path)):
                reasons[f"{split}:input"] += 1
                key = meta["key"]
                if key in seen:
                    raise ValueError(f"Duplicate source key: {key}")
                seen.add(key)
                reason = None
                pair = pair_map.get(key)
                if meta.get("action") not in allowed_actions:
                    reason = "other_action"
                elif key in excluded:
                    reason = "exclude_keys"
                elif pair is None:
                    reason = "missing_frozen_pair"
                elif meta.get("split") != split or pair["split"] != split:
                    raise ValueError(f"Split mismatch for {key}")
                elif str(meta.get("component")) != str(pair["component"]):
                    raise ValueError(f"Component mismatch for {key}")
                elif not pair["clean_split"]:
                    reason = "cross_split_dependency"
                elif split == "val" and meta.get("subset") != "strict":
                    reason = "non_strict_val"
                elif meta.get("format") != "edit" or not meta.get("owners"):
                    reason = "not_owner_annotated_edit"
                if reason:
                    reasons[f"{split}:{reason}"] += 1
                    continue
                reasons[f"{split}:eligible"] += 1
                rows[split].append({"key": key, "source_split": split,
                                    "source_shard": shard, "source_index": index,
                                    "audit_cluster": pair["audit_cluster"],
                                    "component": pair["component"], "subset": meta.get("subset", ""),
                                    "length": meta.get("len"), "action": meta["action"],
                                    "allowed_actions": list(allowed_actions)})
    return rows, dict(reasons), source_files


def aux_from_example(codec, tokens, target_start, allowed_actions=("mutate",)):
    """Return s,a-defined owners and old-label Δt, with an explicit sparse mask."""
    from .edit import ALLOW_RADIUS, LocalSets, decode_delta, split_edit_example
    state, actions, edit = split_edit_example(codec, tokens, target_start)
    if not actions or any(("bind_partner" if a.kind == "bind" else a.kind) not in allowed_actions for a in actions):
        raise ValueError("Action is outside the declared experiment scope")
    partner = any(a.kind == "bind" for a in actions)
    if edit.place is not None and not partner:
        raise ValueError("Unexpected partner placement in mutation label")
    # Before the partner is placed its interface is unknown. Query ALL existing
    # receptor tiles, never the true placement or true edited support.
    candidates = ([(e, i) for e, entity in enumerate(state.entities) for i in range(len(entity.tiles))]
                  if partner else sorted(LocalSets(codec, state, actions).tiles(ALLOW_RADIUS)))
    owners = np.asarray(candidates, dtype=np.int32).reshape(-1, 2)
    targets = np.zeros((len(owners), 3), dtype=np.float32)
    mask = np.zeros(len(owners), dtype=bool)
    lookup = {owner: i for i, owner in enumerate(candidates)}
    seen = set()
    for item in edit.items:
        owner = (item.entity, item.tile)
        if owner not in lookup:
            raise ValueError(f"Target owner outside before-only candidate set: {owner}")
        if owner in seen:
            raise ValueError(f"Duplicate target owner: {owner}")
        seen.add(owner)
        idx = lookup[owner]
        targets[idx] = decode_delta(item.rot, item.trans, item.far).t
        mask[idx] = True
    if not len(owners) or (not mask.any() and not partner) or not np.isfinite(targets).all():
        raise ValueError("Empty/nonfinite mutation supervision")
    return owners, targets, mask


_WORKER_CODEC = None


def _init_worker(dictionary_path, config_path):
    global _WORKER_CODEC
    from ..code.codec import Codec, CodecConfig
    from ..tiles.dictionary import TileDictionary
    _WORKER_CODEC = Codec(TileDictionary.load(dictionary_path), CodecConfig.from_yaml(config_path))


def _prepare_shard(job):
    """One shard read per worker job, without opening after_tokens arrays."""
    path, rows = job
    results = []
    source_meta = list(read_jsonl(Path(path).with_suffix(".meta.jsonl.gz")))
    with np.load(path, allow_pickle=False) as arrays:
        tokens, offsets, starts = arrays["tokens"], arrays["offsets"], arrays["target_start"]
        if "owner" not in arrays.files:
            raise ValueError(f"Missing source owner annotations: {path}")
        if len(source_meta) != len(starts) or len(offsets) != len(starts) + 1:
            raise ValueError(f"Shard row mismatch: {path}")
        for row in rows:
            i = row["source_index"]
            if source_meta[i]["key"] != row["key"]:
                raise ValueError(f"Source metadata alignment changed: {row['key']}")
            a, b = int(offsets[i]), int(offsets[i + 1])
            try:
                own, delta, mask = aux_from_example(_WORKER_CODEC, tokens[a:b], int(starts[i]),
                                                   row.get("allowed_actions", ("mutate",)))
            except Exception as exc:
                raise RuntimeError(f"Auxiliary target preparation failed for {row['key']} in {path}: {exc}") from exc
            result_meta = dict(row, target_start=int(starts[i]), length=b-a,
                               n_queries=len(own), n_supervised=int(mask.sum()))
            results.append((result_meta, own, delta, mask))
    return results


def _write_cache(out_dir, split, rows, prepared):
    ordered = [prepared[row["key"]] for row in rows]
    offsets = np.concatenate(([0], np.cumsum([len(item[1]) for item in ordered]))).astype(np.int64)
    np.savez_compressed(out_dir / f"aux_{split}.npz",
                        query_owner=np.concatenate([x[1] for x in ordered]) if ordered else np.empty((0, 2), np.int32),
                        delta_target=np.concatenate([x[2] for x in ordered]) if ordered else np.empty((0, 3), np.float32),
                        delta_mask=np.concatenate([x[3] for x in ordered]) if ordered else np.empty(0, bool),
                        offsets=offsets)
    with gzip.open(out_dir / f"aux_{split}.meta.jsonl.gz", "wt", encoding="utf-8") as handle:
        for i, item in enumerate(ordered):
            handle.write(json.dumps(dict(item[0], aux_index=i), sort_keys=True) + "\n")
    return {"examples": len(rows), "queries": int(offsets[-1]),
            "supervised": sum(int(x[3].sum()) for x in ordered),
            "clusters": len({r["audit_cluster"] for r in rows})}


def prepare_dataset(data_dir, pairs_path, states_path, exclude_path,
                    dictionary_path, codec_config_path, out_dir, train_limit=5000,
                    val_limit=300, seed=1200, workers=8, smoke=False, source_manifest=None,
                    allowed_actions=("mutate",)):
    """Build manifest/cache in a new directory. Never modifies existing shards."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if out_dir.resolve() == data_dir.resolve() or data_dir.resolve() in out_dir.resolve().parents:
        raise ValueError("Auxiliary outputs must be outside the immutable source data directory")
    if workers < 1 or workers > 16:
        raise ValueError("workers must be between 1 and 16")
    if train_limit <= 0 or val_limit <= 0:
        raise ValueError("Population caps must be positive")
    if (out_dir / "manifest.json").exists() or (out_dir / "aux_train.npz").exists():
        raise FileExistsError(f"Refusing to overwrite prepared data: {out_dir}")
    pair_map, audit = audit_dependencies(read_jsonl(pairs_path), read_jsonl(states_path))
    excluded = set(Path(exclude_path).read_text(encoding="utf-8").split())
    eligible, reasons, meta_files = collect_eligible(data_dir, pair_map, excluded, allowed_actions)
    full = {s: cluster_balanced_order(eligible[s], seed) for s in ("train", "val")}
    selected = {"train": full["train"][:train_limit], "val": full["val"][:val_limit]}
    if source_manifest:
        source = json.loads(Path(source_manifest).read_text(encoding="utf-8"))
        if not smoke:
            raise ValueError("source_manifest is only accepted for fixed smoke subsets")
        for split in ("train", "val"):
            by_key = {r["key"]: r for r in full[split]}
            selected[split] = [by_key[k] for k in source[f"{split}_keys"]]
            if any(source["cluster_by_key"][r["key"]] != r["audit_cluster"] for r in selected[split]):
                raise ValueError("Frozen smoke manifest dependency clusters changed")
    planned_keys = {s: [r["key"] for r in selected[s]] for s in ("train", "val")}
    if smoke:
        selected = {"train": selected["train"][:32], "val": selected["val"][:8]}
    if not selected["train"] or not selected["val"]:
        raise ValueError(f"No clean train/strict-val selection: {reasons}")
    all_rows = selected["train"] + selected["val"]
    jobs = collections.defaultdict(list)
    for row in all_rows:
        jobs[str(data_dir / row["source_shard"])].append(row)
    inputs = [Path(pairs_path), Path(states_path), Path(exclude_path), Path(dictionary_path),
              Path(codec_config_path), *meta_files, *map(Path, sorted(jobs))]
    summary = data_dir / "summary.json"
    if summary.exists():
        inputs.append(summary)
    input_hash = {str(p): sha256(p) for p in inputs}
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared = {}
    iterator = sorted(jobs.items())
    if workers == 1:
        _init_worker(str(dictionary_path), str(codec_config_path))
        results = map(_prepare_shard, iterator)
        executor = None
    else:
        executor = ProcessPoolExecutor(max_workers=min(workers, len(jobs)), initializer=_init_worker,
                                       initargs=(str(dictionary_path), str(codec_config_path)))
        results = executor.map(_prepare_shard, iterator)
    try:
        for shard_results in results:
            for item in shard_results:
                prepared[item[0]["key"]] = item
            print(json.dumps({"prepared_examples": len(prepared), "selected_examples": len(all_rows)}), flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    if len(prepared) != len(all_rows):
        raise ValueError("Prepared example coverage mismatch")
    counts = {s: _write_cache(out_dir, s, selected[s], prepared) for s in ("train", "val")}
    edit_caps = {"source": "selected TRAIN edit target lengths (including eos), no val targets",
                 "formula": "budget=max(32,ceil(q95)); max_new_tokens=ceil(q995*1.25)+32"}
    for action in allowed_actions:
        edit_lengths = np.asarray([prepared[r["key"]][0]["length"] - prepared[r["key"]][0]["target_start"]
                                   for r in selected["train"] if r["action"] == action], dtype=np.int64)
        if not len(edit_lengths):
            raise ValueError(f"No training examples for declared action {action}")
        q95, q995 = (float(x) for x in np.quantile(edit_lengths, [0.95, 0.995]))
        edit_caps[action] = {"budget": max(32, int(np.ceil(q95))),
                             "max_new_tokens": int(np.ceil(q995*1.25))+32,
                             "q95": q95, "q995": q995, "n_train": len(edit_lengths)}
    panels = make_panels(selected["val"], seed)
    manifest = {"schema_version": "translation_aux_12.1", "allowed_actions": list(allowed_actions), "seed": seed, "smoke": smoke,
                "source_data_dir": str(data_dir), "source_manifest": str(source_manifest) if source_manifest else None,
                "train_keys": [r["key"] for r in selected["train"]],
                "val_keys": [r["key"] for r in selected["val"]],
                "planned_keys_before_smoke": planned_keys,
                "all_eligible_keys": {s: [r["key"] for r in full[s]] for s in full},
                "all_eligible_counts": {s: len(full[s]) for s in full},
                "cluster_by_key": {r["key"]: r["audit_cluster"] for rows in full.values() for r in rows},
                "counts": counts, "edit_caps": edit_caps, "filter_counts": reasons, "dependency_audit": audit,
                "panels": panels, "dev_keys": panels["dev_keys"], "report_keys": panels["report_keys"],
                "source_sha256": input_hash,
                "target_definition": "decode_delta(existing true edit item).t in its original tile frame",
                "candidate_definition": "sorted LocalSets(s,a).tiles(ALLOW_RADIUS=12 Angstrom), before/action only",
                "delta_mask_definition": "true only for existing sparse edit items; omitted candidates are unlabelled",
                "source_after_arrays_read": False, "test_shards_or_coordinates_read": False}
    # Hash bytes again at completion; abort rather than certify moving source data.
    for path, digest in input_hash.items():
        if sha256(path) != digest:
            raise RuntimeError(f"Immutable source changed during preparation: {path}")
    manifest["cache_sha256"] = {p.name: sha256(p) for p in sorted(out_dir.glob("aux_*"))}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def load_aux(out_dir, split):
    if split not in ("train", "val"):
        raise ValueError("Only train and val auxiliary caches are supported")
    out_dir = Path(out_dir)
    rows = list(read_jsonl(out_dir / f"aux_{split}.meta.jsonl.gz"))
    with np.load(out_dir / f"aux_{split}.npz", allow_pickle=False) as z:
        arrays = {name: z[name] for name in ("query_owner", "delta_target", "delta_mask", "offsets")}
    offsets = arrays["offsets"]
    n = len(arrays["query_owner"])
    if len(offsets) != len(rows) + 1 or offsets[0] != 0 or offsets[-1] != n or np.any(np.diff(offsets) < 0):
        raise ValueError("Auxiliary cache offsets do not match metadata")
    if arrays["query_owner"].shape != (n, 2) or arrays["delta_target"].shape != (n, 3) or arrays["delta_mask"].shape != (n,):
        raise ValueError("Auxiliary cache array shape mismatch")
    if not np.isfinite(arrays["delta_target"]).all():
        raise ValueError("Nonfinite auxiliary target")
    for i, row in enumerate(rows):
        if row["aux_index"] != i or row["n_queries"] != int(offsets[i+1]-offsets[i]):
            raise ValueError("Auxiliary metadata ordering mismatch")
        if row["source_split"] != split or row["n_supervised"] != int(arrays["delta_mask"][offsets[i]:offsets[i+1]].sum()):
            raise ValueError("Auxiliary supervision metadata mismatch")
    return arrays, rows


def iter_selected_examples(data_dir, meta, owners=True):
    """Yield (tokens,start,source_meta,owner,aux_index) in aux metadata order.

    Only selected examples are copied, so retaining them never pins a full shard.
    Every shard is read once, including owner only if requested.
    """
    grouped = collections.defaultdict(list)
    for i, row in enumerate(meta):
        split = row["source_split"]
        shard = row["source_shard"]
        if split not in ("train", "val") or not shard.startswith(split + "_") or Path(shard).name != shard:
            raise ValueError("Unsafe or non-train/val source shard")
        grouped[shard].append((i, row))
    found = {}
    for shard, needed in sorted(grouped.items()):
        path = Path(data_dir) / shard
        rows = list(read_jsonl(path.with_suffix(".meta.jsonl.gz")))
        with np.load(path, allow_pickle=False) as z:
            tokens, offsets, starts = z["tokens"], z["offsets"], z["target_start"]
            own = z["owner"] if owners else None
            for position, row in needed:
                idx = row["source_index"]
                if rows[idx]["key"] != row["key"]:
                    raise ValueError(f"Selected source alignment mismatch: {row['key']}")
                a, b = int(offsets[idx]), int(offsets[idx + 1])
                found[position] = (tokens[a:b].copy(), int(starts[idx]), rows[idx],
                                   own[a:b].copy() if own is not None else None, row.get("aux_index", position))
    for i in range(len(meta)):
        yield found.pop(i)
