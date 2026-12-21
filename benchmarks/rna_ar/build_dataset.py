"""Leak-free RNA3DB full-length all-atom dataset builder for BAToken autoregressive generation.

Reads `train_set` chains directly from `data/raw/rna3db-mmcifs.tar.xz` (zero overlap with
`test_set` structural components) and frozen `test_set` representatives from `data/splits/test/rna`.
Encodes identical verified chains under both `fenwick` and `chain` trees at fixed `(k, kt)`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time

import numpy as np

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(CODE))

from batoken.code.codec import Codec, CodecConfig
from batoken.structure import Structure
from batoken.tiles.dictionary import TileDictionary

from rna_grammar import (
    CANONICAL_RNA_BASES,
    RNAGrammarParser,
    is_clean_canonical_rna_code,
    make_rna_prefix,
)

# Worker globals for fast multiprocessing
_DICT = None
_CODECS = None
_K = 3
_KT = 1
_MIN_NT = 16
_MAX_NT = 128


def _init_worker(dict_path: str, trees: tuple[str, ...], k: int, kt: int, min_nt: int, max_nt: int):
    global _DICT, _CODECS, _K, _KT, _MIN_NT, _MAX_NT
    _DICT = TileDictionary.load(dict_path)
    _CODECS = {t: Codec(_DICT, CodecConfig(tree=t, torsion_levels=kt)) for t in trees}
    _K, _KT, _MIN_NT, _MAX_NT = k, kt, min_nt, max_nt


def _encode_one(job: tuple[str, str, str, str, bytes]) -> dict:
    """Encode one mmCIF byte payload under all requested trees and verify strict grammar round-trip."""
    chain_id, split, component, cluster, raw_bytes = job
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".cif", delete=False) as tf:
            tf.write(raw_bytes)
            tmp_path = tf.name
        s = Structure.from_mmcif(tmp_path)
    except Exception as e:
        return {"id": chain_id, "ok": False, "reason": f"parse_cif:{type(e).__name__}"}
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    # Quick length check before tiling
    n_res = len(s.residues())
    if n_res < _MIN_NT or n_res > _MAX_NT + 16:
        return {"id": chain_id, "ok": False, "reason": "res_len_range"}

    encoded = {}
    raw_bits = {}
    c4_coords = None
    seq = None
    n_nt = None
    n_atoms = None

    for tree, codec in _CODECS.items():
        try:
            res = codec.encode(s, k=_K)
        except Exception as e:
            return {"id": chain_id, "ok": False, "reason": f"encode_{tree}:{type(e).__name__}"}

        if not is_clean_canonical_rna_code(res.code, _DICT):
            return {"id": chain_id, "ok": False, "reason": "non_canonical_or_unpaired"}

        # Check all heavy atoms covered (no silently dropped canonical nucleotides)
        if res.tiling.coverage < 0.98:
            return {"id": chain_id, "ok": False, "reason": "low_tile_coverage"}

        cur_nt = len(res.code.entities[0].tiles) // 2
        if cur_nt < _MIN_NT or cur_nt > _MAX_NT:
            return {"id": chain_id, "ok": False, "reason": "nt_len_range"}

        # Verify strict RNAGrammarParser acceptance (guarantees train/sample grammar identity!)
        toks = res.tokens
        prefix = make_rna_prefix(codec.vocab, _K, _KT)
        if toks[: len(prefix)] != prefix:
            return {"id": chain_id, "ok": False, "reason": "prefix_mismatch"}
        try:
            parser = RNAGrammarParser(codec.vocab, _K, _KT, min_nt=_MIN_NT, max_nt=_MAX_NT)
            parser.feed_prefix_body(toks[len(prefix) :])
            if not parser.done:
                return {"id": chain_id, "ok": False, "reason": "parser_incomplete"}
        except Exception as e:
            return {"id": chain_id, "ok": False, "reason": f"grammar_reject:{type(e).__name__}"}

        dec = codec.decode(res.code)
        if not np.isfinite(dec.coords).all():
            return {"id": chain_id, "ok": False, "reason": "nonfinite_coords"}

        if c4_coords is None:
            pts = []
            bases = []
            for ti in range(0, len(dec.tile_templates), 2):
                tpl = _DICT[dec.tile_templates[ti]]
                bases.append(tpl.component)
                sl = dec.tile_slices[ti]
                names = dec.atom_names[sl]
                if "C4'" not in names:
                    return {"id": chain_id, "ok": False, "reason": "missing_c4"}
                pts.append(dec.coords[sl][names.index("C4'")])
            c4_coords = np.asarray(pts, dtype=np.float32)
            seq = "".join(bases)
            n_nt = cur_nt
            n_atoms = int(len(dec.coords))

        encoded[tree] = np.asarray(toks, dtype=np.uint16)
        raw_bits[tree] = float(codec.vocab.bits(toks))

    return {
        "id": chain_id,
        "ok": True,
        "split": split,
        "component": component,
        "cluster": cluster,
        "n_nt": int(n_nt),
        "n_atoms": int(n_atoms),
        "sequence": seq,
        "c4_coords": c4_coords,
        "tokens": encoded,
        "raw_bits": raw_bits,
    }


def _cluster_hash_rank(cluster_id: str) -> str:
    return hashlib.sha256(f"rna3db_stage5_val:{cluster_id}".encode()).hexdigest()


def build(out_dir: Path, trees: tuple[str, ...] = ("fenwick", "chain"), k: int = 3, kt: int = 1,
          min_nt: int = 16, max_nt: int = 128, max_per_cluster: int = 8,
          val_cluster_frac: float = 0.10, workers: int = 6, max_train_scan: int = 0):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    dict_path = str(REPO / "data/dictionary_paper.json")
    split_json = json.loads((REPO / "data/raw/rna3db-jsons/split.json").read_text())

    # 1. Index frozen test_set components & chains from data/splits/test/rna
    test_meta_by_id = {}
    test_components = set()
    for comp, clusters in split_json["test_set"].items():
        test_components.add(comp)
        for cl, chains in clusters.items():
            for cid, info in chains.items():
                test_meta_by_id[cid] = (comp, cl, info.get("length", 0))

    test_files = sorted((REPO / "data/splits/test/rna").glob("*.cif"))
    jobs: list[tuple[str, str, str, str, bytes]] = []
    skipped_pre = {"test_len": 0, "train_len": 0, "train_cluster_cap": 0}

    for f in test_files:
        cid = f.stem
        comp, cl, length = test_meta_by_id.get(cid, ("unknown_test", cid, 0))
        if length and (length < min_nt or length > max_nt + 16):
            skipped_pre["test_len"] += 1
            continue
        jobs.append((cid, "test", comp, cl, f.read_bytes()))

    # 2. Index train_set clusters (deterministic train/val cluster split strictly inside train_set!)
    train_meta_by_path: dict[str, tuple[str, str, str, int]] = {}
    train_clusters = sorted(
        {cl for comp, clusters in split_json["train_set"].items() for cl in clusters.keys()},
        key=_cluster_hash_rank,
    )
    n_val_cl = max(1, int(round(len(train_clusters) * val_cluster_frac)))
    val_cluster_set = set(train_clusters[:n_val_cl])
    train_cluster_set = set(train_clusters[n_val_cl:])
    assert not (val_cluster_set & train_cluster_set)

    train_components = set(split_json["train_set"].keys())
    assert not (train_components & test_components), "Component leakage between train_set and test_set!"

    for comp, clusters in split_json["train_set"].items():
        for cl, chains in clusters.items():
            # Deterministic ordering of chains within a cluster, capped at max_per_cluster
            eligible = [
                (cid, info.get("length", 0))
                for cid, info in chains.items()
                if min_nt <= info.get("length", 0) <= max_nt + 16
            ]
            skipped_pre["train_len"] += len(chains) - len(eligible)
            eligible.sort(key=lambda x: hashlib.sha256(x[0].encode()).hexdigest())
            if len(eligible) > max_per_cluster:
                skipped_pre["train_cluster_cap"] += len(eligible) - max_per_cluster
                eligible = eligible[:max_per_cluster]
            sp_name = "val" if cl in val_cluster_set else "train"
            for cid, length in eligible:
                rel = f"rna3db-mmcifs/train_set/{comp}/{cl}/{cid}.cif"
                train_meta_by_path[rel] = (cid, sp_name, comp, cl)

    print(
        f"Indexed {len(jobs)} test candidates and {len(train_meta_by_path)} train/val candidates "
        f"(val clusters={len(val_cluster_set)}, train clusters={len(train_cluster_set)})."
    )

    # Stream tar.xz once and grab only the selected train/val mmCIF bytes!
    tar_path = REPO / "data/raw/rna3db-mmcifs.tar.xz"
    n_found = 0
    with tarfile.open(tar_path, "r:xz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            meta = train_meta_by_path.get(member.name)
            if meta is None:
                continue
            cid, sp_name, comp, cl = meta
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            jobs.append((cid, sp_name, comp, cl, fobj.read()))
            n_found += 1
            if max_train_scan and n_found >= max_train_scan:
                break

    print(f"Extracted {n_found} train/val CIFs from tar.xz in {time.time() - t0:.1f}s; encoding {len(jobs)} total...")

    # Parallel encode & grammar verification
    kept = []
    reject_counts: dict[str, int] = {}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(dict_path, trees, k, kt, min_nt, max_nt),
    ) as pool:
        for res in pool.map(_encode_one, jobs, chunksize=8):
            if res["ok"]:
                kept.append(res)
            else:
                r = res["reason"]
                reject_counts[r] = reject_counts.get(r, 0) + 1

    # Deterministic order: sort by (split, component, cluster, id)
    kept.sort(key=lambda r: (r["split"], r["component"], r["cluster"], r["id"]))

    # Final strict zero-leakage assertions!
    tr_comps = {r["component"] for r in kept if r["split"] in ("train", "val")}
    te_comps = {r["component"] for r in kept if r["split"] == "test"}
    tr_cls = {r["cluster"] for r in kept if r["split"] == "train"}
    va_cls = {r["cluster"] for r in kept if r["split"] == "val"}
    assert not (tr_comps & te_comps), f"LEAKAGE train/val vs test components: {tr_comps & te_comps}"
    assert not (tr_cls & va_cls), f"LEAKAGE train vs val clusters: {tr_cls & va_cls}"

    # Cluster-balanced sampling weights on train: w_c = |cluster|^{-0.75}
    cl_sizes: dict[str, int] = {}
    for r in kept:
        if r["split"] == "train":
            cl_sizes[r["cluster"]] = cl_sizes.get(r["cluster"], 0) + 1

    weights = np.array(
        [cl_sizes[r["cluster"]] ** (-0.75) if r["split"] == "train" else 1.0 for r in kept],
        dtype=np.float32,
    )
    split_map = {"train": 0, "val": 1, "test": 2}
    split_ids = np.array([split_map[r["split"]] for r in kept], dtype=np.int8)
    n_nts = np.array([r["n_nt"] for r in kept], dtype=np.int32)
    n_atoms = np.array([r["n_atoms"] for r in kept], dtype=np.int32)
    ids = np.array([r["id"] for r in kept], dtype=object)
    clusters = np.array([r["cluster"] for r in kept], dtype=object)
    components = np.array([r["component"] for r in kept], dtype=object)
    sequences = np.array([r["sequence"] for r in kept], dtype=object)

    c4_concat = np.concatenate([r["c4_coords"] for r in kept], axis=0).astype(np.float32)
    c4_offsets = np.zeros(len(kept) + 1, dtype=np.int64)
    np.cumsum([len(r["c4_coords"]) for r in kept], out=c4_offsets[1:])

    saved_files = {}
    for tree in trees:
        tok_list = [r["tokens"][tree] for r in kept]
        tok_concat = np.concatenate(tok_list, axis=0).astype(np.uint16)
        tok_offsets = np.zeros(len(kept) + 1, dtype=np.int64)
        np.cumsum([len(x) for x in tok_list], out=tok_offsets[1:])
        rbits = np.array([r["raw_bits"][tree] for r in kept], dtype=np.float64)

        npz_path = out_dir / f"rna_ar_{tree}_k{k}_kt{kt}.npz"
        np.savez_compressed(
            npz_path,
            tokens=tok_concat,
            tok_offsets=tok_offsets,
            raw_bits=rbits,
            split_ids=split_ids,
            weights=weights,
            n_nt=n_nts,
            n_atoms=n_atoms,
            ids=ids,
            clusters=clusters,
            components=components,
            sequences=sequences,
            c4_coords=c4_concat,
            c4_offsets=c4_offsets,
            meta=np.array([json.dumps({"tree": tree, "k": k, "kt": kt, "min_nt": min_nt, "max_nt": max_nt})], dtype=object),
        )
        saved_files[tree] = {
            "path": str(npz_path),
            "bytes": npz_path.stat().st_size,
            "sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
            "total_tokens": int(len(tok_concat)),
            "median_toks_per_nt": float(np.median(np.diff(tok_offsets) / n_nts)),
            "max_seq_tokens": int(np.max(np.diff(tok_offsets))),
        }

    summary = {
        "k": k,
        "kt": kt,
        "min_nt": min_nt,
        "max_nt": max_nt,
        "max_per_cluster": max_per_cluster,
        "val_cluster_frac": val_cluster_frac,
        "elapsed_s": round(time.time() - t0, 2),
        "skipped_pre": skipped_pre,
        "reject_counts": reject_counts,
        "counts": {
            sp: int(np.sum(split_ids == idx)) for sp, idx in split_map.items()
        },
        "distinct_clusters": {
            sp: len({r["cluster"] for r in kept if r["split"] == sp}) for sp in split_map
        },
        "distinct_components": {
            sp: len({r["component"] for r in kept if r["split"] == sp}) for sp in split_map
        },
        "zero_leakage_verified": True,
        "files": saved_files,
    }
    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trees", nargs="+", default=["fenwick", "chain"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--kt", type=int, default=1)
    ap.add_argument("--min-nt", type=int, default=16)
    ap.add_argument("--max-nt", type=int, default=128)
    ap.add_argument("--max-per-cluster", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-train-scan", type=int, default=0)
    args = ap.parse_args()
    build(
        args.out,
        trees=tuple(args.trees),
        k=args.k,
        kt=args.kt,
        min_nt=args.min_nt,
        max_nt=args.max_nt,
        max_per_cluster=args.max_per_cluster,
        workers=args.workers,
        max_train_scan=args.max_train_scan,
    )
