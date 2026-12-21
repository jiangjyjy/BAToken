"""Prepare the data splits of Sec. 4.1 / Table 7 for proteins and RNA.

Proteins: CATH S40 domains are the training pool, with every domain removed
whose sequence is >= ``--max-identity`` identical (local alignment, over the
shorter sequence) to a CASP14 or CASP15 target, which are held out as the test
set. Public CASP14 targets are whole chains; CASP15 is only public as
evaluation domains.

RNA: the structurally dissimilar train / test split of RNA3DB. One chain per
cluster (X-ray first, then best resolution, then id) so clusters are not
counted more than once.

    python scripts/prepare_splits.py --raw data/raw --out data/splits
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

THREE_TO_ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
                "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
                "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M"}


def pdb_sequence(text: str) -> str:
    seq, last = [], None
    for line in text.splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            key = (line[21], line[22:27])
            if key != last:
                seq.append(THREE_TO_ONE.get(line[17:20].strip(), "X"))
                last = key
    return "".join(seq)


# ---------------------------------------------------------------- identity
_ALIGNER = None
_TARGETS: list[tuple[str, str]] = []


def _init_aligner(targets):
    global _ALIGNER, _TARGETS
    from Bio import Align
    from Bio.Align import substitution_matrices
    a = Align.PairwiseAligner(mode="local", open_gap_score=-11, extend_gap_score=-1)
    a.substitution_matrix = substitution_matrices.load("BLOSUM62")
    _ALIGNER, _TARGETS = a, targets


def _kmers(s: str, k: int = 3) -> set[str]:
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def max_identity(job: tuple[str, str]) -> tuple[str, float, str]:
    """Highest identity of ``seq`` to any target: identical aligned pairs / shorter length."""
    name, seq = job
    best, who = 0.0, ""
    km = _kmers(seq)
    for tname, tseq in _TARGETS:
        if len(km & _kmers(tseq)) < 3:          # cheap prefilter; unrelated pairs share almost no 3-mers
            continue
        aln = next(iter(_ALIGNER.align(seq, tseq)), None)
        if aln is None:      # no positively-scoring local alignment despite the k-mer prefilter
            continue
        ident = sum(seq[i] == tseq[j] for (a0, a1), (b0, b1) in zip(*aln.aligned)
                    for i, j in zip(range(a0, a1), range(b0, b1)))
        ident /= min(len(seq), len(tseq))
        if ident > best:
            best, who = ident, tname
    return name, best, who


# ---------------------------------------------------------------- proteins
def prepare_proteins(raw: Path, out: Path, max_identity_cut: float, workers: int) -> dict:
    test_dir = out / "test" / "protein"
    test_dir.mkdir(parents=True, exist_ok=True)
    targets = []
    for src, prefix in ((raw / "casp14_T", "casp14_"), (raw / "casp15_dom", "casp15_")):
        for p in sorted(src.glob("*.pdb")):
            text = p.read_text(encoding="utf-8", errors="replace")
            seq = pdb_sequence(text)
            if len(seq) < 20:
                continue
            dst = test_dir / f"{prefix}{p.name}"
            shutil.copy(p, dst)
            targets.append((dst.stem, seq))
    print(f"protein test (CASP14 + CASP15): {len(targets)} targets")

    cath_dir = out / "cath"
    cath_dir.mkdir(parents=True, exist_ok=True)
    seqs = {}
    with tarfile.open(raw / "cath-S40.pdb.tgz", "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = Path(m.name).name
            text = tf.extractfile(m).read().decode("utf-8", errors="replace")
            (cath_dir / f"{name}.pdb").write_text(text, encoding="utf-8")
            seqs[name] = pdb_sequence(text)
    print(f"CATH S40 domains extracted: {len(seqs)}")

    with ProcessPoolExecutor(workers, initializer=_init_aligner, initargs=(targets,)) as ex:
        hits = list(ex.map(max_identity, seqs.items(), chunksize=64))
    removed = {n: (ident, who) for n, ident, who in hits if ident >= max_identity_cut}
    train = sorted(n for n in seqs if n not in removed)
    (out / "protein_train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (out / "protein_holdout_removed.json").write_text(
        json.dumps({n: {"identity": round(i, 3), "casp": w} for n, (i, w) in sorted(removed.items())}, indent=1),
        encoding="utf-8")
    print(f"CATH domains removed at >= {max_identity_cut:.0%} identity to a CASP target: {len(removed)}; "
          f"train pool: {len(train)}")
    return {"protein_test": len(targets), "cath_total": len(seqs), "cath_removed": len(removed),
            "cath_train": len(train)}


# --------------------------------------------------------------------- RNA
def chain_rank(chains: dict[str, dict]) -> list[str]:
    """Chains of a cluster in order of preference: X-ray first, then best resolution, then id."""
    def key(item):
        cid, meta = item
        xray = meta.get("structure_method", "") == "x-ray diffraction"
        res = meta.get("resolution") or 99.0
        return (not xray, res, cid)
    return [cid for cid, _ in sorted(chains.items(), key=key)]


def prepare_rna(raw: Path, out: Path) -> dict:
    """One chain per cluster: the most preferred chain that the mmCIF release actually contains."""
    split = json.loads((raw / "rna3db-jsons" / "split.json").read_text(encoding="utf-8"))
    ranks, chain_meta = {}, {}
    for split_name, dst in (("train_set", "train"), ("test_set", "test")):
        for comp, clusters in split[split_name].items():
            for cluster, chains in clusters.items():
                ranks[(split_name, comp, cluster)] = (dst, {c: r for r, c in enumerate(chain_rank(chains))})
                for c, m in chains.items():
                    chain_meta[(split_name, comp, cluster, c)] = m
    print(f"RNA3DB clusters: train {sum(v[0] == 'train' for v in ranks.values())}, "
          f"test {sum(v[0] == 'test' for v in ranks.values())}")
    chosen: dict[tuple, tuple[int, Path]] = {}
    with tarfile.open(raw / "rna3db-mmcifs.tar.xz", "r|xz") as tf:
        for m in tf:
            parts = Path(m.name).parts
            if not m.isfile() or len(parts) != 5:
                continue
            _, split_name, comp, cluster, fname = parts
            key = (split_name, comp, cluster)
            if key not in ranks:
                continue
            dst, rank = ranks[key]
            r = rank.get(Path(fname).stem, len(rank))
            if key in chosen and chosen[key][0] <= r:
                continue
            d = out / dst / "rna"
            d.mkdir(parents=True, exist_ok=True)
            if key in chosen:
                chosen[key][1].unlink()
            (d / fname).write_bytes(tf.extractfile(m).read())
            chosen[key] = (r, d / fname)
    meta = {p.stem: {"split": ranks[k][0], "component": k[1], "cluster": k[2], "preference_rank": r,
                     **chain_meta.get((*k, p.stem), {})} for k, (r, p) in chosen.items()}
    (out / "rna_manifest.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    found = Counter(v["split"] for v in meta.values())
    missing = {s: sum(v[0] == s for v in ranks.values()) - found[s] for s in ("train", "test")}
    print(f"RNA chains extracted: {dict(found)}; clusters with no chain in the mmCIF release: {missing}")
    return {"rna_train": found["train"], "rna_test": found["test"], "rna_clusters_missing": missing}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--max-identity", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", choices=["protein", "rna"])
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if args.only in (None, "protein"):
        summary |= prepare_proteins(raw, out, args.max_identity, args.workers)
    if args.only in (None, "rna"):
        summary |= prepare_rna(raw, out)
    summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
