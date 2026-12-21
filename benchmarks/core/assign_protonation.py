"""Predict protonation states (PDB2PQR + PROPKA) for every structure in a directory and cache them.

One JSON per structure (``<out>/<stem>.json``) with the labels, the pH used and
where it came from (file header, or the 7.0 default), and how many residues fell
back to the model pKa. Existing files are kept unless --overwrite.

    python scripts/assign_protonation.py data/splits/test/protein --out data/protonation/test_protein
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from batoken.protonation import assign_protonation  # noqa: E402
from batoken.structure import Structure  # noqa: E402


def run(job: tuple[str, str, float | None]) -> dict:
    path, out, ph = job
    try:
        s = Structure.from_pdb(path) if path.endswith(".pdb") else Structure.from_mmcif(path)
        prot = assign_protonation(s, ph=ph)
        prot.save(out)
        return {"id": Path(path).stem, **{k: v for k, v in prot.to_json().items() if k != "labels"}}
    except Exception as e:  # noqa: BLE001
        return {"id": Path(path).stem, "error": f"{type(e).__name__}: {e}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ph", type=float, help="override the pH for every structure")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = [p for d in args.dirs for p in sorted(Path(d).glob("*")) if p.suffix in (".pdb", ".cif")]
    jobs = [(str(p), str(out / f"{p.stem}.json"), args.ph) for p in files
            if args.overwrite or not (out / f"{p.stem}.json").exists()]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(run, jobs))

    errors = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    counts, methods, ph_src = Counter(), Counter(), Counter()
    for r in ok:
        counts.update(r["counts"])
        methods[r["method"]] += 1
        ph_src[r["ph_source"]] += 1
    n_pred, n_fb = sum(r["n_predicted"] for r in ok), sum(r["n_fallback"] for r in ok)
    print(f"structures: {len(files)} ({len(jobs)} computed, {len(errors)} errors)")
    print(f"method: {dict(methods)}; pH source: {dict(ph_src)}")
    print(f"titratable residues: {n_pred} predicted by PDB2PQR, {n_fb} by model-pKa fallback")
    print("states:", dict(sorted(counts.items())))
    for r in errors[:10]:
        print("  error", r["id"], r["error"])
    fails = [r for r in ok if r["message"]]
    for r in fails[:10]:
        print("  fallback", r["id"], r["message"])
    (out / "_summary.json").write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
