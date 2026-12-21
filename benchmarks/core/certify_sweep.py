"""Table 2: certification sweep over tolerances.

For each modality and tolerance: the fraction of encoded structures whose
decoding meets the tolerance (forced to one by the certificate), how many
structures cannot be certified at all (intra-tile residual above epsilon),
tokens per tile, realized RMSD, the certified bound, and the Eq. (2) bound with
the number of structures where some atom exceeds Eq. (2). Per-structure rows
go to ``--out`` as JSON. With no inputs, runs on synthetic peptides.

    python scripts/certify_sweep.py --set protein=data/pilot/test/protein --set rna=data/pilot/test/rna \
        --dictionary data/dictionary.json --out results/table2.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from batoken.code import Codec, CodecConfig, UncertifiableError  # noqa: E402
from batoken.geometry import rmsd  # noqa: E402
from batoken.protonation import Protonation, attach  # noqa: E402
from batoken.structure import Structure  # noqa: E402
from batoken.tiles import TileDictionary  # noqa: E402
from batoken.tiling import tile_structure  # noqa: E402

TOLERANCES = [2.0, 1.0, 0.5, 0.25, 0.1]
_STATE: dict = {}


def _init(dictionary_path, cfg_dict, protonation_dirs):
    D = TileDictionary.load(dictionary_path) if dictionary_path else TileDictionary.builtin()
    _STATE["codec"] = Codec(D, CodecConfig.from_dict(cfg_dict))
    _STATE["protonation_dirs"] = [Path(d) for d in protonation_dirs]


def _load(path: str) -> Structure:
    s = Structure.from_pdb(path) if path.endswith(".pdb") else Structure.from_mmcif(path)
    for d in _STATE.get("protonation_dirs", []):
        cached = d / f"{Path(path).stem}.json"
        if cached.exists():
            attach(s, Protonation.load(cached))
            break
    return s


def run_structure(job: tuple[str, str, list[float]]) -> list[dict]:
    modality, path, tolerances = job
    codec: Codec = _STATE["codec"]
    rows = []
    try:
        tiling = tile_structure(_load(path), codec.dictionary, codec.ligand_fragmenter)
    except Exception as e:  # noqa: BLE001
        return [{"modality": modality, "id": Path(path).stem, "error": f"tiling: {e}"}]
    base = {"modality": modality, "id": Path(path).stem, "coverage": tiling.coverage,
            "n_entities": len(tiling.entities), "protonation_given": tiling.protonation_given,
            "protonation_default": tiling.protonation_default}
    for eps in tolerances:
        row = dict(base, epsilon=eps)
        t0 = time.perf_counter()
        try:
            res = codec.encode(tiling=tiling, epsilon=eps)
        except UncertifiableError as e:
            rows.append(dict(row, status="uncertifiable", detail=str(e)))
            continue
        except Exception as e:  # noqa: BLE001
            rows.append(dict(row, status="error", detail=f"{type(e).__name__}: {e}"))
            continue
        dec = codec.decode(res.tokens)
        err = np.linalg.norm(dec.coords - res.target_coords, axis=1)
        frame_err = np.linalg.norm(dec.coords - res.ideal_coords, axis=1)
        c = res.certificate
        rows.append(dict(
            row, status="ok", k=c.k, k_torsion=c.k_torsion, n_tiles=c.n_tiles, n_atoms=c.n_atoms,
            n_tokens=c.n_tokens, tokens_per_tile=c.n_tokens / c.n_tiles,
            bits_per_atom=codec.vocab.bits(res.tokens) / c.n_atoms,
            realized_rmsd=rmsd(dec.coords, res.target_coords), max_atom_error=float(err.max()),
            rmsd_bound=c.rmsd_bound, residual_rms=c.residual_rms, paper_bound=c.paper_bound,
            closed_form_bound=c.closed_form_bound, max_edge=c.max_edge, diameter=c.diameter,
            closed_form_violated=bool(rmsd(dec.coords, res.target_coords) > c.closed_form_bound + 1e-9),
            depth=c.depth, rho=c.rho,
            atom_bound_violations=int(np.sum(err > res.bound_terms.bounds(c.k) + 1e-9)),
            eq2_violated=bool(err.max() > c.paper_bound),
            max_frame_error=float(frame_err.max()), eq2_frame_violated=bool(frame_err.max() > c.paper_bound),
            seconds=time.perf_counter() - t0))
    return rows


def summarize(rows: list[dict], modality: str, tolerances: list[float]) -> str:
    lines = [f"\n### {modality}",
             "| eps (A) | Met | Uncert. | Tokens/tile | Bits/atom | Realized RMSD | Bound eps_k | Eq.(2') | "
             "Eq.(2) | Eq.(2) viol. (total / frame only) | k |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for eps in tolerances:
        rs = [r for r in rows if r.get("modality") == modality and r.get("epsilon") == eps]
        ok = [r for r in rs if r.get("status") == "ok"]
        unc = sum(r.get("status") == "uncertifiable" for r in rs)
        if not ok:
            lines.append(f"| {eps} | - | {unc}/{len(rs)} | - | - | - | - | - | - | - | - |")
            continue
        met = np.mean([r["realized_rmsd"] <= eps for r in ok])
        m = lambda key: np.mean([r[key] for r in ok])  # noqa: E731
        lines.append(f"| {eps} | {met:.3f} | {unc}/{len(rs)} | {m('tokens_per_tile'):.1f} | "
                     f"{m('bits_per_atom'):.1f} | {m('realized_rmsd'):.3f} | {m('rmsd_bound'):.3f} | "
                     f"{m('closed_form_bound'):.3f} | {m('paper_bound'):.3f} | {sum(r['eq2_violated'] for r in ok)} / "
                     f"{sum(r['eq2_frame_violated'] for r in ok)} of {len(ok)} | {m('k'):.1f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[], help="modality=directory (repeatable)")
    ap.add_argument("--dictionary")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--tree", default=None)
    ap.add_argument("--tolerances", type=float, nargs="*", default=TOLERANCES)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", help="per-structure JSON rows")
    ap.add_argument("--protonation-dir", nargs="*", default=[],
                    help="directories of cached protonation labels (scripts/assign_protonation.py); "
                         "residues without a cached label use the model-pKa fallback")
    args = ap.parse_args()

    cfg = CodecConfig.from_yaml(args.config) if Path(args.config).exists() else CodecConfig()
    if args.tree:
        cfg.tree = args.tree
    jobs = []
    for spec in args.set:
        modality, directory = spec.split("=", 1)
        jobs += [(modality, str(p), args.tolerances) for p in sorted(Path(directory).glob("*"))
                 if p.suffix in (".pdb", ".cif")]
    if not jobs:
        sys.exit("give at least one --set modality=directory")

    rows = []
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.dictionary, cfg.to_dict(), args.protonation_dir)) as ex:
        for n, out in enumerate(ex.map(run_structure, jobs), 1):
            rows += out
            if n % 20 == 0:
                print(f"  {n}/{len(jobs)} structures", file=sys.stderr)

    errors = [r for r in rows if r.get("status") == "error" or "error" in r]
    print(f"structures: {len(jobs)}, tree: {cfg.tree}, errors: {len(errors)}")
    for r in errors[:10]:
        print("  error", r["id"], r.get("detail", r.get("error")))
    for modality in dict.fromkeys(j[0] for j in jobs):
        cov = [r["coverage"] for r in rows if r.get("modality") == modality and "coverage" in r]
        print(f"\n{modality}: mean tile coverage {np.mean(cov):.4f} over {len(set(r['id'] for r in rows if r.get('modality') == modality))} structures")
        print(summarize(rows, modality, args.tolerances))
    seen = {r["id"]: r for r in rows if "protonation_given" in r}
    pg = sum(r["protonation_given"] for r in seen.values())
    pd = sum(r["protonation_default"] for r in seen.values())
    if pg or pd:
        print(f"\ntitratable residues: {pg} with predicted labels, {pd} with the model-pKa fallback")
    viol = sum(r.get("atom_bound_violations", 0) for r in rows)
    print(f"\natoms exceeding their certified per-atom bound: {viol}")
    print(f"encodings whose realized RMSD exceeds the closed-form Eq. (2'): "
          f"{sum(r.get('closed_form_violated', False) for r in rows)}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
