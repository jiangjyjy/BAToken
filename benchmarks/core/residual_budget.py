"""Where does the intra-tile residual come from? (Issue #3: epsilon = 0.1 A is only partly reachable.)

For each test structure, the intra-tile residual r_a (the floor of the
certificate) is split into what each extra intra-tile degree of freedom would
remove, measured by refitting rather than by changing the format:

* torsion quantization: residual at the chosen torsion level minus the residual at exact torsions;
* bond angles: rebuild each tile's Z-matrix with the observed bond angles (template bond lengths);
* bond lengths: additionally use the observed bond lengths, which leaves ring-closure and frame effects.

Reports, per option, the median RMS residual and the fraction of structures
whose residual floor is at most 0.8 epsilon, a necessary condition for a
certificate (the frame code needs the rest of the budget). It is an estimate
from refitting, not a re-encoding.

    python scripts/residual_budget.py --set protein=data/splits/test/protein --set rna=data/splits/test/rna
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from batoken.geometry.se3 import frame_from_three_atoms  # noqa: E402
from batoken.structure import Structure  # noqa: E402
from batoken.tiles import TileDictionary  # noqa: E402
from batoken.tiles.refine import zmatrix  # noqa: E402
from batoken.tiling import tile_structure  # noqa: E402

_D: TileDictionary | None = None


def _init(path: str) -> None:
    global _D
    _D = TileDictionary.load(path)


def _rms(x) -> float:
    x = np.concatenate(x) if isinstance(x, list) else x
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def analyse(job: tuple[str, str]) -> dict | None:
    modality, path = job
    D = _D
    try:
        s = Structure.from_pdb(path) if path.endswith(".pdb") else Structure.from_mmcif(path)
        tiling = tile_structure(s, D)
    except Exception:  # noqa: BLE001
        return None
    if not tiling.tiles:
        return None
    exact, angles, lengths, by_kind = [], [], [], {}
    for ti in tiling.tiles:
        t = D[ti.template]
        x = tiling.structure.coords[ti.atoms]
        loc = frame_from_three_atoms(*x[list(t.frame_atoms)]).apply_inverse(x)
        r_exact = np.linalg.norm(t.build(t.measure_torsions(loc)) - loc, axis=1)
        exact.append(r_exact)
        by_kind.setdefault(t.kind, []).append(r_exact)
        z = zmatrix(t)
        if z is None:
            angles.append(r_exact)
            lengths.append(r_exact)
            continue
        ref, obs = z.measure(t.coords), z.measure(loc)
        dih = np.zeros(len(ref), dtype=bool)
        dih[z.dihedral_slots()] = True
        ang = np.zeros(len(ref), dtype=bool)
        ang[2] = True
        ang[4::3] = True                         # bond angle slots: 2, then 3 + 3i + 1
        bond = ~(dih | ang)
        v = ref.copy()
        v[ang] = obs[ang]                        # observed bond angles, template bond lengths and ring dihedrals
        ta = t.__class__.from_dict({**t.to_dict(), "coords": z.build(v, t.n_atoms).tolist()})
        angles.append(np.linalg.norm(ta.build(ta.measure_torsions(loc)) - loc, axis=1))
        v[bond] = obs[bond]
        tl = t.__class__.from_dict({**t.to_dict(), "coords": z.build(v, t.n_atoms).tolist()})
        lengths.append(np.linalg.norm(tl.build(tl.measure_torsions(loc)) - loc, axis=1))
    return {"modality": modality, "id": Path(path).stem, "exact_torsions": _rms(exact),
            "with_bond_angles": _rms(angles), "with_bond_lengths": _rms(lengths),
            "by_kind": {k: _rms(v) for k, v in by_kind.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--dictionary", default="data/dictionary_paper.json")
    ap.add_argument("--sweep", default="results/table2_paper_fenwick.json",
                    help="Table 2 rows, for the residual at the chosen torsion level and the frame slope")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/residual_budget.json")
    args = ap.parse_args()

    jobs = []
    for spec in args.set:
        m, d = spec.split("=", 1)
        jobs += [(m, str(p)) for p in sorted(Path(d).glob("*")) if p.suffix in (".pdb", ".cif")]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.dictionary,)) as ex:
        rows = [r for r in ex.map(analyse, jobs, chunksize=4) if r]

    sweep = json.loads(Path(args.sweep).read_text(encoding="utf-8"))
    print(f"structures analysed: {len(rows)}")
    print("| modality | quantized torsions (as encoded) | exact torsions | + bond angles | + bond lengths |")
    print("|---|---|---|---|---|")
    for m in dict.fromkeys(r["modality"] for r in rows):
        rs = [r for r in rows if r["modality"] == m]
        enc = {r["id"]: r for r in sweep if r.get("modality") == m and r.get("epsilon") == 0.25
               and r.get("status") == "ok"}
        q = np.median([enc[r["id"]]["residual_rms"] for r in rs if r["id"] in enc]) if enc else float("nan")
        print(f"| {m} | {q:.3f} | {np.median([r['exact_torsions'] for r in rs]):.3f} | "
              f"{np.median([r['with_bond_angles'] for r in rs]):.3f} | {np.median([r['with_bond_lengths'] for r in rs]):.3f} |")

    print("\nfraction of structures whose residual floor is below the tolerance (necessary for a certificate):")
    print("| modality | eps | exact torsions | + bond angles | + bond lengths |")
    print("|---|---|---|---|---|")
    for m in dict.fromkeys(r["modality"] for r in rows):
        rs = [r for r in rows if r["modality"] == m]
        for eps in (0.25, 0.1):
            # the frame code needs some margin; require floor <= 0.8 eps (k grows by ~2 for the last 20%)
            f = lambda key: np.mean([r[key] <= 0.8 * eps for r in rs])  # noqa: E731
            print(f"| {m} | {eps} | {f('exact_torsions'):.2f} | {f('with_bond_angles'):.2f} | {f('with_bond_lengths'):.2f} |")
    Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
