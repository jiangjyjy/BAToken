"""Serialization stability: re-encode structures after coordinate noise and compare the strings.

A world model compares the code of a structure before and after an action, so
the same chemistry should serialize to the same tile order, tree and token
layout. For each tree mode this reports, over the given structures: the
fraction of tiles with the same identity at the same position, the fraction
with the same parent, the fraction of structures whose token-class layout is
identical, and why tiles changed identity or lattice.

    python scripts/serialization_stability.py data/splits/test/protein data/splits/test/rna --noise 0.3
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from batoken.code import Codec, CodecConfig  # noqa: E402
from batoken.structure import Structure  # noqa: E402
from batoken.tiles import TileDictionary  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--per-dir", type=int, default=20)
    ap.add_argument("--noise", type=float, default=0.3, help="RMS coordinate noise per atom, Angstrom")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--trees", nargs="+", default=["min_depth", "fenwick"])
    ap.add_argument("--dictionary", default="data/dictionary_paper.json")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    D = TileDictionary.load(args.dictionary)
    files = [f for d in args.dirs for f in sorted(p for p in Path(d).glob("*") if p.suffix in (".pdb", ".cif"))
             [:args.per_dir]]
    rng = np.random.default_rng(0)
    pairs = []
    for f in files:
        s = Structure.from_pdb(f) if f.suffix == ".pdb" else Structure.from_mmcif(f)
        n = s.subset(np.arange(s.n_atoms))
        n.coords = s.coords + rng.normal(0, args.noise / np.sqrt(3), s.coords.shape)
        pairs.append((f.stem, s, n))

    print(f"{len(pairs)} structures, RMS noise {args.noise} A, k={args.k}")
    print("| tree | same tile at same position | same parent | identical token layout | identity changes | lattice changes |")
    print("|---|---|---|---|---|---|")
    for tree in args.trees:
        cfg = CodecConfig.from_yaml(args.config)
        cfg.tree = tree
        codec = Codec(D, cfg)
        v = codec.vocab
        same_tile, same_parent, same_layout, why, lattice, n_tiles = [], [], [], Counter(), 0, 0
        for _, s, n in pairs:
            try:
                a, b = codec.encode(s, k=args.k), codec.encode(n, k=args.k)
            except ValueError:
                continue
            ta = [t for e in a.code.entities for t in e.tiles]
            tb = [t for e in b.code.entities for t in e.tiles]
            if len(ta) != len(tb):
                same_tile.append(0.0)
                same_parent.append(0.0)
                same_layout.append(0.0)
                continue
            n_tiles += len(ta)
            same_tile.append(np.mean([x.template == y.template for x, y in zip(ta, tb)]))
            same_parent.append(np.mean([x.parent == y.parent for x, y in zip(ta, tb)]))
            same_layout.append(float([v.lookup(t)[0] for t in a.tokens] == [v.lookup(t)[0] for t in b.tokens]))
            for x, y in zip(ta, tb):
                if x.template != y.template:
                    same = D[x.template].name.split("~")[0] == D[y.template].name.split("~")[0]
                    why["ring conformer" if same else "other"] += 1
                lattice += x.far != y.far
        print(f"| {tree} | {np.mean(same_tile):.3f} | {np.mean(same_parent):.3f} | {np.mean(same_layout):.2f} | "
              f"{dict(why)} of {n_tiles} tiles | {lattice} |")


if __name__ == "__main__":
    main()
