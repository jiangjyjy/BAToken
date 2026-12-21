"""Encode a structure to a certified BAToken string, and optionally decode it back.

    python scripts/encode.py input.pdb --epsilon 0.5 [--dictionary data/dictionary.json] \
        [--tokens out.txt] [--decoded out.pdb]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from batoken.code import Codec, CodecConfig  # noqa: E402
from batoken.geometry import rmsd  # noqa: E402
from batoken.structure import Structure  # noqa: E402
from batoken.tiles import TileDictionary  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("structure")
    ap.add_argument("--epsilon", type=float)
    ap.add_argument("--k", type=int)
    ap.add_argument("--dictionary", help="dictionary JSON (default: builtin offline set)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--tokens", help="write token strings here")
    ap.add_argument("--decoded", help="write the decoded structure (PDB) here")
    args = ap.parse_args()

    D = TileDictionary.load(args.dictionary) if args.dictionary else TileDictionary.builtin()
    cfg = CodecConfig.from_yaml(args.config) if Path(args.config).exists() else CodecConfig()
    codec = Codec(D, cfg)
    p = Path(args.structure)
    s = Structure.from_pdb(p) if p.suffix == ".pdb" else Structure.from_mmcif(p)
    res = codec.encode(s, epsilon=args.epsilon, k=args.k)
    dec = codec.decode(res.tokens)
    report = asdict(res.certificate) | {
        "realized_rmsd": rmsd(dec.coords, res.target_coords),
        "coverage": res.tiling.coverage,
        "bits_per_atom": codec.vocab.bits(res.tokens) / res.certificate.n_atoms,
    }
    print(json.dumps(report, indent=2))
    if args.tokens:
        Path(args.tokens).write_text(" ".join(codec.vocab.to_string(t) for t in res.tokens) + "\n", encoding="utf-8")
    if args.decoded:
        dec.to_structure(D).to_pdb(args.decoded)


if __name__ == "__main__":
    main()
