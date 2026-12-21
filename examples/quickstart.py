"""Minimal BAToken round trip: build a peptide, encode it under an RMSD tolerance, decode, and check the error.

Run from the repository root:

    python examples/quickstart.py
"""
from pathlib import Path

from batoken.code import Codec, CodecConfig
from batoken.geometry import rmsd
from batoken.synthetic import build_peptide
from batoken.tiles import TileDictionary

ROOT = Path(__file__).resolve().parents[1]

dictionary = TileDictionary.load(ROOT / "data/dictionary_paper.json")
codec = Codec(dictionary, CodecConfig.from_yaml(ROOT / "configs/default.yaml"))

structure = build_peptide(dictionary, ["ALA", "GLY", "VAL", "LEU", "SER", "ILE", "PHE", "ALA"])

for epsilon in (1.0, 0.5, 0.1):
    encoded = codec.encode(structure, epsilon=epsilon)
    decoded = codec.decode(list(encoded.tokens))
    # target_coords are the input heavy atoms in the decoder's (tile-tree) order
    measured = rmsd(decoded.coords, encoded.target_coords)
    cert = encoded.certificate
    print(
        f"tolerance {epsilon:4.2f} A | {len(encoded.tokens):4d} tokens | levels k={cert.k:2d} | "
        f"certified bound {cert.rmsd_bound:.4f} A | measured RMSD {measured:.4f} A | met={cert.met}"
    )

# Write the decoded structure as PDB
out = ROOT / "examples/decoded_peptide.pdb"
decoded.to_structure(dictionary).to_pdb(out)
print(f"decoded structure written to {out.relative_to(ROOT)}")
