"""Open internal degrees of freedom per chemical identity, and nucleotide splitting."""

from __future__ import annotations

# Backbone carbonyl oxygen is placed by the N-CA-C-O dihedral (psi + 180),
# which is internal to a residue tile.
RESIDUE_FRAME = ("N", "CA", "C")
CARBONYL_TORSION = ("psi_o", ("N", "CA", "C", "O"))

CHI_ANGLES: dict[str, list[tuple[str, str, str, str]]] = {
    "ALA": [], "GLY": [], "PRO": [],
    "ARG": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "NE"), ("CG", "CD", "NE", "CZ")],
    "ASN": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
    "ASP": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
    "CYS": [("N", "CA", "CB", "SG")],
    "GLN": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1")],
    "GLU": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1")],
    "HIS": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "ND1")],
    "ILE": [("N", "CA", "CB", "CG1"), ("CA", "CB", "CG1", "CD1")],
    "LEU": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "LYS": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "CE"), ("CG", "CD", "CE", "NZ")],
    "MET": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "SD"), ("CB", "CG", "SD", "CE")],
    "PHE": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "SER": [("N", "CA", "CB", "OG")],
    "THR": [("N", "CA", "CB", "OG1")],
    "TRP": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "TYR": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "VAL": [("N", "CA", "CB", "CG1")],
}

AMINO_ACIDS = set(CHI_ANGLES)
RNA_NUCLEOTIDES = {"A", "C", "G", "U"}
DNA_NUCLEOTIDES = {"DA", "DC", "DG", "DT"}

# Nucleotides are split into a sugar-phosphate tile and a base tile.
SUGAR_PHOSPHATE_ATOMS = {"P", "OP1", "OP2", "OP3", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"}
SUGAR_PHOSPHATE_FRAME = ("C3'", "C4'", "O4'")
# Ring closure fixes delta and the pucker; the open freedoms inside the tile are
# beta, gamma and the orientation of the non-bridging phosphate oxygens.
SUGAR_PHOSPHATE_TORSIONS = [
    ("beta", ("P", "O5'", "C5'", "C4'")),
    ("gamma", ("O5'", "C5'", "C4'", "C3'")),
    ("op", ("OP1", "P", "O5'", "C5'")),
]
PURINE_FRAME = ("C4", "N9", "C8")
PYRIMIDINE_FRAME = ("C2", "N1", "C6")

# Chemically equivalent atoms whose PDB naming is not reliable (AlphaFold2's
# renaming set); tiling picks the naming with the smaller residual, so all RMSDs
# are symmetry corrected.
SYMMETRIC_SWAPS: dict[str, list[tuple[str, str]]] = {
    "ARG": [("NH1", "NH2")],
    "ASP": [("OD1", "OD2")],
    "GLU": [("OE1", "OE2")],
    "PHE": [("CD1", "CD2"), ("CE1", "CE2")],
    "TYR": [("CD1", "CD2"), ("CE1", "CE2")],
}

# The two non-bridging phosphate oxygens are equivalent by resonance. PDB names
# them by a pro-R/pro-S rule stated for D-nucleotides, so in an L-nucleotide the
# names land on the opposite positions; every sugar-phosphate tile may swap them.
PHOSPHATE_SWAPS = [("OP1", "OP2")]

# Bonds that join tiles inside or between residues: (atom in tile u, atom in tile v).
PEPTIDE_LINK = ("C", "N")
PHOSPHODIESTER_LINK = ("O3'", "P")


def base_frame(atom_names) -> tuple[str, str, str]:
    return PURINE_FRAME if "N9" in atom_names else PYRIMIDINE_FRAME


def glycosidic_atom(atom_names) -> str:
    return "N9" if "N9" in atom_names else "N1"
