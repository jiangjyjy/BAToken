"""Fixed-slot protein representations for the frozen CATH benchmark."""
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np

from encoder_support.native_geometry.se3 import frame_from_three_atoms, relative_transform
from encoder_support.native_geometry.quantize import ProgressiveTranslationCode, ProgressiveRotationCode

SLOTS = ("N", "CA", "C", "O")
AA = "ARNDCQEGHILKMFPSTWYV"
RESIDUES = dict(zip("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(), AA))
TRANSLATION = ProgressiveTranslationCode(16, 16)
ROTATION = ProgressiveRotationCode(16)
DEPTH = 2
WIDTH = 20


@dataclass
class Domain:
    coords: np.ndarray
    native: np.ndarray
    segments: np.ndarray
    positions: tuple


def domain_from_lines(lines, positions=()):
    # The scoring roster can retain an unobserved backbone position. Only four
    # named atom coordinates reach the encoder for each fixed residue slot.
    entries = OrderedDict((k, (set(), {})) for k in positions)
    segment = 0
    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if line.startswith("TER"):
            segment += 1
        if not line.startswith("ATOM  "):
            continue
        key = (segment, line[21], line[22:27])
        if positions and key not in entries:
            raise ValueError("unexpected position outside frozen native roster")
        names, atoms = entries.setdefault(key, (set(), {}))
        names.add(line[17:20].strip())
        name = line[12:16].strip()
        if name not in SLOTS:
            continue
        xyz = tuple(float(line[i:i+8]) for i in (30, 38, 46))
        rank = (-float(line[54:60].strip() or 0), line[16] != " ", line[16], xyz)
        if name not in atoms or rank < atoms[name][0]:
            atoms[name] = (rank, xyz)
    if not entries:
        raise ValueError("no ATOM residues in domain")
    xyz = np.full((len(entries), 4, 3), np.nan, dtype=np.float64)
    labels, segments = [], []
    for i, (key, (names, atoms)) in enumerate(entries.items()):
        label = next(iter(names)) if len(names) == 1 else ""
        labels.append(AA.find(RESIDUES.get(label, "?")))
        segments.append(key[:2])
        for atom, (_, coord) in atoms.items():
            xyz[i, SLOTS.index(atom)] = coord
    cuts = np.ones(len(xyz), bool)
    for i in range(1, len(xyz)):
        bond = np.linalg.norm(xyz[i-1, 2]-xyz[i, 0])
        cuts[i] = segments[i] != segments[i-1] or not (0.8 < bond < 2.0)
    return Domain(xyz, np.array(labels, np.int8), np.cumsum(cuts), tuple(entries))


def anonymous_pdb(x):
    lines = []
    for r, quartet in enumerate(x, 1):
        for i, (atom, xyz) in enumerate(zip(SLOTS, quartet, strict=True)):
            if np.isfinite(xyz).all():
                lines.append(f"ATOM  {4*r+i:5d} {atom:4s} GLY A{r:4d}    "
                             + "".join(f"{d:8.3f}" for d in xyz)
                             + f"  1.00  0.00          {atom[0]:>2s}")
    return "\n".join(lines) + "\nTER\nEND\n"


def clean_spans(domain, window=128):
    available = np.isfinite(domain.coords).all(axis=(1, 2))
    vectors = domain.coords[:, [0, 2]] - domain.coords[:, 1:2]
    available &= np.linalg.norm(np.cross(vectors[:, 0], vectors[:, 1]), axis=1) > 1e-4
    i = 0
    while i < len(available):
        if not available[i]:
            i += 1
            continue
        j = i+1
        while (j < len(available) and j-i < window and available[j]
               and domain.segments[i] == domain.segments[j]):
            j += 1
        yield i, j
        i = j


def geometry(x, categorical):
    """Internal and previous-residue SE(3) quantities in common backbone frames."""
    result = np.zeros((len(x), WIDTH if categorical else 24), np.int32 if categorical else np.float32)
    previous = None
    for i, coord in enumerate(x):
        frame = frame_from_three_atoms(*coord[:3])
        local = np.round(frame.apply_inverse(coord[[0, 2, 3]]), 7)
        relative = relative_transform(previous, frame) if previous is not None else None
        if categorical:
            vecs = list(local)
            if relative is not None:
                vecs.append(relative.t)
            for j, value in enumerate(vecs):
                base, residuals = TRANSLATION.encode(value, DEPTH)
                result[i, 3*j:3*j+3] = np.array([base, *residuals])+1
            if relative is not None:
                base, residuals = ROTATION.encode(relative.R, DEPTH)
                result[i, 12:15] = np.array([base, *residuals])+1
        else:
            result[i, :9] = local.ravel()
            if relative is not None:
                result[i, 9:12] = relative.t
                result[i, 12:21] = relative.R.ravel()
                result[i, 21] = 1
        previous = frame
    return result
