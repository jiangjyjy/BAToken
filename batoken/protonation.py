"""Protonation states as part of the tile identity (decision of 2026-10-13, option A).

X-ray structures do not show hydrogens, so the state of each titratable residue
is *predicted*: PDB2PQR places hydrogens with PROPKA pKa values at the
crystallization pH (``Structure.ph``, default 7.0) and optimizes the hydrogen
bond network, which also fixes the histidine tautomer. Its AMBER residue names
are the state labels. Residues PDB2PQR does not report (or every residue, if it
fails or is not installed) fall back to the PROPKA model pKa at that pH, and the
fallback count is reported so the share of predicted labels is never assumed.

Protonation variants share heavy-atom geometry: the dictionary keeps one
refined template per chemical unit and adds one identity per state
(``HIS:HID``, ``HIS:HIE``, ``HIS:HIP``, ...).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .protonation_states import DEFAULT_PH, MODEL_PKA, STATES, ResidueKey, default_state  # noqa: F401
from .structure import Structure
from .tiles.template import TileTemplate
from .tiles.torsions import AMINO_ACIDS


def protonation_variants(templates: list[TileTemplate]) -> list[TileTemplate]:
    """Replace every residue template of a titratable component by one identity per state."""
    out = []
    for t in templates:
        if t.kind == "residue" and t.component in STATES and not t.protonation:
            out += [t.with_protonation(label) for label in STATES[t.component]]
        else:
            out.append(t)
    return out


@dataclass
class Protonation:
    labels: dict[ResidueKey, str]
    ph: float
    ph_source: str                   # "header" | "default" | "given"
    method: str                      # "pdb2pqr+propka" | "model-pka"
    n_predicted: int = 0
    n_fallback: int = 0
    message: str = ""
    counts: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"labels": {f"{c}|{r}|{i}": v for (c, r, i), v in self.labels.items()}, "ph": self.ph,
                "ph_source": self.ph_source, "method": self.method, "n_predicted": self.n_predicted,
                "n_fallback": self.n_fallback, "message": self.message, "counts": self.counts}

    @staticmethod
    def from_json(d: dict) -> "Protonation":
        labels = {}
        for k, v in d["labels"].items():
            c, r, i = k.split("|")
            labels[(c, int(r), i)] = v
        return Protonation(labels, d["ph"], d["ph_source"], d["method"], d.get("n_predicted", 0),
                           d.get("n_fallback", 0), d.get("message", ""), d.get("counts", {}))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "Protonation":
        return Protonation.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def _titratable_residues(s: Structure) -> dict[ResidueKey, str]:
    return {(c, r, i): name for (c, r, i, name), _ in s.residues() if name in STATES}


_PQR_RES = re.compile(r"^(-?\d+)([A-Za-z]?)$")


def _run_pdb2pqr(s: Structure, ph: float, timeout: float) -> tuple[dict[ResidueKey, str], str]:
    """AMBER residue names from PDB2PQR for the standard amino acids of ``s``.

    PDB2PQR rejects the whole structure when a single residue lacks backbone atoms it cannot
    rebuild ("Too few atoms present to reconstruct or cap residue ..."; typically a chain-end
    residue deposited with N only). When that happens, the run is repeated without the residues
    missing any of N, CA, C; those residues then get the model-pKa fallback label. Structures that
    PDB2PQR accepts are run exactly as before.
    """
    keep = np.array([r in AMINO_ACIDS for r in s.res_names])
    if not keep.any():
        return {}, "no amino acids"
    names, message = _pdb2pqr_once(s.subset(np.nonzero(keep)[0]), ph, timeout)
    if names or "timed out" in message:
        return names, message
    have: dict[tuple, set] = {}
    for c, r, i, n in zip(s.chain_ids, s.res_ids, s.ins_codes, s.atom_names):
        have.setdefault((c, r, i), set()).add(n)
    complete = np.array([k and {"N", "CA", "C"} <= have[(c, r, i)]
                         for k, c, r, i in zip(keep, s.chain_ids, s.res_ids, s.ins_codes)])
    n_drop = len({(c, r, i) for k, c, r, i in zip(keep & ~complete, s.chain_ids, s.res_ids, s.ins_codes) if k})
    if n_drop == 0 or not complete.any():
        return names, message
    names, retry = _pdb2pqr_once(s.subset(np.nonzero(complete)[0]), ph, timeout)
    return names, f"{message}; retried without {n_drop} incomplete-backbone residues" + (f": {retry}" if retry else "")


def _pdb2pqr_once(p: Structure, ph: float, timeout: float) -> tuple[dict[ResidueKey, str], str]:
    used = {c for c in p.chain_ids if c}
    spare = next(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" if c not in used)
    to_file = {c: (c if c else spare) for c in set(p.chain_ids)}
    back = {v: k for k, v in to_file.items()}
    p.chain_ids = np.array([to_file[c] for c in p.chain_ids], dtype=object)
    p.hetero[:] = False
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.pdb", Path(tmp) / "out.pqr"
        p.to_pdb(src)
        cmd = [sys.executable, "-c", "import sys; from pdb2pqr.main import main; sys.exit(main())",
               "--ff=AMBER", "--ffout=AMBER", "--titration-state-method=propka", f"--with-ph={ph:.2f}",
               "--keep-chain", "--log-level=ERROR", str(src), str(dst)]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {}, f"pdb2pqr timed out after {timeout:.0f} s"
        if not dst.exists():
            tail = (res.stderr or res.stdout).strip().splitlines()[-1:] or ["no output"]
            return {}, f"pdb2pqr failed: {tail[0][:200]}"
        names: dict[ResidueKey, str] = {}
        for line in dst.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith(("ATOM", "HETATM")):
                continue
            f = line.split()
            if len(f) >= 11:                     # ATOM serial name res chain resSeq x y z q r
                chain, resseq = f[4], f[5]
            elif len(f) == 10:                   # resSeq >= 1000 runs into the chain column: "A1000"
                chain, resseq = f[4][0], f[4][1:]
            else:
                continue
            m = _PQR_RES.match(resseq)
            if not m:
                continue
            names[(back.get(chain, chain), int(m.group(1)), m.group(2))] = f[3]
    return names, ""


def assign_protonation(s: Structure, ph: float | None = None, use_pdb2pqr: bool = True,
                       timeout: float = 600.0) -> Protonation:
    """Predict the protonation state of every titratable residue of ``s``."""
    if ph is not None:
        ph_value, ph_source = float(ph), "given"
    elif s.ph is not None:
        ph_value, ph_source = float(s.ph), "header"
    else:
        ph_value, ph_source = DEFAULT_PH, "default"
    residues = _titratable_residues(s.heavy_atoms())
    names, message = (_run_pdb2pqr(s.heavy_atoms(), ph_value, timeout) if use_pdb2pqr and residues
                      else ({}, "" if residues else "no titratable residues"))
    labels, n_pred, n_fb = {}, 0, 0
    for key, resname in residues.items():
        label = names.get(key)
        if label in STATES[resname]:
            n_pred += 1
        else:
            label = default_state(resname, ph_value)
            n_fb += 1
        labels[key] = label
    counts: dict[str, int] = {}
    for v in labels.values():
        counts[v] = counts.get(v, 0) + 1
    method = "pdb2pqr+propka" if n_pred else "model-pka"
    return Protonation(labels, ph_value, ph_source, method, n_pred, n_fb, message, counts)


def attach(s: Structure, prot: Protonation) -> Structure:
    """Set the protonation labels (and the pH they were predicted at) on ``s`` in place."""
    s.protonation = dict(prot.labels)
    if s.ph is None:
        s.ph = prot.ph
    return s
