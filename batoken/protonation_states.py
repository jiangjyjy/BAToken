"""Protonation state labels and the model-pKa fallback (no external dependencies)."""

from __future__ import annotations

# AMBER state names emitted by PDB2PQR, per component; the first is the label the
# component takes at neutral pH when nothing better is known.
STATES: dict[str, tuple[str, ...]] = {
    "HIS": ("HIE", "HID", "HIP"),
    "ASP": ("ASP", "ASH"),
    "GLU": ("GLU", "GLH"),
    "LYS": ("LYS", "LYN"),
    "CYS": ("CYS", "CYM", "CYX"),
    "TYR": ("TYR", "TYM"),
}
MODEL_PKA = {"HIS": 6.5, "ASP": 3.8, "GLU": 4.5, "LYS": 10.5, "CYS": 9.0, "TYR": 10.0}   # PROPKA model values
DEFAULT_PH = 7.0

ResidueKey = tuple[str, int, str]          # (chain, res_id, insertion code)


def default_state(resname: str, ph: float = DEFAULT_PH) -> str:
    """State from the model pKa alone: protonated below it, deprotonated above it."""
    pka = MODEL_PKA[resname]
    if resname == "HIS":
        return "HIP" if ph < pka else "HIE"
    if resname in ("ASP", "GLU"):
        return STATES[resname][1] if ph < pka else STATES[resname][0]
    return STATES[resname][1] if ph > pka else STATES[resname][0]     # LYS, CYS, TYR lose a proton
