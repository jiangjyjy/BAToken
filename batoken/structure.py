"""All-atom structure container: positions x in R^{3n} plus the chemical graph G."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WATER = {"HOH", "WAT", "DOD"}
_PH_REMARK = re.compile(r"\bPH\s*([0-9]+(?:\.[0-9]+)?)\b")


@dataclass
class Structure:
    coords: np.ndarray                  # (n, 3)
    elements: np.ndarray                # (n,) str
    atom_names: np.ndarray              # (n,) str
    res_names: np.ndarray               # (n,) str
    res_ids: np.ndarray                 # (n,) int
    chain_ids: np.ndarray               # (n,) str
    ins_codes: np.ndarray | None = None
    hetero: np.ndarray | None = None    # (n,) bool, HETATM records
    bonds: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=int))
    ph: float | None = None             # crystallization pH from the file header, if recorded
    protonation: dict | None = None     # (chain, res_id, ins_code) -> protonation state label

    def __post_init__(self):
        n = len(self.coords)
        self.coords = np.asarray(self.coords, dtype=float).reshape(n, 3)
        for name in ("elements", "atom_names", "res_names", "chain_ids"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=object))
        self.res_ids = np.asarray(self.res_ids, dtype=int)
        self.ins_codes = np.array([""] * n if self.ins_codes is None else list(self.ins_codes), dtype=object)
        self.hetero = np.zeros(n, dtype=bool) if self.hetero is None else np.asarray(self.hetero, dtype=bool)
        self.bonds = np.asarray(self.bonds, dtype=int).reshape(-1, 2)

    @property
    def n_atoms(self) -> int:
        return len(self.coords)

    def residues(self) -> list[tuple[tuple[str, int, str, str], np.ndarray]]:
        """Residues in file order as ((chain, res_id, ins_code, res_name), atom indices)."""
        keys, out = {}, []
        for i in range(self.n_atoms):
            key = (self.chain_ids[i], int(self.res_ids[i]), self.ins_codes[i], self.res_names[i])
            if key not in keys:
                keys[key] = len(out)
                out.append((key, []))
            out[keys[key]][1].append(i)
        return [(k, np.array(v, dtype=int)) for k, v in out]

    def subset(self, idx: np.ndarray) -> "Structure":
        idx = np.asarray(idx, dtype=int)
        remap = -np.ones(self.n_atoms, dtype=int)
        remap[idx] = np.arange(len(idx))
        b = remap[self.bonds] if len(self.bonds) else self.bonds
        b = b[(b >= 0).all(1)] if len(b) else b
        return Structure(self.coords[idx], self.elements[idx], self.atom_names[idx],
                         self.res_names[idx], self.res_ids[idx], self.chain_ids[idx],
                         self.ins_codes[idx], self.hetero[idx], b, self.ph,
                         None if self.protonation is None else dict(self.protonation))

    def heavy_atoms(self, drop_water: bool = True) -> "Structure":
        keep = np.array([e.upper() not in ("H", "D") for e in self.elements])
        if drop_water:
            keep &= np.array([r not in WATER for r in self.res_names])
        return self.subset(np.nonzero(keep)[0])

    # ------------------------------------------------------------------ PDB IO
    @staticmethod
    def from_pdb(path: str | Path, model: int = 1) -> "Structure":
        rows, conect, serial_to_idx, current, ph = [], [], {}, 1, None
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            rec = line[:6].strip()
            if rec == "REMARK" and line[7:10] == "280" and ph is None:
                m = _PH_REMARK.search(line[10:].upper())
                if m:
                    ph = float(m.group(1))
            if rec == "MODEL":
                current = int(line[10:14])
            elif rec == "ENDMDL" and current == model:
                break
            elif rec in ("ATOM", "HETATM") and current == model:
                alt = line[16].strip()
                if alt not in ("", "A", "1"):
                    continue
                name = line[12:16].strip()
                element = line[76:78].strip() or name.lstrip("0123456789")[0]
                serial_to_idx[int(line[6:11])] = len(rows)
                rows.append((float(line[30:38]), float(line[38:46]), float(line[46:54]),
                             element.capitalize(), name, line[17:20].strip(),
                             int(line[22:26]), line[21].strip(), line[26].strip(), rec == "HETATM"))
            elif rec == "CONECT":
                fields = [line[i:i + 5] for i in range(6, len(line), 5)]
                ids = [int(f) for f in fields if f.strip()]
                conect += [(ids[0], j) for j in ids[1:]]
        bonds = {tuple(sorted((serial_to_idx[a], serial_to_idx[b])))
                 for a, b in conect if a in serial_to_idx and b in serial_to_idx}
        cols = list(zip(*rows)) if rows else [[]] * 10
        return Structure(np.stack([cols[0], cols[1], cols[2]], axis=1) if rows else np.zeros((0, 3)),
                         cols[3], cols[4], cols[5], cols[6], cols[7], cols[8],
                         np.array(cols[9], dtype=bool), np.array(sorted(bonds), dtype=int), ph)

    def to_pdb(self, path: str | Path) -> None:
        lines = []
        for i in range(self.n_atoms):
            rec = "HETATM" if self.hetero[i] else "ATOM"
            name = self.atom_names[i]
            name = name if len(name) == 4 or len(self.elements[i]) == 2 else " " + name
            x, y, z = self.coords[i]
            lines.append(f"{rec:<6}{i + 1:>5} {name:<4} {self.res_names[i]:>3} "
                         f"{self.chain_ids[i]:1}{self.res_ids[i]:>4}{self.ins_codes[i]:1}   "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {self.elements[i]:>2}")
        lines.append("END")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def from_mmcif(path: str | Path) -> "Structure":
        try:
            import gemmi
        except ImportError as e:  # pragma: no cover
            raise ImportError("mmCIF input needs `pip install gemmi`") from e
        st = gemmi.read_structure(str(path))
        st.setup_entities()
        rows = []
        for chain in st[0]:
            for res in chain:
                for atom in res:
                    if atom.altloc not in ("\0", "A"):
                        continue
                    p = atom.pos
                    rows.append((p.x, p.y, p.z, atom.element.name, atom.name, res.name,
                                 res.seqid.num, chain.name, res.seqid.icode.strip(), res.het_flag == "H"))
        cols = list(zip(*rows))
        ph = None
        try:
            value = gemmi.cif.read(str(path)).sole_block().find_value("_exptl_crystal_grow.pH")
            ph = float(value) if value not in (None, "?", ".") else None
        except (ValueError, RuntimeError):
            pass
        return Structure(np.stack(cols[:3], axis=1), *cols[3:9], np.array(cols[9], dtype=bool), ph=ph)
