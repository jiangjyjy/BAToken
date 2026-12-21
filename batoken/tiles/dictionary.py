"""The finite, fixed tile dictionary (Sec. 3.1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .template import TileTemplate


class TileDictionary:
    def __init__(self, templates: list[TileTemplate] = ()):
        self.templates: list[TileTemplate] = []
        self._by_name: dict[str, int] = {}
        self._by_key: dict[tuple[str, str, frozenset], list[int]] = {}
        for t in templates:
            self.add(t)

    def __len__(self) -> int:
        return len(self.templates)

    def __getitem__(self, i: int) -> TileTemplate:
        return self.templates[i]

    def __contains__(self, name: str) -> bool:
        return name in self._by_name

    def add(self, t: TileTemplate) -> int:
        if t.name in self._by_name:
            raise ValueError(f"duplicate tile identity {t.name}")
        idx = len(self.templates)
        self.templates.append(t)
        self._by_name[t.name] = idx
        self._by_key.setdefault((t.component, t.kind, frozenset(t.atom_names)), []).append(idx)
        return idx

    def index(self, name: str) -> int:
        return self._by_name[name]

    def lookup(self, component: str, kind: str, atom_names) -> int | None:
        """Template whose atom set equals the observed one (first variant wins)."""
        hits = self._by_key.get((component, kind, frozenset(atom_names)))
        return hits[0] if hits else None

    def lookup_all(self, component: str, kind: str, atom_names) -> list[int]:
        """All variants (e.g. ring conformers) whose atom set equals the observed one."""
        return list(self._by_key.get((component, kind, frozenset(atom_names)), []))

    def best_variant(self, candidates: list[int], atom_names: list[str], coords: np.ndarray,
                     swaps: list[tuple[str, str]] = ()) -> tuple[int, list[str]]:
        """Variant with the smallest intra-tile residual at the observed torsions.

        ``swaps`` lists pairs of chemically equivalent atoms; the observed naming
        may be exchanged for each pair (all at once). Returns the variant and the
        atom names to use for the observed atoms.
        """
        if len(candidates) == 1 and not swaps:
            return candidates[0], list(atom_names)
        from ..geometry.se3 import frame_from_three_atoms
        namings = [list(atom_names)]
        if swaps:
            m = {}
            for a, b in swaps:
                m[a], m[b] = b, a
            namings.append([m.get(n, n) for n in atom_names])
        best, best_names, best_r = candidates[0], namings[0], np.inf
        for names in namings:
            pos = {n: i for i, n in enumerate(names)}
            for c in candidates:
                t = self.templates[c]
                x = coords[[pos[n] for n in t.atom_names]]
                loc = frame_from_three_atoms(*x[list(t.frame_atoms)]).apply_inverse(x)
                r = float(np.sum((t.build(t.measure_torsions(loc)) - loc) ** 2))
                if r < best_r - 1e-9:
                    best, best_names, best_r = c, names, r
        return best, best_names

    def variants(self, component: str, kind: str) -> list[int]:
        return [i for (c, k, _), ids in self._by_key.items() if c == component and k == kind for i in ids]

    def has_component(self, component: str, kind: str | None = None) -> bool:
        return any(c == component and (kind is None or k == kind) for c, k, _ in self._by_key)

    def kinds_for(self, component: str) -> set[str]:
        return {k for c, k, _ in self._by_key if c == component}

    def max_torsions(self) -> int:
        return max((t.n_torsions for t in self.templates), default=0)

    def radius_bounds(self) -> np.ndarray:
        return np.array([t.radius_bound() for t in self.templates])

    # -------------------------------------------------------------- persistence
    def to_json(self) -> str:
        return json.dumps({"version": 1, "templates": [t.to_dict() for t in self.templates]})

    @staticmethod
    def from_json(text: str) -> "TileDictionary":
        return TileDictionary([TileTemplate.from_dict(d) for d in json.loads(text)["templates"]])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "TileDictionary":
        return TileDictionary.from_json(Path(path).read_text(encoding="utf-8"))

    @staticmethod
    def builtin() -> "TileDictionary":
        from .builtin import builtin_templates
        return TileDictionary(builtin_templates())
