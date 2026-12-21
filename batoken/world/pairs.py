"""Before/after training pairs from structures of one system under different conditions.

Entries are matched by sequence and ligand identity across the structural
database: a single substitution gives a point mutation, the same sequence with
a different ligand gives a ligand substitution, and apo versus holo or
monomer versus complex gives partner arrival. Splits are by system, so no
protein or ligand appears in both train and test, and whole action types can
be held out (Sec. 4.3).
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from difflib import SequenceMatcher
from dataclasses import dataclass, field
from itertools import combinations


@dataclass(frozen=True)
class Entry:
    entry_id: str                  # e.g. PDB id + assembly
    sequences: tuple[str, ...]     # polymer sequences, one per chain
    ligands: tuple[str, ...] = ()  # ligand component ids
    protonation: str = ""          # protonation state label, if annotated
    system: str = ""               # cluster id, e.g. from MMseqs2; else greedy identity clustering


@dataclass
class Pair:
    before: str
    after: str
    action: str                    # mutate | protonate | ligand_sub | bind
    system: str
    detail: dict = field(default_factory=dict)


def _single_substitution(a: str, b: str) -> int | None:
    if len(a) != len(b):
        return None
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    return diff[0] if len(diff) == 1 else None


def assign_systems(entries: list[Entry], min_identity: float = 0.9) -> list[str]:
    """Use given system ids; cluster the rest greedily by identity of the first sequence."""
    reps: list[tuple[str, str]] = []
    out = []
    for e in entries:
        if e.system:
            out.append(e.system)
            continue
        seq = e.sequences[0]
        hit = next((sid for sid, r in reps if SequenceMatcher(None, r, seq).ratio() >= min_identity), None)
        if hit is None:
            hit = f"sys{len(reps)}"
            reps.append((hit, seq))
        out.append(hit)
    return out


def find_pairs(entries: list[Entry], min_identity: float = 0.9) -> list[Pair]:
    by_system = defaultdict(list)
    for e, sid in zip(entries, assign_systems(entries, min_identity)):
        by_system[sid].append(e)
    pairs = []
    for system, group in by_system.items():
        for x, y in combinations(group, 2):
            for a, b in ((x, y), (y, x)):
                if len(a.sequences) == len(b.sequences) == 1 and a.ligands == b.ligands:
                    pos = _single_substitution(a.sequences[0], b.sequences[0])
                    if pos is not None:
                        pairs.append(Pair(a.entry_id, b.entry_id, "mutate", system,
                                          {"position": pos, "from": a.sequences[0][pos],
                                           "to": b.sequences[0][pos]}))
                if a.sequences == b.sequences:
                    if a.ligands and b.ligands and a.ligands != b.ligands:
                        pairs.append(Pair(a.entry_id, b.entry_id, "ligand_sub", system))
                    if set(a.ligands) < set(b.ligands):
                        pairs.append(Pair(a.entry_id, b.entry_id, "bind", system, {"partner": "ligand"}))
                    if a.ligands == b.ligands and a.protonation and b.protonation \
                            and a.protonation != b.protonation:
                        pairs.append(Pair(a.entry_id, b.entry_id, "protonate", system))
                if set(a.sequences) < set(b.sequences) and a.ligands == b.ligands:
                    pairs.append(Pair(a.entry_id, b.entry_id, "bind", system, {"partner": "polymer"}))
    return pairs


def split_pairs(pairs: list[Pair], test_fraction: float = 0.1, held_out_actions: tuple[str, ...] = (),
                salt: str = "batoken") -> tuple[list[Pair], list[Pair]]:
    """Split by system (hash-based, deterministic); held-out action types go to test only."""
    train, test = [], []
    for p in pairs:
        h = int(hashlib.sha1((salt + p.system).encode()).hexdigest(), 16) % 10_000
        in_test = h < test_fraction * 10_000
        if p.action in held_out_actions:
            if in_test:
                test.append(p)
        elif in_test:
            test.append(p)
        else:
            train.append(p)
    return train, test
