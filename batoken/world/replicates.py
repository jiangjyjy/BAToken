"""Reproducibility of a transition's structural effect across independent crystal pairs.

A mined pair is one (before entry, after entry) representative of two states; each state usually
holds several entries of the same protein under the same condition (states.jsonl.gz "members").
For a transition whose effect is real, the move of a residue near the site should point the same
way in an independent crystal pair (a1, b1) of the same two states as in the representative (a0, b0).
If it does not, the direction is crystal-to-crystal variation and no model of p(s' | s, a) can learn it.

Moves are measured as the edit target measures them: after superposing the after structure on the
before one by its backbone (robustly, the action site excluded), the displacement of every common
heavy atom of a residue, written in the residue's own frame (N, CA, C of the before structure). Two
crystal pairs are compared per residue by the cosine of their concatenated local displacements
(and of their centroid displacements).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry.se3 import Frame, frame_from_three_atoms, kabsch
from .evaluate import Residue, align_seq

BACKBONE = ("N", "CA", "C", "O")
CORE_DEV = 2.0            # A: residues deviating more are dropped from the backbone superposition
NEAR, SHELL = 8.0, 16.0   # A: residue classes by distance to the site: site / near (< NEAR) / shell / far
END_IGNORE = 2            # aligned positions at each chain end where type differences are not mutations
CONTACT = 5.0             # A: heavy-atom contact distance (partner copy selection)


# ------------------------------------------------------------------ reading
def read_entry(path) -> tuple[dict[str, list[Residue]], str]:
    """Polymer residues of every chain of model 1 (heavy atoms, first altloc, MSE read as MET), and
    the space group."""
    import gemmi
    block = gemmi.cif.read(str(path)).sole_block()
    st = gemmi.make_structure_from_block(block)
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    sg = (st.spacegroup_hm or "").strip()
    out: dict[str, list[Residue]] = {}
    for ch in st[0]:
        if ch.name in out:
            continue
        res = []
        for r in ch.get_polymer():
            semet = r.name == "MSE"
            atoms = {}
            for a in r:
                n = "SD" if semet and a.name == "SE" else a.name
                atoms[n] = np.array([a.pos.x, a.pos.y, a.pos.z])
            if atoms:
                res.append(Residue("MET" if semet else r.name, "", atoms, chain=ch.name, resid=r.seqid.num,
                                   icode=r.seqid.icode.strip()))
        if res:
            out[ch.name] = res
    return out, sg


@dataclass
class Side:
    """The compared chains of one structure, in the order of the representative pair."""
    parts: list[list[Residue]]
    chains: list[str]
    space_group: str = ""
    res: list[Residue] = field(default_factory=list)
    offsets: list[int] = field(default_factory=list)

    def __post_init__(self):
        self.res, self.offsets = [], []
        for p in self.parts:
            self.offsets.append(len(self.res))
            self.res += p


def seq(res: list[Residue]) -> str:
    return "".join(r.one for r in res)


def chain_map(ra: list[Residue], rb: list[Residue]) -> list[tuple[int, int]]:
    """Aligned residue index pairs of two chains (global alignment, free end gaps), in order."""
    return align_seq(seq(ra), seq(rb), "global")[1]


def side_map(A: Side, B: Side) -> dict[int, int]:
    """Residue index map A -> B over corresponding chains."""
    out = {}
    for pa, pb, oa, ob in zip(A.parts, B.parts, A.offsets, B.offsets):
        for i, j in chain_map(pa, pb):
            out[oa + i] = ob + j
    return out


def chain_candidates(ref: list[Residue], chains: dict[str, list[Residue]], used: set,
                     min_identity: float = 0.95, min_cover: float = 0.7) -> list[tuple[float, float, str]]:
    """Chains of an entry that carry the reference chain's sequence: (identity, cover, name), best first."""
    out = []
    for name, res in chains.items():
        if name in used:
            continue
        m = chain_map(ref, res)
        if not m:
            continue
        idn = sum(ref[i].one == res[j].one for i, j in m) / len(m)
        cov = len(m) / max(len(ref), 1)
        if idn >= min_identity and cov >= min_cover:
            out.append((idn, cov, name))
    return sorted(out, reverse=True)


def contacts(ra: list[Residue], rb: list[Residue], cutoff: float = CONTACT) -> int:
    from scipy.spatial import cKDTree
    A = [x for r in ra for x in r.atoms.values()]
    B = [x for r in rb for x in r.atoms.values()]
    if not A or not B:
        return 0
    return int(sum(len(x) for x in cKDTree(np.array(B)).query_ball_point(np.array(A), cutoff)))


def match_side(ref: Side, chains: dict[str, list[Residue]], space_group: str,
               partner_ref: list[Residue] | None = None) -> Side | None:
    """The chains of a replicate entry corresponding to ``ref`` (same order). With ``partner_ref``
    (partner arrival), each system chain is the copy in most contact with a copy of the partner, and
    at least 10 contact pairs are required."""
    partners = []
    if partner_ref is not None:
        partners = [chains[n] for _, _, n in chain_candidates(partner_ref, chains, set(), 0.9, 0.7)]
        if not partners:
            return None
    used, parts, names = set(), [], []
    for p in ref.parts:
        cands = chain_candidates(p, chains, used)
        if not cands:
            return None
        if partners:
            scored = [(max(contacts(chains[n], q) for q in partners), n) for _, _, n in cands]
            best_c, name = max(scored)
            if best_c < 10:
                return None
        else:
            name = cands[0][2]
        used.add(name)
        parts.append(chains[name])
        names.append(name)
    return Side(parts, names, space_group)


# ------------------------------------------------------------- geometry
def robust_superpose(A: Side, B: Side, m: dict[int, int], exclude: set[int] = frozenset(),
                     rounds: int = 3) -> Frame:
    """Transform taking B onto A, fitted on backbone atoms of aligned residues not in ``exclude``,
    dropping residues deviating more than CORE_DEV (as the edit target superposes s' on s)."""
    keep = [i for i in m if i not in exclude]
    T = None
    for _ in range(rounds):
        P, Q, owner = [], [], []
        for i in keep:
            a, b = A.res[i].atoms, B.res[m[i]].atoms
            for n in BACKBONE:
                if n in a and n in b:
                    P.append(b[n])
                    Q.append(a[n])
                    owner.append(i)
        if len(P) < 3:
            break
        P, Q, owner = np.array(P), np.array(Q), np.array(owner)
        T = kabsch(P, Q)
        d = np.linalg.norm(T.apply(P) - Q, axis=1)
        dev = {i: float(np.sqrt(np.mean(d[owner == i] ** 2))) for i in set(owner.tolist())}
        new = [i for i in keep if dev.get(i, np.inf) <= CORE_DEV]
        if len(new) < 3 or new == keep:
            break
        keep = new
    if T is None:
        raise ValueError("too few backbone atoms to superpose")
    return T


def local_vectors(A: Side, B: Side, m: dict[int, int], T: Frame) -> dict[int, dict[str, np.ndarray]]:
    """Per residue i of A: displacement of every common heavy atom (B superposed by T, minus A),
    in the local frame of residue i (N, CA, C of A)."""
    out = {}
    for i, j in m.items():
        a, b = A.res[i].atoms, B.res[j].atoms
        if not all(n in a for n in ("N", "CA", "C")):
            continue
        F = frame_from_three_atoms(a["N"], a["CA"], a["C"])
        common = [n for n in a if n in b]
        if not common:
            continue
        X = T.apply(np.array([b[n] for n in common])) - np.array([a[n] for n in common])
        out[i] = dict(zip(common, X @ F.R))                 # rows: (R^T d)^T = d^T R
    return out


def rms(v: dict[str, np.ndarray]) -> float:
    return float(np.sqrt(np.mean([np.sum(x ** 2) for x in v.values()]))) if v else 0.0


def compare(v1: dict[str, np.ndarray], v2: dict[str, np.ndarray]) -> dict | None:
    """Cosines of two local displacement sets of one residue, over their common atoms."""
    common = [n for n in v1 if n in v2]
    if not common:
        return None
    x = np.concatenate([v1[n] for n in common])
    y = np.concatenate([v2[n] for n in common])
    c1 = np.mean([v1[n] for n in common], 0)
    c2 = np.mean([v2[n] for n in common], 0)

    def cos(u, w):
        nu, nw = np.linalg.norm(u), np.linalg.norm(w)
        return float(u @ w / (nu * nw)) if nu > 1e-6 and nw > 1e-6 else float("nan")
    return {"cos_atoms": cos(x, y), "cos_centroid": cos(c1, c2), "n_atoms": len(common),
            "rms1": rms({n: v1[n] for n in common}), "rms2": rms({n: v2[n] for n in common})}


def site_distances(A: Side, site_xyz: np.ndarray) -> np.ndarray:
    """Smallest heavy-atom distance of every residue of A to the site atoms."""
    from scipy.spatial import cKDTree
    if len(site_xyz) == 0:
        return np.full(len(A.res), np.inf)
    tree = cKDTree(site_xyz)
    return np.array([float(tree.query(np.array(list(r.atoms.values())), k=1)[0].min()) if r.atoms else np.inf
                     for r in A.res])


def residue_class(i: int, d: float, site: set[int]) -> str:
    if i in site:
        return "site"
    return "near" if d < NEAR else ("shell" if d < SHELL else "far")


def mutation_sites(A: Side, B: Side) -> set[int]:
    """Residues of A whose type differs in B, ignoring END_IGNORE aligned positions at chain ends."""
    out = set()
    for pa, pb, oa in zip(A.parts, B.parts, A.offsets):
        m = chain_map(pa, pb)
        for k, (i, j) in enumerate(m):
            if END_IGNORE <= k < len(m) - END_IGNORE and pa[i].one != pb[j].one:
                out.add(oa + i)
    return out
