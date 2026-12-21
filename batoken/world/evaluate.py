"""Scoring world-model rollouts against the experimental after structure (Table 5, §4.4).

A rollout is a BAToken code. Its tiles come in min_depth-tree order, not chain order, so residues
are first put back into chains from geometry (peptide C(i)-N(i+1) links), then each chain segment is
aligned by sequence to the chains of the experimental after structure. Every candidate structure
(the model's rollout and each baseline) is scored the same way against the same reference:

* model        decoded rollout s'_hat
* no_change    decoded s (predict s' = s, same codec, the baseline every row is read against)
* symbolic     decoded apply_symbolic(s, a): mutation with reference torsions / new protonation label
* floor        decoded true s' code: the codec's own error at the training tolerance (a lower bound)
* before_real  the experimental before structure itself (no codec error)

Metrics (heavy atoms unless stated; all superpositions are least-squares on matched atoms):
rmsd_all, rmsd_ca, tm (C-alpha TM-score normalised by the reference length, superposition search),
rmsd_site (atoms of residues within 8 A of the action site, after the global superposition),
coverage / extra residues / sequence errors, protonation label accuracy, physical checks (broken
peptide bonds, clashes) and, for partner arrival, CAPRI iRMSD, LRMSD, fnat and DockQ.

Direction (Table 5 "Direction accuracy"; the paper does not define it, see
docs/eval_protocol.md): the cosine, over the site atoms, between the predicted change (candidate
minus decoded s) and the observed change (experimental after minus before), all superposed on the
before structure using background atoms only (outside the site). Measuring the prediction from
decoded s cancels codec error common to every decode; superposing on the background keeps the fit
from pulling the site toward either end. A rollout points the right way when the cosine is positive;
no_change has no direction (zero displacement).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from ..code.codec import Codec, TesseraCode
from ..code.tokens import Action, CodeParser
from ..geometry.se3 import kabsch
from ..structure import Structure
from .actions import apply_symbolic
from .dataset import canonical

# geometry thresholds (calibrated on decoded true after codes, docs/eval_protocol.md)
PEPTIDE_MAX = 2.0         # A: C(i)-N(i+1) / O3'(i)-P(i+1) backbone bond in an experimental structure
LINK_SEARCH = 3.0         # A: C-N pairs considered when putting decoded residues back into chains
BOND_BROKEN = 3.0         # A: a reference peptide bond is broken in a candidate beyond this C-N distance
CLASH = 1.5               # A: heavy atoms of non-adjacent residues closer than this overlap (invalid)
CLOSE = 2.0               # A: close contacts, reported only (the codec floor has a few at eps = 1 A)
DISULFIDE = 2.5           # A: SG-SG pairs below this are bonds, not clashes
SITE_RADIUS = 8.0         # A: residues around the action site
INTERFACE_RADIUS = 10.0   # A: CAPRI interface residues for iRMSD
CONTACT = 5.0             # A: residue contact for fnat
MIN_SEGMENT = 3           # decoded chain pieces shorter than this are not aligned
MIN_IDENTITY = 0.6        # a segment aligned with lower identity is not matched
BACKBONE = ("N", "CA", "C", "O")
DOCK_BACKBONE = BACKBONE + ("P", "O5'", "C5'", "C4'", "C3'", "O3'")   # CAPRI atoms, protein and nucleic acid

STANDARD = {"ALA": "ALA", "ARG": "ARG", "ASN": "ASN", "ASP": "ASP:ASP", "CYS": "CYS:CYS", "GLN": "GLN",
            "GLU": "GLU:GLU", "GLY": "GLY", "HIS": "HIS:HIE", "ILE": "ILE", "LEU": "LEU", "LYS": "LYS:LYS",
            "MET": "MET", "PHE": "PHE", "PRO": "PRO", "SER": "SER", "THR": "THR", "TRP": "TRP",
            "TYR": "TYR:TYR", "VAL": "VAL"}


# ------------------------------------------------------------------- residues
@dataclass
class Residue:
    comp: str                        # chemical component (MSE is read as MET)
    label: str                       # protonation label, "" if none
    atoms: dict                      # atom name -> xyz
    chain: str = ""                  # experimental: chain name; decoded: entity index
    entity: int = -1                 # decoded: entity of the tile
    pos: int = -1                    # decoded: position of the tile in its entity's serialization
    resid: int = 0
    icode: str = ""
    tiles: list = field(default_factory=list)   # decoded: (entity, position) of every tile of the residue

    @property
    def one(self) -> str:
        return canonical(self.comp)

    @property
    def nucleic(self) -> bool:
        return "P" in self.atoms or "O3'" in self.atoms or "C1'" in self.atoms

    @property
    def tail(self) -> str:                      # atom bonded to the next residue
        return "O3'" if self.nucleic else "C"

    @property
    def head(self) -> str:                      # atom bonded to the previous residue
        return "P" if self.nucleic else "N"


def decoded_residues(codec: Codec, code: TesseraCode) -> list[Residue]:
    """Residues of a code in serialization order, with decoded coordinates.

    Amino-acid tiles are residues. A nucleotide is two tiles (sugar-phosphate and base); each base
    is joined to the sugar whose C1' is closest to one of its atoms (the glycosidic bond), and the
    nucleotide is named after its base (DG, A, ...). Ligand fragments are skipped.
    """
    from scipy.spatial import cKDTree
    dec = codec.decode(code)
    D = codec.dictionary
    out, bases, n_in_entity = [], [], {}
    for t, sl in enumerate(dec.tile_slices):
        e = dec.entity_of_tile[t]
        n = n_in_entity.get(e, 0)
        n_in_entity[e] = n + 1
        tm = D[dec.tile_templates[t]]
        atoms = dict(zip(tm.atom_names, dec.coords[sl]))
        if tm.kind in ("residue", "sugar_phosphate"):
            out.append(Residue(tm.component, tm.protonation, atoms, chain=str(e), entity=e, pos=n, tiles=[(e, n)]))
        elif tm.kind == "base":
            bases.append((e, n, tm.component, atoms))
    sugars = [i for i, r in enumerate(out) if "C1'" in r.atoms]
    if bases and sugars:
        tree = cKDTree(np.array([out[i].atoms["C1'"] for i in sugars]))
        taken = set()
        for e, n, comp, atoms in bases:
            d, k = tree.query(np.array(list(atoms.values())), k=1)
            a = int(np.argmin(d))
            i = sugars[int(k[a])]
            if d[a] > 2.5 or i in taken or out[i].entity != e:
                continue
            taken.add(i)
            out[i].atoms.update(atoms)
            out[i].comp = comp
            out[i].tiles.append((e, n))
    return out


def structure_residues(s: Structure) -> list[Residue]:
    """Residues of an experimental structure in file (chain) order."""
    out, key = [], None
    for k in range(len(s.coords)):
        kk = (s.chain_ids[k], int(s.res_ids[k]), s.ins_codes[k])
        if kk != key:
            key = kk
            label = (s.protonation or {}).get(kk, "")
            out.append(Residue(s.res_names[k], label, {}, chain=kk[0], resid=kk[1], icode=kk[2]))
        out[-1].atoms[s.atom_names[k]] = s.coords[k]
    return out


def chains_of(res: list[Residue]) -> list[list[int]]:
    """Experimental residues grouped by chain, in file order."""
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(res):
        groups.setdefault(r.chain, []).append(i)
    return list(groups.values())


def peptide_links(res: list[Residue], max_dist: float = LINK_SEARCH) -> dict[int, int]:
    """Successor of each residue along its chain from backbone geometry: C(i)-N(j) for amino acids,
    O3'(i)-P(j) for nucleotides.

    Candidate links within ``max_dist`` are accepted shortest first, each residue getting at most one
    successor and one predecessor and no cycles, so the result is a set of linear chain pieces.
    """
    from scipy.spatial import cKDTree
    cand = []
    for nucleic in (False, True):
        ci = [i for i, r in enumerate(res) if r.nucleic == nucleic and r.tail in r.atoms]
        ni = [i for i, r in enumerate(res) if r.nucleic == nucleic and r.head in r.atoms]
        if not ci or not ni:
            continue
        tree = cKDTree(np.array([res[j].atoms[res[j].head] for j in ni]))
        for i in ci:
            d_, k_ = tree.query(res[i].atoms[res[i].tail], k=min(4, len(ni)), distance_upper_bound=max_dist)
            for d, k in zip(np.atleast_1d(d_), np.atleast_1d(k_)):
                if np.isfinite(d) and ni[k] != i and res[ni[k]].entity == res[i].entity:
                    cand.append((float(d), i, ni[k]))
    cand.sort()
    succ, pred, root = {}, {}, list(range(len(res)))

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x
    for _, i, j in cand:
        if i in succ or j in pred or find(i) == find(j):
            continue
        succ[i], pred[j] = j, i
        root[find(i)] = find(j)
    return succ


def segments(res: list[Residue], succ: dict[int, int]) -> list[list[int]]:
    has_pred = set(succ.values())
    out = []
    for i in range(len(res)):
        if i in has_pred:
            continue
        seg = [i]
        while seg[-1] in succ:
            seg.append(succ[seg[-1]])
        out.append(seg)
    return out


_ALIGNERS: dict = {}


def _aligner(mode: str):
    if mode not in _ALIGNERS:
        from Bio import Align
        al = Align.PairwiseAligner(mode=mode, match_score=2, mismatch_score=-1, open_gap_score=-5,
                                   extend_gap_score=-1)
        if mode == "global":
            if "end_insertion_score" in dir(type(al)):
                al.end_insertion_score = 0
                al.end_deletion_score = 0
            else:
                al.target_end_gap_score = 0
                al.query_end_gap_score = 0
        _ALIGNERS[mode] = al
    return _ALIGNERS[mode]


def align_seq(a: str, b: str, mode: str = "local") -> tuple[float, list[tuple[int, int]]]:
    if not a or not b:
        return 0.0, []
    aln = next(iter(_aligner(mode).align(a, b)), None)
    if aln is None:
        return 0.0, []
    pairs = [(i, j) for (a0, a1), (b0, b1) in zip(*aln.aligned) for i, j in zip(range(a0, a1), range(b0, b1))]
    return float(aln.score), pairs


def match_residues(cand: list[Residue], cand_segments: list[list[int]], ref: list[Residue],
                   ref_chains: list[list[int]], max_options: int = 4) -> list[dict[int, int]]:
    """Candidate residue -> reference residue maps, best sequence score first.

    Each candidate entity is assigned to one reference chain (all one-to-one assignments are tried
    when there are few entities, so identical chains, e.g. a homodimer partner, give several
    near-equal options for the caller to resolve geometrically). Within an entity, chain pieces
    of >= MIN_SEGMENT residues are aligned locally to the chain, longest first; a piece aligned with
    identity below MIN_IDENTITY, or onto residues already claimed, is left unmatched.
    """
    ents = sorted({cand[s[0]].entity for s in cand_segments})
    ref_seq = ["".join(ref[j].one for j in ch) for ch in ref_chains]
    segs = {e: sorted([s for s in cand_segments if cand[s[0]].entity == e and len(s) >= MIN_SEGMENT],
                      key=len, reverse=True) for e in ents}
    cache: dict = {}

    def seg_align(si: tuple, c: int):
        key = (si, c)
        if key not in cache:
            seq = "".join(cand[i].one for i in si)
            score, pairs = align_seq(seq, ref_seq[c])
            ident = sum(seq[i] == ref_seq[c][j] for i, j in pairs) / max(len(pairs), 1)
            cache[key] = (score, pairs, ident)
        return cache[key]

    score = np.zeros((len(ents), len(ref_chains)))
    for a, e in enumerate(ents):
        for c in range(len(ref_chains)):
            score[a, c] = sum(seg_align(tuple(s), c)[0] for s in segs[e] if seg_align(tuple(s), c)[2] >= MIN_IDENTITY)
    options = []
    if len(ents) <= 4 and len(ref_chains) <= 4:
        slots = list(range(len(ref_chains))) + [None] * max(0, len(ents) - len(ref_chains))
        for chosen in set(itertools.permutations(slots, len(ents))):
            options.append((sum(score[a, c] for a, c in enumerate(chosen) if c is not None), chosen))
    else:                                      # greedy for large assemblies
        chosen, used = [], set()
        for a in range(len(ents)):
            c = max((c for c in range(len(ref_chains)) if c not in used), key=lambda c: score[a, c], default=None)
            chosen.append(c)
            used.add(c)
        options.append((0.0, tuple(chosen)))
    options.sort(key=lambda x: -x[0])
    best = options[0][0] if options else 0.0
    maps = []
    for total, chosen in options[:max_options]:
        if maps and total < 0.98 * best:
            break
        m, claimed = {}, set()
        for a, c in enumerate(chosen):
            if c is None:
                continue
            for s in segs[ents[a]]:
                _, pairs, ident = seg_align(tuple(s), c)
                if ident < MIN_IDENTITY:
                    continue
                pairs = [(s[i], ref_chains[c][j]) for i, j in pairs if ref_chains[c][j] not in claimed]
                for i, j in pairs:
                    m[i] = j
                    claimed.add(j)
        maps.append(m)
    return maps or [{}]


def native_map(a: list[Residue], b: list[Residue], chain_pairs: list[tuple[str, str]]) -> dict[int, int]:
    """Residue map between two experimental structures, chain by chain (global, free end gaps)."""
    m = {}
    ia = {c: [i for i, r in enumerate(a) if r.chain == c] for c, _ in chain_pairs}
    ib = {c: [i for i, r in enumerate(b) if r.chain == c] for _, c in chain_pairs}
    for ca, cb in chain_pairs:
        sa = "".join(a[i].one for i in ia[ca])
        sb = "".join(b[i].one for i in ib[cb])
        for i, j in align_seq(sa, sb, "global")[1]:
            m[ia[ca][i]] = ib[cb][j]
    return m


# -------------------------------------------------------------------- metrics
def _pairs(cand: list[Residue], ref: list[Residue], m: dict[int, int], names=None, ref_set=None):
    P, Q, R = [], [], []
    for i, j in m.items():
        if ref_set is not None and j not in ref_set:
            continue
        for n, x in cand[i].atoms.items():
            if (names is None or n in names) and n in ref[j].atoms:
                P.append(x)
                Q.append(ref[j].atoms[n])
                R.append(j)
    return np.array(P).reshape(-1, 3), np.array(Q).reshape(-1, 3), np.array(R, dtype=int)


def _rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1)))) if len(a) else float("nan")


def tm_score(P: np.ndarray, Q: np.ndarray, L_ref: int) -> float:
    """TM-score of matched C-alpha pairs, normalised by the reference length, with a superposition
    search over fragment seeds (as TM-score does; the correspondence is fixed)."""
    if len(P) < 3:
        return 0.0
    d0 = max(1.24 * np.cbrt(max(L_ref - 15, 1)) - 1.8, 0.5)
    best = 0.0
    n = len(P)
    for L in sorted({n, max(n // 2, 4), max(n // 4, 4), min(8, n)}, reverse=True):
        for s in range(0, n - L + 1, max(1, L // 2)):
            idx = np.arange(s, s + L)
            for _ in range(6):
                if len(idx) < 3:
                    break
                T = kabsch(P[idx], Q[idx])
                d = np.linalg.norm(T.apply(P) - Q, axis=1)
                best = max(best, float(np.sum(1.0 / (1.0 + (d / d0) ** 2)) / L_ref))
                new = np.nonzero(d < d0 * 1.5)[0]
                if np.array_equal(new, idx):
                    break
                idx = new
    return best


@dataclass
class Context:
    """Everything about the reference (experimental after structure) of one example."""
    action: str
    after: list[Residue]
    after_chains: list[list[int]]
    site: set[int]                     # residues within SITE_RADIUS of the action site
    action_res: list[int]              # residues the action names (mutated / protonated); [] for bind
    action_target: dict[int, str]      # mutate: residue -> component; protonate: residue -> label
    ref_labels: dict[int, str]         # protonation labels of s' (from the true code)
    bonds: list[tuple[int, int]]       # consecutive residues joined by a peptide bond in after
    before_xyz: dict                   # (after residue, atom) -> before coordinate (before frame)
    partner: set[int] = field(default_factory=set)
    system: set[int] = field(default_factory=set)
    interface: set[int] = field(default_factory=set)     # CAPRI 10 A interface residues
    contacts: list[tuple[int, int]] = field(default_factory=list)
    after_in_before: dict = field(default_factory=dict)  # (residue, atom) -> after superposed on before
    s_in_before: dict = field(default_factory=dict)      # (residue, atom) -> decoded s superposed on before
    seq_ignore: set = field(default_factory=set)         # residues whose type differs between the two
                                                         # crystals outside the action (tag / end offsets)
    expected: set = field(default_factory=set)           # residues the codec represents (matched by the floor)


def _near(res: list[Residue], targets: list[int], pool, radius: float) -> set[int]:
    from scipy.spatial import cKDTree
    pts = [x for j in targets for x in res[j].atoms.values()]
    if not pts:
        return set()
    tree = cKDTree(np.array(pts))
    out = set()
    for j in pool:
        X = np.array(list(res[j].atoms.values()))
        if len(X) and np.isfinite(tree.query(X, k=1, distance_upper_bound=radius)[0]).any():
            out.add(j)
    return out


def make_context(action: str, after: list[Residue], before: list[Residue], before_to_after: dict[int, int],
                 s_res: list[Residue], s_to_after: dict[int, int], floor_res: list[Residue],
                 floor_to_after: dict[int, int], actions: list[Action], partner_chain: str | None) -> Context:
    chains = chains_of(after)
    bonds = []
    for ch in chains:
        for a, b in zip(ch, ch[1:]):
            ta, hb = after[a].tail, after[b].head
            if ta in after[a].atoms and hb in after[b].atoms and \
                    np.linalg.norm(after[a].atoms[ta] - after[b].atoms[hb]) <= PEPTIDE_MAX:
                bonds.append((a, b))
    labels = {floor_to_after[i]: r.label for i, r in enumerate(floor_res) if i in floor_to_after and r.label}
    # action residues in after coordinates, through s -> after
    pos_to_s = {(r.entity, r.pos): i for i, r in enumerate(s_res)}
    act_res, target = [], {}
    for a in actions:
        if a.kind in ("mutate", "protonate"):
            i = pos_to_s.get((a.entity, a.tile))
            if i is not None and i in s_to_after:
                act_res.append(s_to_after[i])
    partner = {j for j, r in enumerate(after) if partner_chain and r.chain == partner_chain}
    system = set(range(len(after))) - partner
    if action == "bind_partner":
        site = _near(after, sorted(partner), system, SITE_RADIUS) | _near(after, sorted(system), partner, SITE_RADIUS)
    else:
        site = _near(after, act_res, range(len(after)), SITE_RADIUS) | set(act_res)
    ctx = Context(action, after, chains, site, act_res, target, labels, bonds, {}, partner, system)
    for j in act_res:
        ctx.action_target[j] = after[j].comp if action == "mutate" else labels.get(j, "")
    if action == "bind_partner" and partner:
        ctx.interface = _near(after, sorted(partner), system, INTERFACE_RADIUS) | \
            _near(after, sorted(system), partner, INTERFACE_RADIUS)
        from scipy.spatial import cKDTree
        P = [(j, x) for j in partner for x in after[j].atoms.values()]
        tree = cKDTree(np.array([x for _, x in P]))
        cont = set()
        for j in system:
            for x in after[j].atoms.values():
                for k in tree.query_ball_point(x, CONTACT):
                    cont.add((j, P[k][0]))
        ctx.contacts = sorted(cont)
    # direction frame: before coordinates as they are, after superposed onto before on background
    # atoms (outside the site), so the fit does not pull the site toward either structure
    for i, j in before_to_after.items():
        for n, x in before[i].atoms.items():
            ctx.before_xyz[(j, n)] = x
    keys = [(j, n) for (j, n) in ctx.before_xyz if j not in ctx.site and n in after[j].atoms]
    if len(keys) >= 3:
        T = kabsch(np.array([after[j].atoms[n] for j, n in keys]), np.array([ctx.before_xyz[k] for k in keys]))
        ctx.after_in_before = {(j, n): T.apply(after[j].atoms[n][None])[0] for (j, n) in ctx.before_xyz
                               if n in after[j].atoms}
    # decoded s in the same frame: the origin of predicted displacements, so that codec error shared
    # by every decoded structure cancels instead of masquerading as a predicted change
    s_xyz = {(s_to_after[i], n): x for i, r in enumerate(s_res) if i in s_to_after for n, x in r.atoms.items()}
    keys = [k for k in s_xyz if k[0] not in ctx.site and k in ctx.before_xyz]
    if len(keys) >= 3:
        T = kabsch(np.array([s_xyz[k] for k in keys]), np.array([ctx.before_xyz[k] for k in keys]))
        ctx.s_in_before = {k: T.apply(x[None])[0] for k, x in s_xyz.items()}
    return ctx


def best_map(cand: list[Residue], maps: list[dict[int, int]], ref: list[Residue]) -> dict[int, int]:
    """Of near-equal chain assignments (identical chains), the one with the lowest global RMSD."""
    best = None
    for m in maps:
        P, Q, _ = _pairs(cand, ref, m)
        r = _rms(kabsch(P, Q).apply(P), Q) if len(P) >= 3 else float("inf")
        if best is None or r < best[0]:
            best = (r, m)
    return best[1] if best else {}


COMPLETE_RADIUS = 3.0     # A: geometric completion of residues left unmatched by sequence alignment


def _anchor(r: Residue):
    for n in ("CA", "C1'", "P"):
        if n in r.atoms:
            return r.atoms[n]
    return None


def complete_map(cand: list[Residue], m: dict[int, int], ref: list[Residue], radius: float = COMPLETE_RADIUS) -> dict[int, int]:
    """Add residues that sequence alignment could not place (chain pieces shorter than MIN_SEGMENT,
    next to residues the dictionary does not cover): after superposing on the matched residues, an
    unmatched candidate residue takes the nearest unmatched reference residue of the same type whose
    anchor atom (CA, or C1' for nucleotides) lies within ``radius``."""
    from scipy.spatial import cKDTree
    P, Q, _ = _pairs(cand, ref, m)
    if len(P) < 3:
        return m
    T = kabsch(P, Q)
    free = [j for j in range(len(ref)) if j not in set(m.values()) and _anchor(ref[j]) is not None]
    todo = [i for i in range(len(cand)) if i not in m and _anchor(cand[i]) is not None]
    if not free or not todo:
        return m
    tree = cKDTree(np.array([_anchor(ref[j]) for j in free]))
    cand_xyz = T.apply(np.array([_anchor(cand[i]) for i in todo]))
    pairs = []
    for i, x in zip(todo, cand_xyz):
        d_, k_ = tree.query(x, k=min(3, len(free)), distance_upper_bound=radius)
        for d, k in zip(np.atleast_1d(d_), np.atleast_1d(k_)):
            if np.isfinite(d) and cand[i].one == ref[free[k]].one:
                pairs.append((float(d), i, free[k]))
    out, used = dict(m), set(m.values())
    for _, i, j in sorted(pairs):
        if i not in out and j not in used:
            out[i] = j
            used.add(j)
    return out


def score(cand: list[Residue], maps: list[dict[int, int]], ctx: Context, own_links: dict[int, int] | None = None) -> dict:
    """Metrics of one candidate structure against the context's reference."""
    m = complete_map(cand, best_map(cand, maps, ctx.after), ctx.after)
    after, out = ctx.after, {}
    P, Q, R = _pairs(cand, after, m)
    n_ref = len(after)
    out["n_ref"], out["n_cand"], out["matched"] = n_ref, len(cand), len(m)
    exp = ctx.expected or set(range(n_ref))
    out["coverage"] = len(exp & set(m.values())) / max(len(exp), 1)
    out["extra"] = len(cand) - len(m)
    out["extra_excess"] = out["extra"] - getattr(ctx, "extra_allow", 0)
    if len(P) < 3:
        out["rmsd_all"] = out["rmsd_site"] = out["rmsd_ca"] = float("nan")
        out["tm"] = 0.0
        return out
    T = kabsch(P, Q)
    Pa = T.apply(P)
    out["rmsd_all"] = _rms(Pa, Q)
    site = np.isin(R, list(ctx.site))
    out["rmsd_site"] = _rms(Pa[site], Q[site]) if site.any() else float("nan")
    Pc, Qc, _ = _pairs(cand, after, m, names=("CA",))
    out["rmsd_ca"] = _rms(kabsch(Pc, Qc).apply(Pc), Qc) if len(Pc) >= 3 else float("nan")
    n_ca = sum("CA" in r.atoms for r in after)
    out["tm"] = tm_score(Pc, Qc, n_ca)

    # sequence and action fidelity
    seq_err = 0
    for i, j in m.items():
        if (j in ctx.action_target and ctx.action == "mutate") or j in ctx.seq_ignore:
            continue
        seq_err += cand[i].one != after[j].one
    out["seq_errors"] = seq_err
    inv = {j: i for i, j in m.items()}
    if ctx.action == "mutate":
        out["site_ok"] = all(j in inv and cand[inv[j]].comp == c for j, c in ctx.action_target.items()) \
            and bool(ctx.action_target)
    elif ctx.action == "protonate":
        out["site_ok"] = all(j in inv and cand[inv[j]].label == l for j, l in ctx.action_target.items()) \
            and bool(ctx.action_target)
    else:
        want = [j for j in ctx.partner if j in exp]
        part = [j for j in want if j in inv]
        ents_p = {cand[inv[j]].entity for j in part}
        ents_s = {cand[inv[j]].entity for j in ctx.system if j in inv}
        out["site_ok"] = bool(want) and len(part) >= 0.9 * len(want) and not (ents_p & ents_s)
    lab = [(cand[i].label == ctx.ref_labels[j]) for i, j in m.items() if j in ctx.ref_labels and cand[i].label]
    out["label_acc"] = float(np.mean(lab)) if lab else float("nan")

    # physical checks
    links = own_links if own_links is not None else peptide_links(cand)
    broken = 0
    for a, b in ctx.bonds:
        ta, hb = after[a].tail, after[b].head
        if a in inv and b in inv and ta in cand[inv[a]].atoms and hb in cand[inv[b]].atoms:
            broken += np.linalg.norm(cand[inv[a]].atoms[ta] - cand[inv[b]].atoms[hb]) > BOND_BROKEN
    out["broken_bonds"] = int(broken)
    out["clashes"] = clashes(cand, links, m, ctx)
    out["close_contacts"] = clashes(cand, links, m, ctx, CLOSE)

    # direction: predicted vs observed displacement over site atoms present in before, cand and after
    shared = [(i, j, n) for i, j in m.items() for n in cand[i].atoms
              if (j, n) in ctx.after_in_before and (j, n) in ctx.s_in_before]
    bg = [(i, j, n) for i, j, n in shared if j not in ctx.site]
    names = [(i, j, n) for i, j, n in shared if j in ctx.site]
    if names and len(bg) >= 3:
        Tb = kabsch(np.array([cand[i].atoms[n] for i, j, n in bg]), np.array([ctx.s_in_before[(j, n)] for i, j, n in bg]))
        Xc = Tb.apply(np.array([cand[i].atoms[n] for i, j, n in names]))
        Xs = np.array([ctx.s_in_before[(j, n)] for i, j, n in names])
        Xb = np.array([ctx.before_xyz[(j, n)] for i, j, n in names])
        Xa = np.array([ctx.after_in_before[(j, n)] for i, j, n in names])
        dp, dt = (Xc - Xs).ravel(), (Xa - Xb).ravel()
        nd, nt = np.linalg.norm(dp), np.linalg.norm(dt)
        out["direction_cos"] = float(dp @ dt / (nd * nt)) if nd > 1e-6 and nt > 1e-6 else float("nan")
        out["site_shift_true"] = float(nt / math.sqrt(len(names)))
        out["site_shift_pred"] = float(nd / math.sqrt(len(names)))
    else:
        out["direction_cos"] = out["site_shift_true"] = out["site_shift_pred"] = float("nan")

    if ctx.action == "bind_partner" and ctx.partner:
        # docking metrics need the partner as an entity of its own (no_change has no partner at all;
        # with identical chains its single entity could otherwise be mapped onto the partner)
        ents_p = {cand[i].entity for i, j in m.items() if j in ctx.partner}
        ents_s = {cand[i].entity for i, j in m.items() if j in ctx.system}
        if ents_p and not (ents_p & ents_s):
            out.update(_docking(cand, m, ctx))
        else:
            out.update({"lrmsd": float("nan"), "irmsd": float("nan"), "fnat": 0.0, "dockq": float("nan")})
    return out


def clashes(cand: list[Residue], links: dict[int, int], m: dict[int, int], ctx: Context,
            cutoff: float = CLASH) -> int:
    """Heavy-atom pairs closer than ``cutoff`` between residues that are not backbone neighbours."""
    from scipy.spatial import cKDTree
    adj = set()
    for i, j in links.items():
        adj.add((i, j))
        adj.add((j, i))
    inv = {j: i for i, j in m.items()}
    for a, b in ctx.bonds:
        if a in inv and b in inv:
            adj.add((inv[a], inv[b]))
            adj.add((inv[b], inv[a]))
    X, owner, names = [], [], []
    for i, r in enumerate(cand):
        for n, x in r.atoms.items():
            X.append(x)
            owner.append(i)
            names.append(n)
    if len(X) < 2:
        return 0
    n_clash = 0
    for p, q in cKDTree(np.array(X)).query_pairs(cutoff):
        a, b = owner[p], owner[q]
        if a == b or (a, b) in adj:
            continue
        if names[p] == "SG" and names[q] == "SG":
            continue
        n_clash += 1
    return n_clash


def _docking(cand: list[Residue], m: dict[int, int], ctx: Context) -> dict:
    after = ctx.after
    out = {}
    Ps, Qs, _ = _pairs(cand, after, m, DOCK_BACKBONE, ctx.system)
    Pp, Qp, _ = _pairs(cand, after, m, DOCK_BACKBONE, ctx.partner)
    if len(Ps) >= 3 and len(Pp):
        out["lrmsd"] = _rms(kabsch(Ps, Qs).apply(Pp), Qp)
    else:
        out["lrmsd"] = float("nan")
    Pi, Qi, _ = _pairs(cand, after, m, DOCK_BACKBONE, ctx.interface)
    out["irmsd"] = _rms(kabsch(Pi, Qi).apply(Pi), Qi) if len(Pi) >= 3 else float("nan")
    inv = {j: i for i, j in m.items()}
    kept = 0
    for a, b in ctx.contacts:
        if a in inv and b in inv:
            A = np.array(list(cand[inv[a]].atoms.values()))
            B = np.array(list(cand[inv[b]].atoms.values()))
            kept += (np.linalg.norm(A[:, None] - B[None], axis=-1) <= CONTACT).any()
    out["fnat"] = kept / max(len(ctx.contacts), 1)
    if all(np.isfinite([out["lrmsd"], out["irmsd"]])):
        out["dockq"] = (out["fnat"] + 1 / (1 + (out["irmsd"] / 1.5) ** 2) + 1 / (1 + (out["lrmsd"] / 8.5) ** 2)) / 3
    else:
        out["dockq"] = float("nan")
    return out


# ------------------------------------------------------------ token strings
def split_example(vocab, tokens, start: int) -> tuple[TesseraCode, list[Action], TesseraCode]:
    """(s, actions, s') of a training sequence <bos> s <sep> a... <sep> s' <eos>."""
    tokens = [int(t) for t in tokens]
    sep = vocab.id("sep")
    i1 = tokens.index(sep)
    s = vocab.parse(tokens[:i1] + [vocab.id("eos")])
    acts, p = [], None
    for t in tokens[i1 + 1:start - 1]:
        if p is None:
            p = CodeParser(vocab, mode="action", k=s.k, kt=s.k_torsion, context=s)
        p.feed(t)
        if p.done:
            acts.append(p.result)
            p = None
    q = CodeParser(vocab, mode="body")
    for t in tokens[start:]:
        q.feed(t)
    return s, acts, q.result


def parse_body(vocab, tokens) -> TesseraCode | None:
    q = CodeParser(vocab, mode="body")
    try:
        for t in tokens:
            q.feed(int(t))
    except Exception:  # noqa: BLE001
        return None
    return q.result if q.done else None


def symbolic(codec: Codec, s: TesseraCode, actions: list[Action]) -> TesseraCode | None:
    if any(a.kind not in ("mutate", "protonate") for a in actions):
        return None
    out = s
    for a in actions:
        out = apply_symbolic(codec, out, a)
    return out


def token_owners(vocab, code: TesseraCode) -> tuple[np.ndarray, np.ndarray]:
    """For every token of the body of ``code`` (``<k>`` .. ``<eos>``): the global tile index it
    belongs to (-1 if none) and the record index (-1 if none). Structural tokens (<E>, <E_end>,
    <eos>, header) have both -1."""
    c, k, kt = vocab.config, code.k, code.k_torsion
    F = c.far_extra_levels
    tile, rec = [-1, -1], [-1, -1]                      # <k> <kt>
    g = 0
    for ent in code.entities:
        tile.append(-1)
        rec.append(-1)
        for n, tc in enumerate(ent.tiles):
            L = 1 + len(tc.torsions) * (1 + kt)
            if n > 0:
                L += (0 if c.implied_tree else 1) + (1 + k) + (1 + k + (F if tc.far else 0))
            tile += [g] * L
            rec += [-1] * L
            g += 1
        tile.append(-1)
        rec.append(-1)
    for ri, r in enumerate(code.records):
        L = 5 + (1 + k) + (1 + k + (F if r.far else 0))
        tile += [-1] * L
        rec += [ri] * L
    tile.append(-1)
    rec.append(-1)
    return np.array(tile), np.array(rec)


def canonical_templates(dictionary) -> dict[str, int]:
    return {c: dictionary.index(n) for c, n in STANDARD.items() if n in dictionary}


# ------------------------------------------------------------------ examples
CANDIDATES = ("no_change", "symbolic", "floor", "oracle", "before_real")


def _prepare(codec: Codec, code: TesseraCode, after: list[Residue], after_chains: list[list[int]]):
    res = decoded_residues(codec, code)
    links = peptide_links(res)
    maps = match_residues(res, segments(res, links), after, after_chains)
    return res, links, maps


def evaluate_example(codec: Codec, tokens, start: int, meta: dict, mmcif_dir, rollouts: dict | None = None,
                     candidates=CANDIDATES, after_tokens=None) -> dict:
    """Score the rollouts (name -> generated target tokens) and the baselines of one example.

    Edit-format examples (meta "format" == "edit"): rollouts are edits of s, applied to s before
    scoring; ``after_tokens`` (the full s' code, stored in the shard) gives the floor; ``oracle`` is s
    with the true edit applied. A transition can only move residues s has, so the residues counted
    as expected are those present in both experimental structures, and residues of s absent from s'
    are not counted as extra (the allowance is the no-change baseline's own count)."""
    from pathlib import Path

    from .dataset import load_chains
    v = codec.vocab
    edit_fmt = meta.get("format") == "edit"
    true_edit = partner = None
    if edit_fmt:
        from .edit import apply_edit, parse_edit, partner_of, split_edit_example
        s, acts, true_edit = split_edit_example(codec, tokens, start)
        if after_tokens is None:
            raise ValueError("edit-format example without its after tokens")
        sp = v.parse([int(x) for x in after_tokens])
        partner = partner_of(acts)
    else:
        s, acts, sp = split_example(v, tokens, start)
    action, (_, pid_a, pid_b) = meta["action"], meta["key"].split("|")
    ca, cb = meta["chains"]
    d = Path(mmcif_dir)
    before = structure_residues(load_chains(d / f"{pid_a}.cif.gz", ca))
    after = structure_residues(load_chains(d / f"{pid_b}.cif.gz", cb))
    after_chains = chains_of(after)
    b2a = native_map(before, after, list(zip(ca, cb)))
    s_res, s_links, s_maps = _prepare(codec, s, after, after_chains)
    f_res, f_links, f_maps = _prepare(codec, sp, after, after_chains)
    ctx = make_context(action, after, before, b2a, s_res, best_map(s_res, s_maps, after), f_res,
                       best_map(f_res, f_maps, after), acts, cb[-1] if action == "bind_partner" else None)
    out = {"key": meta["key"], "action": action, "n_site": len(ctx.site), "n_action_res": len(ctx.action_res),
           "candidates": {}}
    if action != "bind_partner" and len(ctx.action_res) != len(acts):
        out["warning"] = f"{len(acts)} actions, {len(ctx.action_res)} located in after"
    C = out["candidates"]
    fm = complete_map(f_res, best_map(f_res, f_maps, after), after)
    # edit format: a transition moves residues s has, and a partner arrives - residues present in both
    # crystals, plus the partner's (2026-10-21: the partner was missing here, so bind could never pass)
    ctx.expected = set(fm.values()) & ((set(b2a.values()) | ctx.partner) if edit_fmt else set(fm.values()))
    if edit_fmt:
        ctx.seq_ignore = {j for i, j in b2a.items() if before[i].one != after[j].one and j not in ctx.action_target}
    out["n_expected"] = len(ctx.expected)
    nc = {"decodable": True, **score(s_res, s_maps, ctx, s_links)}
    if edit_fmt:
        ctx.extra_allow = nc["extra"]
        nc["extra_excess"] = 0
    if "no_change" in candidates:
        C["no_change"] = nc
    if edit_fmt and "oracle" in candidates:
        r, l, m = _prepare(codec, apply_edit(codec, s, true_edit, partner), after, after_chains)
        C["oracle"] = {"decodable": True, "n_tokens": len(v.serialize_edit(true_edit)), **score(r, m, ctx, l)}
    if "floor" in candidates:
        C["floor"] = {"decodable": True, **score(f_res, f_maps, ctx, f_links)}
    if "symbolic" in candidates:
        sym = symbolic(codec, s, acts)
        if sym is not None:
            r, l, m = _prepare(codec, sym, after, after_chains)
            C["symbolic"] = {"decodable": True, **score(r, m, ctx, l)}
    if "before_real" in candidates:
        C["before_real"] = {"decodable": True, **score(before, [b2a], ctx, peptide_links(before))}
    for name, gen in (rollouts or {}).items():
        if edit_fmt:
            e_ = parse_edit(codec, s, acts, gen)
            try:
                code = apply_edit(codec, s, e_, partner) if e_ is not None else None
            except Exception:  # noqa: BLE001
                code = None
        else:
            code = parse_body(v, gen)
        if code is None:
            C[name] = {"decodable": False, "n_tokens": len(gen)}
            continue
        try:
            r, l, m = _prepare(codec, code, after, after_chains)
        except Exception as e:  # noqa: BLE001  (decoding failure counts as an invalid rollout)
            C[name] = {"decodable": False, "n_tokens": len(gen), "error": f"{type(e).__name__}: {e}"[:200]}
            continue
        C[name] = {"decodable": True, "n_tokens": len(gen), **score(r, m, ctx, l)}
    return out


# ---------------------------------------------------------------- selection
def select_examples(data_dir, split: str, subsets=("strict",), actions=None, max_per_action: int = 0,
                    exclude_keys: set | None = None) -> list[tuple[np.ndarray, int, dict]]:
    """Examples of a split, filtered by subset / action and the evaluation exclusion list; with
    ``max_per_action`` a deterministic sample (smallest sha1 of the key) per action."""
    import hashlib

    from .dataset import read_shards
    exclude_keys = exclude_keys or set()
    out = [(np.array(t), s, m) for t, s, m in read_shards(data_dir, split)
           if (not subsets or m.get("subset") in subsets) and (not actions or m["action"] in actions)
           and m["key"] not in exclude_keys]
    if max_per_action:
        by: dict[str, list] = {}
        for e in out:
            by.setdefault(e[2]["action"], []).append(e)
        out = []
        for a in sorted(by):
            out += sorted(by[a], key=lambda e: hashlib.sha1(e[2]["key"].encode()).hexdigest())[:max_per_action]
    return out


def load_model(checkpoint, device, data_summary: dict | None = None):
    """A trained TransitionModel and its checkpoint record; checks vocabulary and dictionary."""
    import torch

    from .model import ModelConfig, TransitionModel
    st = torch.load(checkpoint, map_location=device, weights_only=False)
    if data_summary is not None:
        if st["vocab_size"] != data_summary["vocab_size"]:
            raise ValueError(f"checkpoint vocab {st['vocab_size']} != data vocab {data_summary['vocab_size']}")
        if st.get("dictionary_sha256") and data_summary.get("dictionary_sha256") and \
                st["dictionary_sha256"] != data_summary["dictionary_sha256"]:
            raise ValueError("checkpoint and data were built with different tile dictionaries")
    m = TransitionModel(st["vocab_size"], ModelConfig(**st["model_config"])).to(device).eval()
    m.load_state_dict(st["model"])
    return m, {k: st[k] for k in ("step", "best", "vocab_size", "dictionary_sha256", "args") if k in st}


# ------------------------------------------------------------- multi-step
@dataclass
class StateCheck:
    valid: bool
    info: dict
    position: dict            # (entity, position) of a residue in the checked code -> reference residue
    residues: list


def check_state(codec: Codec, code: TesseraCode | None, ref: list[Residue], ref_chains: list[list[int]],
                bonds: list[tuple[int, int]], expected: set[int], expect_one: dict[int, str] | None = None,
                expect_label: dict[int, str] | None = None, extra_allow: int = 0,
                seq_ignore: set | None = None) -> StateCheck:
    """Is a (rolled-out) state still in the valid set? Decodable; every expected residue present
    (>= 95%) with the expected type, at most 2% extra residues; the given protonation labels
    realised; no broken backbone bond of the reference; no atom overlap (< CLASH).
    Also reports heavy-atom RMSD to ``ref``."""
    if code is None:
        return StateCheck(False, {"decodable": False}, {}, [])
    try:
        res = decoded_residues(codec, code)
    except Exception as e:  # noqa: BLE001
        return StateCheck(False, {"decodable": False, "error": str(e)[:200]}, {}, [])
    links = peptide_links(res)
    m = complete_map(res, best_map(res, match_residues(res, segments(res, links), ref, ref_chains), ref), ref)
    inv = {j: i for i, j in m.items()}
    expect_one, expect_label = expect_one or {}, expect_label or {}
    cov = len(expected & set(m.values())) / max(len(expected), 1)
    seq_ignore = seq_ignore or set()
    seq_err = sum(res[i].one != expect_one.get(j, ref[j].one) for i, j in m.items()
                  if j in expect_one or j not in seq_ignore)
    lab_err = sum(j not in inv or res[inv[j]].label != l for j, l in expect_label.items())
    broken = 0
    for a, b in bonds:
        ta, hb = ref[a].tail, ref[b].head
        if a in inv and b in inv and ta in res[inv[a]].atoms and hb in res[inv[b]].atoms:
            broken += np.linalg.norm(res[inv[a]].atoms[ta] - res[inv[b]].atoms[hb]) > BOND_BROKEN

    class _B:
        pass
    ctx = _B()
    ctx.bonds = bonds
    n_clash = clashes(res, links, m, ctx)
    P, Q, _ = _pairs(res, ref, m)
    rmsd = _rms(kabsch(P, Q).apply(P), Q) if len(P) >= 3 else float("nan")
    extra = len(res) - len(m)
    info = {"decodable": True, "coverage": cov, "seq_errors": int(seq_err), "label_errors": int(lab_err),
            "broken_bonds": int(broken), "clashes": int(n_clash), "extra": int(extra), "rmsd": rmsd,
            "n_res": len(res)}
    valid = (cov >= 0.95 and seq_err == 0 and lab_err == 0 and broken == 0 and n_clash == 0
             and extra - extra_allow <= max(2, 0.02 * len(expected)))
    pos = {(res[i].entity, res[i].pos): j for i, j in m.items()}
    return StateCheck(bool(valid), info, pos, res)


def read_jsonl(path):
    """Records of a .jsonl.gz written by an eval stage; a tail cut by an interruption is ignored."""
    import gzip
    import json
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    return
    except (EOFError, OSError):
        return


def recover_jsonl(path) -> list[dict]:
    """Valid records of an interrupted output, rewritten into a clean file (a gzip member cut in the
    middle would otherwise hide everything appended after it)."""
    import gzip
    import json
    from pathlib import Path
    path = Path(path)
    if not path.exists():
        return []
    recs = list(read_jsonl(path))
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, default=float) + "\n")
    tmp.replace(path)
    return recs


# ------------------------------------------------------------- decoding aids
def edit_length_quantiles(data_dir, split: str = "train", qs=(0.5, 0.9, 0.95, 0.99, 0.995)) -> dict:
    """Per action: quantiles of the true edit length (target tokens) in a split, from the shard
    offsets / target starts only. Used to cap generation (training split: no evaluation data)."""
    import gzip
    import json
    from pathlib import Path
    lens: dict[str, list[int]] = {}
    for npz in sorted(Path(data_dir).glob(f"{split}_*.npz")):
        with np.load(npz) as z:
            off, st = z["offsets"], z["target_start"]
        meta = [json.loads(line) for line in gzip.open(npz.with_suffix(".meta.jsonl.gz"), "rt", encoding="utf-8")]
        for m, n in zip(meta, np.diff(off) - st):
            if m.get("format") == "edit":
                lens.setdefault(m["action"], []).append(int(n))
    return {a: {"n": len(v), **{f"{q:g}": int(np.ceil(np.quantile(v, q))) for q in qs}} for a, v in lens.items()}


def intrinsic_check(codec: Codec, s: TesseraCode, actions: list[Action], edit_tokens,
                    s_res: list | None = None, s_links: dict | None = None) -> dict:
    """Validity of a generated edit judged from s alone (no reference structure): parses as an
    edit of s; after applying it, no backbone bond of s is broken (> BOND_BROKEN) and no heavy atom
    of an edited residue or of the placed partner overlaps (< CLASH) an atom of another residue
    that is not its backbone neighbour (SG-SG excepted). Used to choose among sampled candidates."""
    from scipy.spatial import cKDTree

    from .edit import apply_edit, parse_edit, partner_of
    e = parse_edit(codec, s, actions, edit_tokens)
    if e is None:
        return {"valid": False, "reason": "not a valid edit", "clashes": -1, "broken": -1, "n_items": 0}
    try:
        res = decoded_residues(codec, apply_edit(codec, s, e, partner_of(actions)))
    except Exception as ex:  # noqa: BLE001
        return {"valid": False, "reason": f"apply: {type(ex).__name__}", "clashes": -1, "broken": -1,
                "n_items": len(e.items)}
    s_res = s_res if s_res is not None else decoded_residues(codec, s)
    s_links = s_links if s_links is not None else peptide_links(s_res)
    at = {(r.entity, r.pos): i for i, r in enumerate(res)}
    adj, broken = set(), 0
    for i, j in s_links.items():
        a, b = at.get((s_res[i].entity, s_res[i].pos)), at.get((s_res[j].entity, s_res[j].pos))
        if a is None or b is None:
            continue
        adj |= {(a, b), (b, a)}
        ta, hb = res[a].tail, res[b].head
        if ta in res[a].atoms and hb in res[b].atoms and \
                np.linalg.norm(res[a].atoms[ta] - res[b].atoms[hb]) > BOND_BROKEN:
            broken += 1
    for i, j in peptide_links(res).items():
        adj |= {(i, j), (j, i)}
    edited = {(it.entity, it.tile) for it in e.items}
    n_ent = len(s.entities)
    touched = {i for i, r in enumerate(res) if r.entity >= n_ent or any(t in edited for t in r.tiles)}
    X, owner, names = [], [], []
    for i, r in enumerate(res):
        for n, x in r.atoms.items():
            X.append(x)
            owner.append(i)
            names.append(n)
    clashes = 0
    if touched and len(X) > 1:
        for p_, q_ in cKDTree(np.array(X)).query_pairs(CLASH):
            a, b = owner[p_], owner[q_]
            if a == b or (a, b) in adj or (a not in touched and b not in touched):
                continue
            if names[p_] == "SG" and names[q_] == "SG":
                continue
            clashes += 1
    return {"valid": broken == 0 and clashes == 0, "reason": "", "clashes": int(clashes), "broken": int(broken),
            "n_items": len(e.items)}
