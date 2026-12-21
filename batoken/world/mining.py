"""Mine (before, action, after) structure pairs from PDB-wide metadata.

Works on entry metadata only (sequences, ligands, method, resolution, pH); no
coordinates are read here. Coordinates are checked later, pair by pair
(``scripts/mine/04_verify_pairs.py``).

Model
-----
* Every protein entity is assigned a *system*: its 95 % sequence-identity
  cluster (RCSB ``clusters-by-entity-95``). MMseqs2 sometimes splits one protein
  over several clusters (T4 lysozyme: pseudo-wild type and mutants in different
  clusters), so clusters whose entities share a single UniProt accession are
  merged when their most frequent sequences differ by at most
  ``max_merge_substitutions`` on a shared range. Entities missing from the
  cluster file join a system the same way. A nucleic-acid entity is its own
  system, keyed by its exact sequence.
* Within a system every sequence is aligned once to a reference (the most
  frequent sequence of the system) and described as a *variant*: the covered
  reference range, substitutions, and internal insertions/deletions. Two
  variants are compared on their shared covered range, so different construct
  boundaries (tags, truncations) are not counted as mutations.
* Entries with the same *composition* (multiset of systems) are compared
  pairwise. Differences in sequence, ligand set and crystallization pH decide
  the action:

  ========================  ============================================
  ``mutate``                1..``max_mutations`` substitutions, same ligands
  ``ligand_sub``            same protein, each side has a ligand the other lacks
  ``bind_ligand``           same protein, ligand set A a strict subset of B (apo -> holo,
                            or one more ligand bound)
  ``protonate``             same protein and ligands, |pH difference| >= 1.5
  ``bind_partner``          composition B = composition A + one system
  ========================  ============================================

* Entries that are identical in protein, ligands and pH form a *state*; pairs
  are aggregated to state pairs, represented by the best-resolution entries,
  so a series of 300 redundant structures does not count 300 times.
* Splits are by connected components of 30 % sequence clusters that co-occur
  in a composition, so no protein family appears in two splits.

Ligands exclude crystallization artifacts and small ions (``ARTIFACTS``,
formula weight below ``MIN_LIGAND_WEIGHT``). Every pair records whether both
entries share space group and primary citation, so pairs whose difference may
come from crystal packing or experimental context can be filtered later.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations

# Crystallization additives, buffers, cryoprotectants and common ions (union of the
# lists used by PLINDER / PoseBusters / BioLiP, trimmed to frequent components).
ARTIFACTS = frozenset("""
HOH DOD WAT SO4 PO4 PO3 SUL GOL EDO PEG PGE PG4 1PE 2PE P6G P33 PE4 PE5 PE8 12P 15P PEU MPD MRD DMS DMF
ACT ACY ACE FMT EOH MOH IPA BU3 BUD TRS EPE MES HEPES CIT FLC TAR TLA MLI MLA SIN SUC MAL BTB BCN
CAC IMD AZI NH4 NO3 SCN IOD BR CL F NA K LI RB CS MG CA SR BA ZN MN FE FE2 CO NI CU CU1 CD HG PB PT AU AG
YB GD SM EU TB LU HO ER TM DY PR ND LA CE Y1 OH OXY PER O2 CO2 CMO NO URE GAI GLC_ART BME DTT TCEP DTU
EGL ETE PE3 PE7 XPE CPS CHT SPM SPD PUT DIO OCT HEX DEC TBU BOG LDA LMT LMU OLC MYR PLM STE OLA UNL UNX
XE KR AR NE HE
""".split())
MIN_LIGAND_WEIGHT = 70.0
PH_DELTA = 1.5
ACTIONS = ("mutate", "ligand_sub", "bind_ligand", "protonate", "bind_partner")


# ------------------------------------------------------------------- records
@dataclass
class EntityRec:
    entity_id: str                 # "1L63_1"
    kind: str                      # "protein" | "na"
    seq: str
    chains: list[str]
    system: str = ""               # filled by assign_systems
    c30: str = ""
    uniprot: tuple[str, ...] = ()


@dataclass
class EntryRec:
    entry_id: str
    method: str
    resolution: float | None
    ph: float | None
    release: str
    entities: list[EntityRec]
    ligands: tuple[str, ...]       # sorted, artifacts removed
    space_group: str = ""
    citation: str = ""             # DOI, else PubMed id, of the primary citation

    @property
    def composition(self) -> tuple[str, ...]:
        return tuple(sorted(e.system for e in self.entities))


def ligand_set(nonpolymers: list[tuple[str, float | None]]) -> tuple[str, ...]:
    keep = {c for c, w in nonpolymers if c.upper() not in ARTIFACTS and (w is None or w >= MIN_LIGAND_WEIGHT)}
    return tuple(sorted(keep))


def entry_from_graphql(d: dict) -> EntryRec | None:
    """Parse one RCSB GraphQL ``entries`` item; None if it has no protein entity."""
    info = d.get("rcsb_entry_info") or {}
    res = info.get("resolution_combined") or []
    grow = d.get("exptl_crystal_grow") or []
    ph = next((g.get("pH") for g in grow if g and g.get("pH") is not None), None)
    ents = []
    for p in d.get("polymer_entities") or []:
        poly = p.get("entity_poly") or {}
        t = (poly.get("type") or "").lower()
        kind = "protein" if t == "polypeptide(l)" else ("na" if "nucleotide" in t else None)
        seq = (poly.get("pdbx_seq_one_letter_code_can") or "").replace("\n", "").upper()
        if kind is None or not seq:
            continue
        ids = p.get("rcsb_polymer_entity_container_identifiers") or {}
        ents.append(EntityRec(p["rcsb_id"].upper(), kind, seq, list(ids.get("auth_asym_ids") or []),
                              uniprot=tuple(sorted(ids.get("uniprot_ids") or []))))
    if not any(e.kind == "protein" for e in ents):
        return None
    nps = []
    for n in d.get("nonpolymer_entities") or []:
        cc = ((n.get("nonpolymer_comp") or {}).get("chem_comp") or {})
        if cc.get("id"):
            nps.append((cc["id"], cc.get("formula_weight")))
    cit = d.get("rcsb_primary_citation") or {}
    citation = cit.get("pdbx_database_id_DOI") or (str(cit["pdbx_database_id_PubMed"])
                                                   if cit.get("pdbx_database_id_PubMed") else "")
    return EntryRec(d["rcsb_id"].upper(), info.get("experimental_method") or "", float(res[0]) if res else None,
                    float(ph) if ph is not None else None,
                    ((d.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10],
                    ents, ligand_set(nps), ((d.get("symmetry") or {}).get("space_group_name_H_M") or "").strip(),
                    (citation or "").lower())


def read_clusters(path: str) -> dict[str, int]:
    """Entity id -> cluster index from an RCSB clusters-by-entity file (one cluster per line)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            for e in line.split():
                out[e.upper()] = i
    return out


def _seq_key(seq: str) -> str:
    return hashlib.sha1(seq.encode()).hexdigest()[:12]


def assign_systems(entries: list[EntryRec], c95: dict[str, int], c30: dict[str, int],
                   max_merge_substitutions: int = 10, min_overlap: float = 0.8) -> dict:
    """Set ``system`` and ``c30`` on every entity; returns merge statistics.

    Protein systems start as 95 % clusters (or the exact sequence when the entity is not in
    the cluster file) and are then merged across clusters that share a single UniProt
    accession and whose most frequent sequences are comparable with few substitutions.
    """
    for en in entries:
        for e in en.entities:
            if e.kind == "na":
                e.system = e.c30 = f"na:{_seq_key(e.seq)}"
            else:
                e.system = f"c95:{c95[e.entity_id]}" if e.entity_id in c95 else f"seq:{_seq_key(e.seq)}"
                e.c30 = f"c30:{c30[e.entity_id]}" if e.entity_id in c30 else e.system

    # representative sequence of each initial system, and its single-accession UniProt ids
    seqs: dict[str, Counter] = defaultdict(Counter)
    accs: dict[str, Counter] = defaultdict(Counter)
    for en in entries:
        for e in en.entities:
            if e.kind == "protein":
                seqs[e.system][e.seq] += 1
                if len(e.uniprot) == 1:
                    accs[e.system][e.uniprot[0]] += 1
    by_acc: dict[str, list[str]] = defaultdict(list)
    for sysid, c in accs.items():
        acc, n = c.most_common(1)[0]
        if n >= 0.5 * sum(seqs[sysid].values()):            # the accession describes this system
            by_acc[acc].append(sysid)
    dsu, aligner, merged = _DSU(), make_aligner(), 0
    for acc, systems in by_acc.items():
        if len(systems) < 2:
            continue
        systems.sort(key=lambda s: -sum(seqs[s].values()))
        rep = {s: seqs[s].most_common(1)[0][0] for s in systems}
        for s in systems[1:]:
            for t in systems:
                if t == s or dsu.find(t) == dsu.find(s):
                    continue
                ref = rep[t]
                va = Variant(0, len(ref) - 1, {}, frozenset(), {})
                vb = call_variant(rep[s], ref, aligner)
                if vb is None:
                    continue
                lo, hi = max(va.lo, vb.lo), min(va.hi, vb.hi)
                if hi - lo + 1 < min_overlap * min(len(ref), vb.covered):
                    continue
                if len([p for p in vb.subs if lo <= p <= hi]) <= max_merge_substitutions:
                    dsu.union(s, t)
                    merged += 1
                    break
    if merged:
        root_c30 = {}
        for en in entries:
            for e in en.entities:
                if e.kind == "protein":
                    e.system = dsu.find(e.system)
                    root_c30.setdefault(e.system, e.c30)
        c30_dsu = _DSU()                                     # merged systems share one split component
        for en in entries:
            for e in en.entities:
                if e.kind == "protein":
                    c30_dsu.union(e.c30, root_c30[e.system])
        for en in entries:
            for e in en.entities:
                if e.kind == "protein":
                    e.c30 = c30_dsu.find(e.c30)
    return {"systems_merged_by_uniprot": merged}


# ------------------------------------------------------------------- variants
@dataclass
class Variant:
    lo: int                        # first / last covered reference position (inclusive)
    hi: int
    subs: dict[int, str]           # reference position -> residue
    deletions: frozenset[int]      # internal reference positions missing in this sequence
    insertions: dict[int, str]     # reference position -> inserted residues after it

    @property
    def covered(self) -> int:
        return self.hi - self.lo + 1


def make_aligner():
    from Bio import Align
    a = Align.PairwiseAligner(mode="local", match_score=2, mismatch_score=-1, open_gap_score=-6,
                              extend_gap_score=-1)
    return a


MIN_QUERY_COVERAGE = 0.7       # the local alignment must cover most of the sequence (rejects permutants)


def call_variant(seq: str, ref: str, aligner, min_query_coverage: float = MIN_QUERY_COVERAGE) -> Variant | None:
    """Describe ``seq`` relative to the system reference; None if it is not a variant of it.

    A sequence whose best local alignment covers less than ``min_query_coverage`` of it is not
    a variant (e.g. a circular permutant, a fragment of a fusion, or another domain).
    """
    if seq == ref:
        return Variant(0, len(ref) - 1, {}, frozenset(), {})
    alignments = aligner.align(ref, seq)
    aln = next(iter(alignments), None)
    if aln is None:
        return None                # no positively-scoring local alignment (e.g. disjoint alphabets)
    blocks = list(zip(*aln.aligned))
    if not blocks:
        return None
    if blocks[-1][1][1] - blocks[0][1][0] < min_query_coverage * len(seq):
        return None
    subs, dels, ins = {}, set(), {}
    prev = None
    for (r0, r1), (s0, s1) in blocks:
        if prev is not None:
            pr1, ps1 = prev
            if r0 > pr1:
                dels.update(range(pr1, r0))
            if s0 > ps1:
                ins[r0 - 1] = seq[ps1:s0]
        for i, j in zip(range(r0, r1), range(s0, s1)):
            if ref[i] != seq[j] and seq[j] != "X" and ref[i] != "X":
                subs[i] = seq[j]
        prev = (r1, s1)
    return Variant(blocks[0][0][0], blocks[-1][0][1] - 1, subs, frozenset(dels), ins)


def compare(a: Variant, b: Variant, ref: str, min_overlap: float = 0.8, min_residues: int = 30):
    """Substitutions a -> b on the shared covered range, or None if not comparable / indels differ."""
    lo, hi = max(a.lo, b.lo), min(a.hi, b.hi)
    shared = hi - lo + 1
    if shared < min_residues or shared < min_overlap * min(a.covered, b.covered):
        return None
    da = {p for p in a.deletions if lo <= p <= hi}
    db = {p for p in b.deletions if lo <= p <= hi}
    ia = {p: s for p, s in a.insertions.items() if lo <= p < hi}
    ib = {p: s for p, s in b.insertions.items() if lo <= p < hi}
    if da != db or ia != ib:
        return None
    out = []
    for p in sorted(set(a.subs) | set(b.subs)):
        if lo <= p <= hi and p not in da:
            x, y = a.subs.get(p, ref[p]), b.subs.get(p, ref[p])
            if x != y:
                out.append((p, x, y))
    return out


# --------------------------------------------------------------------- mining
@dataclass
class MiningConfig:
    methods: tuple[str, ...] = ("X-ray", "EM")
    max_resolution: float = 3.0
    max_entities: int = 12
    max_mutations: int = 1
    min_overlap: float = 0.8
    max_group: int = 6000          # entries per composition group; larger groups are skipped and reported
    max_partner_products: int = 2_000_000
    max_ligand_partners: int = 10  # ligand_sub partners per ligand state when a protein has many ligands


@dataclass
class MiningResult:
    states: list[dict] = field(default_factory=list)
    pairs: list[dict] = field(default_factory=list)
    stats: Counter = field(default_factory=Counter)


class _DSU:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def _quality(en: EntryRec, cfg: MiningConfig) -> bool:
    return (en.method in cfg.methods and en.resolution is not None and en.resolution <= cfg.max_resolution
            and len(en.entities) <= cfg.max_entities)


def _rep_key(en: EntryRec):
    return (en.resolution if en.resolution is not None else 99.0, en.entry_id)


def mine(entries: list[EntryRec], cfg: MiningConfig = MiningConfig(), progress=None) -> MiningResult:
    out = MiningResult()
    st = out.stats
    st["entries_in"] = len(entries)
    entries = [e for e in entries if _quality(e, cfg)]
    st["entries_quality"] = len(entries)
    # one entity per system per entry; entries with two variants of one system are skipped
    kept = []
    for en in entries:
        systems = [e.system for e in en.entities]
        if len(systems) != len(set(systems)):
            st["skipped_repeated_system"] += 1
        else:
            kept.append(en)
    entries = kept

    # references and variants per system
    by_system = defaultdict(list)
    for en in entries:
        for e in en.entities:
            by_system[e.system].append(e)
    aligner = make_aligner()
    ref = {}
    var: dict[str, Variant | None] = {}
    for sysid, ents in by_system.items():
        r = Counter(e.seq for e in ents).most_common(1)[0][0]
        ref[sysid] = r
        cache = {}
        for e in ents:
            if e.kind == "na":
                var[e.entity_id] = Variant(0, len(r) - 1, {}, frozenset(), {}) if e.seq == r else None
                continue
            if e.seq not in cache:
                cache[e.seq] = call_variant(e.seq, r, aligner)
            var[e.entity_id] = cache[e.seq]
    st["systems"] = len(by_system)

    def diff(a: EntryRec, b: EntryRec):
        """Total substitutions a -> b over all entities (by system), or None if not comparable."""
        eb = {e.system: e for e in b.entities}
        subs = []
        for ea in a.entities:
            va, vb = var.get(ea.entity_id), var.get(eb[ea.system].entity_id)
            if va is None or vb is None:
                return None
            d = compare(va, vb, ref[ea.system], cfg.min_overlap)
            if d is None:
                return None
            subs += [(ea.system, ea.entity_id, eb[ea.system].entity_id, p, x, y) for p, x, y in d]
        return subs

    groups = defaultdict(list)
    for en in entries:
        groups[en.composition].append(en)
    st["compositions"] = len(groups)

    dsu = _DSU()
    entry_pairs = []                                   # (action, a, b, detail)
    for gi, (comp, members) in enumerate(groups.items()):
        if progress and gi % 2000 == 0:
            progress(f"composition groups {gi}/{len(groups)}")
        if len(members) > cfg.max_group:
            st["skipped_large_groups"] += 1
            st["skipped_large_group_entries"] += len(members)
            continue
        # (1) same ligands: mutations, protonation, identical states
        by_lig = defaultdict(list)
        for en in members:
            by_lig[en.ligands].append(en)
        for bucket in by_lig.values():
            for a, b in combinations(bucket, 2):
                d = diff(a, b)
                if d is None:
                    continue
                if d:
                    if len(d) <= cfg.max_mutations:
                        entry_pairs.append(("mutate", a, b, {"mutations": d}))
                elif (a.ph is not None and b.ph is not None and abs(a.ph - b.ph) >= PH_DELTA
                        and a.method == b.method == "X-ray"):
                    hi_ph, lo_ph = (a, b) if a.ph > b.ph else (b, a)
                    entry_pairs.append(("protonate", hi_ph, lo_ph, {"ph": [hi_ph.ph, lo_ph.ph]}))
                elif (a.ph is None and b.ph is None) or (
                        a.ph is not None and b.ph is not None and abs(a.ph - b.ph) < PH_DELTA):
                    # same state; an entry of unknown pH never bridges two pH conditions
                    dsu.union(a.entry_id, b.entry_id)
        # (2) same protein, different ligands: apo -> holo and ligand substitution
        by_prot = defaultdict(list)
        for en in members:
            key = []
            for e in sorted(en.entities, key=lambda x: x.system):
                v = var.get(e.entity_id)
                key.append(None if v is None else (e.system, tuple(sorted(v.subs.items())), v.deletions,
                                                   tuple(sorted(v.insertions.items()))))
            if None not in key:
                by_prot[tuple(key)].append(en)
        for bucket in by_prot.values():
            lig_groups = defaultdict(list)
            for en in bucket:
                lig_groups[en.ligands].append(en)
            if len(lig_groups) < 2:
                continue
            ligs = sorted(lig_groups)
            reps = {lg: min(lig_groups[lg], key=_rep_key) for lg in ligs}
            for i, la in enumerate(ligs):
                partners = ligs[i + 1:]
                if la and len(ligs) > cfg.max_ligand_partners + 1:
                    # deterministic subsample of substitution partners for heavily liganded proteins
                    partners = sorted(partners, key=lambda lb: hashlib.sha1(
                        f"{la}|{lb}".encode()).hexdigest())[:cfg.max_ligand_partners]
                for lb in partners:
                    a, b = reps[la], reps[lb]
                    if diff(a, b) != []:
                        continue
                    sa_, sb_ = set(la), set(lb)
                    if sa_ < sb_ or sb_ < sa_:
                        # apo -> holo, or one more ligand bound on top of the same ones
                        small, big = (a, b) if sa_ < sb_ else (b, a)
                        entry_pairs.append(("bind_ligand", small, big,
                                            {"ligands": sorted(set(big.ligands) - set(small.ligands)),
                                             "kept_ligands": list(small.ligands)}))
                    else:
                        entry_pairs.append(("ligand_sub", a, b, {"from": sorted(sa_ - sb_), "to": sorted(sb_ - sa_),
                                                                 "kept_ligands": sorted(sa_ & sb_)}))
                        st["ligand_sub_candidates"] += 1

    # states
    for en in entries:
        dsu.find(en.entry_id)
    state_members = defaultdict(list)
    by_id = {en.entry_id: en for en in entries}
    for en in entries:
        state_members[dsu.find(en.entry_id)].append(en)
    state_of, states = {}, {}
    for root, mem in state_members.items():
        mem.sort(key=_rep_key)
        sid = mem[0].entry_id
        states[sid] = mem
        for m in mem:
            state_of[m.entry_id] = sid

    # partner arrival, between state representatives of compositions differing by one system
    reps_by_comp = defaultdict(list)
    for sid, mem in states.items():
        reps_by_comp[mem[0].composition].append(mem[0])
    for comp_b, reps_b in reps_by_comp.items():
        if len(comp_b) < 2:
            continue
        for k, extra in enumerate(comp_b):
            comp_a = comp_b[:k] + comp_b[k + 1:]
            reps_a = reps_by_comp.get(comp_a)
            if not reps_a:
                continue
            if len(reps_a) * len(reps_b) > cfg.max_partner_products:
                st["skipped_partner_products"] += 1
                continue
            for a in reps_a:
                for b in reps_b:
                    if a.ligands != b.ligands:
                        continue
                    sub = EntryRec(b.entry_id, b.method, b.resolution, b.ph, b.release,
                                   [e for e in b.entities if e.system != extra], b.ligands)
                    d = diff(a, sub)
                    if d == []:
                        partner = next(e for e in b.entities if e.system == extra)
                        entry_pairs.append(("bind_partner", a, b, {"partner_system": extra,
                                                                    "partner_kind": partner.kind,
                                                                    "partner_entity": partner.entity_id,
                                                                    "partner_length": len(partner.seq)}))

    # split components over 30 % clusters
    split_dsu = _DSU()
    for en in entries:
        cl = [e.c30 for e in en.entities]
        for c in cl[1:]:
            split_dsu.union(cl[0], c)

    # aggregate to state pairs
    agg = {}
    for action, a, b, detail in entry_pairs:
        sa, sb = state_of[a.entry_id], state_of[b.entry_id]
        if sa == sb:
            continue
        key = (action, sa, sb) if action in ("bind_ligand", "protonate", "bind_partner") else \
            (action,) + tuple(sorted((sa, sb)))
        if action in ("mutate", "ligand_sub") and key[1] != sa:
            a, b = b, a                                    # keep a canonical direction
            if action == "mutate":
                detail = {"mutations": [(s, eb, ea, p, y, x) for s, ea, eb, p, x, y in detail["mutations"]]}
            else:
                detail = {**detail, "from": detail["to"], "to": detail["from"]}
        score = max(_rep_key(a)[0], _rep_key(b)[0])
        cur = agg.get(key)
        if cur is None:
            agg[key] = {"n_entry_pairs": 1, "best": (score, a, b, detail)}
        else:
            cur["n_entry_pairs"] += 1
            if score < cur["best"][0]:
                cur["best"] = (score, a, b, detail)

    for sid, mem in states.items():
        rep = mem[0]
        out.states.append({"state": sid, "composition": list(rep.composition), "ligands": list(rep.ligands),
                           "ph": rep.ph, "members": [m.entry_id for m in mem],
                           "component": split_dsu.find(rep.entities[0].c30)})
    for (action, *_), v in agg.items():
        score, a, b, detail = v["best"]
        rec = {"action": action, "before": a.entry_id, "after": b.entry_id,
               "before_state": state_of[a.entry_id], "after_state": state_of[b.entry_id],
               "resolution": [a.resolution, b.resolution], "method": [a.method, b.method],
               "composition": list(a.composition), "n_entry_pairs": v["n_entry_pairs"],
               "same_space_group": bool(a.space_group) and a.space_group == b.space_group,
               "same_citation": bool(a.citation) and a.citation == b.citation,
               "space_group": [a.space_group, b.space_group],
               "component": split_dsu.find(a.entities[0].c30),
               "entities": {"before": {e.system: {"entity": e.entity_id, "chains": e.chains} for e in a.entities},
                            "after": {e.system: {"entity": e.entity_id, "chains": e.chains} for e in b.entities}}}
        if action == "mutate":
            rec["mutations"] = [{"system": s, "before_entity": ea, "after_entity": eb, "ref_pos": p,
                                 "from": x, "to": y} for s, ea, eb, p, x, y in detail["mutations"]]
            rec["ligands"] = list(a.ligands)
        else:
            rec.update(detail)
        out.pairs.append(rec)
        st[f"pairs_{action}"] += 1
        st[f"entry_pairs_{action}"] += v["n_entry_pairs"]
    st["states"] = len(states)
    st["entry_pairs_total"] = len(entry_pairs)
    return out


def assign_splits(result: MiningResult, fractions=(0.8, 0.1, 0.1), test_components: set[str] = frozenset(),
                  salt: str = "batoken-wm", max_heldout_component: float = 0.02) -> dict:
    """Split whole components (no protein family in two splits) to approximate ``fractions`` of pairs.

    Components in ``test_components`` (e.g. those holding SKEMPI complexes) go to test. The rest
    are visited in a fixed hash order and filled into test, then val, until each holds its share;
    a component above ``max_heldout_component`` of all pairs is kept in train, so a single giant
    family cannot make up most of a held-out split. Returns the split sizes and largest components.
    """
    size = Counter(p["component"] for p in result.pairs)
    total = max(sum(size.values()), 1)
    split_of = {c: "test" for c in size if c in test_components}
    filled = Counter({"test": sum(size[c] for c in split_of)})
    order = sorted((c for c in size if c not in split_of),
                   key=lambda c: hashlib.sha1(f"{salt}:{c}".encode()).hexdigest())
    target = {"test": fractions[2] * total, "val": fractions[1] * total}
    for c in order:
        n = size[c]
        dest = "train"
        if n <= max_heldout_component * total:
            for s in ("test", "val"):
                if filled[s] + n <= target[s]:
                    dest = s
                    break
        split_of[c] = dest
        filled[dest] += n
    for rec in result.pairs:
        rec["split"] = split_of.get(rec["component"], "train")
    for rec in result.states:
        rec["split"] = split_of.get(rec["component"], "train")
    return {"split_pairs": {s: filled[s] for s in ("train", "val", "test")},
            "forced_test_pairs": sum(size[c] for c in test_components if c in size),
            "largest_components": [(c, n, round(n / total, 4), split_of[c]) for c, n in size.most_common(10)]}
