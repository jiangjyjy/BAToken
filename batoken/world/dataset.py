"""World-model training examples from verified (before, action, after) structure pairs.

One example is the token sequence ``<bos> s <sep> a <sep> s' <eos>`` for a pair
whose chains were chosen by the chain verification step:

* both structures are restricted to the compared polymer chains (one chain per system; for
  partner arrival, plus the partner chain on the after side). Non-polymer ligands are dropped:
  this is the protein-action phase (mutation, protonation change, partner arrival);
* protonation states come from PDB2PQR + PROPKA at each entry's crystallization pH (decision A of
  the first update), cached per structure;
* both sides are encoded at the same certificate tolerance and with the same residual levels
  (k = max of the two, torsion levels likewise), so the action tokens of the partner entity and
  the header of s' use one precision;
* the action is read off the residue alignment of the two structures: the substituted residue
  (mutate), every residue whose predicted protonation state changed (protonate; one
  ``<act:protonate>`` group per residue, concatenated), or the partner entity (bind).

Examples are written as shards: ``<split>_<n>.npz`` holding ``tokens`` (concatenated int32),
``offsets`` and ``target_start``, plus ``<split>_<n>.meta.jsonl.gz`` with one record per example.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..code.codec import Codec, CodecConfig, EncodeResult, UncertifiableError
from ..code.tokens import Action
from ..protonation import Protonation, assign_protonation, attach
from ..structure import Structure
from ..tiles.dictionary import TileDictionary
from .actions import action_tokens, check_action

PROTEIN_ACTIONS = ("mutate", "protonate", "bind_partner")


class SkipPair(Exception):
    """The pair cannot become a training example; the message is the reason (counted, not fatal)."""


@dataclass
class ExampleConfig:
    epsilon: float = 1.0
    max_tokens: int = 24576          # full sequence length cap
    protonation: bool = True
    protonation_cache: str = ""      # directory for cached PDB2PQR labels ("" = no cache)
    actions: tuple[str, ...] = PROTEIN_ACTIONS
    target: str = "edit"             # "edit": s' as an edit of s (issue #11) | "full": s' rewritten (v1)
    tau: float = 1.0                 # edit target: residues moving more than this (A) are edited
    radius: float = 8.0              # edit target: ... and lying within this distance (A) of the action site
    anchor_after: bool = False       # full target only: serialize s' anchored to s (issue #10, superseded)


# ------------------------------------------------------------------ structures
def load_chains(path: str | Path, chains: list[str]) -> Structure:
    """Polymer residues of ``chains`` (in this order), heavy atoms, first altloc; pH from the header."""
    import gemmi
    doc = gemmi.cif.read(str(path))
    block = doc.sole_block()
    st = gemmi.make_structure_from_block(block)
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    ph = None
    try:
        v = block.find_value("_exptl_crystal_grow.pH")
        ph = float(v) if v not in (None, "?", ".") else None
    except (ValueError, RuntimeError):
        pass
    rows = []
    model = st[0]
    names = {ch.name for ch in model}
    for cname in chains:
        if cname not in names:
            raise SkipPair(f"chain {cname} missing")
        ch = model[cname]           # look up by name: gemmi chain proxies kept in a dict go stale
        for res in ch.get_polymer():
            # selenomethionine is a phasing artifact, not chemistry of the system: read it as MET
            # (as AlphaFold's data pipeline does), so SeMet and native crystals compare as equal
            semet = res.name == "MSE"
            for atom in res:
                p = atom.pos
                name, elem = atom.name, atom.element.name
                if semet and name == "SE":
                    name, elem = "SD", "S"
                rows.append((p.x, p.y, p.z, elem, name, "MET" if semet else res.name, res.seqid.num, cname,
                             res.seqid.icode.strip()))
    if not rows:
        raise SkipPair("no polymer atoms")
    cols = list(zip(*rows))
    return Structure(np.stack(cols[:3], axis=1), *cols[3:9], hetero=np.zeros(len(rows), dtype=bool), ph=ph)


MIN_BACKBONE = 0.5      # fraction of residues that must have N, CA and C


def backbone_fraction(s: Structure) -> float:
    """Fraction of polymer residues with a complete N-CA-C backbone.

    Some old entries deposit C-alpha traces only (1DPI, 2BLM, 2HVP, ...: every residue is a lone
    CA). No residue tile matches them, so they cannot be encoded at all; they are skipped before
    protonation and encoding instead of failing inside the codec.
    """
    seen: dict[tuple, set] = {}
    for c, r, i, n in zip(s.chain_ids, s.res_ids, s.ins_codes, s.atom_names):
        seen.setdefault((c, r, i), set()).add(n)
    if not seen:
        return 0.0
    return sum({"N", "CA", "C"} <= v for v in seen.values()) / len(seen)


def side_keys(pair: dict, chains: dict) -> tuple[tuple[str, list[str]], tuple[str, list[str]]]:
    """(entry, chains) of the before and after structures; for partner arrival the after side
    also carries the partner chain."""
    ca = list(chains["before"].values())
    cb = list(chains["after"].values())
    if pair["action"] == "bind_partner":
        if not pair.get("partner_chain"):
            raise SkipPair("partner chain unknown")
        cb = cb + [pair["partner_chain"]]
    return (pair["before"], ca), (pair["after"], cb)


def protonation_cache_path(cache: str | Path, pid: str, chains: list[str]) -> Path:
    h = hashlib.sha1(f"{pid}|{','.join(chains)}".encode()).hexdigest()[:16]
    return Path(cache) / h[:2] / f"{h}.json"


def protonation_status(prot: Protonation) -> str:
    """"pdb2pqr" (PDB2PQR labelled the residues), "no_titratable" (nothing to label) or "fallback"
    (PDB2PQR produced nothing: every label is the model-pKa guess, not comparable with predicted ones)."""
    if prot.n_predicted:
        return "pdb2pqr"
    return "fallback" if prot.n_fallback else "no_titratable"


def protonate(s: Structure, pid: str, chains: list[str], cfg: ExampleConfig) -> tuple[Structure, str]:
    """Attach predicted protonation labels (on-disk cache when configured); returns protonation_status."""
    if not cfg.protonation:
        return s, "none"
    path = protonation_cache_path(cfg.protonation_cache, pid, chains) if cfg.protonation_cache else None
    if path is not None and path.exists():
        prot = Protonation.load(path)
        return attach(s, prot), protonation_status(prot)
    prot = assign_protonation(s)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{np.random.randint(1 << 30)}.tmp")
        prot.save(tmp)
        tmp.replace(path)
    return attach(s, prot), protonation_status(prot)


# ------------------------------------------------------------------- encoding
class CodecPool:
    """Codecs that differ only in fixed torsion levels (the vocabulary is identical)."""

    def __init__(self, dictionary: TileDictionary, config: CodecConfig):
        self.dictionary, self.config = dictionary, config
        self._by_kt: dict = {}
        self.base = Codec(dictionary, config)

    def fixed(self, kt: int) -> Codec:
        if kt not in self._by_kt:
            cfg = CodecConfig.from_dict({**self.config.to_dict(), "torsion_levels": int(kt)})
            self._by_kt[kt] = Codec(self.dictionary, cfg)
        return self._by_kt[kt]


def encode_pair(pool: CodecPool, a: Structure, b: Structure, eps: float,
                chain_pairs: list[tuple[str, str]] | None = None) -> tuple[EncodeResult, EncodeResult, dict]:
    """Encode both sides at tolerance ``eps`` with shared residual levels k and torsion levels.

    With ``chain_pairs`` ((before chain, after chain) per system), the tree of each after entity is
    the min_depth BFS anchored to the before code (anchor_ranks), so s' is serialized in the order of
    s wherever the two structures agree and an action is a local edit of the string. Without it both
    sides use the plain min_depth tree (graph centre), whose root and order can change completely
    between two crystals of the same protein. Returns (before, after, anchor).
    """
    from ..tiling import tile_structure
    try:
        ra = pool.base.encode(a, epsilon=eps)
        tb = tile_structure(b, pool.dictionary, pool.base.ligand_fragmenter)
        if not tb.tiles:
            raise ValueError("no atom of the structure is covered by the tile dictionary")
        anchor = anchor_ranks(ra, tb, chain_pairs) if chain_pairs else {}
        rb = pool.base.encode(tiling=tb, epsilon=eps, anchor=anchor)
    except UncertifiableError as e:
        raise SkipPair("uncertifiable") from e
    k = max(ra.certificate.k, rb.certificate.k)
    kt = max(ra.certificate.k_torsion, rb.certificate.k_torsion)
    codec = pool.fixed(kt)
    return (codec.encode(tiling=ra.tiling, epsilon=eps, k=k),
            codec.encode(tiling=tb, epsilon=eps, k=k, anchor=anchor), anchor)


def _entity_residues(tiling, ei: int) -> list[tuple[tuple, list[int], str]]:
    """Residues of one entity in chemical order: (chain, res_id, icode), tile indices within the
    entity (one for an amino acid, sugar-phosphate then base for a nucleotide), component."""
    s, out, last = tiling.structure, [], None
    for v, g in enumerate(tiling.entities[ei].tiles):
        a0 = tiling.tiles[g].atoms[0]
        key = (s.chain_ids[a0], int(s.res_ids[a0]), s.ins_codes[a0])
        if key != last:
            out.append((key, [], s.res_names[a0]))
            last = key
        out[-1][1].append(v)
    return out


def anchor_ranks(ra: EncodeResult, tiling_b, chain_pairs: list[tuple[str, str]]) -> dict[int, dict[int, float]]:
    """For each after entity whose chain pairs with a before chain: tile index within the entity ->
    serialization position of the corresponding before tile. Residues are matched by sequence
    alignment (free end gaps), so numbering differences between entries do not matter."""
    pos_a = {g: n for tiles in ra.serial_tiles for n, g in enumerate(tiles)}
    ent_a, ent_b = {}, {}
    for i, e in enumerate(ra.tiling.entities):
        ent_a.setdefault(e.chain, i)
    for i, e in enumerate(tiling_b.entities):
        ent_b.setdefault(e.chain, i)
    anchor = {}
    for ca, cb in chain_pairs:
        ia, ib = ent_a.get(ca), ent_b.get(cb)
        if ia is None or ib is None:
            continue
        A, B = _entity_residues(ra.tiling, ia), _entity_residues(tiling_b, ib)
        ranks = {}
        for i, j in align([(None, None, x[2]) for x in A], [(None, None, x[2]) for x in B]):
            for va, vb in zip(A[i][1], B[j][1]):
                ranks[vb] = float(pos_a[ra.tiling.entities[ia].tiles[va]])
        if ranks:
            anchor[ib] = ranks
    return anchor


def order_agreement(rb: EncodeResult, anchor: dict[int, dict[int, float]]) -> float | None:
    """Fraction of anchored after tiles that keep the before order: longest increasing run of their
    before positions along the after serialization, over the number of anchored tiles (1 = s' lists
    the shared tiles in exactly the order of s)."""
    import bisect
    n, keep = 0, 0
    for ib, ranks in (anchor or {}).items():
        local = {g: v for v, g in enumerate(rb.tiling.entities[ib].tiles)}
        seq = [ranks[local[g]] for g in rb.serial_tiles[ib] if local[g] in ranks]
        tails: list[float] = []
        for x in seq:
            i = bisect.bisect_left(tails, x)
            if i == len(tails):
                tails.append(x)
            else:
                tails[i] = x
        n, keep = n + len(seq), keep + len(tails)
    return keep / n if n else None


# ------------------------------------------------------------- correspondence
ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
       "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
       "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M"}
END_IGNORE = 2          # aligned positions at each end where differences are tag / truncation offsets


def canonical(component: str) -> str:
    """One-letter code of the parent amino acid (PTR -> Y, SEP -> S, CSO -> C); 'X' if unknown."""
    if component in ONE:
        return ONE[component]
    try:
        import gemmi
        info = gemmi.find_tabulated_residue(component)
        code = info.one_letter_code.strip().upper() if info else ""
        return code if len(code) == 1 else "X"
    except ImportError:
        return "X"


def _aligner():
    from Bio import Align
    al = Align.PairwiseAligner(mode="global", match_score=2, mismatch_score=-1, open_gap_score=-5,
                               extend_gap_score=-1)
    if "end_insertion_score" in dir(type(al)):
        al.end_insertion_score = 0
        al.end_deletion_score = 0
    else:
        al.target_end_gap_score = 0
        al.query_end_gap_score = 0
    return al


_ALIGNER = None


def residue_tiles(res: EncodeResult, chain: str) -> list[tuple[int, int, str]]:
    """Protein residue tiles of ``chain`` in chemical order: (code entity, code position, component)."""
    pos = {}
    for ei, tiles in enumerate(res.serial_tiles):
        for n, g in enumerate(tiles):
            pos[g] = (ei, n)
    out = []
    for ent in res.tiling.entities:
        if ent.chain != chain or ent.kind != "protein":
            continue
        for g in ent.tiles:
            t = res.tiling.tiles[g]
            out.append((*pos[g], res.tiling.structure.res_names[t.atoms[0]]))
    return out


def align(a: list, b: list) -> list[tuple[int, int]]:
    global _ALIGNER
    if _ALIGNER is None:
        _ALIGNER = _aligner()
    sa = "".join(canonical(x[2]) for x in a)
    sb = "".join(canonical(x[2]) for x in b)
    if not sa or not sb:
        return []
    aln = next(iter(_ALIGNER.align(sa, sb)), None)
    if aln is None:
        return []
    return [(i, j) for (a0, a1), (b0, b1) in zip(*aln.aligned) for i, j in zip(range(a0, a1), range(b0, b1))]


def derive_actions(pair: dict, chains: dict, ra: EncodeResult, rb: EncodeResult, codec: Codec) -> list[Action]:
    """The action(s) turning the before code into the after code, read off the residue alignment."""
    D = codec.dictionary
    act = pair["action"]
    if act == "bind_partner":
        pchain = pair["partner_chain"]
        ej = next((j for j, e in enumerate(rb.tiling.entities) if e.chain == pchain), None)
        if ej is None:
            raise SkipPair("partner chain not encoded")
        return [Action("bind", new_entity=rb.code.entities[ej])]
    actions = []
    for sysid, ca in chains["before"].items():
        cb = chains["after"].get(sysid)
        ta, tb = residue_tiles(ra, ca), residue_tiles(rb, cb)
        m_ = align(ta, tb)
        for k, (i, j) in enumerate(m_):
            ei, n, comp_a = ta[i]
            ej, m, comp_b = tb[j]
            end = k < END_IGNORE or k >= len(m_) - END_IGNORE
            if canonical(comp_a) != canonical(comp_b):
                if end:
                    continue
                if act != "mutate":
                    raise SkipPair("sequence differs")
                actions.append(Action("mutate", ei, n, rb.code.entities[ej].tiles[m].template))
                continue
            if comp_a != comp_b:
                # same parent amino acid, different chemistry (phosphorylation, oxidation, ...):
                # the after state would carry a change the action does not explain
                raise SkipPair("residue modification differs")
            tpl_a = D[ra.code.entities[ei].tiles[n].template]
            tpl_b = D[rb.code.entities[ej].tiles[m].template]
            if act == "protonate" and tpl_a.protonation and tpl_b.protonation and \
                    tpl_a.protonation != tpl_b.protonation:
                name = f"{tpl_a.base_name}:{tpl_b.protonation}"
                if name not in D:
                    raise SkipPair("protonation identity missing")
                actions.append(Action("protonate", ei, n, D.index(name)))
    if act == "mutate" and len(actions) != len(pair.get("mutations") or [None]):
        raise SkipPair(f"mutations found {len(actions)}")
    if not actions:
        raise SkipPair("no action")
    for a in actions:
        try:
            check_action(codec, ra.code, a)
        except ValueError as e:
            raise SkipPair(f"invalid action: {e}") from e
    return actions


# ------------------------------------------------------------------- examples
@dataclass
class Example:
    tokens: np.ndarray
    target_start: int
    meta: dict = field(default_factory=dict)
    after: np.ndarray | None = None  # full s' code tokens (edit target: kept for evaluation only)
    owner: np.ndarray | None = None  # (L, 2) entity / tile of every token (edit target; -1 = none)


def build_tokens(codec: Codec, ra: EncodeResult, actions: list[Action], rb: EncodeResult) -> tuple[list[int], int]:
    v = codec.vocab
    seq = [v.id("bos")] + ra.tokens[1:-1] + [v.id("sep")]
    for a in actions:
        seq += action_tokens(codec, a)
    seq.append(v.id("sep"))
    start = len(seq)
    return seq + rb.tokens[1:], start


def make_example(pair: dict, chains: dict, mmcif_dir: str | Path, pool: CodecPool, cfg: ExampleConfig) -> Example:
    if pair["action"] not in cfg.actions:
        raise SkipPair("action not in this phase")
    d = Path(mmcif_dir)
    (pa, ca), (pb, cb) = side_keys(pair, chains)
    a = load_chains(d / f"{pa}.cif.gz", ca)
    b = load_chains(d / f"{pb}.cif.gz", cb)
    for side, x in (("before", a), ("after", b)):
        if backbone_fraction(x) < MIN_BACKBONE:
            raise SkipPair(f"backbone incomplete ({side}; C-alpha trace)")
    a, meth_a = protonate(a, pa, ca, cfg)
    b, meth_b = protonate(b, pb, cb, cfg)
    pairs = [(chains["before"][k], chains["after"][k]) for k in chains["before"] if k in chains["after"]]
    ra, rb, anchor = encode_pair(pool, a, b, cfg.epsilon, pairs if cfg.anchor_after else None)
    codec = pool.fixed(ra.certificate.k_torsion)
    actions = derive_actions(pair, chains, ra, rb, codec)
    edit_stats: dict = {}
    if cfg.target == "edit":
        from .edit import (EditRangeError, apply_edit, edit_owners, extract_edit, parse_edit, partner_of,
                           prefix_owners)
        try:
            edit, edit_stats = extract_edit(codec, ra, rb, actions, pairs,
                                            pair.get("partner_chain") if pair["action"] == "bind_partner" else None,
                                            cfg.tau, cfg.radius)
        except EditRangeError as e:
            raise SkipPair("edit move beyond 30 A") from e
        v = codec.vocab
        etoks = v.serialize_edit(edit)
        parsed = parse_edit(codec, ra.code, actions, etoks, raise_errors=True)   # a failure keeps its traceback
        if parsed is None or v.serialize_edit(parsed) != etoks:
            raise ValueError("edit target is not accepted by the edit grammar")
        codec.decode(apply_edit(codec, ra.code, parsed, partner_of(actions)))   # must decode
        seq = [v.id("bos")] + ra.tokens[1:-1] + [v.id("sep")]
        for a in actions:
            seq += action_tokens(codec, a)
        seq.append(v.id("sep"))
        start = len(seq)
        seq = seq + etoks
        owner = np.concatenate([prefix_owners(v, ra.code, actions),
                                np.array(edit_owners(v, edit, ra.code.k, ra.code.k_torsion), dtype=np.int32).reshape(-1, 2)])
        if len(owner) != len(seq):
            raise ValueError(f"owners {len(owner)} != tokens {len(seq)}")
    else:
        seq, start = build_tokens(codec, ra, actions, rb)
    if len(seq) > cfg.max_tokens:
        raise SkipPair("too long")
    v = pair.get("verify") or {}
    meta = {
        "key": f"{pair['action']}|{pair['before']}|{pair['after']}", "action": pair["action"],
        "split": pair["split"], "subset": pair.get("subset", ""), "component": pair.get("component"),
        "families": pair.get("families", []), "hub": bool(pair.get("hub_clusters")),
        "n_actions": len(actions), "len": len(seq), "len_before": len(ra.tokens), "len_after": len(rb.tokens),
        "k": ra.certificate.k, "k_torsion": ra.certificate.k_torsion,
        "bound_before": round(ra.certificate.rmsd_bound, 4), "bound_after": round(rb.certificate.rmsd_bound, 4),
        "coverage": [round(ra.tiling.coverage, 4), round(rb.tiling.coverage, 4)],
        "same_space_group": bool(pair.get("same_space_group")), "same_citation": bool(pair.get("same_citation")),
        "far_dev": v.get("far_dev"), "site_dev": v.get("site_dev"), "ca_rmsd": v.get("ca_rmsd"),
        "n_entry_pairs": pair.get("n_entry_pairs", 1),
        "chains": [ca, cb], "protonation_status": [meth_a, meth_b],
        "format": cfg.target, "tau": cfg.tau if cfg.target == "edit" else None, **edit_stats,
        "owners": cfg.target == "edit",
        "serialization": "anchored" if anchor else "min_depth",
        "order_agreement": (round(x, 4) if (x := order_agreement(rb, anchor)) is not None else None),
        "depth": [ra.certificate.depth, rb.certificate.depth],
    }
    edit_fmt = cfg.target == "edit"
    return Example(np.asarray(seq, dtype=np.int32), start, meta,
                   np.asarray(rb.tokens, dtype=np.int32) if edit_fmt else None,
                   owner.astype(np.int16) if edit_fmt else None)


# --------------------------------------------------------------------- shards
class ShardWriter:
    def __init__(self, out: str | Path, split: str, shard_size: int = 2000):
        self.out, self.split, self.shard_size = Path(out), split, shard_size
        self.buf: list[Example] = []
        self.n = 0
        self.out.mkdir(parents=True, exist_ok=True)

    def add(self, ex: Example) -> None:
        self.buf.append(ex)
        if len(self.buf) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        stem = self.out / f"{self.split}_{self.n:04d}"
        lens = np.array([len(e.tokens) for e in self.buf], dtype=np.int64)
        extra = {}
        if all(e.after is not None for e in self.buf):
            alens = np.array([len(e.after) for e in self.buf], dtype=np.int64)
            extra = {"after_tokens": np.concatenate([e.after for e in self.buf]),
                     "after_offsets": np.concatenate([[0], np.cumsum(alens)])}
        if all(e.owner is not None for e in self.buf):
            extra["owner"] = np.concatenate([e.owner for e in self.buf])     # (sum L, 2), aligned with tokens
        np.savez(stem.with_suffix(".npz"), tokens=np.concatenate([e.tokens for e in self.buf]),
                 offsets=np.concatenate([[0], np.cumsum(lens)]),
                 target_start=np.array([e.target_start for e in self.buf], dtype=np.int64), **extra)
        with gzip.open(stem.with_suffix(".meta.jsonl.gz"), "wt", encoding="utf-8") as f:
            for e in self.buf:
                f.write(json.dumps(e.meta, separators=(",", ":")) + "\n")
        self.buf, self.n = [], self.n + 1


def read_shards(directory: str | Path, split: str, owners: bool = False):
    """Yield (tokens, target_start, meta) for every example of a split; with ``owners``,
    (tokens, target_start, meta, owner (L, 2) or None)."""
    for npz in sorted(Path(directory).glob(f"{split}_*.npz")):
        # read each array once: indexing the NpzFile per example re-reads the whole token array,
        # and every slice then keeps its own full copy alive (OOM on the full data, 2026-10-19)
        with np.load(npz) as z:
            tokens, off, start = z["tokens"], z["offsets"], z["target_start"]
            own = z["owner"] if owners and "owner" in z.files else None
        meta = [json.loads(l) for l in gzip.open(npz.with_suffix(".meta.jsonl.gz"), "rt", encoding="utf-8")]
        for i, m in enumerate(meta):
            if owners:
                yield tokens[off[i]:off[i + 1]], int(start[i]), m, (own[off[i]:off[i + 1]] if own is not None else None)
            else:
                yield tokens[off[i]:off[i + 1]], int(start[i]), m


def read_after(directory: str | Path, split: str, keys: set | None = None) -> dict[str, np.ndarray]:
    """Full s' code tokens of edit-target shards (key -> tokens), for evaluation."""
    out = {}
    for npz in sorted(Path(directory).glob(f"{split}_*.npz")):
        meta = [json.loads(l) for l in gzip.open(npz.with_suffix(".meta.jsonl.gz"), "rt", encoding="utf-8")]
        if keys is not None and not any(m["key"] in keys for m in meta):
            continue
        with np.load(npz) as z:
            if "after_tokens" not in z.files:
                continue
            tok, off = z["after_tokens"], z["after_offsets"]
        for i, m in enumerate(meta):
            if keys is None or m["key"] in keys:
                out[m["key"]] = tok[off[i]:off[i + 1]]
    return out


# ------------------------------------------------------------------ weighting
@dataclass
class WeightConfig:
    """Sampling weights for training examples (docs/split_protocol.md, "noise").

    * action mixture: action a is drawn with probability proportional to n_a ** action_temperature
      (0 = uniform over actions, 1 = proportional to data);
    * family: within an action, an example's weight is divided by sqrt(number of examples sharing
      its protein families), so heavily studied proteins do not dominate;
    * quality: pairs whose difference is not dominated by crystal-to-crystal variation count more.
      Background = mean deviation of residues away from the action site (far_dev), or the global
      C-alpha RMSD when there is no site (protonation). Same space group and background <= low_bg
      -> 1.0; one of the two -> mid; neither -> low.
    """
    action_temperature: float = 0.5
    family_power: float = 0.5
    low_bg: float = 0.3
    mid: float = 0.6
    low: float = 0.3


def quality_weight(meta: dict, cfg: WeightConfig = WeightConfig()) -> float:
    bg = meta.get("far_dev")
    if bg is None:
        bg = meta.get("ca_rmsd")
    calm = bg is not None and bg <= cfg.low_bg
    iso = bool(meta.get("same_space_group"))
    return 1.0 if calm and iso else (cfg.mid if calm or iso else cfg.low)


def sampling_weights(metas: list[dict], cfg: WeightConfig = WeightConfig()) -> np.ndarray:
    """Per-example sampling probabilities (sum to 1)."""
    from collections import Counter
    acts = Counter(m["action"] for m in metas)
    p_act = {a: n ** cfg.action_temperature for a, n in acts.items()}
    z = sum(p_act.values())
    p_act = {a: x / z for a, x in p_act.items()}
    fam = Counter((m["action"], tuple(m.get("families") or [])) for m in metas)
    raw = np.array([quality_weight(m, cfg) / fam[(m["action"], tuple(m.get("families") or []))] ** cfg.family_power
                    for m in metas])
    w = np.zeros(len(metas))
    for a in acts:
        idx = np.array([i for i, m in enumerate(metas) if m["action"] == a])
        w[idx] = p_act[a] * raw[idx] / raw[idx].sum()
    return w / w.sum()
