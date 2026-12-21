"""Strict canonical RNA all-atom nucleotide-pair grammar parser wrapping official BAToken CodeParser.

Every accepted token string:
  1. Parses cleanly via the official `Vocabulary.parse()` and decodes via `Codec.decode()`.
  2. Emits a single `<E:rna>` entity with strictly alternating canonical `(sugar_phosphate, base)`
     tile pairs for A, C, G, U where each nucleobase matches its preceding sugar-phosphate residue.
  3. Guarantees 100% intra-tile covalent bond length and angle validity (Proposition 3.2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from batoken.code.codec import Codec, CodecConfig, TesseraCode
from batoken.code.tokens import CodeParser, GrammarError, Vocabulary
from batoken.tiles.dictionary import TileDictionary

CANONICAL_RNA_BASES = ("A", "C", "G", "U")


def rna_template_tables(dictionary: TileDictionary) -> tuple[dict[str, list[int]], dict[str, list[int]], dict[int, tuple[str, str]]]:
    """Return canonical RNA (sp_by_base, base_by_base, meta_by_tid)."""
    sp_by_base: dict[str, list[int]] = {b: [] for b in CANONICAL_RNA_BASES}
    base_by_base: dict[str, list[int]] = {b: [] for b in CANONICAL_RNA_BASES}
    meta_by_tid: dict[int, tuple[str, str]] = {}
    for tid, tmpl in enumerate(dictionary.templates):
        if tmpl.component in CANONICAL_RNA_BASES:
            if tmpl.kind == "sugar_phosphate":
                sp_by_base[tmpl.component].append(tid)
                meta_by_tid[tid] = (tmpl.component, "sugar_phosphate")
            elif tmpl.kind == "base":
                base_by_base[tmpl.component].append(tid)
                meta_by_tid[tid] = (tmpl.component, "base")
    for b in CANONICAL_RNA_BASES:
        if not sp_by_base[b] or not base_by_base[b]:
            raise ValueError(f"Dictionary missing canonical RNA templates for base {b}")
    return sp_by_base, base_by_base, meta_by_tid


def make_rna_prefix(vocab: Vocabulary, k: int, kt: int) -> list[int]:
    """Prefix `<bos> <k:k> <kt:kt> <E:rna>` for single-chain RNA generation."""
    from batoken.tiling import ENTITY_KINDS
    return [
        vocab.id("bos"),
        vocab.id("k", k),
        vocab.id("kt", kt),
        vocab.id("E", ENTITY_KINDS.index("rna")),
    ]


def is_clean_canonical_rna_code(code: TesseraCode, dictionary: TileDictionary) -> bool:
    """Check whether `code` is a single-entity strictly alternating canonical A/C/G/U (sp, base) RNA."""
    if len(code.entities) != 1 or code.entities[0].kind != "rna" or code.records:
        return False
    tiles = code.entities[0].tiles
    if len(tiles) < 2 or len(tiles) % 2 != 0:
        return False
    for i in range(0, len(tiles), 2):
        t_sp = dictionary[tiles[i].template]
        t_b = dictionary[tiles[i + 1].template]
        if t_sp.kind != "sugar_phosphate" or t_b.kind != "base":
            return False
        if t_sp.component not in CANONICAL_RNA_BASES or t_b.component != t_sp.component:
            return False
    return True


def nucleotide_token_spans(tokens: list[int], vocab: Vocabulary) -> list[tuple[int, int]]:
    """Return `(start_idx, end_idx)` in `tokens` for each `(sp, base)` nucleotide pair.

    Expects `tokens` to start with `<bos> <k> <kt> <E:rna>` and end with `<E_end> <eos>`.
    """
    tile_starts = []
    for idx, tid in enumerate(tokens):
        cls, _ = vocab.lookup(int(tid))
        if cls == "tile":
            tile_starts.append(idx)
        elif cls == "E_end":
            e_end_idx = idx
            break
    else:
        raise GrammarError("Missing <E_end> in RNA token sequence")
    if len(tile_starts) % 2 != 0 or not tile_starts:
        raise GrammarError(f"Expected even non-zero tile count for paired RNA, got {len(tile_starts)}")
    spans = []
    for nt in range(0, len(tile_starts), 2):
        s = tile_starts[nt]
        e = tile_starts[nt + 2] if nt + 2 < len(tile_starts) else e_end_idx
        spans.append((s, e))
    return spans


@dataclass
class RNAGrammarParser:
    """Incremental parser & logit mask enforcing single-chain canonical paired all-atom RNA."""
    vocab: Vocabulary
    k: int
    kt: int
    min_nt: int = 16
    max_nt: int = 96
    _parser: CodeParser = field(init=False)
    _sp_ids: list[int] = field(init=False)
    _base_by_comp: dict[str, list[int]] = field(init=False)
    _meta: dict[int, tuple[str, str]] = field(init=False)
    n_tiles: int = 0
    _last_sp_comp: str | None = None
    _entity_closed: bool = False

    def __post_init__(self):
        sp_by, base_by, meta = rna_template_tables(self.vocab.dictionary)
        self._sp_ids = sorted(tid for ids in sp_by.values() for tid in ids)
        self._base_by_comp = {b: sorted(ids) for b, ids in base_by.items()}
        self._meta = meta
        self._parser = CodeParser(self.vocab, mode="code")
        for tok in make_rna_prefix(self.vocab, self.k, self.kt):
            self._parser.feed(tok)

    @property
    def done(self) -> bool:
        return self._parser.done

    @property
    def result(self) -> TesseraCode | None:
        return self._parser.result if self._parser.done else None

    @property
    def n_nucleotides(self) -> int:
        return self.n_tiles // 2

    def allowed_ids(self) -> np.ndarray:
        """Exact admissible token IDs at the current generation step."""
        if self.done:
            return np.zeros(0, dtype=np.int64)
        spec = self._parser.allowed()
        classes = {c for c, _, _ in spec}
        offs = self.vocab.offsets

        # After <E_end>, force immediate <eos> (single-chain RNA).
        if self._entity_closed:
            if "eos" not in classes:
                raise GrammarError(f"Expected <eos> after <E_end>, got {spec}")
            return np.array([self.vocab.id("eos")], dtype=np.int64)

        # At tile selection boundary inside <E:rna>:
        if "tile" in classes:
            if self.n_tiles % 2 == 1:
                # Must emit matching nucleobase tile for the preceding sugar-phosphate!
                assert self._last_sp_comp is not None
                base_tids = self._base_by_comp[self._last_sp_comp]
                return np.array([offs["tile"] + t for t in base_tids], dtype=np.int64)
            # Even tile index: complete nucleotides emitted so far.
            nt = self.n_tiles // 2
            allowed = []
            if nt < self.max_nt:
                allowed.extend(offs["tile"] + t for t in self._sp_ids)
            if nt >= self.min_nt and "E_end" in classes:
                allowed.append(self.vocab.id("E_end"))
            if not allowed:
                raise GrammarError(f"Empty admissible set at nt={nt}, min={self.min_nt}, max={self.max_nt}")
            return np.array(allowed, dtype=np.int64)

        # Otherwise (torsion / rot / rotr / tr / ftr / trr / ptr): delegate directly to official CodeParser.
        return self._parser.allowed_ids().astype(np.int64)

    def feed(self, token_id: int) -> None:
        tid = int(token_id)
        cls, val = self.vocab.lookup(tid)
        if cls == "tile":
            if val not in self._meta:
                raise GrammarError(f"Non-canonical RNA tile id {val}")
            comp, kind = self._meta[val]
            if self.n_tiles % 2 == 0:
                if kind != "sugar_phosphate":
                    raise GrammarError(f"Expected sugar_phosphate at even tile {self.n_tiles}, got {kind}")
                self._last_sp_comp = comp
            else:
                if kind != "base" or comp != self._last_sp_comp:
                    raise GrammarError(
                        f"Expected base {self._last_sp_comp} at odd tile {self.n_tiles}, got {comp}:{kind}"
                    )
                self._last_sp_comp = None
            self.n_tiles += 1
        elif cls == "E_end":
            if self.n_tiles % 2 != 0:
                raise GrammarError("Cannot close RNA entity with unpaired sugar_phosphate tile")
            self._entity_closed = True
        self._parser.feed(tid)

    def feed_prefix_body(self, body_tokens: list[int]) -> None:
        """Advance parser through an existing body prefix (tokens after `<bos> <k> <kt> <E:rna>`)."""
        for t in body_tokens:
            self.feed(int(t))
