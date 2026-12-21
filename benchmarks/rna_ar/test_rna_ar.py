"""Unit & tiny end-to-end smoke tests for RNA autoregressive all-atom generation."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest
import torch

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(CODE))

from batoken.code.codec import Codec, CodecConfig
from batoken.code.tokens import GrammarError
from batoken.structure import Structure
from batoken.tiles.dictionary import TileDictionary
try:
    from batoken.world.model import ModelConfig, TransitionModel
except ModuleNotFoundError:
    from ar_model import ModelConfig, TransitionModel

from metrics_rna_gen import evaluate_rna_structure, rna_fixed_tm_score
from rna_grammar import (
    CANONICAL_RNA_BASES,
    RNAGrammarParser,
    is_clean_canonical_rna_code,
    make_rna_prefix,
    nucleotide_token_spans,
)
from train_rna_ar import evaluate_nll, sample_rna_batch


@pytest.fixture(scope="module")
def dictionary():
    cands = [
        Path(os.environ["BATOKEN_DICT"]) if os.environ.get("BATOKEN_DICT") else None,
        REPO / "data/dictionary_paper.json",
        Path("./data"),
    ]
    for p in cands:
        if p is not None and p.is_file():
            return TileDictionary.load(p)
    raise FileNotFoundError("Could not locate dictionary_paper.json")


@pytest.mark.parametrize("tree", ["fenwick", "chain"])
def test_rna_grammar_random_sampling_100pct_valid(dictionary, tree):
    codec = Codec(dictionary, CodecConfig(tree=tree, torsion_levels=1))
    header = make_rna_prefix(codec.vocab, k=3, kt=1)
    res = sample_rna_batch(
        model=None,
        codec=codec,
        prefixes=[header, header, header],
        k=3,
        kt=1,
        min_nts=[12, 16, 20],
        max_nts=[12, 16, 20],
        mode="random_grammar",
        seed=7,
    )
    for expected_nt, item in zip([12, 16, 20], res):
        assert item["done"] and item["parse_ok"] and item["code"] is not None
        assert is_clean_canonical_rna_code(item["code"], dictionary)
        dec = codec.decode(item["code"])
        ev = evaluate_rna_structure(dec, dictionary)
        assert ev["n_nt"] == expected_nt
        assert ev["paired_canonical"]
        assert ev["intra_bond_rate"] == 1.0
        assert ev["intra_angle_rate"] == 1.0
        assert ev["n_atoms"] >= expected_nt * 18
        spans = nucleotide_token_spans(item["tokens"], codec.vocab)
        assert len(spans) == expected_nt


def test_rna_grammar_rejects_mismatched_base_and_protein_tiles(dictionary):
    codec = Codec(dictionary, CodecConfig(tree="fenwick", torsion_levels=1))
    vocab = codec.vocab
    p = RNAGrammarParser(vocab, k=3, kt=1, min_nt=4, max_nt=8)
    # Find a protein residue tile and verify rejected at tile 0
    prot_tid = next(i for i, t in enumerate(dictionary.templates) if t.kind == "residue")
    with pytest.raises(GrammarError):
        p.feed(vocab.id("tile", prot_tid))
    # Feed A:sp, complete its torsions, then verify G:base is rejected while A:base is allowed
    a_sp = next(i for i, t in enumerate(dictionary.templates) if t.kind == "sugar_phosphate" and t.component == "A")
    g_base = next(i for i, t in enumerate(dictionary.templates) if t.kind == "base" and t.component == "G")
    p.feed(vocab.id("tile", a_sp))
    for _ in range(dictionary[a_sp].n_torsions):
        p.feed(int(p.allowed_ids()[0]))  # tor base
        p.feed(int(p.allowed_ids()[0]))  # tor bit
    allowed = set(p.allowed_ids().tolist())
    assert vocab.id("tile", g_base) not in allowed
    with pytest.raises(GrammarError):
        p.feed(vocab.id("tile", g_base))


def test_real_rna_roundtrip_and_self_tm(dictionary):
    train_dir = REPO / "data/splits/train/rna"
    if not train_dir.is_dir():
        pytest.skip("Local raw mmCIF train split absent on remote worker")
    codec = Codec(dictionary, CodecConfig(tree="fenwick", torsion_levels=1))
    # Pick first canonical RNA chain in train split
    sample_cif = None
    for f in sorted(train_dir.glob("*.cif"))[:30]:
        s = Structure.from_mmcif(f)
        if 20 <= len(s.residues()) <= 80:
            try:
                res = codec.encode(s, k=3)
                if is_clean_canonical_rna_code(res.code, dictionary):
                    sample_cif = (f, res)
                    break
            except Exception:
                continue
    assert sample_cif is not None
    _, res = sample_cif
    dec = codec.decode(res.code)
    ev = evaluate_rna_structure(dec, dictionary)
    assert ev["intra_bond_rate"] == 1.0
    assert ev["intra_angle_rate"] == 1.0
    assert ev["glycosidic_pass_rate"] > 0.7
    assert ev["o3p_pass_rate"] > 0.4
    assert abs(rna_fixed_tm_score(ev["c4_coords"], ev["c4_coords"]) - 1.0) < 1e-6


def test_tiny_model_train_and_masked_vs_unmasked_sampling(dictionary):
    codec = Codec(dictionary, CodecConfig(tree="fenwick", torsion_levels=1))
    vocab = codec.vocab
    header = make_rna_prefix(vocab, k=2, kt=1)
    # Synthesize 4 valid 10-nt RNA sequences via random grammar
    syn = sample_rna_batch(
        model=None, codec=codec, prefixes=[header] * 4, k=2, kt=1,
        min_nts=[10] * 4, max_nts=[10] * 4, mode="random_grammar", seed=99
    )
    items = []
    for i, s in enumerate(syn):
        dec = codec.decode(s["code"])
        ev = evaluate_rna_structure(dec, dictionary)
        items.append({
            "id": f"syn_{i}", "split": 0, "weight": 1.0, "n_nt": ev["n_nt"],
            "n_atoms": ev["n_atoms"], "cluster": f"c{i}", "component": f"comp{i}",
            "sequence": ev["sequence"], "raw_bits": float(vocab.bits(s["tokens"])),
            "tokens": np.asarray(s["tokens"], dtype=np.int64), "c4_coords": ev["c4_coords"].astype(np.float32),
        })

    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.0, max_len=512)
    model = TransitionModel(len(vocab), cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    from train_rna_ar import pack_batch
    ids, tgt, pad = pack_batch([x["tokens"] for x in items], vocab.id("pad"), 512)
    loss1 = model.loss(ids, tgt, pad, reduction="token")
    loss1.backward()
    opt.step()
    opt.zero_grad()
    loss2 = model.loss(ids, tgt, pad, reduction="token")
    assert torch.isfinite(loss1) and torch.isfinite(loss2)

    nll = evaluate_nll(model, items, vocab.id("pad"), 512, torch.device("cpu"), torch.float32)
    assert nll["n_chains"] == 4 and np.isfinite(nll["pooled_neural_bits_per_nt"])

    # Masked sampling must achieve 100% parse & Prop 3.2 validity even on an undertrained model!
    gen_m = sample_rna_batch(
        model=model, codec=codec, prefixes=[header] * 2, k=2, kt=1,
        min_nts=[8, 8], max_nts=[10, 10], mode="masked", temperature=0.9, top_p=0.95, seed=11
    )
    assert all(g["parse_ok"] and g["done"] for g in gen_m)
    for g in gen_m:
        ev = evaluate_rna_structure(codec.decode(g["code"]), dictionary)
        assert ev["intra_bond_rate"] == 1.0 and ev["intra_angle_rate"] == 1.0

    # Prefix continuation test
    spans = nucleotide_token_spans(items[0]["tokens"].tolist(), vocab)
    pref = items[0]["tokens"].tolist()[: spans[6][0]]
    gen_c = sample_rna_batch(
        model=model, codec=codec, prefixes=[pref], k=2, kt=1,
        min_nts=[10], max_nts=[10], mode="masked", temperature=0.9, top_p=0.95, seed=12
    )
    assert gen_c[0]["parse_ok"] and len(nucleotide_token_spans(gen_c[0]["tokens"], vocab)) == 10
