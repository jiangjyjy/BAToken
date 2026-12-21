"""Autoregressive all-atom RNA structure language model training, sampling & evaluation.

Reuses `batoken.world.model.TransitionModel` (Pre-Norm RoPE Decoder-only Transformer + StaticCache)
and `RNAGrammarParser` (strict canonical nucleotide-pair grammar mask).

Produces:
  1. Held-out test perplexity and neural entropy-coded bitrate (bits/nt & bits/heavy-atom)
     vs. raw unmodeled BAToken grammar bits.
  2. Unconditional de novo all-atom RNA generation (Grammar-Masked vs. Unmasked ablation vs.
     Random Grammar baseline vs. Real Held-Out RNA3DB reference) with full physical/geometric,
     diversity, and training-set novelty audits + 95% bootstrap CIs.
  3. Conditional 3D suffix completion on held-out RNA3DB test chains (60% prefix -> 40% suffix).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import wasserstein_distance
import torch
from torch.nn import functional as F

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
# Support both local repo and compute-node runtime PYTHONPATH
for cand in (CODE.parents[1], Path("./data")):
    if (cand / "batoken").is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from batoken.code.codec import Codec, CodecConfig
from batoken.code.tokens import GrammarError
from batoken.geometry.se3 import kabsch, rmsd
from batoken.tiles.dictionary import TileDictionary
try:
    from batoken.world.model import ModelConfig, StaticCache, TransitionModel
except ModuleNotFoundError:
    from ar_model import ModelConfig, StaticCache, TransitionModel

from metrics_rna_gen import (
    IDEAL_O3P_A,
    evaluate_rna_structure,
    extract_rna_nucleotides,
    rna_fixed_tm_score,
    rna_unaligned_tm_score,
    worker_div_chunk,
    worker_novelty_one,
)
from rna_grammar import (
    RNAGrammarParser,
    make_rna_prefix,
    nucleotide_token_spans,
)


def load_dataset(npz_path: Path) -> dict:
    with np.load(npz_path, allow_pickle=True) as z:
        meta = json.loads(str(z["meta"][0]))
        toks = z["tokens"]
        offs = z["tok_offsets"]
        c4 = z["c4_coords"]
        c4_offs = z["c4_offsets"]
        items = []
        for i in range(len(offs) - 1):
            items.append({
                "id": str(z["ids"][i]),
                "split": int(z["split_ids"][i]),   # 0=train, 1=val, 2=test
                "weight": float(z["weights"][i]),
                "n_nt": int(z["n_nt"][i]),
                "n_atoms": int(z["n_atoms"][i]),
                "cluster": str(z["clusters"][i]),
                "component": str(z["components"][i]),
                "sequence": str(z["sequences"][i]),
                "raw_bits": float(z["raw_bits"][i]),
                "tokens": toks[offs[i] : offs[i + 1]].astype(np.int64),
                "c4_coords": c4[c4_offs[i] : c4_offs[i + 1]].astype(np.float32),
            })
    return {"meta": meta, "items": items}


def pack_batch(seqs: list[np.ndarray], pad_id: int, max_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(seqs)
    L = min(max_len, max(len(s) for s in seqs))
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    tgt = torch.zeros((B, L), dtype=torch.bool)
    pad = torch.ones((B, L), dtype=torch.bool)
    for b, s in enumerate(seqs):
        n = min(len(s), L)
        ids[b, :n] = torch.from_numpy(s[:n])
        # Predict everything after the 4-token header `<bos> <k> <kt> <E:rna>`
        tgt[b, 4:n] = True
        pad[b, :n] = False
    return ids, tgt, pad


@torch.no_grad()
def evaluate_nll(model: TransitionModel, items: list[dict], pad_id: int, max_len: int,
                 device: torch.device, amp_dtype, batch_tokens: int = 16384) -> dict:
    """Compute exact per-chain and pooled NLL, perplexity, and neural bits/nt & bits/atom."""
    model.eval()
    rows = []
    # Sort by length for compact padding
    order = sorted(range(len(items)), key=lambda i: len(items[i]["tokens"]))
    idx = 0
    while idx < len(order):
        batch_idx = []
        longest = 0
        while idx < len(order):
            L = min(max_len, len(items[order[idx]]["tokens"]))
            if batch_idx and max(longest, L) * (len(batch_idx) + 1) > batch_tokens:
                break
            batch_idx.append(order[idx])
            longest = max(longest, L)
            idx += 1
        ids, tgt, pad = pack_batch([items[i]["tokens"] for i in batch_idx], pad_id, max_len)
        ids, tgt, pad = ids.to(device), tgt.to(device), pad.to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            sums, counts = model.loss(ids, tgt, pad, reduction="none")
        for bi, orig_i in enumerate(batch_idx):
            it = items[orig_i]
            nll = float(sums[bi].item())
            cnt = int(counts[bi].item())
            neural_bits = nll / math.log(2.0)
            rows.append({
                "id": it["id"],
                "cluster": it["cluster"],
                "component": it["component"],
                "n_nt": it["n_nt"],
                "n_atoms": it["n_atoms"],
                "n_pred_tokens": cnt,
                "nll_sum": nll,
                "nll_per_tok": nll / max(cnt, 1),
                "ppl": math.exp(min(nll / max(cnt, 1), 20.0)),
                "neural_bits": neural_bits,
                "neural_bits_per_nt": neural_bits / max(it["n_nt"], 1),
                "neural_bits_per_atom": neural_bits / max(it["n_atoms"], 1),
                "raw_bits": it["raw_bits"],
                "raw_bits_per_nt": it["raw_bits"] / max(it["n_nt"], 1),
                "raw_bits_per_atom": it["raw_bits"] / max(it["n_atoms"], 1),
                "compression_ratio": it["raw_bits"] / max(neural_bits, 1e-6),
            })

    tot_nll = sum(r["nll_sum"] for r in rows)
    tot_tok = sum(r["n_pred_tokens"] for r in rows)
    tot_nt = sum(r["n_nt"] for r in rows)
    tot_at = sum(r["n_atoms"] for r in rows)
    tot_raw = sum(r["raw_bits"] for r in rows)
    tot_nbits = tot_nll / math.log(2.0)
    return {
        "n_chains": len(rows),
        "token_nll": tot_nll / max(tot_tok, 1),
        "token_ppl": math.exp(min(tot_nll / max(tot_tok, 1), 20.0)),
        "pooled_neural_bits_per_nt": tot_nbits / max(tot_nt, 1),
        "pooled_raw_bits_per_nt": tot_raw / max(tot_nt, 1),
        "pooled_neural_bits_per_atom": tot_nbits / max(tot_at, 1),
        "pooled_raw_bits_per_atom": tot_raw / max(tot_at, 1),
        "pooled_compression_ratio": tot_raw / max(tot_nbits, 1e-6),
        "median_neural_bits_per_nt": float(np.median([r["neural_bits_per_nt"] for r in rows])) if rows else 0.0,
        "median_raw_bits_per_nt": float(np.median([r["raw_bits_per_nt"] for r in rows])) if rows else 0.0,
        "rows": rows,
    }


def _top_p_sample(logits: torch.Tensor, temperature: float, top_p: float, generator: torch.Generator) -> torch.Tensor:
    """Nucleus (top-p) sampling on already-masked 2D logits `(B, V)`."""
    if temperature <= 0:
        return logits.argmax(dim=-1)
    scaled = logits / temperature
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        remove = cum - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        pick = torch.multinomial(sorted_probs.cpu(), 1, generator=generator).to(logits.device)
        return sorted_idx.gather(-1, pick).squeeze(-1)
    return torch.multinomial(probs.cpu(), 1, generator=generator).squeeze(-1).to(logits.device)


@torch.no_grad()
def sample_rna_batch(
    model: TransitionModel | None,
    codec: Codec,
    prefixes: list[list[int]],
    k: int,
    kt: int,
    min_nts: list[int],
    max_nts: list[int],
    mode: str,                 # "masked" | "unmasked" | "random_grammar"
    temperature: float = 0.85,
    top_p: float = 0.95,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    amp_dtype=torch.float32,
) -> list[dict]:
    """Batched KV-cached autoregressive sampling for unconditional or prefix-conditioned RNA generation."""
    vocab = codec.vocab
    V = len(vocab)
    B = len(prefixes)
    header = make_rna_prefix(vocab, k, kt)
    hdr_len = len(header)
    eos_id = vocab.id("eos")

    # Estimate safe token ceiling per sequence (~36 tokens/nt generously covers fenwick/chain k<=4)
    lens = [len(p) for p in prefixes]
    max_new = [max(32, int((max_nts[b] + 2) * 34) - (lens[b] - hdr_len)) for b in range(B)]
    max_steps = max(max_new)
    Lp = max(lens)
    total_len = Lp + max_steps
    if model is not None:
        model.eval()
        max_allowed = model.cfg.max_len * 2
        if total_len > max_allowed:
            max_steps = max(16, max_allowed - Lp)
            max_new = [min(m, max_steps) for m in max_new]
            total_len = Lp + max_steps

    rng_cpu = torch.Generator(device="cpu").manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    parsers = None
    if mode in ("masked", "random_grammar"):
        parsers = []
        for b in range(B):
            p = RNAGrammarParser(vocab, k, kt, min_nt=min_nts[b], max_nt=max_nts[b])
            if lens[b] > hdr_len:
                p.feed_prefix_body(prefixes[b][hdr_len:])
            parsers.append(p)

    # Prefill KV cache when model is used
    caches = None
    last = None
    pos = None
    if model is not None:
        ids = torch.zeros(B, Lp, dtype=torch.long, device=device)
        valid = torch.ones(B, total_len, dtype=torch.bool, device=device)
        for b, p in enumerate(prefixes):
            ids[b, : lens[b]] = torch.as_tensor(p, dtype=torch.long, device=device)
            valid[b, lens[b] : Lp] = False
        hd = model.cfg.d_model // model.cfg.n_heads
        caches = [StaticCache(B, model.cfg.n_heads, total_len, hd, valid, amp_dtype, device) for _ in model.blocks]
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            h = model.hidden(ids, caches, 0)
        last = h[torch.arange(B, device=device), torch.as_tensor(lens, device=device) - 1]
        pos = torch.as_tensor(lens, device=device)

    out_tokens = [list(p) for p in prefixes]
    live = np.ones(B, dtype=bool)
    done_flags = np.zeros(B, dtype=bool)

    for step in range(max_steps):
        live_idx = np.nonzero(live)[0]
        if len(live_idx) == 0:
            break

        if mode == "random_grammar":
            nxt_list = [0] * B
            for b in live_idx:
                if step >= max_new[b]:
                    live[b] = False
                    continue
                allowed = parsers[b].allowed_ids()
                tok = int(allowed[int(np_rng.integers(0, len(allowed)))])
                parsers[b].feed(tok)
                out_tokens[b].append(tok)
                nxt_list[b] = tok
                if parsers[b].done:
                    live[b] = False
                    done_flags[b] = True
            continue

        assert model is not None and last is not None and pos is not None
        logits = model.head(last).float()
        if mode == "masked":
            mask = np.zeros((B, V), dtype=bool)
            for b in live_idx:
                if step >= max_new[b]:
                    live[b] = False
                    continue
                allowed = parsers[b].allowed_ids()
                mask[b, allowed] = True
            if not live.any():
                break
            mask[~live, 0] = True
            logits = logits.masked_fill(~torch.as_tensor(mask, device=device), -math.inf)
        else:
            # Unmasked: forbid only <pad> token so model genuinely tests learned syntax!
            logits[:, vocab.id("pad")] = -math.inf
            for b in live_idx:
                if step >= max_new[b]:
                    live[b] = False

        if not live.any():
            break

        nxt = _top_p_sample(logits, temperature=temperature, top_p=top_p, generator=rng_cpu)
        nl = nxt.tolist()
        for b in np.nonzero(live)[0]:
            tok = int(nl[b])
            out_tokens[b].append(tok)
            if mode == "masked":
                parsers[b].feed(tok)
                if parsers[b].done:
                    live[b] = False
                    done_flags[b] = True
            else:
                if tok == eos_id:
                    live[b] = False
                    done_flags[b] = True

        if not live.any():
            break

        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            h = model.hidden(nxt.view(B, 1), caches, pos)
        last = h[:, 0]
        pos = pos + 1

    results = []
    for b in range(B):
        toks = out_tokens[b]
        parse_ok = False
        code = None
        err = None
        if done_flags[b]:
            try:
                code = vocab.parse(toks)
                parse_ok = True
            except Exception as e:
                err = f"parse:{type(e).__name__}"
        else:
            err = "not_terminated"
        results.append({
            "tokens": toks,
            "done": bool(done_flags[b]),
            "parse_ok": bool(parse_ok),
            "code": code,
            "error": err,
        })
    return results


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 20261210) -> tuple[float, list[float]]:
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return float("nan"), [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def audit_generated_set(
    samples: list[dict],
    codec: Codec,
    train_c4_bank: list[np.ndarray],
    real_rg_norms: list[float],
    max_novelty_refs: int = 120,
    n_workers: int | None = None,
) -> dict:
    """Audit an entire generated arm (full denominator) for validity, physics, diversity & novelty."""
    D = codec.dictionary
    n_total = len(samples)
    per_sample = []
    valid_c4: list[np.ndarray] = []

    rng = np.random.default_rng(12345)
    for idx, s in enumerate(samples):
        rec = {"sample_idx": idx, "parse_ok": s["parse_ok"], "decode_ok": False, "error": s.get("error")}
        if s["parse_ok"] and s["code"] is not None:
            try:
                dec = codec.decode(s["code"])
                if not np.isfinite(dec.coords).all():
                    raise ValueError("nonfinite")
                ev = evaluate_rna_structure(dec, D)
                c4 = ev.pop("c4_coords")
                rec.update(ev)
                rec["decode_ok"] = True
                rec["n_tokens"] = len(s["tokens"])
                valid_c4.append(c4)
                rec["_c4_idx"] = len(valid_c4) - 1
            except Exception as e:
                rec["error"] = f"decode:{type(e).__name__}"
        per_sample.append(rec)

    workers = n_workers if n_workers is not None else min(12, max(1, (os.cpu_count() or 1) // 2))
    mp_ctx = multiprocessing.get_context("spawn")
    n_dec = len(valid_c4)

    # Diversity: pairwise RNA TM-score across valid decoded samples (exact if <=45, else 800 random pairs)
    div_tms = []
    unique_flags = [True] * n_dec
    if n_dec >= 2:
        if n_dec <= 45:
            pairs = [(i, j) for i in range(n_dec) for j in range(i + 1, n_dec)]
        else:
            pair_set = set()
            for _ in range(800):
                i, j = sorted(rng.choice(n_dec, size=2, replace=False).tolist())
                pair_set.add((i, j))
            pairs = sorted(pair_set)
        if workers > 1 and len(pairs) >= 64:
            chunks = [pairs[k::workers] for k in range(workers) if pairs[k::workers]]
            with ProcessPoolExecutor(max_workers=len(chunks), mp_context=mp_ctx) as ex:
                for res_chunk in ex.map(worker_div_chunk, [(ch, valid_c4) for ch in chunks]):
                    for i, j, tm in res_chunk:
                        div_tms.append(tm)
                        if tm >= 0.80:
                            unique_flags[j] = False
        else:
            for i, j in pairs:
                tm = rna_unaligned_tm_score(valid_c4[i], valid_c4[j])
                div_tms.append(tm)
                if tm >= 0.80:
                    unique_flags[j] = False

    # Novelty: max RNA TM-score against length-compatible training chains
    nov_max_tms = []
    train_lens = np.array([len(x) for x in train_c4_bank], dtype=int)
    nov_jobs = []
    nov_rec_indices = []
    for ri, rec in enumerate(per_sample):
        if not rec["decode_ok"]:
            rec["max_train_tm"] = float("nan")
            rec["novel_lt07"] = False
            continue
        c4 = valid_c4[rec["_c4_idx"]]
        L = len(c4)
        cand = np.nonzero((train_lens >= max(10, int(0.75 * L))) & (train_lens <= int(1.34 * L) + 2))[0]
        if len(cand) > max_novelty_refs:
            cand = rng.choice(cand, size=max_novelty_refs, replace=False)
        nov_jobs.append((c4, [train_c4_bank[int(ci)] for ci in cand]))
        nov_rec_indices.append(ri)

    if nov_jobs:
        if workers > 1 and len(nov_jobs) >= 16:
            with ProcessPoolExecutor(max_workers=min(workers, len(nov_jobs)), mp_context=mp_ctx) as ex:
                best_tms = list(ex.map(worker_novelty_one, nov_jobs))
        else:
            best_tms = [worker_novelty_one(job) for job in nov_jobs]
        for ri, best_tm in zip(nov_rec_indices, best_tms):
            per_sample[ri]["max_train_tm"] = float(best_tm)
            per_sample[ri]["novel_lt07"] = bool(best_tm < 0.70)
            nov_max_tms.append(float(best_tm))

    for rec in per_sample:
        rec.pop("_c4_idx", None)

    decoded_recs = [r for r in per_sample if r["decode_ok"]]
    # Full-denominator rates (failed parse/decode counts as 0!)
    parse_rate, parse_ci = bootstrap_ci([1.0 if r["parse_ok"] else 0.0 for r in per_sample])
    decode_rate, decode_ci = bootstrap_ci([1.0 if r["decode_ok"] else 0.0 for r in per_sample])
    prop32_full, prop32_ci = bootstrap_ci(
        [1.0 if (r["decode_ok"] and r["intra_bond_rate"] >= 0.9999 and r["intra_angle_rate"] >= 0.9999) else 0.0 for r in per_sample]
    )
    clash_free_full, cf_ci = bootstrap_ci([1.0 if (r["decode_ok"] and r["clash_free"]) else 0.0 for r in per_sample])
    # Physically connected, low-clash, Prop-3.2 exact & novel composite (cannot be cheated by exploded random clouds!)
    def _is_phys_connected_novel(r: dict) -> bool:
        return bool(
            r["decode_ok"]
            and r["paired_canonical"]
            and r["intra_bond_rate"] >= 0.9999
            and r["intra_angle_rate"] >= 0.9999
            and r["c4_step_ok_rate"] >= 0.80
            and r["glycosidic_pass_rate"] >= 0.50
            and r["o3p_pass_rate"] >= 0.40
            and r["clash_per_100_atoms"] <= 1.0
            and r["novel_lt07"]
        )

    for r in per_sample:
        r["phys_valid_novel"] = _is_phys_connected_novel(r)
    phys_vn_rate, phys_vn_ci = bootstrap_ci([1.0 if r["phys_valid_novel"] else 0.0 for r in per_sample])
    valid_cf_novel, vcn_ci = bootstrap_ci(
        [1.0 if (r["decode_ok"] and r["paired_canonical"] and r["intra_bond_rate"] >= 0.9999 and r["clash_free"] and r["novel_lt07"]) else 0.0 for r in per_sample]
    )

    # Conditional-on-decoded physical/geometric distributions
    gly_m, gly_ci = bootstrap_ci([r["glycosidic_pass_rate"] for r in decoded_recs])
    o3p_m, o3p_ci = bootstrap_ci([r["o3p_pass_rate"] for r in decoded_recs])
    c4_m, c4_ci = bootstrap_ci([r["c4_step_ok_rate"] for r in decoded_recs])
    stk_m, stk_ci = bootstrap_ci([r["base_stack_frac"] for r in decoded_recs])
    cnt_m, cnt_ci = bootstrap_ci([r["nonlocal_contacts_per_nt"] for r in decoded_recs])
    clash100_m, clash100_ci = bootstrap_ci([r["clash_per_100_atoms"] for r in decoded_recs])
    nov_m, nov_ci = bootstrap_ci(nov_max_tms)
    div_m, div_ci = bootstrap_ci(div_tms)

    gen_rg = [r["rg_norm"] for r in decoded_recs if np.isfinite(r["rg_norm"])]
    rg_w1 = float(wasserstein_distance(gen_rg, real_rg_norms)) if (gen_rg and real_rg_norms) else float("nan")
    med_nt = float(np.median([r["n_nt"] for r in decoded_recs])) if decoded_recs else float("nan")

    return {
        "n_planned": n_total,
        "n_parsed": sum(1 for r in per_sample if r["parse_ok"]),
        "n_decoded": len(decoded_recs),
        "median_n_nt": med_nt,
        "parse_rate": parse_rate,
        "parse_ci95": parse_ci,
        "decode_rate": decode_rate,
        "decode_ci95": decode_ci,
        "prop32_valid_full_rate": prop32_full,
        "prop32_valid_ci95": prop32_ci,
        "clash_free_full_rate": clash_free_full,
        "clash_free_ci95": cf_ci,
        "phys_valid_novel_rate": phys_vn_rate,
        "phys_valid_novel_ci95": phys_vn_ci,
        "valid_clashfree_novel_rate": valid_cf_novel,
        "valid_clashfree_novel_ci95": vcn_ci,
        "glycosidic_pass_mean": gly_m,
        "glycosidic_pass_ci95": gly_ci,
        "o3p_pass_mean": o3p_m,
        "o3p_pass_ci95": o3p_ci,
        "o3p_med_err_A": float(np.nanmedian([r["o3p_med_err_A"] for r in decoded_recs])) if decoded_recs else float("nan"),
        "c4_step_ok_mean": c4_m,
        "c4_step_ok_ci95": c4_ci,
        "clash_per_100_mean": clash100_m,
        "clash_per_100_ci95": clash100_ci,
        "base_stack_mean": stk_m,
        "base_stack_ci95": stk_ci,
        "nonlocal_contacts_mean": cnt_m,
        "nonlocal_contacts_ci95": cnt_ci,
        "rg_norm_median": float(np.median(gen_rg)) if gen_rg else float("nan"),
        "rg_norm_w1_vs_real": rg_w1,
        "diversity_pair_tm_mean": div_m,
        "diversity_pair_tm_ci95": div_ci,
        "unique_frac_lt08": float(np.mean(unique_flags)) if unique_flags else 0.0,
        "novelty_max_train_tm_mean": nov_m,
        "novelty_max_train_tm_ci95": nov_ci,
        "novel_frac_lt07": float(np.mean([t < 0.70 for t in nov_max_tms])) if nov_max_tms else 0.0,
        "per_sample": per_sample,
    }


def evaluate_prefix_completion(
    model: TransitionModel,
    codec: Codec,
    test_items: list[dict],
    k: int,
    kt: int,
    n_targets: int,
    k_samples: int,
    temperature: float,
    top_p: float,
    device: torch.device,
    amp_dtype,
) -> dict:
    """Conditional 3D RNA continuation: given first 60% of a held-out test RNA, complete the final 40%."""
    D = codec.dictionary
    vocab = codec.vocab
    # Select deterministic length-eligible test chains (32 <= n_nt <= 96)
    eligible = [it for it in test_items if 32 <= it["n_nt"] <= 96]
    eligible.sort(key=lambda x: hashlib.sha256(x["id"].encode()).hexdigest())
    targets = eligible[:n_targets]

    arms_out = {}
    for mode in ("masked", "unmasked", "random_grammar"):
        per_target = []
        for ti, it in enumerate(targets):
            toks = it["tokens"].tolist()
            spans = nucleotide_token_spans(toks, vocab)
            n_nt = len(spans)
            split_nt = max(12, int(round(0.60 * n_nt)))
            prefix = toks[: spans[split_nt][0]]
            true_c4 = it["c4_coords"]

            # Sample k_samples continuations in one batch
            batch_res = sample_rna_batch(
                model=None if mode == "random_grammar" else model,
                codec=codec,
                prefixes=[prefix] * k_samples,
                k=k,
                kt=kt,
                min_nts=[n_nt] * k_samples,
                max_nts=[n_nt] * k_samples,
                mode=mode,
                temperature=temperature,
                top_p=top_p,
                seed=10000 + ti * 31,
                device=device,
                amp_dtype=amp_dtype,
            )

            cand_metrics = []
            for s in batch_res:
                if not s["parse_ok"] or s["code"] is None:
                    cand_metrics.append({"ok": False})
                    continue
                try:
                    dec = codec.decode(s["code"])
                    ev = evaluate_rna_structure(dec, D)
                    c4 = ev.pop("c4_coords")
                    nts = extract_rna_nucleotides(dec, D)
                    # Junction O3'-P error right at the prefix/suffix stitch boundary
                    j_err = float("nan")
                    if split_nt < len(nts) and "O3'" in nts[split_nt - 1]["sp_atoms"] and "P" in nts[split_nt]["sp_atoms"]:
                        j_err = abs(float(np.linalg.norm(nts[split_nt - 1]["sp_atoms"]["O3'"] - nts[split_nt]["sp_atoms"]["P"])) - IDEAL_O3P_A)
                    full_tm = rna_fixed_tm_score(c4, true_c4, ref_len=len(true_c4)) if len(c4) >= 3 else 0.0
                    # Suffix-only local RMSD, suffix-only TM-score, AND prefix-anchored suffix RMSD (zero free credit from prefix!)
                    suf_n = min(len(c4) - split_nt, len(true_c4) - split_nt)
                    suf_rmsd = rmsd(c4[split_nt : split_nt + suf_n], true_c4[split_nt : split_nt + suf_n], superpose=True) if suf_n >= 3 else float("nan")
                    suf_tm = rna_fixed_tm_score(c4[split_nt : split_nt + suf_n], true_c4[split_nt : split_nt + suf_n], ref_len=max(1, len(true_c4) - split_nt)) if suf_n >= 3 else 0.0
                    anch_rmsd = float("nan")
                    if suf_n >= 3 and len(c4) >= split_nt and len(true_c4) >= split_nt:
                        try:
                            F_pref = kabsch(c4[:split_nt], true_c4[:split_nt])
                            c4_anch = F_pref.apply(c4[split_nt : split_nt + suf_n])
                            anch_rmsd = float(np.sqrt(np.mean(np.sum((c4_anch - true_c4[split_nt : split_nt + suf_n]) ** 2, axis=1))))
                        except Exception:
                            anch_rmsd = float("nan")
                    cand_metrics.append({
                        "ok": True,
                        "prop32": ev["intra_bond_rate"] >= 0.9999 and ev["intra_angle_rate"] >= 0.9999,
                        "clash_free": ev["clash_free"],
                        "o3p_pass": ev["o3p_pass_rate"],
                        "junction_err_A": j_err,
                        "junction_ok": bool(np.isfinite(j_err) and j_err <= 0.25),
                        "full_tm": float(full_tm),
                        "suffix_tm": float(suf_tm),
                        "suffix_c4_rmsd_A": float(suf_rmsd),
                        "anchored_suffix_c4_rmsd_A": float(anch_rmsd),
                    })
                except Exception:
                    cand_metrics.append({"ok": False})

            ok_cands = [c for c in cand_metrics if c["ok"]]
            best_tm = max((c["full_tm"] for c in ok_cands), default=0.0)
            best_stm = max((c["suffix_tm"] for c in ok_cands), default=0.0)
            best_suf = min((c["suffix_c4_rmsd_A"] for c in ok_cands if np.isfinite(c["suffix_c4_rmsd_A"])), default=float("nan"))
            best_anch = min((c["anchored_suffix_c4_rmsd_A"] for c in ok_cands if np.isfinite(c["anchored_suffix_c4_rmsd_A"])), default=float("nan"))
            per_target.append({
                "id": it["id"],
                "cluster": it["cluster"],
                "n_nt": n_nt,
                "split_nt": split_nt,
                "decode_frac": len(ok_cands) / k_samples,
                "prop32_frac": sum(1 for c in ok_cands if c["prop32"]) / k_samples,
                "clash_free_frac": sum(1 for c in ok_cands if c["clash_free"]) / k_samples,
                "junction_ok_frac": sum(1 for c in ok_cands if c["junction_ok"]) / k_samples,
                "mean_full_tm": float(np.mean([c["full_tm"] for c in ok_cands])) if ok_cands else 0.0,
                "best_of_k_full_tm": float(best_tm),
                "best_of_k_suffix_tm": float(best_stm),
                "best_of_k_suffix_c4_rmsd_A": float(best_suf),
                "best_of_k_anchored_suffix_c4_rmsd_A": float(best_anch),
            })

        dec_m, dec_ci = bootstrap_ci([r["decode_frac"] for r in per_target])
        p32_m, p32_ci = bootstrap_ci([r["prop32_frac"] for r in per_target])
        cf_m, cf_ci = bootstrap_ci([r["clash_free_frac"] for r in per_target])
        j_m, j_ci = bootstrap_ci([r["junction_ok_frac"] for r in per_target])
        tm_m, tm_ci = bootstrap_ci([r["best_of_k_full_tm"] for r in per_target])
        stm_m, stm_ci = bootstrap_ci([r["best_of_k_suffix_tm"] for r in per_target])
        s_m, s_ci = bootstrap_ci([r["best_of_k_suffix_c4_rmsd_A"] for r in per_target])
        a_m, a_ci = bootstrap_ci([r["best_of_k_anchored_suffix_c4_rmsd_A"] for r in per_target])
        arms_out[mode] = {
            "n_targets": len(per_target),
            "k_samples": k_samples,
            "decode_rate": dec_m,
            "decode_ci95": dec_ci,
            "prop32_rate": p32_m,
            "prop32_ci95": p32_ci,
            "clash_free_rate": cf_m,
            "clash_free_ci95": cf_ci,
            "junction_ok_rate": j_m,
            "junction_ok_ci95": j_ci,
            "best_of_k_full_tm_mean": tm_m,
            "best_of_k_full_tm_ci95": tm_ci,
            "best_of_k_suffix_tm_mean": stm_m,
            "best_of_k_suffix_tm_ci95": stm_ci,
            "best_of_k_suffix_c4_rmsd_mean": s_m,
            "best_of_k_suffix_c4_rmsd_ci95": s_ci,
            "best_of_k_anchored_suffix_c4_rmsd_mean": a_m,
            "best_of_k_anchored_suffix_c4_rmsd_ci95": a_ci,
            "per_target": per_target,
        }
    return arms_out


def train_and_evaluate(args):
    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    ds = load_dataset(Path(args.data))
    meta = ds["meta"]
    tree, k, kt = meta["tree"], int(meta["k"]), int(meta["kt"])
    dictionary = TileDictionary.load(args.dictionary)
    codec = Codec(dictionary, CodecConfig(tree=tree, torsion_levels=kt))
    vocab = codec.vocab
    pad_id = vocab.id("pad")

    train_items = [x for x in ds["items"] if x["split"] == 0]
    val_items = [x for x in ds["items"] if x["split"] == 1]
    test_items = [x for x in ds["items"] if x["split"] == 2]
    print(f"[{tree}] Loaded train={len(train_items)} val={len(val_items)} test={len(test_items)} vocab={len(vocab)} device={device} dtype={amp_dtype}")

    cfg = ModelConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
        max_len=args.max_len,
        checkpoint_activations=args.grad_ckpt,
    )
    model = TransitionModel(len(vocab), cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} (L={cfg.n_layers}, D={cfg.d_model}, H={cfg.n_heads})")

    ckpt_path = out_dir / "best.pt"
    history = []

    if not args.eval_only:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
        w = np.array([x["weight"] for x in train_items], dtype=np.float64)
        w = w / w.sum()
        rng = np.random.default_rng(args.seed)

        best_val_nll = float("inf")
        best_step = 0
        no_improve = 0
        running_loss = 0.0
        running_n = 0

        for step in range(1, args.steps + 1):
            model.train()
            # Warmup + cosine LR decay
            if step <= args.warmup:
                lr = args.lr * step / max(args.warmup, 1)
            else:
                prog = (step - args.warmup) / max(args.steps - args.warmup, 1)
                lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(args.grad_accum):
                # Pack length-matched batch up to args.batch_tokens
                pool_idx = rng.choice(len(train_items), size=min(48, len(train_items)), replace=True, p=w)
                pool_idx = sorted(pool_idx.tolist(), key=lambda i: len(train_items[i]["tokens"]))
                chosen = []
                longest = 0
                start_i = int(rng.integers(0, max(1, len(pool_idx) - 8)))
                for i in pool_idx[start_i:]:
                    L = min(cfg.max_len, len(train_items[i]["tokens"]))
                    if chosen and max(longest, L) * (len(chosen) + 1) > args.batch_tokens:
                        break
                    chosen.append(i)
                    longest = max(longest, L)
                if not chosen:
                    chosen = [pool_idx[0]]
                ids, tgt, pad = pack_batch([train_items[i]["tokens"] for i in chosen], pad_id, cfg.max_len)
                ids, tgt, pad = ids.to(device), tgt.to(device), pad.to(device)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
                    loss = model.loss(ids, tgt, pad, reduction="token") / args.grad_accum
                loss.backward()
                step_loss += float(loss.item())

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running_loss += step_loss
            running_n += 1

            if step == 1 or step % args.eval_every == 0 or step == args.steps:
                val_res = evaluate_nll(model, val_items, pad_id, cfg.max_len, device, amp_dtype, batch_tokens=args.batch_tokens * 2)
                tr_loss = running_loss / max(running_n, 1)
                running_loss, running_n = 0.0, 0
                rec = {
                    "step": step,
                    "elapsed_s": round(time.time() - t0, 1),
                    "lr": lr,
                    "train_nll": tr_loss,
                    "val_nll": val_res["token_nll"],
                    "val_ppl": val_res["token_ppl"],
                    "val_bits_per_nt": val_res["pooled_neural_bits_per_nt"],
                }
                history.append(rec)
                print(
                    f"step {step:5d}/{args.steps} | t={rec['elapsed_s']:6.1f}s | lr={lr:.2e} | "
                    f"tr_nll={tr_loss:.4f} | val_nll={rec['val_nll']:.4f} (ppl={rec['val_ppl']:.3f}, {rec['val_bits_per_nt']:.1f} b/nt)",
                    flush=True,
                )
                if val_res["token_nll"] < best_val_nll:
                    best_val_nll = val_res["token_nll"]
                    best_step = step
                    no_improve = 0
                    torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(), "meta": meta, "step": step, "val_nll": best_val_nll}, ckpt_path)
                else:
                    no_improve += 1
                    if args.patience > 0 and step >= max(1500, args.warmup * 3) and no_improve >= args.patience:
                        print(f"Early stopping at step {step}: no val_nll improvement for {no_improve} evals (best={best_val_nll:.4f} @ step {best_step})", flush=True)
                        break
    else:
        best_step = -1

    # Load best validation checkpoint before touching sealed test set!
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    best_step = int(state["step"])
    print(f"Loaded best val checkpoint from step {best_step} (val_nll={state['val_nll']:.4f}). Running sealed test & sampling...", flush=True)

    # 1. Sealed held-out test NLL & neural compression rate
    test_nll = evaluate_nll(model, test_items, pad_id, cfg.max_len, device, amp_dtype, batch_tokens=args.batch_tokens * 2)
    print(
        f"TEST NLL={test_nll['token_nll']:.4f} | PPL={test_nll['token_ppl']:.3f} | "
        f"Neural={test_nll['pooled_neural_bits_per_nt']:.2f} vs Raw={test_nll['pooled_raw_bits_per_nt']:.2f} bit/nt "
        f"({test_nll['pooled_compression_ratio']:.2f}x compression)",
        flush=True,
    )

    # 2. Real held-out RNA3DB reference (24..96 nt matched window)
    real_ref_items = [it for it in test_items if 24 <= it["n_nt"] <= 96]
    real_samples = []
    for it in real_ref_items:
        code = vocab.parse(it["tokens"].tolist())
        real_samples.append({"tokens": it["tokens"].tolist(), "done": True, "parse_ok": True, "code": code, "error": None})

    t_audit0 = time.time()
    train_c4_bank = [it["c4_coords"] for it in train_items]
    real_audit = audit_generated_set(real_samples, codec, train_c4_bank, real_rg_norms=[], max_novelty_refs=80)
    real_rg_norms = [r["rg_norm"] for r in real_audit["per_sample"] if r["decode_ok"] and np.isfinite(r["rg_norm"])]
    real_audit["rg_norm_w1_vs_real"] = 0.0
    print(f"[TIMING] real_ref_audit ({len(real_samples)} chains): {time.time() - t_audit0:.1f}s | phys_valid_novel={real_audit['phys_valid_novel_rate']*100:.1f}%", flush=True)

    # Target lengths for unconditional sampling: sample from real held-out 24..96 nt empirical length distribution
    len_rng = np.random.default_rng(args.seed + 777)
    real_lens = [it["n_nt"] for it in real_ref_items] or [40, 56, 64]
    gen_n = args.n_samples
    header = make_rna_prefix(vocab, k, kt)

    arms_gen = {}
    for arm_name, mode, temp, tp in [
        ("grammar_masked", "masked", args.temperature, args.top_p),
        ("unmasked", "unmasked", args.temperature, args.top_p),
        ("random_grammar", "random_grammar", 1.0, 1.0),
    ]:
        sampled = []
        bs = args.sample_batch
        for off in range(0, gen_n, bs):
            cur_b = min(bs, gen_n - off)
            # For unconditional masked/unmasked allow [24, 96] freely; for random_grammar match exact empirical target length
            if mode == "random_grammar":
                tgt_ls = [int(len_rng.choice(real_lens)) for _ in range(cur_b)]
                min_ls, max_ls = tgt_ls, tgt_ls
            else:
                min_ls = [24] * cur_b
                max_ls = [96] * cur_b
            batch_s = sample_rna_batch(
                model=None if mode == "random_grammar" else model,
                codec=codec,
                prefixes=[header] * cur_b,
                k=k,
                kt=kt,
                min_nts=min_ls,
                max_nts=max_ls,
                mode=mode,
                temperature=temp,
                top_p=tp,
                seed=args.seed + 1000 + off,
                device=device,
                amp_dtype=amp_dtype,
            )
            sampled.extend(batch_s)
        t_arm0 = time.time()
        audit = audit_generated_set(sampled, codec, train_c4_bank, real_rg_norms=real_rg_norms)
        arms_gen[arm_name] = audit
        print(
            f"[GEN {arm_name:15s}] ({time.time() - t_arm0:4.1f}s audit) decode={audit['decode_rate']*100:5.1f}% | med_nt={audit['median_n_nt']:4.1f} | "
            f"prop32={audit['prop32_valid_full_rate']*100:5.1f}% | gly={audit['glycosidic_pass_mean']*100:5.1f}% | "
            f"o3p={audit['o3p_pass_mean']*100:5.1f}% | clash/100={audit['clash_per_100_mean']:5.2f} | "
            f"physVN={audit['phys_valid_novel_rate']*100:5.1f}% | stack={audit['base_stack_mean']*100:5.1f}% | "
            f"contacts={audit['nonlocal_contacts_mean']:.2f}/nt | div_tm={audit['diversity_pair_tm_mean']:.3f} | "
            f"nov_tm={audit['novelty_max_train_tm_mean']:.3f} (novel={audit['novel_frac_lt07']*100:5.1f}%)",
            flush=True,
        )

    arms_gen["real_test_reference"] = real_audit

    # 3. Conditional 3D suffix completion on held-out RNA3DB test chains
    cond_res = evaluate_prefix_completion(
        model=model,
        codec=codec,
        test_items=test_items,
        k=k,
        kt=kt,
        n_targets=args.n_cond_targets,
        k_samples=args.cond_k,
        temperature=args.temperature,
        top_p=args.top_p,
        device=device,
        amp_dtype=amp_dtype,
    )
    for cm, cr in cond_res.items():
        print(
            f"[COND {cm:15s}] n={cr['n_targets']} | decode={cr['decode_rate']*100:5.1f}% | "
            f"prop32={cr['prop32_rate']*100:5.1f}% | clash_free={cr['clash_free_rate']*100:5.1f}% | "
            f"junc_ok={cr['junction_ok_rate']*100:5.1f}% | full_TM={cr['best_of_k_full_tm_mean']:.3f} | "
            f"suf_TM={cr['best_of_k_suffix_tm_mean']:.3f} | suf_RMSD={cr['best_of_k_suffix_c4_rmsd_mean']:.2f}A | "
            f"anch_RMSD={cr['best_of_k_anchored_suffix_c4_rmsd_mean']:.2f}A",
            flush=True,
        )

    # Save per-sample CSVs (for direct Excel archive import!) & clean summary JSON + Markdown
    per_sample_csv = out_dir / "unconditional_per_sample.csv"
    csv_cols = [
        "arm", "sample_idx", "parse_ok", "decode_ok", "error", "n_nt", "n_atoms", "n_tokens",
        "paired_canonical", "intra_bond_rate", "intra_angle_rate", "glycosidic_pass_rate",
        "glycosidic_med_err_A", "o3p_pass_rate", "o3p_med_err_A", "n_clashes", "clash_free",
        "clash_per_100_atoms", "c4_step_ok_rate", "c4_step_med_A", "rg_A", "rg_norm",
        "base_stack_frac", "nonlocal_contacts_per_nt", "max_train_tm", "novel_lt07", "phys_valid_novel", "sequence",
    ]
    with per_sample_csv.open("w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w_csv.writeheader()
        for arm_name, audit in arms_gen.items():
            for row in audit["per_sample"]:
                r_out = dict(row)
                r_out["arm"] = arm_name
                w_csv.writerow(r_out)

    # Strip bulky per_sample from top-level summary.json (keep clean per_sample in CSV + test_nll_rows.csv)
    test_nll_csv = out_dir / "test_nll_per_chain.csv"
    if test_nll["rows"]:
        with test_nll_csv.open("w", newline="", encoding="utf-8") as f:
            w_csv = csv.DictWriter(f, fieldnames=list(test_nll["rows"][0].keys()))
            w_csv.writeheader()
            w_csv.writerows(test_nll["rows"])

    cond_csv = out_dir / "conditional_per_target.csv"
    cond_rows = []
    for mode, cr in cond_res.items():
        for r in cr["per_target"]:
            cond_rows.append({"arm": mode, **r})
    if cond_rows:
        with cond_csv.open("w", newline="", encoding="utf-8") as f:
            w_csv = csv.DictWriter(f, fieldnames=list(cond_rows[0].keys()))
            w_csv.writeheader()
            w_csv.writerows(cond_rows)

    summary = {
        "tree": tree,
        "k": k,
        "kt": kt,
        "n_params": n_params,
        "model_cfg": cfg.to_dict(),
        "train_counts": {"train": len(train_items), "val": len(val_items), "test": len(test_items)},
        "best_step": best_step,
        "elapsed_s": round(time.time() - t0, 1),
        "history": history,
        "test_compression": {kk: vv for kk, vv in test_nll.items() if kk != "rows"},
        "unconditional": {
            arm: {kk: vv for kk, vv in audit.items() if kk != "per_sample"}
            for arm, audit in arms_gen.items()
        },
        "conditional_completion": {
            mode: {kk: vv for kk, vv in cr.items() if kk != "per_target"}
            for mode, cr in cond_res.items()
        },
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    # Write concise human-readable markdown report
    md_lines = [
        f"# BAToken-RNA-AR ({tree}, k={k}, kt={kt}) final results",
        "",
        f"- Model parameters: {n_params:,} (L={cfg.n_layers}, D={cfg.d_model}, H={cfg.n_heads}), best validation step: `{best_step}`, elapsed `{summary['elapsed_s']}s`",
        f"- Data split (zero test-component leakage): train `{len(train_items)}` / val `{len(val_items)}` / test `{len(test_items)}`",
        f"- **Neural entropy coding on the frozen test set**: Token PPL `{test_nll['token_ppl']:.3f}`, neural rate **{test_nll['pooled_neural_bits_per_nt']:.2f} bit/nt** (`{test_nll['pooled_neural_bits_per_atom']:.2f} bit/heavy atom`) vs raw grammar rate `{test_nll['pooled_raw_bits_per_nt']:.2f} bit/nt` (**{test_nll['pooled_compression_ratio']:.2f}× compression**)",
        "",
        "## 1. Unconditional all-atom RNA generation (full denominator)",
        "| Arm | n | Median length nt | Decodable % | Prop 3.2 % | Glycosidic % | O3'-P % | Clashes/100at ↓ | Stacking % | Long-range contacts/nt | Rg W1 ↓ | Diversity TM ↓ | Novelty maxTM ↓ (novel<0.7) | Connected+low-clash+novel % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name in ("grammar_masked", "unmasked", "random_grammar", "real_test_reference"):
        a = summary["unconditional"][arm_name]
        md_lines.append(
            f"| {arm_name} | {a['n_planned']} | {a['median_n_nt']:.1f} | {a['decode_rate']*100:.1f} | {a['prop32_valid_full_rate']*100:.1f} | "
            f"{a['glycosidic_pass_mean']*100:.1f} | {a['o3p_pass_mean']*100:.1f} | {a['clash_per_100_mean']:.2f} | "
            f"{a['base_stack_mean']*100:.1f} | {a['nonlocal_contacts_mean']:.2f} | {a['rg_norm_w1_vs_real']:.3f} | "
            f"{a['diversity_pair_tm_mean']:.3f} | {a['novelty_max_train_tm_mean']:.3f} ({a['novel_frac_lt07']*100:.1f}%) | "
            f"{a['phys_valid_novel_rate']*100:.1f} |"
        )
    md_lines += [
        "",
        "## 2. Conditional 3D suffix completion on the frozen test set (60% prefix -> 40% suffix)",
        "| Arm | Targets | k | Decodable % | Prop 3.2 % | Clash-free % | Junction O3'-P % | Full-chain TM ↑ | Suffix TM ↑ | Suffix RMSD Å ↓ | Prefix-anchored suffix RMSD Å ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in ("masked", "unmasked", "random_grammar"):
        c = summary["conditional_completion"][mode]
        md_lines.append(
            f"| {mode} | {c['n_targets']} | {c['k_samples']} | {c['decode_rate']*100:.1f} | {c['prop32_rate']*100:.1f} | "
            f"{c['clash_free_rate']*100:.1f} | {c['junction_ok_rate']*100:.1f} | {c['best_of_k_full_tm_mean']:.3f} | "
            f"{c['best_of_k_suffix_tm_mean']:.3f} | {c['best_of_k_suffix_c4_rmsd_mean']:.2f} | "
            f"{c['best_of_k_anchored_suffix_c4_rmsd_mean']:.2f} |"
        )
    md_path = out_dir / "results.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Write SHA-256 completion receipt
    sha_lines = []
    for p in (summary_path, md_path, per_sample_csv, test_nll_csv, cond_csv):
        if p.exists():
            sha_lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
    (out_dir / "completed.sha256").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"All outputs written cleanly to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dictionary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--n-samples", type=int, default=200)
    ap.add_argument("--sample-batch", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--n-cond-targets", type=int, default=50)
    ap.add_argument("--cond-k", type=int, default=5)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    train_and_evaluate(args)
