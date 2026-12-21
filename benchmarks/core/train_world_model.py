"""Train the BAToken world model p(s' | s, a) on transition shards.

Single GPU:   python scripts/train_world_model.py --data work_full/wm_data --out runs/main
Multi GPU:    torchrun --nproc_per_node 8 scripts/train_world_model.py --data ... --out runs/main
Held out:     ... --exclude-actions bind_partner --out runs/heldout_bind_partner
Resume:       rerun the same command; the latest checkpoint in --out is picked up.

Examples are drawn with batoken.world.dataset.sampling_weights (action mixture, family
down-weighting, crystal-noise quality) and packed into length-bucketed batches of at most
--max-batch-tokens padded tokens per GPU. The loss is the next-token NLL on the target (the edit of s,
or s' for full-target data), averaged within each example, plus --aux-state-weight times the NLL on
the tokens of s. Validation reports per action and per subset (strict / hub_context / ligand_seen)
the NLL per s' token and the next-token accuracy; held-out actions are evaluated like the others,
which is the "actions are held out by type" test of §4.3.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from batoken.world.dataset import WeightConfig, read_shards, sampling_weights  # noqa: E402
from batoken.world.model import ModelConfig, TransitionModel, collate  # noqa: E402


# --------------------------------------------------------------------- data
def load_split(directory: str, split: str, exclude: set[str] = frozenset(), drop_keys: set[str] = frozenset()):
    """Tokens, target starts, metas and per-token owners (None for data built without them)."""
    toks, starts, metas, owners = [], [], [], []
    for t, s, m, o in read_shards(directory, split, owners=True):
        if m["action"] in exclude or m["key"] in drop_keys:
            continue
        toks.append(np.asarray(t, dtype=np.int32))
        starts.append(s)
        metas.append(m)
        owners.append(o)
    return toks, starts, metas, owners


def make_batches(lengths: np.ndarray, order: np.ndarray, max_tokens: int, rng: np.random.Generator,
                 bucket: int = 2048) -> list[list[int]]:
    """Pack examples (in ``order``) into batches of at most max_tokens padded tokens.

    Examples are sorted by length inside windows of ``bucket`` so padding stays small, and the
    batches are shuffled. An example longer than max_tokens forms a batch on its own.
    """
    batches = []
    for s in range(0, len(order), bucket):
        win = sorted(order[s:s + bucket], key=lambda i: lengths[i])
        cur, longest = [], 0
        for i in win:
            L = int(lengths[i])
            if cur and max(longest, L) * (len(cur) + 1) > max_tokens:
                batches.append(cur)
                cur, longest = [], 0
            cur.append(int(i))
            longest = max(longest, L)
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


# --------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, toks, starts, metas, pad_id, device, max_tokens, amp_dtype, rank, world, owners=None):
    """Per (action, subset) NLL per s' token and next-token accuracy, reduced over ranks."""
    model.eval()
    core = model.module if isinstance(model, DDP) else model
    lengths = np.array([len(t) for t in toks])
    idx = np.arange(len(toks))[rank::world]
    acc = defaultdict(lambda: torch.zeros(3, device=device, dtype=torch.float64))   # nll_sum, correct, count
    for batch in make_batches(lengths, idx, max_tokens, np.random.default_rng(0)):
        cb = collate([(toks[i], starts[i], owners[i] if owners else None) for i in batch], pad_id)
        ids, tgt, pad = cb[0].to(device), cb[1].to(device), cb[2].to(device)
        own = cb[3].to(device) if len(cb) > 3 else None
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            h = core.hidden(ids[:, :-1], owner=None if own is None else own[:, :-1])
        y, m = ids[:, 1:], tgt[:, 1:] & ~pad[:, 1:]
        b_idx, t_idx = m.nonzero(as_tuple=True)
        for s in range(0, len(b_idx), 4096):
            bi, ti = b_idx[s:s + 4096], t_idx[s:s + 4096]
            logits = core.head(h[bi, ti]).float()
            nll = torch.nn.functional.cross_entropy(logits, y[bi, ti], reduction="none")
            hit = (logits.argmax(-1) == y[bi, ti]).float()
            for b in bi.unique().tolist():
                sel = bi == b
                key = (metas[batch[b]]["action"], metas[batch[b]].get("subset", ""))
                acc[key] += torch.stack([nll[sel].sum().double(), hit[sel].sum().double(),
                                         sel.sum().double()])
    keys = sorted({(m["action"], m.get("subset", "")) for m in metas})
    table = torch.stack([acc[k] for k in keys]) if keys else torch.zeros(0, 3, device=device)
    if world > 1:
        dist.all_reduce(table)
    out = {}
    for k, (nll, hit, n) in zip(keys, table.tolist()):
        out[f"{k[0]}/{k[1]}"] = {"nll": nll / max(n, 1), "acc": hit / max(n, 1), "tokens": int(n)}
    tot = table.sum(0).tolist() if keys else [0, 0, 0]
    out["all"] = {"nll": tot[0] / max(tot[2], 1), "acc": tot[1] / max(tot[2], 1), "tokens": int(tot[2])}
    model.train()
    return out


# -------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="transition shard directory (has summary.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-actions", nargs="*", default=[], help="held-out action types (not trained on)")
    ap.add_argument("--exclude-keys", default="", help="file of example keys to drop (exclude_keys.txt)")
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--checkpoint-activations", action="store_true")
    ap.add_argument("--epochs", type=float, default=20)
    ap.add_argument("--max-batch-tokens", type=int, default=32768, help="padded tokens per GPU per micro-batch")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=float, default=0.02, help="fraction of steps")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--aux-state-weight", type=float, default=0.1,
                    help="weight of the language-model loss on the tokens of s (0 = target loss only)")
    ap.add_argument("--action-temperature", type=float, default=0.5)
    ap.add_argument("--no-quality-weight", action="store_true")
    ap.add_argument("--eval-every", type=int, default=200, help="optimizer steps")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (0 = by epochs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--cpu", action="store_true", help="ignore GPUs (debugging the DDP path on CPU)")
    args = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device(f"cuda:{local}" if use_cuda else "cpu")
    if world > 1:
        dist.init_process_group("nccl" if use_cuda and dist.is_nccl_available() else "gloo")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    amp = torch.bfloat16 if args.precision == "bf16" and device.type == "cuda" else None
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    log = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)

    info = json.loads((Path(args.data) / "summary.json").read_text(encoding="utf-8"))
    vocab, pad_id = info["vocab_size"], 0                       # <pad> is token 0 (tokens.SPECIALS)
    exclude = set(args.exclude_actions)
    drop = set(Path(args.exclude_keys).read_text(encoding="utf-8").split()) if args.exclude_keys else set()
    tr_t, tr_s, tr_m, tr_o = load_split(args.data, "train", exclude, drop)
    SEP = 3                                                      # <sep> (tokens.SPECIALS)
    tr_sep = [int(np.argmax(t == SEP)) for t in tr_t]            # end of s in each sequence
    va_t, va_s, va_m, va_o = load_split(args.data, "val", drop_keys=drop)
    use_owner = bool(info.get("owners")) and all(o is not None for o in tr_o)
    if info.get("owners") and not use_owner:
        raise SystemExit("summary.json says the data has token owners but some shards lack them")
    if not tr_t:
        raise SystemExit("no training examples")
    wcfg = WeightConfig(action_temperature=args.action_temperature)
    if args.no_quality_weight:
        wcfg.mid = wcfg.low = 1.0
    p = sampling_weights(tr_m, wcfg)
    lengths = np.array([len(t) for t in tr_t])
    tokens_per_step = args.max_batch_tokens * args.grad_accum * world
    steps_per_epoch = max(1, int(lengths.sum() / tokens_per_step))
    total = args.max_steps or max(1, int(args.epochs * steps_per_epoch))
    log(f"train {len(tr_t)} examples ({lengths.sum():,} tokens), val {len(va_t)}; excluded {sorted(exclude)}, "
        f"{len(drop)} keys dropped; "
        f"world {world}; ~{steps_per_epoch} steps/epoch, {total} steps")

    offs = info.get("vocab_offsets", {})
    cfg = ModelConfig(args.d_model, args.n_layers, args.n_heads, args.d_ff, args.dropout,
                      max_len=max(32768, int(lengths.max()) + 1), checkpoint_activations=args.checkpoint_activations,
                      tile_embed=use_owner, eref_offset=int(offs.get("eref", 0)), ptr_offset=int(offs.get("ptr", 0)))
    log(f"tile embedding: {use_owner}")
    torch.manual_seed(args.seed)
    model = TransitionModel(vocab, cfg).to(device)
    log(f"parameters: {sum(x.numel() for x in model.parameters()) / 1e6:.1f}M")
    decay = [p_ for n, p_ in model.named_parameters() if p_.dim() >= 2]
    no_decay = [p_ for n, p_ in model.named_parameters() if p_.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95),
                            fused=device.type == "cuda")
    warm = max(1, int(args.warmup * total))

    def lr_at(step: int) -> float:
        if step < warm:
            return args.lr * (step + 1) / warm
        t = (step - warm) / max(1, total - warm)
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))

    step, best = 0, math.inf
    ck = out / "last.pt"
    if ck.exists():
        state = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step, best = state["step"], state.get("best", math.inf)
        log(f"resumed from step {step}")
    ddp = DDP(model, device_ids=[local] if device.type == "cuda" else None) if world > 1 else model

    def save(path: Path, extra: dict | None = None):
        if rank != 0:
            return
        tmp = path.with_suffix(".tmp")
        state = {"model": model.state_dict(), "step": step, "best": best,
                 "model_config": cfg.to_dict(), "vocab_size": vocab, "args": vars(args),
                 "dictionary_sha256": info.get("dictionary_sha256"), **(extra or {})}
        if path == ck:                      # best.pt holds weights only (it is what gets sent back)
            state["opt"] = opt.state_dict()
        torch.save(state, tmp)
        tmp.replace(path)

    metrics = open(out / "metrics.jsonl", "a", encoding="utf-8") if rank == 0 else None
    rng = np.random.default_rng(args.seed * 1000 + rank + step)
    t0, seen_tok, run_loss, n_loss = time.time(), 0, 0.0, 0
    ddp.train()
    while step < total:
        draw = rng.choice(len(tr_t), size=max(1, len(tr_t) // world), replace=True, p=p)
        batches = make_batches(lengths, draw, args.max_batch_tokens, rng)
        # every rank must run the same number of micro-batches
        n_micro = len(batches)
        if world > 1:
            t = torch.tensor([n_micro], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            n_micro = int(t)
        if n_micro < args.grad_accum:
            raise SystemExit(f"only {n_micro} micro-batches per pass; lower --grad-accum or --max-batch-tokens")
        for k in range(0, n_micro - n_micro % args.grad_accum, args.grad_accum):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            for j in range(args.grad_accum):
                b = batches[k + j]
                cb = collate([(tr_t[i], tr_s[i], tr_o[i] if use_owner else None) for i in b], pad_id)
                ids, tgt, pad = cb[:3]
                own = cb[3].to(device, non_blocking=True) if use_owner else None
                aux = torch.zeros_like(tgt)
                for r_, i in enumerate(b):
                    aux[r_, 1:tr_sep[i]] = True                  # the tokens of s (state LM term)
                ids, tgt, pad = ids.to(device, non_blocking=True), tgt.to(device), pad.to(device)
                aux = aux.to(device)
                sync = j == args.grad_accum - 1
                ctx = ddp.no_sync() if world > 1 and not sync else contextlib.nullcontext()
                with ctx:
                    with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                        loss = ddp(ids, tgt, pad, owner=own, aux_mask=aux, aux_weight=args.aux_state_weight)
                    (loss / args.grad_accum).backward()
                run_loss += loss.item()
                n_loss += 1
                seen_tok += int((~pad).sum())
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                dt = time.time() - t0
                rec = {"step": step, "loss": run_loss / max(n_loss, 1), "lr": lr_at(step),
                       "tok_per_s": seen_tok * world / max(dt, 1e-9), "time": time.time()}
                log(json.dumps(rec))
                if metrics:
                    metrics.write(json.dumps(rec) + "\n")
                    metrics.flush()
                t0, seen_tok, run_loss, n_loss = time.time(), 0, 0.0, 0
            if step % args.eval_every == 0 or step == total:
                ev = evaluate(ddp, va_t, va_s, va_m, pad_id, device, args.max_batch_tokens, amp, rank, world,
                              va_o if use_owner else None) \
                    if va_t else {}
                rec = {"step": step, "val": ev}
                log(json.dumps({"step": step, "val_all": ev.get("all")}))
                if metrics:
                    metrics.write(json.dumps(rec) + "\n")
                    metrics.flush()
                strict = [v for k, v in ev.items() if k.endswith("/strict") and
                          k.split("/")[0] not in exclude]
                score = (sum(v["nll"] * v["tokens"] for v in strict) / max(sum(v["tokens"] for v in strict), 1)
                         if strict else ev.get("all", {}).get("nll", math.inf))
                if score < best or not va_t:        # without a validation split, best = latest
                    best = min(best, score)
                    save(out / "best.pt", {"val": ev})
                save(ck)
            if step >= total:
                break
    save(ck)
    if metrics:
        metrics.close()
    if world > 1:
        dist.destroy_process_group()
    log(f"done at step {step}; best strict val NLL {best:.4f}")


if __name__ == "__main__":
    main()
