"""Screen candidate second models for vSSM-Pager (results_screen.md): does the base model forget a needle
while it still works, or does it collapse?

RWKV-7 7.2B either remembered (<= 32K) or collapsed (48K+, even with the oracle anchor), so paging had
almost nothing to fix. The pager needs a model whose recall falls at lengths where its perplexity is
still flat and its wrong answers are still well-formed numbers (forgetting, not breakdown). Base model
only, no hooks: every prompt is prefilled in exact segments through the model's own recurrent cache.

  split    3000 tokens prefilled in segments (1000 / 37 / 1963) == one prefill: the native cache carries
           all the state (recurrent state, short-conv / token-shift buffers)
  ppl      PG19 perplexity by position up to the longest probed length (collapse shows as rising ppl)
  recall   passkey and multikey at 4K-48K. Every answer is classed: ok / wrong number (a well-formed
           number of the right length, or a distractor's number = forgetting or mis-binding) / no number
           (refusal, echo or breakdown)

    python screen_models.py --model fla-hub/delta_net-2.7B-100B --tag deltanet2.7b
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
import traceback
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from big_baseline import KEY_WORDS, first_number
from big_rwkv7 import enc, oracle_prompt, pg19, prefix

CFG = {"split": {"len": 3000, "cuts": [0, 1000, 1037, 3000]},
       "ppl": {"len": 49152, "n_docs": 2, "bin": 4096},
       # cheapest cells first, so a cut-short run still reports the short ones
       "recall": {"cells": [["passkey", 4096], ["passkey", 8192], ["multikey", 8192], ["passkey", 16384],
                            ["multikey", 16384], ["passkey", 32768], ["multikey", 32768], ["passkey", 49152]],
                  "depths": [0.1, 0.3, 0.5, 0.7, 0.9], "per_depth": 2, "block": 4096, "max_new": 12,
                  "multikey_needles": 4}}
MAMBA = ("mamba", "mamba2", "falcon_mamba")
QUICK = {"ppl": {"len": 8192, "n_docs": 1, "bin": 2048},
         "recall": {"cells": [["passkey", 4096], ["multikey", 4096]], "depths": [0.5], "per_depth": 1}}


def load(name, split):
    """fp16 on one GPU, or (split) over every visible GPU by layer."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    with open(hf_hub_download(name, "config.json")) as f:
        mtype = json.load(f)["model_type"]
    if mtype not in MAMBA:
        # fla registers its own classes, including a Mamba-2 whose torch fallback builds a full L x L
        # matrix per head (OOM at 3K tokens); Mamba models keep transformers' chunked SSD instead
        import fla  # noqa: F401
    dm = {"": 0}
    if split:
        n = torch.cuda.device_count()
        dm, mm = "auto", {i: "13GiB" for i in range(n)}
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map=dm,
                                                 **({"max_memory": mm} if split else {})).eval()
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    return model, tok


def body(model):
    """The decoder without its LM head: fla / Llama-style models call it `model`, Mamba ones `backbone`."""
    return model.model if hasattr(model, "model") else model.backbone


@torch.no_grad()
def step(model, ids, cache):
    """One forward through the decoder, continuing from `cache` (fla: past_key_values, Mamba: cache_params)."""
    b = body(model)
    x = torch.as_tensor(ids, device=b.get_input_embeddings().weight.device).view(1, -1)
    if model.config.model_type in MAMBA:
        out = b(input_ids=x, cache_params=cache, use_cache=True)
        return out.last_hidden_state, out.cache_params
    out = b(input_ids=x, past_key_values=cache, use_cache=True)
    return out.last_hidden_state, out.past_key_values


def head(model, h):
    w = model.lm_head.weight  # Mamba keeps the residual stream, and so the final hidden state, in fp32
    return model.lm_head(h.to(w.device, w.dtype))


@torch.no_grad()
def prefill(model, ids, block, pkv=None):
    """Prefill `ids` in segments of `block` tokens through the native cache; returns the last segment's
    hidden states and the cache."""
    h = None
    for s in range(0, len(ids), block):
        h, pkv = step(model, ids[s:s + block], pkv)
    return h, pkv


@torch.no_grad()
def decode(model, h, pkv, max_new):
    toks = []
    for _ in range(max_new):
        nxt = head(model, h[:, -1:]).argmax(-1)
        toks.append(int(nxt))
        h, pkv = step(model, [int(nxt)], pkv)
    return toks


def classify(out, num, others):
    got = first_number(out)
    if got == num:
        return "ok"
    if got in others:
        return "distractor"
    if re.fullmatch(r"\d{%d}" % len(num), got or ""):
        return "wrong_number"
    return "no_number"


def log(ctx, event, **kw):
    with open(ctx.log_path, "a") as f:
        f.write(json.dumps({"event": event, "model": ctx.args.model, "time": time.time(), **kw}) + "\n")


@torch.no_grad()
def stage_split(ctx):
    model, tok, C = ctx.model, ctx.tok, ctx.cfg["split"]
    ids = pg19(tok, C["len"] + 1, 1)[0][:C["len"]]
    h_full, pkv = prefill(model, ids, len(ids))
    g_full = decode(model, h_full, pkv, 16)
    h, pkv = None, None
    for a, b in zip(C["cuts"], C["cuts"][1:]):
        h, pkv = prefill(model, ids[a:b], b - a, pkv)
    g = decode(model, h, pkv, 16)
    err = ((h[:, -1].float() - h_full[:, -1].float()).abs().max() / h_full[:, -1].float().abs().max()).item()
    print(f"[split] last hidden rel err {err:.2e}, same 16 greedy tokens {g == g_full}", flush=True)
    log(ctx, "split", rel_hidden=err, same_greedy=g == g_full)
    if err > 5e-2:
        raise RuntimeError("segmented prefill through the native cache does not reproduce one prefill")


@torch.no_grad()
def stage_ppl(ctx):
    model, tok, C = ctx.model, ctx.tok, ctx.cfg["ppl"]
    block = ctx.cfg["recall"]["block"]
    nll, nonfinite, t0 = [], 0, time.perf_counter()
    for d in pg19(tok, C["len"] + 1, C["n_docs"]):
        pkv, parts = None, []
        for s in range(0, C["len"], block):
            seg = d[s:s + block]
            h, pkv = step(model, seg, pkv)
            tgt = torch.tensor(d[s + 1:s + 1 + len(seg)], device=model.lm_head.weight.device)
            for c in range(0, len(seg), 1024):
                lg = head(model, h[:, c:c + 1024]).float()[0]
                nonfinite += int((~torch.isfinite(lg)).any().item())
                parts.append(F.cross_entropy(lg, tgt[c:c + lg.shape[0]], reduction="none").cpu())
        nll.append(torch.cat(parts))
    t = torch.stack(nll)
    by_pos = {f"{s // 1024}K-{(s + C['bin']) // 1024}K": math.exp(t[:, s:s + C["bin"]].mean().item())
              for s in range(0, t.shape[1], C["bin"])}
    wall = time.perf_counter() - t0
    print(f"[ppl] PG19 {C['n_docs']} x {C['len']}: ppl {math.exp(t.mean().item()):.2f}, non-finite chunks {nonfinite}; "
          + " ".join(f"{k}:{v:.2f}" for k, v in by_pos.items()) + f"  ({C['n_docs'] * C['len'] / wall:.0f} tok/s)",
          flush=True)
    log(ctx, "ppl", ppl=math.exp(t.mean().item()), by_position=by_pos, nonfinite_chunks=nonfinite, wall_s=wall,
        peak_gb=torch.cuda.max_memory_allocated(0) / 2 ** 30)


@torch.no_grad()
def stage_recall(ctx):
    model, tok, C = ctx.model, ctx.tok, ctx.cfg["recall"]
    for cell in C["cells"]:
        # [task, length] or [task, length, needles]: multikey with more needles tests state capacity
        task, L = cell[:2]
        c = {**C, "multikey_needles": cell[2] if len(cell) > 2 else C["multikey_needles"]}
        label = task if task == "passkey" or len(cell) == 2 else f"multikey{c['multikey_needles']}"
        seed = f"screen-{task}-{L}-" if len(cell) == 2 else f"screen-{label}-{L}-"
        t0, rows = time.perf_counter(), []
        for d in C["depths"]:
            for i in range(C["per_depth"]):
                ids, num, _ = oracle_prompt(task, tok, L, d, random.Random(f"{seed}{d}-{i}"), c)
                # the multikey distractors' numbers, regenerated from the same seed
                others = set()
                if task == "multikey":
                    r2 = random.Random(f"{seed}{d}-{i}")
                    keys = r2.sample(KEY_WORDS, c["multikey_needles"])
                    others = {str(r2.randint(1000000, 9999999)) for _ in keys} - {num}
                h, pkv = prefill(model, ids, C["block"])
                out = tok.decode(decode(model, h, pkv, C["max_new"]))
                rows.append({"depth": d, "i": i, "tokens": len(ids), "num": num, "out": out,
                             "cls": classify(out, num, others)})
        counts = {c: sum(r["cls"] == c for r in rows) for c in ("ok", "wrong_number", "distractor", "no_number")}
        by_depth = {str(d): sum(r["cls"] == "ok" for r in rows if r["depth"] == d) / C["per_depth"] for d in C["depths"]}
        print(f"[recall] {label} L={L} ({rows[0]['tokens']} tokens): ok {counts['ok']}/{len(rows)}, wrong number "
              f"{counts['wrong_number']}, distractor {counts['distractor']}, no number {counts['no_number']}; by depth "
              + " ".join(f"{d}:{a:.1f}" for d, a in by_depth.items()) + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)
        for r in rows:
            if r["cls"] != "ok":
                print(f"    d={r['depth']} {r['cls']}: {r['out']!r} (want {r['num']})", flush=True)
        log(ctx, "recall", task=task, label=label, needles=c["multikey_needles"], length=L, counts=counts, acc=counts["ok"] / len(rows), by_depth=by_depth,
            rows=rows, wall_s=time.perf_counter() - t0)


STAGES = {"split": stage_split, "ppl": stage_ppl, "recall": stage_recall}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stages", default="split,ppl,recall")
    ap.add_argument("--split", action="store_true", help="spread the model over every visible GPU")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cells", help='JSON list of recall cells, e.g. [["passkey", 131072], ["multikey", 32768, 16]]')
    ap.add_argument("--ppl-len", type=int, help="PG19 perplexity length (default 48K)")
    ap.add_argument("--out", default="screen_out")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    cfg = {k: {**v, **QUICK.get(k, {})} if args.quick else dict(v) for k, v in CFG.items()}
    if args.cells:
        cfg["recall"]["cells"] = json.loads(args.cells)
    if args.ppl_len:
        cfg["ppl"]["len"] = args.ppl_len
    ctx = SimpleNamespace(args=args, cfg=cfg, model=None, tok=None,
                          log_path=os.path.join(args.out, f"screen_{args.tag}{'_quick' if args.quick else ''}.jsonl"))
    t0 = time.perf_counter()
    try:
        ctx.model, ctx.tok = load(args.model, args.split)
    except Exception as e:
        traceback.print_exc()
        log(ctx, "load_failed", error=f"{type(e).__name__}: {e}")
        print(f"\n[main] {args.model}: load failed. failed stages: load", flush=True)
        return 1
    n_par = sum(p.numel() for p in ctx.model.parameters())
    gb = [round(torch.cuda.memory_allocated(i) / 2 ** 30, 1) for i in range(torch.cuda.device_count())]
    print(f"[load] {args.model}: {n_par / 1e9:.2f}B params fp16, {time.perf_counter() - t0:.0f}s, "
          f"GB per GPU {gb}; prefix {prefix(ctx.tok)}", flush=True)
    log(ctx, "load", params=n_par, load_s=time.perf_counter() - t0, prefix=prefix(ctx.tok),
        config=ctx.model.config.to_dict())
    failed = []
    for s in args.stages.split(","):
        print(f"\n===== {args.tag}: {s} =====", flush=True)
        try:
            STAGES[s](ctx)
        except Exception as e:
            traceback.print_exc()
            failed.append(s)
            log(ctx, "stage_failed", stage=s, error=f"{type(e).__name__}: {e}")
            if s == "split":
                break
    print(f"\n[main] {args.model}: failed stages: {', '.join(failed) or 'none'}. log: {ctx.log_path}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
