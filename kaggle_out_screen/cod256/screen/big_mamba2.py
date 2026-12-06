"""Oracle-anchor check for Mamba-2 models (results_screen.md), e.g. mistralai/Mamba-Codestral-7B-v0.1.

Mamba-2 keeps per head a state S (head_dim x state_size) with a scalar decay: S <- e^(dt A) S + dt x B^T,
read out as y = S C + D x. That is Gated DeltaNet's gate without the delta rule, so anchors and readout
fusion carry over: y <- y + gamma * RMSmatch(S_anchor C, y). transformers' module-level
mamba2_chunk_scan (prefill) and mamba2_selective_state_update (decode) are wrapped to record each
layer's final state and to fuse the anchor's readout. The prompt runs through the native cache in
segments cut at the target needle, so the anchor is the exact state right after it ("post") or right
before it ("pre", control). The cache is copied before each condition.

  selftest  the wrappers are live: states are recorded for every layer, fusion with gamma 0 changes
            nothing, fusing the current state changes the logits
  oracle    base vs anchors at several gammas on the given cells

    python big_mamba2.py --model mistralai/Mamba-Codestral-7B-v0.1 --split --cells '[["passkey", 131072]]'
"""
import argparse
import copy
import json
import os
import random
import sys
import time
import traceback
from types import SimpleNamespace

import torch

from big_baseline import first_number
from big_probe import rms_match
from big_rwkv7 import oracle_prompt
from screen_models import decode, load, step

CFG = {"cells": [["passkey", 65536]], "depths": [0.1, 0.3, 0.5, 0.7, 0.9], "per_depth": 2, "block": 4096,
       "max_new": 12, "multikey_needles": 4,
       "conditions": [["base", None, 0.0], ["post_g0.25", "post", 0.25], ["post_g0.5", "post", 0.5],
                      ["post_g1", "post", 1.0], ["pre_g0.5", "pre", 0.5]]}

P = SimpleNamespace(layer=None, states={}, anchors=None, gamma=0.0)


def _heads(C, h):
    """C (..., groups, n) -> (..., heads, n): each group's C is shared by heads // groups heads."""
    return C.repeat_interleave(h // C.shape[-2], dim=-2)


def wrap_chunk(orig):
    def fn(*args, **kw):
        out = orig(*args, **kw)
        y, final = out if isinstance(out, tuple) else (out, None)
        li = P.layer
        if final is not None:
            P.states[li] = final.detach().clone()
        if P.anchors is not None:
            C = args[4] if len(args) > 4 else kw["C"]                        # (b, t, groups, n)
            S = P.anchors[li].to(y.device).float()                           # (b, h, p, n)
            r = torch.einsum("bhpn,bthn->bthp", S, _heads(C.float(), S.shape[1]))
            y = (y.float() + P.gamma * rms_match(r, y.float())).to(y.dtype)
        return (y, final) if isinstance(out, tuple) else y
    return fn


def wrap_step(orig):
    def fn(state, hidden_states, dt, A, B, C, *args, **kw):
        y = orig(state, hidden_states, dt, A, B, C, *args, **kw)              # (b, h, p); state updated in place
        li = P.layer
        P.states[li] = state.detach().clone()
        if P.anchors is not None:
            S = P.anchors[li].to(y.device).float()
            r = torch.einsum("bhpn,bhn->bhp", S, _heads(C.float(), S.shape[1]))
            y = (y.float() + P.gamma * rms_match(r, y.float())).to(y.dtype)
        return y
    return fn


def install(model):
    import transformers.models.mamba2.modeling_mamba2 as mod
    for name, w in (("mamba2_chunk_scan", wrap_chunk), ("mamba2_selective_state_update", wrap_step)):
        f = getattr(mod, name)
        if not getattr(f, "_probe", False):
            g = w(f)
            g._probe = True
            setattr(mod, name, g)
    mixers = [m for m in model.modules() if isinstance(m, mod.Mamba2Mixer)]
    for m in mixers:
        m.register_forward_pre_hook(lambda mm, a, idx=m.layer_idx: setattr(P, "layer", idx))
    return len(mixers)


def log(ctx, event, **kw):
    with open(ctx.log_path, "a") as f:
        f.write(json.dumps({"event": event, "model": ctx.args.model, "time": time.time(), **kw}) + "\n")


@torch.no_grad()
def stage_selftest(ctx):
    model, tok = ctx.model, ctx.tok
    ids = oracle_prompt("passkey", tok, 2048, 0.5, random.Random("selftest"), CFG)[0]
    P.states, P.anchors = {}, None
    h, cache = step(model, ids[:-8], None)
    st = dict(P.states)
    assert len(st) == ctx.n_layers, f"recorded {len(st)} of {ctx.n_layers} layer states: the wrapper is not live"
    outs = {}
    for name, anc, g in (("base", None, 0.0), ("g0", st, 0.0), ("self", st, 1.0)):
        P.anchors, P.gamma = anc, g
        try:
            hh, _ = step(model, ids[-8:], copy.deepcopy(cache))
        finally:
            P.anchors = None
        outs[name] = model.lm_head(hh[:, -1].to(model.lm_head.weight.device, model.lm_head.weight.dtype)).float()
    d0 = (outs["g0"] - outs["base"]).abs().max().item()
    d1 = (outs["self"] - outs["base"]).abs().max().item()
    shape = list(next(iter(st.values())).shape)
    print(f"[selftest] {len(st)} layer states {shape}; logit change with gamma 0: {d0:.2e}, fusing own state: {d1:.2e}",
          flush=True)
    log(ctx, "selftest", n_states=len(st), shape=shape, d_gamma0=d0, d_self=d1)
    if not (d0 < 1e-3 and d1 > 1e-2):
        raise RuntimeError("fusion wrappers do not behave as expected")


@torch.no_grad()
def stage_oracle(ctx):
    model, tok, C = ctx.model, ctx.tok, ctx.cfg
    names = [c[0] for c in C["conditions"]]
    for cell in C["cells"]:
        task, L = cell[:2]
        c = {**C, "multikey_needles": cell[2] if len(cell) > 2 else C["multikey_needles"]}
        label = task if len(cell) == 2 else f"{task}{c['multikey_needles']}"
        t0, rows = time.perf_counter(), []
        for d in C["depths"]:
            for i in range(C["per_depth"]):
                ids, num, (p0, p1, pq) = oracle_prompt(task, tok, L, d, random.Random(f"mamba2-oracle-{label}-{L}-{d}-{i}"), c)
                cuts = sorted({p0, p1, pq} | set(range(0, pq, C["block"])))
                P.states, P.anchors = {}, None
                cache, keep = None, {}
                for a, b in zip(cuts, cuts[1:]):
                    _, cache = step(model, ids[a:b], cache)
                    if b == p0:
                        keep["pre"] = dict(P.states)
                    if b == p1:
                        keep["post"] = dict(P.states)
                row = {"depth": d, "i": i, "tokens": len(ids), "num": num, "span": [p0, p1, pq]}
                for name, anchor, gamma in C["conditions"]:
                    P.anchors, P.gamma = (keep[anchor] if anchor else None), gamma
                    try:  # fusion stays on while decoding the answer
                        h, cc = step(model, ids[pq:], copy.deepcopy(cache))
                        out = tok.decode(decode(model, h, cc, C["max_new"]))
                    finally:
                        P.anchors = None
                    row[name], row[name + "_out"] = int(first_number(out) == num), out
                rows.append(row)
                # one prompt at 256K takes minutes: keep every row even if the session dies mid-cell
                log(ctx, "oracle_row", label=label, length=L, **row)
                print(f"    [{len(rows)}] d={d} want {num}: " + " ".join(f"{n}={row[n]}" for n in names), flush=True)
        acc = {n: sum(r[n] for r in rows) / len(rows) for n in names}
        print(f"[oracle] {label} L={L} ({rows[0]['tokens']} tokens): " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items())
              + f"  (n={len(rows)}, {time.perf_counter() - t0:.0f}s)", flush=True)
        for r in rows:
            print(f"    d={r['depth']} want {r['num']}: " + " | ".join(f"{n}={r[n + '_out']!r}" for n in names), flush=True)
        log(ctx, "oracle", task=task, label=label, needles=c["multikey_needles"], length=L, acc=acc, rows=rows,
            conditions=C["conditions"], wall_s=time.perf_counter() - t0)


STAGES = {"selftest": stage_selftest, "oracle": stage_oracle}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="mamba2")
    ap.add_argument("--stages", default="selftest,oracle")
    ap.add_argument("--split", action="store_true")
    ap.add_argument("--cells", help='JSON list of cells, e.g. [["passkey", 131072], ["multikey", 32768, 16]]')
    ap.add_argument("--conditions", help='JSON list of [name, "post"|"pre"|null, gamma]')
    ap.add_argument("--per-depth", type=int, help="prompts per depth (default 2, i.e. n=10)")
    ap.add_argument("--out", default="mamba2_out")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    cfg = dict(CFG)
    if args.cells:
        cfg["cells"] = json.loads(args.cells)
    if args.conditions:
        cfg["conditions"] = json.loads(args.conditions)
    if args.per_depth:
        cfg["per_depth"] = args.per_depth
    ctx = SimpleNamespace(args=args, cfg=cfg, log_path=os.path.join(args.out, f"oracle_{args.tag}.jsonl"))
    ctx.model, ctx.tok = load(args.model, args.split)
    ctx.n_layers = install(ctx.model)
    print(f"[load] {args.model}: {ctx.n_layers} Mamba-2 mixers wrapped", flush=True)
    failed = []
    for s in args.stages.split(","):
        print(f"\n===== {args.tag}: {s} =====", flush=True)
        try:
            STAGES[s](ctx)
        except Exception as e:
            traceback.print_exc()
            failed.append(s)
            log(ctx, "stage_failed", stage=s, error=f"{type(e).__name__}: {e}")
            if s == "selftest":
                break
    print(f"\n[main] {args.model}: failed stages: {', '.join(failed) or 'none'}. log: {ctx.log_path}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
