"""Two cheap probes on the pretrained Gated DeltaNet 1.3B before building the full pager.

  diagnose  How the model forgets, per layer and head (same metric as the pilot's forgetting_profile):
            one step S' = a S (I - b k k^T) + b v k^T loses stored energy by decay (1 - a^2)||S||^2 and
            by delta-rule overwrite (2b - b^2)||a S k||^2. Measured on PG19 text and on a noise haystack.
            Also follows the passkey needle itself: its written content W = S_after - M S_before (M = the
            needle span's homogeneous map) is pushed through the rest of the context with the
            homogeneous map, so log ||W_T||^2 / ||W||^2 splits exactly into a decay part (sum of
            log a^2) and an overwrite part.
  oracle    Upper bound for paging on passkey: the state right after the needle (the "oracle anchor")
            is fused into every layer's readout, y = S_t q + gamma * RMSmatch(S_anchor q), with no
            routing and no trigger. Control: the state right before the needle (same position, no
            needle content). Every condition is run on the same prompts, so comparisons are paired.
  selftest  Checks the probes against the model's own computation (run first; it is cheap).
  summary   Markdown tables from the log.

The prefill is split at the needle (segments: before, needle, rest, question); the kernel wrapper
records each layer's final state per segment, so no cache internals are touched.

    !cd /content/vssm_pager && python big_probe.py --stages selftest
    !cd /content/vssm_pager && python big_probe.py --stages diagnose,oracle,summary
"""
import argparse
import math
import os
import random
import sys
import time
import traceback
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from big_baseline import (DEFAULT_MODEL, NOISE, check_kernels, first_number, hidden_states, load_model,
                          long_documents, make_config, pick_dtype, recall_sample)
from logger import JSONLLogger, output_dir, read_jsonl, run_key

VERSION = 1
ALL_STAGES = ["selftest", "diagnose", "oracle", "oracle2", "ablation", "summary"]
KERNELS = ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule")
HEAD = ("There is important information hidden inside a lot of irrelevant text. Find it and memorize it. "
        "I will quiz you about the important information there.\n")
QUERY = "\nWhat is the pass key? The pass key is"

CFG = {
    "diagnose": {"text_len": 2048, "needle_lens": [4096, 16384], "needle_depths": [0.1, 0.5]},
    "oracle": {"lengths": [4096, 8192, 16384], "depths": [0.1, 0.3, 0.5, 0.7, 0.9], "per_depth": 8,
               "max_new": 12,
               # (name, anchor, gamma, region): gamma None = replace the readout by the anchor's
               "conditions": [("base", None, 0.0, "question"),
                              ("post_g0.5", "post", 0.5, "question"),
                              ("post_g1", "post", 1.0, "question"),
                              ("post_g2", "post", 2.0, "question"),
                              ("post_replace", "post", None, "question"),
                              ("pre_g1", "pre", 1.0, "question"),
                              ("post_g1_all", "post", 1.0, "all")]},
    # follow-up after the first oracle run: gamma = 0.5 was best, so its control and neighbours
    "oracle2": {"lengths": [4096, 8192, 16384], "depths": [0.1, 0.3, 0.5, 0.7, 0.9], "per_depth": 8,
                "max_new": 12,
                "conditions": [("base", None, 0.0, "question"),
                               ("post_g0.25", "post", 0.25, "question"),
                               ("pre_g0.5", "pre", 0.5, "question"),
                               ("pre_g0.25", "pre", 0.25, "question"),
                               ("post_g0.5_all", "post", 0.5, "all")]},
}
# layer groups from the needle-fate probe (results_big_probes.md): where the passkey's own copy is gone
# by 4K (local), fades by 16K mostly through decay (middle), or survives (long-memory)
GROUPS = {"local": [0, 1, 2, 5, 6, 12, 18], "middle": [3, 4, 7, 8, 9, 13, 22, 23],
          "long": [10, 11, 14, 15, 16, 17, 19, 20, 21]}
GROUPS["mid_long"] = sorted(GROUPS["middle"] + GROUPS["long"])
CFG["ablation"] = {"lengths": [4096, 8192, 16384], "depths": [0.1, 0.3, 0.5, 0.7, 0.9], "per_depth": 8,
                   "max_new": 12,
                   # (name, anchor, gamma, region, layer group); gamma 0.25 was best on all layers
                   "conditions": [("base", None, 0.0, "question"),
                                  ("post_all_g0.25", "post", 0.25, "question"),
                                  ("post_local", "post", 0.25, "question", "local"),
                                  ("post_middle", "post", 0.25, "question", "middle"),
                                  ("post_long", "post", 0.25, "question", "long"),
                                  ("post_mid_long", "post", 0.25, "question", "mid_long"),
                                  ("pre_middle", "pre", 0.25, "question", "middle"),
                                  ("pre_long", "pre", 0.25, "question", "long")]}
QUICK = {"diagnose": {"text_len": 1024, "needle_lens": [4096], "needle_depths": [0.1]},
         "oracle": {"lengths": [4096], "depths": [0.1, 0.9], "per_depth": 2},
         "oracle2": {"lengths": [4096], "depths": [0.1, 0.9], "per_depth": 2},
         "ablation": {"lengths": [4096], "depths": [0.1, 0.9], "per_depth": 2}}


# --------------------------------------------------------------------------
# Kernel wrapper: layer-aware capture and fusion
# --------------------------------------------------------------------------
P = SimpleNamespace(layer=None, states={}, init={}, anchors=None, gamma=0.0, layers=None, on_features=None,
                    post_hook=None)  # post_hook(li, o, state, q, k, v, g, beta, kw) -> o: used by big_pager.py


def features(q, k, v, g, beta, kw):
    """The kernel's own inputs after its in-kernel transforms (as in ref_gated_delta_rule), FP32."""
    q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
    b = beta.float().sigmoid() if kw.get("use_beta_sigmoid_in_kernel") else beta.float()
    if kw.get("allow_neg_eigval"):
        b = b * 2
    la = -kw["A_log"].float().exp() * F.softplus(g.float() + kw["dt_bias"].float()) \
        if kw.get("use_gate_in_kernel") else g.float()
    return q, k, v.float(), la, b


def readout(S, q):
    """S_anchor q for every token: S (B, H, V, K) in the layer's state_v_first layout; q (B, T, H, K)
    already l2-normalised; same 1/sqrt(K) scale as the kernel."""
    return torch.einsum("bhvk,bthk->bthv", S, q) * q.shape[-1] ** -0.5


def rms_match(x, ref):
    return x * (ref.pow(2).mean(-1, keepdim=True).sqrt() / x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6))


def wrap(orig):
    def fn(q=None, k=None, v=None, g=None, beta=None, **kw):
        li = P.layer
        if li in P.init and kw.get("initial_state") is None:
            kw["initial_state"] = P.init[li]
        if P.on_features is not None:
            P.on_features(li, kw.get("initial_state"), *features(q, k, v, g, beta, kw))
        o, state = orig(q=q, k=k, v=v, g=g, beta=beta, **kw)
        if state is not None:
            P.states[li] = state
        if P.anchors is not None and (P.layers is None or li in P.layers):
            r = readout(P.anchors[li].float(), F.normalize(q.float(), dim=-1))
            o32 = o.float()
            o = (rms_match(r, o32) if P.gamma is None else o32 + P.gamma * rms_match(r, o32)).to(o.dtype)
        if P.post_hook is not None:
            o = P.post_hook(li, o, state, q, k, v, g, beta, kw)
        return o, state
    return fn


def install(model):
    import fla.layers.gated_deltanet as gdn_mod
    for name in KERNELS:
        f = getattr(gdn_mod, name)
        if not getattr(f, "_probe", False):
            w = wrap(f)
            w._probe = True
            setattr(gdn_mod, name, w)
    layers = [m for m in model.modules() if isinstance(m, gdn_mod.GatedDeltaNet)]
    for i, m in enumerate(layers):
        idx = m.layer_idx if getattr(m, "layer_idx", None) is not None else i
        m.register_forward_pre_hook(lambda mod, args, idx=idx: setattr(P, "layer", idx))
    return len(layers)


def reset():
    P.states, P.init, P.anchors, P.gamma, P.layers, P.on_features = {}, {}, None, 0.0, None, None


# --------------------------------------------------------------------------
# Prompts and segmented runs
# --------------------------------------------------------------------------
def passkey_prompt(tok, length, depth, rng, c):
    """Exactly recall_sample('passkey', ...) (checked in selftest), plus the token spans of the needle and
    the query, found through the fast tokenizer's character offsets."""
    num = str(rng.randint(10000, 99999))
    needle = f"The pass key is {num}. Remember it. {num} is the pass key. "
    fixed = len(tok(HEAD + QUERY + needle, add_special_tokens=False)["input_ids"]) + 1
    per = len(tok(NOISE, add_special_tokens=False)["input_ids"])
    n_noise = max(1, (length - fixed) // per)
    parts = [NOISE] * n_noise
    parts.insert(min(n_noise, int(round(depth * n_noise))), needle)
    body = HEAD + "".join(parts)
    text = body + QUERY
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [tok.bos_token_id] + enc["input_ids"]
    offs = [(-1, 0)] + enc["offset_mapping"]
    c0 = body.find(needle)
    c1, cq = c0 + len(needle.rstrip()), len(body)  # the trailing space goes with the next token

    def first_tok(ch):  # first token that ends after character ch
        return next(i for i, (_, e) in enumerate(offs) if i > 0 and e > ch)
    return ids, num, (first_tok(c0), first_tok(c1 - 1) + 1, first_tok(cq))


@torch.no_grad()
def run_segment(model, ids, device, init=None):
    """Prefill one segment (continuing from per-layer states `init`); returns the last hidden state, the
    cache for decoding, and each layer's final state."""
    P.states, P.init = {}, dict(init or {})
    h, pkv = hidden_states(model, torch.tensor([ids], device=device), use_cache=True)
    P.init = {}
    return h, pkv, dict(P.states)


@torch.no_grad()
def decode(model, h, pkv, max_new):
    toks = []
    for _ in range(max_new):
        nxt = model.lm_head(h[:, -1:]).argmax(-1)
        toks.append(int(nxt))
        h, pkv = hidden_states(model, nxt, past_key_values=pkv, use_cache=True)
    return toks


def split_prefill(model, ids, spans, device):
    """Segments before / needle / rest; returns the per-layer states at the needle's start, end, and at
    the start of the query."""
    p0, p1, pq = spans
    _, _, s_pre = run_segment(model, ids[:p0], device)
    _, _, s_post = run_segment(model, ids[p0:p1], device, s_pre)
    _, _, s_rest = run_segment(model, ids[p1:pq], device, s_post)
    return s_pre, s_post, s_rest


# --------------------------------------------------------------------------
# Exact energy bookkeeping (diagnose)
# --------------------------------------------------------------------------
def propagate(S, k, v, la, b, write):
    """Run the recurrence on one sequence (B = 1). S: (H, V, K) FP32; k: (T, H, K); v: (T, H, V);
    la, b: (T, H). write=False drops the b v k^T term (the homogeneous map that carries old content).
    Returns S_T and, per head, energy lost to decay and to overwrite, and sum log a^2 and
    sum log(overwrite ratio) (meaningful for write=False, where they add up to log ||S_T||^2/||S_0||^2).
    With write=False the map is linear, so S is renormalised every step (old content can fall below the
    FP32 range over thousands of tokens); the ratios are scale-free and S_T is scaled back at the end."""
    H = k.shape[1]
    dec = torch.zeros(H, dtype=torch.float64, device=k.device)
    ovw, lov, lscale = torch.zeros_like(dec), torch.zeros_like(dec), torch.zeros_like(dec)
    a = la.exp()
    for t in range(k.shape[0]):
        if not write:
            n = S.pow(2).sum((-1, -2)).sqrt().clamp_min(1e-30)
            S = S / n[:, None, None]
            lscale += torch.log(n).double()
        at, bt = a[t], b[t]
        Sa = S * at[:, None, None]
        ea = Sa.pow(2).sum((-1, -2))
        Sk = torch.einsum("hvk,hk->hv", Sa, k[t])
        lost = (2 * bt - bt * bt) * Sk.pow(2).sum(-1)
        dec += (S.pow(2).sum((-1, -2)) - ea).double()
        ovw += lost.double()
        lov += torch.log((1 - lost / ea.clamp_min(1e-30)).clamp_min(1e-30)).double()
        upd = (bt[:, None] * ((v[t] - Sk) if write else -Sk))
        S = Sa + torch.einsum("hv,hk->hvk", upd, k[t])
    if not write:
        S = S * lscale.exp().float()[:, None, None]
    return S, dec, ovw, 2 * la.double().sum(0), lov


def forgetting_profile(model, ids, device):
    """Pilot metric on one sequence: per layer/head overwrite share of all energy lost, mean a,
    decay half-life, mean b."""
    out = {}

    def on(li, s0, q, k, v, la, b):
        H, V, K = k.shape[2], v.shape[-1], k.shape[-1]
        S0 = torch.zeros(H, V, K, device=k.device) if s0 is None else s0[0].float()
        _, dec, ovw, _, _ = propagate(S0, k[0], v[0], la[0], b[0], write=True)
        mla = la[0].mean(0).clamp(max=-1e-12)
        out[li] = {"overwrite_share": (ovw / (dec + ovw).clamp_min(1e-30)).tolist(),
                   "mean_alpha": la[0].exp().mean(0).tolist(),
                   "half_life_tokens": (math.log(0.5) / mla).tolist(),
                   "mean_beta": b[0].mean(0).tolist()}
    reset()
    P.on_features = on
    run_segment(model, ids, device)
    reset()
    return [out[i] for i in sorted(out)]


def needle_fate(model, ids, spans, device):
    """Per layer/head: how much of the needle's written content is left at the query, and what removed it."""
    p0, p1, pq = spans
    reset()
    _, _, s_pre = run_segment(model, ids[:p0], device)
    feats = {}
    P.on_features = lambda li, s0, *f: feats.__setitem__(li, [x[0] for x in f[1:]])  # k, v, la, b
    _, _, s_post = run_segment(model, ids[p0:p1], device, s_pre)
    span = feats
    feats = {}
    P.on_features = lambda li, s0, *f: feats.__setitem__(li, [x[0] for x in f[1:]])
    _, _, s_end = run_segment(model, ids[p1:pq], device, s_post)
    P.on_features = None
    out = []
    for li in sorted(feats):
        Mpre, *_ = propagate(s_pre[li][0].float(), *span[li], write=False)
        W = s_post[li][0].float() - Mpre                     # what the needle span wrote
        WT, dec, ovw, lda, lov = propagate(W, *feats[li], write=False)
        e0, eT = W.pow(2).sum((-1, -2)), WT.pow(2).sum((-1, -2))
        tot = (lda + lov)
        out.append({"log10_retention": (tot / math.log(10)).tolist(),
                    "log10_decay_part": (lda / math.log(10)).tolist(),
                    "log10_overwrite_part": (lov / math.log(10)).tolist(),
                    "overwrite_share_log": (lov / tot.clamp(max=-1e-12)).tolist(),
                    "log10_needle_energy": torch.log10(e0).tolist(),
                    "needle_to_state_rms": (eT / s_end[li][0].float().pow(2).sum((-1, -2))).sqrt().tolist()})
    reset()
    return out


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def ensure_model(ctx):
    if ctx.model is None:
        ctx.kernels = check_kernels(ctx.device)
        dtype, _ = pick_dtype(ctx.args.model, ctx.device, ctx.args.dtype, ctx.logger)
        ctx.dtype_name = "fp16" if dtype == torch.float16 else "fp32"
        ctx.model, ctx.tok, _ = load_model(ctx.args.model, dtype, ctx.device)
        ctx.n_layers = install(ctx.model)
        print(f"[load] {ctx.args.model} {ctx.dtype_name}, {ctx.n_layers} GDN layers wrapped; kernels {ctx.kernels}",
              flush=True)
    return ctx.model, ctx.tok


@torch.no_grad()
def stage_selftest(ctx):
    model, tok = ensure_model(ctx)
    dev, R = ctx.device, make_config(False)["recall"]
    res = {}
    # 1. prompt builder reproduces the baseline prompts and finds the needle
    ok = True
    for L, d in ((4096, 0.1), (4096, 0.9), (16384, 0.5)):
        ids_a, num_a = recall_sample("passkey", tok, L, d, random.Random(f"st-{L}-{d}"), R)
        ids_b, num_b, (p0, p1, pq) = passkey_prompt(tok, L, d, random.Random(f"st-{L}-{d}"), R)
        span_text = tok.decode(ids_b[p0:p1])
        ok &= ids_a == ids_b and num_a == num_b and num_b in span_text and "pass key" in tok.decode(ids_b[pq:])
        print(f"[selftest] prompt L={L} d={d}: same ids {ids_a == ids_b}; needle span {p0}-{p1} = {span_text!r}",
              flush=True)
    res["prompt_builder"] = bool(ok)
    # 2. split prefill + state injection == one full prefill (states, and greedy output)
    ids, num, spans = passkey_prompt(tok, 4096, 0.5, random.Random("st-split"), R)
    reset()
    h_full, pkv, s_full = run_segment(model, ids, dev)
    full_out = decode(model, h_full, pkv, 12)
    _, _, s_rest = split_prefill(model, ids, spans, dev)
    h, pkv, s_split = run_segment(model, ids[spans[2]:], dev, s_rest)
    split_out = decode(model, h, pkv, 12)
    err = max(((s_full[i].float() - s_split[i].float()).norm() / s_full[i].float().norm()).item() for i in s_full)
    res["split_state_rel_err"] = err
    res["split_same_tokens"] = full_out == split_out
    print(f"[selftest] split prefill: max rel state err {err:.2e}; greedy same {full_out == split_out} "
          f"({tok.decode(full_out)!r} vs {tok.decode(split_out)!r}; answer {num})", flush=True)
    # 3. gamma = 0 fusion is a no-op
    P.anchors, P.gamma = s_rest, 0.0
    h, pkv, _ = run_segment(model, ids[spans[2]:], dev, s_rest)
    res["gamma0_same_tokens"] = decode(model, h, pkv, 12) == split_out
    reset()
    # 4. energy bookkeeping uses the kernel's conventions: write-mode propagation reproduces the kernel state
    feats = {}
    P.on_features = lambda li, s0, *f: feats.__setitem__(li, (s0, [x[0] for x in f[1:]]))
    seg = ids[:600]
    _, _, s_k = run_segment(model, seg, dev)
    reset()
    errs = []
    for li in (0, ctx.n_layers // 2, ctx.n_layers - 1):
        s0, f = feats[li]
        S, *_ = propagate(torch.zeros_like(s_k[li][0].float()), *f, write=True)
        errs.append(((S - s_k[li][0].float()).norm() / s_k[li][0].float().norm()).item())
    res["propagate_rel_err"] = max(errs)
    # 5. homogeneous log bookkeeping adds up
    k_, v_, la_, b_ = (x[:64] for x in feats[ctx.n_layers // 2][1])  # short span: no FP32 underflow
    W0 = torch.randn_like(s_k[0][0].float())
    WT, _, _, lda, lov = propagate(W0, k_, v_, la_, b_, write=False)
    direct = torch.log(WT.double().pow(2).sum((-1, -2)) / W0.double().pow(2).sum((-1, -2)))
    res["log_split_err"] = (direct.double() - (lda + lov)).abs().max().item()
    passed = (res["prompt_builder"] and err < 2e-2 and res["gamma0_same_tokens"] and res["propagate_rel_err"] < 2e-2
              and res["log_split_err"] < 1e-2)
    res["passed"] = bool(passed)
    ctx.logger.log("selftest", **res)
    print(f"[selftest] {res}", flush=True)
    if not passed:
        raise RuntimeError(f"selftest failed: {res}")


def stage_diagnose(ctx):
    model, tok = ensure_model(ctx)
    D, R = ctx.cfg["diagnose"], make_config(False)["recall"]
    for src in ("pg19", "haystack"):
        key = run_key({"stage": "profile", "v": VERSION, "src": src, "len": D["text_len"], "dtype": ctx.dtype_name})
        if ctx.logger.is_done(key):
            continue
        t0 = time.perf_counter()
        if src == "pg19":
            data = long_documents(tok, 16384, 8, ctx.big_out)
            ids = data["docs"][0][:D["text_len"]].tolist()
        else:
            ids = passkey_prompt(tok, D["text_len"], 0.5, random.Random("diag"), R)[0]
        prof = forgetting_profile(model, ids, ctx.device)
        ctx.logger.log("forgetting_profile", src=src, length=len(ids), layers=prof, run_key=key,
                       wall_s=time.perf_counter() - t0)
        ctx.logger.mark_done(key)
        share = [sum(l["overwrite_share"]) / len(l["overwrite_share"]) for l in prof]
        print(f"[diagnose] {src} {len(ids)} tok: overwrite share by layer " +
              " ".join(f"{s:.2f}" for s in share), flush=True)
    for L in D["needle_lens"]:
        for d in D["needle_depths"]:
            key = run_key({"stage": "needle_fate", "v": VERSION, "len": L, "depth": d, "dtype": ctx.dtype_name})
            if ctx.logger.is_done(key):
                continue
            t0 = time.perf_counter()
            ids, num, spans = passkey_prompt(tok, L, d, random.Random(f"fate-{L}-{d}"), R)
            fate = needle_fate(model, ids, spans, ctx.device)
            ctx.logger.log("needle_fate", length=L, depth=d, spans=list(spans), layers=fate, run_key=key,
                           wall_s=time.perf_counter() - t0)
            ctx.logger.mark_done(key)
            ret = [max(l["log10_retention"]) for l in fate]
            print(f"[diagnose] needle L={L} d={d}: best-head log10 retention by layer " +
                  " ".join(f"{r:.1f}" for r in ret) + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)


@torch.no_grad()
def stage_oracle(ctx, part="oracle"):
    model, tok = ensure_model(ctx)
    O, R, seed = ctx.cfg[part], make_config(False)["recall"], make_config(False)["seed"]
    for L in O["lengths"]:
        key = run_key({"stage": part, "v": VERSION, "len": L, "dtype": ctx.dtype_name,
                       **{k: v for k, v in O.items() if k != "lengths"}, "seed": seed})
        if ctx.logger.is_done(key):
            continue
        t0 = time.perf_counter()
        rows = []
        for d in O["depths"]:
            for i in range(O["per_depth"]):
                ids, num, spans = passkey_prompt(tok, L, d, random.Random(f"{seed}-oracle-{L}-{d}-{i}"), R)
                reset()
                s_pre, s_post, s_rest = split_prefill(model, ids, spans, ctx.device)
                q_ids = ids[spans[2]:]
                row = {"depth": d, "i": i, "answer": num}
                for name, anchor, gamma, region, *group in O["conditions"]:
                    P.anchors = None if anchor is None else (s_pre if anchor == "pre" else s_post)
                    P.gamma = gamma
                    P.layers = set(GROUPS[group[0]]) if group else None
                    if region == "all":            # fuse from the needle onwards: redo the rest of the prefill
                        _, _, init = run_segment(model, ids[spans[1]:spans[2]], ctx.device, s_post)
                    else:
                        init = s_rest
                    h, pkv, _ = run_segment(model, q_ids, ctx.device, init)
                    out = decode(model, h, pkv, O["max_new"])
                    row[name] = first_number(tok.decode(out)) == num
                    P.anchors, P.layers = None, None
                rows.append(row)
        names = [c[0] for c in O["conditions"]]
        acc = {n: sum(r[n] for r in rows) / len(rows) for n in names}
        by_depth = {n: {str(d): sum(r[n] for r in rows if r["depth"] == d) / sum(r["depth"] == d for r in rows)
                        for d in O["depths"]} for n in names}
        ctx.logger.log("oracle_eval", part=part, length=L, n=len(rows), acc=acc, acc_by_depth=by_depth, rows=rows,
                       run_key=key, wall_s=time.perf_counter() - t0)
        ctx.logger.mark_done(key)
        print(f"[oracle] L={L} n={len(rows)} " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()) +
              f"  ({time.perf_counter() - t0:.0f}s)", flush=True)


def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value for b vs c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def stage_summary(ctx):
    recs = list(read_jsonl(ctx.logger.path))
    lines = ["# vSSM-Pager probes on Gated DeltaNet 1.3B", ""]
    prof = [r for r in recs if r.get("event") == "forgetting_profile"]
    if prof:
        lines += ["## How it forgets (energy lost per layer, mean over 4 heads)", "",
                  "| layer | " + " | ".join(f"overwrite share ({p['src']})" for p in prof) +
                  " | mean a | half-life (tok) | mean b |", "|---" * (len(prof) + 4) + "|"]
        for li in range(len(prof[0]["layers"])):
            cells = [f"{sum(p['layers'][li]['overwrite_share']) / 4:.2f}" for p in prof]
            l0 = prof[0]["layers"][li]
            hl = sorted(l0["half_life_tokens"])
            lines.append(f"| {li} | " + " | ".join(cells) + f" | {sum(l0['mean_alpha']) / 4:.4f} | "
                         f"{hl[0]:.0f}-{hl[-1]:.0f} | {sum(l0['mean_beta']) / 4:.2f} |")
        lines.append("")
    fate = [r for r in recs if r.get("event") == "needle_fate"]
    if fate:
        lines += ["## The passkey needle's own content at the query (best head per layer)", "",
                  "log10 of the energy left (0 = all kept); share of the loss due to overwrite.", "",
                  "| layer | " + " | ".join(f"L={f['length']} d={f['depth']}" for f in fate) + " |",
                  "|---" * (len(fate) + 1) + "|"]
        for li in range(len(fate[0]["layers"])):
            cells = []
            for f in fate:
                l = f["layers"][li]
                h = max(range(len(l["log10_retention"])), key=lambda j: l["log10_retention"][j])
                cells.append(f"{l['log10_retention'][h]:.1f} (ovw {l['overwrite_share_log'][h]:.2f})")
            lines.append(f"| {li} | " + " | ".join(cells) + " |")
        lines.append("")
    merged = {}
    for r in recs:
        if r.get("event") != "oracle_eval":
            continue
        m = merged.setdefault(r["length"], {"length": r["length"], "n": r["n"], "acc": {}, "acc_by_depth": {},
                                            "rows": [dict(x) for x in r["rows"]]})
        for n in r["acc"]:
            if n == "base" and "base" in m["acc"]:
                same = sum(x["base"] == y["base"] for x, y in zip(m["rows"], r["rows"]))
                print(f"[summary] {r['length']}: base agrees on {same}/{len(r['rows'])} prompts across parts")
                continue
            m["acc"][n], m["acc_by_depth"][n] = r["acc"][n], r["acc_by_depth"][n]
            for x, y in zip(m["rows"], r["rows"]):
                x[n] = y[n]
    orc = sorted(merged.values(), key=lambda r: r["length"])
    if orc:
        names = list(dict.fromkeys(n for r in orc for n in r["acc"]))
        lines += ["## Oracle anchor on passkey (paired, same prompts for every condition)", "",
                  "| condition | " + " | ".join(f"{r['length'] // 1024}K (n={r['n']})" for r in orc) + " |",
                  "|---" * (len(orc) + 1) + "|"]
        for n in names:
            cells = []
            for r in orc:
                if n not in r["acc"]:
                    cells.append("-")
                    continue
                b = sum(1 for x in r["rows"] if x[n] and not x["base"])
                c = sum(1 for x in r["rows"] if x["base"] and not x[n])
                p = "" if n == "base" else f" (+{b}/-{c}, p={mcnemar_p(b, c):.3f})"
                cells.append(f"{r['acc'][n]:.2f}{p}")
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
        lines += ["", "By depth (base / post_g0.5 / pre_g0.5):", ""]
        for r in orc:
            bd = r["acc_by_depth"]
            lines.append(f"- {r['length'] // 1024}K: " + ", ".join(
                f"{d}: " + "/".join(f"{bd[n][d]:.2f}" if n in bd else "-" for n in ("base", "post_g0.5", "pre_g0.5"))
                for d in bd["base"]))
    path = os.path.join(ctx.out, "probe_summary.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


STAGES = {"selftest": stage_selftest, "diagnose": stage_diagnose, "oracle": stage_oracle,
          "oracle2": lambda ctx: stage_oracle(ctx, "oracle2"), "ablation": lambda ctx: stage_oracle(ctx, "ablation"),
          "summary": stage_summary}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stages", default=",".join(ALL_STAGES))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dtype", default="fp16", choices=["auto", "fp16", "fp32"])
    ap.add_argument("--no-drive", action="store_true")
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU runtime")
    big = output_dir(use_drive=not args.no_drive, subdir="MyDrive/vssm_pager_big", fallback="./vssm_pager_big_out")
    out = os.path.join(big, "probe_quick" if args.quick else "probe")
    os.makedirs(out, exist_ok=True)
    cfg = {k: dict(v) for k, v in CFG.items()}
    if args.quick:
        for k, v in QUICK.items():
            cfg[k].update(v)
    logger = JSONLLogger(os.path.join(out, "probe_metrics.jsonl"))
    ctx = SimpleNamespace(args=args, cfg=cfg, device="cuda", out=out, big_out=big, logger=logger, model=None,
                          tok=None, kernels=None, dtype_name=None, n_layers=None)
    logger.log("session_start", argv=sys.argv, config=cfg, version=VERSION)
    failed = []
    for s in [s.strip() for s in args.stages.split(",") if s.strip()]:
        print(f"\n===== stage: {s} =====", flush=True)
        t0 = time.perf_counter()
        try:
            STAGES[s](ctx)
            logger.log("stage_done", stage=s, wall_s=time.perf_counter() - t0)
        except Exception as e:
            logger.log("stage_error", stage=s, error=repr(e), traceback=traceback.format_exc())
            traceback.print_exc()
            failed.append(s)
            if s == "selftest":
                break
    logger.log("session_end", failed=failed)
    print(f"\n[main] done. failed stages: {failed or 'none'}. log: {logger.path}")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
