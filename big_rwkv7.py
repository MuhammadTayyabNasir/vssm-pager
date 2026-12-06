"""Go/no-go smoke test for the second (~7B) model of vSSM-Pager: fla-hub/rwkv7-7.2B-g0 (plan_7b.md).

RWKV-7 is fully recurrent; per head (K = V = 64) it keeps S (fla layout [K, V]) and updates it with a
generalised delta rule, S <- diag(e^w) S + b (a^T S) + k v^T, reading out o = S^T r. In the layer,
a = -kk and b = kk * a_gate, and r plays the part of the query. Unlike the Gated DeltaNet 1.3B, each block
also token-shifts its input (attention and FFN mix in the previous token), so a prompt prefilled in
segments must carry two shift states per layer as well as S.

  env      versions and GPUs
  kernels  fla's chunk / fused-recurrent RWKV-7 kernels (fp16 inputs) vs a float32 torch reference
  fp16     (loads the model in fp16, split over the visible GPUs by layer) PG19 perplexity by position up to 8K, largest |hidden| per block (fp16 max 65504), prefill speed
  split    prefill in segments (S + token-shift states injected) == one prefill; also without shift carry
  layout   the captured state's readout S^T r == the kernel's output
  passkey  base passkey 2K-16K; at 8K/16K also the oracle anchor (state right after the needle) fused
           into the question's readout, y = o + gamma * RMSmatch(S_anchor^T r), vs the pre-needle control
  headroom base model only, where does it fail? passkey 32K/64K, multikey and vartrack 8K-32K (the
           1.3B task generator), prefilled in exact segments so memory stays flat at any length
  oracle   upper bound for paging where the base fails (multikey 32K, passkey 40K-64K): the state right
           after the target needle fused into the question's readout at several gammas, vs the state
           right before it (control)

    python big_rwkv7.py --stages env,kernels,fp16,split,layout,passkey
"""
import argparse
import json
import math
import os
import random
import sys
import time
import traceback
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from big_baseline import KEY_WORDS, NOISE, first_number, recall_sample
from big_probe import HEAD, QUERY, rms_match

DEFAULT_MODEL = "fla-hub/rwkv7-7.2B-g0"
ALL_STAGES = ["env", "kernels", "fp16", "split", "layout", "passkey", "headroom", "oracle"]
CFG = {"fp16": {"len": 8192, "n_docs": 4, "bin": 1024},
       "passkey": {"lengths": [2048, 4096, 8192, 16384], "depths": [0.1, 0.5, 0.9], "per_depth": 2,
                   "oracle_lengths": [8192, 16384], "gamma": 0.5, "max_new": 12},
       # cheapest cells first, so a cut-short run still reports the short ones
       "headroom": {"cells": [["multikey", 8192], ["vartrack", 8192], ["multikey", 16384], ["vartrack", 16384],
                              ["passkey", 32768], ["multikey", 32768], ["vartrack", 32768], ["passkey", 65536]],
                    "depths": [0.1, 0.3, 0.5, 0.7, 0.9], "per_depth": 2, "block": 4096, "max_new": 12,
                    "multikey_needles": 4, "vartrack_hops": 4},
       # (name, anchor, gamma); anchors fused in every layer, during the question and the answer
       "oracle": {"cells": [["multikey", 32768], ["passkey", 40960], ["passkey", 49152], ["passkey", 65536]],
                  "depths": [0.1, 0.3, 0.5, 0.7, 0.9], "per_depth": 2, "block": 4096, "max_new": 12,
                  "multikey_needles": 4,
                  "conditions": [["base", None, 0.0], ["post_g0.25", "post", 0.25], ["post_g0.5", "post", 0.5],
                                 ["post_g1", "post", 1.0], ["pre_g0.5", "pre", 0.5]]}}
QUICK = {"fp16": {"len": 2048, "n_docs": 1, "bin": 512},
         "passkey": {"lengths": [2048], "depths": [0.5], "per_depth": 1, "oracle_lengths": [2048], "gamma": 0.5,
                     "max_new": 12},
         "headroom": {"cells": [["passkey", 4096], ["multikey", 4096], ["vartrack", 4096]], "depths": [0.5],
                      "per_depth": 1},
         "oracle": {"cells": [["passkey", 4096], ["multikey", 4096]], "depths": [0.5], "per_depth": 1}}


# --------------------------------------------------------------------------
# Kernel and token-shift wrappers: layer-aware state capture / injection and readout fusion
# --------------------------------------------------------------------------
# states / init: int layer -> S [B, H, K, V]; ("a", li) / ("f", li) -> attention / FFN token-shift state
P = SimpleNamespace(layer=None, states={}, init={}, anchors=None, gamma=0.0, layers=None,
                    post_hook=None)  # post_hook(li, o, state, kernel kwargs) -> o: used by big_pager_rwkv7.py


def readout(S, r):
    """S^T r for every token: S (B, H, K, V), r (B, T, H, K); the layer calls the kernel with scale 1."""
    return torch.einsum("bhkv,bthk->bthv", S, r)


def wrap_kernel(orig):
    def fn(*args, **kw):
        assert not args, "the RWKV-7 layer calls its kernels with keywords only"
        li = P.layer
        if li in P.init and kw.get("initial_state") is None:
            kw["initial_state"] = P.init[li].clone()        # the recurrent kernel may update it in place
            kw["output_final_state"] = True
        o, state = orig(**kw)
        if state is not None:
            P.states[li] = state.clone()
        if P.anchors is not None and (P.layers is None or li in P.layers):
            o32 = o.float()
            o = (o32 + P.gamma * rms_match(readout(P.anchors[li].float(), kw["r"].float()), o32)).to(o.dtype)
        if P.post_hook is not None:  # the pager (big_pager_rwkv7.py): observe the block, fuse anchors
            o = P.post_hook(li, o, state, kw)
        return o, state
    return fn


def wrap_shift(orig, tag):
    def fn(x, cu_seqlens=None, cache=None, output_cache=False, **kw):
        key = (tag, P.layer)
        if cache is None and key in P.init:
            cache = P.init[key].clone()
        out = orig(x, cu_seqlens, cache=cache, output_cache=True, **kw)
        delta, new = out if isinstance(out, tuple) else (out, None)
        if new is not None:
            P.states[key] = new.clone()
        return (delta, new) if output_cache else delta
    return fn


def install(model):
    import fla.layers.rwkv7 as att_mod
    import fla.models.rwkv7.modeling_rwkv7 as blk_mod
    for mod, names in ((att_mod, ("chunk_rwkv7", "fused_mul_recurrent_rwkv7")), (att_mod, ("token_shift",)),
                       (blk_mod, ("token_shift",))):
        for name in names:
            f = getattr(mod, name)
            if getattr(f, "_probe", False):
                continue
            w = wrap_kernel(f) if name != "token_shift" else wrap_shift(f, "a" if mod is att_mod else "f")
            w._probe = True
            setattr(mod, name, w)
    layers = [m for m in model.modules() if isinstance(m, att_mod.RWKV7Attention)]
    for m in layers:
        m.register_forward_pre_hook(lambda mod, args, idx=m.layer_idx: setattr(P, "layer", idx))
    return len(layers)


def reset():
    P.states, P.init, P.anchors, P.gamma, P.layers = {}, {}, None, 0.0, None


def recurrent_only(states):
    return {k: v for k, v in states.items() if isinstance(k, int)}


# --------------------------------------------------------------------------
# Model, prompts, segmented runs
# --------------------------------------------------------------------------
def load(name):
    from transformers import AutoTokenizer
    import fla  # noqa: F401  (registers the fla model classes)
    from fla.models import RWKV7Config, RWKV7ForCausalLM
    cfg = RWKV7Config.from_pretrained(name)
    n, L = max(1, torch.cuda.device_count()), cfg.num_hidden_layers
    dm = {"model.embeddings": 0, "model.norm": n - 1, "lm_head": n - 1}
    dm.update({f"model.layers.{i}": min(n - 1, i * n // L) for i in range(L)})
    model = RWKV7ForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map=dm).eval()
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    return model, tok, dm


def enc(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def prefix(tok):
    """RWKV prompts are not usually given a BOS; use one only if the tokenizer adds it by itself."""
    ids = tok("a")["input_ids"]
    return ids[:1] if len(ids) > 1 and ids[0] == tok.bos_token_id else []


def passkey_prompt(tok, length, depth, rng):
    """Needle in the usual noise haystack, assembled from separately tokenized pieces so the needle and
    question spans are exact (the RWKV tokenizer has no offset mapping). Returns ids, the number, and
    (needle start, needle end, question start)."""
    num = str(rng.randint(10000, 99999))
    head, noise, query = enc(tok, HEAD), enc(tok, NOISE), enc(tok, QUERY)
    needle = enc(tok, f"The pass key is {num}. Remember it. {num} is the pass key. ")
    pre = prefix(tok) + head
    n = max(1, (length - len(pre) - len(needle) - len(query)) // len(noise))
    cut = min(n, int(round(depth * n)))
    ids = pre + noise * cut
    p0 = len(ids)
    ids += needle
    p1 = len(ids)
    ids += noise * (n - cut)
    pq = len(ids)
    return ids + query, num, (p0, p1, pq)


def oracle_prompt(task, tok, length, depth, rng, c):
    """passkey or multikey (recall_sample's needles and query) assembled from separately tokenized
    pieces, so the target needle's span is exact. Returns ids, the answer, (target start, target end,
    question start)."""
    if task == "passkey":
        num = str(rng.randint(10000, 99999))
        needles = [(depth, f"The pass key is {num}. Remember it. {num} is the pass key. ", True)]
        query = QUERY
    else:
        keys = rng.sample(KEY_WORDS, c["multikey_needles"])
        nums = [str(rng.randint(1000000, 9999999)) for _ in keys]
        pos = sorted(rng.uniform(0.05, 0.95) for _ in keys)
        target = rng.randrange(len(keys))
        pos[target] = depth
        needles = [(p, f"One of the special magic numbers for {kw} is: {n}. ", j == target)
                   for j, (p, kw, n) in enumerate(zip(pos, keys, nums))]
        num = nums[target]
        query = (f"\nWhat is the special magic number for {keys[target]} mentioned in the provided text? "
                 f"The special magic number for {keys[target]} mentioned in the provided text is")
    noise, q = enc(tok, NOISE), enc(tok, query)
    nd = [(p, enc(tok, t), tgt) for p, t, tgt in needles]
    ids = prefix(tok) + enc(tok, HEAD)
    n = max(1, (length - len(ids) - sum(len(x) for _, x, _ in nd) - len(q)) // len(noise))
    at = sorted((min(n, int(round(p * n))), j) for j, (p, _, _) in enumerate(nd))
    span, k = None, 0
    for i in range(n + 1):
        while k < len(at) and at[k][0] == i:
            _, x, tgt = nd[at[k][1]]
            if tgt:
                span = (len(ids), len(ids) + len(x))
            ids += x
            k += 1
        if i < n:
            ids += noise
    return ids + q, num, (*span, len(ids))


@torch.no_grad()
def run_segment(model, ids, init=None):
    """Prefill one segment continuing from `init` (S and token-shift states per layer); returns the last
    hidden state, the cache for decoding, and every captured state."""
    P.states, P.init = {}, dict(init or {})
    out = model.model(input_ids=torch.tensor([ids], device="cuda:0"), use_cache=True)
    P.init = {}
    return out.last_hidden_state, out.past_key_values, dict(P.states)


@torch.no_grad()
def decode(model, h, pkv, max_new):
    toks = []
    for _ in range(max_new):
        nxt = model.lm_head(h[:, -1:]).argmax(-1)
        toks.append(int(nxt))
        out = model.model(input_ids=nxt.to("cuda:0"), past_key_values=pkv, use_cache=True)
        h, pkv = out.last_hidden_state, out.past_key_values
    return toks


def pg19(tok, n_tokens, n_docs):
    from datasets import load_dataset
    docs = []
    for row in load_dataset("emozilla/pg19-test", split="test", streaming=True):
        ids = enc(tok, row["text"][: n_tokens * 8])
        if len(ids) >= n_tokens:
            docs.append(prefix(tok) + ids[:n_tokens])
        if len(docs) >= n_docs:
            break
    return docs


def ref_rwkv7(r, w, k, v, a, b, s0):
    """float32 reference, fla layout: S_t = diag(e^w_t) S + b_t (a_t^T S) + k_t v_t^T (a, b act on the
    old S), o_t = S_t^T r_t."""
    r, w, k, v, a, b = (x.float() for x in (r, w, k, v, a, b))
    S, out = s0.float().clone(), []
    for t in range(r.shape[1]):
        sa = torch.einsum("bhk,bhkv->bhv", a[:, t], S)
        S = S * w[:, t].exp()[..., None] + b[:, t][..., None] * sa[:, :, None] + k[:, t][..., None] * v[:, t][:, :, None]
        out.append(torch.einsum("bhk,bhkv->bhv", r[:, t], S))
    return torch.stack(out, 1), S


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def log(ctx, event, **kw):
    with open(ctx.log_path, "a") as f:
        f.write(json.dumps({"event": event, "time": time.time(), **kw}) + "\n")


def ensure_model(ctx):
    if ctx.model is None:
        t0 = time.perf_counter()
        ctx.model, ctx.tok, ctx.device_map = load(ctx.args.model)
        ctx.n_layers = install(ctx.model)
        mem = {i: torch.cuda.memory_allocated(i) / 2 ** 30 for i in range(torch.cuda.device_count())}
        print(f"[load] {ctx.args.model} fp16, {ctx.n_layers} RWKV-7 layers wrapped, {time.perf_counter() - t0:.0f}s; "
              f"weights GB per GPU {({i: round(m, 2) for i, m in mem.items()})}; prefix {prefix(ctx.tok)}", flush=True)
        log(ctx, "load", model=ctx.args.model, n_layers=ctx.n_layers, gb_per_gpu=mem, prefix=prefix(ctx.tok),
            bos=ctx.tok.bos_token_id, load_s=time.perf_counter() - t0)
    return ctx.model, ctx.tok


def stage_env(ctx):
    import transformers
    import fla
    info = {"torch": torch.__version__, "transformers": transformers.__version__, "fla": fla.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "gpu_gb": [torch.cuda.get_device_properties(i).total_memory / 2 ** 30 for i in range(torch.cuda.device_count())]}
    print(f"[env] {info}", flush=True)
    log(ctx, "env", **info)


@torch.no_grad()
def stage_kernels(ctx):
    from fla.ops.rwkv7 import chunk_rwkv7, fused_mul_recurrent_rwkv7, fused_recurrent_rwkv7
    g = torch.Generator().manual_seed(0)
    H, K, res = 4, 64, {}

    def inputs(T):
        kk = F.normalize(torch.randn(1, T, H, K, generator=g), dim=-1)
        ag = torch.rand(1, T, H, K, generator=g)
        x = dict(r=torch.randn(1, T, H, K, generator=g), w=-0.6065306597126334 * torch.rand(1, T, H, K, generator=g),
                 k=torch.randn(1, T, H, K, generator=g) * 0.3, v=torch.randn(1, T, H, K, generator=g), kk=kk, ag=ag)
        return {n: t.cuda().half() for n, t in x.items()}

    for name, T in (("chunk_rwkv7", 300), ("fused_recurrent_rwkv7", 40), ("fused_mul_recurrent_rwkv7", 40)):
        x = inputs(T)
        s0 = (torch.randn(1, H, K, K, generator=g) * 0.1).cuda()
        a, b = -x["kk"], x["kk"] * x["ag"]
        ref_o, ref_s = ref_rwkv7(x["r"], x["w"], x["k"], x["v"], a, b, s0)
        try:
            base = dict(r=x["r"], w=x["w"], k=x["k"], v=x["v"], scale=1.0, initial_state=s0.clone(), output_final_state=True)
            if name == "chunk_rwkv7":
                o, s = chunk_rwkv7(**base, a=a, b=b, safe_gate=True, lower_bound=-0.6065306597126334, chunk_size=64)
            elif name == "fused_recurrent_rwkv7":
                o, s = fused_recurrent_rwkv7(**base, a=a, b=b)
            else:
                o, s = fused_mul_recurrent_rwkv7(**base, kk=x["kk"], a=x["ag"])
            eo = ((o.float() - ref_o).abs().max() / ref_o.abs().max()).item()
            es = ((s.float() - ref_s).abs().max() / ref_s.abs().max()).item()
            res[name] = {"rel_out": eo, "rel_state": es, "ok": bool(math.isfinite(eo) and eo < 2e-2 and es < 2e-2)}
        except Exception as e:
            res[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}", "ok": False}
        print(f"[kernels] {name} T={T}: {res[name]}", flush=True)
    log(ctx, "kernels", results=res)
    if not all(v["ok"] for v in res.values()):
        raise RuntimeError("an RWKV-7 kernel disagrees with the reference on this GPU")


@torch.no_grad()
def stage_fp16(ctx):
    model, tok = ensure_model(ctx)
    C = ctx.cfg["fp16"]
    docs = pg19(tok, C["len"] + 1, C["n_docs"])
    peak = {}
    hooks = [blk.register_forward_hook(lambda m, i, o, li=li: peak.__setitem__(
        li, max(peak.get(li, 0.0), o[0].float().abs().max().item()))) for li, blk in enumerate(model.model.layers)]
    nll, times, nonfinite = [], [], 0
    try:
        for d in docs:
            reset()
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            h = model.model(input_ids=torch.tensor([d[:-1]], device="cuda:0"), use_cache=False).last_hidden_state
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            tgt = torch.tensor(d[1:], device=h.device)
            parts = []
            for s in range(0, h.shape[1], 1024):
                lg = model.lm_head(h[:, s:s + 1024]).float()[0]
                nonfinite += int((~torch.isfinite(lg)).any().item())
                parts.append(F.cross_entropy(lg, tgt[s:s + lg.shape[0]], reduction="none"))
            nll.append(torch.cat(parts).cpu())
    finally:
        for hk in hooks:
            hk.remove()
    t = torch.stack(nll)
    by_pos = {f"{s}-{s + C['bin']}": math.exp(t[:, s:s + C["bin"]].mean().item()) for s in range(0, t.shape[1], C["bin"])}
    mem = {i: torch.cuda.max_memory_allocated(i) / 2 ** 30 for i in range(torch.cuda.device_count())}
    res = {"ppl": math.exp(t.mean().item()), "by_position": by_pos, "nonfinite_logit_chunks": nonfinite,
           "max_abs_hidden": {str(k): v for k, v in sorted(peak.items())}, "max_abs_hidden_all": max(peak.values()),
           "prefill_s": times, "tok_s": C["len"] / (sorted(times)[len(times) // 2]), "peak_gb_per_gpu": mem}
    print(f"[fp16] PG19 {C['n_docs']} x {C['len']}: ppl {res['ppl']:.3f}, non-finite logit chunks {nonfinite}, "
          f"max |hidden| {res['max_abs_hidden_all']:.0f} (fp16 max 65504); by position "
          + " ".join(f"{k}:{v:.2f}" for k, v in by_pos.items())
          + f" | prefill {res['tok_s']:.0f} tok/s, peak GB {({i: round(m, 2) for i, m in mem.items()})}", flush=True)
    log(ctx, "fp16", **res)
    if nonfinite or not math.isfinite(res["ppl"]) or res["ppl"] > 100:
        raise RuntimeError("fp16 inference is not sane on this model")


@torch.no_grad()
def stage_split(ctx):
    model, tok = ensure_model(ctx)
    ids = pg19(tok, 3001, 1)[0][:3000]
    cuts = [0, 1000, 1037, 3000]  # the 37-token segment runs the fused-recurrent kernel (< 64 tokens)
    reset()
    h_full, pkv, s_full = run_segment(model, ids)
    gen_full = decode(model, h_full, pkv, 16)
    res = {}
    for carry_shift in (True, False):
        reset()
        st = {}
        for a, b in zip(cuts[:-1], cuts[1:]):
            h, pkv, new = run_segment(model, ids[a:b], st if carry_shift else recurrent_only(st))
            st = new
        gen = decode(model, h, pkv, 16)
        eh = ((h[:, -1].float() - h_full[:, -1].float()).abs().max() / h_full[:, -1].float().abs().max()).item()
        es = max(((st[li].float() - s_full[li].float()).abs().max() / s_full[li].float().abs().max()).item()
                 for li in range(ctx.n_layers))
        res["with_shift" if carry_shift else "state_only"] = {"rel_hidden": eh, "max_rel_state": es,
                                                              "same_greedy": gen == gen_full}
        print(f"[split] carry token shift {carry_shift}: last hidden rel err {eh:.2e}, max state rel err {es:.2e}, "
              f"same 16 greedy tokens {gen == gen_full}", flush=True)
    log(ctx, "split", results=res, n_states=len(s_full))
    w = res["with_shift"]
    if not (w["rel_hidden"] < 5e-2 and w["max_rel_state"] < 5e-2):
        raise RuntimeError("segmented prefill does not reproduce the full prefill")


@torch.no_grad()
def stage_layout(ctx):
    """Run one more token with a no-op update (w = 0, k = v = 0, kk = 0): S is unchanged, so the kernel's
    output must equal readout(S, r) for the state captured from the prompt."""
    from fla.ops.rwkv7 import fused_mul_recurrent_rwkv7
    model, tok = ensure_model(ctx)
    reset()
    _, _, st = run_segment(model, pg19(tok, 1025, 1)[0][:1024])
    res = {}
    for li in (0, ctx.n_layers // 2, ctx.n_layers - 1):
        S = st[li]
        B, H, K, V = S.shape
        g = torch.Generator().manual_seed(li)
        r = torch.randn(B, 1, H, K, generator=g).to(S.device, torch.float16)
        z = torch.zeros_like(r)
        o, _ = fused_mul_recurrent_rwkv7(r=r, w=z, k=z, v=torch.zeros(B, 1, H, V, device=S.device, dtype=r.dtype),
                                         kk=z, a=z, scale=1.0, initial_state=S.clone(), output_final_state=True)
        mine, alt = readout(S.float(), r.float()), torch.einsum("bhvk,bthk->bthv", S.float(), r.float())
        n = o.float().abs().max()
        res[li] = {"rel_err_kv": ((o.float() - mine).abs().max() / n).item(),
                   "rel_err_vk": ((o.float() - alt).abs().max() / n).item(), "shape": list(S.shape)}
        print(f"[layout] layer {li}: state {list(S.shape)}; readout rel err as [K,V] {res[li]['rel_err_kv']:.2e}, "
              f"as [V,K] {res[li]['rel_err_vk']:.2e}", flush=True)
    log(ctx, "layout", results={str(k): v for k, v in res.items()})
    if not all(v["rel_err_kv"] < 2e-2 for v in res.values()):
        raise RuntimeError("captured state is not in the [K, V] layout the readout assumes")


@torch.no_grad()
def stage_passkey(ctx):
    model, tok = ensure_model(ctx)
    C = ctx.cfg["passkey"]
    for L in C["lengths"]:
        t0, rows = time.perf_counter(), []
        for d in C["depths"]:
            for i in range(C["per_depth"]):
                ids, num, (p0, p1, pq) = passkey_prompt(tok, L, d, random.Random(f"rwkv7-passkey-{L}-{d}-{i}"))
                reset()
                _, _, s_pre = run_segment(model, ids[:p0])
                _, _, s_post = run_segment(model, ids[p0:p1], s_pre)
                _, _, s_end = run_segment(model, ids[p1:pq], s_post)
                conds = {"base": None}
                if L in C["oracle_lengths"]:
                    conds.update(post=recurrent_only(s_post), pre=recurrent_only(s_pre))
                row = {"depth": d, "i": i, "tokens": len(ids)}
                for name, anc in conds.items():
                    P.anchors, P.gamma = anc, C["gamma"]
                    try:  # fusion stays on while decoding the answer
                        h, pkv, _ = run_segment(model, ids[pq:], s_end)
                        out = tok.decode(decode(model, h, pkv, C["max_new"]))
                    finally:
                        P.anchors = None
                    row[name] = int(first_number(out) == num)
                    row[name + "_out"] = out
                rows.append(row)
        acc = {n: sum(r[n] for r in rows) / len(rows) for n in rows[0] if n in ("base", "post", "pre")}
        print(f"[passkey] L={L} ({rows[0]['tokens']} tokens): " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items())
              + f"  (n={len(rows)}, {time.perf_counter() - t0:.0f}s)", flush=True)
        log(ctx, "passkey", length=L, acc=acc, rows=rows, gamma=C["gamma"], wall_s=time.perf_counter() - t0)


@torch.no_grad()
def stage_headroom(ctx):
    model, tok = ensure_model(ctx)
    C = ctx.cfg["headroom"]
    for task, L in C["cells"]:
        t0, rows = time.perf_counter(), []
        for d in C["depths"]:
            for i in range(C["per_depth"]):
                ids, num = recall_sample(task, tok, L, d, random.Random(f"rwkv7-headroom-{task}-{L}-{d}-{i}"), C)
                ids = prefix(tok) + ids[1:]  # recall_sample starts with the BOS id; RWKV prompts do not
                reset()
                st = {}
                for s in range(0, len(ids), C["block"]):
                    h, pkv, st = run_segment(model, ids[s:s + C["block"]], st)
                out = tok.decode(decode(model, h, pkv, C["max_new"]))
                rows.append({"depth": d, "i": i, "tokens": len(ids), "ok": int(first_number(out) == num),
                             "num": num, "out": out})
        acc = sum(r["ok"] for r in rows) / len(rows)
        by_depth = {str(d): sum(r["ok"] for r in rows if r["depth"] == d) / sum(r["depth"] == d for r in rows)
                    for d in C["depths"]}
        print(f"[headroom] {task} L={L} ({rows[0]['tokens']} tokens): base {acc:.2f}; by depth "
              + " ".join(f"{d}:{a:.2f}" for d, a in by_depth.items()) + f"  (n={len(rows)}, {time.perf_counter() - t0:.0f}s)",
              flush=True)
        log(ctx, "headroom", task=task, length=L, acc=acc, by_depth=by_depth, rows=rows, wall_s=time.perf_counter() - t0)


@torch.no_grad()
def stage_oracle(ctx):
    model, tok = ensure_model(ctx)
    C = ctx.cfg["oracle"]
    names = [c[0] for c in C["conditions"]]
    for cell in C["cells"]:
        # [task, length] or [task, length, needles] (multikey with more needles)
        task, L = cell[:2]
        c = {**C, "multikey_needles": cell[2] if len(cell) > 2 else C["multikey_needles"]}
        seed = f"rwkv7-oracle-{task}-{L}-" if len(cell) == 2 else f"rwkv7-oracle-{task}{c['multikey_needles']}-{L}-"
        t0, rows = time.perf_counter(), []
        for d in C["depths"]:
            for i in range(C["per_depth"]):
                if C.get("prompts") and [d, i] not in C["prompts"]:
                    continue
                ids, num, (p0, p1, pq) = oracle_prompt(task, tok, L, d, random.Random(f"{seed}{d}-{i}"), c)
                cuts = sorted({p0, p1, pq} | set(range(0, pq, C["block"])))
                reset()
                st, keep = {}, {}
                for a, b in zip(cuts, cuts[1:]):
                    _, _, st = run_segment(model, ids[a:b], st)
                    if b == p0:
                        keep["pre"] = recurrent_only(st)
                    if b == p1:
                        keep["post"] = recurrent_only(st)
                row = {"depth": d, "i": i, "tokens": len(ids), "num": num, "span": [p0, p1, pq]}
                for name, anchor, gamma, *lay in C["conditions"]:
                    # optional 4th field: fuse only in the lower ("lo") or upper ("hi") half of the layers, or in
                    # an explicit list of layer indices
                    half = ctx.n_layers // 2
                    if lay and isinstance(lay[0], list):
                        P.layers = set(lay[0])
                    else:
                        P.layers = {"lo": set(range(half)), "hi": set(range(half, ctx.n_layers))}.get(lay[0]) if lay else None
                    P.anchors, P.gamma = (keep[anchor] if anchor else None), gamma
                    try:  # fusion stays on while decoding the answer
                        h, pkv, _ = run_segment(model, ids[pq:], st)
                        out = tok.decode(decode(model, h, pkv, C["max_new"]))
                    finally:
                        P.anchors, P.layers = None, None
                    row[name], row[name + "_out"] = int(first_number(out) == num), out
                rows.append(row)
                # a 128K prompt takes minutes: keep every row even if the session dies mid-cell
                log(ctx, "oracle_row", task=task, needles=c["multikey_needles"], length=L, **row)
                print(f"    [{len(rows)}] d={d} i={i} want {num}: " + " ".join(f"{n}={row[n]}" for n in names), flush=True)
        acc = {n: sum(r[n] for r in rows) / len(rows) for n in names}
        by_depth = {n: {str(d): sum(r[n] for r in rows if r["depth"] == d) / sum(r["depth"] == d for r in rows)
                        for d in C["depths"] if any(r["depth"] == d for r in rows)} for n in names}
        print(f"[oracle] {task}{'' if len(cell) == 2 else c['multikey_needles']} L={L} ({rows[0]['tokens']} tokens): " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items())
              + f"  (n={len(rows)}, {time.perf_counter() - t0:.0f}s)", flush=True)
        log(ctx, "oracle", task=task, needles=c["multikey_needles"], length=L, acc=acc, by_depth=by_depth, rows=rows, conditions=C["conditions"],
            wall_s=time.perf_counter() - t0)


STAGES = {"env": stage_env, "kernels": stage_kernels, "fp16": stage_fp16, "split": stage_split,
          "layout": stage_layout, "passkey": stage_passkey, "headroom": stage_headroom,
          "oracle": stage_oracle}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default=",".join(ALL_STAGES))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="rwkv7_out")
    ap.add_argument("--oracle-cells", help='JSON list of oracle cells, e.g. [["multikey", 32768, 16]]')
    ap.add_argument("--oracle-conditions", help='JSON list of [name, "post"|"pre"|null, gamma(, "lo"|"hi")]')
    ap.add_argument("--per-depth", type=int, help="oracle prompts per depth (default 2, i.e. n=10)")
    ap.add_argument("--oracle-prompts", help="JSON list of [depth, i]: run only these prompts (e.g. the ones the anchor rescued)")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    cfg = {k: {**v, **QUICK.get(k, {})} if args.quick else dict(v) for k, v in CFG.items()}
    if args.oracle_cells:
        cfg["oracle"]["cells"] = json.loads(args.oracle_cells)
    if args.oracle_conditions:
        cfg["oracle"]["conditions"] = json.loads(args.oracle_conditions)
    if args.per_depth:
        cfg["oracle"]["per_depth"] = args.per_depth
    if args.oracle_prompts:
        cfg["oracle"]["prompts"] = json.loads(args.oracle_prompts)
    ctx = SimpleNamespace(args=args, cfg=cfg, model=None, tok=None, n_layers=None, device_map=None,
                          log_path=os.path.join(args.out, ("smoke_quick" if args.quick else "smoke") +
                                                 (f"_{args.stages}" if args.stages in ("headroom", "oracle") else "") + ".jsonl"))
    failed = []
    for s in args.stages.split(","):
        print(f"\n===== stage: {s} =====", flush=True)
        try:
            STAGES[s](ctx)
        except Exception as e:
            traceback.print_exc()
            failed.append(s)
            log(ctx, "stage_failed", stage=s, error=f"{type(e).__name__}: {e}")
            if s in ("env",):
                break
    print(f"\n[main] done. failed stages: {', '.join(failed) or 'none'}. log: {ctx.log_path}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
