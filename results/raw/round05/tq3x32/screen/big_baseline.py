"""Baseline benchmarks for a ~1.3B pretrained Gated DeltaNet on a Colab T4, before any paging.

Model: linear-moe-hub/Gated-Deltanet-1.3B (24 layers, 4 heads x 256, no short conv, trained at
2,048 tokens on 100B SlimPajama tokens, Llama tokenizer). Everything here runs the unmodified
model, so later vSSM-Pager runs can be compared against exactly these numbers: same prompts,
seeds, lengths and dtype. Contexts past 2,048 tokens are extrapolation for this model.

Stages (resumable; every result is one JSONL record, finished runs are skipped by config hash):
  env      GPU and versions; fla kernels at head_dim 256 checked against a PyTorch reference
           (a kernel that fails or disagrees is replaced by the reference, and that is logged)
  load     load the checkpoint, log missing/unexpected keys, pick FP16 or FP32 (T4 has no BF16)
  ppl      long-document perplexity by position (PG19 test books), contexts up to 16K
  recall   RULER-style synthetic recall over noise haystacks: passkey, multi-key needle,
           variable tracking; greedy decoding, exact match of the number
  speed    prefill and decode tokens/s and peak VRAM per context length
  summary  markdown tables + plots from the log

Colab: mount Drive in the notebook first, then
    !cd /content/vssm_pager && python big_baseline.py --quick      # ~15 min smoke test
    !cd /content/vssm_pager && python big_baseline.py              # full baseline
"""
import argparse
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

from logger import JSONLLogger, output_dir, read_jsonl, run_key

VERSION = 2  # 2: vartrack has a distractor chain; speed has a warm-up; ppl run keys fixed
DEFAULT_MODEL = "linear-moe-hub/Gated-Deltanet-1.3B"
ALL_STAGES = ["env", "load", "ppl", "recall", "speed", "summary"]
NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
KEY_WORDS = ["apple", "river", "candle", "violet", "harbor", "falcon", "marble", "lantern", "meadow", "copper",
             "glacier", "orchid", "saddle", "thunder", "willow", "canyon", "ember", "pepper", "quartz", "sparrow"]
VAR_NAMES = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "JJJ", "KKK", "MMM", "NNN"]


def make_config(quick):
    cfg = {
        "seed": 0,
        "ppl": {"ctx": [2048, 4096, 8192, 16384], "n_docs": 8, "bin": 1024, "chunk": 2048},
        "recall": {"tasks": ["passkey", "multikey", "vartrack"], "lengths": [1024, 2048, 4096, 8192, 16384],
                   "depths": [0.1, 0.3, 0.5, 0.7, 0.9], "per_depth": 4, "max_new": 12,
                   "multikey_needles": 4, "vartrack_hops": 4},
        "speed": {"lengths": [2048, 4096, 8192, 16384], "decode_tokens": 64, "reps": 2},
    }
    if quick:
        cfg["ppl"].update(ctx=[2048, 4096], n_docs=2)
        cfg["recall"].update(lengths=[1024, 2048, 4096], depths=[0.25, 0.75], per_depth=2)
        cfg["speed"].update(lengths=[2048, 4096], reps=1)
    return cfg


# --------------------------------------------------------------------------
# PyTorch reference for fla's gated delta rule (same signature as the layer's call)
# --------------------------------------------------------------------------
def ref_gated_delta_rule(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
                         use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False,
                         use_gate_in_kernel=False, A_log=None, dt_bias=None, state_v_first=False,
                         allow_neg_eigval=False, cu_seqlens=None, **_):
    """Recurrent gated delta rule in FP32 with fla's input conventions.

    q, k: (B, T, H, K); v: (B, T, H, V); g, beta: (B, T, H). With use_gate_in_kernel, g is the
    raw a_proj output and the decay is -exp(A_log) * softplus(g + dt_bias). States are (V, K) per
    head when state_v_first, else (K, V). Returns (o, final state or None).
    """
    if cu_seqlens is not None:
        raise NotImplementedError("reference scan does not support variable-length batches")
    B, T, H, K = k.shape
    V = v.shape[-1]
    dtype = q.dtype
    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    if use_qk_l2norm_in_kernel:
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    if use_beta_sigmoid_in_kernel:
        beta = beta.sigmoid()
    if allow_neg_eigval:
        beta = beta * 2
    if use_gate_in_kernel:
        g = -A_log.float().exp() * F.softplus(g + dt_bias.float())
    scale = K ** -0.5 if scale is None else scale
    if initial_state is None:
        S = q.new_zeros(B, H, V, K)
    else:
        S = initial_state.float() if state_v_first else initial_state.float().transpose(-1, -2)
    a = g.exp()
    outs = []
    for t in range(T):
        S = S * a[:, t, :, None, None]
        e = v[:, t] - torch.einsum("bhvk,bhk->bhv", S, k[:, t])
        S = S + torch.einsum("bhv,bhk->bhvk", beta[:, t, :, None] * e, k[:, t])
        outs.append(torch.einsum("bhvk,bhk->bhv", S, q[:, t]) * scale)
    o = torch.stack(outs, 1).to(dtype)
    final = None
    if output_final_state:
        final = S if state_v_first else S.transpose(-1, -2).contiguous()
    return o, final


def check_kernels(device, H=4, K=256, V=256):
    """Validate fla's chunk and fused-recurrent kernels at this model's head size; patch the layer
    module to the reference for any kernel that errors or disagrees. Returns a status dict."""
    import fla.layers.gated_deltanet as gdn_mod
    status = {}
    g = torch.Generator().manual_seed(0)

    def inputs(T):
        return dict(q=torch.randn(1, T, H, K, generator=g), k=torch.randn(1, T, H, K, generator=g),
                    v=torch.randn(1, T, H, V, generator=g) * 0.5, g=torch.randn(1, T, H, generator=g),
                    beta=torch.randn(1, T, H, generator=g))

    A_log = torch.log(torch.empty(H).uniform_(1, 16, generator=g)).to(device)
    dt_bias = (torch.rand(H, generator=g) * 0.1).to(device)
    flags = dict(use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, use_gate_in_kernel=True,
                 A_log=A_log, dt_bias=dt_bias, state_v_first=True, output_final_state=True)
    for name, T in (("chunk_gated_delta_rule", 300), ("fused_recurrent_gated_delta_rule", 24)):
        x = {n: t.to(device).half() for n, t in inputs(T).items()}
        s0 = (torch.randn(1, H, V, K, generator=g) * 0.1).to(device)
        ref_o, ref_s = ref_gated_delta_rule(**x, initial_state=s0, **flags)
        try:
            o, s = getattr(gdn_mod, name)(**x, initial_state=s0, **flags)
            err_o = ((o.float() - ref_o.float()).abs().max() / ref_o.float().abs().max()).item()
            err_s = ((s.float() - ref_s).abs().max() / ref_s.abs().max()).item()
            ok = math.isfinite(err_o) and err_o < 2e-2 and err_s < 2e-2
            status[name] = f"fla ok (rel out {err_o:.1e}, state {err_s:.1e})" if ok else \
                f"fla MISMATCH (rel out {err_o:.2g}, state {err_s:.2g}) -> torch reference"
        except Exception as e:
            ok = False
            status[name] = f"fla FAILED ({type(e).__name__}: {str(e)[:160]}) -> torch reference"
        if not ok:
            setattr(gdn_mod, name, ref_gated_delta_rule)
    return status


# --------------------------------------------------------------------------
# Model helpers
# --------------------------------------------------------------------------
def convert_legacy_state_dict(sd, target):
    """Map a checkpoint saved by fla of Dec 2024 (commit d611adaa6c) onto current fla modules.

    - `attn.D` was created but never used in that version's forward: dropped.
    - The MLP fused gate and up projections into one `gate_proj` of 2 * intermediate rows and
      computed `gate, up = x.chunk(2, -1); silu(gate) * up`: split into `gate_proj` (first half)
      and `up_proj` (second half).
    Returns (converted dict, list of what was changed).
    """
    out, notes = {}, []
    for k, w in sd.items():
        if k.endswith(".attn.D"):
            notes.append("dropped unused attn.D")
            continue
        if k.endswith(".mlp.gate_proj.weight") and k in target and w.shape[0] == 2 * target[k].shape[0]:
            gate, up = w.chunk(2, dim=0)
            out[k], out[k.replace("gate_proj", "up_proj")] = gate, up
            notes.append("split fused mlp.gate_proj into gate_proj + up_proj")
            continue
        out[k] = w
    return out, sorted(set(notes))


def load_model(name, dtype, device):
    """Build the model from its config with current fla, then load the checkpoint after converting
    the legacy layout. Any weight still missing afterwards is an error: it would stay random."""
    import fla  # noqa: F401  (registers the fla architectures with transformers' Auto classes)
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name))
    target = model.state_dict()
    sd, notes = convert_legacy_state_dict(load_file(hf_hub_download(name, "model.safetensors")), target)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if getattr(model.config, "tie_word_embeddings", False):
        model.tie_weights()
        missing = [k for k in missing if k != "lm_head.weight"]
    if missing:
        raise RuntimeError(f"weights missing after legacy conversion (would stay random): {missing[:6]}")
    info = {"missing_keys": list(missing), "unexpected_keys": list(unexpected), "conversions": notes}
    return model.to(device=device, dtype=dtype).eval(), tok, info


@torch.no_grad()
def hidden_states(model, ids, **kw):
    out = model.model(input_ids=ids, **kw)
    return out.last_hidden_state, getattr(out, "past_key_values", None)


@torch.no_grad()
def token_nll(model, ids, chunk):
    """Per-position NLL of ids[1:] given the prefix; logits are computed chunk by chunk, so a 16K
    context never materializes a (T, 32000) FP32 logits tensor."""
    h, _ = hidden_states(model, ids[:, :-1])
    nll = []
    for s in range(0, h.shape[1], chunk):
        logits = model.lm_head(h[:, s:s + chunk]).float()
        nll.append(F.cross_entropy(logits[0], ids[0, s + 1:s + 1 + logits.shape[1]], reduction="none"))
    return torch.cat(nll)


@torch.no_grad()
def greedy(model, ids, max_new):
    h, pkv = hidden_states(model, ids, use_cache=True)
    toks = []
    for _ in range(max_new):
        nxt = model.lm_head(h[:, -1:]).argmax(-1)
        toks.append(int(nxt))
        h, pkv = hidden_states(model, nxt, past_key_values=pkv, use_cache=True)
    return toks


def pick_dtype(name, device, want, logger):
    """T4 has no BF16 math. Use FP16 unless it overflows or drifts from FP32 on a real sample."""
    if want in ("fp16", "fp32"):
        return torch.float16 if want == "fp16" else torch.float32, {"forced": want}
    model, tok, _ = load_model(name, torch.float32, device)
    ids = torch.tensor([[tok.bos_token_id] + tok(NOISE * 60, add_special_tokens=False)["input_ids"][:1023]],
                       device=device)
    ref = token_nll(model, ids, 512)
    model = model.half()
    got = token_nll(model, ids, 512)
    del model
    torch.cuda.empty_cache()
    finite = bool(torch.isfinite(got).all())
    diff = (got - ref).abs().mean().item() if finite else float("inf")
    use16 = finite and diff < 0.05
    info = {"fp32_mean_nll": ref.mean().item(), "fp16_mean_nll": got.mean().item() if finite else None,
            "mean_abs_nll_diff": diff, "chosen": "fp16" if use16 else "fp32"}
    logger.log("dtype_check", **info)
    return (torch.float16 if use16 else torch.float32), info


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def long_documents(tok, min_tokens, n, cache):
    """PG19 test books (long, public domain), falling back to WikiText-103 test articles joined."""
    path = os.path.join(cache, f"pg19_ids_{min_tokens}_{n}.pt")
    if os.path.exists(path):
        return torch.load(path)
    from datasets import load_dataset
    docs, source = [], None
    for repo, split in (("emozilla/pg19-test", "test"), ("deepmind/pg19", "test")):
        try:
            ds = load_dataset(repo, split=split, streaming=True)
            for row in ds:
                ids = tok(row["text"][: min_tokens * 8], add_special_tokens=False)["input_ids"]
                if len(ids) >= min_tokens:
                    docs.append(torch.tensor([tok.bos_token_id] + ids[:min_tokens], dtype=torch.int32))
                if len(docs) >= n:
                    break
            source = repo
            if len(docs) >= n:
                break
        except Exception as e:
            print(f"[ppl] {repo} unavailable ({type(e).__name__}); trying the next source", flush=True)
            docs = []
    if len(docs) < n:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        ids = tok("\n".join(ds["text"]), add_special_tokens=False)["input_ids"]
        docs = [torch.tensor([tok.bos_token_id] + ids[i * min_tokens:(i + 1) * min_tokens], dtype=torch.int32)
                for i in range(min(n, len(ids) // min_tokens))]
        source = "wikitext-103 test (concatenated)"
    out = {"docs": docs, "source": source}
    torch.save(out, path)
    return out


def recall_sample(task, tok, length, depth, rng, c):
    """One RULER-style prompt of about `length` tokens: needle(s) in a noise haystack, then a query
    that the base model answers by continuing the text. Returns (token ids, expected number)."""
    if task == "passkey":
        num = str(rng.randint(10000, 99999))
        needles = [(depth, f"The pass key is {num}. Remember it. {num} is the pass key. ")]
        query = "\nWhat is the pass key? The pass key is"
    elif task == "multikey":
        keys = rng.sample(KEY_WORDS, c["multikey_needles"])
        nums = [str(rng.randint(1000000, 9999999)) for _ in keys]
        pos = sorted(rng.uniform(0.05, 0.95) for _ in keys)
        target = rng.randrange(len(keys))
        pos[target] = depth  # the queried needle sits at the requested depth; the others are distractors
        needles = [(p, f"One of the special magic numbers for {kw} is: {n}. ") for p, kw, n in zip(pos, keys, nums)]
        num = nums[target]
        query = (f"\nWhat is the special magic number for {keys[target]} mentioned in the provided text? "
                 f"The special magic number for {keys[target]} mentioned in the provided text is")
    elif task == "vartrack":
        # a target chain VAR A = n, VAR B = VAR A, ... plus a distractor chain with another number, so the
        # answer is not simply "the only number in the context" (as in RULER's variable tracking)
        h = c["vartrack_hops"] + 1
        names = rng.sample(VAR_NAMES, 2 * h)
        num, other = (str(x) for x in rng.sample(range(10000, 100000), 2))

        def chain(vs, n):
            return [f"VAR {vs[0]} = {n}. "] + [f"VAR {b} = VAR {a}. " for a, b in zip(vs, vs[1:])]
        # the target chain starts at the requested depth and its links spread over the rest of the context;
        # the distractor chain's links go to random positions (kept in order)
        pos = [depth + (0.98 - depth) * i / h for i in range(h)]
        dpos = sorted(rng.uniform(0.02, 0.98) for _ in range(h))
        needles = list(zip(pos, chain(names[:h], num))) + list(zip(dpos, chain(names[h:], other)))
        query = f"\nQuestion: What is the value of VAR {names[h - 1]}? Answer: The value of VAR {names[h - 1]} is"
    else:
        raise ValueError(task)
    head = ("There is important information hidden inside a lot of irrelevant text. Find it and memorize it. "
            "I will quiz you about the important information there.\n")
    fixed = len(tok(head + query + "".join(t for _, t in needles), add_special_tokens=False)["input_ids"]) + 1
    per = len(tok(NOISE, add_special_tokens=False)["input_ids"])
    n_noise = max(1, (length - fixed) // per)
    parts = [NOISE] * n_noise
    for p, text in sorted(needles, reverse=True):  # insert from the back so earlier indices stay valid
        parts.insert(min(n_noise, int(round(p * n_noise))), text)
    ids = [tok.bos_token_id] + tok(head + "".join(parts) + query, add_special_tokens=False)["input_ids"]
    return ids, num


def first_number(text):
    m = re.search(r"\d[\d,]*", text)
    return m.group(0).replace(",", "") if m else ""


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def stage_env(ctx):
    import fla
    import transformers
    status = check_kernels(ctx.device)
    ctx.kernels = status
    ctx.logger.log("env", gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   torch=torch.__version__, fla=getattr(fla, "__version__", "?"), transformers=transformers.__version__,
                   kernels=status)
    for k, v in status.items():
        print(f"[env] {k}: {v}", flush=True)


def ensure_model(ctx):
    if ctx.model is None:
        if ctx.kernels is None:
            stage_env(ctx)
        dtype, info = pick_dtype(ctx.args.model, ctx.device, ctx.args.dtype, ctx.logger)
        ctx.dtype_name = "fp16" if dtype == torch.float16 else "fp32"
        ctx.model, ctx.tok, ctx.load_info = load_model(ctx.args.model, dtype, ctx.device)
        print(f"[load] {ctx.args.model} in {ctx.dtype_name} ({info}); conversions {ctx.load_info['conversions']}; "
              f"missing {len(ctx.load_info['missing_keys'])}, unexpected {len(ctx.load_info['unexpected_keys'])}",
              flush=True)
    return ctx.model, ctx.tok


def stage_load(ctx):
    model, tok = ensure_model(ctx)
    n_params = sum(p.numel() for p in model.parameters())
    c = model.config
    state_mb = c.num_hidden_layers * c.num_heads * c.head_dim * int(c.head_dim * getattr(c, "expand_v", 1)) * 2 / 2 ** 20
    kv_per_token_kb = 2 * c.num_hidden_layers * c.hidden_size * 2 / 1024  # equal-width Transformer, FP16
    ctx.logger.log("model", name=ctx.args.model, params=n_params, dtype=ctx.dtype_name, load_info=ctx.load_info,
                   state_mb_fp16=state_mb, kv_equiv_kb_per_token=kv_per_token_kb, config=c.to_dict())
    print(f"[load] {n_params / 1e9:.3f}B params; one full recurrent state = {state_mb:.1f} MB (FP16); "
          f"equal-width Transformer KV cache = {kv_per_token_kb:.0f} KB/token", flush=True)
    # sanity: a correctly loaded LM predicts a repeated sentence almost perfectly after a few repeats,
    # while a wrongly converted MLP (e.g. gate/up swapped) cannot
    ids = torch.tensor([[tok.bos_token_id] + tok(NOISE * 20, add_special_tokens=False)["input_ids"]], device=ctx.device)
    nll = token_nll(model, ids, 512)
    tail = nll[nll.numel() // 2:].mean().item()
    ctx.logger.log("load_sanity", repeated_text_nll_second_half=tail)
    print(f"[load] sanity: mean NLL on the second half of a repeated sentence = {tail:.3f} "
          f"({'OK' if tail < 1.0 else 'SUSPICIOUS: weights may be mis-converted'})", flush=True)


def stage_ppl(ctx):
    model, tok = ensure_model(ctx)
    P = ctx.cfg["ppl"]
    data = long_documents(tok, max(P["ctx"]), P["n_docs"], ctx.out)
    for L in P["ctx"]:
        key = run_key({"stage": "ppl", "v": VERSION, "model": ctx.args.model, "dtype": ctx.dtype_name, **P,
                       "ctx": L, "source": data["source"], "kernels": ctx.kernels})  # ctx after **P: P has a ctx list
        if ctx.logger.is_done(key):
            continue
        t0 = time.perf_counter()
        nll = torch.stack([token_nll(model, d[: L + 1].long().unsqueeze(0).to(ctx.device), P["chunk"]).cpu()
                           for d in data["docs"]])          # (docs, L)
        bins = [(s, min(L, s + P["bin"])) for s in range(0, L, P["bin"])]
        by_pos = {f"{s}-{e}": math.exp(nll[:, s:e].mean().item()) for s, e in bins}
        r = {"ppl": math.exp(nll.mean().item()), "ppl_by_position": by_pos, "n_docs": len(data["docs"]),
             "source": data["source"], "wall_s": time.perf_counter() - t0}
        ctx.logger.log("ppl_eval", ctx_len=L, model=ctx.args.model, dtype=ctx.dtype_name, run_key=key, **r)
        ctx.logger.mark_done(key)
        print(f"[ppl] ctx={L:6d} ppl={r['ppl']:.2f}  by position: " +
              ", ".join(f"{k}:{v:.1f}" for k, v in by_pos.items()), flush=True)


def stage_recall(ctx):
    model, tok = ensure_model(ctx)
    R = ctx.cfg["recall"]
    for task in R["tasks"]:
        for L in R["lengths"]:
            key = run_key({"stage": "recall", "v": VERSION, "model": ctx.args.model, "dtype": ctx.dtype_name,
                           "task": task, "len": L, **R, "seed": ctx.cfg["seed"], "kernels": ctx.kernels})
            if ctx.logger.is_done(key):
                continue
            rng = random.Random(f"{ctx.cfg['seed']}-{task}-{L}")  # identical prompts for every later run
            hits, by_depth, t0 = [], {}, time.perf_counter()
            for d in R["depths"]:
                for _ in range(R["per_depth"]):
                    ids, ans = recall_sample(task, tok, L, d, rng, R)
                    out = greedy(model, torch.tensor([ids], device=ctx.device), R["max_new"])
                    hit = first_number(tok.decode(out)) == ans
                    hits.append(hit)
                    by_depth.setdefault(str(d), []).append(hit)
            r = {"acc": sum(hits) / len(hits), "n": len(hits), "prompt_tokens": len(ids),
                 "acc_by_depth": {k: sum(v) / len(v) for k, v in by_depth.items()},
                 "wall_s": time.perf_counter() - t0}
            ctx.logger.log("recall_eval", task=task, length=L, model=ctx.args.model, dtype=ctx.dtype_name,
                           run_key=key, **r)
            ctx.logger.mark_done(key)
            print(f"[recall] {task:9s} len={L:6d} acc={r['acc']:.3f} (n={r['n']})  by depth: " +
                  ", ".join(f"{k}:{v:.2f}" for k, v in r["acc_by_depth"].items()), flush=True)


@torch.no_grad()
def stage_speed(ctx):
    model, tok = ensure_model(ctx)
    S = ctx.cfg["speed"]
    for L in S["lengths"]:
        key = run_key({"stage": "speed", "v": VERSION, "model": ctx.args.model, "dtype": ctx.dtype_name, "len": L,
                       **S, "kernels": ctx.kernels})
        if ctx.logger.is_done(key):
            continue
        ids = torch.randint(100, 30000, (1, L), generator=torch.Generator().manual_seed(1)).to(ctx.device)
        # untimed warm-up at this length: Triton compiles/autotunes per shape on first use
        h, pkv = hidden_states(model, ids, use_cache=True)
        hidden_states(model, model.lm_head(h[:, -1:]).argmax(-1), past_key_values=pkv, use_cache=True)
        torch.cuda.reset_peak_memory_stats()
        pre, dec = [], []
        for _ in range(S["reps"]):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            h, pkv = hidden_states(model, ids, use_cache=True)
            nxt = model.lm_head(h[:, -1:]).argmax(-1)
            torch.cuda.synchronize()
            pre.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            for _ in range(S["decode_tokens"]):
                h, pkv = hidden_states(model, nxt, past_key_values=pkv, use_cache=True)
                nxt = model.lm_head(h[:, -1:]).argmax(-1)
            torch.cuda.synchronize()
            dec.append(time.perf_counter() - t0)
        r = {"prefill_tok_per_s": L / min(pre), "decode_tok_per_s": S["decode_tokens"] / min(dec),
             "peak_vram_mb": torch.cuda.max_memory_allocated() / 2 ** 20}
        ctx.logger.log("speed", length=L, model=ctx.args.model, dtype=ctx.dtype_name, run_key=key, **r)
        ctx.logger.mark_done(key)
        print(f"[speed] len={L:6d} prefill {r['prefill_tok_per_s']:,.0f} tok/s  decode {r['decode_tok_per_s']:.1f} "
              f"tok/s  peak VRAM {r['peak_vram_mb']:,.0f} MB", flush=True)


def stage_summary(ctx):
    recs = list(read_jsonl(ctx.logger.path))

    def latest(event, keyfn):
        out = {}
        for r in recs:
            if r.get("event") == event:
                out[keyfn(r)] = r
        return out

    lines = ["# Baseline: pretrained Gated DeltaNet (no paging)", ""]
    env = [r for r in recs if r.get("event") == "env"]
    if env:
        e = env[-1]
        lines += [f"GPU {e.get('gpu')}, torch {e.get('torch')}, fla {e.get('fla')}, transformers "
                  f"{e.get('transformers')}", ""] + [f"- {k}: {v}" for k, v in (e.get("kernels") or {}).items()] + [""]
    m = [r for r in recs if r.get("event") == "model"]
    if m:
        m = m[-1]
        lines += [f"Model {m['name']}: {m['params'] / 1e9:.3f}B params, {m['dtype']}; one full state "
                  f"{m['state_mb_fp16']:.1f} MB; equal-width Transformer KV cache {m['kv_equiv_kb_per_token']:.0f} KB/token", ""]
    ppl = latest("ppl_eval", lambda r: r["ctx_len"])
    if ppl:
        lines += ["## Long-document perplexity (by position)", "", "| ctx | ppl | by position |", "|---|---|---|"]
        for L, r in sorted(ppl.items()):
            lines.append(f"| {L} | {r['ppl']:.2f} | " + ", ".join(f"{k}: {v:.1f}" for k, v in r["ppl_by_position"].items()) + " |")
        lines.append("")
    rec = latest("recall_eval", lambda r: (r["task"], r["length"]))
    if rec:
        lengths = sorted({k[1] for k in rec})
        lines += ["## Synthetic recall (exact match)", "", "| task | " + " | ".join(str(L) for L in lengths) + " |",
                  "|---" * (1 + len(lengths)) + "|"]
        for task in sorted({k[0] for k in rec}):
            lines.append(f"| {task} | " + " | ".join(f"{rec[(task, L)]['acc']:.2f}" if (task, L) in rec else "-"
                                                    for L in lengths) + " |")
        lines.append("")
    sp = latest("speed", lambda r: r["length"])
    if sp:
        lines += ["## Speed (batch 1)", "", "| length | prefill tok/s | decode tok/s | peak VRAM MB |", "|---|---|---|---|"]
        for L, r in sorted(sp.items()):
            lines.append(f"| {L} | {r['prefill_tok_per_s']:,.0f} | {r['decode_tok_per_s']:.1f} | {r['peak_vram_mb']:,.0f} |")
        lines.append("")
    md = "\n".join(lines)
    with open(os.path.join(ctx.out, "baseline_summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    if rec:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for task in sorted({k[0] for k in rec}):
            pts = sorted((L, r["acc"]) for (t, L), r in rec.items() if t == task)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=task)
        ax.axvline(2048, ls=":", c="k", label="training length")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("context length (tokens)")
        ax.set_ylabel("exact-match recall")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(ctx.out, "baseline_recall.png"), dpi=150)


STAGES = {"env": stage_env, "load": stage_load, "ppl": stage_ppl, "recall": stage_recall, "speed": stage_speed,
          "summary": stage_summary}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="short lengths, few samples (smoke test)")
    ap.add_argument("--stages", default=",".join(ALL_STAGES))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "fp32"])
    ap.add_argument("--out", default=None, help="default: MyDrive/vssm_pager_big[_quick]")
    ap.add_argument("--no-drive", action="store_true")
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU runtime (Colab: Runtime -> Change runtime type -> T4 GPU)")
    sub = "MyDrive/vssm_pager_big" + ("_quick" if args.quick else "")
    out = args.out or output_dir(use_drive=not args.no_drive, subdir=sub, fallback="./vssm_pager_big_out")
    os.makedirs(out, exist_ok=True)
    logger = JSONLLogger(os.path.join(out, "baseline_metrics.jsonl"))
    ctx = SimpleNamespace(args=args, cfg=make_config(args.quick), device="cuda", out=out, logger=logger,
                          model=None, tok=None, kernels=None, dtype_name=None, load_info=None)
    logger.log("session_start", argv=sys.argv, config=ctx.cfg)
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
    logger.log("session_end", failed=failed)
    print(f"\n[main] done. failed stages: {failed or 'none'}. log: {logger.path}")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
