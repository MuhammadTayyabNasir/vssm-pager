"""End-to-end vSSM-Pager pipeline for a free Colab T4.

Stages (all resumable; finished runs are skipped by config hash):
  selftest    quantization, tier movement, paged == vanilla, forget-trigger lemma
  train_mqar  train a small Gated DeltaNet on MQAR (checkpointed to Drive)
  gates       fit only the per-layer fusion gates (everything else frozen)
  mqar_grid   recall vs memory budget: vanilla vs fixed / drift / surprise / forget / hybrid
  passkey     few pairs, long filler gap, then queries
  diagnose    per layer and head: does the model forget by decay or by delta-rule overwrite?
  tier_stress same paged workload with shrinking GPU hot tiers (real GPU/CPU/disk movement)
  wikitext    small LM on WikiText-2: perplexity with and without the pager
  profile     peak VRAM, tokens/s, bytes moved per tier
  plot        Pareto plots (recall vs MB) and summary.md from the JSONL log

Colab usage (mount Drive in the notebook first; a `!python` subprocess cannot):
    from google.colab import drive; drive.mount('/content/drive')
    !cd /content/vssm_pager && python run_experiment.py --quick
Drop --quick for the full run. Re-running after a disconnect resumes.
--model-variant decay trains a model that must forget by decay (logged to MyDrive/vssm_pager_decay).
"""
import argparse
import math
import os
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import benchmark as bm
from logger import JSONLLogger, output_dir, run_key
from memory_manager import TieredStore, dequantize, quantize
from triggers import BlockSignals, ForgetGate
from vssm_pager_core import (_SCAN, GDNLM, ModelConfig, Pager, PagerConfig, _autocast, calibrate_levels,
                             count_snapshots, forgetting_profile, set_backend, train_gates)

VERSION = 1
POLICIES = ["fixed", "drift", "surprise", "forget", "hybrid"]
ALL_STAGES = ["selftest", "train_mqar", "gates", "mqar_grid", "passkey", "diagnose", "tier_stress", "wikitext",
              "profile", "plot"]
# "decay": the model cannot learn a_t ~ 1 (Mamba-2 init, a_t capped), so it must forget by decay;
# used to test whether the forget trigger wins when decay, not overwrite, is how a model forgets
MODEL_VARIANTS = {"slow": {}, "decay": {"decay_init": "mamba2", "max_alpha": 0.99}}
# tier stress: the same paged workload under shrinking GPU hot tiers (anchor counts are totals
# over both layers; a budget of 16 per layer means ~32 anchors per sequence)
TIER_CONFIGS = [
    ("all_hot", {"hot_capacity": 4096, "warm_capacity": None}),
    ("hot8_warm_int8", {"hot_capacity": 8, "warm_capacity": 4096}),
    ("hot4_warm8_int8_disk", {"hot_capacity": 4, "warm_capacity": 8}),
    ("hot4_warm8_int4_disk", {"hot_capacity": 4, "warm_capacity": 8, "bits": 4}),
    ("hot1_warm1_int8_disk", {"hot_capacity": 1, "warm_capacity": 1}),
]


def make_config(quick):
    cfg = {
        "seed": 0,
        # MQAR has a long loss plateau that grows with vocabulary size: on a T4 a 1024-key task was
        # still at chance after 800 steps, while 256 keys learned (88% recall) by ~3k steps at lr 3e-3.
        # Keys must stay distinct up to the largest eval (2048 pairs); values can be a small vocab.
        "task": {"key_vocab": 2048, "val_vocab": 256, "filler_vocab": 64},
        "mqar_model": {"d_model": 128, "n_layers": 2, "n_heads": 2, "head_dim": 64},
        "train": {"steps": 20000, "batch": 64, "lr": 3e-3, "min_pairs": 4, "max_pairs": 64,
                  "max_gap": 64, "queries": 16, "ramp_frac": 0.3,
                  "min_recall": 0.8, "extend_steps": 5000, "max_steps": 40000},
        "gates": {"steps": 60, "num_pairs": 256, "queries": 32, "budget": 16, "lr": 0.05},
        "grid": {"num_pairs": [128, 512, 2048], "queries": 64, "n_seqs": 24,
                 "policies": POLICIES, "budgets": [4, 8, 16, 32]},
        # 8 pairs + filler stayed at 100% vanilla recall in the smoke run; load the state harder
        "passkey": {"num_pairs": 48, "queries": 16, "gaps": [1024, 4096, 16384], "n_seqs": 16,
                    "budgets": [8, 16], "policies": POLICIES},
        "lm": {"d_model": 256, "n_layers": 4, "n_heads": 4, "head_dim": 64, "steps": 1500, "batch": 16,
               "seq_len": 256, "lr": 1e-3, "eval_ctx": [1024, 2048], "n_windows": 16, "budget": 16,
               "policies": ["fixed", "forget"], "gammas": [0.1, 0.3]},
        "profile": {"seq_lens": [2048, 8192], "budget": 16, "policies": ["fixed", "forget"]},
        "tier_stress": {"num_pairs": 48, "queries": 16, "gap": 16384, "n_seqs": 16, "policy": "drift",
                        "budget": 16},
        # exact=False: block-granular fast path (batched by default: one fla pass per layer, all
        # blocks routed at once); the profile stage measures batched, per-block and exact
        "pager": {"top_k": 4, "read_block": 64, "router": "maxsim", "router_keys": 8, "temperature": 0.1,
                  "forget_agg": "min", "hot_capacity": 16, "warm_capacity": 64, "bits": 8, "group": 64,
                  "exact": False},
    }
    if quick:
        cfg["task"].update(key_vocab=256, val_vocab=256)
        cfg["train"].update(steps=4000, max_pairs=32, min_recall=0.5, extend_steps=2000, max_steps=10000)
        cfg["gates"].update(steps=10, num_pairs=128, queries=16)
        cfg["grid"].update(num_pairs=[64, 256], queries=16, n_seqs=4, budgets=[4, 16])
        cfg["passkey"].update(num_pairs=24, queries=8, gaps=[512, 2048], n_seqs=4, budgets=[8])
        cfg["lm"].update(steps=60, n_layers=2, eval_ctx=[512], n_windows=4, gammas=[0.3])
        cfg["profile"].update(seq_lens=[1024])
        cfg["tier_stress"].update(num_pairs=24, queries=8, gap=2048, n_seqs=4)
    return cfg


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _save(path, obj):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)  # atomic: a disconnect never leaves a half-written checkpoint


def _grad_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def pager_cfg(ctx, policy, **over):
    p = dict(ctx.cfg["pager"])
    p.update(over)
    return PagerConfig(policy=policy, cold_dir=ctx.cold_dir, **p)


def train_model(model, batch_fn, steps, lr, ckpt, logger, tag, device, warmup=100,
                log_every=50, ckpt_every=200):
    """AdamW + cosine schedule, FP16 autocast on GPU, resumable from `ckpt`.

    A checkpoint that reached `steps` is just loaded; one with fewer steps (an interrupted
    run, or a finished run whose step budget was raised) continues from where it stopped.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = _grad_scaler(torch.device(device).type == "cuda")
    start = 0
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=device)
        model.load_state_dict(st["model"])
        start = st["step"]
        if start >= steps:
            model.eval()
            print(f"[{tag}] loaded checkpoint at step {start} ({ckpt})")
            return
        if "opt" in st:
            opt.load_state_dict(st["opt"])
            scaler.load_state_dict(st["scaler"])
        logger.log("train_resume", tag=tag, step=start, target_steps=steps)
        print(f"[{tag}] resuming at step {start} -> {steps}")
    warmup = min(warmup, max(1, steps // 10))
    model.train()
    t_last, tok = time.perf_counter(), 0
    for step in range(start, steps):
        if step < warmup:
            lr_t = lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr_t = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
        for gp in opt.param_groups:
            gp["lr"] = lr_t
        x, y, m = batch_fn(step)
        with _autocast(device):
            logits = model(x)
        loss = F.cross_entropy(logits.float()[m], y[m])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        tok += x.numel()
        if step % log_every == 0 or step == steps - 1:
            acc = (logits.argmax(-1)[m] == y[m]).float().mean().item()
            dt = time.perf_counter() - t_last
            logger.log("train", tag=tag, step=step, loss=loss.item(), acc=acc, lr=lr_t, tok_per_s=tok / dt)
            print(f"[{tag}] step {step:5d}  loss {loss.item():.4f}  acc {acc:.3f}  {tok / dt:,.0f} tok/s",
                  flush=True)
            t_last, tok = time.perf_counter(), 0
        if (step + 1) % ckpt_every == 0 and step + 1 < steps:
            _save(ckpt, {"model": model.state_dict(), "opt": opt.state_dict(),
                         "scaler": scaler.state_dict(), "step": step + 1})
    _save(ckpt, {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                 "step": steps})
    model.eval()


def mqar_curriculum_fn(task, t, device, seed):
    """MQAR batches whose max #pairs ramps from min_pairs to max_pairs over ramp_frac of training.

    Without the ramp, two runs with the same seed (GPU nondeterminism only) ended at 96.5% and
    1.2% recall after 4k steps: mixing hard batches in from step 0 keeps the model on the plateau.
    """
    ramp = max(1, int(t["steps"] * t["ramp_frac"]))

    def fn(step):
        g = torch.Generator().manual_seed(seed * 1_000_003 + step)
        hi = t["min_pairs"] + int((t["max_pairs"] - t["min_pairs"]) * min(1.0, (step + 1) / ramp))
        n = int(torch.randint(t["min_pairs"], hi + 1, (1,), generator=g))
        gap = int(torch.randint(0, t["max_gap"] + 1, (1,), generator=g))
        x, y, m, _ = bm.mqar_batch(task, t["batch"], n, min(t["queries"], n), gap, g, device)
        return x, y, m
    return fn


def mqar_model(ctx):
    """Build the MQAR model, train until it actually learned the task, load fitted gates.

    MQAR training can stall on its loss plateau, so after the step budget the model is
    evaluated at the training length; below `min_recall` training is extended (resuming from
    the checkpoint) up to `max_steps`. If it still has not learned, this raises: every MQAR
    result from an untrained model would be meaningless.
    """
    if getattr(ctx, "_mqar", None) is not None:
        return ctx._mqar
    task = bm.MQARTask(**ctx.cfg["task"])
    torch.manual_seed(ctx.cfg["seed"])
    model = GDNLM(ModelConfig(vocab_size=task.vocab_size, **ctx.cfg["mqar_model"])).to(ctx.device)
    t = ctx.cfg["train"]
    fn = mqar_curriculum_fn(task, t, ctx.device, ctx.cfg["seed"])
    steps = t["steps"]
    while True:
        train_model(model, fn, steps, t["lr"], ctx.path("ckpt_mqar.pt"), ctx.logger, "mqar", ctx.device)
        acc = bm.eval_mqar(model, task, t["max_pairs"], t["queries"], n_seqs=32, device=ctx.device)["acc"]
        ctx.logger.log("mqar_convergence_check", steps=steps, acc=acc, min_recall=t["min_recall"])
        print(f"[mqar] recall at {t['max_pairs']} pairs after {steps} steps: {acc:.3f}", flush=True)
        if acc >= t["min_recall"] or steps >= t["max_steps"]:
            break
        steps = min(t["max_steps"], steps + t["extend_steps"])
        print(f"[mqar] below min_recall={t['min_recall']}; extending training to {steps} steps", flush=True)
    if acc < t["min_recall"]:
        raise RuntimeError(f"MQAR model did not learn the task (recall {acc:.3f} < {t['min_recall']} after "
                           f"{steps} steps). Raise train.max_steps (training resumes from the checkpoint) "
                           f"or change the seed; MQAR stages are skipped until then.")
    gates = gates_path(ctx)
    if os.path.exists(gates):
        for blk, logit in zip(model.blocks, torch.load(gates)["fusion_logits"]):
            blk.mix.fusion_logit.data.fill_(logit)
    ctx._mqar = (model.eval(), task)
    return ctx._mqar


def gates_path(ctx):
    """Fusion gates are fitted per read-block size, so runs with different sizes never mix them."""
    return ctx.path(f"gates_mqar_R{ctx.cfg['pager']['read_block']}.pt")


def calib_seq(task, num_pairs, num_queries, gap, seed=999):
    g = torch.Generator().manual_seed(seed)
    return bm.mqar_batch(task, 1, num_pairs, num_queries, gap, g, "cpu")[0]


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def stage_selftest(ctx):
    dev, res = ctx.device, {}
    g = torch.Generator().manual_seed(0)

    # 1. quantization round trip
    x = torch.randn(4, 64, 64, generator=g).to(dev)
    for bits, tol in ((16, 1e-3), (8, 0.01), (4, 0.2)):
        y = dequantize(quantize(x, bits), dev, torch.float32)
        rel = ((y - x).norm() / x.norm()).item()
        res[f"quant_rel_err_{bits}bit"] = rel
        assert rel < tol, f"{bits}-bit quantization error {rel:.3g} >= {tol}"

    # 2. tier movement hot -> warm -> cold -> back, with prefetch
    tmp = tempfile.mkdtemp(prefix="selftest_cold_")
    store = TieredStore(hot_capacity=2, warm_capacity=2, cold_dir=tmp, bits=8, device=dev)
    ref = {i: torch.randn(2, 16, 16, generator=g).to(dev) for i in range(6)}
    for i, t in ref.items():
        store.put(i, t)
    rep = store.report()
    assert (rep["hot_anchors"], rep["warm_anchors"], rep["cold_anchors"]) == (2, 2, 2), rep
    store.prefetch([0, 1])
    for i, t in ref.items():
        rel = ((store.get(i).float() - t).norm() / t.norm()).item()
        assert rel < 0.02, f"anchor {i} came back with error {rel:.3g}"
    in_warm = next(iter(store.warm))  # a sequential scan pushes everything through cold; hit warm explicitly
    rel = ((store.get(in_warm).float() - ref[in_warm]).norm() / ref[in_warm].norm()).item()
    assert rel < 0.02, f"warm anchor came back with error {rel:.3g}"
    rep = store.report()
    res["tier_hits"] = {k: rep.get(k, 0) for k in ("hot_hits", "warm_hits", "cold_hits", "prefetches")}
    assert rep.get("cold_hits", 0) >= 2 and rep.get("warm_hits", 0) >= 1, rep
    store.close()

    # 3. paged inference with gamma=0 must equal the vanilla forward exactly (all tiers exercised);
    #    compared against the FP32 reference scan, not the FP16 fla kernel
    saved_scan = dict(_SCAN)
    set_backend("torch", dev)
    torch.manual_seed(0)
    m = GDNLM(ModelConfig(vocab_size=100, d_model=64, n_layers=2, n_heads=2, head_dim=32)).to(dev).eval()
    xx = torch.randint(100, (1, 200), generator=g).to(dev)
    levels = {"fixed": 16, "drift": 0.5, "surprise": 2.0, "forget": 1.0, "hybrid": (1.0, 2.0)}
    with torch.no_grad():
        ref_logits = m(xx)
        for pol in POLICIES:
            p = Pager(PagerConfig(policy=pol, level=levels[pol], gamma=0.0, read_block=32, hot_capacity=2,
                                  warm_capacity=2, cold_dir=tmp), 2, dev)
            diff = (m(xx, p) - ref_logits).abs().max().item()
            rep = p.report()
            p.close()
            res[f"paged_vs_vanilla_maxdiff_{pol}"] = diff
            res[f"anchors_{pol}"] = rep["anchors"]
            assert diff < 1e-3, f"{pol}: paged forward differs from vanilla by {diff:.3g}"
            assert rep["anchors"] > 0, f"{pol}: no snapshots taken"
        p = Pager(PagerConfig(policy="fixed", level=16, gamma=0.5, read_block=32, cold_dir=tmp), 2, dev)
        fused = m(xx, p)
        res["fused_retrievals"] = p.report()["retrievals"]
        p.close()
        assert torch.isfinite(fused).all() and res["fused_retrievals"] > 0
    _SCAN.update(saved_scan)

    # 3b. fast block path (fla on CUDA): gamma=0 matches vanilla to FP16 tolerance, and the fixed
    #     policy takes the same snapshots as the exact loop when the interval is a block multiple
    if _SCAN.get("block") is not None and torch.device(dev).type == "cuda":
        with torch.no_grad():
            ref_fla = m(xx)
            p = Pager(PagerConfig(policy="forget", level=1.0, gamma=0.0, read_block=32, hot_capacity=2,
                                  warm_capacity=2, cold_dir=tmp, batched=False), 2, dev)
            out = m(xx, p)
            path = p.path
            p.close()
            rel = ((out - ref_fla).abs().max() / ref_fla.abs().max()).item()
            res["fast_vs_vanilla_rel_diff"] = rel
            assert path == "fast", f"fast path not taken (path={path})"
            assert rel < 2e-2, f"fast paged forward differs from vanilla (rel {rel:.3g})"
            counts = {}
            for exact in (True, False):
                p = Pager(PagerConfig(policy="fixed", level=32, gamma=0.5, read_block=32, exact=exact,
                                      cold_dir=tmp, batched=False), 2, dev)
                m(xx, p)
                counts["exact" if exact else "fast"] = p.report()["anchors"]
                p.close()
            res["fixed_anchors_exact_vs_fast"] = counts
            assert counts["exact"] == counts["fast"], counts
    else:
        res["fast_path"] = "not tested (needs fla on CUDA)"

    # 3c. batched path (one fla pass per layer, all blocks routed at once) against the per-block
    #     path: same snapshot positions and retrievals, outputs within FP16 tolerance, for every
    #     policy, without fusion and with it; then once more with tiny tiers (warm/cold exercised)
    if _SCAN.get("seq") is not None and torch.device(dev).type == "cuda":
        x2 = torch.randint(100, (1, 600), generator=g).to(dev)   # 19 blocks of 32 (last one partial)
        with torch.no_grad():
            for pol in POLICIES:
                for gamma, hot in ((0.0, 64), (0.5, 64), (0.5, 2)):
                    got = {}
                    for batched in (False, True):
                        p = Pager(PagerConfig(policy=pol, level=levels[pol], gamma=gamma, read_block=32,
                                              hot_capacity=hot, warm_capacity=2 if hot == 2 else 64,
                                              cold_dir=tmp, batched=batched), 2, dev)
                        out = m(x2, p)
                        got[batched] = (out, p.path, [list(lp.positions) for lp in p.layers],
                                        p.report())
                        p.close()
                    (o_ref, path_ref, pos_ref, rep_ref), (o_b, path_b, pos_b, rep_b) = got[False], got[True]
                    tag = f"{pol}_g{gamma}_hot{hot}"
                    rel = ((o_b - o_ref).abs().max() / o_ref.abs().max()).item()
                    res[f"batched_vs_block_rel_diff_{tag}"] = rel
                    assert (path_ref, path_b) == ("fast", "batched"), (tag, path_ref, path_b)
                    assert pos_b == pos_ref, f"{tag}: snapshots differ: batched {pos_b} vs per-block {pos_ref}"
                    assert rep_b["anchors"] > 0, f"{tag}: no snapshots"
                    assert torch.isfinite(o_b).all(), f"{tag}: non-finite batched output"
                    if hot == 64:  # everything stays hot: same payloads, so outputs must agree
                        assert rep_b["retrievals"] == rep_ref["retrievals"], (tag, rep_b["retrievals"],
                                                                              rep_ref["retrievals"])
                        assert rel < 2e-2, f"{tag}: batched output differs from per-block (rel {rel:.3g})"
                    else:          # tiny tiers: payloads come back INT8, and in a different order
                        res[f"batched_tiers_{pol}"] = {k: rep_b.get(k, 0) for k in
                                                       ("hot_hits", "warm_hits", "cold_hits", "retrievals")}
                        assert rel < 1e-1, f"{tag}: batched output with tiers off by rel {rel:.3g}"
    else:
        res["batched_path"] = "not tested (needs fla on CUDA)"

    # 4. forget-trigger lemma: every token kept with weight >= tau somewhere (agg='min'); in block
    #    mode (fast path) the bound is min(tau, smallest single-block decay)
    T, H, tau = 4000, 4, 0.3
    la = -(torch.rand(T, H, generator=g) ** 3) * 0.3
    for block_only, la_t in ((False, la), (True, la * 0.05)):
        trig = ForgetGate(-math.log(tau), agg="min")
        snaps = []
        for b0 in range(0, T, 64):
            n = min(64, T - b0)
            sig = BlockSignals(b0, la_t[b0:b0 + n], torch.zeros(n, H), block_only=block_only)
            snaps += [b0 + j for j in trig.decide(sig)]
        pts = np.array(sorted(set(snaps)) + [T - 1])
        cs = torch.cumsum(la_t.double(), 0).numpy()               # cs[t] = sum_{j<=t} log a_j
        nxt = pts[np.searchsorted(pts, np.arange(T))]            # first snapshot (or live state) >= s
        worst = (cs[nxt] - cs[np.arange(T)]).min(axis=1).min()   # min over heads and tokens of log weight
        bound = math.log(tau)
        if block_only:
            blk_min = min(float(la_t[b0:b0 + 64].double().sum(0).min()) for b0 in range(0, T, 64))
            bound = min(bound, blk_min)
        tag = "block" if block_only else "token"
        res[f"forget_lemma_{tag}_min_weight"] = float(np.exp(worst))
        res[f"forget_lemma_{tag}_bound"] = float(np.exp(bound))
        res[f"forget_lemma_{tag}_snapshots"] = len(snaps)
        assert snaps, f"{tag}: no snapshots"
        assert worst >= bound - 1e-9, f"{tag} lemma violated: min weight {np.exp(worst):.4f} < {np.exp(bound):.4f}"

    # 5. budget calibration lands near the target (reported, not asserted: counts are integers)
    for pol in ("surprise", "forget", "drift", "hybrid"):
        pc = PagerConfig(policy=pol, read_block=32)
        lv = calibrate_levels(m, pc, [xx], 6, dev, iters=12)
        res[f"calib_{pol}_counts_target6"] = count_snapshots(m, pc, lv, [xx], dev)

    ctx.logger.log("selftest", passed=True, **res)
    print("[selftest] passed:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()})


def stage_train_mqar(ctx):
    mqar_model(ctx)  # trains, checks convergence (logged as mqar_convergence_check), raises if it failed


def stage_gates(ctx):
    model, task = mqar_model(ctx)
    G = ctx.cfg["gates"]
    key = run_key({"stage": "gates", "v": VERSION, **G, "pager": ctx.cfg["pager"], "train": ctx.cfg["train"]})
    if ctx.logger.is_done(key) and os.path.exists(gates_path(ctx)):
        print("[gates] already fitted:", model.fusion_gammas())
        return
    pc = pager_cfg(ctx, "fixed")
    xcal = calib_seq(task, G["num_pairs"], G["queries"], 0)
    levels = calibrate_levels(model, pc, [xcal], G["budget"], ctx.device)

    def fn(step):
        gen = torch.Generator().manual_seed(10_000 + step)
        x, y, m, _ = bm.mqar_batch(task, 1, G["num_pairs"], G["queries"], 0, gen, ctx.device)
        return x, y, m

    gam = train_gates(model, pc, levels, fn, G["steps"], ctx.device, lr=G["lr"], logger=ctx.logger)
    _save(gates_path(ctx), {"fusion_logits": [b.mix.fusion_logit.item() for b in model.blocks]})
    ctx.logger.mark_done(key, stage="gates", gammas=gam)
    print("[gates] fitted gammas:", gam)


def _eval_grid(ctx, event, model, task, settings, policies, budgets, n_seqs, extra_key):
    """settings: list of (label_dict, num_pairs, queries, gap)."""
    for label, npairs, nq, gap in settings:
        base = {"stage": event, "v": VERSION, "num_pairs": npairs, "queries": nq, "gap": gap, "n_seqs": n_seqs,
                "pager": ctx.cfg["pager"], "train": ctx.cfg["train"], "gammas": model.fusion_gammas(),
                **extra_key}
        rb = ctx.cfg["pager"]["read_block"]
        key = run_key({**base, "policy": "none"})
        if not ctx.logger.is_done(key):
            r = bm.eval_mqar(model, task, npairs, nq, gap, n_seqs, device=ctx.device)
            ctx.logger.log(event, policy="none", budget=0, read_block=rb, run_key=key, **label, **r)
            ctx.logger.mark_done(key)
            print(f"[{event}] {label} vanilla acc={r['acc']:.3f}", flush=True)
        xcal = calib_seq(task, npairs, nq, gap)
        for pol in policies:
            for budget in budgets:
                key = run_key({**base, "policy": pol, "budget": budget})
                if ctx.logger.is_done(key):
                    continue
                t0 = time.perf_counter()
                pc = pager_cfg(ctx, pol)
                levels = calibrate_levels(model, pc, [xcal], budget, ctx.device)
                r = bm.eval_mqar(model, task, npairs, nq, gap, n_seqs, pager_cfg=pc, levels=levels,
                                 device=ctx.device)
                ctx.logger.log(event, policy=pol, budget=budget, levels=levels, read_block=rb, run_key=key,
                               wall_s=time.perf_counter() - t0, **label, **r)
                ctx.logger.mark_done(key)
                print(f"[{event}] {label} {pol:8s} budget={budget:3d} acc={r['acc']:.3f} "
                      f"mem={r.get('total_mb', 0):.2f}MB anchors/layer={r.get('anchors_per_layer')}",
                      flush=True)


def stage_mqar_grid(ctx):
    model, task = mqar_model(ctx)
    G = ctx.cfg["grid"]
    settings = [({"num_pairs": n}, n, min(G["queries"], n), 0) for n in G["num_pairs"]]
    _eval_grid(ctx, "mqar_eval", model, task, settings, G["policies"], G["budgets"], G["n_seqs"], {})


def stage_passkey(ctx):
    model, task = mqar_model(ctx)
    P = ctx.cfg["passkey"]
    settings = [({"num_pairs": P["num_pairs"], "gap_len": gap}, P["num_pairs"], P["queries"], gap)
                for gap in P["gaps"]]
    _eval_grid(ctx, "passkey_eval", model, task, settings, P["policies"], P["budgets"], P["n_seqs"], {})


def stage_wikitext(ctx):
    L = ctx.cfg["lm"]
    try:
        data = bm.load_wikitext2(ctx.out)
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets", "transformers"], check=True)
        data = bm.load_wikitext2(ctx.out)
    torch.manual_seed(ctx.cfg["seed"])
    mcfg = {k: L[k] for k in ("d_model", "n_layers", "n_heads", "head_dim")}
    model = GDNLM(ModelConfig(vocab_size=data["vocab_size"], **mcfg)).to(ctx.device)
    fn = bm.lm_train_batch_fn(data["train"], L["batch"], L["seq_len"], ctx.device, seed=ctx.cfg["seed"])
    ckpt = ctx.path(f"ckpt_wikitext_{run_key({**mcfg, 'steps': L['steps'], 'seq': L['seq_len']})}.pt")
    train_model(model, fn, L["steps"], L["lr"], ckpt, ctx.logger, "wikitext", ctx.device)
    val = data["validation"]
    for ctx_len in L["eval_ctx"]:
        base = {"stage": "ppl", "v": VERSION, "ckpt": os.path.basename(ckpt), "ctx": ctx_len,
                "n_windows": L["n_windows"], "pager": ctx.cfg["pager"]}
        key = run_key({**base, "policy": "none"})
        if not ctx.logger.is_done(key):
            r = bm.eval_ppl(model, val, ctx_len, L["n_windows"], device=ctx.device)
            ctx.logger.log("ppl_eval", policy="none", budget=0, gamma=0.0, run_key=key, **r)
            ctx.logger.mark_done(key)
            print(f"[wikitext] ctx={ctx_len} vanilla ppl={r['ppl']:.2f}", flush=True)
        xcal = val[:ctx_len].long().unsqueeze(0)
        for pol in L["policies"]:
            levels = None
            for gamma in L["gammas"]:
                key = run_key({**base, "policy": pol, "budget": L["budget"], "gamma": gamma})
                if ctx.logger.is_done(key):
                    continue
                pc = pager_cfg(ctx, pol, gamma=gamma)
                if levels is None:
                    levels = calibrate_levels(model, pc, [xcal], L["budget"], ctx.device)
                r = bm.eval_ppl(model, val, ctx_len, L["n_windows"], pager_cfg=pc, levels=levels,
                                device=ctx.device)
                ctx.logger.log("ppl_eval", policy=pol, budget=L["budget"], gamma=gamma, levels=levels,
                               read_block=ctx.cfg["pager"]["read_block"], run_key=key, **r)
                ctx.logger.mark_done(key)
                print(f"[wikitext] ctx={ctx_len} {pol} gamma={gamma} ppl={r['ppl']:.2f}", flush=True)


def stage_profile(ctx):
    model, task = mqar_model(ctx)
    P = ctx.cfg["profile"]
    # modes: batched (default fast path), fast (per-block fla calls), exact (per-token loop)
    runs = [("none", None)] + [(pol, mode) for pol in P["policies"] for mode in ("batched", "fast", "exact")]
    for T in P["seq_lens"]:
        for pol, mode in runs:
            exact = None if mode is None else mode == "exact"
            kd = {"stage": "profile", "v": VERSION, "T": T, "policy": pol, "budget": P["budget"],
                  "pager": ctx.cfg["pager"], "exact": exact, "device": str(ctx.device)}
            if mode == "batched":
                kd["batched"] = True  # per-block/exact keys stay as before, so earlier runs are reused
            key = run_key(kd)
            if ctx.logger.is_done(key):
                continue
            pc, levels = None, None
            if pol != "none":
                pc = pager_cfg(ctx, pol, exact=exact, batched=mode == "batched")
                xcal = torch.randint(model.cfg.vocab_size, (1, T), generator=torch.Generator().manual_seed(7))
                levels = calibrate_levels(model, pc, [xcal], P["budget"], ctx.device, iters=10)
            r = bm.profile_system(model, T, pc, levels, ctx.device)
            path = ("vanilla" if pc is None else "batched" if r.get("batched_path")
                    else "fast" if r.get("fast_path") else "exact")
            ctx.logger.log("profile", policy=pol, path=path, budget=P["budget"] if pc else 0,
                           read_block=ctx.cfg["pager"]["read_block"], run_key=key, **r)
            ctx.logger.mark_done(key)
            print(f"[profile] T={T} {pol:8s} {path:7s} {r['tok_per_s']:,.0f} tok/s  peak VRAM {r['peak_vram_mb']} MB  "
                  f"h2d {r.get('h2d_bytes', 0) / 2 ** 20:.2f} MB  disk read {r.get('disk_read_bytes', 0) / 2 ** 20:.2f} MB",
                  flush=True)


def _fmt(xs, nd=3):
    return "[" + ", ".join(f"{x:.{nd}g}" for x in xs) + "]"


def stage_diagnose(ctx):
    """Per layer and head: does the trained model forget by decay or by delta-rule overwrite?"""
    model, task = mqar_model(ctx)
    t, P = ctx.cfg["train"], ctx.cfg["passkey"]
    settings = [("mqar_train_len", t["max_pairs"], t["queries"], 0, 4),
                ("mqar_512", min(512, ctx.cfg["task"]["key_vocab"]), 64, 0, 2),
                ("passkey_gap4096", P["num_pairs"], P["queries"], 4096, 2)]
    for name, npairs, nq, gap, n in settings:
        key = run_key({"stage": "diagnose", "v": VERSION, "setting": name, "model": ctx.cfg["mqar_model"],
                       "train": t})
        if ctx.logger.is_done(key):
            continue
        x = bm.mqar_batch(task, n, npairs, nq, gap, torch.Generator().manual_seed(4242), ctx.device)[0]
        for li, prof in enumerate(forgetting_profile(model, x)):
            ctx.logger.log("diagnose", setting=name, layer=li, variant=ctx.variant, run_key=key, **prof)
            print(f"[diagnose] {name:16s} layer {li}: overwrite share {_fmt(prof['overwrite_share'])}  "
                  f"mean a {_fmt(prof['mean_alpha'], 4)}  half-life {_fmt(prof['half_life_tokens'])} tokens  "
                  f"mean b {_fmt(prof['mean_beta'])}", flush=True)
        ctx.logger.mark_done(key)


def stage_tier_stress(ctx):
    """The same paged workload with shrinking GPU hot tiers, so anchors really move GPU <-> CPU <-> disk.

    Snapshot levels are calibrated once (tiers do not change which snapshots are taken); recall
    shows what INT8/INT4 storage costs, tokens/s and the byte counters what the movement costs.
    Run on both fast paths: batched fetches each needed anchor once per layer, per-block refetches
    through the LRU every block.
    """
    model, task = mqar_model(ctx)
    S = ctx.cfg["tier_stress"]
    xcal = calib_seq(task, S["num_pairs"], S["queries"], S["gap"])
    base = pager_cfg(ctx, S["policy"])
    levels = None
    for name, over in TIER_CONFIGS:
        for batched in (True, False):
            key = run_key({"stage": "tier", "v": VERSION, "name": name, "over": over, "batched": batched, **S,
                           "pager": ctx.cfg["pager"], "model": ctx.cfg["mqar_model"]})
            if ctx.logger.is_done(key):
                continue
            if levels is None:
                levels = calibrate_levels(model, base, [xcal], S["budget"], ctx.device)
            pc = replace(base, batched=batched, **over)
            r = bm.eval_mqar(model, task, S["num_pairs"], S["queries"], S["gap"], S["n_seqs"], pager_cfg=pc,
                             levels=levels, device=ctx.device)
            ctx.logger.log("tier_eval", tier_config=name, batched=batched, policy=S["policy"], budget=S["budget"],
                           read_block=ctx.cfg["pager"]["read_block"], variant=ctx.variant, run_key=key, **r)
            ctx.logger.mark_done(key)
            print(f"[tier] {name:22s} {'batched' if batched else 'per-block':9s} acc={r['acc']:.3f} "
                  f"{r['tok_per_s']:,.0f} tok/s  hits hot/warm/cold {r.get('hot_hits', 0):.0f}/"
                  f"{r.get('warm_hits', 0):.0f}/{r.get('cold_hits', 0):.0f}  GPU<-CPU "
                  f"{r.get('h2d_bytes', 0) / 2 ** 20:.2f} MB  disk read {r.get('disk_read_bytes', 0) / 2 ** 20:.2f} MB",
                  flush=True)


def stage_plot(ctx):
    for event, panel, name in (("mqar_eval", "num_pairs", "pareto_mqar.png"),
                               ("passkey_eval", "gap_len", "pareto_passkey.png")):
        out = bm.plot_pareto(ctx.logger.path, ctx.path(name), event=event, panel_key=panel)
        if out:
            print(f"[plot] wrote {out}")
    md = bm.summarize(ctx.logger.path, ctx.path("summary.md"))
    print(md)


STAGES = {"selftest": stage_selftest, "train_mqar": stage_train_mqar, "gates": stage_gates,
          "mqar_grid": stage_mqar_grid, "passkey": stage_passkey, "wikitext": stage_wikitext,
          "diagnose": stage_diagnose, "tier_stress": stage_tier_stress, "profile": stage_profile,
          "plot": stage_plot}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny settings for a smoke test")
    ap.add_argument("--stages", default=",".join(ALL_STAGES))
    ap.add_argument("--out", default=None, help="output folder (default: Drive/MyDrive/vssm_pager[_quick])")
    ap.add_argument("--no-drive", action="store_true", help="log to a local folder (not durable on Colab)")
    ap.add_argument("--cold-dir", default=None, help="cold tier folder on LOCAL disk (default /content/vssm_cold)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--backend", default="auto", choices=["auto", "torch", "fla"])
    ap.add_argument("--read-block", type=int, default=None,
                    help="paged read/snapshot block size (default 64); runs with different sizes share "
                         "the log and the trained model, and are compared in summary.md")
    ap.add_argument("--model-variant", default="slow", choices=sorted(MODEL_VARIANTS),
                    help="MQAR model regime: slow (learns where to forget) or decay (a_t capped, forgets by "
                         "decay); non-default variants log to their own folder, e.g. MyDrive/vssm_pager_decay")
    args = ap.parse_args(argv)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    suffix = ("" if args.model_variant == "slow" else f"_{args.model_variant}") + ("_quick" if args.quick else "")
    out = args.out or output_dir(use_drive=not args.no_drive, subdir="MyDrive/vssm_pager" + suffix,
                                 fallback="./vssm_pager_out" + suffix)
    os.makedirs(out, exist_ok=True)
    cold = args.cold_dir or ("/content/vssm_cold" if os.path.isdir("/content") else os.path.join(out, "cold"))
    logger = JSONLLogger(os.path.join(out, "vssm_pager_metrics.jsonl"))
    cfg = make_config(args.quick)
    if args.read_block:
        cfg["pager"]["read_block"] = args.read_block
    cfg["mqar_model"].update(MODEL_VARIANTS[args.model_variant])
    ctx = SimpleNamespace(cfg=cfg, device=device, out=out, cold_dir=cold, logger=logger,
                          path=lambda name: os.path.join(out, name), _mqar=None, variant=args.model_variant)
    backend = set_backend(args.backend, device)
    env = {"device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
           "torch": torch.__version__, "python": sys.version.split()[0], "backend": backend,
           "quick": args.quick, "out": out, "cold_dir": cold, "read_block": cfg["pager"]["read_block"],
           "model_variant": args.model_variant}
    logger.log("session_start", config=ctx.cfg, **env)
    print("[env]", env)
    if device == "cpu":
        print("[env] WARNING: no GPU. Everything runs, but slowly; switch Colab to a T4 runtime.")

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stages {unknown}; choose from {ALL_STAGES}")
    failed = []
    for s in stages:
        t0 = time.perf_counter()
        print(f"\n===== stage: {s} =====", flush=True)
        try:
            STAGES[s](ctx)
            logger.log("stage_done", stage=s, wall_s=time.perf_counter() - t0)
        except Exception as e:
            logger.log("stage_error", stage=s, error=repr(e), traceback=traceback.format_exc())
            traceback.print_exc()
            failed.append(s)
            if s == "selftest":
                print("[main] selftest failed; stopping before any experiment runs.")
                break
    logger.log("session_end", failed=failed)
    print(f"\n[main] done. failed stages: {failed or 'none'}. log: {logger.path}")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
