"""vSSM-Pager on RWKV-7 G1j 7.2B, training-free (plan_rwkv7_port.md): the 1.3B pager's LayerPager on RWKV-7.

LayerPager (big_pager.py) works on any linear-state layer given its state S (H, V, K), keys, values, log
decay and write strength. RWKV-7's kernels (wrapped in big_rwkv7.py) keep S as [B, H, K, V] and read it
out as S^T r, so the adapter passes S transposed, r as the query, the l2-normalised write key k, la = the
per-key log decay w averaged over K, and b = 1. Paged layers are {0-7, 16-31}: in the round-5 layer probe
the oracle rescue at passkey 128K needed all three of those quarters, while layers 8-15 could be dropped.
Anchors fire at fixed positions, every `spacing` tokens; the prompt can be cut anywhere else (at the needle,
for the oracle reference) without moving them.

  selftest    (a) the hooked, blockwise prefill equals the plain 4K-segment prefill and stores the right
              anchors; (b) on 3 passkey-128K prompts that the oracle rescued, the oracle fused through
              LayerPager equals the oracle fused by big_rwkv7, and a first look at the real pager
              (routing hit rate, ungated fusion)
  gate_calib  margin-gate scores of the fixed pager on needle-free PG19 (gamma 0: nothing changes) give
              per-layer thresholds; how often the passkey question's token-heads clear them

    python big_pager_rwkv7.py --stages selftest,gate_calib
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

import big_rwkv7 as R
from big_baseline import first_number
from big_pager import LayerPager
from big_rwkv7 import P

DEFAULT_MODEL = "fla-hub/RWKV7-G1j-7.2B-20260831"
LAYERS = list(range(0, 8)) + list(range(16, 32))
CFG = {"block": 1024, "spacing": 2048, "gamma": 0.6, "top_k": 4, "sketch_keys": 16, "temperature": 0.1,
       "route": "mean_nf", "max_new": 12,
       # passkey 128K prompts (seeds of the confirmation run) that the all-layer oracle rescued
       "selftest": {"length": 131072, "prompts": [[0.3, 0], [0.7, 0], [0.9, 0]], "eq_len": 8192},
       "gate_calib": {"len": 65536, "n_docs": 2, "quantiles": [0.5, 0.9, 0.97, 0.99], "subsample": 16,
                      "probe_len": 131072, "probe_prompts": 2}}
QUICK = {"selftest": {"length": 8192, "prompts": [[0.5, 0]], "eq_len": 4096},
         "gate_calib": {"len": 8192, "n_docs": 1, "quantiles": [0.5, 0.9, 0.97, 0.99], "subsample": 16,
                        "probe_len": 8192, "probe_prompts": 1}}


class RWKVPager(LayerPager):
    """LayerPager whose fixed anchors fire at absolute positions (multiples of the spacing) rather than
    every E observed blocks, so extra cuts in the prefill do not move them."""

    def observe_at(self, fire, *args):
        self.cfg = {**self.cfg, "fixed_every": 1 if fire else 10 ** 9}
        self.observe(*args)


class Subsample(list):
    """Gate-score recorder that keeps every n-th score: a 64K prefill gives ~4M token-heads per layer."""

    def __init__(self, n):
        super().__init__()
        self.n = n

    def append(self, x):
        super().append(x[::self.n].clone())


class Run:
    """The pager over the paged layers, installed as big_rwkv7's post_hook."""

    def __init__(self, cfg, layers=LAYERS):
        self.cfg, self.layers = cfg, set(layers)
        self.lp = {li: RWKVPager("fixed", 0.0, dict(cfg)) for li in self.layers}
        self.collect, self.fuse_with = True, None
        self.fire = False           # whether the current segment ends at an anchor position
        self.pos_end = 0
        self.gamma, self.theta, self.record, self.gate = cfg["gamma"], None, None, "margin"
        self.route, self.topk = cfg["route"], cfg["top_k"]

    def hook(self, li, o, state, kw):
        if li not in self.layers:
            return o
        if self.fuse_with is not None and li in self.fuse_with:  # fuse first: a block only sees older anchors
            o = self.fuse_with[li].fuse(o, kw["r"], self.gamma, None if self.theta is None else self.theta[str(li)],
                                        None if self.record is None else self.record.setdefault(li, Subsample(self.cfg.get("subsample", 1))),
                                        self.gate, self.route, self.topk, "state")
        if self.collect and state is not None:
            s0 = kw.get("initial_state")
            self.lp[li].observe_at(
                self.fire,
                None if s0 is None else s0[0].float().transpose(-1, -2),       # (H, V, K)
                F.normalize(kw["k"][0].float(), dim=-1), kw["v"][0].float(),   # (T, H, K), (T, H, V)
                kw["w"][0].float().mean(-1), torch.ones_like(kw["w"][0, :, :, 0], dtype=torch.float32),
                state[0].float().transpose(-1, -2), self.pos_end)
        return o

    def n_anchors(self):
        return sum(len(p.S) for p in self.lp.values()) / len(self.lp)


def oracle_pager(S_post, cfg, layers):
    """A LayerPager holding one anchor, the exact post-needle state: fusing it is the oracle, routed and
    RMS-matched by the pager's own code (one anchor, so its routing weight is 1)."""
    out = {}
    for li in layers:
        lp = RWKVPager("fixed", 0.0, dict(cfg))
        S = S_post[li][0].float().transpose(-1, -2)                                      # (H, V, K)
        H, V, K = S.shape
        lp.S, lp.W, lp.pos = [S.half()], [S.half()], [0]
        lp.K = [torch.zeros(H, cfg["sketch_keys"], K, device=S.device, dtype=torch.half)]
        lp.M = [torch.ones(H, cfg["sketch_keys"], dtype=torch.bool, device=S.device)]
        out[li] = lp
    return out


@torch.no_grad()
def prefill(model, ids, end, run, cuts=(), keep_at=()):
    """Prefill ids[:end] in blocks of cfg block, cut also at `cuts`, with `run` (or nothing) installed.
    Anchors fire at segment ends that are multiples of the spacing. Returns the states at the end and the
    recurrent states at each position in keep_at."""
    cfg = run.cfg if run else CFG
    pts = sorted({0, end} | set(range(0, end, cfg["block"])) | {c for c in cuts if 0 < c < end})
    st, kept = {}, {}
    P.post_hook = run.hook if run else None
    try:
        for a, b in zip(pts, pts[1:]):
            if run:
                run.pos_end, run.fire = b, b % cfg["spacing"] == 0
            _, _, st = R.run_segment(model, ids[a:b], st)
            if b in keep_at:
                kept[b] = R.recurrent_only(st)
    finally:
        P.post_hook = None
    return st, kept


@torch.no_grad()
def answer(model, ids, pq, st, run=None, fuse_with=None, gamma=None, theta=None, oracle=None, max_new=12,
           record=None):
    """Answer the question ids[pq:] from states st. run + fuse_with: pager fusion (no new anchors);
    oracle: big_rwkv7's own oracle fusion (P.anchors, all layers)."""
    if run is not None:
        run.collect, run.fuse_with = False, fuse_with
        run.gamma = run.cfg["gamma"] if gamma is None else gamma
        run.theta, run.record = theta, record
        for lp in (fuse_with or {}).values():
            lp.locked = None
        P.post_hook = run.hook
    if oracle is not None:
        P.anchors, P.gamma = oracle, (CFG["gamma"] if gamma is None else gamma)
    try:
        h, pkv, _ = R.run_segment(model, ids[pq:], st)
        out = R.decode(model, h, pkv, max_new)
    finally:
        P.post_hook, P.anchors = None, None
        if run is not None:
            run.fuse_with = None
    return out


def log(ctx, event, **kw):
    with open(ctx.log_path, "a") as f:
        f.write(json.dumps({"event": event, "model": ctx.args.model, "time": time.time(), **kw}) + "\n")


def confirm_prompt(tok, L, d, i):
    """The passkey prompts of the confirmation / layer-probe runs (same seeds)."""
    return R.oracle_prompt("passkey", tok, L, d, random.Random(f"rwkv7-oracle-passkey-{L}-{d}-{i}"),
                           R.CFG["oracle"])


@torch.no_grad()
def stage_selftest(ctx):
    model, tok, C = ctx.model, ctx.tok, ctx.cfg
    # (a) hooked blockwise prefill (pager collecting, nothing fused) == plain 4K-segment prefill
    ids = R.pg19(tok, C["selftest"]["eq_len"] + 1, 1)[0][:C["selftest"]["eq_len"]]
    st_plain = {}
    for s in range(0, len(ids), 4096):
        _, _, st_plain = R.run_segment(model, ids[s:s + 4096], st_plain)
    run = Run(C)
    st, _ = prefill(model, ids, len(ids), run)
    err_state = max(((st[li].float() - st_plain[li].float()).abs().max() / st_plain[li].float().abs().max()).item()
                    for li in range(ctx.n_layers))
    n_exp = len(ids) // C["spacing"]
    li0 = LAYERS[0]
    lp = run.lp[li0]
    pos_ok = lp.pos == [C["spacing"] * (j + 1) for j in range(n_exp)]
    # the last anchor (fired at the end of the prompt, if the length is a multiple of the spacing) is the final state
    last_ok = None
    if len(ids) % C["spacing"] == 0:
        last_ok = ((lp.S[-1].float() - st[li0][0].float().transpose(-1, -2)).abs().max()
                   / st[li0].float().abs().max()).item()
    print(f"[selftest a] blockwise (R={C['block']}) vs 4K-segment prefill: max state rel err {err_state:.2e}; "
          f"anchors per paged layer {run.n_anchors():.1f} (expected {n_exp}), positions ok {pos_ok}, "
          f"last anchor vs final state rel err {last_ok}", flush=True)
    log(ctx, "selftest_equal", max_state_rel_err=err_state, n_anchors=run.n_anchors(), expected=n_exp,
        positions_ok=pos_ok, last_anchor_rel_err=last_ok)
    if not (err_state < 5e-2 and pos_ok and run.n_anchors() == n_exp):
        raise RuntimeError("the hooked blockwise prefill does not reproduce the plain prefill / anchors")

    # (b) oracle through LayerPager == oracle through big_rwkv7, and a first look at the real pager
    L = C["selftest"]["length"]
    rows = []
    for d, i in C["selftest"]["prompts"]:
        t0 = time.perf_counter()
        ids, num, (p0, p1, pq) = confirm_prompt(tok, L, d, i)
        run = Run(C)
        st, kept = prefill(model, ids, pq, run, cuts=(p0, p1), keep_at=(p0, p1))
        tp = time.perf_counter() - t0
        # the needle's anchor: the first one that fires after the needle ends
        target = next((p for p in run.lp[LAYERS[0]].pos if p >= p1), None)
        row = {"depth": d, "i": i, "num": num, "span": [p0, p1, pq], "prefill_s": tp,
               "n_anchors": run.n_anchors(), "target_anchor": target}
        conds = {
            "base": dict(),
            "oracle_r7": dict(oracle=kept[p1]),                                         # big_rwkv7's fusion
            "oracle_lp_all": dict(run=run, fuse_with=oracle_pager(kept[p1], C, range(ctx.n_layers))),
            "oracle_lp_paged": dict(run=run, fuse_with=oracle_pager(kept[p1], C, LAYERS)),
            "pager_g0.25": dict(run=run, fuse_with=run.lp, gamma=0.25),
            "pager_g0.6": dict(run=run, fuse_with=run.lp, gamma=0.6),
        }
        for name, kw in conds.items():
            if name == "oracle_lp_all":
                run.layers = set(range(ctx.n_layers))     # the all-layer oracle needs the hook on every layer
            out = tok.decode(answer(model, ids, pq, st, max_new=C["max_new"], **kw))
            run.layers = set(LAYERS)
            row[name], row[name + "_out"] = int(first_number(out) == num), out
            if name.startswith("pager"):
                hits = [target in run.lp[li].last_top for li in LAYERS]
                row[name + "_hit"] = sum(hits) / len(hits)
                row[name + "_top_l0"] = run.lp[LAYERS[0]].last_top
        rows.append(row)
        log(ctx, "selftest_row", **row)
        print(f"[selftest b] d={d} i={i} want {num} (prefill {tp:.0f}s, {row['n_anchors']:.0f} anchors/layer, "
              f"needle anchor at {target}): " + " ".join(f"{n}={row[n]}" for n in conds)
              + f" | routing hit g0.25 {row['pager_g0.25_hit']:.2f}", flush=True)
        for n in conds:
            print(f"      {n}: {row[n + '_out']!r}", flush=True)
    # fp16 can flip a late token, so the test is that the answers agree; identical text is reported too
    same = all(r["oracle_lp_all"] == r["oracle_r7"] for r in rows)
    same_text = all(r["oracle_lp_all_out"] == r["oracle_r7_out"] for r in rows)
    acc = {n: sum(r[n] for r in rows) / len(rows) for n in conds}
    print(f"[selftest b] oracle via LayerPager agrees with oracle via big_rwkv7 on every prompt: {same} "
          f"(identical text: {same_text}); acc {acc}", flush=True)
    log(ctx, "selftest_oracle", same_answers=same, same_text=same_text, acc=acc, n=len(rows))
    if not same:
        raise RuntimeError("the oracle fused through LayerPager differs from big_rwkv7's oracle fusion")


@torch.no_grad()
def stage_gate_calib(ctx):
    model, tok, C = ctx.model, ctx.tok, ctx.cfg
    G = C["gate_calib"]
    rec = {}
    t0 = time.perf_counter()
    for doc in R.pg19(tok, G["len"] + 1, G["n_docs"]):
        run = Run({**C, "subsample": G["subsample"]})
        run.fuse_with, run.gamma, run.record = run.lp, 0.0, rec      # fuse with gamma 0: scores only
        prefill(model, doc, G["len"], run)
    scores = {li: torch.cat(v) for li, v in rec.items()}
    th = {str(q): {str(li): torch.quantile(sc[torch.randperm(sc.numel())[:1_000_000]], q).item()
                   for li, sc in scores.items()} for q in G["quantiles"]}
    tc = time.perf_counter() - t0
    # the passkey question's token-heads (needle at depth 0.1, 128K; not the evaluation prompts)
    qrec, frac_hit = {}, []
    for j in range(G["probe_prompts"]):
        ids, num, (p0, p1, pq) = R.oracle_prompt("passkey", tok, G["probe_len"], 0.1, random.Random(f"gate-probe-{j}"),
                                                 R.CFG["oracle"])
        run = Run(C)
        st, _ = prefill(model, ids, pq, run)
        target = next((p for p in run.lp[LAYERS[0]].pos if p >= p1), None)
        answer(model, ids, pq, st, run=run, fuse_with=run.lp, gamma=0.0, record=qrec, max_new=1)
        frac_hit.append(sum(target in run.lp[li].last_top for li in LAYERS) / len(LAYERS))
    qs = {li: torch.cat(v) for li, v in qrec.items()}
    pass_rate = {q: sum((qs[li] >= th[q][str(li)]).float().mean().item() for li in qs) / len(qs) for q in th}
    print(f"[gate] PG19 {G['n_docs']} x {G['len']} ({tc:.0f}s): thresholds (mean over layers) "
          + ", ".join(f"q{q}: {sum(t.values()) / len(t):.3f}" for q, t in th.items())
          + "; share of passkey-question token-heads above them: "
          + ", ".join(f"q{q}: {v:.3f}" for q, v in pass_rate.items())
          + f"; routing hit on the probe questions {sum(frac_hit) / len(frac_hit):.2f}", flush=True)
    log(ctx, "gate_calibration", thresholds=th, question_pass_rate=pass_rate, routing_hit=frac_hit,
        pg19_score_mean={str(li): sc.mean().item() for li, sc in scores.items()},
        question_score_mean={str(li): sc.mean().item() for li, sc in qs.items()},
        question_pass_by_layer={str(q): {str(li): (qs[li] >= th[str(q)][str(li)]).float().mean().item() for li in qs}
                                for q in G["quantiles"]})


STAGES = {"selftest": stage_selftest, "gate_calib": stage_gate_calib}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="selftest,gate_calib")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="pager_rwkv7_out")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    cfg = {k: ({**v, **QUICK.get(k, {})} if isinstance(v, dict) else v) if args.quick else v for k, v in CFG.items()}
    ctx = SimpleNamespace(args=args, cfg=cfg, log_path=os.path.join(args.out, "pager_rwkv7.jsonl"))
    t0 = time.perf_counter()
    ctx.model, ctx.tok, _ = R.load(args.model)
    ctx.n_layers = R.install(ctx.model)
    print(f"[load] {args.model}: {ctx.n_layers} RWKV-7 layers wrapped, {time.perf_counter() - t0:.0f}s; paged layers "
          f"{LAYERS}", flush=True)
    failed = []
    for s in args.stages.split(","):
        print(f"\n===== stage: {s} =====", flush=True)
        try:
            STAGES[s](ctx)
        except Exception as e:
            traceback.print_exc()
            failed.append(s)
            log(ctx, "stage_failed", stage=s, error=f"{type(e).__name__}: {e}")
            if s == "selftest":
                break
    print(f"\n[main] done. failed stages: {', '.join(failed) or 'none'}. log: {ctx.log_path}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
