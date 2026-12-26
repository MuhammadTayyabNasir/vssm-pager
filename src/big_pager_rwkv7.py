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
from big_pager import LayerPager, rms_match
from big_rwkv7 import P

DEFAULT_MODEL = "fla-hub/RWKV7-G1j-7.2B-20260831"
LAYERS = list(range(0, 8)) + list(range(16, 32))
CFG = {"block": 1024, "spacing": 2048, "gamma": 0.6, "top_k": 4, "sketch_keys": 16, "temperature": 0.1,
       "route": "mean_nf", "max_new": 12,
       # passkey 128K prompts (seeds of the confirmation run) that the all-layer oracle rescued
       "selftest": {"length": 131072, "prompts": [[0.3, 0], [0.7, 0], [0.9, 0]], "eq_len": 8192},
       "gate_calib": {"len": 65536, "n_docs": 2, "quantiles": [0.5, 0.9, 0.97, 0.99], "subsample": 16,
                      "probe_len": 131072, "probe_prompts": 2},
       # step 2: the confirmation run's 20 passkey-128K prompts; conditions = (name, layer set, gamma, gate quantile)
       "recall": {"lengths": [131072], "depths": [0.1, 0.3, 0.5, 0.7, 0.9], "per_depth": 4, "oracle_gamma": 0.6,
                  "conditions": [["pager_g0.25", "paged", 0.25, None], ["gate90_g0.6", "paged", 0.6, 0.9],
                                 ["gate97_g0.6", "paged", 0.6, 0.97], ["gate99_g0.6", "paged", 0.6, 0.99],
                                 ["all_gate97_g0.6", "all", 0.6, 0.97], ["all_gate99_g0.6", "all", 0.6, 0.99]],
                  "control": ["pager_g0.25", "gate97_g0.6", "gate99_g0.6", "all_gate99_g0.6"]},
       # step 2b (fusion diagnostic): paged layers, gamma 0.6; conditions = (name, fuse_x options, gate quantile)
       "diag": {"length": 131072, "gamma": 0.6,
                "prompts": [[d, i] for d in (0.1, 0.3, 0.5, 0.7, 0.9) for i in range(4)],
                "conditions": [["ref_gate90", {"gate": "tokenhead"}, 0.9],
                               ["forced", {"force": True}, None],
                               ["forced_gate90", {"force": True, "gate": "tokenhead"}, 0.9],
                               ["forced_head90", {"force": True, "gate": "head"}, 0.9],
                               ["top1", {"topk": 1}, None],
                               ["top1_gate90", {"topk": 1, "gate": "tokenhead"}, 0.9],
                               ["top1_head90", {"topk": 1, "gate": "head"}, 0.9],
                               ["top1_head99", {"topk": 1, "gate": "head"}, 0.99],
                               ["top4_t0.02", {"temperature": 0.02}, None],
                               ["top4_t0.02_gate90", {"temperature": 0.02, "gate": "tokenhead"}, 0.9]],
                "control": ["top1", "top1_gate90", "top1_head90", "top1_head99", "top4_t0.02", "top4_t0.02_gate90"]},
       # step 3: PG19 perplexity with always-on fusion; step 5: speed and memory
       "ppl": {"len": 131072, "n_docs": 2, "bins": [8192, 32768, 65536, 98304, 131072]},
       "throughput": {"lengths": [32768, 65536, 131072], "decode": 32},
       "win_calib": {"len": 65536, "src_len": 131072, "skip": 2, "n_docs": 2, "Ws": [16, 64],
                     "quantiles": [0.9, 0.97, 0.99], "subsample": 16}}
QUICK = {"selftest": {"length": 8192, "prompts": [[0.5, 0]], "eq_len": 4096},
         "gate_calib": {"len": 8192, "n_docs": 1, "quantiles": [0.5, 0.9, 0.97, 0.99], "subsample": 16,
                        "probe_len": 8192, "probe_prompts": 1},
         "recall": {"lengths": [8192], "depths": [0.5], "per_depth": 1},
         "diag": {"length": 8192, "prompts": [[0.5, 0]]},
         "ppl": {"len": 8192, "n_docs": 1, "bins": [4096, 8192]},
         "throughput": {"lengths": [4096, 8192], "decode": 4},
         "win_calib": {"len": 8192, "src_len": 8192, "skip": 1, "n_docs": 1, "Ws": [16, 64],
                       "quantiles": [0.9, 0.97, 0.99], "subsample": 16}}


class RWKVPager(LayerPager):
    """LayerPager whose fixed anchors fire at absolute positions (multiples of the spacing) rather than
    every E observed blocks, so extra cuts in the prefill do not move them.

    Round 4 (speed): no host sync per block. LayerPager.observe called .item() on the decay sum and fuse_x on
    the fused-token count in every layer of every block, so the CPU waited for each layer's GPU work before
    queueing the next one (prefill +100%). The decay sum is only needed by the forget trigger, and the fused
    count is kept on the GPU and read when the stage asks for it (the `fused` property)."""

    @property
    def fused(self):
        return float(self._fused)

    @fused.setter
    def fused(self, v):
        self._fused = v

    def observe(self, S0, k, v, la, b, S_end, pos):
        if self.policy != "fixed":
            return LayerPager.observe(self, S0, k, v, la, b, S_end, pos)
        # LayerPager.observe for the fixed policy, minus self.cum (forget trigger only, a host sync)
        w = b * ((v - torch.einsum("hvk,thk->thv", S0, k)) if S0 is not None else v).norm(dim=-1)
        ks = k if self.buf_k is None else torch.cat((self.buf_k, k))
        ws = w if self.buf_w is None else torch.cat((self.buf_w, w))
        idx = ws.topk(min(self.cfg["sketch_keys"], ks.shape[0]), dim=0).indices        # (m, H)
        self.buf_k = torch.gather(ks, 0, idx[..., None].expand(-1, -1, ks.shape[-1]))
        self.buf_w = torch.gather(ws, 0, idx)
        self.cumh = la.sum(0) if self.cumh is None else self.cumh + la.sum(0)
        self.blocks += 1
        if self.blocks % self.cfg["fixed_every"] == 0:
            Se = S_end.float()
            m = self.cfg["sketch_keys"]
            key = self.buf_k.transpose(0, 1)                                            # (H, m', K)
            mask = torch.ones(key.shape[0], m, dtype=torch.bool, device=key.device)
            if key.shape[1] < m:
                mask[:, key.shape[1]:] = False
                key = torch.cat((key, key.new_zeros(key.shape[0], m - key.shape[1], key.shape[2])), 1)
            if self.cfg.get("keep_w", True):
                W = Se if self.S_last is None else Se - torch.exp(self.cumh.float())[:, None, None] * self.S_last.float()
                self.W.append(W.half())
            else:
                self.W.append(Se.new_zeros(0))
            self.S.append(Se.half())
            self.K.append(key.half())
            self.M.append(mask)
            self.pos.append(pos)
            self._new_segment(self.S[-1])

    def observe_at(self, fire, *args):
        self.cfg = {**self.cfg, "fixed_every": 1 if fire else 10 ** 9}
        n = len(self.S)
        self.observe(*args)
        if len(self.S) > n and not self.cfg.get("keep_w", True):
            self.W[-1] = self.W[-1].new_zeros(0)

    def fuse_x(self, o, q, gamma, theta, opt):
        """LayerPager.fuse (route mean_nf, margin gate, state readout) with the step-2b knobs in opt:
          target   position of the needle anchor (diagnostics: its routing rank and softmax weight, set on
                   the question pass in self.diag)
          force    fuse only the target anchor (weight 1), skipping routing
          topk, temperature   override the routing set size / softmax temperature
          gate     None (always fuse), "tokenhead" (LayerPager's per token-head margin gate) or "head": a head
                   is fused at every token iff any question token clears theta in it; decided on the question
                   pass and kept while decoding (self.head_keep)"""
        if not self.S:
            return o
        cfg = self.cfg
        qn = F.normalize(q[0].float(), dim=-1)                                          # (T, H, K)
        K, M = torch.stack(self.K).float(), torch.stack(self.M)
        s = torch.einsum("thd,nhmd->thnm", qn, K).masked_fill(~M.permute(1, 0, 2)[None], -1e4).amax(-1)  # (T, H, N)
        pres = s[:, :, -1]
        if self.buf_k is not None:
            pres = torch.maximum(pres, torch.einsum("thd,mhd->thm", qn, self.buf_k.float()).amax(-1))
        past = s[:, :, :-1].amax(-1) if s.shape[-1] > 1 else torch.full_like(pres, -2.0)
        score = past - pres                                                             # (T, H)
        skip = 1 if len(self.S) > 1 else 0
        sr = s[:, :, skip:]
        mean = sr.mean((0, 1))
        question = q.shape[1] > 1
        tgt = self.pos.index(opt["target"]) if opt.get("target") in self.pos else None
        if question:
            self.diag = {}
            if tgt is not None and tgt >= skip:
                self.diag["rank"] = int((mean.argsort(descending=True) == tgt - skip).nonzero()[0].item()) + 1
                self.diag["n"] = int(sr.shape[-1])
        if opt.get("force"):
            if tgt is None:
                return o
            top = torch.tensor([tgt], device=s.device)
        else:
            top = mean.topk(min(opt.get("topk") or cfg["top_k"], sr.shape[-1])).indices + skip
        g = torch.softmax(s[:, :, top] / (opt.get("temperature") or cfg["temperature"]), dim=-1)  # (T, H, k)
        if question:
            tl = top.tolist()
            self.last_top = [self.pos[i] for i in tl]
            self.diag["weight"] = g[..., tl.index(tgt)].mean().item() if tgt in tl else 0.0
            Sk = torch.stack([self.S[i] for i in tl]).float()
        else:   # prefill blocks and decoded tokens: index on the GPU, no host sync
            Sk = torch.stack(self.S).index_select(0, top).float()
        r = torch.einsum("khvd,thd->thkv", Sk, qn) * qn.shape[-1] ** -0.5
        o32 = o[0].float()
        r = rms_match(r, o32[:, :, None])
        f = (g[..., None] * r).sum(2)                                                   # (T, H, V)
        gate = opt.get("gate")
        if gate == "win" or opt.get("calib_W"):
            # windowed gate: a token-head is fused iff the margin score cleared theta somewhere in the last W
            # tokens (this call's and the previous calls', carried in win_buf), so the decision does not depend
            # on how long a call is (a 20-token question vs a 1024-token prefill block)
            Ws = opt.get("calib_W") or [opt["W"]]
            buf = getattr(self, "win_buf", None)
            full = score if buf is None else torch.cat((buf, score))
            nb = 0 if buf is None else buf.shape[0]

            def wmax(W):
                x = F.pad(full.T[:, None], (W - 1, 0), value=-1e4)                       # (H, 1, N + W - 1)
                return F.max_pool1d(x, W, stride=1)[:, 0].T[nb:]                        # (T, H)

            self.win_buf = full[-(max(Ws) - 1):] if max(Ws) > 1 else None
            if opt.get("calib_W"):
                rec = self.__dict__.setdefault("win_rec", {})
                for W in Ws:
                    rec.setdefault(W, []).append(wmax(W).flatten()[::opt.get("sub", 1)].cpu())
                return o
        if gate is not None:
            if gate == "win":
                keep = (wmax(opt["W"]) >= theta).float()
            elif gate == "tokenhead":
                keep = (score >= theta).float()
            elif gate == "head":
                if question or getattr(self, "head_keep", None) is None:
                    self.head_keep = (score >= theta).any(0).float()                    # (H,)
                keep = self.head_keep[None].expand_as(score)
            else:
                raise ValueError(gate)
            f = f * keep[..., None]
            self._fused = self._fused + keep.sum()                                     # stays on the GPU
            self.seen += keep.numel()
        return (o32 + gamma * f)[None].to(o.dtype)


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
        self.opt = None             # step-2b options for RWKVPager.fuse_x (None: LayerPager.fuse)

    def hook(self, li, o, state, kw):
        if li not in self.layers:
            return o
        if self.fuse_with is not None and li in self.fuse_with and self.opt is not None:
            o = self.fuse_with[li].fuse_x(o, kw["r"], self.gamma, None if self.theta is None else self.theta[str(li)],
                                          self.opt)
        elif self.fuse_with is not None and li in self.fuse_with:  # fuse first: a block only sees older anchors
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
        run = Run({**C, "subsample": G["subsample"]}, ctx.collect_layers)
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
        run = Run(C, ctx.collect_layers)
        st, _ = prefill(model, ids, pq, run)
        target = next((p for p in run.lp[LAYERS[0]].pos if p >= p1), None)
        answer(model, ids, pq, st, run=run, fuse_with=run.lp, gamma=0.0, record=qrec, max_new=1)
        frac_hit.append(sum(target in run.lp[li].last_top for li in run.lp) / len(run.lp))
    qs = {li: torch.cat(v) for li, v in qrec.items()}
    pass_rate = {q: sum((qs[li] >= th[q][str(li)]).float().mean().item() for li in qs) / len(qs) for q in th}
    print(f"[gate] PG19 {G['n_docs']} x {G['len']} ({tc:.0f}s): thresholds (mean over layers) "
          + ", ".join(f"q{q}: {sum(t.values()) / len(t):.3f}" for q, t in th.items())
          + "; share of passkey-question token-heads above them: "
          + ", ".join(f"q{q}: {v:.3f}" for q, v in pass_rate.items())
          + f"; routing hit on the probe questions {sum(frac_hit) / len(frac_hit):.2f}", flush=True)
    ctx.thresholds = th
    log(ctx, "gate_calibration", layers=sorted(run.lp), thresholds=th, question_pass_rate=pass_rate, routing_hit=frac_hit,
        pg19_score_mean={str(li): sc.mean().item() for li, sc in scores.items()},
        question_score_mean={str(li): sc.mean().item() for li, sc in qs.items()},
        question_pass_by_layer={str(q): {str(li): (qs[li] >= th[str(q)][str(li)]).float().mean().item() for li in qs}
                                for q in G["quantiles"]})


def mcnemar(a, b):
    """Exact two-sided McNemar p of paired 0/1 lists a vs b; returns (wins of a, losses of a, p)."""
    w = sum(x and not y for x, y in zip(a, b))
    lo = sum(y and not x for x, y in zip(a, b))
    n = w + lo
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(w, lo) + 1)) / 2 ** n) if n else 1.0
    return w, lo, p


@torch.no_grad()
def stage_recall(ctx):
    """Passkey with the real pager. Anchors are collected in every layer of ctx.collect_layers on one prefill
    per prompt; each condition fuses a layer set (paged = LAYERS, all = every collected layer), optionally
    gated at a PG19 quantile. Control: the pager run on the same prompt with the needle cut out, its anchors
    fused into the real prompt's question."""
    model, tok, C = ctx.model, ctx.tok, ctx.cfg
    Q = C["recall"]
    th = ctx.thresholds
    allL = sorted(ctx.collect_layers)
    sets = {"paged": [li for li in LAYERS if li in ctx.collect_layers], "all": allL}
    names = ["base", "oracle"] + [c[0] for c in Q["conditions"]] + [f"ctrl_{c[0]}" for c in Q["conditions"] if c[0] in Q["control"]]
    for L in Q["lengths"]:
        t0, rows = time.perf_counter(), []
        for d in Q["depths"]:
            for i in range(Q["per_depth"]):
                tp = time.perf_counter()
                ids, num, (p0, p1, pq) = confirm_prompt(tok, L, d, i)
                run = Run(C, allL)
                st, kept = prefill(model, ids, pq, run, cuts=(p0, p1), keep_at=(p1,))
                ctrl_ids = ids[:p0] + ids[p1:]                           # the same prompt without the needle
                ctrl = Run(C, allL)
                prefill(model, ctrl_ids, pq - (p1 - p0), ctrl)
                target = next((p for p in run.lp[allL[0]].pos if p >= p1), None)
                row = {"depth": d, "i": i, "num": num, "span": [p0, p1, pq], "target_anchor": target,
                       "n_anchors": run.n_anchors(), "prefill_s": time.perf_counter() - tp}
                out = tok.decode(answer(model, ids, pq, st, max_new=C["max_new"]))
                row["base"], row["base_out"] = int(first_number(out) == num), out
                out = tok.decode(answer(model, ids, pq, st, oracle=kept[p1], gamma=Q["oracle_gamma"], max_new=C["max_new"]))
                row["oracle"], row["oracle_out"] = int(first_number(out) == num), out
                for name, layer_set, gamma, q in Q["conditions"]:
                    for src, pre in ((run, ""), (ctrl, "ctrl_")):
                        if pre and name not in Q["control"]:
                            continue
                        fw = {li: src.lp[li] for li in sets[layer_set]}
                        theta = None if q is None else th[str(q)]
                        # the hook runs on every collected layer; fuse_with limits fusion to the chosen set
                        run.layers = set(allL)
                        for lp in fw.values():
                            lp.fused = lp.seen = 0
                        out = tok.decode(answer(model, ids, pq, st, run=run, fuse_with=fw, gamma=gamma, theta=theta,
                                                max_new=C["max_new"]))
                        row[pre + name], row[pre + name + "_out"] = int(first_number(out) == num), out
                        seen = sum(lp.seen for lp in fw.values())
                        row[pre + name + "_fused_share"] = sum(lp.fused for lp in fw.values()) / seen if seen else 1.0
                        if not pre:
                            row[name + "_hit"] = sum(target in fw[li].last_top for li in fw) / len(fw)
                rows.append(row)
                log(ctx, "recall_row", length=L, **row)
                print(f"    [{len(rows)}] d={d} i={i} want {num} ({row['prefill_s']:.0f}s): "
                      + " ".join(f"{n}={row[n]}" for n in names), flush=True)
                for n in names:
                    print(f"        {n}: {row[n + '_out']!r}", flush=True)
                del run, ctrl, st
                torch.cuda.empty_cache()
        acc = {n: sum(r[n] for r in rows) / len(rows) for n in names}
        vs_base = {n: mcnemar([r[n] for r in rows], [r["base"] for r in rows]) for n in names if n != "base"}
        vs_ctrl = {n: mcnemar([r[n] for r in rows], [r["ctrl_" + n] for r in rows]) for n in names if "ctrl_" + n in names}
        hit = {n: sum(r[n + "_hit"] for r in rows) / len(rows) for n, *_ in Q["conditions"]}
        fused = {n: sum(r[n + "_fused_share"] for r in rows) / len(rows) for n in names if n + "_fused_share" in rows[0]}
        print(f"[recall] passkey L={L} n={len(rows)} ({time.perf_counter() - t0:.0f}s): "
              + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()), flush=True)
        print("  vs base: " + "; ".join(f"{n} +{w}/-{lo} p={p:.4f}" for n, (w, lo, p) in vs_base.items()), flush=True)
        print("  vs control: " + "; ".join(f"{n} +{w}/-{lo} p={p:.4f}" for n, (w, lo, p) in vs_ctrl.items()), flush=True)
        print(f"  routing hit {hit}; fused share of question token-heads {fused}", flush=True)
        log(ctx, "recall", length=L, acc=acc, vs_base=vs_base, vs_control=vs_ctrl, routing_hit=hit, fused_share=fused,
            conditions=Q["conditions"], n=len(rows), wall_s=time.perf_counter() - t0)


@torch.no_grad()
def stage_diag(ctx):
    """Step 2b: why the real pager (routing hit 1.00) stays far below the oracle on passkey 128K. On one
    prefill per prompt (plus the needle-free control), fuse the paged layers with: the needle anchor forced
    (no routing), with and without the gate; routed top-1; a sharper softmax; a per-head gate decided on the
    question. Logs the needle anchor's routing rank and softmax weight per layer."""
    model, tok, C = ctx.model, ctx.tok, ctx.cfg
    Q = {**C["diag"], **(ctx.diag or {})}
    C = {**C, "spacing": Q.get("spacing", C["spacing"])}
    th, L, gamma = ctx.thresholds, Q["length"], Q["gamma"]
    task, needles = Q.get("task", "passkey"), Q.get("needles", 4)
    pf = Q.get("prefill_fuse")   # step 3e: {"opt", "q", "gamma"}: the pager fuses (and collects) during the prefill
    names = ["base"] + ([] if pf else ["oracle"]) + [c[0] for c in Q["conditions"]] + [f"ctrl_{n}" for n in Q["control"]]

    def arm(r):
        if pf:
            r.fuse_with, r.gamma, r.theta, r.opt = r.lp, pf["gamma"], th[str(pf["q"])], dict(pf["opt"])
            for lp in r.lp.values():
                lp.fused = lp.seen = 0
                lp.head_keep, lp.diag, lp.win_buf = None, {}, None
        return r

    def disarm(r):
        share = None
        if pf:
            seen = sum(lp.seen for lp in r.lp.values())
            share = sum(lp.fused for lp in r.lp.values()) / seen if seen else 1.0
            r.fuse_with, r.opt, r.theta = None, None, None
        return share
    t0, rows = time.perf_counter(), []
    for d, i in ctx.prompts or Q["prompts"]:
        tp = time.perf_counter()
        if task == "passkey":
            ids, num, (p0, p1, pq) = confirm_prompt(tok, L, d, i)
        else:   # the seeds of the screen's multikey oracle cells
            ids, num, (p0, p1, pq) = R.oracle_prompt(task, tok, L, d, random.Random(f"rwkv7-oracle-{task}{needles}-{L}-{d}-{i}"),
                                                     {**R.CFG["oracle"], "multikey_needles": needles})
        run = arm(Run(C, LAYERS))
        st, kept = prefill(model, ids, pq, run, cuts=(p0, p1), keep_at=(p1,))
        pf_share = disarm(run)
        target = next((p for p in run.lp[LAYERS[0]].pos if p >= p1), None)
        ctrl = arm(Run(C, LAYERS))
        prefill(model, ids[:p0] + ids[p1:], pq - (p1 - p0), ctrl)
        pf_share_ctrl = disarm(ctrl)
        row = {"depth": d, "i": i, "num": num, "span": [p0, p1, pq], "target_anchor": target,
               "n_anchors": run.n_anchors(), "prefill_s": time.perf_counter() - tp,
               "prefill_fuse": pf, "prefill_fused_share": pf_share, "prefill_fused_share_ctrl": pf_share_ctrl}
        # with prefill_fuse, "base" = the prefill-fused state answered with no question-time fusion
        out = tok.decode(answer(model, ids, pq, st, max_new=C["max_new"]))
        row["base"], row["base_out"] = int(first_number(out) == num), out
        if not pf:
            out = tok.decode(answer(model, ids, pq, st, oracle=kept[p1], gamma=0.6, max_new=C["max_new"]))
            row["oracle"], row["oracle_out"] = int(first_number(out) == num), out
        for name, opt, q in Q["conditions"]:
            for src, pre in ((run, ""), (ctrl, "ctrl_")):
                if pre and name not in Q["control"]:
                    continue
                fw = src.lp
                for lp in fw.values():
                    lp.fused = lp.seen = 0
                    lp.head_keep, lp.diag, lp.win_buf = None, {}, None
                # on the control the target position only feeds the diagnostics (force is never used there)
                run.opt = {**opt, "target": target}
                try:
                    out = tok.decode(answer(model, ids, pq, st, run=run, fuse_with=fw, gamma=gamma,
                                            theta=None if q is None else th[str(q)], max_new=C["max_new"]))
                finally:
                    run.opt = None
                key = pre + name
                row[key], row[key + "_out"] = int(first_number(out) == num), out
                seen = sum(lp.seen for lp in fw.values())
                row[key + "_fused_share"] = sum(lp.fused for lp in fw.values()) / seen if seen else 1.0
                if not pre:
                    ranks = {str(li): lp.diag.get("rank") for li, lp in fw.items()}
                    wts = {str(li): lp.diag.get("weight") for li, lp in fw.items()}
                    row[name + "_rank"], row[name + "_weight"] = ranks, wts
                    rk = [v for v in ranks.values() if v is not None]
                    row[name + "_rank1"] = sum(v == 1 for v in rk) / len(rk) if rk else float("nan")
                    wv = [v for v in wts.values() if v is not None]
                    row[name + "_wmean"] = sum(wv) / len(wv) if wv else float("nan")
        rows.append(row)
        log(ctx, "diag_row", length=L, task=task, needles=needles, spacing=C["spacing"], **row)
        n0 = Q["conditions"][0][0]
        print(f"    [{len(rows)}] d={d} i={i} want {num} ({row['prefill_s']:.0f}s; needle anchor rank-1 in "
              f"{row[n0 + '_rank1']:.2f} of layers, weight {row[n0 + '_wmean']:.2f} under {n0}): "
              + " ".join(f"{n}={row[n]}" for n in names), flush=True)
        for n in names:
            print(f"        {n}: {row[n + '_out']!r}", flush=True)
        del run, ctrl, st
        torch.cuda.empty_cache()
    acc = {n: sum(r[n] for r in rows) / len(rows) for n in names}
    vs_base = {n: mcnemar([r[n] for r in rows], [r["base"] for r in rows]) for n in names if n != "base"}
    vs_ctrl = {n: mcnemar([r[n] for r in rows], [r["ctrl_" + n] for r in rows]) for n in Q["control"]}
    fused = {n: sum(r[n + "_fused_share"] for r in rows) / len(rows) for n in names if n + "_fused_share" in rows[0]}
    print(f"[diag] {task}{needles if task != 'passkey' else ''} L={L} spacing={C['spacing']} n={len(rows)} ({time.perf_counter() - t0:.0f}s): "
          + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()), flush=True)
    print("  vs base: " + "; ".join(f"{n} +{w}/-{lo} p={p:.4f}" for n, (w, lo, p) in vs_base.items()), flush=True)
    print("  vs control: " + "; ".join(f"{n} +{w}/-{lo} p={p:.4f}" for n, (w, lo, p) in vs_ctrl.items()), flush=True)
    print(f"  fused share {fused}", flush=True)
    if pf:
        print(f"  prefill fused share {sum(r['prefill_fused_share'] for r in rows) / len(rows):.4f} "
              f"(control prefill {sum(r['prefill_fused_share_ctrl'] for r in rows) / len(rows):.4f})", flush=True)
    log(ctx, "diag", length=L, task=task, needles=needles, spacing=C["spacing"], prefill_fuse=pf, acc=acc, vs_base=vs_base, vs_control=vs_ctrl, fused_share=fused,
        conditions=Q["conditions"], n=len(rows), wall_s=time.perf_counter() - t0)


BABI_INSTR = ("I will give you context with the facts about positions of different persons hidden in some random text "
              "and a question. You need to answer the question based only on the information from the facts. If a "
              "person was in different locations, use the latest location to answer the question.\n\n<context>\n")


BABI_INSTR_QA5 = ("I will give you context with the facts about people giving objects to each other, hidden in some "
                  "random text, and a question. You need to answer the question based only on the information from "
                  "the facts. Answer with one word: a person's name or an object.\n\n<context>\n")


BABI_INSTR_QA4 = ("I will give you context with the facts about how rooms are placed relative to each other, hidden in "
                  "some random text, and a question. You need to answer the question based only on the information "
                  "from the facts. Answer with one word: the name of a room.\n\n<context>\n")
QA4_DIRS = ("north", "south", "east", "west")


def babi_prompt(tok, row):
    """BABILong (qa1 / qa2: "Where is X?") as pre (instruction), context, question ids. The question ends with
    the answer's own prefix ("Mary is in the"), so the next word is the location.
    qa5 (2026-11-30, Round 14): questions are "Who gave the X to Y?" / "What did X give to Y?" / "Who received the
    X?", answers are a name or an object, so qa5 gets its own instruction and a bare "Answer:" prefix. qa1-qa3
    questions all start with "Where", so their prompts are byte-identical to before.
    qa4 (2026-12-01, Round 16): "What is the kitchen east of?" / "What is north of the bedroom?", answer a room: own
    instruction and a bare "Answer:" prefix. qa5 questions never name a compass direction, so qa5 is unchanged."""
    import re
    q = row["question"].strip()
    if not q.startswith("Where") and any(d in q.lower() for d in QA4_DIRS):
        pre = R.prefix(tok) + R.enc(tok, BABI_INSTR_QA4)
        body = R.enc(tok, row["input"].strip())
        return pre, body, R.enc(tok, f"\n</context>\n\nQuestion: {q}\nAnswer:")
    if not q.startswith("Where"):
        pre = R.prefix(tok) + R.enc(tok, BABI_INSTR_QA5)
        body = R.enc(tok, row["input"].strip())
        return pre, body, R.enc(tok, f"\n</context>\n\nQuestion: {q}\nAnswer:")
    m = re.match(r"Where is (.+?)\?", q)
    subj = m.group(1) if m else "it"
    lead = subj[0].upper() + subj[1:]
    pre = R.prefix(tok) + R.enc(tok, BABI_INSTR)
    body = R.enc(tok, row["input"].strip())
    qq = R.enc(tok, f"\n</context>\n\nQuestion: {q}\nAnswer: {lead} is in the")
    return pre, body, qq


def babi_ok(out, target):
    import re
    return int(target.lower() in re.findall(r"[a-z]+", out.lower())[:3])


def entropy_answer(model, ids, pq, max_new):
    """Plain prefill of ids[:pq], then the question; returns (entropy of the first answer token, tokens)."""
    st, _ = prefill(model, ids, pq, None)
    h, pkv, _ = R.run_segment(model, ids[pq:], st)
    lp = torch.log_softmax(model.lm_head(h[:, -1]).float(), -1)
    ent = float(-(lp.exp() * lp).sum())
    return ent, R.decode(model, h, pkv, max_new)


def oprm(model, tok, pre, body, q, chunk, ok, max_new, keep=None):
    """OPRM (Ben-Kish et al. 2025, training-free chunked prefill for recurrent LMs): every `chunk` tokens of the
    context are read on their own (pre + chunk + question, from an empty state) and the answer of the chunk
    with the lowest next-token entropy is returned. keep = a (start, end) span of body that no cut may fall in
    (the passkey needle). Returns the chosen answer and per-chunk diagnostics."""
    cuts = list(range(0, len(body), chunk))
    if keep:
        cuts = [c if not (keep[0] < c < keep[1]) else keep[0] for c in cuts]
    cuts = sorted(set(cuts)) + [len(body)]
    chunks = []
    for a, b in zip(cuts, cuts[1:]):
        ids = pre + body[a:b] + q
        ent, toks = entropy_answer(model, ids, len(pre) + b - a, max_new)
        out = tok.decode(toks)
        chunks.append({"span": [a, b], "entropy": ent, "out": out, "ok": ok(out),
                       "has_target": bool(keep and a <= keep[0] < b)})
    best = min(range(len(chunks)), key=lambda j: chunks[j]["entropy"])
    return chunks[best]["out"], {"chosen": best, "n_chunks": len(chunks), "any_ok": any(c["ok"] for c in chunks),
                                 "chunks": chunks}


def arm_pf(r, pf, th):
    """Turn-aware gate, prefill half (step 3e): fuse with the windowed gate while prefilling."""
    if pf:
        r.fuse_with, r.gamma, r.theta, r.opt = r.lp, pf["gamma"], th[str(pf["q"])], dict(pf["opt"])
        for lp in r.lp.values():
            lp.fused = lp.seen = 0
            lp.head_keep, lp.diag, lp.win_buf = None, {}, None
    return r


def disarm_pf(r, pf):
    share = None
    if pf:
        seen = sum(lp.seen for lp in r.lp.values())
        share = sum(lp.fused for lp in r.lp.values()) / seen if seen else 1.0
        r.fuse_with, r.opt, r.theta = None, None, None
    return share


def question_fuse(model, ids, pq, st, run, opt, gamma, theta, max_new):
    """Answer with the pager fusing the question turn (and the decoded tokens) under fuse_x options opt."""
    for lp in run.lp.values():
        lp.fused = lp.seen = 0
        lp.head_keep, lp.diag, lp.win_buf = None, {}, None
    run.opt = dict(opt)
    try:
        toks = answer(model, ids, pq, st, run=run, fuse_with=run.lp, gamma=gamma, theta=theta, max_new=max_new)
    finally:
        run.opt = None
    seen = sum(lp.seen for lp in run.lp.values())
    return toks, (sum(lp.fused for lp in run.lp.values()) / seen if seen else 1.0)


B_DEFAULT = {"config": "128k", "tasks": ["qa1"], "samples": [0, 25], "gamma": 0.6,
             "plain": [["head90", {"topk": 1, "gate": "head"}, 0.9]],
             "prefill_fuse": {"opt": {"topk": 1, "gate": "win", "W": 64}, "q": "w64:0.99", "gamma": 0.6},
             "hyb": [["hyb_head90", {"topk": 1, "gate": "head"}, 0.9], ["hyb_head97", {"topk": 1, "gate": "head"}, 0.97]],
             "oprm_chunks": [8192, 32768]}


@torch.no_grad()
def stage_babi(ctx):
    """A published long-context benchmark: BABILong (Kuratov et al. 2024; bAbI facts spread through PG19
    text). Per sample: base; the pager with no prefill fusion and the per-head gate on the question (step 2b);
    the turn-aware gate (windowed fusion in the prefill, per-head gate on the question; step 3e) and its
    prefill-fused base; OPRM (chunked prefill, lowest-entropy chunk) as a training-free rival."""
    from datasets import load_dataset
    model, tok, C = ctx.model, ctx.tok, ctx.cfg
    B = {**B_DEFAULT, **(ctx.babi or {})}
    th, mx = ctx.thresholds, C["max_new"]
    names = (["base"] + [c[0] for c in B["plain"]] + ["fbase"] + [c[0] for c in B["hyb"]]
             + [f"oprm{c // 1024}k" for c in B["oprm_chunks"]])
    for task in B["tasks"]:
        data = load_dataset("RMT-team/babilong", B["config"], split=task)
        t0, rows = time.perf_counter(), []
        for j in range(*B["samples"]):
            tp = time.perf_counter()
            r0 = data[j]
            pre, body, q = babi_prompt(tok, r0)
            ids, pq = pre + body + q, len(pre) + len(body)
            ok = lambda out: babi_ok(out, r0["target"])
            row = {"task": task, "sample": j, "target": r0["target"], "question": r0["question"], "length": len(ids)}
            run = Run(C, LAYERS)
            st, _ = prefill(model, ids, pq, run)
            out = tok.decode(answer(model, ids, pq, st, max_new=mx))
            row["base"], row["base_out"] = ok(out), out
            for name, opt, qq in B["plain"]:
                toks, share = question_fuse(model, ids, pq, st, run, opt, B["gamma"], None if qq is None else th[str(qq)], mx)
                out = tok.decode(toks)
                row[name], row[name + "_out"], row[name + "_fused_share"] = ok(out), out, share
            del run, st
            torch.cuda.empty_cache()
            pf = B["prefill_fuse"]
            run = arm_pf(Run(C, LAYERS), pf, th)
            st, _ = prefill(model, ids, pq, run)
            row["prefill_fused_share"] = disarm_pf(run, pf)
            out = tok.decode(answer(model, ids, pq, st, max_new=mx))
            row["fbase"], row["fbase_out"] = ok(out), out
            for name, opt, qq in B["hyb"]:
                toks, share = question_fuse(model, ids, pq, st, run, opt, B["gamma"], None if qq is None else th[str(qq)], mx)
                out = tok.decode(toks)
                row[name], row[name + "_out"], row[name + "_fused_share"] = ok(out), out, share
            del run, st
            torch.cuda.empty_cache()
            for c in B["oprm_chunks"]:
                out, dg = oprm(model, tok, pre, body, q, c, ok, mx)
                n = f"oprm{c // 1024}k"
                row[n], row[n + "_out"], row[n + "_diag"] = ok(out), out, dg
            row["wall_s"] = time.perf_counter() - tp
            rows.append(row)
            log(ctx, "babi_row", **row)
            print(f"    [{len(rows)}] {task} #{j} len {len(ids)} want {r0['target']!r} ({row['wall_s']:.0f}s): "
                  + " ".join(f"{n}={row[n]}" for n in names), flush=True)
            for n in names:
                print(f"        {n}: {row[n + '_out']!r}", flush=True)
        acc = {n: sum(r[n] for r in rows) / len(rows) for n in names}
        vs_base = {n: mcnemar([r[n] for r in rows], [r["base"] for r in rows]) for n in names if n != "base"}
        pair = {f"{a} vs {b}": mcnemar([r[a] for r in rows], [r[b] for r in rows])
                for a in [c[0] for c in B["hyb"]] for b in ["fbase"] + [f"oprm{c // 1024}k" for c in B["oprm_chunks"]]}
        print(f"[babi] {task} {B['config']} n={len(rows)} ({time.perf_counter() - t0:.0f}s): "
              + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()), flush=True)
        print("  vs base: " + "; ".join(f"{n} +{w}/-{lo} p={p:.4f}" for n, (w, lo, p) in vs_base.items()), flush=True)
        print("  pairs: " + "; ".join(f"{n} +{w}/-{lo} p={p:.4f}" for n, (w, lo, p) in pair.items()), flush=True)
        log(ctx, "babi", task=task, config=B["config"], acc=acc, vs_base=vs_base, pairs=pair, n=len(rows),
            settings=B, wall_s=time.perf_counter() - t0)


@torch.no_grad()
def stage_oprm(ctx):
    """OPRM on the passkey-128K prompts (--prompts), next to the pager's numbers from the diag runs: the
    chunk answer with the lowest entropy, whether any chunk answered right, and whether the chosen chunk
    holds the needle (cuts never split the needle)."""
    model, tok, C = ctx.model, ctx.tok, ctx.cfg
    O = {"length": 131072, "chunks": [8192, 32768], **(ctx.oprm or {})}
    L = O["length"]
    h0 = len(R.prefix(tok) + R.enc(tok, R.HEAD))
    names = [f"oprm{c // 1024}k" for c in O["chunks"]]
    t0, rows = time.perf_counter(), []
    for d, i in ctx.prompts or C["diag"]["prompts"]:
        tp = time.perf_counter()
        ids, num, (p0, p1, pq) = confirm_prompt(tok, L, d, i)
        pre, body, q = ids[:h0], ids[h0:pq], ids[pq:]
        ok = lambda out: int(first_number(out) == num)
        row = {"depth": d, "i": i, "num": num, "span": [p0, p1, pq]}
        for c, n in zip(O["chunks"], names):
            out, dg = oprm(model, tok, pre, body, q, c, ok, C["max_new"], keep=(p0 - h0, p1 - h0))
            row[n], row[n + "_out"], row[n + "_diag"] = ok(out), out, dg
            row[n + "_chose_needle"] = int(dg["chunks"][dg["chosen"]]["has_target"])
        row["wall_s"] = time.perf_counter() - tp
        rows.append(row)
        log(ctx, "oprm_row", length=L, **row)
        print(f"    [{len(rows)}] d={d} i={i} want {num} ({row['wall_s']:.0f}s): "
              + " ".join(f"{n}={row[n]} (needle chunk chosen {row[n + '_chose_needle']}, any chunk right "
                         f"{int(row[n + '_diag']['any_ok'])})" for n in names), flush=True)
        for n in names:
            print(f"        {n}: {row[n + '_out']!r}", flush=True)
    acc = {n: sum(r[n] for r in rows) / len(rows) for n in names}
    chose = {n: sum(r[n + "_chose_needle"] for r in rows) / len(rows) for n in names}
    anyok = {n: sum(r[n + "_diag"]["any_ok"] for r in rows) / len(rows) for n in names}
    print(f"[oprm] passkey L={L} n={len(rows)} ({time.perf_counter() - t0:.0f}s): acc {acc}; needle chunk chosen "
          f"{chose}; any chunk right {anyok}", flush=True)
    log(ctx, "oprm", length=L, acc=acc, chose_needle=chose, any_ok=anyok, n=len(rows), chunks=O["chunks"],
        wall_s=time.perf_counter() - t0)


def _to(x, dev):
    """Move a (nested) state structure to dev."""
    if torch.is_tensor(x):
        return x.to(dev, non_blocking=True)
    if isinstance(x, dict):
        return {k: _to(v, dev) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_to(v, dev) for v in x)
    return x


@torch.no_grad()
def qa_ent(model, q, st, max_new, run=None, opt=None, gamma=None, theta=None):
    """Answer the question ids q from states st; with run, the pager fuses the question turn and the decoded
    tokens (fuse_x options opt, anchors run.lp). Returns (entropy of the first answer token, tokens)."""
    if run is not None:
        for lp in run.lp.values():
            lp.fused = lp.seen = 0
            lp.head_keep, lp.diag, lp.win_buf, lp.locked = None, {}, None, None
        run.collect, run.fuse_with, run.opt = False, run.lp, dict(opt)
        run.gamma, run.theta = gamma, theta
        P.post_hook = run.hook
    try:
        h, pkv, _ = R.run_segment(model, q, st)
        lp_ = torch.log_softmax(model.lm_head(h[:, -1]).float(), -1)
        ent = float(-(lp_.exp() * lp_).sum())
        toks = R.decode(model, h, pkv, max_new)
    finally:
        P.post_hook = None
        if run is not None:
            run.fuse_with, run.opt = None, None
    return ent, toks


T_DEFAULT = {"config": "32k", "tasks": ["qa3"], "samples": [0, 50], "chunk": 8192, "gamma": 0.6,
             "fuse": [["head90", {"topk": 1, "gate": "head"}, 0.9], ["head90_top3", {"topk": 3, "gate": "head"}, 0.9]]}


@torch.no_grad()
def stage_teamup(ctx):
    """Round 5 (2026-11-16): OPRM and the pager together, on BABILong. One sequential read of the book with the
    pager collecting anchors (no fusion), keeping the full recurrent state at every chunk boundary. Then, with
    no further full-length prefill except OPRM's own chunks:
      base             the end state, plain answer
      <fuse>           the end state, pager fusion on the question (top-1 = the step-2b per-head gate; top-3 =
                       three anchors mixed by the routing softmax: "combine pages")
      oprm8k           OPRM: every chunk read alone from an empty state, lowest-entropy answer
      team_<fuse>      OPRM chunks, but each chunk's question is answered with pager fusion from the anchors of
                       the whole book (Omar picks the piece, Sana brings photos from anywhere); lowest entropy
      rewind8k         OPRM's selection over our own snapshots: the question is asked from the full state kept
                       at the end of each chunk (the book "ends" there but remembers everything before it);
                       lowest-entropy answer
      rewind_<fuse>    the same with pager fusion from anchors taken before that point
    For every lowest-entropy method also: any_ok (some chunk / snapshot was right)."""
    from datasets import load_dataset
    model, tok, C = ctx.model, ctx.tok, ctx.cfg
    T = {**T_DEFAULT, **(ctx.teamup or {})}
    th, mx, ch = ctx.thresholds, T.get("max_new", C["max_new"]), T["chunk"]
    fz = T["fuse"]
    ck = f"{ch // 1024}k"
    rw = T.get("rewind", True)       # 2026-11-23: rewind False = skip the kept full states (OPRM-only baseline runs)
    names = (["base"] + [f[0] for f in fz] + [f"oprm{ck}"] + [f"team_{f[0]}" for f in fz]
             + ([f"rewind{ck}"] + [f"rewind_{f[0]}" for f in fz] if rw else []))
    sel = [f"oprm{ck}"] + [f"team_{f[0]}" for f in fz] + ([f"rewind{ck}"] + [f"rewind_{f[0]}" for f in fz] if rw else [])
    for task in T["tasks"]:
        data = load_dataset("RMT-team/babilong", T["config"], split=task)
        t0, rows = time.perf_counter(), []
        for j in range(*T["samples"]):
            tp = time.perf_counter()
            r0 = data[j]
            pre, body, q = babi_prompt(tok, r0)
            ids, pq = pre + body + q, len(pre) + len(body)
            ok = lambda out: babi_ok(out, r0["target"])
            row = {"task": task, "sample": j, "target": r0["target"], "question": r0["question"], "length": len(ids)}
            cuts = list(range(0, len(body), ch))[1:] + [len(body)]
            marks = [len(pre) + c for c in cuts]
            run = Run(C, LAYERS)
            st, kept = prefill(model, ids, pq, run, cuts=marks, keep_at=set(marks) if rw else set())
            kept = {b: _to(s, "cpu") for b, s in kept.items()} if rw else {}
            run.collect = False
            ent, toks = qa_ent(model, q, st, mx)
            out = tok.decode(toks)
            row["base"], row["base_out"] = ok(out), out
            for name, opt, qq in fz:
                _, toks = qa_ent(model, q, st, mx, run, opt, T["gamma"], th[str(qq)])
                out = tok.decode(toks)
                row[name], row[name + "_out"] = ok(out), out
            del st
            torch.cuda.empty_cache()
            cand = {n: [] for n in sel}
            # OPRM chunks (empty start), plain and with whole-book anchors
            for a, b in zip([0] + cuts[:-1], cuts):
                cst, _ = prefill(model, pre + body[a:b], len(pre) + b - a, None)
                e, t = qa_ent(model, q, cst, mx)
                cand[f"oprm{ck}"].append((e, tok.decode(t), [a, b]))
                for name, opt, qq in fz:
                    e, t = qa_ent(model, q, cst, mx, run, opt, T["gamma"], th[str(qq)])
                    cand[f"team_{name}"].append((e, tok.decode(t), [a, b]))
                del cst
            # rewind: the kept full states, plain and with the anchors taken up to that point
            all_lp = {li: (list(lp.S), list(lp.K), list(lp.M), list(lp.pos), list(lp.W)) for li, lp in run.lp.items()}
            for b in (marks if rw else []):
                kst = _to(kept[b], "cuda:0")
                e, t = qa_ent(model, q, kst, mx)
                cand[f"rewind{ck}"].append((e, tok.decode(t), [b - len(pre)]))
                for li, lp in run.lp.items():          # anchors after b do not exist yet at b
                    S_, K_, M_, pos_, W_ = all_lp[li]
                    n = sum(1 for p in pos_ if p <= b)
                    lp.S, lp.K, lp.M, lp.pos, lp.W = S_[:n], K_[:n], M_[:n], pos_[:n], W_[:n]
                for name, opt, qq in fz:
                    e, t = qa_ent(model, q, kst, mx, run, opt, T["gamma"], th[str(qq)])
                    cand[f"rewind_{name}"].append((e, tok.decode(t), [b - len(pre)]))
                del kst
            for li, lp in run.lp.items():
                lp.S, lp.K, lp.M, lp.pos, lp.W = all_lp[li]
            for n in sel:
                best = min(range(len(cand[n])), key=lambda k: cand[n][k][0])
                out = cand[n][best][1]
                row[n], row[n + "_out"] = ok(out), out
                row[n + "_diag"] = {"chosen": best, "n": len(cand[n]), "any_ok": any(ok(c[1]) for c in cand[n]),
                                    "ent": [round(c[0], 4) for c in cand[n]], "outs": [c[1] for c in cand[n]]}
            del run, kept
            torch.cuda.empty_cache()
            row["wall_s"] = time.perf_counter() - tp
            rows.append(row)
            log(ctx, "teamup_row", **row)
            print(f"    [{len(rows)}] {task} #{j} len {len(ids)} want {r0['target']!r} ({row['wall_s']:.0f}s): "
                  + " ".join(f"{n}={row[n]}" for n in names), flush=True)
        acc = {n: sum(r[n] for r in rows) / len(rows) for n in names}
        anyok = {n: sum(r[n + "_diag"]["any_ok"] for r in rows) / len(rows) for n in sel}
        vs_base = {n: mcnemar([r[n] for r in rows], [r["base"] for r in rows]) for n in names if n != "base"}
        vs_oprm = {n: mcnemar([r[n] for r in rows], [r[f"oprm{ck}"] for r in rows]) for n in names if n != f"oprm{ck}"}
        print(f"[teamup] {task} {T['config']} n={len(rows)} ({time.perf_counter() - t0:.0f}s): "
              + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()), flush=True)
        print("  any chunk/snapshot right: " + "  ".join(f"{n}:{a:.2f}" for n, a in anyok.items()), flush=True)
        print("  vs base: " + "; ".join(f"{n} +{w}/-{lo} p={p:.4f}" for n, (w, lo, p) in vs_base.items()), flush=True)
        print("  vs oprm: " + "; ".join(f"{n} +{w}/-{lo} p={p:.4f}" for n, (w, lo, p) in vs_oprm.items()), flush=True)
        log(ctx, "teamup", task=task, config=T["config"], acc=acc, any_ok=anyok, vs_base=vs_base, vs_oprm=vs_oprm,
            n=len(rows), settings=T, wall_s=time.perf_counter() - t0)


NAMES = ("Mary", "John", "Daniel", "Sandra")   # the four people in bAbI qa1-qa3


@torch.no_grad()
def gen(model, tok, q, st, max_new):
    """Greedy answer to the question ids q from states st, stopping at a blank line or a new "Question"."""
    h, pkv, _ = R.run_segment(model, q, st)
    toks = []
    for _ in range(max_new):
        nxt = model.lm_head(h[:, -1:]).argmax(-1)
        toks.append(int(nxt))
        txt = tok.decode(toks)
        if "\n\n" in txt or "Question" in txt or "</" in txt:
            break
        out = model.model(input_ids=nxt.to("cuda:0"), past_key_values=pkv, use_cache=True)
        h, pkv = out.last_hidden_state, out.past_key_values
    return tok.decode(toks).split("\n\n")[0].split("Question")[0].split("</")[0]


S_DEFAULT = {"config": "32k", "tasks": ["qa2"], "samples": [0, 50], "chunk": 8192, "max_new": 5, "copy_new": 40,
             "max_names": 2, "budget_s": 2700}


@torch.no_grad()
def stage_split(ctx):
    """Round 6 (2026-11-17, user: "split the nested question into multiple simple questions then combine the
    answers"). Every 8K chunk is read once from an empty state (as in OPRM) and its state is reused for:
      oprm8k        the original question, lowest-entropy chunk (the baseline, same chunks)
      gather        step 1: in every chunk ask "copy the sentences that mention the <object>"; the people named
                    there are the object's holders. step 2: in every chunk ask "copy the sentences that mention
                    <person>" for the last max_names holders. Combine: the copied sentences in book order become a
                    short new context, read from an empty state, and the ORIGINAL question is asked on it.
      chain         (qa2 only) the latest holder from step 1, then "Where is <person>?" in every chunk; latest
                    chunk whose entropy is within 1 nat of the lowest
    The split uses the bAbI question template and the four bAbI names (rule-based decomposition: an upper bound
    on what a learned splitter could reach). Diagnostics: the copied text, and whether it contains the target.
    Stops at budget_s (Kaggle GPU quota) and reports what is done."""
    import re
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**S_DEFAULT, **(ctx.split or {})}
    ch, mx, cn = T["chunk"], T["max_new"], T["copy_new"]
    t_start = time.perf_counter()
    for task in T["tasks"]:
        data = load_dataset("RMT-team/babilong", T["config"], split=task)
        t0, rows = time.perf_counter(), []
        for j in range(*T["samples"]):
            if time.perf_counter() - t_start > T["budget_s"]:
                print(f"[split] time budget reached after {len(rows)} samples", flush=True)
                break
            tp = time.perf_counter()
            r0 = data[j]
            pre, body, q = babi_prompt(tok, r0)
            ok = lambda out: babi_ok(out, r0["target"])
            qs = r0["question"].strip()
            m = re.search(r"the (\w+)", qs)
            obj = m.group(1) if m else "object"
            row = {"task": task, "sample": j, "target": r0["target"], "question": qs, "object": obj}
            cuts = list(range(0, len(body), ch))[1:] + [len(body)]
            ask = lambda text: R.enc(tok, f"\n</context>\n\nQuestion: {text}\nAnswer:")
            sts, oprm = [], []
            for a, b in zip([0] + cuts[:-1], cuts):
                cst, _ = prefill(model, pre + body[a:b], len(pre) + b - a, None)
                e, t = qa_ent(model, q, cst, mx)
                oprm.append((e, tok.decode(t)))
                sts.append(cst)   # kept on the GPU: moving the full state to the CPU and back breaks the fla kernels
            best = min(range(len(oprm)), key=lambda k: oprm[k][0])
            row["oprm8k"], row["oprm8k_out"] = ok(oprm[best][1]), oprm[best][1]
            row["oprm8k_any"] = any(ok(o[1]) for o in oprm)
            # step 1: sentences about the object, chunk by chunk
            q1 = ask(f"Copy every sentence from the context that mentions the {obj}, in order, one per line.")
            s1 = [gen(model, tok, q1, st, cn) for st in sts]
            pat = r"\b(" + "|".join(NAMES) + r")\b"
            found = [n for txt in s1 for line in txt.split("\n") for n in re.findall(pat, line) if obj in line.lower()]
            holders = list(dict.fromkeys(reversed(found)))[: T["max_names"]]   # latest first
            # step 2: sentences about each holder
            s2 = {}
            for nm in holders:
                q2 = ask(f"Copy every sentence from the context that mentions {nm}, in order, one per line.")
                s2[nm] = [gen(model, tok, q2, st, cn) for st in sts]
            # combine: copied sentences in book order (chunk by chunk), duplicates dropped
            lines = []
            for k in range(len(sts)):
                for txt in [s1[k]] + [s2[nm][k] for nm in holders]:
                    for line in txt.split("\n"):
                        line = line.strip()
                        if line and line not in lines:
                            lines.append(line)
            ctx_text = "\n".join(lines) or "Nothing was found."   # the tokenizer fails on an empty string
            cids = R.enc(tok, ctx_text)
            nst, _ = prefill(model, pre + cids, len(pre) + len(cids), None)
            e, t = qa_ent(model, q, nst, mx)
            out = tok.decode(t)
            row["gather"], row["gather_out"] = ok(out), out
            row["gather_has_target"] = int(r0["target"].lower() in ctx_text.lower())
            row["holders"], row["copied"] = holders, ctx_text[:1500]
            del nst
            # chain (qa2): where is the latest holder now?
            if task == "qa2":
                row["chain"], row["chain_out"] = 0, ""
                if holders:
                    nm = holders[0]
                    qc = R.enc(tok, f"\n</context>\n\nQuestion: Where is {nm}?\nAnswer: {nm} is in the")
                    c = [qa_ent(model, qc, st, mx) for st in sts]
                    e_min = min(x[0] for x in c)
                    k = max(i for i in range(len(c)) if c[i][0] <= e_min + 1.0)
                    out = tok.decode(c[k][1])
                    row["chain"], row["chain_out"] = ok(out), out
            del sts
            torch.cuda.empty_cache()
            row["wall_s"] = time.perf_counter() - tp
            rows.append(row)
            log(ctx, "split_row", **row)
            print(f"    [{len(rows)}] {task} #{j} want {r0['target']!r} ({row['wall_s']:.0f}s): oprm={row['oprm8k']} "
                  f"gather={row['gather']} chain={row.get('chain', '-')} has_target={row['gather_has_target']} "
                  f"holders={holders} copied={ctx_text[:200]!r}", flush=True)
        if not rows:
            continue
        names = ["oprm8k", "gather"] + (["chain"] if task == "qa2" else [])
        acc = {n: sum(r[n] for r in rows) / len(rows) for n in names}
        vs = {n: mcnemar([r[n] for r in rows], [r["oprm8k"] for r in rows]) for n in names if n != "oprm8k"}
        diag = {"oprm_any": sum(r["oprm8k_any"] for r in rows) / len(rows),
                "copied_has_target": sum(r["gather_has_target"] for r in rows) / len(rows),
                "with_holder": sum(bool(r["holders"]) for r in rows) / len(rows)}
        print(f"[split] {task} {T['config']} n={len(rows)} ({time.perf_counter() - t0:.0f}s): "
              + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()), flush=True)
        print("  diag: " + "  ".join(f"{k}:{v:.2f}" for k, v in diag.items()), flush=True)
        print("  vs oprm: " + "; ".join(f"{n} +{w}/-{lo} p={p:.4f}" for n, (w, lo, p) in vs.items()), flush=True)
        log(ctx, "split", task=task, config=T["config"], acc=acc, diag=diag, vs_oprm=vs, n=len(rows), settings=T,
            wall_s=time.perf_counter() - t0)


# --------------------------------------------------------------------------
# Round 7 (2026-11-22): text notes (NoteBank-style hop 1), our multi-hop lookup and an entity graph, on BABILong
# --------------------------------------------------------------------------
BABI_OBJECTS = ("football", "apple", "milk")


class NoteHook:
    """Records, per indexed layer, the normalised native keys and a fixed random 16-coordinate slice of the native
    query r for every token of the current segment (mode "write"), or the query slice only (mode "query")."""

    def __init__(self, layers, H, K, d_rho=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.layers = list(layers)
        self.coords = {li: torch.stack([torch.randperm(K, generator=g)[:d_rho] for _ in range(H)])
                       for li in self.layers}                                             # (H, d_rho)
        self.coords = {li: c.cpu() for li, c in self.coords.items()}   # moved to each layer's GPU on use
        self.mode, self.buf = None, {}

    def hook(self, li, o, state, kw):
        if self.mode is not None and li in self.coords:
            r = kw["r"][0].float()                                                        # (T, H, K)
            if self.coords[li].device != r.device:   # layers sit on two GPUs
                self.coords[li] = self.coords[li].to(r.device)
            rc = torch.gather(r, 2, self.coords[li][None].expand(r.shape[0], -1, -1))     # (T, H, d_rho)
            if self.mode == "write":
                kh = F.normalize(kw["k"][0].float(), dim=-1)
                mu = F.normalize(kh.mean(0), dim=-1)                                      # (H, K)
                self.buf[li] = ((1 - (kh * mu).sum(-1)).cpu(), rc.cpu())                  # (T, H), (T, H, d_rho)
            else:
                self.buf[li] = rc.cpu()
        return o

    def take(self):
        b, self.buf = self.buf, {}
        return b


def _sentences(tok, ids):
    """Sentence id per token and the [start, end) of every sentence (ends at a token holding . ! ? or a newline)."""
    sid, starts, ends, cur = [], [0], [], 0
    for i, t in enumerate(ids):
        sid.append(cur)
        if any(c in tok.decode([t]) for c in ".!?\n"):
            ends.append(i + 1)
            starts.append(i + 1)
            cur += 1
    if starts[-1] < len(ids):
        ends.append(len(ids))
    else:
        starts.pop()
    return sid, starts, ends


def _pick(d, allowed, sid, starts, ends, B=64, win=48):
    """NoteBank's span choice inside the allowed [lo, hi) ranges: best 48-token window by summed distinctiveness,
    the sentence holding its centre, then neighbour sentences added left/right while the span stays within B."""
    best = None
    for lo, hi in allowed:
        if hi - lo <= 0:
            continue
        w = min(win, hi - lo)
        cs = torch.cumsum(torch.cat([torch.zeros(1), d[lo:hi]]), 0)
        sums = cs[w:] - cs[:-w]
        j = int(torch.argmax(sums))
        if best is None or float(sums[j]) > best[0]:
            best = (float(sums[j]), lo + j, w, lo, hi)
    if best is None:
        return None
    _, s, w, lo, hi = best
    c = sid[s + w // 2]
    a, b = max(starts[c], lo), min(ends[c], hi)
    if b - a > B:
        a = max(a, min(s, b - B))
        return a, a + B
    cl, cr = c, c
    while True:
        grew = False
        if cl - 1 >= 0 and starts[cl - 1] >= lo and b - starts[cl - 1] <= B:
            cl -= 1
            a = starts[cl]
            grew = True
        if cr + 1 < len(starts) and ends[cr + 1] <= hi and ends[cr + 1] - a <= B:
            cr += 1
            b = ends[cr]
            grew = True
        if not grew:
            return a, b


N_DEFAULT = {"config": "32k", "tasks": ["qa2"], "samples": [0, 50], "chunk": 512, "notes_per_chunk": 2, "B": 64,
             "tail": 32, "layers": [3, 7, 11, 15, 19, 23, 27, 31], "R": [2, 4], "hops": 3, "hop_R": 2, "max_new": 5,
             "graph_cap": 16, "per_person": 3, "budget_s": 3000, "conds": None, "df_max": 0.3}

# graph_auto (2026-11-22): entities without any task word list. Capitalised words that are not common sentence
# starters are "agents" (link words); lower-case nouns after "the" are things (only matched against the question's).
CAP_STOP = set("""A An The This That These Those There Then Than Thus Here When Where What Which Who Whom Whose Why How
And But Or Nor For So Yet If As At By In On Of To From With Without Into Onto Upon After Before Since Until While
Although Though Because Once Now Still Even Just Only Also Again Yes No Not Nothing Some Any All Each Every Both
I Me My Mine We Us Our He Him His She Her Hers It Its They Them Their You Your Mr Mrs Miss Ms Dr Sir Lady Lord
Oh Ah Well Do Does Did Is Are Was Were Be Been Have Has Had Will Would Shall Should Can Could May Might Must
Let Chapter Question Answer Context One Two Three First Last Very Much Many More Most Such Own Same Other""".split())


def auto_ents(text):
    import re
    caps = {w for w in re.findall(r"\b[A-Z][a-z]{2,}\b", text) if w not in CAP_STOP}
    things = {w.lower() for w in re.findall(r"\bthe ([a-z]{3,})\b", text)}
    return caps, things


BM25_STOP = {w.lower() for w in CAP_STOP} | set("is was the a an of to in on at and or where what who whom".split())


def bm25_terms(text):
    import re
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in BM25_STOP and len(w) > 2]


def bm25_rank(q, docs, k1=1.2, b=0.75):
    """Okapi BM25 over the notes; returns note indices best first (ties: book order)."""
    import math
    N = len(docs)
    if N == 0:
        return []
    avg = sum(len(d) for d in docs) / N or 1.0
    df = {}
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    qc = {}
    for w in q:
        qc[w] = qc.get(w, 0) + 1
    sc = []
    for i, d in enumerate(docs):
        tf = {}
        for w in d:
            tf[w] = tf.get(w, 0) + 1
        s = 0.0
        for w, c in qc.items():
            if w in tf:
                idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                s += c * idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
        sc.append((-s, i))
    return [i for s, i in sorted(sc)]


def ga_rule(notes, qs, obj, seed, per_person, cap, expand=True):
    """graph_auto's selection rule as a function (Round 17, 2026-12-01; the original inline code in stage_notes is
    unchanged and still produces graph_auto). seed = natively routed notes (may be empty); expand=False keeps only
    the direct hits (notes sharing the question's thing or capitalised words) + seed, no name expansion."""
    qcaps, qthings = auto_ents(qs)
    qthings = {obj} if obj else qthings
    hit = lambda n: bool(n["things"] & qthings) or bool(n["caps"] & qcaps)
    objn = sorted([i for i, n in enumerate(notes) if hit(n)], key=lambda i: notes[i]["s"])
    keep = set(objn[-6:]) | set(seed)
    if expand:
        agents = set(qcaps)
        for i in set(objn) | set(seed):
            if hit(notes[i]) or not qthings:
                agents |= notes[i]["caps"]
        for p_ in agents:
            mine = sorted([i for i, n in enumerate(notes) if p_ in n["caps"]], key=lambda i: notes[i]["s"])
            keep |= set(mine[-per_person:])
    return sorted(keep, key=lambda i: notes[i]["s"])[-cap:]


def mf_notes(tok, body, starts, ends, chunk, per_chunk, B, df_max):
    """Model-free note writer (Round 17 control for the native writer): per complete `chunk` tokens, the per_chunk
    sentences with the highest mean IDF (IDF over all sentences of the book), cut to B tokens. Same count and size
    limits as the native writer; no model features."""
    import math
    sents = [(starts[k], ends[k]) for k in range(len(ends))]
    words = [set(bm25_terms(tok.decode(body[s:e]))) for s, e in sents]
    df = {}
    for w_ in words:
        for w in w_:
            df[w] = df.get(w, 0) + 1
    N = max(1, len(sents))
    score = [sum(math.log(N / df[w]) for w in w_) / len(w_) if w_ else 0.0 for w_ in words]
    notes = []
    for a in range(0, len(body) - chunk + 1, chunk):
        cand = [k for k, (s, e) in enumerate(sents) if s >= a and s < a + chunk]
        for k in sorted(cand, key=lambda k: -score[k])[:per_chunk]:
            s, e = sents[k][0], min(sents[k][1], sents[k][0] + B)
            notes.append({"s": s, "e": e, "text": tok.decode(body[s:e])})
    notes.sort(key=lambda n: n["s"])
    for n in notes:
        n["caps"], n["things"] = auto_ents(n["text"])
    dfc = {}
    for n in notes:
        for w in n["caps"]:
            dfc[w] = dfc.get(w, 0) + 1
    common = {w for w, c in dfc.items() if c > df_max * max(1, len(notes))}
    for n in notes:
        n["caps"] -= common
    return notes


def mf_notes2(tok, body, starts, ends, chunk, per_chunk, B, df_max, rank="idf", seed=0, min_terms=4):
    """Round 17c (2026-12-02) model-free writer, fixed: mf_notes picked tiny high-IDF fragments (86 stored tokens vs
    the native writer's 814 on the smoke books). Here every note is built like a native note: it starts at a chosen
    sentence and extends over the following whole sentences of the same chunk up to B tokens (the first sentence is
    cut to B), per_chunk notes per complete chunk, no sentence used twice. rank="idf": start sentences by highest mean
    IDF among sentences with >= min_terms content terms; rank="rand": random start sentences (lower reference)."""
    import math
    import random as _r
    sents = [(starts[k], ends[k]) for k in range(len(ends))]
    words = [set(bm25_terms(tok.decode(body[s:e]))) for s, e in sents]
    df = {}
    for w_ in words:
        for w in w_:
            df[w] = df.get(w, 0) + 1
    N = max(1, len(sents))
    score = [sum(math.log(N / df[w]) for w in w_) / len(w_) if len(w_) >= min_terms else -1.0 for w_ in words]
    rng = _r.Random(seed)
    notes = []
    for a in range(0, len(body) - chunk + 1, chunk):
        cand = [k for k, (s, e) in enumerate(sents) if s >= a and e <= a + chunk]
        order = sorted(cand, key=lambda k: -score[k]) if rank == "idf" else rng.sample(cand, len(cand))
        used = set()
        for k in order:
            if len([n for n in notes if n["s"] >= a]) >= per_chunk:
                break
            if k in used:
                continue
            s, e, m = sents[k][0], min(sents[k][1], sents[k][0] + B), k
            while m + 1 in cand and m + 1 not in used and sents[m + 1][1] - s <= B:
                m += 1
                e = sents[m][1]
            used |= set(range(k, m + 1))
            notes.append({"s": s, "e": e, "text": tok.decode(body[s:e])})
    notes.sort(key=lambda n: n["s"])
    for n in notes:
        n["caps"], n["things"] = auto_ents(n["text"])
    dfc = {}
    for n in notes:
        for w in n["caps"]:
            dfc[w] = dfc.get(w, 0) + 1
    common = {w for w, c in dfc.items() if c > df_max * max(1, len(notes))}
    for n in notes:
        n["caps"] -= common
    return notes


def sent_select(tok, body, starts, ends, qs, obj, per_person, cap, budget, df_max, nl_len=1, lower=False, extra=False):
    """Round 17d (2026-12-02, EXPLORATORY: designed after Round 17 showed sentence BM25+PRF beating graph_auto on qa3
    and diagnosed the native writer's coverage (47% of name sentences) as the bottleneck). The graph_auto rule run
    over every sentence of the book instead of the native notes (no writer, no seed). Returns spans per arm:
      sg16     the frozen rule (ga_rule, cap 16 sentences)
      sgfill   sg16, then more sentences of the linked words (most recent first), then more direct hits (most recent
               first), until `budget` reader tokens (sentence + separator)
      sb_m16   sentence BM25+PRF filled to sg16's own reader tokens (matched control for sg16)
      sb_fill  sentence BM25+PRF filled to `budget` (matched control for sgfill; same as Round 17 sent_bm25prf)
    Round 23 options (defaults keep the frozen behaviour): lower=True runs the rule on lower-cased sentence text (the
    caller lower-cases qs); extra=True adds sg16_noobj (obj "") and sg16_noexp (direct hits only, no name expansion)."""
    sp = [(starts[k], ends[k]) for k in range(len(ends))]
    txt = [tok.decode(body[s:e]) for s, e in sp]
    if lower:
        txt = [t.lower() for t in txt]
    sn = []
    for (s, e), t in zip(sp, txt):
        c, th = auto_ents(t)
        sn.append({"s": s, "e": e, "caps": c, "things": th})
    dfc = {}
    for n in sn:
        for w in n["caps"]:
            dfc[w] = dfc.get(w, 0) + 1
    common = {w for w, c in dfc.items() if c > df_max * max(1, len(sn))}
    for n in sn:
        n["caps"] -= common
    ln = lambda i: sp[i][1] - sp[i][0] + nl_len
    k16 = ga_rule(sn, qs, obj, [], per_person, cap)
    out = {"sg16": [sp[i] for i in k16]}
    if extra:
        out["sg16_noobj"] = [sp[i] for i in ga_rule(sn, qs, "", [], per_person, cap)]
        out["sg16_noexp"] = [sp[i] for i in ga_rule(sn, qs, obj, [], per_person, cap, expand=False)]
    # fill: linked words of the rule (as in ga_rule), all their sentences most recent first, then direct hits
    qcaps, qthings = auto_ents(qs)
    qthings = {obj} if obj else qthings
    hit = lambda n: bool(n["things"] & qthings) or bool(n["caps"] & qcaps)
    objn = [i for i, n in enumerate(sn) if hit(n)]
    agents = set(qcaps)
    for i in objn:
        agents |= sn[i]["caps"]
    linked = sorted([i for i, n in enumerate(sn) if n["caps"] & agents], key=lambda i: -sp[i][0])
    pick, used = list(k16), sum(ln(i) for i in k16)
    for i in linked + sorted(objn, key=lambda i: -sp[i][0]):
        if i in pick or used + ln(i) > budget:
            continue
        pick.append(i)
        used += ln(i)
    out["sgfill"] = sorted(sp[i] for i in set(pick))
    docs = [bm25_terms(t) for t in txt]
    qt = bm25_terms(qs)
    o1 = bm25_rank(qt, docs)
    o2 = bm25_rank(qt + [w for i in o1[:3] for w in docs[i]], docs)

    def fill(b):
        p, u = [], 0
        for i in o2:
            if u + ln(i) > b:
                continue
            p.append(sp[i])
            u += ln(i)
            if u >= b - 4:
                break
        return sorted(p)
    out["sb_m16"] = fill(sum(ln(i) for i in k16))
    out["sb_fill"] = fill(budget)
    return out


def gold_variants(texts, gk, gets, target, max_d=20):
    """Round 17c (reviewer M7): sentence-id sets for gold readers that can fail. texts = [(k, sentence)] (named
    sentences, book order); gk / gets from babi_chain. Returns dict name -> sorted ids:
      gold        the validated chain
      gold_m1     chain minus the get(s) (Round 17; cannot fail: only the holder's moves remain)
      gold_mans   chain minus the move that puts the object in the answer room (the answer-bearing fact)
      gold_d      chain plus the max_d latest other named facts before its last sentence (distractor facts that the
                  reader must ignore; taken before the end so every chain gets them, even with adjacent gold facts)
      gold_d_m1   gold_d minus the get(s): who holds the object is now unknown among several people"""
    import re
    tx = dict(texts)
    d = [k for k, _ in texts if k < max(gk) and k not in gk][-max_d:]
    mv = [k for k in gk if k not in gets and re.search(rf"to the {re.escape(target.strip().lower())}\b", tx.get(k, "").lower())]
    out = {"gold": sorted(gk), "gold_m1": sorted(k for k in gk if k not in gets),
           "gold_d": sorted(set(gk) | set(d)), "gold_d_m1": sorted((set(gk) | set(d)) - set(gets))}
    if mv:
        out["gold_mans"] = sorted(k for k in gk if k != max(mv))
    return out


_MOVE = r"(?:moved|went|journeyed|travelled|traveled)(?: back)? to the (\w+)"
_GET = r"(?:got|grabbed|picked up|took) the (\w+)"
_DROP = r"(?:dropped|discarded|put down|left) the (\w+)"


def babi_chain(texts, question, target):
    """Gold supporting facts for BABILong qa2 / qa3, rebuilt by simulating the bAbI facts (Round 17, reviewer M2/M7;
    BABILong ships no supporting-fact ids). texts = [(k, sentence)] in book order for every sentence naming a bAbI
    person. Every location the object takes is recorded with the sentences that cause it: a move while holding it
    needs {that move, the get that started holding}; a get needs {the get, the holder's last move}.
    qa2 "Where is the O?": gold = causes of the object's final location.
    qa3 "Where was the O before the L?": gold = causes of the location before the last arrival at L and of that arrival.
    Returns (gold sentence ids, the get ids among them, simulated answer) only if the simulated answer equals the
    target (validated chains); otherwise None."""
    import re
    loc, lastmove, holding = {}, {}, {}                  # person -> room / sentence id; object -> (holder, get id)
    traj = {}                                            # object -> [(room, {cause sentence ids}, get id)]
    for k, t in texts:
        for who in NAMES:
            if not re.search(rf"\b{who}\b", t):
                continue
            m = re.search(rf"\b{who} {_MOVE}", t)
            if m:
                loc[who], lastmove[who] = m.group(1), k
                for o, (h, kg) in holding.items():
                    if h == who and (not traj.get(o) or traj[o][-1][0] != loc[who]):
                        traj.setdefault(o, []).append((loc[who], {k, kg}, kg))
                continue
            m = re.search(rf"\b{who} {_GET}", t)
            if m:
                o = m.group(1)
                holding[o] = (who, k)
                if who in loc and (not traj.get(o) or traj[o][-1][0] != loc[who]):
                    traj.setdefault(o, []).append((loc[who], {k, lastmove[who]}, k))
                continue
            m = re.search(rf"\b{who} {_DROP}", t)
            if m and m.group(1) in holding and holding[m.group(1)][0] == who:
                del holding[m.group(1)]
    mq = re.match(r"Where (is|was) the (\w+)(?: before the (\w+))?\?", question.strip())
    if not mq or not traj.get(mq.group(2)):
        return None
    tr = traj[mq.group(2)]
    if mq.group(3) is None:
        room, gold, gets = tr[-1][0], set(tr[-1][1]), {tr[-1][2]}
    else:
        at = [i for i, e in enumerate(tr) if e[0] == mq.group(3) and i > 0]
        if not at:
            return None
        i = at[-1]
        room, gold, gets = tr[i - 1][0], tr[i - 1][1] | tr[i][1], {tr[i - 1][2], tr[i][2]}
    if room.lower() != target.strip().lower():
        return None
    return sorted(gold), sorted(gets), room


P_ADJ = {"apple": "red", "football": "old", "milk": "cold"}
P_ROOMS = ("kitchen", "garden", "hallway", "bathroom", "bedroom", "office")


def babi_perturb(row, kind, seed):
    """Meaning-preserving perturbations of a BABILong qa1-qa3 sample (Round 18, reviewer M3). The answer and the
    facts' meaning are unchanged; only surface form moves away from what graph_auto's heuristics expect.
      lower     every bAbI name lower-cased in the book and the question (the capitalised-name rule finds nothing)
      adj       every object mention in the book gets a fixed adjective ("the red apple"); question unchanged
      para      question reworded ("Where can the apple be found?" / "Where was the apple right before the hallway?")
      distract  30 sentences with the same names, rooms and objects but no move / get / drop verb are inserted at
                random sentence ends ("Mary thought about the kitchen."), so name links also reach non-facts"""
    import random
    import re
    r = dict(row)
    names = "|".join(NAMES)
    if kind == "lower":
        f = lambda t: re.sub(rf"\b({names})\b", lambda m: m.group(1).lower(), t)
        r["input"], r["question"] = f(r["input"]), f(r["question"])
    elif kind == "adj":
        objs = "|".join(P_ADJ)
        r["input"] = re.sub(rf"\bthe ({objs})\b", lambda m: f"the {P_ADJ[m.group(1)]} {m.group(1)}", r["input"])
    elif kind == "para":
        q = r["question"].strip()
        q = re.sub(r"^Where is the (\w+)\?$", r"Where can the \1 be found?", q)
        q = re.sub(r"^Where was the (\w+) before the (\w+)\?$", r"Where was the \1 right before the \2?", q)
        r["question"] = q
    elif kind == "distract":
        rng = random.Random(18000 + seed)
        tmpl = ("{n} thought about the {r}.", "{n} talked about the {o}.", "{n} dreamed of the {r}.",
                "{n} read a story about the {o}.", "{n} remembered the {r} fondly.")
        cuts = [m.end() for m in re.finditer(r"\. ", r["input"])]
        ins = sorted(rng.sample(cuts, min(30, len(cuts))))
        out, last = [], 0
        for c in ins:
            t = rng.choice(tmpl).format(n=rng.choice(NAMES), r=rng.choice(P_ROOMS), o=rng.choice(list(P_ADJ)))
            out += [r["input"][last:c], t + " "]
            last = c
        r["input"] = "".join(out) + r["input"][last:]
    elif kind:
        raise ValueError(f"unknown perturbation {kind}")
    return r


def babi_unperturb(t):
    """Undo lower / adj on a sentence so babi_chain can parse it (gold chains only; selection never sees this)."""
    import re
    t = re.sub(rf"\b({'|'.join(n.lower() for n in NAMES)})\b", lambda m: m.group(1).capitalize(), t)
    return re.sub(rf"\b(?:{'|'.join(set(P_ADJ.values()))}) ({'|'.join(P_ADJ)})\b", r"\1", t)


@torch.no_grad()
def stage_notes(ctx):
    """Round 7 (2026-11-22). Training-free text notes for RWKV-7 (NoteBank-style hop 1, arXiv 2610.15715) and two
    multi-hop lookups on top of the same notes.
    Write (before the question): the book is read in 512-token chunks; per indexed layer/head every token gets a
    distinctiveness d = 1 - cos(k, mean k of its chunk); 2 notes per chunk (<= 64 tokens) are chosen as in NoteBank;
    each note gets one address per layer/head: a 16-coordinate slice of r at its most distinctive token.
    Address: the question is run from a copy of the end state; every layer/head votes for the note whose address best
    matches any question token (max cosine); top-R by votes.
    Conditions:
      base            the end state answers the question
      nb_R<r>         NoteBank: replay the top-r notes from the end state, then the question
      nbclean_R<r>    the same notes read from an empty state (instruction + notes + question)
      hops            ours: hop 1 by the question; names / objects in the retrieved notes give hop 2+ queries
                      ("Where is <name>?" / "Where is the <object>?"), routed natively; <= 3 hops, union in book
                      order, read from an empty state
      graph           ours: entity graph over all notes (edges = shared bAbI name / object words, by exact match);
                      start = NoteBank top-4 + notes naming the question's object; add notes of the people linked to
                      it; keep each person's latest per_person notes (latest fact wins); book order; empty state
      oracle_lex      upper bound of the read step: every sentence of the book that names a bAbI person, in order,
                      read from an empty state (not a method: it uses the bAbI vocabulary on the whole book)
    Diagnostics: notes per book, coverage (share of name sentences that some note overlaps), whether the target word
    is in the notes each method reads. OPRM on the same samples comes from Round 5 (paired offline)."""
    import re
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**N_DEFAULT, **(ctx.notes or {})}
    C, mx = T["chunk"], T["max_new"]
    S0 = next(iter(P_states_shape(model)))
    H, K = S0
    nh = NoteHook(T["layers"], H, K)
    names_re = re.compile(r"\b(" + "|".join(NAMES) + r")\b")
    nl = R.enc(tok, "\n")
    t_start = time.perf_counter()
    for task in T["tasks"]:
        data = load_dataset("RMT-team/babilong", T["config"], split=task)
        t0, rows = time.perf_counter(), []
        conds = ["base"] + [f"nb_R{r}" for r in T["R"]] + [f"nbclean_R{r}" for r in T["R"]] + ["hops", "graph",
                                                                                                "graph_auto",
                                                                                                "graph_qt",
                                                                                                "graph_nf",
                                                                                                "graph_nf_top",
                                                                                                "graph_rand", "bm25",
                                                                                                "bm25_prf",
                                                                                                "oracle_lex",
                                                                                                "ga_noseed", "ga_direct",
                                                                                                "mf_graph",
                                                                                                "sent_bm25prf", "gold",
                                                                                                "qonly"]
        if T["conds"]:
            conds = [c for c in conds if c in T["conds"]]
        for j in range(*T["samples"]):
            if time.perf_counter() - t_start > T["budget_s"]:
                print(f"[notes] time budget reached after {len(rows)} samples", flush=True)
                break
            tp = time.perf_counter()
            r0 = r0_orig = data[j]
            if T.get("perturb"):                             # Round 18 (reviewer M3): surface perturbation
                r0 = babi_perturb(r0, T["perturb"], j)
            pre, body, q = babi_prompt(tok, r0)
            ok = lambda out: babi_ok(out, r0["target"])
            qs = r0["question"].strip()
            mo = re.search(r"the (\w+)", qs)
            obj = mo.group(1).lower() if mo else ""
            row = {"task": task, "sample": j, "target": r0["target"], "question": qs, "length": len(pre) + len(body)}
            sid, starts, ends = _sentences(tok, body)
            # ---- write: read the book chunk by chunk, choose notes
            P.post_hook = nh.hook
            nh.mode = None
            _, _, st = R.run_segment(model, pre, {})
            dtok = torch.zeros(len(body))
            Dbuf, Rbuf, notes = {}, {}, []                       # position -> (L, H) / (L, H, d_rho)
            for a in range(0, len(body), C):
                b = min(a + C, len(body))
                nh.mode = "write"
                _, _, st = R.run_segment(model, body[a:b], st)
                buf = nh.take()
                D = torch.stack([buf[li][0] for li in nh.layers], 1)                      # (T, L, H)
                Rc = torch.stack([buf[li][1] for li in nh.layers], 1)                     # (T, L, H, d)
                dtok[a:b] = D.mean((1, 2))
                for t in range(a, b):
                    Dbuf[t], Rbuf[t] = D[t - a], Rc[t - a]
                for t in [t for t in Dbuf if t < a - T["tail"]]:
                    del Dbuf[t], Rbuf[t]
                if b - a < C:
                    continue                                     # NoteBank: no notes from an incomplete chunk
                lo = max(0, a - T["tail"])
                allowed = [(lo, b)]
                for _ in range(T["notes_per_chunk"]):
                    sp = _pick(dtok, allowed, sid, starts, ends, T["B"])
                    if sp is None:
                        break
                    s, e = sp
                    Dn = torch.stack([Dbuf[t] for t in range(s, e)])                      # (n, L, H)
                    Rn = torch.stack([Rbuf[t] for t in range(s, e)])                      # (n, L, H, d)
                    idx = Dn.argmax(0)                                                    # (L, H)
                    addr = torch.gather(Rn, 0, idx[None, :, :, None].expand(1, -1, -1, Rn.shape[-1]))[0]
                    notes.append({"s": s, "e": e, "addr": F.normalize(addr, dim=-1),
                                  "text": tok.decode(body[s:e])})
                    s0, e0 = starts[sid[s]], ends[sid[e - 1]]                             # exclude touched sentences
                    allowed = [(x, y) for (x, y) in ((lo, min(b, s0)), (max(lo, e0), b)) if y > x]
            nh.mode = None
            P.post_hook = None
            A = torch.stack([n["addr"] for n in notes]) if notes else None               # (N, L, H, d)
            for n in notes:
                n["ents"] = set(names_re.findall(n["text"])) | {o for o in BABI_OBJECTS if o in n["text"].lower()}
                n["caps"], n["things"] = auto_ents(n["text"])
            dfc = {}
            for n in notes:
                for w in n["caps"]:
                    dfc[w] = dfc.get(w, 0) + 1
            common = {w for w, c in dfc.items() if c > T["df_max"] * max(1, len(notes))}
            for n in notes:
                n["caps"] -= common

            def route(qids, Rk):
                if A is None:
                    return []
                P.post_hook = nh.hook
                nh.mode = "query"
                R.run_segment(model, qids, st)
                buf = nh.take()
                nh.mode = None
                P.post_hook = None
                u = F.normalize(torch.stack([buf[li] for li in nh.layers], 1), dim=-1)    # (Tq, L, H, d)
                sim = torch.einsum("tlhd,nlhd->tnlh", u, A).amax(0)                       # (N, L, H)
                votes = torch.bincount(sim.argmax(0).flatten(), minlength=len(notes))
                order = sorted(range(len(notes)), key=lambda i: (-int(votes[i]), i))
                return [i for i in order[:Rk] if votes[i] > 0]

            def clean_read(idx):
                idx = sorted(set(idx), key=lambda i: notes[i]["s"])
                ids = []
                for i in idx:
                    ids += body[notes[i]["s"]:notes[i]["e"]] + nl
                _, _, cs = R.run_segment(model, pre + (ids or R.enc(tok, "Nothing.")), {})
                _, t = qa_ent(model, q, cs, mx)
                return tok.decode(t), any(r0["target"].lower() in notes[i]["text"].lower() for i in idx)

            if "base" in conds:
                _, t = qa_ent(model, q, st, mx)
                out = tok.decode(t)
                row["base"], row["base_out"] = ok(out), out
            top = {}
            for Rk in sorted(set(T["R"] + [4, T["hop_R"]])):
                top[Rk] = route(q, Rk)
            for Rk in [r for r in T["R"] if f"nb_R{r}" in conds or f"nbclean_R{r}" in conds]:
                idx = sorted(top[Rk], key=lambda i: notes[i]["s"])
                ids = []
                for i in idx:
                    ids += body[notes[i]["s"]:notes[i]["e"]] + nl
                if ids:
                    _, _, rs = R.run_segment(model, ids, st)
                    _, t = qa_ent(model, q, rs, mx)
                else:
                    _, t = qa_ent(model, q, st, mx)
                out = tok.decode(t)
                row[f"nb_R{Rk}"], row[f"nb_R{Rk}_out"] = ok(out), out
                out, has = clean_read(top[Rk])
                row[f"nbclean_R{Rk}"], row[f"nbclean_R{Rk}_out"], row[f"nbclean_R{Rk}_has"] = ok(out), out, has
            # ---- ours: hop loop
            got, seen, frontier = list(top[T["hop_R"]]), set(), set()
            if "hops" not in conds:
                got = []
            for i in got:
                frontier |= notes[i]["ents"]
            for _ in range(T["hops"] - 1 if got else 0):
                new = [e for e in frontier if e not in seen]
                if not new:
                    break
                frontier = set()
                for e in new:
                    seen.add(e)
                    qtxt = f"Where is the {e}?" if e in BABI_OBJECTS else f"Where is {e}?"
                    for i in route(R.enc(tok, f"\n</context>\n\nQuestion: {qtxt}"), T["hop_R"]):
                        if i not in got:
                            got.append(i)
                            frontier |= notes[i]["ents"]
            if "hops" in conds:
                out, has = clean_read(got)
                row["hops"], row["hops_out"], row["hops_has"], row["hops_n"] = ok(out), out, has, len(set(got))
            # ---- ours: entity graph, latest fact wins
            start = set(top[4]) | {i for i, n in enumerate(notes) if obj and obj in n["ents"]}
            people = set()
            for i in start:
                if obj in notes[i]["ents"] or not obj:
                    people |= {e for e in notes[i]["ents"] if e in NAMES}
            keep = {i for i in start if obj in notes[i]["ents"]}
            keep = set(sorted(keep, key=lambda i: notes[i]["s"])[-6:]) | set(top[4])
            for p in people:
                mine = sorted([i for i, n in enumerate(notes) if p in n["ents"]], key=lambda i: notes[i]["s"])
                keep |= set(mine[-T["per_person"]:])
            keep = sorted(keep, key=lambda i: notes[i]["s"])[-T["graph_cap"]:]
            if "graph" in conds:
                out, has = clean_read(keep)
                row["graph"], row["graph_out"], row["graph_has"], row["graph_n"] = ok(out), out, has, len(keep)
            # ---- ours, no task word list: the same graph with auto_ents (caps = agents, "the <noun>" = things)
            if "graph_auto" in conds:
                qcaps, qthings = auto_ents(qs)
                qthings = {obj} if obj else qthings              # the question's first "the <noun>", as in graph
                hit = lambda n: bool(n["things"] & qthings) or bool(n["caps"] & qcaps)
                objn = sorted([i for i, n in enumerate(notes) if hit(n)], key=lambda i: notes[i]["s"])
                agents = set(qcaps)
                for i in set(objn) | set(top[4]):
                    if hit(notes[i]) or not qthings:
                        agents |= notes[i]["caps"]
                keep2 = set(objn[-6:]) | set(top[4])
                for p_ in agents:
                    mine = sorted([i for i, n in enumerate(notes) if p_ in n["caps"]], key=lambda i: notes[i]["s"])
                    keep2 |= set(mine[-T["per_person"]:])
                keep2 = sorted(keep2, key=lambda i: notes[i]["s"])[-T["graph_cap"]:]
                row["_ga_keep"] = keep2
                row["_ga_keep_ids"] = keep2
                out, has = clean_read(keep2)
                row["graph_auto"], row["graph_auto_out"], row["graph_auto_has"] = ok(out), out, has
                row["graph_auto_n"], row["auto_agents"] = len(keep2), sorted(agents)[:30]
                row["auto_agent_prec"] = len(agents & set(NAMES)) / max(1, len(agents))
            # ---- ours, question-aware time (2026-11-23): if the question names a second thing ("... before the
            # bathroom?"), read the graph as it was at the latest note that mentions it, i.e. keep only notes up to
            # that note; otherwise identical to graph_auto
            if "graph_qt" in conds:
                qcaps, qth_all = auto_ents(qs)
                qthings = {obj} if obj else qth_all
                anchors = qth_all - qthings
                hit = lambda n: bool(n["things"] & qthings) or bool(n["caps"] & qcaps)
                objn = sorted([i for i, n in enumerate(notes) if hit(n)], key=lambda i: notes[i]["s"])
                agents = set(qcaps)
                for i in set(objn) | set(top[4]):
                    if hit(notes[i]) or not qthings:
                        agents |= notes[i]["caps"]
                pool = set(objn) | set(top[4])
                for p_ in agents:
                    pool |= {i for i, n in enumerate(notes) if p_ in n["caps"]}
                cut = None
                if anchors:
                    an = [i for i in pool if notes[i]["things"] & anchors]
                    if an:
                        cut = notes[max(an, key=lambda i: notes[i]["s"])]["s"]
                if cut is None:
                    keep4 = row.get("_ga_keep")
                else:
                    pool = [i for i in pool if notes[i]["s"] <= cut]
                    keep4 = set(sorted([i for i in pool if i in set(objn)], key=lambda i: notes[i]["s"])[-6:])
                    for p_ in agents:
                        mine = sorted([i for i in pool if p_ in notes[i]["caps"]], key=lambda i: notes[i]["s"])
                        keep4 |= set(mine[-T["per_person"]:])
                    keep4 = sorted(keep4, key=lambda i: notes[i]["s"])[-T["graph_cap"]:]
                if keep4 is None:
                    keep4 = []
                out, has = clean_read(keep4)
                row["graph_qt"], row["graph_qt_out"], row["graph_qt_has"] = ok(out), out, has
                row["graph_qt_cut"], row["graph_qt_anchors"] = cut is not None, sorted(anchors)
            row.pop("_ga_keep", None)
            # ---- ours, native-feature links (2026-11-24, Round 10): no words at all. Edges come from the model's own
            # query/key features: a kept note's text is run as a query from the end state and routed like the
            # question (layer/head votes over note addresses). Start = NoteBank top-4 (routed by the question).
            # Each kept note adds nf_keep of its nf_R routed neighbours: graph_nf keeps the LATEST ones (latest fact
            # wins, by book position), graph_nf_top keeps the best-voted ones (ablation: no time rule).
            # nf_depth expansion rounds; cap graph_cap by book position; book order; empty state.
            for cnf in [c for c in ("graph_nf", "graph_nf_top") if c in conds]:
                keepn, frontier, cache = list(top[4]), list(top[4]), row.setdefault("_nf_cache", {})
                for _ in range(T.get("nf_depth", 2)):
                    nxt = []
                    for i in frontier:
                        if i not in cache:
                            cache[i] = [c for c in route(list(body[notes[i]["s"]:notes[i]["e"]]), T.get("nf_R", 8))
                                        if c != i]
                        cand = cache[i]
                        if cnf == "graph_nf":
                            cand = sorted(cand, key=lambda c: notes[c]["s"])[-T.get("nf_keep", 2):]
                        else:
                            cand = cand[:T.get("nf_keep", 2)]
                        for c in cand:
                            if c not in keepn:
                                keepn.append(c)
                                nxt.append(c)
                    frontier = nxt
                keepn = sorted(set(keepn), key=lambda i: notes[i]["s"])[-T["graph_cap"]:]
                out, has = clean_read(keepn)
                row[cnf], row[f"{cnf}_out"], row[f"{cnf}_has"], row[f"{cnf}_n"] = ok(out), out, has, len(keepn)
            row.pop("_nf_cache", None)
            # ---- reviewer baselines (2026-11-22), same note budget K as graph_auto
            Kb = row.get("graph_auto_n", T["graph_cap"])
            if "graph_rand" in conds:                        # graph_auto without the time rule: random, not latest
                import random
                rng = random.Random(1000 + j)
                qcaps, qthings = auto_ents(qs)
                qthings = {obj} if obj else qthings
                hit = lambda n: bool(n["things"] & qthings) or bool(n["caps"] & qcaps)
                objn = [i for i, n in enumerate(notes) if hit(n)]
                agents = set(qcaps)
                for i in set(objn) | set(top[4]):
                    if hit(notes[i]) or not qthings:
                        agents |= notes[i]["caps"]
                keep3 = set(rng.sample(objn, min(6, len(objn)))) | set(top[4])
                for p_ in sorted(agents):
                    mine = [i for i, n in enumerate(notes) if p_ in n["caps"]]
                    keep3 |= set(rng.sample(mine, min(T["per_person"], len(mine))))
                keep3 = sorted(keep3)
                keep3 = rng.sample(keep3, min(len(keep3), T["graph_cap"]))
                out, has = clean_read(keep3)
                row["graph_rand"], row["graph_rand_out"], row["graph_rand_has"] = ok(out), out, has
            if "bm25" in conds or "bm25_prf" in conds:
                docs = [bm25_terms(n["text"]) for n in notes]
                qt = bm25_terms(qs)
                order = bm25_rank(qt, docs)
                if "bm25" in conds:
                    out, has = clean_read(order[:Kb])
                    row["bm25"], row["bm25_out"], row["bm25_has"] = ok(out), out, has
                if "bm25_prf" in conds:                      # pseudo-relevance feedback: add the top-3 notes' words
                    qx = qt + [w for i in order[:3] for w in docs[i]]
                    order2 = bm25_rank(qx, docs)
                    out, has = clean_read(order2[:Kb])
                    row["bm25_prf"], row["bm25_prf_out"], row["bm25_prf_has"] = ok(out), out, has
            # ---- Round 17 controls (2026-12-01, reviewer M1/M2/M4/M7); all read from an empty state like graph_auto.
            # Every arm's selected spans are logged (row["sel"]) with its reader tokens (notes + separators), so
            # arms can be compared at matched tokens and audited against the gold chain afterwards.
            def span_read(spans):
                ids = []
                for s_, e_ in sorted(spans):
                    ids += body[s_:e_] + nl
                _, _, cs = R.run_segment(model, pre + (ids or R.enc(tok, "Nothing.")), {})
                _, t = qa_ent(model, q, cs, mx)
                out = tok.decode(t)
                return ok(out), out, any(r0["target"].lower() in tok.decode(body[s_:e_]).lower() for s_, e_ in spans)

            rtok = lambda spans: sum(e_ - s_ for s_, e_ in spans) + len(nl) * len(spans)
            nsp = lambda nb, idx: sorted((nb[i]["s"], nb[i]["e"]) for i in idx)
            sel = {}
            ga_ids = row.get("_ga_keep_ids")
            if ga_ids is not None:
                sel["graph_auto"] = nsp(notes, ga_ids)
                row["seed"], row["seed_kept"] = list(top[4]), len(set(top[4]) & set(ga_ids))
                row["ga_precap"] = len(ga_rule(notes, qs, obj, top[4], T["per_person"], 10 ** 9))
            budget = rtok(sel["graph_auto"]) if "graph_auto" in sel else (64 + len(nl)) * Kb
            row["ga_tokens"] = budget
            if "bm25_prf" in conds and "order2" in locals():
                sel["bm25_prf"] = nsp(notes, order2[:Kb])
            if "ga_noseed" in conds:                         # graph_auto rule without the 4 natively routed notes
                k_ = ga_rule(notes, qs, obj, [], T["per_person"], T["graph_cap"])
                sel["ga_noseed"] = nsp(notes, k_)
                row["ga_noseed"], row["ga_noseed_out"], row["ga_noseed_has"] = span_read(sel["ga_noseed"])
            if "ga_direct" in conds:                         # direct hits only (no name expansion), filled to the
                qc_, qth_ = auto_ents(qs)                    # same reader tokens: seed first, then every direct hit,
                qth_ = {obj} if obj else qth_                # most recent first
                hits = sorted([i for i, n in enumerate(notes) if (n["things"] & qth_) or (n["caps"] & qc_)],
                              key=lambda i: -notes[i]["s"])
                k_, used = [], 0
                for i in list(top[4]) + hits:
                    ln = notes[i]["e"] - notes[i]["s"] + len(nl)
                    if i in k_ or used + ln > budget:
                        continue
                    k_.append(i)
                    used += ln
                sel["ga_direct"] = nsp(notes, k_)
                row["ga_direct"], row["ga_direct_out"], row["ga_direct_has"] = span_read(sel["ga_direct"])
                row["ga_direct_hits"] = len(hits)
            if "mf_graph" in conds:                          # model-free writer (max-IDF sentences) + the same rule
                mfn = mf_notes(tok, body, starts, ends, C, T["notes_per_chunk"], T["B"], T["df_max"])
                k_ = ga_rule(mfn, qs, obj, [], T["per_person"], T["graph_cap"])
                sel["mf_graph"] = nsp(mfn, k_)
                row["mf_graph"], row["mf_graph_out"], row["mf_graph_has"] = span_read(sel["mf_graph"])
                row["mf_notes"], row["mf_stored_tokens"] = len(mfn), sum(n["e"] - n["s"] for n in mfn)
                row["nb_stored_tokens"] = sum(n["e"] - n["s"] for n in notes)
            if "sent_bm25prf" in conds:                      # no writer: bm25+PRF over every book sentence,
                sp = [(starts[k], ends[k]) for k in range(len(ends))]      # filled to the same reader tokens
                sdocs = [bm25_terms(tok.decode(body[s_:e_])) for s_, e_ in sp]
                qt_ = bm25_terms(qs)
                o1 = bm25_rank(qt_, sdocs)
                o2 = bm25_rank(qt_ + [w for i in o1[:3] for w in sdocs[i]], sdocs)
                pick, used = [], 0
                for i in o2:
                    ln = sp[i][1] - sp[i][0] + len(nl)
                    if used + ln > budget:
                        continue
                    pick.append(sp[i])
                    used += ln
                    if used >= budget - 4:
                        break
                sel["sent_bm25prf"] = sorted(pick)
                row["sent_bm25prf"], row["sent_bm25prf_out"], row["sent_bm25prf_has"] = span_read(sel["sent_bm25prf"])
            # ---- gold chain (validated by simulating the bAbI facts): complete-chain recall per arm, a reader given
            # only the gold facts, and the same with the object's get fact(s) removed
            if "gold" in conds:
                texts = [(k, babi_unperturb(tok.decode(body[starts[k]:ends[k]]))) for k in range(len(ends))]
                texts = [(k, t_) for k, t_ in texts if names_re.search(t_)]
                ch = babi_chain(texts, r0_orig["question"].strip(), r0["target"])
                row["chain_ok"] = ch is not None
                row["gold"] = row["gold_m1"] = 0                  # stays 0 for unvalidated chains; pool on chain_ok
                if ch is not None:
                    gk, gets, _ = ch
                    gsp = [(starts[k], ends[k]) for k in gk]
                    row["gold_ids"], row["gold_gets"] = gk, gets
                    row["gold"], row["gold_out"], _ = span_read(gsp)
                    row["gold_m1"], row["gold_m1_out"], _ = span_read([(starts[k], ends[k]) for k in gk if k not in gets])
                    cov = lambda spans: all(any(s_ < ge and e_ > gs for s_, e_ in spans) for gs, ge in gsp)
                    for c_, spans in sel.items():
                        row[f"chain_{c_}"] = cov(spans)
                    # Round 19 (2026-12-06, review r3 N1/m5): intact-support chain (each gold sentence wholly inside
                    # one span) per arm and for the whole native note bank, and gold sentences in the skipped tail
                    intact = lambda spans: all(any(s_ <= gs and e_ >= ge for s_, e_ in spans) for gs, ge in gsp)
                    for c_, spans in sel.items():
                        row[f"chainI_{c_}"] = intact(spans)
                    bank = [(n["s"], n["e"]) for n in notes]
                    row["chain_bank"], row["chainI_bank"] = cov(bank), intact(bank)
                    lastc = (len(body) // C) * C
                    row["gold_in_tail"] = sum(ge > lastc for gs, ge in gsp)
                    row["gold_n"], row["body_len"], row["last_chunk_end"] = len(gsp), len(body), lastc
            if "qonly" in conds:                             # reader with no notes at all (question-only control)
                row["qonly"], row["qonly_out"], _ = span_read([])
            row["perturb"] = T.get("perturb")
            row["sel"] = sel
            row["sel_tokens"] = {c_: rtok(v) for c_, v in sel.items()}
            row.pop("_ga_keep_ids", None)
            row["K_budget"] = Kb
            # ---- oracle_lex: every name sentence of the book
            ns = [k for k in range(len(starts)) if names_re.search(tok.decode(body[starts[k]:ends[k]]))]
            if "oracle_lex" in conds:
                ids = []
                for k in ns:
                    ids += body[starts[k]:ends[k]] + nl
                _, _, cs = R.run_segment(model, pre + (ids or R.enc(tok, "Nothing.")), {})
                _, t = qa_ent(model, q, cs, mx)
                out = tok.decode(t)
                row["oracle_lex"], row["oracle_lex_out"] = ok(out), out
            cov = [k for k in ns if any(n["s"] < ends[k] and n["e"] > starts[k] for n in notes)]
            row["n_notes"], row["n_name_sents"], row["coverage"] = len(notes), len(ns), len(cov) / max(1, len(ns))
            row["notes_named"] = [n["text"] for n in notes if n["ents"] & set(NAMES)][:40]
            del st
            torch.cuda.empty_cache()
            row["wall_s"] = time.perf_counter() - tp
            rows.append(row)
            log(ctx, "notes_row", **row)
            print(f"    [{len(rows)}] {task} #{j} want {r0['target']!r} ({row['wall_s']:.0f}s) notes={len(notes)} "
                  f"cov={row['coverage']:.2f} " + " ".join(f"{c}={row[c]}" for c in conds), flush=True)
        if not rows:
            continue
        acc = {c: sum(r[c] for r in rows) / len(rows) for c in conds}
        vs = ({c: mcnemar([r[c] for r in rows], [r["base"] for r in rows]) for c in conds if c != "base"}
              if "base" in conds else {})
        vs_nb = ({c: mcnemar([r[c] for r in rows], [r["nb_R4"] for r in rows])
                  for c in ("hops", "graph", "graph_auto", "graph_nf", "graph_nf_top") if c in conds}
                 if "nb_R4" in conds else {})
        if "graph_nf" in conds and "graph_nf_top" in conds:
            vs_nb["graph_nf_vs_graph_nf_top"] = mcnemar([r["graph_nf"] for r in rows], [r["graph_nf_top"] for r in rows])
        if "graph" in conds and "graph_auto" in conds:
            vs_nb["graph_auto_vs_graph"] = mcnemar([r["graph_auto"] for r in rows], [r["graph"] for r in rows])
        if "graph_auto" in conds:
            for c in ("graph_qt", "graph_rand", "bm25", "bm25_prf", "graph_nf", "graph_nf_top", "ga_noseed",
                      "ga_direct", "mf_graph", "sent_bm25prf"):
                if c in conds:
                    vs_nb[f"graph_auto_vs_{c}"] = mcnemar([r["graph_auto"] for r in rows], [r[c] for r in rows])
        diag = {"notes": sum(r["n_notes"] for r in rows) / len(rows),
                "coverage": sum(r["coverage"] for r in rows) / len(rows),
                **{f"{c}_has": sum(r[f"{c}_has"] for r in rows) / len(rows)
                   for c in ["nbclean_R4", "hops", "graph", "graph_auto", "graph_qt", "graph_rand", "bm25", "bm25_prf",
                             "graph_nf", "graph_nf_top", "ga_noseed", "ga_direct", "mf_graph", "sent_bm25prf"]
                   if f"{c}_has" in rows[0]},
                **({"auto_agent_prec": sum(r["auto_agent_prec"] for r in rows) / len(rows)}
                   if "graph_auto" in conds else {})}
        print(f"[notes] {task} {T['config']} n={len(rows)} ({time.perf_counter() - t0:.0f}s): "
              + "  ".join(f"{c}:{a:.2f}" for c, a in acc.items()), flush=True)
        print("  diag: " + "  ".join(f"{k}:{v:.2f}" for k, v in diag.items()), flush=True)
        print("  vs base: " + "; ".join(f"{c} +{w}/-{lo} p={p:.4f}" for c, (w, lo, p) in vs.items()), flush=True)
        print("  vs nb_R4: " + "; ".join(f"{c} +{w}/-{lo} p={p:.4f}" for c, (w, lo, p) in vs_nb.items()), flush=True)
        log(ctx, "notes", task=task, config=T["config"], acc=acc, diag=diag, vs_base=vs, vs_nb=vs_nb, n=len(rows),
            settings=T, wall_s=time.perf_counter() - t0)


# ---------------------------------------------------------------- Round 17c (2026-12-02): writer + gold controls
MG_DEFAULT = {"config": "128k", "tasks": ["qa3"], "samples": [0, 50], "chunk": 512, "notes_per_chunk": 2, "B": 64,
              "max_new": 5, "graph_cap": 16, "per_person": 3, "df_max": 0.3, "budget_s": 39000, "sg_budget": 800,
              "conds": ["mf2_graph", "mfr_graph", "gold", "gold_m1", "gold_mans", "gold_d", "gold_d_m1", "qonly"]}


@torch.no_grad()
def stage_mfgold(ctx):
    """Round 17c, the two Round 17 controls that the smoke run showed were broken, without the native write pass
    (none of these arms uses the model's notes, so a sample costs a few short reads instead of a 128K write).
      mf2_graph   model-free writer (mf_notes2, rank idf: native-shaped <= 64-token notes, stored tokens comparable to
                  the native writer) + the graph_auto rule without seed; pairs with Round 17 ga_noseed (writer credit)
      mfr_graph   the same with random start sentences (lower reference for any writer)
      gold*       gold readers from gold_variants (validated chains only); qonly = no notes
    Every arm reads from an empty state with the notes prompt, exactly like span_read in stage_notes."""
    import re
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**MG_DEFAULT, **(getattr(ctx, "mfgold", None) or {})}
    conds, mx = T["conds"], T["max_new"]
    names_re = re.compile(r"\b(" + "|".join(NAMES) + r")\b")
    nl = R.enc(tok, "\n")
    t_start = time.perf_counter()
    for task in T["tasks"]:
        data = load_dataset(T.get("dataset", "RMT-team/babilong"), T["config"], split=task)   # Round 17e: held-out set
        t0, rows = time.perf_counter(), []
        for j in range(*T["samples"]):
            if time.perf_counter() - t_start > T["budget_s"]:
                print(f"[mfgold] time budget reached after {len(rows)} samples", flush=True)
                break
            tp = time.perf_counter()
            r0 = r0_orig = data[j]
            if T.get("perturb"):                             # Round 17e: surface perturbation (as Round 18)
                r0 = babi_perturb(r0, T["perturb"], j)
            pre, body, q = babi_prompt(tok, r0)
            qs = r0["question"].strip()
            mo = re.search(r"the (\w+)", qs)
            obj = mo.group(1).lower() if mo else ""
            row = {"task": task, "sample": j, "target": r0["target"], "question": qs, "length": len(pre) + len(body)}
            sid, starts, ends = _sentences(tok, body)

            def span_read(spans):
                ids = []
                for s_, e_ in sorted(spans):
                    ids += body[s_:e_] + nl
                _, _, cs = R.run_segment(model, pre + (ids or R.enc(tok, "Nothing.")), {})
                _, t = qa_ent(model, q, cs, mx)
                out = tok.decode(t)
                return babi_ok(out, r0["target"]), out

            rtok = lambda spans: sum(e_ - s_ for s_, e_ in spans) + len(nl) * len(spans)
            sel = {}
            for c_, rank in (("mf2_graph", "idf"), ("mfr_graph", "rand")):
                if c_ not in conds:
                    continue
                mfn = mf_notes2(tok, body, starts, ends, T["chunk"], T["notes_per_chunk"], T["B"], T["df_max"],
                                rank=rank, seed=j)
                k_ = ga_rule(mfn, qs, obj, [], T["per_person"], T["graph_cap"])
                sel[c_] = sorted((mfn[i]["s"], mfn[i]["e"]) for i in k_)
                row[c_], row[c_ + "_out"] = span_read(sel[c_])
                row[c_ + "_has"] = any(r0["target"].lower() in mfn[i]["text"].lower() for i in k_)
                row[c_ + "_notes"], row[c_ + "_stored"] = len(mfn), sum(n["e"] - n["s"] for n in mfn)
                ns_ = [k for k in range(len(ends)) if names_re.search(tok.decode(body[starts[k]:ends[k]]))]
                row[c_ + "_coverage"] = (sum(any(n["s"] < ends[k] and n["e"] > starts[k] for n in mfn) for k in ns_)
                                         / max(1, len(ns_)))
            if any(c_ in conds for c_ in ("sg16", "sgfill", "sb_m16", "sb_fill")):      # Round 17d (exploratory)
                t_ss = time.perf_counter()
                ss = sent_select(tok, body, starts, ends, qs, obj, T["per_person"], T["graph_cap"], T["sg_budget"],
                                 T["df_max"], len(nl))
                row["sent_select_s"] = time.perf_counter() - t_ss            # Round 19: selector latency (CPU)
                for c_ in ("sg16", "sgfill", "sb_m16", "sb_fill"):
                    if c_ in conds:
                        sel[c_] = ss[c_]
                        row[c_], row[c_ + "_out"] = span_read(ss[c_])
                        row[c_ + "_has"] = any(r0["target"].lower() in tok.decode(body[s_:e_]).lower() for s_, e_ in ss[c_])
            texts = [(k, babi_unperturb(tok.decode(body[starts[k]:ends[k]]))) for k in range(len(ends))]
            texts = [(k, t_) for k, t_ in texts if names_re.search(t_)]
            ch = babi_chain(texts, r0_orig["question"].strip(), r0["target"])
            row["chain_ok"] = ch is not None
            row["dataset"], row["perturb"] = T.get("dataset", "RMT-team/babilong"), T.get("perturb")
            gv = gold_variants(texts, ch[0], ch[1], r0["target"]) if ch is not None else {}
            row["gold_sets"] = gv
            for c_ in ("gold", "gold_m1", "gold_mans", "gold_d", "gold_d_m1"):
                if c_ in conds:
                    if c_ in gv:
                        sp = [(starts[k], ends[k]) for k in gv[c_]]
                        row[c_], row[c_ + "_out"] = span_read(sp)
                        row[c_ + "_tokens"] = rtok(sp)
                    else:
                        row[c_] = None                       # unvalidated chain: excluded when pooling
            if ch is not None:
                gsp = [(starts[k], ends[k]) for k in ch[0]]
                for c_, spans in sel.items():
                    row[f"chain_{c_}"] = all(any(s_ < ge and e_ > gs for s_, e_ in spans) for gs, ge in gsp)
            if "qonly" in conds:
                row["qonly"], row["qonly_out"] = span_read([])
            row["sel"], row["sel_tokens"] = sel, {c_: rtok(v) for c_, v in sel.items()}
            torch.cuda.empty_cache()
            row["wall_s"] = time.perf_counter() - tp
            rows.append(row)
            log(ctx, "mfgold_row", **row)
            print(f"    [{len(rows)}] {task} #{j} want {r0['target']!r} ({row['wall_s']:.0f}s) chain_ok={row['chain_ok']} "
                  + " ".join(f"{c}={row.get(c)}" for c in conds), flush=True)
        if not rows:
            continue
        acc = {}
        for c in conds:
            v = [r[c] for r in rows if r.get(c) is not None]
            acc[c] = (sum(v) / len(v), len(v)) if v else (0.0, 0)
        ok_rows = [r for r in rows if r["chain_ok"]]
        vs = {}
        for a_, b_ in (("gold", "gold_m1"), ("gold", "gold_mans"), ("gold_d", "gold_d_m1"), ("gold", "gold_d"),
                       ("mf2_graph", "mfr_graph"), ("sg16", "sb_m16"), ("sgfill", "sb_fill"), ("sgfill", "sg16")):
            rr = [r for r in (ok_rows if a_.startswith("gold") else rows)
                  if r.get(a_) is not None and r.get(b_) is not None]
            if rr:
                vs[f"{a_}_vs_{b_}"] = mcnemar([r[a_] for r in rr], [r[b_] for r in rr])
        diag = {f"{c}_{k}": sum(r[f"{c}_{k}"] for r in rows) / len(rows)
                for c in ("mf2_graph", "mfr_graph") if c in conds for k in ("stored", "notes", "coverage", "has")}
        diag["chain_ok"] = len(ok_rows) / len(rows)
        for c in ("sg16", "sgfill", "sb_m16", "sb_fill"):
            if c in conds:
                diag[f"{c}_tokens"] = sum(r["sel_tokens"][c] for r in rows) / len(rows)
                diag[f"{c}_has"] = sum(r[c + "_has"] for r in rows) / len(rows)
        for c in ("mf2_graph", "mfr_graph", "sg16", "sgfill", "sb_m16", "sb_fill"):
            if c in conds and ok_rows:
                diag[f"chain_{c}"] = sum(r.get(f"chain_{c}", False) for r in ok_rows) / len(ok_rows)
        print(f"[mfgold] {task} {T['config']} n={len(rows)} ({time.perf_counter() - t0:.0f}s): "
              + "  ".join(f"{c}:{a:.2f}(n={n})" for c, (a, n) in acc.items()), flush=True)
        print("  diag: " + "  ".join(f"{k}:{v:.2f}" for k, v in diag.items()), flush=True)
        print("  pairs: " + "; ".join(f"{c} +{w}/-{lo} p={p:.4f}" for c, (w, lo, p) in vs.items()), flush=True)
        log(ctx, "mfgold", task=task, config=T["config"], acc=acc, diag=diag, pairs=vs, n=len(rows), settings=T,
            wall_s=time.perf_counter() - t0)


# ---------------------------------------------------------------- cost measurement (Round 15, 2026-11-30)
CO_DEFAULT = {"config": "128k", "tasks": ["qa2"], "samples": [0, 6], "chunk": 512, "notes_per_chunk": 2, "B": 64,
              "tail": 32, "layers": [3, 7, 11, 15, 19, 23, 27, 31], "max_new": 5, "graph_cap": 16, "per_person": 3,
              "df_max": 0.3, "oprm_chunk": 8192, "budget_s": 30000}


def _bytes(x):
    if torch.is_tensor(x):
        return x.numel() * x.element_size()
    if isinstance(x, dict):
        return sum(_bytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(_bytes(v) for v in x)
    return 0


@torch.no_grad()
def stage_cost(ctx):
    """Round 15 (2026-11-30): wall-clock, token and memory cost of every method on the same BABILong books, measured
    phase by phase with cuda synchronisation (stage_notes only logs one wall time per row). Phases per sample:
      plain      read the book in 512-token chunks with no hook (what base and in-state NoteBank pay)
      write      the same read with the note writer on (NoteHook + note choice + entity words); overhead = write - plain
      base_ans   answer from the end state
      route      run the question from the end state and vote over note addresses (NoteBank routing, top-4)
      nb_R4      replay 4 notes in-state + answer;  nbclean_R4  4 notes from an empty state + answer
      ga_select  graph_auto note choice (CPU);  ga_read  its <=16 notes from an empty state + answer
      bm25_prf   bm25 + feedback choice and read at the same budget
      oprm       OPRM 8K: every chunk + question from an empty state, min-entropy answer
    Also: tokens processed per method, peak GPU memory per phase, bytes stored (state, note text, note addresses).
    The write and routing code is a copy of stage_notes (unchanged); answers are logged only as a sanity check.
    Sample 0 includes kernel warm-up; the summary averages samples 1+ when there are at least 2."""
    import re
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**CO_DEFAULT, **(getattr(ctx, "cost", None) or {})}
    C, mx = T["chunk"], T["max_new"]
    H, K = next(iter(P_states_shape(model)))
    nh = NoteHook(T["layers"], H, K)
    nl = R.enc(tok, "\n")
    t_start = time.perf_counter()

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()

    for task in T["tasks"]:
        data = load_dataset("RMT-team/babilong", T["config"], split=task)
        rows = []
        for j in range(*T["samples"]):
            if time.perf_counter() - t_start > T["budget_s"]:
                print(f"[cost] time budget reached after {len(rows)} samples", flush=True)
                break
            r0 = data[j]
            pre, body, q = babi_prompt(tok, r0)
            ok = lambda out: babi_ok(out, r0["target"])
            qs = r0["question"].strip()
            mo = re.search(r"the (\w+)", qs)
            obj = mo.group(1).lower() if mo else ""
            row = {"task": task, "sample": j, "length": len(pre) + len(body), "q_len": len(q)}
            tm, mem = {}, {}

            def phase(name, t0):
                tm[name] = clock() - t0
                mem[name] = torch.cuda.max_memory_allocated() / 2 ** 30
                torch.cuda.reset_peak_memory_stats()

            sid, starts, ends = _sentences(tok, body)
            # ---- plain read (no hook), same chunking as the writer
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = clock()
            _, _, st0 = R.run_segment(model, pre, {})
            for a in range(0, len(body), C):
                _, _, st0 = R.run_segment(model, body[a:a + C], st0)
            phase("plain", t0)
            row["state_bytes"] = _bytes(st0)
            t0 = clock()
            _, t = qa_ent(model, q, st0, mx)
            phase("base_ans", t0)
            row["base"] = ok(tok.decode(t))
            del st0
            torch.cuda.empty_cache()
            # ---- write (copy of stage_notes)
            t0 = clock()
            P.post_hook = nh.hook
            nh.mode = None
            _, _, st = R.run_segment(model, pre, {})
            dtok = torch.zeros(len(body))
            Dbuf, Rbuf, notes = {}, {}, []
            for a in range(0, len(body), C):
                b = min(a + C, len(body))
                nh.mode = "write"
                _, _, st = R.run_segment(model, body[a:b], st)
                buf = nh.take()
                D = torch.stack([buf[li][0] for li in nh.layers], 1)
                Rc = torch.stack([buf[li][1] for li in nh.layers], 1)
                dtok[a:b] = D.mean((1, 2))
                for t_ in range(a, b):
                    Dbuf[t_], Rbuf[t_] = D[t_ - a], Rc[t_ - a]
                for t_ in [t_ for t_ in Dbuf if t_ < a - T["tail"]]:
                    del Dbuf[t_], Rbuf[t_]
                if b - a < C:
                    continue
                lo = max(0, a - T["tail"])
                allowed = [(lo, b)]
                for _ in range(T["notes_per_chunk"]):
                    sp = _pick(dtok, allowed, sid, starts, ends, T["B"])
                    if sp is None:
                        break
                    s, e = sp
                    Dn = torch.stack([Dbuf[t_] for t_ in range(s, e)])
                    Rn = torch.stack([Rbuf[t_] for t_ in range(s, e)])
                    idx = Dn.argmax(0)
                    addr = torch.gather(Rn, 0, idx[None, :, :, None].expand(1, -1, -1, Rn.shape[-1]))[0]
                    notes.append({"s": s, "e": e, "addr": F.normalize(addr, dim=-1), "text": tok.decode(body[s:e])})
                    s0, e0 = starts[sid[s]], ends[sid[e - 1]]
                    allowed = [(x, y) for (x, y) in ((lo, min(b, s0)), (max(lo, e0), b)) if y > x]
            nh.mode = None
            P.post_hook = None
            A = torch.stack([n["addr"] for n in notes]) if notes else None
            for n in notes:
                n["caps"], n["things"] = auto_ents(n["text"])
            dfc = {}
            for n in notes:
                for w in n["caps"]:
                    dfc[w] = dfc.get(w, 0) + 1
            common = {w for w, c in dfc.items() if c > T["df_max"] * max(1, len(notes))}
            for n in notes:
                n["caps"] -= common
            docs = [bm25_terms(n["text"]) for n in notes]
            phase("write", t0)
            row["n_notes"] = len(notes)
            row["note_tokens"] = sum(n["e"] - n["s"] for n in notes)
            row["note_text_bytes"] = sum(len(n["text"].encode("utf-8")) for n in notes)
            row["addr_bytes"] = _bytes(A)

            def clean_read(idx):
                idx = sorted(set(idx), key=lambda i: notes[i]["s"])
                ids = []
                for i in idx:
                    ids += body[notes[i]["s"]:notes[i]["e"]] + nl
                ids = pre + (ids or R.enc(tok, "Nothing."))
                _, _, cs = R.run_segment(model, ids, {})
                _, t = qa_ent(model, q, cs, mx)
                return ok(tok.decode(t)), len(ids) + len(q)

            # ---- route (NoteBank routing, top-4)
            t0 = clock()
            P.post_hook = nh.hook
            nh.mode = "query"
            R.run_segment(model, q, st)
            buf = nh.take()
            nh.mode = None
            P.post_hook = None
            u = F.normalize(torch.stack([buf[li] for li in nh.layers], 1), dim=-1)
            sim = torch.einsum("tlhd,nlhd->tnlh", u, A).amax(0)
            votes = torch.bincount(sim.argmax(0).flatten(), minlength=len(notes))
            order = sorted(range(len(notes)), key=lambda i: (-int(votes[i]), i))
            top4 = [i for i in order[:4] if votes[i] > 0]
            phase("route", t0)
            # ---- nb_R4 in-state
            t0 = clock()
            ids = []
            for i in sorted(top4, key=lambda i: notes[i]["s"]):
                ids += body[notes[i]["s"]:notes[i]["e"]] + nl
            rs = R.run_segment(model, ids, st)[2] if ids else st
            _, t = qa_ent(model, q, rs, mx)
            phase("nb_R4", t0)
            row["nb_R4"], row["nb_R4_tokens"] = ok(tok.decode(t)), len(ids) + len(q)
            del rs
            t0 = clock()
            row["nbclean_R4"], row["nbclean_R4_tokens"] = clean_read(top4)
            phase("nbclean_R4", t0)
            # ---- graph_auto (copy of stage_notes)
            t0 = clock()
            qcaps, qthings = auto_ents(qs)
            qthings = {obj} if obj else qthings
            hit = lambda n: bool(n["things"] & qthings) or bool(n["caps"] & qcaps)
            objn = sorted([i for i, n in enumerate(notes) if hit(n)], key=lambda i: notes[i]["s"])
            agents = set(qcaps)
            for i in set(objn) | set(top4):
                if hit(notes[i]) or not qthings:
                    agents |= notes[i]["caps"]
            keep2 = set(objn[-6:]) | set(top4)
            for p_ in agents:
                mine = sorted([i for i, n in enumerate(notes) if p_ in n["caps"]], key=lambda i: notes[i]["s"])
                keep2 |= set(mine[-T["per_person"]:])
            keep2 = sorted(keep2, key=lambda i: notes[i]["s"])[-T["graph_cap"]:]
            phase("ga_select", t0)
            t0 = clock()
            row["graph_auto"], row["graph_auto_tokens"] = clean_read(keep2)
            phase("ga_read", t0)
            row["graph_auto_n"] = len(keep2)
            # ---- bm25_prf at the same budget
            t0 = clock()
            qt = bm25_terms(qs)
            o1 = bm25_rank(qt, docs)
            o2 = bm25_rank(qt + [w for i in o1[:3] for w in docs[i]], docs)
            row["bm25_prf"], row["bm25_prf_tokens"] = clean_read(o2[:len(keep2)])
            phase("bm25_prf", t0)
            del st
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            # ---- OPRM 8K
            t0 = clock()
            out, dg = oprm(model, tok, pre, body, q, T["oprm_chunk"], ok, mx)
            phase("oprm", t0)
            row["oprm8k"] = ok(out)
            row["oprm_tokens"] = sum(len(pre) + c["span"][1] - c["span"][0] + len(q) for c in dg["chunks"])
            row["oprm_chunks"] = dg["n_chunks"]
            row["t"], row["mem_gb"] = tm, mem
            rows.append(row)
            log(ctx, "cost_row", **row)
            print(f"    [{len(rows)}] {task} #{j} len {row['length']} notes={len(notes)} "
                  + " ".join(f"{k}={v:.1f}s" for k, v in tm.items())
                  + " | peak GB " + " ".join(f"{k}={v:.1f}" for k, v in mem.items()), flush=True)
        if not rows:
            continue
        use = rows[1:] if len(rows) > 1 else rows
        avg = lambda f: sum(f(r) for r in use) / len(use)
        t_avg = {k: avg(lambda r: r["t"][k]) for k in rows[0]["t"]}
        m_max = {k: max(r["mem_gb"][k] for r in use) for k in rows[0]["mem_gb"]}
        once = {"base": t_avg["plain"], "nb_R4": t_avg["write"], "graph_auto": t_avg["write"],
                "bm25_prf": t_avg["write"], "oprm8k": 0.0}
        perq = {"base": t_avg["base_ans"], "nb_R4": t_avg["route"] + t_avg["nb_R4"],
                "nbclean_R4": t_avg["route"] + t_avg["nbclean_R4"],
                "graph_auto": t_avg["route"] + t_avg["ga_select"] + t_avg["ga_read"],
                "bm25_prf": t_avg["bm25_prf"], "oprm8k": t_avg["oprm"]}
        toks = {"book": avg(lambda r: r["length"]), "nb_R4": avg(lambda r: r["nb_R4_tokens"]),
                "nbclean_R4": avg(lambda r: r["nbclean_R4_tokens"]), "graph_auto": avg(lambda r: r["graph_auto_tokens"]),
                "bm25_prf": avg(lambda r: r["bm25_prf_tokens"]), "oprm8k": avg(lambda r: r["oprm_tokens"])}
        store = {k: avg(lambda r: r[k]) for k in ("state_bytes", "note_tokens", "note_text_bytes", "addr_bytes", "n_notes")}
        print(f"[cost] {task} {T['config']} n={len(rows)} (avg over {len(use)}): phase s: "
              + "  ".join(f"{k}:{v:.1f}" for k, v in t_avg.items()), flush=True)
        print("  once per book s: " + "  ".join(f"{k}:{v:.1f}" for k, v in once.items()), flush=True)
        print("  per question s: " + "  ".join(f"{k}:{v:.1f}" for k, v in perq.items()), flush=True)
        print("  tokens per question: " + "  ".join(f"{k}:{v:.0f}" for k, v in toks.items()), flush=True)
        print("  peak GB: " + "  ".join(f"{k}:{v:.1f}" for k, v in m_max.items()), flush=True)
        print("  stored: " + "  ".join(f"{k}:{v:.0f}" for k, v in store.items()), flush=True)
        log(ctx, "cost", task=task, config=T["config"], n=len(rows), n_avg=len(use), phase_s=t_avg, once_s=once,
            per_question_s=perq, tokens=toks, peak_gb=m_max, stored=store, settings=T)


# ---------------------------------------------------------------- RULER multi-item retrieval (Round 14, 2026-11-30)
RU_DEFAULT = {"tasks": ["mv", "mq", "mk"], "length": 131072, "samples": [0, 25], "n_k": 4, "n_v": 4,
              "chunk": 512, "notes_per_chunk": 2, "B": 64, "tail": 32, "layers": [3, 7, 11, 15, 19, 23, 27, 31],
              "R": [4, 8], "graph_cap": 16, "per_person": 3, "df_max": 0.3, "oprm_chunk": 8192, "n_docs": 5,
              "budget_s": 39000, "conds": None, "seed": 14}
RU_ADJ = ("abundant ancient bitter brave calm clever curly damp eager faint fierce gentle glossy hollow humble icy "
          "jolly lavish lively mellow nimble odd plain proud quiet rapid rusty shiny silent sturdy tame vivid "
          "wary witty zesty").split()
RU_NOUN = ("tram falcon lantern meadow copper orchid saddle quartz sparrow kettle compass ribbon anchor beacon "
           "carpet dagger engine fossil goblet helmet island jacket kernel ladder magnet needle oyster pigeon "
           "rocket shovel tunnel violin walnut").split()
RU_INSTR = ("Some special magic numbers are hidden within the following text. Make sure to memorize it. I will quiz "
            "you about the numbers afterwards.\n")


def ruler_sample(tok, hay, task, length, rng, n_k=4, n_v=4):
    """One RULER-style NIAH sample (Hsieh et al. 2024, the multi-item variants NoteBank reports):
      mk  4 keys with one value each, one key asked (niah_multikey_1: distractor needles)
      mv  1 key with 4 values, all asked (niah_multivalue)
      mq  4 keys with one value each, all asked (niah_multiquery)
    Keys are adjective-noun words and values 7-digit numbers as in RULER; the haystack is a PG19 book (RULER uses
    Paul Graham essays; a book is the same kind of natural-text filler). Needles go in at uniformly random depths,
    always right after a sentence end, so the note writer sees them as whole sentences. Returns pre, body, question
    ids, the answers, the needle spans in body and the asked keys."""
    keys = []
    while len(keys) < (1 if task == "mv" else n_k):
        k = f"{rng.choice(RU_ADJ)}-{rng.choice(RU_NOUN)}"
        if k not in keys:
            keys.append(k)
    vals = {k: [str(rng.randint(1000000, 9999999)) for _ in range(n_v if task == "mv" else 1)] for k in keys}
    needles = [(k, v) for k in keys for v in vals[k]]
    rng.shuffle(needles)
    asked = [keys[rng.randrange(len(keys))]] if task == "mk" else list(keys)
    answers = [v for k in asked for v in vals[k]]
    pre = R.prefix(tok) + R.enc(tok, RU_INSTR)
    if len(asked) == 1:
        qtxt = (f"\nWhat are all the special magic numbers for {asked[0]} mentioned in the provided text? The special "
                f"magic numbers for {asked[0]} mentioned in the provided text are") if task == "mv" else \
               (f"\nWhat is the special magic number for {asked[0]} mentioned in the provided text? The special "
                f"magic number for {asked[0]} mentioned in the provided text is")
    else:
        ks = ", ".join(asked[:-1]) + f", and {asked[-1]}"
        qtxt = (f"\nWhat are all the special magic numbers for {ks} mentioned in the provided text? The special "
                f"magic numbers for {ks} mentioned in the provided text are")
    q = R.enc(tok, qtxt)
    nd = [R.enc(tok, f" One of the special magic numbers for {k} is: {v}.") for k, v in needles]
    room = length - len(pre) - len(q) - sum(len(x) for x in nd)
    hay = hay[:max(1, room)]
    ends = [i + 1 for i, t in enumerate(hay) if any(c in tok.decode([t]) for c in ".!?")]
    ends = ends or [len(hay)]
    at = sorted(rng.choice(ends) for _ in nd)
    body, spans, last = [], [], 0
    for a, x in zip(at, nd):
        body += hay[last:a]
        spans.append((len(body), len(body) + len(x)))
        body += x
        last = a
    body += hay[last:]
    return pre, body, q, answers, spans, asked


def ruler_score(out, answers):
    """RULER string_match_all: share of the answers that appear in the output."""
    return sum(a in out for a in answers) / len(answers)


@torch.no_grad()
def stage_ruler(ctx):
    """Round 14 (2026-11-30): RULER multi-item retrieval (mk / mv / mq) at 128K on the same notes as stage_notes.
    This is Round 7 job 3 ("gather"), and the benchmark NoteBank (arXiv 2610.15715) reports, so it is the most
    direct head-to-head. The note writer, addresses and native routing are copied from stage_notes unchanged (the
    paper's stage is left byte-identical).
    Conditions (score = RULER string_match_all, also "all" = every answer found):
      base         the end state answers
      nb_R<r>      NoteBank: top-r routed notes replayed from the end state, then the question
      nbclean_R4   the top-4 notes read from an empty state
      graph_auto   the BABILong method unchanged (capitalised-name links + latest fact per name, cap 16). RULER keys
                   are lower case, so no name links fire; its "the <noun>" rule does fire on the needle template
                   ("One of the special ...", question "the special ..."), keeping the LATEST 6 such notes. With 4-8
                   needles per sample that can drop early needles; report it as the unchanged rule, not tuned
      gather       ours, generic links: the question's rare words (in <= df_max of the notes) are the link words;
                   every note sharing one joins (no fixed R), ranked by the number of link words it shares (ties:
                   latest first, as in latest-fact-wins), plus routed top-4; cap graph_cap; book order; empty state
      bm25         reviewer baseline at the same note budget as gather
      oprm         OPRM 8K chunks (min-entropy chunk answers), as in our BABILong baseline
    Diagnostics: needle coverage by notes, whether each method's read set holds every needle answer."""
    import random
    import re
    model, tok = ctx.model, ctx.tok
    T = {**RU_DEFAULT, **(ctx.ruler or {})}
    C = T["chunk"]
    H, K = next(iter(P_states_shape(model)))
    nh = NoteHook(T["layers"], H, K)
    nl = R.enc(tok, "\n")
    docs = R.pg19(tok, T["length"] + 1, T["n_docs"])
    t_start = time.perf_counter()
    for task in T["tasks"]:
        t0, rows = time.perf_counter(), []
        conds = (["base"] + [f"nb_R{r}" for r in T["R"]] + ["nbclean_R4", "graph_auto", "gather", "bm25", "oprm"])
        if T["conds"]:
            conds = [c for c in conds if c in T["conds"]]
        for j in range(*T["samples"]):
            if time.perf_counter() - t_start > T["budget_s"]:
                print(f"[ruler] time budget reached after {len(rows)} samples", flush=True)
                break
            tp = time.perf_counter()
            rng = random.Random(T["seed"] * 100003 + j * 7 + ["mk", "mv", "mq"].index(task))
            hay = docs[j % len(docs)][len(R.prefix(tok)):]
            pre, body, q, answers, spans, asked = ruler_sample(tok, hay, task, T["length"], rng, T["n_k"], T["n_v"])
            mx = 12 if len(answers) == 1 else 12 * len(answers)
            row = {"task": task, "sample": j, "answers": answers, "asked": asked, "length": len(pre) + len(body) + len(q),
                   "needle_pos": [s / len(body) for s, _ in spans]}
            sid, starts, ends = _sentences(tok, body)
            # ---- write (copied from stage_notes)
            P.post_hook = nh.hook
            nh.mode = None
            _, _, st = R.run_segment(model, pre, {})
            dtok = torch.zeros(len(body))
            Dbuf, Rbuf, notes = {}, {}, []
            for a in range(0, len(body), C):
                b = min(a + C, len(body))
                nh.mode = "write"
                _, _, st = R.run_segment(model, body[a:b], st)
                buf = nh.take()
                D = torch.stack([buf[li][0] for li in nh.layers], 1)
                Rc = torch.stack([buf[li][1] for li in nh.layers], 1)
                dtok[a:b] = D.mean((1, 2))
                for t in range(a, b):
                    Dbuf[t], Rbuf[t] = D[t - a], Rc[t - a]
                for t in [t for t in Dbuf if t < a - T["tail"]]:
                    del Dbuf[t], Rbuf[t]
                if b - a < C:
                    continue
                lo = max(0, a - T["tail"])
                allowed = [(lo, b)]
                for _ in range(T["notes_per_chunk"]):
                    sp = _pick(dtok, allowed, sid, starts, ends, T["B"])
                    if sp is None:
                        break
                    s, e = sp
                    Dn = torch.stack([Dbuf[t] for t in range(s, e)])
                    Rn = torch.stack([Rbuf[t] for t in range(s, e)])
                    idx = Dn.argmax(0)
                    addr = torch.gather(Rn, 0, idx[None, :, :, None].expand(1, -1, -1, Rn.shape[-1]))[0]
                    notes.append({"s": s, "e": e, "addr": F.normalize(addr, dim=-1), "text": tok.decode(body[s:e])})
                    s0, e0 = starts[sid[s]], ends[sid[e - 1]]
                    allowed = [(x, y) for (x, y) in ((lo, min(b, s0)), (max(lo, e0), b)) if y > x]
            nh.mode = None
            P.post_hook = None
            A = torch.stack([n["addr"] for n in notes]) if notes else None
            for n in notes:
                n["caps"], n["things"] = auto_ents(n["text"])
                n["words"] = set(bm25_terms(n["text"]))
            dfc = {}
            for n in notes:
                for w in n["caps"]:
                    dfc[w] = dfc.get(w, 0) + 1
            common = {w for w, c in dfc.items() if c > T["df_max"] * max(1, len(notes))}
            for n in notes:
                n["caps"] -= common

            def route(qids, Rk):
                if A is None:
                    return []
                P.post_hook = nh.hook
                nh.mode = "query"
                R.run_segment(model, qids, st)
                buf = nh.take()
                nh.mode = None
                P.post_hook = None
                u = F.normalize(torch.stack([buf[li] for li in nh.layers], 1), dim=-1)
                sim = torch.einsum("tlhd,nlhd->tnlh", u, A).amax(0)
                votes = torch.bincount(sim.argmax(0).flatten(), minlength=len(notes))
                order = sorted(range(len(notes)), key=lambda i: (-int(votes[i]), i))
                return [i for i in order[:Rk] if votes[i] > 0]

            def has_all(idx):
                txt = " ".join(notes[i]["text"] for i in idx)
                return all(a_ in txt for a_ in answers)

            def clean_read(idx):
                idx = sorted(set(idx), key=lambda i: notes[i]["s"])
                ids = []
                for i in idx:
                    ids += body[notes[i]["s"]:notes[i]["e"]] + nl
                _, _, cs = R.run_segment(model, pre + (ids or R.enc(tok, "Nothing.")), {})
                _, t = qa_ent(model, q, cs, mx)
                return tok.decode(t), has_all(idx)

            def put(c, out, has=None, n=None):
                sc = ruler_score(out, answers)
                row[c], row[f"{c}_all"], row[f"{c}_out"] = sc, int(sc == 1.0), out
                if has is not None:
                    row[f"{c}_has"] = has
                if n is not None:
                    row[f"{c}_n"] = n

            qs = tok.decode(q)
            if "base" in conds:
                _, t = qa_ent(model, q, st, mx)
                put("base", tok.decode(t))
            top = {Rk: route(q, Rk) for Rk in sorted(set(T["R"] + [4]))}
            for Rk in T["R"]:
                if f"nb_R{Rk}" not in conds:
                    continue
                idx = sorted(top[Rk], key=lambda i: notes[i]["s"])
                ids = []
                for i in idx:
                    ids += body[notes[i]["s"]:notes[i]["e"]] + nl
                rs = R.run_segment(model, ids, st)[2] if ids else st
                _, t = qa_ent(model, q, rs, mx)
                put(f"nb_R{Rk}", tok.decode(t), has_all(top[Rk]), len(idx))
            if "nbclean_R4" in conds:
                out, has = clean_read(top[4])
                put("nbclean_R4", out, has, len(top[4]))
            if "graph_auto" in conds:                    # identical rule to stage_notes' graph_auto
                mo = re.search(r"the (\w+)", qs)
                obj = mo.group(1).lower() if mo else ""
                qcaps, qthings = auto_ents(qs)
                qthings = {obj} if obj else qthings
                hit = lambda n: bool(n["things"] & qthings) or bool(n["caps"] & qcaps)
                objn = sorted([i for i, n in enumerate(notes) if hit(n)], key=lambda i: notes[i]["s"])
                agents = set(qcaps)
                for i in set(objn) | set(top[4]):
                    if hit(notes[i]) or not qthings:
                        agents |= notes[i]["caps"]
                keep2 = set(objn[-6:]) | set(top[4])
                for p_ in agents:
                    mine = sorted([i for i, n in enumerate(notes) if p_ in n["caps"]], key=lambda i: notes[i]["s"])
                    keep2 |= set(mine[-T["per_person"]:])
                keep2 = sorted(keep2, key=lambda i: notes[i]["s"])[-T["graph_cap"]:]
                out, has = clean_read(keep2)
                put("graph_auto", out, has, len(keep2))
            dfw = {}
            for n in notes:
                for w in n["words"]:
                    dfw[w] = dfw.get(w, 0) + 1
            link = {w for w in bm25_terms(qs) if 0 < dfw.get(w, 0) <= T["df_max"] * max(1, len(notes))}
            linked = [i for i, n in enumerate(notes) if n["words"] & link]
            linked.sort(key=lambda i: (-len(notes[i]["words"] & link), -notes[i]["s"]))
            keepg = list(dict.fromkeys(linked[:T["graph_cap"]] + list(top[4])))[:T["graph_cap"]]
            row["link_words"], row["n_linked"] = sorted(link)[:20], len(linked)
            if "gather" in conds:
                out, has = clean_read(keepg)
                put("gather", out, has, len(keepg))
            if "bm25" in conds:
                order = bm25_rank(bm25_terms(qs), [bm25_terms(n["text"]) for n in notes])
                out, has = clean_read(order[:max(1, len(keepg))])
                put("bm25", out, has, max(1, len(keepg)))
            if "oprm" in conds:
                out, od = oprm(model, tok, pre, body, q, T["oprm_chunk"], lambda o: ruler_score(o, answers) == 1.0, mx)
                put("oprm", out)
                row["oprm_any_all"], row["oprm_chunks"] = od["any_ok"], od["n_chunks"]
            row["n_notes"] = len(notes)
            row["coverage"] = sum(any(n["s"] < e and n["e"] > s for n in notes) for s, e in spans) / len(spans)
            del st
            torch.cuda.empty_cache()
            row["wall_s"] = time.perf_counter() - tp
            rows.append(row)
            log(ctx, "ruler_row", **row)
            print(f"    [{len(rows)}] {task} #{j} want {answers} ({row['wall_s']:.0f}s) notes={len(notes)} "
                  f"cov={row['coverage']:.2f} linked={len(linked)} " + " ".join(f"{c}={row[c]:.2f}" for c in conds),
                  flush=True)
        if not rows:
            continue
        acc = {c: sum(r[c] for r in rows) / len(rows) for c in conds}
        acc_all = {c: sum(r[f"{c}_all"] for r in rows) / len(rows) for c in conds}
        ref = "gather" if "gather" in conds else conds[-1]
        vs = {c: mcnemar([r[f"{ref}_all"] for r in rows], [r[f"{c}_all"] for r in rows]) for c in conds if c != ref}
        diag = {"notes": sum(r["n_notes"] for r in rows) / len(rows),
                "coverage": sum(r["coverage"] for r in rows) / len(rows),
                **{f"{c}_has": sum(r[f"{c}_has"] for r in rows) / len(rows) for c in conds if f"{c}_has" in rows[0]}}
        print(f"[ruler] {task} {T['length']} n={len(rows)} ({time.perf_counter() - t0:.0f}s) score: "
              + "  ".join(f"{c}:{a:.2f}" for c, a in acc.items()), flush=True)
        print("  all-found: " + "  ".join(f"{c}:{a:.2f}" for c, a in acc_all.items()), flush=True)
        print("  diag: " + "  ".join(f"{k}:{v:.2f}" for k, v in diag.items()), flush=True)
        print(f"  vs {ref} (all-found): " + "; ".join(f"{c} +{w}/-{lo} p={p:.4f}" for c, (w, lo, p) in vs.items()),
              flush=True)
        log(ctx, "ruler", task=task, length=T["length"], acc=acc, acc_all=acc_all, diag=diag, vs=vs, n=len(rows),
            settings=T, wall_s=time.perf_counter() - t0)


def P_states_shape(model):
    """(H, K) of the recurrent state, from the first attention layer's config."""
    cfg = model.config
    K = getattr(cfg, "head_dim", None) or 64
    H = cfg.hidden_size // K
    yield (H, K)


def configs(ctx):
    """The pager configurations under test in ppl / throughput: {"name", "opt": fuse_x options, "q": gate
    threshold key (a quantile, or "w<W>:<q>" from win_calib) or None, "gamma"}; --config takes one or a list
    (default: step 2's token-head gate q0.9, gamma 0.6). throughput uses the first."""
    cs = ctx.config if isinstance(ctx.config, list) else [ctx.config or {}]
    return [{"name": f"cfg{i}", "opt": {"gate": "tokenhead"}, "q": 0.9, "gamma": 0.6, **c} for i, c in enumerate(cs)]


def chosen(ctx, c=None):
    c = c or configs(ctx)[0]
    return c, (None if c["q"] is None else ctx.thresholds[str(c["q"])])


@torch.no_grad()
def nll_prefill(model, ids, end, run, C):
    """Blockwise prefill of ids[:end] (blocks of C block) returning the NLL of ids[1:end]; with `run` the
    pager collects anchors and fuses them into every block (always-on fusion)."""
    pts = list(range(0, end, C["block"])) + [end]
    st, losses = {}, []
    P.post_hook = run.hook if run else None
    try:
        for a, b in zip(pts, pts[1:]):
            if run:
                run.pos_end, run.fire = b, b % C["spacing"] == 0
            h, _, st = R.run_segment(model, ids[a:b], st)
            tgt = torch.tensor(ids[a + 1:b + 1], device=h.device)
            lg = model.lm_head(h[0, :len(tgt)]).float()
            losses.append(F.cross_entropy(lg, tgt.to(lg.device), reduction="none").cpu())
            del h, lg
    finally:
        P.post_hook = None
    return torch.cat(losses)


def pager_run(ctx, C, cfg=None):
    c, theta = chosen(ctx, cfg)
    run = Run(C, LAYERS)
    run.fuse_with, run.gamma, run.theta, run.opt = run.lp, c["gamma"], theta, dict(c["opt"])
    return run, c


@torch.no_grad()
def stage_ppl(ctx):
    """Step 3: PG19 perplexity, base vs the pager fused through the whole prefill (anchors collected and
    fused block by block, gate on)."""
    model, tok, C = ctx.model, ctx.tok, ctx.cfg
    G = C["ppl"]
    bins = G["bins"]
    for j, doc in enumerate(R.pg19(tok, G["len"] + 1, G["n_docs"])):
        t0 = time.perf_counter()
        base = nll_prefill(model, doc, G["len"], None, C)
        tb = time.perf_counter() - t0
        edges = [0] + bins
        for cfg in configs(ctx):
            t1 = time.perf_counter()
            run, c = pager_run(ctx, C, cfg)
            for lp in run.lp.values():
                lp.fused = lp.seen = 0
            pag = nll_prefill(model, doc, G["len"], run, C)
            tpg = time.perf_counter() - t1
            seen = sum(lp.seen for lp in run.lp.values())
            share = sum(lp.fused for lp in run.lp.values()) / seen if seen else 1.0
            by_bin = {f"{a}-{b}": [math.exp(base[a:b].mean().item()), math.exp(pag[a:b].mean().item())]
                      for a, b in zip(edges, edges[1:]) if a < len(base)}
            tot = [math.exp(base.mean().item()), math.exp(pag.mean().item())]
            print(f"[ppl] doc {j} {c['name']} ({G['len']} tokens; base {tb:.0f}s, pager {tpg:.0f}s; fused share {share:.4f}): "
                  f"ppl base {tot[0]:.3f} pager {tot[1]:.3f} ({100 * (tot[1] / tot[0] - 1):+.2f}%) | by position "
                  + "; ".join(f"{k}: {v[0]:.2f}->{v[1]:.2f}" for k, v in by_bin.items()), flush=True)
            log(ctx, "ppl_doc", doc=j, length=G["len"], config=c, ppl=tot, by_bin=by_bin, fused_share=share,
                base_s=tb, pager_s=tpg, n_anchors=run.n_anchors())
            del run
            torch.cuda.empty_cache()


@torch.no_grad()
def stage_throughput(ctx):
    """Step 5: prefill time base / anchors only / anchors + fusion, decode ms per token with and without
    fusion, and anchor memory, at each length."""
    model, tok, C0 = ctx.model, ctx.tok, ctx.cfg
    T = {**C0["throughput"], **(ctx.throughput or {})}
    doc = R.pg19(tok, max(T["lengths"]) + 1, 1)[0]

    def timed(fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        return out, time.perf_counter() - t

    def dec(st, run):
        h, pkv, _ = R.run_segment(model, doc[-16:], st)          # a short "question" continuing from the prefill
        torch.cuda.synchronize()
        t = time.perf_counter()
        R.decode(model, h, pkv, T["decode"])
        torch.cuda.synchronize()
        return 1000 * (time.perf_counter() - t) / T["decode"]

    for sp, L in [(sp, L) for sp in T.get("spacings", [C0["spacing"]]) for L in T["lengths"]]:
        C = {**C0, "spacing": sp, "keep_w": T.get("keep_w", True)}
        ids = doc[:L]
        (st0, _), t_base = timed(lambda: prefill(model, ids, L, None))
        ms_base = dec(st0, None)
        del st0
        run = Run(C, LAYERS)
        (st1, _), t_anch = timed(lambda: prefill(model, ids, L, run))
        mem = sum(sum(x.numel() * x.element_size() for x in lp.S + lp.K) for lp in run.lp.values())
        mem_w = sum(sum(x.numel() * x.element_size() for x in lp.W) for lp in run.lp.values())
        del st1, run
        run, c = pager_run(ctx, C)
        (st2, _), t_fuse = timed(lambda: prefill(model, ids, L, run))
        run.collect = False
        P.post_hook = run.hook
        try:
            ms_fuse = dec(st2, run)
        finally:
            P.post_hook = None
        del st2, run
        torch.cuda.empty_cache()
        row = {"length": L, "spacing": sp, "keep_w": C["keep_w"], "prefill_s": {"base": t_base, "anchors": t_anch, "anchors_fusion": t_fuse},
               "tok_per_s": {"base": L / t_base, "anchors": L / t_anch, "anchors_fusion": L / t_fuse},
               "decode_ms": {"base": ms_base, "fusion": ms_fuse}, "anchor_mb": mem / 2 ** 20,
               "anchor_w_mb": mem_w / 2 ** 20, "config": c,
               "max_mem_gb": [torch.cuda.max_memory_allocated(d) / 2 ** 30 for d in range(torch.cuda.device_count())]}
        print(f"[throughput] L={L} spacing={sp} keep_w={C['keep_w']}: prefill {t_base:.0f}s base, {t_anch:.0f}s anchors ({100 * (t_anch / t_base - 1):+.0f}%), "
              f"{t_fuse:.0f}s anchors+fusion ({100 * (t_fuse / t_base - 1):+.0f}%); decode {ms_base:.0f} -> {ms_fuse:.0f} ms/token; "
              f"anchors {mem / 2 ** 20:.0f} MB (+{mem_w / 2 ** 20:.0f} MB W copies, not needed for the state readout)", flush=True)
        log(ctx, "throughput", **row)


@torch.no_grad()
def stage_win_calib(ctx):
    """Thresholds for the windowed gate: per layer, quantiles of the margin score's sliding max over W tokens
    on needle-free PG19 (gamma 0, nothing changes). The books are PG19 docs 3-4 of those with >= 128K tokens,
    disjoint from the ppl stage's docs 1-2. Adds keys "w<W>:<q>" to ctx.thresholds."""
    model, tok, C = ctx.model, ctx.tok, ctx.cfg
    G = C["win_calib"]
    t0 = time.perf_counter()
    rec = {}
    for doc in R.pg19(tok, G["src_len"] + 1, G["skip"] + G["n_docs"])[G["skip"]:]:
        run = Run(C, LAYERS)
        run.fuse_with, run.gamma, run.opt = run.lp, 0.0, {"calib_W": G["Ws"], "sub": G["subsample"]}
        prefill(model, doc, G["len"], run)
        for li, lp in run.lp.items():
            for W, v in getattr(lp, "win_rec", {}).items():
                rec.setdefault((li, W), []).extend(v)
        del run
    th = {}
    for (li, W), v in rec.items():
        sc = torch.cat(v)
        sc = sc[torch.randperm(sc.numel())[:1_000_000]]
        for q in G["quantiles"]:
            th.setdefault(f"w{W}:{q}", {})[str(li)] = torch.quantile(sc, q).item()
    ctx.thresholds = {**(ctx.thresholds or {}), **th}
    json.dump({"source": "win_calib", "thresholds": th}, open(os.path.join(ctx.args.out, "thresholds_win.json"), "w"))
    print(f"[win_calib] PG19 {G['n_docs']} x {G['len']} ({time.perf_counter() - t0:.0f}s): mean thresholds "
          + ", ".join(f"{k}: {sum(v.values()) / len(v):.3f}" for k, v in th.items()), flush=True)
    log(ctx, "win_calibration", thresholds=th, Ws=G["Ws"], quantiles=G["quantiles"])



# Round 8b (2026-11-23): MemoryAgentBench FactConsolidation (Conflict_Resolution split, ai-hyz/MemoryAgentBench),
# NoteBank's own multi-hop benchmark. Numbered facts; a newer fact (larger serial number) overrides an older one.
MAB_INSTR = ("Pretend you are a knowledge management system. Each fact in the knowledge pool is provided with a serial "
             "number at the beginning, and the newer fact has larger serial number. You need to solve the conflicts of "
             "facts in the knowledge pool by finding the newest fact with larger serial number. You should give a very "
             "concise answer without saying other words for the question only from the knowledge pool you have "
             "memorized rather than the real facts in real world.\n\n<knowledge pool>\n")

M_DEFAULT = {"source_has": ["mh", "32k"], "rows": None, "questions": [0, 100], "max_tokens": 34000, "chunk": 512,
             "notes_per_chunk": 2, "B": 64, "tail": 32, "layers": [3, 7, 11, 15, 19, 23, 27, 31], "max_new": 10,
             "graph_cap": 32, "per_person": 2, "df_max": 0.3, "oprm_chunk": 8192, "budget_s": 30000, "graph_depth": 3,
             "all_sentences": True,
             "conds": ["base", "nb_R4", "nbclean_R4", "graph_auto", "bm25", "bm25_prf", "oprm8k"]}


def mab_norm(s):
    import re
    import string
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def mab_ok(out, answers):
    """MemoryAgentBench metric: substring exact match after normalisation, max over the gold answers."""
    o = mab_norm(out)
    flat = []
    for a in (answers if isinstance(answers, (list, tuple)) else [answers]):
        flat += list(a) if isinstance(a, (list, tuple)) else [a]
    return int(any(mab_norm(str(a)) and mab_norm(str(a)) in o for a in flat))


@torch.no_grad()
def stage_mab(ctx):
    """Notes / graph / BM25 / OPRM on MemoryAgentBench FactConsolidation. Per row (one long fact list, many
    questions): the list is read once in 512-token chunks with NoteBank-style notes (as in stage_notes); the end
    state and the OPRM chunk states are kept; then every question is answered by each condition.
      base         the end state answers
      nb_R4        NoteBank: top-4 notes by native-query routing replayed after the end state
      nbclean_R4   the same notes read from an empty state
      graph_auto   ours: notes linked by auto-found capitalised entities (no word list, no object word); start at
                   the notes naming the question's entities + top-4; add the notes of the entities found there;
                   latest per_person notes per entity (newer serial = later = wins); book order; empty state
      bm25 / bm25_prf  keyword baselines at graph_auto's note budget
      oprm8k       OPRM: every 8K chunk of the list read alone (pre + chunk), lowest-entropy answer"""
    import re
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**M_DEFAULT, **(ctx.mab or {})}
    conds, C, mx = T["conds"], T["chunk"], T["max_new"]
    H, K = next(iter(P_states_shape(model)))
    nh = NoteHook(T["layers"], H, K)
    nl = R.enc(tok, "\n")
    data = load_dataset("ai-hyz/MemoryAgentBench", split="Conflict_Resolution", revision="main")
    srcs = []
    for i, r0 in enumerate(data):
        md = r0.get("metadata") or {}
        srcs.append(str(md.get("source", "")) if isinstance(md, dict) else "")
        print(f"[mab] row {i}: source={srcs[-1]!r} context chars={len(r0['context'])} questions={len(r0['questions'])}",
              flush=True)
    rows_idx = T["rows"] if T["rows"] is not None else [i for i, s in enumerate(srcs)
                                                         if all(h in s.lower() for h in T["source_has"])]
    print(f"[mab] using rows {rows_idx}", flush=True)
    t_start, allq = time.perf_counter(), []
    for ri in rows_idx:
        r0 = data[ri]
        pre = R.prefix(tok) + R.enc(tok, "User: " + MAB_INSTR)       # RWKV G1 chat turn (v3, 2026-11-23)
        body = R.enc(tok, r0["context"].strip())
        trunc = len(body) > T["max_tokens"]
        body = body[:T["max_tokens"]]
        print(f"[mab] row {ri} ({srcs[ri]}): {len(body)} tokens{' (truncated)' if trunc else ''}", flush=True)
        sid, starts, ends = _sentences(tok, body)
        # ---- write: as in stage_notes
        P.post_hook = nh.hook
        nh.mode = None
        _, _, st = R.run_segment(model, pre, {})
        dtok = torch.zeros(len(body))
        nxt_s = 0
        Dbuf, Rbuf, notes = {}, {}, []
        for a in range(0, len(body), C):
            b = min(a + C, len(body))
            nh.mode = "write"
            _, _, st = R.run_segment(model, body[a:b], st)
            buf = nh.take()
            D = torch.stack([buf[li][0] for li in nh.layers], 1)
            Rc = torch.stack([buf[li][1] for li in nh.layers], 1)
            dtok[a:b] = D.mean((1, 2))
            for t in range(a, b):
                Dbuf[t], Rbuf[t] = D[t - a], Rc[t - a]
            for t in [t for t in Dbuf if t < a - T["tail"]]:
                del Dbuf[t], Rbuf[t]
            if T["all_sentences"]:                       # every finished sentence becomes a note (text is cheap)
                while nxt_s < len(starts) and (ends[nxt_s] <= b or b == len(body)):
                    s, e = starts[nxt_s], ends[nxt_s]
                    nxt_s += 1
                    tt = [t for t in range(s, e) if t in Dbuf]
                    if not tt:
                        continue
                    Dn = torch.stack([Dbuf[t] for t in tt])
                    Rn = torch.stack([Rbuf[t] for t in tt])
                    idx = Dn.argmax(0)
                    addr = torch.gather(Rn, 0, idx[None, :, :, None].expand(1, -1, -1, Rn.shape[-1]))[0]
                    notes.append({"s": s, "e": e, "addr": F.normalize(addr, dim=-1), "text": tok.decode(body[s:e])})
                continue
            if b - a < C:
                continue
            lo = max(0, a - T["tail"])
            allowed = [(lo, b)]
            for _ in range(T["notes_per_chunk"]):
                sp = _pick(dtok, allowed, sid, starts, ends, T["B"])
                if sp is None:
                    break
                s, e = sp
                Dn = torch.stack([Dbuf[t] for t in range(s, e)])
                Rn = torch.stack([Rbuf[t] for t in range(s, e)])
                idx = Dn.argmax(0)
                addr = torch.gather(Rn, 0, idx[None, :, :, None].expand(1, -1, -1, Rn.shape[-1]))[0]
                notes.append({"s": s, "e": e, "addr": F.normalize(addr, dim=-1), "text": tok.decode(body[s:e])})
                s0, e0 = starts[sid[s]], ends[sid[e - 1]]
                allowed = [(x, y) for (x, y) in ((lo, min(b, s0)), (max(lo, e0), b)) if y > x]
        nh.mode = None
        P.post_hook = None
        A = torch.stack([n["addr"] for n in notes]) if notes else None
        for n in notes:
            n["caps"], _ = auto_ents(n["text"])
        dfc = {}
        for n in notes:
            for w in n["caps"]:
                dfc[w] = dfc.get(w, 0) + 1
        common = {w for w, c in dfc.items() if c > T["df_max"] * max(1, len(notes))}
        for n in notes:
            n["caps"] -= common
        docs = [bm25_terms(n["text"]) for n in notes]
        # ---- OPRM chunk states, once per row
        ostates = []
        if "oprm8k" in conds:
            for a in range(0, len(body), T["oprm_chunk"]):
                _, _, cs = R.run_segment(model, pre + body[a:a + T["oprm_chunk"]], {})
                ostates.append(cs)

        def route(qids, Rk):
            if A is None:
                return []
            P.post_hook = nh.hook
            nh.mode = "query"
            R.run_segment(model, qids, st)
            buf = nh.take()
            nh.mode = None
            P.post_hook = None
            u = F.normalize(torch.stack([buf[li] for li in nh.layers], 1), dim=-1)
            sim = torch.einsum("tlhd,nlhd->tnlh", u, A).amax(0)
            votes = torch.bincount(sim.argmax(0).flatten(), minlength=len(notes))
            order = sorted(range(len(notes)), key=lambda i: (-int(votes[i]), i))
            return [i for i in order[:Rk] if votes[i] > 0]

        def clean_read(idx, q, answers):
            idx = sorted(set(idx), key=lambda i: notes[i]["s"])
            ids = []
            for i in idx:
                ids += body[notes[i]["s"]:notes[i]["e"]] + nl
            _, _, cs = R.run_segment(model, pre + (ids or R.enc(tok, "Nothing.")), {})
            _, t = qa_ent(model, q, cs, mx)
            return tok.decode(t), any(mab_ok(notes[i]["text"], answers) for i in idx)

        qs_all = list(r0["questions"])
        an_all = list(r0["answers"])
        for qi in range(*T["questions"]):
            if qi >= len(qs_all):
                break
            if time.perf_counter() - t_start > T["budget_s"]:
                print(f"[mab] time budget reached after {len(allq)} questions", flush=True)
                break
            tq = time.perf_counter()
            qtext, answers = str(qs_all[qi]).strip(), an_all[qi]
            q = R.enc(tok, f"\n</knowledge pool>\n\nQuestion: Based on the provided Knowledge Pool, {qtext}\n\n"
                           f"Assistant: <think>\n</think>\nThe answer is")   # G1 format, thinking switched off
            ok = lambda out: mab_ok(out, answers)
            row = {"row": ri, "source": srcs[ri], "q": qi, "question": qtext, "answers": answers,
                   "n_notes": len(notes), "any_note_has": any(mab_ok(n["text"], answers) for n in notes)}
            if "base" in conds:
                _, t = qa_ent(model, q, st, mx)
                out = tok.decode(t)
                row["base"], row["base_out"] = ok(out), out
            top4 = route(q, 4)
            if "nb_R4" in conds:
                ids = []
                for i in sorted(top4, key=lambda i: notes[i]["s"]):
                    ids += body[notes[i]["s"]:notes[i]["e"]] + nl
                if ids:
                    _, _, rs = R.run_segment(model, ids, st)
                    _, t = qa_ent(model, q, rs, mx)
                else:
                    _, t = qa_ent(model, q, st, mx)
                out = tok.decode(t)
                row["nb_R4"], row["nb_R4_out"] = ok(out), out
            if "nbclean_R4" in conds:
                out, has = clean_read(top4, q, answers)
                row["nbclean_R4"], row["nbclean_R4_out"], row["nbclean_R4_has"] = ok(out), out, has
            # graph (2026-11-23 v2): level 0 = the latest notes of the question's entities (+ NoteBank top-4);
            # level d = the latest notes of entities first seen at level d-1; the budget is filled by level
            # (closest to the question first, newest first within a level), then read in book order
            qcaps, _ = auto_ents(qtext)
            level = {i: 0 for i in top4}
            frontier, done = set(qcaps), set()
            for d in range(T["graph_depth"] + 1):
                new = set()
                for p_ in frontier - done:
                    mine = sorted([i for i, n in enumerate(notes) if p_ in n["caps"]], key=lambda i: notes[i]["s"])
                    for i in mine[-T["per_person"]:]:
                        if i not in level:
                            level[i] = d
                            new |= notes[i]["caps"]
                done |= frontier
                frontier = new - done
                if not frontier:
                    break
            agents = done | frontier
            keep = sorted(level, key=lambda i: (level[i], -notes[i]["s"]))[:T["graph_cap"]]
            keep = sorted(keep, key=lambda i: notes[i]["s"])
            Kb = max(1, len(keep))
            if "graph_auto" in conds:
                out, has = clean_read(keep, q, answers)
                row["graph_auto"], row["graph_auto_out"], row["graph_auto_has"] = ok(out), out, has
                row["graph_auto_n"], row["auto_agents"] = len(keep), sorted(agents)[:30]
            if "bm25" in conds or "bm25_prf" in conds:
                qt = bm25_terms(qtext)
                order = bm25_rank(qt, docs)
                if "bm25" in conds:
                    out, has = clean_read(order[:Kb], q, answers)
                    row["bm25"], row["bm25_out"], row["bm25_has"] = ok(out), out, has
                if "bm25_prf" in conds:
                    order2 = bm25_rank(qt + [w for i in order[:3] for w in docs[i]], docs)
                    out, has = clean_read(order2[:Kb], q, answers)
                    row["bm25_prf"], row["bm25_prf_out"], row["bm25_prf_has"] = ok(out), out, has
            if "oprm8k" in conds:
                cand = []
                for cs in ostates:
                    e, t = qa_ent(model, q, cs, mx)
                    cand.append((e, tok.decode(t)))
                best = min(range(len(cand)), key=lambda k: cand[k][0])
                row["oprm8k"], row["oprm8k_out"] = ok(cand[best][1]), cand[best][1]
                row["oprm8k_any"] = any(ok(c[1]) for c in cand)
            row["K_budget"], row["wall_s"] = Kb, time.perf_counter() - tq
            allq.append(row)
            log(ctx, "mab_row", **row)
            print(f"    [{len(allq)}] row {ri} q{qi} want {answers!r:.60} ({row['wall_s']:.1f}s) "
                  + " ".join(f"{c}={row[c]}" for c in conds if c in row), flush=True)
        del st, ostates
        torch.cuda.empty_cache()
    if not allq:
        return
    acc = {c: sum(r[c] for r in allq) / len(allq) for c in conds}
    vs_base = ({c: mcnemar([r[c] for r in allq], [r["base"] for r in allq]) for c in conds if c != "base"}
               if "base" in conds else {})
    vs_g = ({c: mcnemar([r["graph_auto"] for r in allq], [r[c] for r in allq]) for c in conds if c != "graph_auto"}
            if "graph_auto" in conds else {})
    diag = {"notes": sum(r["n_notes"] for r in allq) / len(allq),
            "any_note_has": sum(r["any_note_has"] for r in allq) / len(allq),
            **{f"{c}_has": sum(r[f"{c}_has"] for r in allq) / len(allq)
               for c in ["nbclean_R4", "graph_auto", "bm25", "bm25_prf"] if f"{c}_has" in allq[0]},
            **({"oprm8k_any": sum(r["oprm8k_any"] for r in allq) / len(allq)} if "oprm8k" in conds else {})}
    print(f"[mab] {T['source_has']} n={len(allq)} ({time.perf_counter() - t_start:.0f}s): "
          + "  ".join(f"{c}:{a:.3f}" for c, a in acc.items()), flush=True)
    print("  diag: " + "  ".join(f"{k}:{v:.3f}" for k, v in diag.items()), flush=True)
    print("  vs base: " + "; ".join(f"{c} +{w}/-{lo} p={p:.4f}" for c, (w, lo, p) in vs_base.items()), flush=True)
    print("  vs graph_auto (graph wins/loses): " + "; ".join(f"{c} +{w}/-{lo} p={p:.4f}"
                                                            for c, (w, lo, p) in vs_g.items()), flush=True)
    log(ctx, "mab", acc=acc, diag=diag, vs_base=vs_base, vs_graph=vs_g, n=len(allq), settings=T,
        wall_s=time.perf_counter() - t_start)


OS_DEFAULT = {"config": "128k", "tasks": ["qa3"], "samples": [0, 20], "chunks": [2048, 4096, 8192, 16384, 32768],
              "max_new": 5, "budget_s": 39000}


@torch.no_grad()
def stage_oprmsweep(ctx):
    """Round 21 (2026-12-07, Codex review M4): OPRM chunk-size sweep on BABILong. For every sample and every chunk
    size, exactly the OPRM path of stage_teamup (fuse [], rewind off): each chunk read alone from an empty state
    (pre + chunk), the question answered from that state with qa_ent, the lowest-entropy answer kept. No full-length
    read and no pager, so one sample costs one chunked pass per chunk size. Logs per size: oprm<k>k, _out, _any
    (some chunk right), _n (chunks)."""
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**OS_DEFAULT, **(getattr(ctx, "oprmsweep", None) or {})}
    mx = T["max_new"]
    names = [f"oprm{c // 1024}k" for c in T["chunks"]]
    t_start = time.perf_counter()
    for task in T["tasks"]:
        data = load_dataset(T.get("dataset", "RMT-team/babilong"), T["config"], split=task)
        t0, rows = time.perf_counter(), []
        for j in range(*T["samples"]):
            if time.perf_counter() - t_start > T["budget_s"]:
                print(f"[oprmsweep] time budget reached after {len(rows)} samples", flush=True)
                break
            tp = time.perf_counter()
            r0 = data[j]
            pre, body, q = babi_prompt(tok, r0)
            ok = lambda out: babi_ok(out, r0["target"])
            row = {"task": task, "sample": j, "target": r0["target"], "question": r0["question"],
                   "length": len(pre) + len(body) + len(q)}
            for ch, n in zip(T["chunks"], names):
                tc = time.perf_counter()
                cuts = list(range(0, len(body), ch))[1:] + [len(body)]
                cand = []
                for a, b in zip([0] + cuts[:-1], cuts):
                    cst, _ = prefill(model, pre + body[a:b], len(pre) + b - a, None)
                    e, t = qa_ent(model, q, cst, mx)
                    cand.append((e, tok.decode(t)))
                    del cst
                best = min(range(len(cand)), key=lambda k: cand[k][0])
                row[n], row[n + "_out"] = ok(cand[best][1]), cand[best][1]
                row[n + "_any"], row[n + "_n"], row[n + "_chosen"] = any(ok(c[1]) for c in cand), len(cand), best
                row[n + "_s"] = time.perf_counter() - tc
                torch.cuda.empty_cache()
            row["wall_s"] = time.perf_counter() - tp
            rows.append(row)
            log(ctx, "oprmsweep_row", **row)
            print(f"    [{len(rows)}] {task} #{j} want {r0['target']!r} ({row['wall_s']:.0f}s): "
                  + " ".join(f"{n}={row[n]}" for n in names), flush=True)
        if not rows:
            continue
        acc = {n: sum(r[n] for r in rows) / len(rows) for n in names}
        anyok = {n: sum(r[n + "_any"] for r in rows) / len(rows) for n in names}
        print(f"[oprmsweep] {task} {T['config']} n={len(rows)} ({time.perf_counter() - t0:.0f}s): "
              + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()), flush=True)
        print("  any chunk right: " + "  ".join(f"{n}:{a:.2f}" for n, a in anyok.items()), flush=True)
        print("  sec per sample: " + "  ".join(f"{n}:{sum(r[n + '_s'] for r in rows) / len(rows):.0f}" for n in names), flush=True)
        log(ctx, "oprmsweep", task=task, config=T["config"], acc=acc, any_ok=anyok, n=len(rows), settings=T,
            wall_s=time.perf_counter() - t0)


# ---------------------------------------------------------------- MuSiQue at 128K (Round 23, 2026-12-09)
# Revised the same day after Codex design review r6 (docs/review/review_r6_design.md, D1-D7), before pre-registration.
MH_INSTR = ("I will give you context with paragraphs from Wikipedia and a question. You need to answer the question "
            "based only on the information from the paragraphs. Answer with a short phrase. Write only the answer, on "
            "one line.\n\n<context>\n")                # last sentence added after smoke 2 (answer wrappers)
MH_REV = "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"     # dgslibisey/MuSiQue, pinned (D4)
MH_SENT = ("sg16", "sgfill", "sb_m16", "sb_fill")
MH_DEFAULT = {"dataset": "dgslibisey/MuSiQue", "revision": MH_REV, "split": "validation", "pad_split": "train",
              "samples": [0, 3], "skip": [], "length": 131072, "perm_seed": 23, "lower": False, "max_new": 24,
              "graph_cap": 16, "per_person": 3, "df_max": 0.3, "sg_budget": 800, "oprm_chunks": [2048, 8192],
              "budget_s": 39000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "lcs", "diag", "gold", "gold_m1",
                                           "qonly", "oprm"]}


def mh_norm(s):
    """SQuAD-style answer normalisation: lower case, no punctuation, no articles, single spaces."""
    import string
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))


def mh_ok(out, answers):
    """Legacy containment (secondary): the normalised answer or an alias occurs as whole words in out."""
    o = f" {mh_norm(out)} "
    return int(any(mh_norm(a) and f" {mh_norm(a)} " in o for a in answers))


MH_TURN = ("<think>", "Assistant:", "User:", "Question:")


def mh_is_content(ln):
    """A line that can be an answer: not empty and not only tags such as <answer>, </context>, <|Context1|>."""
    import re
    t = ln.strip()
    return bool(t) and not re.fullmatch(r"(?:<[^<>]*>\s*)+", t)


def mh_extract(out):
    """The answer text of a generated output (revised after smoke 2, which showed blank lines, <answer> wrappers,
    tag-only lines and chat turns): the text inside <answer>...</answer> if the output opens one, else the first
    content line. A first content line that starts a chat turn or reasoning (MH_TURN) means no answer ("")."""
    import re
    m = re.search(r"<answer>\s*(.*?)\s*(?:</answer>|\n|$)", out, re.S)
    if m and mh_is_content(m.group(1)):
        t = m.group(1).strip()
    else:
        t = next((ln.strip() for ln in out.split("\n") if mh_is_content(ln)), "")
    t = re.sub(r"</?answer>", "", t).strip()
    return "" if t.startswith(MH_TURN) else t


def mh_score(tok, toks, answers):
    """D2. em (PRIMARY): the normalised extracted answer (mh_extract) equals the normalised answer or an alias. f1: best
    token F1 of the extracted answer. cont10: legacy containment in the first 10 generated tokens."""
    out = tok.decode(toks)
    line = mh_norm(mh_extract(out))
    golds = [mh_norm(a) for a in answers if mh_norm(a)]
    f1 = 0.0
    for g_ in golds:
        p_, r_ = line.split(), g_.split()
        common = sum(min(p_.count(w), r_.count(w)) for w in set(p_))
        if common:
            pr, rc = common / len(p_), common / len(r_)
            f1 = max(f1, 2 * pr * rc / (pr + rc))
    return {"em": int(bool(line) and line in golds), "f1": round(f1, 4),
            "cont10": mh_ok(tok.decode(toks[:10]), answers)}, out


def mh_done(s):
    """Stopping rule for every arm: an answer line is complete (a content line followed by a newline, or a closing
    </answer>), or the output turned into reasoning / a chat turn (no answer will follow within max_new)."""
    if "</answer>" in s or any(k in s for k in MH_TURN):
        return True
    lines = s.split("\n")
    return len(lines) > 1 and any(mh_is_content(ln) and ln.strip() != "<answer>" for ln in lines[:-1])


def mh_answer(model, tok, q, st, max_new):
    """qa_ent's answer path (question from state st, greedy) with one stopping rule for every arm (mh_done, fixed
    after smoke 2, where a leading newline kept the old rule from firing). Returns (entropy of first token, tokens)."""
    h, pkv, _ = R.run_segment(model, q, st)
    lp_ = torch.log_softmax(model.lm_head(h[:, -1]).float(), -1)
    ent, toks = float(-(lp_.exp() * lp_).sum()), []
    for _ in range(max_new):
        nxt = model.lm_head(h[:, -1:]).argmax(-1)
        toks.append(int(nxt))
        if mh_done(tok.decode(toks)):
            break
        out = model.model(input_ids=nxt.to("cuda:0"), past_key_values=pkv, use_cache=True)
        h, pkv = out.last_hidden_state, out.past_key_values
    return ent, toks


def mh_split(data, seed=23):
    """Answerable question indices in a fixed random order: positions 0-19 dev (OPRM chunk size only), 20+ test."""
    idx = [i for i in range(len(data)) if data[i].get("answerable", True)]
    random.Random(seed).shuffle(idx)
    return idx


def mh_pool(data):
    """Padding pool (D4: built from the TRAIN split, disjoint from the evaluated dev split): every distinct
    (title, text) paragraph, in order of first appearance."""
    seen, pool = set(), []
    for r in data:
        for p in r["paragraphs"]:
            k = (p["title"], p["paragraph_text"])
            if k not in seen:
                seen.add(k)
                pool.append(k)
    return pool


def mh_manifest(tok, row, pool, length, seed):
    """One ordered paragraph list per question, used for BOTH renderings (D3). The question's own 20 paragraphs
    (gold + MuSiQue's hard distractors) plus padding drawn at random (fixed seed) from the pool, never a paragraph
    whose title is among the question's own titles; no answer-based filter (D4: hits are counted, not removed).
    A paragraph is added only if the ORIGINAL rendering still fits `length` tokens (the primary comparisons run on
    it); the lower-cased rendering of the same list is about 5% longer, and its length is logged. Then all
    paragraphs are shuffled with the same seed. Entries: (title, text, gold, src, idx)."""
    rng = random.Random(23000 + seed)
    own_t = {p["title"] for p in row["paragraphs"]}
    pre = R.prefix(tok) + R.enc(tok, MH_INSTR)
    qx = row["question"].strip()
    room = length - len(pre) - len(R.enc(tok, f"\n</context>\n\nQuestion: {qx}\nAnswer:"))
    n = lambda t, x: len(R.enc(tok, f"{t}: {x}\n\n"))
    man = [(p["title"], p["paragraph_text"], bool(p["is_supporting"]), "own", p["idx"]) for p in row["paragraphs"]]
    uo = sum(n(e[0], e[1]) for e in man)
    for k in rng.sample(range(len(pool)), len(pool)):
        if room - uo < 200:
            break
        t, x = pool[k]
        if t in own_t:
            continue
        a = n(t, x)
        if uo + a > room:
            continue
        man.append((t, x, False, "pad", -1))
        uo += a
    rng.shuffle(man)
    return man


def mh_render(tok, row, man, lower):
    """The manifest as prompt ids. Each paragraph "Title: text" + blank line is tokenized on its own, so its token
    span in the body is exact. Returns pre, body, q, para (dicts: title, gold, src, idx, s, e)."""
    f = (lambda t: t.lower()) if lower else (lambda t: t)
    pre = R.prefix(tok) + R.enc(tok, MH_INSTR)
    q = R.enc(tok, f"\n</context>\n\nQuestion: {f(row['question'].strip())}\nAnswer:")
    body, para = [], []
    for t, x, g_, src, idx in man:
        ids = R.enc(tok, f(f"{t}: {x}") + "\n\n")
        para.append({"title": t, "gold": g_, "src": src, "idx": idx, "s": len(body), "e": len(body) + len(ids)})
        body += ids
    return pre, body, q, para


def mh_book(tok, row, pool, length, seed, lower=False):
    """Convenience: manifest + rendering. Returns pre, body, q, answers, para."""
    pre, body, q, para = mh_render(tok, row, mh_manifest(tok, row, pool, length, seed), lower)
    return pre, body, q, [row["answer"]] + list(row.get("answer_aliases") or []), para


@torch.no_grad()
def stage_mhqa(ctx):
    """Round 23 (2026-12-09, Codex round 5's top request; revised after design review r6): replication on
    MuSiQue-Ans (dev split, answerable, pinned revision) padded to 128K with train-split paragraphs. Reading arms
    unchanged from BABILong: sentence selectors (sent_select, frozen since Round 17d; obj = the word after "the" in the
    question, exactly as in stage_mfgold), the empty-state span read, OPRM as in stage_oprmsweep. New: the book
    (mh_manifest / mh_render), the prompt (MH_INSTR), one answer rule for all arms (mh_answer: up to 24 tokens, stop
    at the first line) and the scorer (mh_score: em primary, f1 and cont10 secondary).
    Arms (original text): sg16 sgfill sb_m16 sb_fill; lcs = the same selectors run on lower-cased sentence text and
    question, reading the ORIGINAL spans (case cue removed from selection only); diag = sg16_noobj (obj "") and
    sg16_noexp (no name expansion); gold (supporting paragraphs; a reference, not a ceiling); gold_m1 (gold without the
    first-hop paragraph); qonly; OPRM at each size in oprm_chunks (with _any = some chunk right and _allsup = some chunk
    holds every supporting paragraph). lower=True renders the same manifest lower-cased (book, question, reader);
    lower="both" runs the original pass, then the lower-cased pass with lower_conds. allsup_<arm> = the selection
    touches every supporting paragraph (any overlap; not proof that the facts were read)."""
    import hashlib
    import re
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**MH_DEFAULT, **(getattr(ctx, "mhqa", None) or {})}
    if T["lower"] == "both":
        for lw, cs in ((False, T["conds"]), (True, T.get("lower_conds") or T["conds"])):
            ctx.mhqa = {**T, "lower": lw, "conds": cs}
            stage_mhqa(ctx)
        return
    conds, mx = T["conds"], T["max_new"]
    data = load_dataset(T["dataset"], revision=T["revision"], split=T["split"])
    pool = mh_pool(load_dataset(T["dataset"], revision=T["revision"], split=T["pad_split"]))
    order = mh_split(data, T["perm_seed"])
    print(f"[mhqa] {len(data)} questions ({len(order)} answerable), padding pool {len(pool)} paragraphs from "
          f"{T['pad_split']}", flush=True)
    nl = R.enc(tok, "\n")
    task = "mhqa_lc" if T["lower"] else "mhqa"
    onames = [f"oprm{c // 1024}k" for c in T["oprm_chunks"]] if "oprm" in conds else []
    arms = ([c for c in MH_SENT if c in conds] + ([c + "_lcs" for c in MH_SENT] if "lcs" in conds else [])
            + (["sg16_noobj", "sg16_noexp"] if "diag" in conds else [])
            + [c for c in ("gold", "gold_m1", "qonly") if c in conds] + onames)
    t_start, rows = time.perf_counter(), []
    for pos in range(*T["samples"]):
        if pos in T["skip"]:
            continue
        if time.perf_counter() - t_start > T["budget_s"]:
            print(f"[mhqa] time budget reached after {len(rows)} samples", flush=True)
            break
        tp, j = time.perf_counter(), order[pos]
        r0 = data[j]
        answers = [r0["answer"]] + list(r0.get("answer_aliases") or [])
        man = mh_manifest(tok, r0, pool, T["length"], j)
        pre, body, q, para = mh_render(tok, r0, man, T["lower"])
        qs = (r0["question"].lower() if T["lower"] else r0["question"]).strip()
        mo = re.search(r"the (\w+)", qs)
        obj = mo.group(1).lower() if mo else ""
        gsp = [(p["s"], p["e"]) for p in para if p["gold"]]
        hop1 = r0["question_decomposition"][0]["paragraph_support_idx"]
        na = [mh_norm(a) for a in answers if mh_norm(a)]
        hits = lambda src: sum(any(f" {a} " in f" {mh_norm(p['title'] + ' ' + x)} " for a in na)
                               for p, (_, x, g_, s_, _i) in zip(para, man) if s_ == src and not g_)
        row = {"task": task, "sample": pos, "index": j, "id": r0["id"], "hops": len(r0["question_decomposition"]),
               "target": r0["answer"], "answers": answers, "question": qs, "length": len(pre) + len(body) + len(q),
               "n_paras": len(para), "gold_pos": [round(s / len(body), 3) for s, _ in gsp],
               "book_sha": hashlib.sha1(json.dumps([[m[0], m[1]] for m in man]).encode()).hexdigest()[:16],
               "ans_hits_native": hits("own"), "ans_hits_pad": hits("pad"), "settings_max_new": mx}

        def read(spans, name):
            ids = []
            for s_, e_ in sorted(spans):
                ids += body[s_:e_] + nl
            _, _, cs = R.run_segment(model, pre + (ids or R.enc(tok, "Nothing.")), {})
            _, t = mh_answer(model, tok, q, cs, mx)
            sc, out = mh_score(tok, t, answers)
            row[name], row[name + "_f1"], row[name + "_cont10"], row[name + "_out"] = sc["em"], sc["f1"], sc["cont10"], out

        rtok = lambda spans: sum(e_ - s_ for s_, e_ in spans) + len(nl) * len(spans)
        sel = {}
        if any(c_ in conds for c_ in MH_SENT + ("lcs", "diag")):
            sid, starts, ends = _sentences(tok, body)
            t_ss = time.perf_counter()
            ss = sent_select(tok, body, starts, ends, qs, obj, T["per_person"], T["graph_cap"], T["sg_budget"],
                             T["df_max"], len(nl), extra="diag" in conds)
            row["sent_select_s"], row["n_sent"] = time.perf_counter() - t_ss, len(ends)
            if "lcs" in conds:
                ql = qs.lower()
                ml = re.search(r"the (\w+)", ql)
                ls = sent_select(tok, body, starts, ends, ql, ml.group(1) if ml else "", T["per_person"],
                                 T["graph_cap"], T["sg_budget"], T["df_max"], len(nl), lower=True)
                ss.update({c_ + "_lcs": v for c_, v in ls.items()})
            for c_ in arms:
                if c_ in ss:
                    sel[c_] = ss[c_]
                    read(ss[c_], c_)
                    row[c_ + "_has"] = mh_ok(" ".join(tok.decode(body[s_:e_]) for s_, e_ in ss[c_]), answers)
                    row["allsup_" + c_] = all(any(s_ < ge and e_ > gs for s_, e_ in ss[c_]) for gs, ge in gsp)
        if "gold" in conds:
            read(gsp, "gold")
            row["gold_tokens"] = rtok(gsp)
        if "gold_m1" in conds:
            read([(p["s"], p["e"]) for p in para if p["gold"] and p["idx"] != hop1], "gold_m1")
        if "qonly" in conds:
            read([], "qonly")
        for ch, n in zip(T["oprm_chunks"], onames):
            tc = time.perf_counter()
            cuts = list(range(0, len(body), ch))[1:] + [len(body)]
            cand = []
            for a, b in zip([0] + cuts[:-1], cuts):
                cst, _ = prefill(model, pre + body[a:b], len(pre) + b - a, None)
                e, t = mh_answer(model, tok, q, cst, mx)
                cand.append((e, t, all(a <= gs and ge <= b for gs, ge in gsp)))
                del cst
            best = min(range(len(cand)), key=lambda k: cand[k][0])
            sc, out = mh_score(tok, cand[best][1], answers)
            row[n], row[n + "_f1"], row[n + "_cont10"], row[n + "_out"] = sc["em"], sc["f1"], sc["cont10"], out
            row[n + "_any"] = any(mh_score(tok, c[1], answers)[0]["em"] for c in cand)
            row[n + "_allsup"], row[n + "_n"], row[n + "_chosen"] = any(c[2] for c in cand), len(cand), best
            row[n + "_s"] = time.perf_counter() - tc
            torch.cuda.empty_cache()
        row["sel"], row["sel_tokens"] = sel, {c_: rtok(v) for c_, v in sel.items()}
        torch.cuda.empty_cache()
        row["wall_s"] = time.perf_counter() - tp
        rows.append(row)
        log(ctx, "mhqa_row", **row)
        print(f"    [{len(rows)}] {task} #{pos} ({row['hops']}hop) want {r0['answer']!r} ({row['wall_s']:.0f}s) "
              + " ".join(f"{c}={row.get(c)}" for c in arms), flush=True)
        for c in arms:
            print(f"        {c}: {row[c + '_out']!r}", flush=True)
    if rows:
        acc = {c: sum(r[c] for r in rows) / len(rows) for c in arms}
        diag = {f"{c}_{k}": sum(r[f"allsup_{c}" if k == "allsup" else f"{c}_{k}"] for r in rows) / len(rows)
                for c in sel for k in ("has", "allsup")}
        diag.update({f"{c}_tokens": sum(r["sel_tokens"][c] for r in rows) / len(rows) for c in sel})
        print(f"[mhqa] {task} n={len(rows)} ({time.perf_counter() - t_start:.0f}s) em: "
              + "  ".join(f"{c}:{a:.2f}" for c, a in acc.items()), flush=True)
        print("  diag: " + "  ".join(f"{k}:{v:.2f}" for k, v in diag.items()), flush=True)
        log(ctx, "mhqa", task=task, acc=acc, diag=diag, n=len(rows), settings=T, wall_s=time.perf_counter() - t_start)


# --------------------------------------------------------------------------
# Round 25 Stage A (2026-12-14): OPRM as published, plan docs/plans/plan_round25.md. Copied from the authors' code:
# github.com/assafbk/OPRM eval_longbench_oprm.py (RWKV branch: prompt ids, IDK sentence, pad id, 20 new tokens) and
# transformers_oprm @ 1a3d5995 src/transformers/generation/utils.py (chunk_and_parallelize: the context is cut every
# L tokens after the prefix, the LAST chunk is padded with pad tokens to L, each chunk gets the prefix before and the
# query after; IDK filter: drop a chunk whose argmax first token is an "Error" id, keep chunk 0 if all are dropped;
# selection: lowest log2 entropy of the first-token distribution among kept chunks; greedy decoding from that chunk).
# Their 120K segment loop gives the same choice as one global pass (an all-Error segment scores 1000 > any entropy).
# Token ids checked on the G1j tokenizer (identical to the RWKV-6 world ids in their code).
OF_IDK = (33079, 36638)              # 'Error', ' Error'
OF_PAD, OF_EOS = 261, 0              # '\n\n' (their RWKV pad), '<|endoftext|>'
OF_START = [62994, 59, 33]           # 'Instruction: '
OF_INPUT = [261, 33192, 59, 33]      # '\n\nInput: '
OF_END = [261, 53671, 59]            # '\n\nResponse:'
OF_PRE = ("Answer the question based on the given passages. Only give me the answer and do not output any other "
          "words.\n\nThe following are given passages.\n ")
OF_Q = ("\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other "
        "words.{idk}\n\nQuestion: {q}\nAnswer: ")
OF_IDK_TXT = ' If the answer does not exist in the passages, return "Error".'
LB_REV = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"   # zai-org/LongBench (THUDM/LongBench), data.zip, pinned


def of_prompt(tok, question, idk):
    """OPRM's LongBench multi-doc QA prompt for RWKV: (pre, q). idk adds their "Error" sentence (OPRM mode only)."""
    pre = OF_START + R.enc(tok, OF_PRE) + OF_INPUT
    return pre, R.enc(tok, OF_Q.format(idk=OF_IDK_TXT if idk else "", q=question)) + OF_END


def lb_norm(s):
    """LongBench normalize_answer (metrics.py @ 2e00731): lower, no punctuation, no articles, single spaces."""
    import re
    import string
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def lb_f1(pred, answers):
    """LongBench qa_f1_score, max over the gold answers (the musique scorer; no first-line cut for this task)."""
    from collections import Counter
    best, p = 0.0, lb_norm(pred).split()
    for a in answers:
        g = lb_norm(a).split()
        same = sum((Counter(p) & Counter(g)).values())
        if same:
            pr, rc = same / len(p), same / len(g)
            best = max(best, 2 * pr * rc / (pr + rc))
    return best


def of_scores(pred, answers):
    """f1 = LongBench F1 on the raw prediction (OPRM's metric); f1_line = the same on the first non-empty line;
    em = normalised first line equals an answer (our Round 23 primary)."""
    line = next((ln.strip() for ln in pred.split("\n") if ln.strip()), "")
    return {"f1": lb_f1(pred, answers), "f1_line": lb_f1(line, answers),
            "em": int(bool(lb_norm(line)) and lb_norm(line) in {lb_norm(a) for a in answers})}


def of_first(model, q, st):
    """Read the query from state st; returns h, pkv, the first-token log2 entropy and the argmax first token."""
    h, pkv, _ = R.run_segment(model, q, st)
    lg = model.lm_head(h[:, -1]).float()
    p = torch.softmax(lg, -1)
    lp = torch.log2(p)
    ent = float(-(torch.where(p > 0, p * lp, torch.zeros_like(p))).sum())
    return h, pkv, ent, int(lg.argmax(-1))


def of_decode(model, tok, h, pkv, max_new):
    """Greedy decoding to <|endoftext|> or max_new tokens, as model.generate in their script; returns the text."""
    toks = []
    for _ in range(max_new):
        nxt = model.lm_head(h[:, -1:]).argmax(-1)
        if int(nxt) == OF_EOS:
            break
        toks.append(int(nxt))
        out = model.model(input_ids=nxt.to("cuda:0"), past_key_values=pkv, use_cache=True)
        h, pkv = out.last_hidden_state, out.past_key_values
    return tok.decode(toks)


def of_chunks(n, L):
    """OPRM's cuts of an n-token context: [0, L), [L, 2L), ..., the last one shorter (padded when read)."""
    cuts = list(range(0, n, L)) + [n]
    return list(zip(cuts, cuts[1:]))


def of_select(firsts, ents, idk=True):
    """OPRM's choice: among chunks whose argmax first token is not an Error id, the lowest entropy; if none, chunk 0.
    Returns (chosen index, kept indices)."""
    kept = [i for i, t in enumerate(firsts) if not (idk and t in OF_IDK)]
    if not kept:
        return 0, kept
    return min(kept, key=lambda i: ents[i]), kept


def oprm_f(model, tok, pre, ctx_ids, q, L, idk=True, max_new=20, decode="kept"):
    """OPRM as published (see the block comment). Every chunk: pre + chunk (+ pad to L for the last) from an empty
    state, then q. decode = "chosen" (only the answer), "kept" (also every kept chunk, for the any-chunk diagnostic)
    or "all". Returns (answer text, diagnostics)."""
    spans = of_chunks(len(ctx_ids), L)
    firsts, ents, outs = [], [], {}
    for k, (a, b) in enumerate(spans):
        ids = pre + ctx_ids[a:b] + [OF_PAD] * (L - (b - a))
        st, _ = prefill(model, ids, len(ids), None)
        h, pkv, e, f = of_first(model, q, st)
        firsts.append(f)
        ents.append(e)
        if decode == "all" or (decode == "kept" and not (idk and f in OF_IDK)):
            outs[k] = of_decode(model, tok, h, pkv, max_new)
        del st, h, pkv
    best, kept = of_select(firsts, ents, idk)
    if best not in outs:
        a, b = spans[best]
        ids = pre + ctx_ids[a:b] + [OF_PAD] * (L - (b - a))
        st, _ = prefill(model, ids, len(ids), None)
        h, pkv, _, _ = of_first(model, q, st)
        outs[best] = of_decode(model, tok, h, pkv, max_new)
        del st, h, pkv
    torch.cuda.empty_cache()
    return outs[best], {"chosen": best, "n_chunks": len(spans), "n_error": len(spans) - len(kept),
                        "spans": spans, "ents": [round(x, 4) for x in ents], "outs": outs, "firsts": firsts,
                        "ents_raw": ents}


def of_full(model, tok, pre, ctx_ids, q, max_new=20):
    """Plain read ("vanilla" in their script): pre + whole context, then q (no Error sentence), greedy."""
    st, _ = prefill(model, pre + ctx_ids, len(pre) + len(ctx_ids), None)
    h, pkv, _, _ = of_first(model, q, st)
    out = of_decode(model, tok, h, pkv, max_new)
    del st, h, pkv
    torch.cuda.empty_cache()
    return out


LBM_DEFAULT = {"samples": [0, 200], "sizes": [1000, 2000, 3000], "nf_size": 2000, "max_new": 20, "budget_s": 39000,
               "conds": ["vanilla", "oprm_f", "oprm_nf"]}


@torch.no_grad()
def stage_lbmus(ctx):
    """Round 25 Stage A2: does our OPRM reproduce the paper on its own setting? LongBench musique (200 questions,
    ~11K tokens), OPRM's prompt, LongBench F1. Arms: vanilla (plain read, no Error sentence); oprm_f<L> for L in sizes
    (published OPRM); oprm_nf (the Error sentence and filter removed, size nf_size: isolates the filter, close to our
    Round 23 OPRM). PASS (plan_round25.md) if the best oprm_f F1 is above vanilla's."""
    import hashlib
    import zipfile
    from huggingface_hub import hf_hub_download
    model, tok = ctx.model, ctx.tok
    T = {**LBM_DEFAULT, **(getattr(ctx, "lbmus", None) or {})}
    zp = hf_hub_download("zai-org/LongBench", "data.zip", repo_type="dataset", revision=LB_REV)
    raw = zipfile.ZipFile(zp).read("data/musique.jsonl")
    data = [json.loads(ln) for ln in raw.decode("utf8").splitlines() if ln.strip()]
    print(f"[lbmus] LongBench musique: {len(data)} rows, sha16 {hashlib.sha256(raw).hexdigest()[:16]}", flush=True)
    arms = ((["vanilla"] if "vanilla" in T["conds"] else [])
            + ([f"oprm_f{L // 1000}k" for L in T["sizes"]] if "oprm_f" in T["conds"] else [])
            + (["oprm_nf"] if "oprm_nf" in T["conds"] else []))
    t0, rows = time.perf_counter(), []
    for i in range(*T["samples"]):
        if i >= len(data):
            break
        if time.perf_counter() - t0 > T["budget_s"]:
            print(f"[lbmus] time budget reached after {len(rows)} samples", flush=True)
            break
        tp, r0 = time.perf_counter(), data[i]
        ctx_ids = R.enc(tok, r0["context"])
        row = {"task": "lbmus", "sample": i, "id": r0["_id"], "answers": r0["answers"], "question": r0["input"],
               "ctx_tokens": len(ctx_ids)}

        def put(name, out, diag=None, tc=None):
            sc = of_scores(out, r0["answers"])
            row[name], row[name + "_em"], row[name + "_f1line"], row[name + "_out"] = sc["f1"], sc["em"], sc["f1_line"], out
            if diag is not None:
                row[name + "_n"], row[name + "_err"], row[name + "_chosen"] = diag["n_chunks"], diag["n_error"], diag["chosen"]
                row[name + "_any"] = max([lb_f1(o, r0["answers"]) for o in diag["outs"].values()] or [0.0])
            row[name + "_s"] = time.perf_counter() - tc

        if "vanilla" in arms:
            tc = time.perf_counter()
            pre, q = of_prompt(tok, r0["input"], idk=False)
            put("vanilla", of_full(model, tok, pre, ctx_ids, q, T["max_new"]), None, tc)
        if "oprm_f" in T["conds"]:
            pre, q = of_prompt(tok, r0["input"], idk=True)
            for L in T["sizes"]:
                tc = time.perf_counter()
                out, dg = oprm_f(model, tok, pre, ctx_ids, q, L, True, T["max_new"], "kept")
                put(f"oprm_f{L // 1000}k", out, dg, tc)
        if "oprm_nf" in arms:
            tc = time.perf_counter()
            pre, q = of_prompt(tok, r0["input"], idk=False)
            out, dg = oprm_f(model, tok, pre, ctx_ids, q, T["nf_size"], False, T["max_new"], "chosen")
            put("oprm_nf", out, dg, tc)
        row["wall_s"] = time.perf_counter() - tp
        rows.append(row)
        log(ctx, "lbmus_row", **row)
        print(f"    [{len(rows)}] #{i} {row['ctx_tokens']} tok want {r0['answers']!r} ({row['wall_s']:.0f}s) "
              + " ".join(f"{a}={row[a]:.2f}" for a in arms), flush=True)
        for a in arms:
            print(f"        {a}: {row[a + '_out']!r}", flush=True)
    if rows:
        n = len(rows)
        f1 = {a: 100 * sum(r[a] for r in rows) / n for a in arms}
        em = {a: sum(r[a + "_em"] for r in rows) / n for a in arms}
        print(f"[lbmus] n={n} ({time.perf_counter() - t0:.0f}s) LongBench F1 x100: "
              + "  ".join(f"{a}:{v:.2f}" for a, v in f1.items()), flush=True)
        print("  em (first line): " + "  ".join(f"{a}:{v:.3f}" for a, v in em.items()), flush=True)
        extra = {a: {"err_share": sum(r[a + "_err"] / r[a + "_n"] for r in rows) / n,
                     "any_f1": 100 * sum(r[a + "_any"] for r in rows) / n} for a in arms if a.startswith("oprm_f")}
        print("  oprm_f diag: " + "  ".join(f"{a}: Error share {v['err_share']:.2f}, best kept chunk F1 {v['any_f1']:.1f}"
                                            for a, v in extra.items()), flush=True)
        fs = [f1[a] for a in arms if a.startswith("oprm_f")]
        if fs and "vanilla" in f1:
            print(f"  A2 rule (partial data if n<200): best oprm_f {max(fs):.2f} vs vanilla {f1['vanilla']:.2f} -> "
                  f"{'PASS' if max(fs) > f1['vanilla'] else 'FAIL'}", flush=True)
        log(ctx, "lbmus", f1=f1, em=em, diag=extra, n=n, settings=T, wall_s=time.perf_counter() - t0)


OFD_DEFAULT = {"samples": [500, 540], "sizes": [1000, 2000, 3000], "max_new": 20, "length": 131072,
               "conds": ["oprm_f", "sb_fill", "gold", "qonly"], "budget_s": 39000}


@torch.no_grad()
def stage_ofdev(ctx):
    """Round 25 Stage A3: OPRM as published on MuSiQue at 128K, new dev positions (500-539 of the Round 23
    permutation), to choose L from sizes by F1 (ties -> 2000), plus the smoke arms of Stage B under the same prompt.
    Books: the Round 23 manifest (mh_manifest, same seeds) rendered as "Title: text\\n\\n" paragraphs inside OPRM's
    prompt. Every arm uses OPRM's prompt WITH the Error sentence; an "Error" answer scores 0. Arms: oprm_f<L>;
    sb_fill (Round 23 sentence BM25+PRF, 800 tokens, read from an empty state); gold; qonly. Diagnostics per OPRM
    size: Error share, chosen chunk holds a supporting paragraph, best kept-chunk F1."""
    import hashlib
    import re
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**OFD_DEFAULT, **(getattr(ctx, "ofdev", None) or {})}
    data = load_dataset(MH_DEFAULT["dataset"], revision=MH_REV, split="validation")
    pool = mh_pool(load_dataset(MH_DEFAULT["dataset"], revision=MH_REV, split="train"))
    order = mh_split(data, 23)
    nl = R.enc(tok, "\n")
    sizes = T["sizes"] if "oprm_f" in T["conds"] else []
    arms = [f"oprm_f{L // 1000}k" for L in sizes] + [c for c in ("sb_fill", "gold", "qonly") if c in T["conds"]]
    t0, rows = time.perf_counter(), []
    for pos in range(*T["samples"]):
        if time.perf_counter() - t0 > T["budget_s"]:
            print(f"[ofdev] time budget reached after {len(rows)} samples", flush=True)
            break
        tp, j = time.perf_counter(), order[pos]
        r0 = data[j]
        answers = [r0["answer"]] + list(r0.get("answer_aliases") or [])
        man = mh_manifest(tok, r0, pool, T["length"], j)
        _, body, _, para = mh_render(tok, r0, man, False)
        qs = r0["question"].strip()
        pre, q = of_prompt(tok, qs, idk=True)
        gsp = [(p["s"], p["e"]) for p in para if p["gold"]]
        row = {"task": "ofdev", "sample": pos, "index": j, "id": r0["id"], "hops": len(r0["question_decomposition"]),
               "answers": answers, "question": qs, "length": len(pre) + len(body) + len(q),
               "book_sha": hashlib.sha1(json.dumps([[m[0], m[1]] for m in man]).encode()).hexdigest()[:16]}

        def put(name, out, tc):
            sc = of_scores(out, answers)
            row[name], row[name + "_em"], row[name + "_f1line"], row[name + "_out"] = sc["f1"], sc["em"], sc["f1_line"], out
            row[name + "_s"] = time.perf_counter() - tc

        def read(spans, name):
            tc, ids = time.perf_counter(), []
            for s_, e_ in sorted(spans):
                ids += body[s_:e_] + nl
            st, _ = prefill(model, pre + ids, len(pre) + len(ids), None)
            h, pkv, _, _ = of_first(model, q, st)
            put(name, of_decode(model, tok, h, pkv, T["max_new"]), tc)
            row[name + "_tokens"] = len(ids)
            del st, h, pkv

        for L in sizes:
            n, tc = f"oprm_f{L // 1000}k", time.perf_counter()
            out, dg = oprm_f(model, tok, pre, body, q, L, True, T["max_new"], "kept")
            put(n, out, tc)
            a, b = dg["spans"][dg["chosen"]]
            row[n + "_n"], row[n + "_err"], row[n + "_chosen"] = dg["n_chunks"], dg["n_error"], dg["chosen"]
            row[n + "_chosen_sup"] = any(a < ge and b > gs for gs, ge in gsp)
            row[n + "_any"] = max([lb_f1(o, answers) for o in dg["outs"].values()] or [0.0])
        if "sb_fill" in T["conds"]:
            mo = re.search(r"the (\w+)", qs)
            sid, starts, ends = _sentences(tok, body)
            ss = sent_select(tok, body, starts, ends, qs, mo.group(1).lower() if mo else "", MH_DEFAULT["per_person"],
                             MH_DEFAULT["graph_cap"], MH_DEFAULT["sg_budget"], MH_DEFAULT["df_max"], len(nl))
            read(ss["sb_fill"], "sb_fill")
            row["sb_fill_allsup"] = all(any(s_ < ge and e_ > gs for s_, e_ in ss["sb_fill"]) for gs, ge in gsp)
            row["sel_sb_fill"] = ss["sb_fill"]
        if "gold" in T["conds"]:
            read(gsp, "gold")
        if "qonly" in T["conds"]:
            read([], "qonly")
        torch.cuda.empty_cache()
        row["wall_s"] = time.perf_counter() - tp
        rows.append(row)
        log(ctx, "ofdev_row", **row)
        print(f"    [{len(rows)}] #{pos} ({row['hops']}hop) want {r0['answer']!r} ({row['wall_s']:.0f}s) "
              + " ".join(f"{a}={row[a]:.2f}" for a in arms), flush=True)
        for a in arms:
            print(f"        {a}: {row[a + '_out']!r}", flush=True)
    if rows:
        n = len(rows)
        f1 = {a: 100 * sum(r[a] for r in rows) / n for a in arms}
        em = {a: sum(r[a + "_em"] for r in rows) / n for a in arms}
        dg = {a: {k: sum(r[f"{a}_{k}"] / (r[f"{a}_n"] if k == "err" else 1) for r in rows) / n
                  for k in ("err", "chosen_sup", "any")} for a in arms if a.startswith("oprm_f")}
        print(f"[ofdev] n={n} ({time.perf_counter() - t0:.0f}s) F1 x100: "
              + "  ".join(f"{a}:{v:.2f}" for a, v in f1.items()), flush=True)
        print("  em: " + "  ".join(f"{a}:{v:.3f}" for a, v in em.items()), flush=True)
        for a, v in dg.items():
            print(f"  {a}: Error share {v['err']:.2f}, chosen chunk has a support {v['chosen_sup']:.2f}, "
                  f"best kept-chunk F1 {100 * v['any']:.1f}", flush=True)
        log(ctx, "ofdev", f1=f1, em=em, diag=dg, n=n, settings=T, wall_s=time.perf_counter() - t0)


# --------------------------------------------------------------------------
# Round 25 Stage B (2026-12-16): the scored test's arms. Plan: docs/plans/plan_round25.md.
# DRAGON+ (Lin et al., 2023; the retriever OPRM's Table 10 compares with) pinned below.
# --------------------------------------------------------------------------
DR_Q = ("facebook/dragon-plus-query-encoder", "2d3808c087119b953f8494b7638c216c71712cee")
DR_C = ("facebook/dragon-plus-context-encoder", "68074e7406bb0061b0d049b58592acafae00e9d4")


def ob_fill(order, spans, budget, nl_len):
    """sent_select's fill rule: take ranked spans while span + separator fits in budget; returned in book order."""
    p, u = [], 0
    for i in order:
        n = spans[i][1] - spans[i][0] + nl_len
        if u + n > budget:
            continue
        p.append(spans[i])
        u += n
        if u >= budget - 4:
            break
    return sorted(p)


def ob_topk(firsts, ents, k):
    """The k lowest-entropy chunks among those OPRM keeps, in book order; chunk 0 if it keeps none."""
    best, kept = of_select(firsts, ents, True)
    return sorted(sorted(kept, key=lambda i: ents[i])[:k]) if kept else [best]


def dragon_load():
    from transformers import AutoModel, AutoTokenizer
    dev = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0])
    dt = AutoTokenizer.from_pretrained(DR_Q[0], revision=DR_Q[1])
    mq, mc = (AutoModel.from_pretrained(n, revision=r, torch_dtype=torch.float16).to(f"cuda:{dev}").eval()
              for n, r in (DR_Q, DR_C))
    return dt, mq, mc


def dragon_rank(dr, question, texts, bs=128):
    """Sentence indices by DRAGON+ score ([CLS] dot product, as on the model card), best first; ties: book order."""
    dt, mq, mc = dr

    def emb(m, ts):
        b = dt(ts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(m.device)
        return m(**b).last_hidden_state[:, 0].float().cpu()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    qv, sc = emb(mq, [question])[0], [0.0] * len(texts)
    for a in range(0, len(order), bs):
        ix = order[a:a + bs]
        for i, v in zip(ix, (emb(mc, [texts[i] for i in ix]) @ qv).tolist()):
            sc[i] = v
    return sorted(range(len(texts)), key=lambda i: (-sc[i], i))


OFT_DEFAULT = {"samples": [540, 740], "L": 1000, "budget": 800, "topk": 3, "max_new": 20, "length": 131072,
               "conds": ["oprm", "sb_fill", "sb_L", "dense_fill", "bm25_chunk", "oprm_top3", "gold", "qonly"],
               "any": False, "budget_s": 39000}


@torch.no_grad()
def stage_oftest(ctx):
    """Round 25 Stage B. Same books, prompt and scoring as stage_ofdev. Arms: oprm (published OPRM at L; only the
    chosen chunk is decoded, so the time is OPRM's own; any=True also decodes every kept chunk afterwards, untimed);
    sb_fill (sentence BM25+PRF, 800 tokens); sb_L (same, L tokens); dense_fill (DRAGON+ sentences, 800 tokens);
    bm25_chunk (BM25's best L-token chunk); oprm_top3 (OPRM's three lowest-entropy kept chunks read together: OUR
    variant, 3L tokens, not the paper's CC, which keeps the total at L); gold; qonly. <arm>_s is the arm's full time
    (selection + read + answer); <arm>_sel_s is the selection part."""
    import hashlib
    import re
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**OFT_DEFAULT, **(getattr(ctx, "oftest", None) or {})}
    data = load_dataset(MH_DEFAULT["dataset"], revision=MH_REV, split="validation")
    pool = mh_pool(load_dataset(MH_DEFAULT["dataset"], revision=MH_REV, split="train"))
    order = mh_split(data, 23)
    nl, L, arms = R.enc(tok, "\n"), T["L"], T["conds"]
    dr = dragon_load() if "dense_fill" in arms else None
    t0, rows, clock = time.perf_counter(), [], time.perf_counter
    for pos in range(*T["samples"]):
        if clock() - t0 > T["budget_s"]:
            print(f"[oftest] time budget reached after {len(rows)} samples", flush=True)
            break
        tp, j = clock(), order[pos]
        r0 = data[j]
        answers = [r0["answer"]] + list(r0.get("answer_aliases") or [])
        man = mh_manifest(tok, r0, pool, T["length"], j)
        _, body, _, para = mh_render(tok, r0, man, False)
        qs = r0["question"].strip()
        pre, q = of_prompt(tok, qs, idk=True)
        gsp = [(p["s"], p["e"]) for p in para if p["gold"]]
        row = {"task": "oftest", "sample": pos, "index": j, "id": r0["id"], "hops": len(r0["question_decomposition"]),
               "answers": answers, "question": qs, "length": len(pre) + len(body) + len(q), "L": L,
               "book_sha": hashlib.sha1(json.dumps([[m[0], m[1]] for m in man]).encode()).hexdigest()[:16]}

        def read(name, spans, sel_s):
            tc, ids = clock(), []
            for s_, e_ in sorted(spans):
                ids += body[s_:e_] + nl
            st, _ = prefill(model, pre + ids, len(pre) + len(ids), None)
            h, pkv, _, _ = of_first(model, q, st)
            out = of_decode(model, tok, h, pkv, T["max_new"])
            put(name, out, sel_s + clock() - tc, sel_s)
            row[name + "_tokens"] = len(ids)
            sup(name, spans)
            del st, h, pkv

        def put(name, out, sec, sel_s):
            sc = of_scores(out, answers)
            row[name], row[name + "_em"], row[name + "_f1line"], row[name + "_out"] = sc["f1"], sc["em"], sc["f1_line"], out
            row[name + "_s"], row[name + "_sel_s"] = sec, sel_s

        def sup(name, spans):
            row[name + "_nsup"] = sum(any(a < ge and b > gs for a, b in spans) for gs, ge in gsp)
            txt = lb_norm(" ".join(tok.decode(body[a:b]) for a, b in spans))
            row[name + "_has"] = any(lb_norm(x) and lb_norm(x) in txt for x in answers)
        row["n_sup"] = len(gsp)
        if "oprm" in arms:
            tc = clock()
            out, dg = oprm_f(model, tok, pre, body, q, L, True, T["max_new"], "chosen")
            sec = clock() - tc
            put("oprm", out, sec, sec)
            ch = dg["chosen"]
            sup("oprm", [dg["spans"][ch]])
            row.update(oprm_tokens=L, oprm_n=dg["n_chunks"], oprm_err=dg["n_error"], oprm_chosen=ch, oprm_ents=dg["ents"])
            if "oprm_top3" in arms:
                read("oprm_top3", [dg["spans"][i] for i in ob_topk(dg["firsts"], dg["ents_raw"], T["topk"])], sec)
            if T["any"]:
                o2, d2 = oprm_f(model, tok, pre, body, q, L, True, T["max_new"], "kept")
                row["oprm_any"] = max([lb_f1(o, answers) for o in d2["outs"].values()] or [0.0])
                row["oprm_same"] = o2 == out and d2["chosen"] == ch
        mo = re.search(r"the (\w+)", qs)

        def sb(budget):
            tc = clock()
            _, starts, ends = _sentences(tok, body)
            ss = sent_select(tok, body, starts, ends, qs, mo.group(1).lower() if mo else "", MH_DEFAULT["per_person"],
                             MH_DEFAULT["graph_cap"], budget, MH_DEFAULT["df_max"], len(nl))
            return ss["sb_fill"], clock() - tc
        if "sb_fill" in arms:
            read("sb_fill", *sb(T["budget"]))
        if "sb_L" in arms:
            read("sb_L", *sb(L))
        if "dense_fill" in arms:
            tc = clock()
            _, starts, ends = _sentences(tok, body)
            sp = list(zip(starts, ends))
            rk = dragon_rank(dr, qs, [tok.decode(body[a:b]).strip() or "." for a, b in sp])
            read("dense_fill", ob_fill(rk, sp, T["budget"], len(nl)), clock() - tc)
        if "bm25_chunk" in arms:
            tc = clock()
            cs = of_chunks(len(body), L)
            rk = bm25_rank(bm25_terms(qs), [bm25_terms(tok.decode(body[a:b])) for a, b in cs])
            read("bm25_chunk", [cs[rk[0]]], clock() - tc)
        if "gold" in arms:
            read("gold", gsp, 0.0)
        if "qonly" in arms:
            read("qonly", [], 0.0)
        torch.cuda.empty_cache()
        row["wall_s"] = clock() - tp
        rows.append(row)
        log(ctx, "oftest_row", **row)
        print(f"    [{len(rows)}] #{pos} ({row['hops']}hop) ({row['wall_s']:.0f}s) done", flush=True)
    if rows:
        n = len(rows)
        mean = lambda k: sum(r[k] for r in rows) / n
        print(f"[oftest] n={n} ({clock() - t0:.0f}s)", flush=True)
        for a in arms:
            print(f"  {a}: F1 {100 * mean(a):.2f}  em {mean(a + '_em'):.3f}  tokens {mean(a + '_tokens'):.0f}  "
                  f"total {mean(a + '_s'):.1f}s  select {mean(a + '_sel_s'):.1f}s", flush=True)
        log(ctx, "oftest", n=n, settings=T, wall_s=clock() - t0)


# --------------------------------------------------------------------------
# Round 26 (2026-12-16): one sub-question at a time. Plan and rules: docs/plans/plan_round26.md (fixed before code).
# --------------------------------------------------------------------------
STEP_DEFAULT = {"samples": [400, 500], "budget": 800, "max_new": 20, "length": 131072, "budget_s": 20000}


def st_clean(out):
    """First non-empty line without an answer prefix or outer punctuation; a reasoning or chat opening gives ''."""
    import re
    if re.match(r"\s*(<think|okay\b|assistant:|user:)", out, re.I):
        return ""
    for ln in out.split("\n"):
        ln = re.sub(r"^\s*(answer|response)\s*:\s*", "", ln, flags=re.I).strip().strip("\"'").strip().rstrip(".").strip()
        if ln:
            return "" if re.match(r"(<think|okay\b|assistant:|user:)", ln, re.I) else ln
    return ""


def st_question(sub, answers):
    """The sub-question with #k replaced by answers[k-1]; "E >> r" becomes "What is the r of E?"."""
    import re
    fill = lambda t: re.sub(r"#(\d+)", lambda m: (answers[int(m.group(1)) - 1] or "unknown")
                            if 0 < int(m.group(1)) <= len(answers) else m.group(0), t)
    if ">>" in sub:
        e, r = (x.strip() for x in sub.split(">>", 1))
        return f"What is the {fill(r)} of {fill(e)}?"
    return fill(sub).strip()


@torch.no_grad()
def stage_steps(ctx):
    """Round 26: whole question vs the dataset's sub-questions in turn, on gold paragraphs and on searched sentences."""
    import hashlib
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**STEP_DEFAULT, **(getattr(ctx, "steps", None) or {})}
    data = load_dataset(MH_DEFAULT["dataset"], revision=MH_REV, split="validation")
    pool = mh_pool(load_dataset(MH_DEFAULT["dataset"], revision=MH_REV, split="train"))
    order, nl = mh_split(data, 23), R.enc(tok, "\n")
    arms = ["gold_once", "gold_steps", "gold_easy", "sb_once", "sb_steps"]
    t0, rows = time.perf_counter(), []
    for pos in range(*T["samples"]):
        if time.perf_counter() - t0 > T["budget_s"]:
            print(f"[steps] time budget reached after {len(rows)} samples", flush=True)
            break
        tp, j = time.perf_counter(), order[pos]
        r0 = data[j]
        answers = [r0["answer"]] + list(r0.get("answer_aliases") or [])
        man = mh_manifest(tok, r0, pool, T["length"], j)
        _, body, _, para = mh_render(tok, r0, man, False)
        _, starts, ends = _sentences(tok, body)
        dec = r0["question_decomposition"]
        gsp = [(p["s"], p["e"]) for p in para if p["gold"]]
        own = []
        for d in dec:                                   # the paragraph of each step
            own.append(next((p["s"], p["e"]) for p in para if p["src"] == "own" and p["idx"] == d["paragraph_support_idx"]))
            assert own[-1] in gsp
        row = {"task": "steps", "sample": pos, "id": r0["id"], "hops": len(dec), "answers": answers,
               "question": r0["question"], "true_steps": [d["answer"] for d in dec],
               "book_sha": hashlib.sha1(json.dumps([[m[0], m[1]] for m in man]).encode()).hexdigest()[:16]}

        def ask(question, spans):
            pre, q = of_prompt(tok, question, idk=False)
            ids = [t for s_, e_ in sorted(spans) for t in body[s_:e_] + nl]
            st, _ = prefill(model, pre + ids, len(pre) + len(ids), None)
            h, pkv, _, _ = of_first(model, q, st)
            return of_decode(model, tok, h, pkv, T["max_new"])

        def search(question):
            ss = sent_select(tok, body, starts, ends, question, "", MH_DEFAULT["per_person"], MH_DEFAULT["graph_cap"],
                             T["budget"], MH_DEFAULT["df_max"], len(nl))
            return ss["sb_fill"]

        def once(name, spans):
            row[name + "_raw"] = [ask(r0["question"].strip(), spans)]
            row[name + "_got"] = [st_clean(row[name + "_raw"][0])]

        def steps(name, spans_of, true_prev):
            got, raw, qsx, sup = [], [], [], []
            for k, d in enumerate(dec):
                qk = st_question(d["question"], [x["answer"] for x in dec[:k]] if true_prev else got)
                sp = spans_of(k, qk)
                sup.append(any(a < own[k][1] and b > own[k][0] for a, b in sp))
                raw.append(ask(qk, sp))
                got.append(st_clean(raw[-1]))
                qsx.append(qk)
            row[name + "_raw"], row[name + "_got"], row[name + "_q"], row[name + "_sup"] = raw, got, qsx, sup
            row[name + "_step_f1"] = [lb_f1(g, [d["answer"]]) for g, d in zip(got, dec)]
        once("gold_once", gsp)
        steps("gold_steps", lambda k, q_: gsp, False)
        steps("gold_easy", lambda k, q_: [own[k]], True)
        once("sb_once", search(r0["question"].strip()))
        steps("sb_steps", lambda k, q_: search(q_), False)
        for a in arms:
            sc = of_scores(row[a + "_got"][-1], answers)
            row[a], row[a + "_em"] = sc["f1"], sc["em"]
        torch.cuda.empty_cache()
        row["wall_s"] = time.perf_counter() - tp
        rows.append(row)
        log(ctx, "steps_row", **row)
        print(f"    [{len(rows)}] #{pos} ({row['hops']}hop, {row['wall_s']:.0f}s) " + " ".join(f"{a}={row[a]:.2f}" for a in arms), flush=True)
    if rows:
        n = len(rows)
        print(f"[steps] n={n} ({time.perf_counter() - t0:.0f}s) F1 x100: "
              + "  ".join(f"{a}:{100 * sum(r[a] for r in rows) / n:.1f}" for a in arms), flush=True)
        log(ctx, "steps", n=n, settings=T)


# --------------------------------------------------------------------------
# Round 27 (2026-12-17): whole paragraphs vs loose sentences at equal tokens. Plan: docs/plans/plan_round27.md (fixed before code).
# --------------------------------------------------------------------------
PARA_DEFAULT = {"samples": [940, 1090], "budget": 800, "max_new": 20, "length": 131072, "prf": False, "budget_s": 4500}


def pa_prf(qt, docs, prf=True):
    """BM25 order, optionally with the top 3 documents' words added to the query (sent_select's sb_fill ranking)."""
    o = bm25_rank(qt, docs)
    return bm25_rank(qt + [w for i in o[:3] for w in docs[i]], docs) if prf else o


def pa_titled(order, sp, owner, pstart, title, budget, nl_len):
    """Fill with ranked sentences; a paragraph's title (token list) is charged once, when its first sentence is not the
    paragraph's own start. Returns [(title ids or [], span)] in book order, the title on the first span of a paragraph."""
    used, need, keep = 0, {}, []
    for i in order:
        k = owner[i]
        c = sp[i][1] - sp[i][0] + nl_len + (0 if k in need else len(title[k]))
        if used + c > budget:
            continue
        need[k] = title[k]
        keep.append(i)
        used += c
        if used >= budget - 4:
            break
    out, seen = [], set()
    for i in sorted(keep):
        k = owner[i]
        first = k not in seen
        seen.add(k)
        out.append((title[k] if first and sp[i][0] != pstart[k] else [], sp[i]))
    return out


@torch.no_grad()
def stage_para(ctx):
    """Round 27: sentence BM25+PRF (sb), the same sentences with page titles (tb), whole paragraphs by BM25 (pb)."""
    import hashlib
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**PARA_DEFAULT, **(getattr(ctx, "para", None) or {})}
    data = load_dataset(MH_DEFAULT["dataset"], revision=MH_REV, split="validation")
    pool = mh_pool(load_dataset(MH_DEFAULT["dataset"], revision=MH_REV, split="train"))
    order, nl = mh_split(data, 23), R.enc(tok, "\n")
    arms = ["sb_once", "pb_once", "sb_steps", "tb_steps", "pb_steps"]
    t0, rows = time.perf_counter(), []
    for pos in range(*T["samples"]):
        if time.perf_counter() - t0 > T["budget_s"]:
            print(f"[para] time budget reached after {len(rows)} samples", flush=True)
            break
        tp, j = time.perf_counter(), order[pos]
        r0 = data[j]
        answers = [r0["answer"]] + list(r0.get("answer_aliases") or [])
        man = mh_manifest(tok, r0, pool, T["length"], j)
        _, body, _, para = mh_render(tok, r0, man, False)
        _, starts, ends = _sentences(tok, body)
        sp = list(zip(starts, ends))
        owner, k = [], 0
        for a, _b in sp:
            while a >= para[k]["e"]:
                k += 1
            owner.append(k)
        psp, pstart = [(p["s"], p["e"]) for p in para], [p["s"] for p in para]
        title = [R.enc(tok, p["title"] + ": ") for p in para]
        sdoc = [bm25_terms(tok.decode(body[a:b])) for a, b in sp]
        pdoc = [bm25_terms(tok.decode(body[a:b])) for a, b in psp]
        dec = r0["question_decomposition"]
        own = [next((p["s"], p["e"]) for p in para if p["src"] == "own" and p["idx"] == d["paragraph_support_idx"]) for d in dec]
        row = {"task": "para", "sample": pos, "id": r0["id"], "hops": len(dec), "answers": answers,
               "question": r0["question"], "true_steps": [d["answer"] for d in dec],
               "book_sha": hashlib.sha1(json.dumps([[m[0], m[1]] for m in man]).encode()).hexdigest()[:16]}

        def search(kind, question):
            qt = bm25_terms(question)
            if kind == "pb":
                return [([], x) for x in ob_fill(pa_prf(qt, pdoc, T["prf"]), psp, T["budget"], len(nl))]
            o = pa_prf(qt, sdoc)
            if kind == "tb":
                return pa_titled(o, sp, owner, pstart, title, T["budget"], len(nl))
            return [([], x) for x in ob_fill(o, sp, T["budget"], len(nl))]

        def ask(question, sel):
            pre, q = of_prompt(tok, question, idk=False)
            ids = [t for h_, (a, b) in sel for t in h_ + body[a:b] + nl]
            assert len(ids) <= T["budget"]
            st, _ = prefill(model, pre + ids, len(pre) + len(ids), None)
            h, pkv, _, _ = of_first(model, q, st)
            return of_decode(model, tok, h, pkv, T["max_new"]), len(ids)

        for a in arms:
            kind, mode = a.split("_")
            out = {x: [] for x in ("raw", "got", "q", "sup", "has", "tokens", "step_f1")}
            for k, d in enumerate(dec if mode == "steps" else [None]):
                qk = st_question(d["question"], out["got"]) if d else r0["question"].strip()
                sel = search(kind, qk)
                raw, n = ask(qk, sel)
                out["raw"].append(raw)
                out["got"].append(st_clean(raw))
                out["q"].append(qk)
                out["tokens"].append(n)
                for (s_, e_), x in ([(own[k], d)] if d else zip(own, dec)):     # needed page touched; its part holds the answer
                    cut = [(max(s_, u), min(e_, v)) for _h, (u, v) in sel if u < e_ and v > s_]
                    out["sup"].append(bool(cut))
                    out["has"].append(any(lb_norm(x["answer"]) in lb_norm(tok.decode(body[u:v])) for u, v in cut))
                if d:
                    out["step_f1"].append(lb_f1(out["got"][-1], [d["answer"]]))
            row.update({f"{a}_{x}": v for x, v in out.items()})
            sc = of_scores(out["got"][-1], answers)
            row[a], row[a + "_em"] = sc["f1"], sc["em"]
        torch.cuda.empty_cache()
        row["wall_s"] = time.perf_counter() - tp
        rows.append(row)
        log(ctx, "para_row", **row)
        print(f"    [{len(rows)}] #{pos} ({row['hops']}hop, {row['wall_s']:.0f}s) done", flush=True)
    if rows:
        print(f"[para] n={len(rows)} ({time.perf_counter() - t0:.0f}s)", flush=True)
        log(ctx, "para", n=len(rows), settings=T)


# --------------------------------------------------------------------------
# Round 28 (2026-12-19): the reader splits the question itself. Plan: docs/plans/plan_round28.md (fixed before code).
# --------------------------------------------------------------------------
AUTO_DEFAULT = {"samples": [1090, 1240], "budget": 800, "max_new": 20, "plan_new": 90, "max_steps": 5, "length": 131072,
                "budget_s": 20000}
AUTO_SHOTS = (0, 13900, 14547, 18123)      # MuSiQue TRAIN rows (first answerable 2hop, 3hop2, 3hop1, 4hop1 in train order)
AUTO_HEAD = ("Instruction: Break the question into simple questions that can be answered one after another. Write one "
             "question per line. Write #1, #2, ... for the answer of simple question 1, 2, ...\n\n")


def au_prompt(shots, question):
    """Few-shot splitting prompt; shots: [(question, [sub-questions])]. Ends with '1.' for the model to continue."""
    t = AUTO_HEAD
    for q, subs in shots:
        t += f"Question: {q.strip()}\nSimple questions:\n" + "".join(f"{k + 1}. {x}\n" for k, x in enumerate(subs)) + "\n"
    return t + f"Question: {question.strip()}\nSimple questions:\n1."


def au_parse(out, question, max_steps):
    """Numbered lines continuing '1.'; stops at the first other line. Empty or reasoning output -> [question]."""
    import re
    subs, lines = [], ("1." + out).split("\n")
    for k, ln in enumerate(lines):
        m = re.match(r"\s*(\d+)\.\s*(.+)", ln)
        if not m or int(m.group(1)) != len(subs) + 1 or re.match(r"\s*(<think|okay\b)", m.group(2), re.I):
            break
        subs.append(m.group(2).strip())
        if len(subs) == max_steps:
            break
    return subs or [question.strip()]


def au_fill(sub, answers):
    """#k -> answers[k-1] ('unknown' if empty or out of range)."""
    import re
    return re.sub(r"#(\d+)", lambda m: (answers[int(m.group(1)) - 1] or "unknown") if 0 < int(m.group(1)) <= len(answers)
                  else "unknown", sub).strip()


@torch.no_grad()
def stage_auto(ctx):
    """Round 28: sb_once (our method), auto_sb / auto_pb (the reader's own split, sentence / paragraph search per step),
    human_sb (MuSiQue's split, reference)."""
    import hashlib
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**AUTO_DEFAULT, **(getattr(ctx, "auto", None) or {})}
    data = load_dataset(MH_DEFAULT["dataset"], revision=MH_REV, split="validation")
    train = load_dataset(MH_DEFAULT["dataset"], revision=MH_REV, split="train")
    pool = mh_pool(train)
    shots = []
    for i in AUTO_SHOTS:
        dd = train[i]["question_decomposition"]
        shots.append((train[i]["question"], [st_question(d["question"], [f"#{k + 1}" for k in range(len(dd))]) for d in dd]))
    order, nl = mh_split(data, 23), R.enc(tok, "\n")
    arms = ["sb_once", "auto_sb", "auto_pb", "human_sb"]
    t0, rows = time.perf_counter(), []
    for pos in range(*T["samples"]):
        if time.perf_counter() - t0 > T["budget_s"]:
            print(f"[auto] time budget reached after {len(rows)} samples", flush=True)
            break
        tp, j = time.perf_counter(), order[pos]
        r0 = data[j]
        answers = [r0["answer"]] + list(r0.get("answer_aliases") or [])
        man = mh_manifest(tok, r0, pool, T["length"], j)
        _, body, _, para = mh_render(tok, r0, man, False)
        _, starts, ends = _sentences(tok, body)
        sp, psp = list(zip(starts, ends)), [(p["s"], p["e"]) for p in para]
        sdoc = [bm25_terms(tok.decode(body[a:b])) for a, b in sp]
        pdoc = [bm25_terms(tok.decode(body[a:b])) for a, b in psp]
        dec = r0["question_decomposition"]
        gold = [(p["s"], p["e"]) for p in para if p["gold"]]
        row = {"task": "auto", "sample": pos, "id": r0["id"], "hops": len(dec), "answers": answers,
               "question": r0["question"], "true_steps": [d["answer"] for d in dec],
               "human_subs": [d["question"] for d in dec],
               "book_sha": hashlib.sha1(json.dumps([[m[0], m[1]] for m in man]).encode()).hexdigest()[:16]}
        tq = time.perf_counter()
        ids = R.enc(tok, au_prompt(shots, r0["question"]))
        st, _ = prefill(model, ids[:-1], len(ids) - 1, None)
        h, pkv, _, _ = of_first(model, ids[-1:], st)
        row["plan_raw"] = of_decode(model, tok, h, pkv, T["plan_new"])
        row["auto_subs"] = au_parse(row["plan_raw"], r0["question"], T["max_steps"])
        row["plan_s"] = time.perf_counter() - tq

        def search(kind, question):
            qt = bm25_terms(question)
            if kind == "pb":
                return ob_fill(bm25_rank(qt, pdoc), psp, T["budget"], len(nl))
            return ob_fill(pa_prf(qt, sdoc), sp, T["budget"], len(nl))

        def ask(question, sel):
            pre, q = of_prompt(tok, question, idk=False)
            x = [t for a, b in sel for t in body[a:b] + nl]
            assert len(x) <= T["budget"]
            st_, _ = prefill(model, pre + x, len(pre) + len(x), None)
            h_, pkv_, _, _ = of_first(model, q, st_)
            return of_decode(model, tok, h_, pkv_, T["max_new"])

        def run(a, subs, fill):
            got, qs, touch = [], [], []
            for k, sub in enumerate(subs):
                qk = fill(sub, got)
                sel = search(a.split("_")[1], qk)
                got.append(st_clean(ask(qk, sel)))
                qs.append(qk)
                touch.append([any(u < e_ and v > s_ for u, v in sel) for s_, e_ in gold])
            row[a + "_got"], row[a + "_q"], row[a + "_touch"] = got, qs, touch
        run("sb_once", [r0["question"].strip()], lambda s_, g_: s_)
        run("auto_sb", row["auto_subs"], au_fill)
        run("auto_pb", row["auto_subs"], au_fill)
        run("human_sb", [d["question"] for d in dec], st_question)
        for a in arms:
            sc = of_scores(row[a + "_got"][-1], answers)
            row[a], row[a + "_em"] = sc["f1"], sc["em"]
        torch.cuda.empty_cache()
        row["wall_s"] = time.perf_counter() - tp
        rows.append(row)
        log(ctx, "auto_row", **row)
        print(f"    [{len(rows)}] #{pos} ({row['hops']}hop, {len(row['auto_subs'])} auto steps, {row['wall_s']:.0f}s) done", flush=True)
    if rows:
        print(f"[auto] n={len(rows)} ({time.perf_counter() - t0:.0f}s)", flush=True)
        log(ctx, "auto", n=len(rows), settings=T)


# --------------------------------------------------------------------------
# Round 29 (2026-12-19): the split re-read against OPRM as published and against one search of equal tokens.
# Plan and rules: docs/plans/plan_round29.md (fixed before any test row).
# --------------------------------------------------------------------------
FAIR_DEFAULT = {"samples": [1390, 1440], "L": 1000, "budget": 800, "max_new": 20, "plan_new": 90, "max_steps": 5,
                "length": 131072, "budget_s": 15000}


@torch.no_grad()
def stage_fair(ctx):
    """Round 29: oprm (published OPRM, L=1000, Error filter, its prompt; Round 25B code), auto_sb (Round 28 code path),
    sb_matched (ONE sentence BM25+PRF search for the whole question with budget 800 x k, k = auto_sb's step count),
    sb_once (800 tokens). Primary score: of_scores(st_clean(raw)) for every arm; <arm>_rawf1 = F1 on the raw output.
    <arm>_s = selection + read + answer seconds (auto_sb includes the split)."""
    import hashlib
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**FAIR_DEFAULT, **(getattr(ctx, "fair", None) or {})}
    data = load_dataset(MH_DEFAULT["dataset"], revision=MH_REV, split="validation")
    train = load_dataset(MH_DEFAULT["dataset"], revision=MH_REV, split="train")
    pool = mh_pool(train)
    shots = []
    for i in AUTO_SHOTS:
        dd = train[i]["question_decomposition"]
        shots.append((train[i]["question"], [st_question(d["question"], [f"#{k + 1}" for k in range(len(dd))]) for d in dd]))
    order, nl, clock = mh_split(data, 23), R.enc(tok, "\n"), time.perf_counter
    arms = ["oprm", "auto_sb", "sb_matched", "sb_once"]
    t0, rows = clock(), []
    for pos in range(*T["samples"]):
        if clock() - t0 > T["budget_s"]:
            print(f"[fair] time budget reached after {len(rows)} samples", flush=True)
            break
        tp, j = clock(), order[pos]
        r0 = data[j]
        answers = [r0["answer"]] + list(r0.get("answer_aliases") or [])
        man = mh_manifest(tok, r0, pool, T["length"], j)
        _, body, _, para = mh_render(tok, r0, man, False)
        qs = r0["question"].strip()
        dec = r0["question_decomposition"]
        gold = [(p["s"], p["e"]) for p in para if p["gold"]]
        row = {"task": "fair", "sample": pos, "index": j, "id": r0["id"], "hops": len(dec), "answers": answers,
               "question": qs, "true_steps": [d["answer"] for d in dec],
               "book_sha": hashlib.sha1(json.dumps([[m[0], m[1]] for m in man]).encode()).hexdigest()[:16]}

        def put(a, raw, sec, ntok, spans):
            sc = of_scores(st_clean(raw), answers)
            row[a], row[a + "_em"], row[a + "_rawf1"] = sc["f1"], sc["em"], of_scores(raw, answers)["f1"]
            row[a + "_s"], row[a + "_tokens"] = sec, ntok
            row[a + "_touch"] = [any(u < e_ and v > s_ for u, v in spans) for s_, e_ in gold]
            txt = lb_norm(" ".join(tok.decode(body[u:v]) for u, v in spans))
            row[a + "_has"] = any(lb_norm(x) and lb_norm(x) in txt for x in answers)

        # OPRM as published (Round 25B call, only the chosen chunk decoded)
        tc = clock()
        pre_i, q_i = of_prompt(tok, qs, idk=True)
        out, dg = oprm_f(model, tok, pre_i, body, q_i, T["L"], True, T["max_new"], "chosen")
        put("oprm", out, clock() - tc, T["L"], [dg["spans"][dg["chosen"]]])
        row["oprm_out"], row["oprm_chosen"], row["oprm_err"] = out, dg["chosen"], dg["n_error"]
        del out, dg
        torch.cuda.empty_cache()

        tc = clock()
        _, starts, ends = _sentences(tok, body)
        sp = list(zip(starts, ends))
        sdoc = [bm25_terms(tok.decode(body[a:b])) for a, b in sp]
        idx_s = clock() - tc

        def ask(question, sel):
            pre, q = of_prompt(tok, question, idk=False)
            x = [t for a, b in sel for t in body[a:b] + nl]
            st_, _ = prefill(model, pre + x, len(pre) + len(x), None)
            h_, pkv_, _, _ = of_first(model, q, st_)
            return of_decode(model, tok, h_, pkv_, T["max_new"]), len(x)

        # auto_sb: Round 28 path (split, then per step a fresh 800-token search and an empty-state read)
        tc = clock()
        ids = R.enc(tok, au_prompt(shots, qs))
        st, _ = prefill(model, ids[:-1], len(ids) - 1, None)
        h, pkv, _, _ = of_first(model, ids[-1:], st)
        row["plan_raw"] = of_decode(model, tok, h, pkv, T["plan_new"])
        del st, h, pkv
        row["auto_subs"] = au_parse(row["plan_raw"], qs, T["max_steps"])
        row["plan_s"] = clock() - tc
        got, qq, raws, ntok, allsel = [], [], [], 0, []
        for sub in row["auto_subs"]:
            qk = au_fill(sub, got)
            sel = ob_fill(pa_prf(bm25_terms(qk), sdoc), sp, T["budget"], len(nl))
            assert sum(b - a + len(nl) for a, b in sel) <= T["budget"]
            raw, n = ask(qk, sel)
            raws.append(raw)
            got.append(st_clean(raw))
            qq.append(qk)
            ntok += n
            allsel += sel
        row["auto_sb_got"], row["auto_sb_q"], row["auto_sb_out"] = got, qq, raws
        put("auto_sb", raws[-1], idx_s + clock() - tc, ntok, allsel)

        k = len(row["auto_subs"])
        for a, bud in (("sb_matched", T["budget"] * k), ("sb_once", T["budget"])):
            tc = clock()
            sel = ob_fill(pa_prf(bm25_terms(qs), sdoc), sp, bud, len(nl))
            assert sum(b - a_ + len(nl) for a_, b in sel) <= bud
            raw, n = ask(qs, sel)
            put(a, raw, idx_s + clock() - tc, n, sel)
            row[a + "_out"], row[a + "_budget"] = raw, bud
        torch.cuda.empty_cache()
        row["wall_s"] = clock() - tp
        rows.append(row)
        log(ctx, "fair_row", **row)
        print(f"    [{len(rows)}] #{pos} ({row['hops']}hop, {k} auto steps, oprm {row['oprm_s']:.0f}s, "
              f"{row['wall_s']:.0f}s) done", flush=True)
    if rows:
        print(f"[fair] n={len(rows)} ({clock() - t0:.0f}s)", flush=True)
        log(ctx, "fair", n=len(rows), settings=T)


# --------------------------------------------------------------------------
# Round 30 (2026-12-20): OPRM as published on BABILong. Plan and rules: docs/plans/plan_round30.md (fixed before code).
# --------------------------------------------------------------------------
OB_DEFAULT = {"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa1"], "samples": [600, 650],
              "L": 1000, "max_new": 20, "budget_s": 40000}


def ob_score6(out, target):
    """Round 30 primary scorer for EVERY arm: the target among the first 6 words of the first non-empty line, after an
    'Answer:'/'Response:' prefix is removed (OPRM's prompt invites 'Mary is in the bathroom'; babi_ok reads 3 words)."""
    import re
    line = next((ln for ln in out.split("\n") if ln.strip()), "")
    line = re.sub(r"^\s*(answer|response)\s*:\s*", "", line, flags=re.I)
    return int(target.lower() in re.findall(r"[a-z]+", line.lower())[:6])


@torch.no_grad()
def stage_oprmbabi(ctx):
    """Round 30: OPRM as published (Round 25B call: their LongBench QA prompt with the Error sentence, L=1000 chunks
    padded, first-token entropy over non-Error chunks, only the chosen chunk decoded, 20 tokens) on BABILong-1k.
    Logs oprm_pub (ob_score6), oprm_pub_ok3 (babi_ok), the raw output, chosen chunk, Error count, seconds."""
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**OB_DEFAULT, **(getattr(ctx, "oprmbabi", None) or {})}
    t_start = time.perf_counter()
    for task in T["tasks"]:
        data = load_dataset(T["dataset"], T["config"], split=task)
        rows = []
        for j in range(*T["samples"]):
            if time.perf_counter() - t_start > T["budget_s"]:
                print(f"[oprmbabi] time budget reached after {len(rows)} samples", flush=True)
                break
            tp, r0 = time.perf_counter(), data[j]
            body = R.enc(tok, r0["input"].strip())
            pre, q = of_prompt(tok, r0["question"].strip(), idk=True)
            out, dg = oprm_f(model, tok, pre, body, q, T["L"], True, T["max_new"], "chosen")
            row = {"task": task, "sample": j, "target": r0["target"], "question": r0["question"], "length": len(body),
                   "oprm_pub": ob_score6(out, r0["target"]), "oprm_pub_ok3": babi_ok(out, r0["target"]),
                   "oprm_pub_out": out, "oprm_pub_chosen": dg["chosen"], "oprm_pub_n": dg["n_chunks"],
                   "oprm_pub_err": dg["n_error"], "oprm_pub_s": time.perf_counter() - tp}
            rows.append(row)
            log(ctx, "oprmbabi_row", **row)
            print(f"    [{len(rows)}] {task} #{j} want {r0['target']!r} got {out.strip()[:40]!r} -> {row['oprm_pub']} "
                  f"(err {dg['n_error']}/{dg['n_chunks']}, {row['oprm_pub_s']:.0f}s)", flush=True)
            torch.cuda.empty_cache()
        if rows:
            print(f"[oprmbabi] {task} n={len(rows)} acc {sum(r['oprm_pub'] for r in rows) / len(rows):.2f}", flush=True)
            log(ctx, "oprmbabi", task=task, n=len(rows), settings=T)


# --------------------------------------------------------------------------
# Round 24 (2026-12-14): role-probe feasibility. Plan and go/stop rule: docs/plans/plan_round24.md (fixed before code).
# --------------------------------------------------------------------------
RP_LAYERS = (4, 8, 12, 16, 20, 24, 28, 31)


def rp_f1(y, p):
    """F1 of the positive class (y, p: 0/1 sequences)."""
    tp = sum(1 for a, b in zip(y, p) if a and b)
    fp = sum(1 for a, b in zip(y, p) if (not a) and b)
    fn = sum(1 for a, b in zip(y, p) if a and (not b))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def rp_proto_fit(X, y):
    """No-gradient tagger: standardise with the fit statistics, then the positive and negative class means."""
    import numpy as np
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    yb = np.asarray(y, bool)
    return mu, sd, Z[yb].mean(0), Z[~yb].mean(0)


def rp_proto_predict(m, X):
    import numpy as np
    mu, sd, cp, cn = m
    Z = (X - mu) / sd
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    return (Z @ (cp / np.linalg.norm(cp)) > Z @ (cn / np.linalg.norm(cn))).astype(int)


def rp_logreg_fit(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    return sc, LogisticRegression(C=1.0, class_weight="balanced", max_iter=500).fit(sc.transform(X), y)


def rp_logreg_predict(m, X):
    sc, lr = m
    return lr.predict(sc.transform(X)).astype(int)


@torch.no_grad()
def rp_vectors(model, ids_list, prefix=None):
    """Residual-stream output of RP_LAYERS at given token positions. ids_list: [(ids, positions)]. With prefix, each
    paragraph is read after the prefix tokens (one fresh read per paragraph). Returns {layer: float16 array [N, D]}."""
    import numpy as np
    blocks = model.model.layers
    grab, out = {}, {li: [] for li in RP_LAYERS}

    def hook(li):
        def fn(mod, args, res):
            h = res[0] if isinstance(res, tuple) else res
            grab[li] = h[0]
        return fn
    hs = [blocks[li].register_forward_hook(hook(li)) for li in RP_LAYERS]
    try:
        for ids, pos in ids_list:
            off = len(prefix) if prefix else 0
            R.reset()
            model.model(input_ids=torch.tensor([(prefix or []) + ids], device="cuda:0"), use_cache=False)
            for li in RP_LAYERS:
                out[li].append(grab[li][[off + p for p in pos]].float().cpu().numpy().astype(np.float16))
            grab.clear()
    finally:
        for h in hs:
            h.remove()
        R.reset()
    return {li: np.concatenate(v) for li, v in out.items()}


def stage_roleprobe(ctx):
    """Round 24 feasibility: can the frozen reader's own token vectors tag NAME / SUBJ / OBJ / VERB (silver spaCy
    labels), with no gradient (proto) or a small trained probe (logreg), on lower-cased text and inside a long read?
    Data, controls and the rule: roleprobe_data.json (tools/stats/make_roleprobe_data.py), docs/plans/plan_round24.md."""
    import numpy as np
    model, tok = ctx.model, ctx.tok
    T = {"data": "roleprobe_data.json", "quick": 0, **(getattr(ctx, "roleprobe", None) or {})}
    D = json.load(open(T["data"], encoding="utf-8"))
    fit, test, labels = D["fit"], D["test"], D["labels"]
    if T["quick"]:
        fit, test = fit[:T["quick"]], test[:T["quick"]]
    for p in fit[:5] + test[:5]:     # the embedded ids must match this tokenizer
        assert R.enc(tok, p["text"]) == p["orig"]["ids"] and R.enc(tok, p["text"].lower()) == p["lower"]["ids"]
    t0 = time.perf_counter()
    Y = lambda S: {lab: [w[lab] for p in S for w in p["words"]] for lab in labels}
    yf, yt = Y(fit), Y(test)
    V = {"fit": rp_vectors(model, [(p["orig"]["ids"], p["orig"]["tok"]) for p in fit]),
         "test_orig": rp_vectors(model, [(p["orig"]["ids"], p["orig"]["tok"]) for p in test]),
         "test_lower": rp_vectors(model, [(p["lower"]["ids"], p["lower"]["tok"]) for p in test]),
         "test_deep": rp_vectors(model, [(p["orig"]["ids"], p["orig"]["tok"]) for p in test], D["prefix_ids"])}
    print(f"[roleprobe] vectors: fit {len(yf[labels[0]])} words, test {len(yt[labels[0]])} words, "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
    # layer choice on a fixed 20% of FIT paragraphs (every 5th paragraph), original case, short read
    cut = np.concatenate([[k % 5 == 4] * len(p["words"]) for k, p in enumerate(fit)]).astype(bool)
    taggers = {"proto": (rp_proto_fit, rp_proto_predict), "logreg": (rp_logreg_fit, rp_logreg_predict)}
    res = {"controls": D["controls"], "n_fit_words": len(yf[labels[0]]), "n_test_words": len(yt[labels[0]]),
           "n_fit_paragraphs": len(fit), "n_test_paragraphs": len(test), "layers": list(RP_LAYERS)}
    for lab in labels:
        y = np.asarray(yf[lab])
        for tg, (fitf, pred) in taggers.items():
            sel = {}
            for li in RP_LAYERS:
                X = V["fit"][li].astype(np.float32)
                m = fitf(X[~cut], y[~cut])
                sel[li] = rp_f1(y[cut], pred(m, X[cut]))
            best = max(RP_LAYERS, key=lambda li: sel[li])
            m = fitf(V["fit"][best].astype(np.float32), y)
            r = {"layer": best, "select_f1": {str(k): round(v, 4) for k, v in sel.items()}}
            for cond in ("test_orig", "test_lower", "test_deep"):
                r[cond] = round(rp_f1(yt[lab], pred(m, V[cond][best].astype(np.float32))), 4)
            res[f"{lab}_{tg}"] = r
            print(f"  {lab:4s} {tg:6s} layer {best:2d}  orig {r['test_orig']:.3f}  lower {r['test_lower']:.3f}  "
                  f"deep {r['test_deep']:.3f}   (word identity {D['controls'][f'word_identity_{lab}']:.3f})", flush=True)
    for tg in taggers:
        g_ = {"name": res[f"NAME_{tg}"]["test_lower"] >= 0.80}
        for lab in ("SUBJ", "OBJ"):
            g_[lab.lower()] = (res[f"{lab}_{tg}"]["test_lower"] >= 0.70 and
                               res[f"{lab}_{tg}"]["test_lower"] >= D["controls"][f"word_identity_{lab}"] + 0.05)
        g_["deep"] = all(abs(res[f"{lab}_{tg}"]["test_deep"] - res[f"{lab}_{tg}"]["test_orig"]) <= 0.05
                         for lab in ("NAME", "SUBJ", "OBJ"))
        res[f"go_{tg}"] = {**g_, "all": all(g_.values())}
        print(f"  rule ({tg}): {g_} -> {'GO' if all(g_.values()) else 'no'}", flush=True)
    log(ctx, "roleprobe", **res, wall_s=time.perf_counter() - t0)


# --------------------------------------------------------------------------
# Round 31 (2026-12-21): short reads without splitting, and OPRM's clock batched / with stored states.
# Plan and rules: docs/plans/plan_round31.md (fixed before code).
# --------------------------------------------------------------------------
SH_DEFAULT = {"samples": [1790, 1990], "budget": 800, "max_new": 20, "plan_new": 90, "max_steps": 5,
              "length": 131072, "budget_s": 36000}


def sh_groups(order, spans, budget, nl_len, k):
    """k disjoint selections along one ranking: group 1 = ob_fill(order), group 2 = ob_fill(rest), ... (book order)."""
    left, out = list(order), []
    for _ in range(k):
        sel = ob_fill(left, spans, budget, nl_len)
        used = set(sel)
        left = [i for i in left if spans[i] not in used]
        out.append(sel)
    return out


# ---------------------------------------------------------------- sentence-vector links (Round 32, dev, 2026-12-26)
# The user's idea: no capital letters. Every sentence gets a vector from this same frozen model (read alone, lower-cased,
# mean of the last hidden states); sentences are linked by cosine similarity and followed in book order.
VL_DEFAULT = {"dataset": "RMT-team/babilong", "config": "128k", "tasks": ["qa1", "qa2", "qa3", "qa4", "qa5"],
              "samples": [0, 10], "bs": 64, "max_len": 96, "H": 8, "K": 32, "last": 3, "cap": 16, "max_new": 5,
              "budget_s": 9000, "grid": {"H": [4, 8, 16], "K": [8, 32, 128]}}


def vl_vectors(model, tok, texts, pre, bs, max_len):
    """One vector per text (rows, on CPU): lower-cased, read from an empty state after the prefix ids, right-padded in
    length-sorted batches (the model is causal, so padding cannot change earlier outputs), mean over the text's own
    positions. Equal texts are read once. Centred on the mean vector and L2-normalised."""
    keys = [t.lower().strip() for t in texts]
    uniq = sorted(set(keys), key=len)
    ids = {k: (R.enc(tok, k) if k else [0])[:max_len] for k in uniq}      # the tokenizer fails on ""
    uniq.sort(key=lambda k: len(ids[k]))
    vec = {}
    for a in range(0, len(uniq), bs):
        part = uniq[a:a + bs]
        n = (max(len(ids[k]) for k in part) + 15) // 16 * 16          # few distinct shapes
        if a % (50 * bs) == 0:
            print(f"[vlink] vectors {a}/{len(uniq)} len {n} at {time.perf_counter():.0f}s", flush=True)
        h, _ = ot_run(model, [pre + ids[k] + [0] * (n - len(ids[k])) for k in part])
        for r, k in enumerate(part):
            vec[k] = h[r, len(pre):len(pre) + len(ids[k])].float().mean(0).cpu()
    v = torch.stack([vec[k] for k in keys])
    v = v - v.mean(0)
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def vl_link(v, qv, H, K, last, cap, forward):
    """Sentence indices (book order). Hits: the H sentences closest to the question. From every hit, among its K closest
    sentences (forward: only later ones), keep the `last` latest in the book. Return the latest `cap` of hits + links."""
    n = v.shape[0]
    hits = torch.topk(v @ qv, min(H, n)).indices.tolist()
    pick = set(hits)
    for i in hits:
        s = v @ v[i]
        s[i] = -2.0
        if forward:
            s[:i + 1] = -2.0
        tk = torch.topk(s, min(K, n))
        near = [j for j, x in zip(tk.indices.tolist(), tk.values.tolist()) if x > -2.0]
        pick.update(sorted(near)[-last:])
    return sorted(pick)[-cap:]


def vl_selfcheck(model, tok):
    """Stops the job before any question if the linking rule or the batched vectors are wrong."""
    v = torch.tensor([[0., 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, .1], [.9, .1, 0], [.8, .2, 0]])
    v = v / v.norm(dim=-1, keepdim=True)
    qv = torch.tensor([1., 0, 0])
    assert vl_link(v, qv, 1, 2, 3, 16, False) == [1, 4, 5]
    assert vl_link(v, qv, 1, 2, 1, 16, False) == [1, 5]
    assert vl_link(v, qv, 1, 2, 3, 2, False) == [4, 5]
    assert min(vl_link(v.flip(0), qv, 1, 2, 3, 16, True)) >= int(torch.argmax(v.flip(0) @ qv))
    t = ["Mary went to the garden.", "The sea was grey and the wind rose over the long pier that night.", "\n"]
    one, many = [vl_vectors(model, tok, t, R.prefix(tok), bs, 96) for bs in (1, 3)]
    cos = (one * many).sum(-1)
    print(f"[vlink] selfcheck: batched vs single cosine {[round(float(c), 4) for c in cos]}", flush=True)
    assert float(cos[:2].min()) > 0.99


def stage_vlink(ctx):
    """Round 32 (development, samples already used): accuracy of sentence-vector selection with and without links,
    against keyword search taking the same number of sentences; chain recall for a grid of link settings (no reads)."""
    import re
    from datasets import load_dataset
    model, tok = ctx.model, ctx.tok
    T = {**VL_DEFAULT, **(getattr(ctx, "vlink", None) or {})}
    names_re = re.compile(r"\b(" + "|".join(NAMES) + r")\b")
    vl_selfcheck(model, tok)
    nl, t_start = R.enc(tok, "\n"), time.perf_counter()
    rows = []
    for j in range(*T["samples"]):                        # tasks interleaved: a time cap keeps them balanced
        if time.perf_counter() - t_start > T["budget_s"]:
            break
        for task in T["tasks"]:
            r0 = load_dataset(T["dataset"], T["config"], split=task)[j]
            tp = time.perf_counter()
            pre, body, q = babi_prompt(tok, r0)
            qs = r0["question"].strip()
            sid, starts, ends = _sentences(tok, body)
            texts = [tok.decode(body[s:e]) for s, e in zip(starts, ends)]
            v = vl_vectors(model, tok, texts + [qs], R.prefix(tok), T["bs"], T["max_len"])
            v, qv = v[:-1], v[-1]
            t_vec = time.perf_counter() - tp
            docs = [bm25_terms(t) for t in texts]
            qt = bm25_terms(qs)
            o1 = bm25_rank(qt, docs)
            o2 = bm25_rank(qt + [w for i in o1[:3] for w in docs[i]], docs)
            sel = {"kw": sorted(o2[:T["cap"]]),
                   "vec": sorted(torch.topk(v @ qv, min(T["cap"], len(texts))).indices.tolist()),
                   "vlink": vl_link(v, qv, T["H"], T["K"], T["last"], T["cap"], False),
                   "vfwd": vl_link(v, qv, T["H"], T["K"], T["last"], T["cap"], True)}
            row = {"task": task, "sample": j, "target": r0["target"], "question": qs, "n_sent": len(texts),
                   "vec_s": t_vec}
            named = [(k, t) for k, t in enumerate(texts) if names_re.search(t)]
            ch = babi_chain(named, qs, r0["target"])
            row["chain_ok"] = ch is not None
            if ch is not None:
                need = set(ch[0])
                order = torch.argsort(v @ qv, descending=True).tolist()
                row["chain_rank_vec"] = [order.index(k) for k in sorted(need)]
                row["chain_rank_kw"] = [o2.index(k) if k in o2 else len(texts) for k in sorted(need)]
                row["grid"] = {f"H{h}_K{k}_{'fwd' if f else 'any'}":
                               need <= set(vl_link(v, qv, h, k, T["last"], T["cap"], f))
                               for h in T["grid"]["H"] for k in T["grid"]["K"] for f in (False, True)}
            for c, ks in sel.items():
                ids = []
                for k in ks:
                    ids += body[starts[k]:ends[k]] + nl
                _, _, cs = R.run_segment(model, pre + ids, {})
                _, t = qa_ent(model, q, cs, T["max_new"])
                row[c + "_out"] = tok.decode(t)
                row[c] = babi_ok(row[c + "_out"], r0["target"])
                row["chain_" + c] = bool(ch is not None and set(ch[0]) <= set(ks))
                row[c + "_tokens"] = len(ids)
            row["sel"], row["wall_s"] = sel, time.perf_counter() - tp
            rows.append(row)
            log(ctx, "vlink_row", **row)
            torch.cuda.empty_cache()
            print(f"    [{len(rows)}] {task} #{j} want {r0['target']!r} ({row['wall_s']:.0f}s, vectors {t_vec:.0f}s) "
                  + " ".join(f"{c}={row[c]}/{int(row['chain_' + c])}" for c in sel), flush=True)
        for c in ("kw", "vec", "vlink", "vfwd"):
            print(f"[vlink] so far n={len(rows)} {c}: acc {sum(r[c] for r in rows) / len(rows):.2f}", flush=True)


def mu_setup(tok):
    """MuSiQue dev/train as in stage_fair: (data, order, pool, 4-shot examples)."""
    from datasets import load_dataset
    data = load_dataset(MH_DEFAULT["dataset"], revision=MH_REV, split="validation")
    train = load_dataset(MH_DEFAULT["dataset"], revision=MH_REV, split="train")
    shots = []
    for i in AUTO_SHOTS:
        dd = train[i]["question_decomposition"]
        shots.append((train[i]["question"], [st_question(d["question"], [f"#{k + 1}" for k in range(len(dd))]) for d in dd]))
    return data, mh_split(data, 23), mh_pool(train), shots


@torch.no_grad()
def stage_short(ctx):
    """Round 31 A: auto_sb (Rounds 28/29) vs k separate 800-token reads of the WHOLE question (sb_multi: our prompt,
    lowest entropy; sb_multi_err: OPRM's prompt, Error filter and entropy). sb_once = read 1 of sb_multi."""
    model, tok = ctx.model, ctx.tok
    T = {**SH_DEFAULT, **(getattr(ctx, "short", None) or {})}
    data, order, pool, shots = mu_setup(tok)
    nl, clock = R.enc(tok, "\n"), time.perf_counter
    t0, rows = clock(), []
    for pos in range(*T["samples"]):
        if clock() - t0 > T["budget_s"]:
            print(f"[short] time budget reached after {len(rows)} samples", flush=True)
            break
        tp, j = clock(), order[pos]
        r0 = data[j]
        answers = [r0["answer"]] + list(r0.get("answer_aliases") or [])
        man = mh_manifest(tok, r0, pool, T["length"], j)
        _, body, _, _ = mh_render(tok, r0, man, False)
        qs = r0["question"].strip()
        row = {"task": "short", "sample": pos, "index": j, "id": r0["id"], "hops": len(r0["question_decomposition"]),
               "answers": answers, "question": qs}
        tc = clock()
        _, starts, ends = _sentences(tok, body)
        sp = list(zip(starts, ends))
        sdoc = [bm25_terms(tok.decode(body[a:b])) for a, b in sp]
        row["idx_s"] = clock() - tc

        def ask(question, sel, idk):
            pre, q = of_prompt(tok, question, idk=idk)
            x = [t for a, b in sel for t in body[a:b] + nl]
            st_, _ = prefill(model, pre + x, len(pre) + len(x), None)
            h_, pkv_, e_, f_ = of_first(model, q, st_)
            return of_decode(model, tok, h_, pkv_, T["max_new"]), e_, f_, len(x)

        def put(a, raw, sec, n):
            sc = of_scores(st_clean(raw), answers)
            row[a], row[a + "_em"], row[a + "_out"], row[a + "_s"], row[a + "_tokens"] = sc["f1"], sc["em"], raw, sec, n

        # auto_sb: stage_fair's path
        tc = clock()
        ids = R.enc(tok, au_prompt(shots, qs))
        st, _ = prefill(model, ids[:-1], len(ids) - 1, None)
        h, pkv, _, _ = of_first(model, ids[-1:], st)
        row["plan_raw"] = of_decode(model, tok, h, pkv, T["plan_new"])
        del st, h, pkv
        subs = row["auto_subs"] = au_parse(row["plan_raw"], qs, T["max_steps"])
        row["plan_s"] = clock() - tc
        got, raws, n = [], [], 0
        for sub in subs:
            qk = au_fill(sub, got)
            raw, _, _, m = ask(qk, ob_fill(pa_prf(bm25_terms(qk), sdoc), sp, T["budget"], len(nl)), False)
            raws.append(raw)
            got.append(st_clean(raw))
            n += m
        row["auto_sb_raws"] = raws
        put("auto_sb", raws[-1], clock() - tc, n)

        k = len(subs)
        tc = clock()
        groups = sh_groups(pa_prf(bm25_terms(qs), sdoc), sp, T["budget"], len(nl), k)
        assert all(sum(b - a + len(nl) for a, b in g) <= T["budget"] for g in groups)
        for a, idk in (("sb_multi", False), ("sb_multi_err", True)):
            tc = clock()
            reads = [ask(qs, g, idk) for g in groups]
            best, kept = of_select([r[2] for r in reads], [r[1] for r in reads], idk)
            put(a, reads[best][0], clock() - tc, sum(r[3] for r in reads))
            row[a + "_best"], row[a + "_kept"] = best, len(kept)
            row[a + "_raws"], row[a + "_ents"] = [r[0] for r in reads], [round(r[1], 4) for r in reads]
            row[a + "_oracle"] = max(of_scores(st_clean(r[0]), answers)["f1"] for r in reads)
            if not idk:
                put("sb_once", reads[0][0], 0.0, reads[0][3])
        torch.cuda.empty_cache()
        row["wall_s"] = clock() - tp
        rows.append(row)
        log(ctx, "short_row", **row)
        print(f"    [{len(rows)}] #{pos} ({row['hops']}hop, k={k}, {row['wall_s']:.0f}s) done", flush=True)
    print(f"[short] n={len(rows)} ({clock() - t0:.0f}s)", flush=True)
    log(ctx, "short", n=len(rows), settings=T)


OT_DEFAULT = {"sweep": [1390, 1393], "samples": [1393, 1403], "sizes": [4, 8, 16, 32], "L": 1000, "budget": 800,
              "max_new": 20, "plan_new": 90, "max_steps": 5, "length": 131072, "budget_s": 20000, "query_sizes": [32, 64, 131]}


def ot_sync():
    for d in range(torch.cuda.device_count()):
        torch.cuda.synchronize(d)


def ot_run(model, batch, init=None):
    """R.run_segment for a batch of equal-length id lists; init states carry the batch in dimension 0."""
    P.states, P.init = {}, dict(init or {})
    out = model.model(input_ids=torch.tensor(batch, device="cuda:0"), use_cache=True)
    P.init = {}
    st = dict(P.states)
    assert all(v.shape[0] == len(batch) for v in st.values())
    return out.last_hidden_state, st


def ot_first(model, q, st, n):
    """of_first for a batch of n states: (first-token log2 entropies, argmax first tokens)."""
    h, _ = ot_run(model, [q] * n, st)
    lg = model.lm_head(h[:, -1]).float()
    p = torch.softmax(lg, -1)
    e = -(torch.where(p > 0, p * torch.log2(p), torch.zeros_like(p))).sum(-1)
    return e.tolist(), lg.argmax(-1).tolist()


def ot_decode(model, tok, h, pkv, max_new, stop):
    """of_decode that also ends once stop(text so far) is true."""
    toks = []
    for _ in range(max_new):
        nxt = model.lm_head(h[:, -1:]).argmax(-1)
        if int(nxt) == OF_EOS:
            break
        toks.append(int(nxt))
        if stop(tok.decode(toks)):
            break
        out = model.model(input_ids=nxt.to("cuda:0"), past_key_values=pkv, use_cache=True)
        h, pkv = out.last_hidden_state, out.past_key_values
    return tok.decode(toks)


def ot_line_done(t):
    """A non-empty line has ended: st_clean reads no further."""
    return "\n" in t and bool(st_clean(t.rsplit("\n", 1)[0]))


def ot_plan_done(max_steps):
    """The numbered list has ended (a complete line that is not the next number) or max_steps lines are complete."""
    def f(t):
        lines = ("1." + t).split("\n")[:-1]
        if not lines:
            return False
        subs = au_parse("\n".join(lines)[2:], "", max_steps)
        return len(subs) == max_steps or len(subs) < len(lines)
    return f


def ot_oprm(model, tok, pre, ctx_ids, q, L, B, max_new, cache=None):
    """OPRM as published with chunks read in batches of B. cache: list of (n, states) from ot_build, then only the query
    is read. The chosen chunk's state is kept and only the query is repeated for decoding. Returns (text, diag)."""
    spans = of_chunks(len(ctx_ids), L)
    firsts, ents, best, zero, s, c = [], [], None, None, 0, 0
    ph = {"prefill": 0.0, "query": 0.0}
    while s < len(spans):
        t = time.perf_counter()
        if cache is None:
            part = spans[s:s + B]
            _, st = ot_run(model, [pre + ctx_ids[a:b] + [OF_PAD] * (L - (b - a)) for a, b in part])
            n = len(part)
            ot_sync()
        else:
            n, st = cache[c]
        t, ph["prefill"] = time.perf_counter(), ph["prefill"] + time.perf_counter() - t
        e, f = ot_first(model, q, st, n)
        ph["query"] += time.perf_counter() - t
        for i in range(n):
            k = s + i
            if k == 0:
                zero = {x: v[:1].clone() for x, v in st.items()}
            if f[i] not in OF_IDK and (best is None or e[i] < best[0]):
                best = (e[i], k, {x: v[i:i + 1].clone() for x, v in st.items()})
        firsts += f
        ents += e
        s, c = s + n, c + 1
        del st
    ch, kept = of_select(firsts, ents, True)
    assert ch == (best[1] if best else 0)
    h, pkv, _, _ = of_first(model, q, best[2] if best else zero)
    return ot_decode(model, tok, h, pkv, max_new, ot_line_done), {"chosen": ch, "ents": ents, "firsts": firsts, "n": len(spans),
                                                                      "phases": ph}


def ot_build(model, pre, ctx_ids, L, B):
    """States after every chunk, kept on the GPUs in batches of B."""
    spans, out = of_chunks(len(ctx_ids), L), []
    for s in range(0, len(spans), B):
        part = spans[s:s + B]
        _, st = ot_run(model, [pre + ctx_ids[a:b] + [OF_PAD] * (L - (b - a)) for a, b in part])
        out.append((len(part), st))
    return out


def ot_merge(cache, B):
    """Regroup stored states into batches of about B chunks (whole build batches are joined; the input list is emptied)."""
    out = []
    while cache:
        part, n = [], 0
        while cache and (not part or n + cache[0][0] <= B):
            part.append(cache.pop(0))
            n += part[-1][0]
        out.append((n, {k: torch.cat([st[k] for _, st in part]) for k in part[0][1]} if len(part) > 1 else part[0][1]))
        del part
    return out


@torch.no_grad()
def stage_optime(ctx):
    """Round 31 B: seconds for OPRM sequential / batched / with stored states and for the split re-read (plain and
    with early stop). No scores are printed; outputs are logged."""
    model, tok = ctx.model, ctx.tok
    T = {**OT_DEFAULT, **(getattr(ctx, "optime", None) or {})}
    data, order, pool, shots = mu_setup(tok)
    nl, clock, t0 = R.enc(tok, "\n"), time.perf_counter, time.perf_counter()

    def timed(fn):
        torch.cuda.empty_cache()
        ot_sync()
        t = clock()
        out = fn()
        ot_sync()
        return out, clock() - t

    def book(pos):
        j = order[pos]
        r0 = data[j]
        _, body, _, _ = mh_render(tok, r0, mh_manifest(tok, r0, pool, T["length"], j), False)
        return r0["question"].strip(), body

    log(ctx, "optime_env", gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        devices={k: str(v) for k, v in (getattr(model, "hf_device_map", None) or {}).items()})
    w = [OF_PAD] * (T["L"] + 40)
    ot_run(model, [w])                                       # warm-up, not timed
    sec = {}
    for pos in range(*T["sweep"]):
        qs, body = book(pos)
        pre, q = of_prompt(tok, qs, idk=True)
        for B in list(T["sizes"]):
            for d in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(d)
            try:
                (_, dg), s = timed(lambda: ot_oprm(model, tok, pre, body, q, T["L"], B, T["max_new"]))
            except torch.cuda.OutOfMemoryError:
                T["sizes"] = [x for x in T["sizes"] if x < B]
                P.init = {}
                print(f"[optime] batch {B}: out of memory", flush=True)
                log(ctx, "optime_oom", sample=pos, batch=B)
                break
            gb = [round(torch.cuda.max_memory_allocated(d) / 2 ** 30, 2) for d in range(torch.cuda.device_count())]
            sec.setdefault(B, []).append(s)
            log(ctx, "optime_sweep", sample=pos, batch=B, s=s, chosen=dg["chosen"], n=dg["n"], peak_gb=gb)
            print(f"[optime] #{pos} batch {B}: {s:.1f}s, peak GB {gb}", flush=True)
    B = min((b for b in sec if b in T["sizes"]), key=lambda b: sum(sec[b]) / len(sec[b]))
    print(f"[optime] fastest batch size: {B}", flush=True)
    n = 0
    for pos in range(*T["samples"]):
        if clock() - t0 > T["budget_s"]:
            print(f"[optime] time budget reached after {n} samples", flush=True)
            break
        qs, body = book(pos)
        pre, q = of_prompt(tok, qs, idk=True)
        row = {"sample": pos, "batch": B, "question": qs, "q_tokens": len(q), "pre_tokens": len(pre), "body_tokens": len(body)}
        (o1, d1), row["seq_s"] = timed(lambda: oprm_f(model, tok, pre, body, q, T["L"], True, T["max_new"], "chosen"))
        (o2, d2), row["batch_s"] = timed(lambda: ot_oprm(model, tok, pre, body, q, T["L"], B, T["max_new"]))
        cache, row["build_s"] = timed(lambda: ot_build(model, pre, body, T["L"], B))
        row["cache_gb"] = sum(v.numel() * v.element_size() for _, st in cache for v in st.values()) / 2 ** 30
        row["phases"], row["query"] = d2["phases"], {}
        for qb in [B] + [x for x in T["query_sizes"] if x > B]:   # stored states read in larger and larger batches
            try:
                if qb > B:
                    cache = ot_merge(cache, qb)
                timed(lambda: ot_first(model, q, cache[0][1], cache[0][0]))     # this shape once untimed (kernel tuning)
                (o3, d3), s = timed(lambda: ot_oprm(model, tok, pre, body, q, T["L"], B, T["max_new"], cache))
            except torch.cuda.OutOfMemoryError:
                P.init = {}
                log(ctx, "optime_oom", sample=pos, query_batch=qb)
                break
            row["query"][str(qb)] = s
            row.setdefault("query_chosen", []).append(d3["chosen"])
        cache = None
        row["query_s"] = min(row["query"].values())
        row["ent_diff"] = max(abs(a - b) for a, b in zip(d1["ents_raw"], d2["ents"]))
        row["chosen"] = [d1["chosen"], d2["chosen"]] + row.pop("query_chosen")
        row["oprm_out"] = [o1, o2, o3]

        def index():
            _, starts, ends = _sentences(tok, body)
            sp = list(zip(starts, ends))
            return sp, [bm25_terms(tok.decode(body[a:b])) for a, b in sp]

        (sp, sdoc), row["index_s"] = timed(index)

        def split(early):
            tc = clock()
            ids = R.enc(tok, au_prompt(shots, qs))
            st, _ = prefill(model, ids[:-1], len(ids) - 1, None)
            h, pkv, _, _ = of_first(model, ids[-1:], st)
            stop = ot_plan_done(T["max_steps"]) if early else (lambda t: False)
            plan = ot_decode(model, tok, h, pkv, T["plan_new"], stop)
            subs = au_parse(plan, qs, T["max_steps"])
            ps, got, ntok = clock() - tc, [], len(ids)
            for sub in subs:
                qk = au_fill(sub, got)
                pr, qq = of_prompt(tok, qk, idk=False)
                x = [t for a, b in ob_fill(pa_prf(bm25_terms(qk), sdoc), sp, T["budget"], len(nl)) for t in body[a:b] + nl]
                st, _ = prefill(model, pr + x, len(pr) + len(x), None)
                h, pkv, _, _ = of_first(model, qq, st)
                got.append(st_clean(ot_decode(model, tok, h, pkv, T["max_new"], ot_line_done if early else (lambda t: False))))
                ntok += len(pr) + len(x) + len(qq)
            return subs, got, ps, ntok

        (s1, g1, p1, nt), row["split_s"] = timed(lambda: split(False))
        (s2, g2, p2, _), row["split_es_s"] = timed(lambda: split(True))
        row.update(plan_s=p1, plan_es_s=p2, steps=len(s1), prefill_tokens=nt, same_steps=s1 == s2, same_answers=g1 == g2,
                   got=g1, got_es=g2)
        n += 1
        log(ctx, "optime_row", **row)
        print(f"    [{n}] #{pos} " + " ".join(f"{k} {row[k]:.1f}" for k in ("seq_s", "batch_s", "build_s", "query_s", "index_s",
              "split_s", "split_es_s")) + f" chosen {row['chosen']} same {row['same_steps']},{row['same_answers']}", flush=True)
    log(ctx, "optime", n=n, batch=B, settings=T)


STAGES = {"win_calib": stage_win_calib, "selftest": stage_selftest, "gate_calib": stage_gate_calib, "recall": stage_recall, "diag": stage_diag,
          "ppl": stage_ppl, "throughput": stage_throughput, "babi": stage_babi, "oprm": stage_oprm, "teamup": stage_teamup, "split": stage_split, "notes": stage_notes,
          "mab": stage_mab, "ruler": stage_ruler, "cost": stage_cost, "mfgold": stage_mfgold, "oprmsweep": stage_oprmsweep,
          "mhqa": stage_mhqa, "roleprobe": stage_roleprobe,
          "lbmus": stage_lbmus, "ofdev": stage_ofdev, "oftest": stage_oftest, "steps": stage_steps, "para": stage_para, "auto": stage_auto, "fair": stage_fair, "oprmbabi": stage_oprmbabi,
          "short": stage_short, "optime": stage_optime, "vlink": stage_vlink}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="selftest,gate_calib")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--all-layers", action="store_true",
                    help="collect anchors (and calibrate the gate) in all layers, not only the paged ones")
    ap.add_argument("--out", default="pager_rwkv7_out")
    ap.add_argument("--thresholds", help="json file with gate thresholds ({quantile: {layer: value}}) instead of gate_calib")
    ap.add_argument("--prompts", help='JSON list of [depth, i] passkey prompts for diag, e.g. "[[0.1, 0], [0.3, 2]]"')
    ap.add_argument("--diag", help='JSON overrides for diag, e.g. {"task": "multikey", "needles": 8, "length": 65536, '
                                   '"spacing": 4096, "conditions": [...], "control": [...]}')
    ap.add_argument("--throughput", help='JSON overrides for throughput, e.g. {"spacings": [2048, 4096], "keep_w": false}')
    ap.add_argument("--config", help='JSON pager config for ppl / throughput: {"opt": {...}, "q": 0.9, "gamma": 0.6}')
    ap.add_argument("--babi", help='JSON overrides for babi, e.g. {"tasks": ["qa1"], "samples": [0, 25], "oprm_chunks": [8192]}')
    ap.add_argument("--teamup", help='JSON overrides for teamup, e.g. {"config": "32k", "tasks": ["qa3"], "samples": [0, 50]}')
    ap.add_argument("--split", help='JSON overrides for split, e.g. {"config": "32k", "tasks": ["qa2"]}')
    ap.add_argument("--mab", help='JSON overrides for mab (MemoryAgentBench FactConsolidation), e.g. {"source_has": ["mh", "32k"]}')
    ap.add_argument("--notes", help='JSON overrides for notes, e.g. {"config": "32k", "tasks": ["qa2"]}')
    ap.add_argument("--ruler", help='JSON overrides for ruler, e.g. {"tasks": ["mv"], "length": 131072, "samples": [0, 25]}')
    ap.add_argument("--mfgold", help='JSON overrides for mfgold (Round 17c), e.g. {"tasks": ["qa3"], "samples": [0, 50]}')
    ap.add_argument("--cost", help='JSON overrides for cost, e.g. {"config": "128k", "tasks": ["qa2"], "samples": [0, 6]}')
    ap.add_argument("--oprmsweep", help='JSON overrides for oprmsweep (Round 21), e.g. {"tasks": ["qa3"], "chunks": [2048, 32768]}')
    ap.add_argument("--mhqa", help='JSON overrides for mhqa (Round 23, MuSiQue at 128K), e.g. {"samples": [0, 3], "lower": true}')
    ap.add_argument("--lbmus", help='JSON overrides for lbmus (Round 25 A2, OPRM on LongBench musique), e.g. {"samples": [0, 100]}')
    ap.add_argument("--steps", help='JSON overrides for steps (Round 26), e.g. {"samples": [400, 402]}')
    ap.add_argument("--para", help='JSON overrides for para (Round 27), e.g. {"samples": [940, 942]}')
    ap.add_argument("--auto", help='JSON overrides for auto (Round 28), e.g. {"samples": [400, 403]}')
    ap.add_argument("--fair", help='JSON overrides for fair (Round 29), e.g. {"samples": [400, 403]}')
    ap.add_argument("--oprmbabi", help='JSON overrides for oprmbabi (Round 30), e.g. {"tasks": ["qa1"], "samples": [0, 2]}')
    ap.add_argument("--vlink", help='JSON overrides for vlink (Round 32), e.g. {"samples": [0, 2]}')
    ap.add_argument("--short", help='JSON overrides for short (Round 31 A), e.g. {"samples": [400, 403]}')
    ap.add_argument("--optime", help='JSON overrides for optime (Round 31 B), e.g. {"samples": [401, 402]}')
    ap.add_argument("--oftest", help='JSON overrides for oftest (Round 25 Stage B), e.g. {"samples": [540, 590]}')
    ap.add_argument("--ofdev", help='JSON overrides for ofdev (Round 25 A3, OPRM as published at 128K), e.g. {"samples": [500, 510]}')
    ap.add_argument("--roleprobe", help='JSON overrides for roleprobe (Round 24 feasibility), e.g. {"quick": 4}')
    ap.add_argument("--oprm", help='JSON overrides for oprm, e.g. {"chunks": [8192, 32768]}')
    ap.add_argument("--spacing", type=int, help="anchor spacing for every stage (default 2048)")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    cfg = {k: ({**v, **QUICK.get(k, {})} if isinstance(v, dict) else v) if args.quick else v for k, v in CFG.items()}
    if args.spacing:
        cfg["spacing"] = args.spacing
    ctx = SimpleNamespace(args=args, cfg=cfg, log_path=os.path.join(args.out, "pager_rwkv7.jsonl"))
    t0 = time.perf_counter()
    ctx.model, ctx.tok, _ = R.load(args.model)
    ctx.n_layers = R.install(ctx.model)
    ctx.collect_layers = list(range(ctx.n_layers)) if args.all_layers else LAYERS
    ctx.thresholds = None      # set by gate_calib (or --thresholds); the gated conditions need it
    if args.thresholds:
        ctx.thresholds = json.load(open(args.thresholds))["thresholds"]
    ctx.prompts = json.loads(args.prompts) if args.prompts else None
    ctx.diag = json.loads(args.diag) if args.diag else None
    ctx.config = json.loads(args.config) if args.config else None
    ctx.throughput = json.loads(args.throughput) if args.throughput else None
    ctx.babi = json.loads(args.babi) if args.babi else None
    ctx.oprm = json.loads(args.oprm) if args.oprm else None
    ctx.teamup = json.loads(args.teamup) if args.teamup else None
    ctx.split = json.loads(args.split) if args.split else None
    ctx.notes = json.loads(args.notes) if args.notes else None
    ctx.mab = json.loads(args.mab) if args.mab else None
    ctx.ruler = json.loads(args.ruler) if args.ruler else None
    ctx.cost = json.loads(args.cost) if args.cost else None
    ctx.mfgold = json.loads(args.mfgold) if args.mfgold else None
    ctx.oprmsweep = json.loads(args.oprmsweep) if args.oprmsweep else None
    ctx.mhqa = json.loads(args.mhqa) if args.mhqa else None
    ctx.roleprobe = json.loads(args.roleprobe) if args.roleprobe else None
    ctx.lbmus = json.loads(args.lbmus) if args.lbmus else None
    ctx.ofdev = json.loads(args.ofdev) if args.ofdev else None
    ctx.oftest = json.loads(args.oftest) if args.oftest else None
    ctx.steps = json.loads(args.steps) if args.steps else None
    ctx.para = json.loads(args.para) if args.para else None
    ctx.auto = json.loads(args.auto) if args.auto else None
    ctx.fair = json.loads(args.fair) if args.fair else None
    ctx.oprmbabi = json.loads(args.oprmbabi) if args.oprmbabi else None
    ctx.short = json.loads(args.short) if args.short else None
    ctx.vlink = json.loads(args.vlink) if args.vlink else None
    ctx.optime = json.loads(args.optime) if args.optime else None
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
            if s in ("selftest", "gate_calib"):
                break
    print(f"\n[main] done. failed stages: {', '.join(failed) or 'none'}. log: {ctx.log_path}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
