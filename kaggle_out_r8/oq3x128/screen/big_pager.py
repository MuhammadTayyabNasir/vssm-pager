"""vSSM-Pager on the pretrained Gated DeltaNet 1.3B, training-free: block snapshots, triggers, routing, fusion.

The prefill runs in read blocks of R tokens. After each block, in every paged layer (the 17 middle +
long-memory layers; the probes showed the 7 local layers add nothing), a trigger decides whether the
layer's state becomes an anchor:
  fixed   every E blocks
  drift   ||S - S_last_anchor|| / ||S|| >= tau (mean over heads)              (the pilot's best)
  forget  the segment since the last anchor has decayed by at least exp(-lam): sum of log a (mean
          over heads) <= -lam                                                ("save before you forget")
tau and lam are calibrated on a needle-free haystack so that every trigger stores the same number of
anchors per layer as fixed (one per E * R tokens). Each anchor keeps a key sketch: the m keys of its
segment written with the most surprise, b * ||v - S_block_start k||, as in the pilot.

At read time each layer routes its query tokens: score_i = max over sketch keys of q . k, mean over
tokens and heads picks the top-k anchors; per token and head g = softmax(score / temperature); then
    y = S_t q + gamma * sum_i g_i RMSmatch(S_i q).
Fusion runs on the question and answer tokens (the oracle showed fusing from the needle onwards gives
the same recall); the ppl stage fuses every block, which is what a deployed pager would do.

Control: the same triggers run on the same prompt with the needle removed; fusing those anchors into the
real prompt measures what paging gives without any needle content.

    !cd /content/vssm_pager && python big_pager.py --stages selftest
    !cd /content/vssm_pager && python big_pager.py --stages calibrate,recall,ppl,summary
"""
import argparse
import json
import math
import os
import random
import sys
import time
import traceback
from collections import Counter
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from big_baseline import (DEFAULT_MODEL, KEY_WORDS, NOISE, VAR_NAMES, first_number, long_documents, make_config,
                          recall_sample)
from big_probe import (GROUPS, HEAD, QUERY, P, decode, ensure_model, features, mcnemar_p, passkey_prompt,
                       reset, rms_match, run_segment)
from logger import JSONLLogger, output_dir, read_jsonl, run_key

VERSION = 1
STOPWORDS = {"the", "a", "an", "of", "is", "in", "for", "to", "and", "what", "which", "it", "that", "this", "was", "are",
             "be", "on", "at", "by", "with", "as", "answer", "question"}   # never routing tokens
ALL_STAGES = ["selftest", "calibrate", "recall", "ppl", "gate_calib", "gate_eval", "summary"]
POLICIES = ("fixed", "drift", "forget")
CFG = {"block": 256, "layers": "mid_long", "gamma": 0.25, "top_k": 4, "sketch_keys": 16, "temperature": 0.1,
       "fixed_every": 4, "calib_len": 16384, "calib_iters": 14,
       "recall": {"lengths": [4096, 8192, 16384], "depths": [0.1, 0.3, 0.5, 0.7, 0.9], "per_depth": 8,
                  "max_new": 12},
       "ppl": {"ctx": 16384, "n_docs": 4, "bin": 2048},
       # perplexity fix: confidence-gated fusion and a gamma sweep, fixed policy only. Gate thresholds are
       # per-layer quantiles of the best router score on PG19 books 4-5 (perplexity is measured on 0-3).
       "gate": {"quantiles": [0.9, 0.99, 0.999], "calib_docs": [4, 5], "probe_prompts": 5,
                "variants": [[0.25, None], [0.1, None], [0.25, 0.9], [0.25, 0.99], [0.25, 0.999],
                             [0.5, 0.99], [0.5, 0.999]],
                "lengths": [8192, 16384]},
       "gate2": {"mode": "margin", "quantiles": [0.5, 0.9, 0.97], "calib_docs": [4, 5], "probe_prompts": 5,
                 "variants": [[0.25, 0.5], [0.25, 0.9], [0.25, 0.97], [0.5, 0.9], [0.5, 0.97]],
                 "lengths": [8192, 16384]},
       # the chosen configuration, fused through the whole prefill as a deployed pager would
       "verify": {"part": "gate2", "gamma": 0.5, "q": 0.9, "lengths": [8192, 16384]},
       # multi-key needle and variable tracking with the chosen gated fusion, every policy
       "multi": {"tasks": ["multikey", "vartrack"], "lengths": [2048, 4096, 8192, 16384], "per_depth": 8,
                 "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9},
       # key-conditioned retrieval, fixed policy, same prompts as "multi"; variants = (route, k, readout)
       "kc": {"cells": [["passkey", 16384], ["multikey", 8192], ["multikey", 16384], ["vartrack", 8192],
                        ["vartrack", 16384]], "per_depth": 8, "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9,
              "variants": [["mean", 4, "state"], ["max", 1, "state"], ["max", 1, "delta"], ["mean", 4, "delta"],
                           ["max", 2, "delta"]]},
       # contrastive (z-scored) routing; mean4_state / mean4_delta are in the kc results on the same prompts
       "kc2": {"cells": [["passkey", 16384], ["multikey", 8192], ["multikey", 16384], ["vartrack", 8192],
                         ["vartrack", 16384]], "per_depth": 8, "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9,
               "variants": [["z", 1, "state"], ["z", 1, "delta"], ["z", 2, "delta"], ["z", 4, "delta"]]},
       # routing without the prompt's first anchor (the rank-1 sink under max / z); compare with kc / kc2 rows
       "kc3": {"cells": [["passkey", 16384], ["multikey", 8192], ["multikey", 16384], ["vartrack", 8192],
                         ["vartrack", 16384]], "per_depth": 8, "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9,
               "variants": [["mean_nf", 4, "state"], ["mean_nf", 4, "delta"], ["max_nf", 1, "delta"],
                            ["z_nf", 1, "delta"], ["z_nf", 4, "delta"]]},
       # content-word routing: route on the question's rare tokens ("r") or the oracle key tokens ("o") only;
       # compare with the kc3 rows (mean_nf4_state)
       "kc4": {"cells": [["passkey", 16384], ["multikey", 8192], ["multikey", 16384], ["vartrack", 8192],
                         ["vartrack", 16384]], "per_depth": 8, "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9,
               "variants": [["rmean_nf", 4, "state"], ["rmax_nf", 1, "state"], ["rmean_nf", 4, "delta"],
                            ["omean_nf", 4, "state"], ["omax_nf", 1, "state"]]},
       # triggers under tighter budgets: 1 anchor per `budget` read blocks (4 = the 1 per 1024 tokens used so
       # far), drift / forget re-calibrated per budget; the default routing (mean_nf4_state)
       "budget": {"budgets": [4, 8, 16, 32], "calib_iters": 14,
                  "cells": [["passkey", 8192], ["passkey", 16384], ["multikey", 16384], ["vartrack", 16384]],
                  "per_depth": 8, "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9,
                  "route": ["mean_nf", 4, "state"]},
       # the chosen configuration (fixed, gate2, mean_nf4_state) at 1 anchor per 1K / 2K tokens on fresh prompts
       # (seed tag), up to 32K, plus PG19 perplexity with fusion in every block
       "confirm": {"budgets": [4, 8], "policies": ["fixed"], "seed_tag": "-confirm",
                   "cells": [["passkey", 8192], ["passkey", 16384], ["passkey", 32768], ["multikey", 8192],
                             ["multikey", 16384], ["vartrack", 8192], ["vartrack", 16384]],
                   "per_depth": 8, "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9,
                   "route": ["mean_nf", 4, "state"], "ppl": True},
       # wall time and memory of the paged path (fixed policy at 1 anchor per `budget` read blocks)
       "throughput": {"lengths": [4096, 8192, 16384, 32768], "reps": 3, "decode": 64, "budgets": [4, 8],
                      "part": "gate2", "gamma": 0.5, "q": 0.9, "route": ["mean_nf", 4, "state"]}}
QUICK = {"calib_len": 4096, "calib_iters": 6,
         "recall": {"lengths": [4096], "depths": [0.1, 0.9], "per_depth": 2, "max_new": 12},
         "ppl": {"ctx": 4096, "n_docs": 1, "bin": 1024},
         "gate": {"quantiles": [0.9, 0.99], "calib_docs": [4], "probe_prompts": 1,
                  "variants": [[0.25, None], [0.25, 0.99]], "lengths": [4096]},
         "gate2": {"mode": "margin", "quantiles": [0.9], "calib_docs": [4], "probe_prompts": 1,
                   "variants": [[0.25, 0.9]], "lengths": [4096]},
         "verify": {"part": "gate2", "gamma": 0.5, "q": 0.9, "lengths": [4096]},
         "multi": {"tasks": ["multikey", "vartrack"], "lengths": [4096], "per_depth": 1, "max_new": 16,
                   "part": "gate2", "gamma": 0.5, "q": 0.9},
         "kc": {"cells": [["passkey", 4096], ["multikey", 4096]], "per_depth": 1, "max_new": 16, "part": "gate2",
                "gamma": 0.5, "q": 0.9, "variants": [["mean", 4, "state"], ["max", 1, "delta"]]},
         "kc2": {"cells": [["multikey", 4096]], "per_depth": 1, "max_new": 16, "part": "gate2",
                 "gamma": 0.5, "q": 0.9, "variants": [["z", 1, "delta"]]},
         "kc3": {"cells": [["multikey", 4096]], "per_depth": 1, "max_new": 16, "part": "gate2",
                 "gamma": 0.5, "q": 0.9, "variants": [["z_nf", 1, "delta"], ["mean_nf", 4, "state"]]},
         "kc4": {"cells": [["multikey", 4096]], "per_depth": 1, "max_new": 16, "part": "gate2",
                 "gamma": 0.5, "q": 0.9, "variants": [["rmean_nf", 4, "state"], ["omax_nf", 1, "state"]]},
         "budget": {"budgets": [4, 8], "calib_iters": 3, "cells": [["passkey", 4096]], "per_depth": 1, "max_new": 16,
                    "part": "gate2", "gamma": 0.5, "q": 0.9, "route": ["mean_nf", 4, "state"]},
         "confirm": {"budgets": [4], "policies": ["fixed"], "seed_tag": "-confirm", "cells": [["passkey", 4096]],
                     "per_depth": 1, "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9,
                     "route": ["mean_nf", 4, "state"], "ppl": True},
         "throughput": {"lengths": [2048], "reps": 1, "decode": 8, "budgets": [4], "part": "gate2", "gamma": 0.5,
                        "q": 0.9, "route": ["mean_nf", 4, "state"]}}


# --------------------------------------------------------------------------
# Per-layer pager
# --------------------------------------------------------------------------
class LayerPager:
    def __init__(self, policy, level, cfg):
        self.policy, self.level, self.cfg = policy, level, cfg
        self.S, self.K, self.M, self.pos = [], [], [], []   # anchor states, sketches, sketch masks, positions
        self.blocks = 0
        self.last_top = []
        self.fused = self.seen = 0
        self.W = []                # per anchor: content written in its own segment (see fuse, readout "delta")
        self.locked = None         # anchors chosen on the question when route == "max"
        self._new_segment(None)

    def _new_segment(self, S_last):
        self.buf_k = self.buf_w = None
        self.cum = 0.0
        self.cumh = None           # per-head sum of log decay since the last anchor
        self.S_last = S_last

    def observe(self, S0, k, v, la, b, S_end, pos):
        """One read block of this layer: k (T, H, K), v (T, H, V), la, b (T, H); S0 the block-start state
        (H, V, K) or None; S_end the block-end state."""
        w = b * ((v - torch.einsum("hvk,thk->thv", S0, k)) if S0 is not None else v).norm(dim=-1)
        ks = k if self.buf_k is None else torch.cat((self.buf_k, k))
        ws = w if self.buf_w is None else torch.cat((self.buf_w, w))
        idx = ws.topk(min(self.cfg["sketch_keys"], ks.shape[0]), dim=0).indices        # (m, H)
        self.buf_k = torch.gather(ks, 0, idx[..., None].expand(-1, -1, ks.shape[-1]))
        self.buf_w = torch.gather(ws, 0, idx)
        self.cum += la.sum(0).mean().item()
        self.cumh = la.sum(0) if self.cumh is None else self.cumh + la.sum(0)
        self.blocks += 1
        Se = S_end.float()
        if self.policy == "fixed":
            fire = self.blocks % self.cfg["fixed_every"] == 0
        elif self.policy == "drift":
            if self.S_last is None:
                fire = True
            else:
                d = (Se - self.S_last.float()).flatten(1).norm(dim=1) / Se.flatten(1).norm(dim=1).clamp_min(1e-12)
                fire = d.mean().item() >= self.level
        elif self.policy == "forget":
            fire = self.cum <= -self.level
        else:
            raise ValueError(self.policy)
        if fire:
            m = self.cfg["sketch_keys"]
            key = self.buf_k.transpose(0, 1)                                            # (H, m', K)
            mask = torch.ones(key.shape[0], m, dtype=torch.bool, device=key.device)
            if key.shape[1] < m:
                mask[:, key.shape[1]:] = False
                key = torch.cat((key, key.new_zeros(key.shape[0], m - key.shape[1], key.shape[2])), 1)
            # W = S_i - prod(a) S_{i-1}: decay is exact, the delta rule's overwrite of older content is ignored
            W = Se if self.S_last is None else Se - torch.exp(self.cumh.float())[:, None, None] * self.S_last.float()
            self.W.append(W.half())
            self.S.append(Se.half())
            self.K.append(key.half())
            self.M.append(mask)
            self.pos.append(pos)
            self._new_segment(self.S[-1])

    def fuse(self, o, q, gamma, theta=None, record=None, gate="abs", route="mean", topk=None, readout="state",
             tok_mask=None):
        """gamma: fusion weight; theta: gate threshold (fuse a token-head only if its gate score >= theta);
        record: list that collects the gate scores. gate "abs": score = best router score over all anchors;
        "margin": score = best score over the older anchors minus the best score over the recent context
        (the newest anchor's sketch and the keys written since it), i.e. fuse only where the past matches
        the query better than the present does.
        route "mean": top-k anchors by the router score averaged over tokens and heads, recomputed at every
        call (so at every decoded token); "max": top-k by the best single token's score (mean over heads),
        chosen on the first multi-token call (the question) and kept while decoding; "z": like "max" on
        scores standardised over the anchors per token and head, so a key that matches one anchor outranks a
        template that matches several (contrastive routing). A "_nf" suffix (e.g. "z_nf") leaves the prompt's
        first anchor out of routing; it takes rank 1 in most layers under max/z routing. An "r" or "o" prefix
        (e.g. "rmean_nf") routes on the question tokens in tok_mask only (content words) and locks the choice
        like "max". readout "state" fuses S_i q, "delta" fuses W_i q (only the anchor's own segment)."""
        if not self.S:
            return o
        cfg = self.cfg
        qn = F.normalize(q[0].float(), dim=-1)                                          # (T, H, K)
        K, M = torch.stack(self.K).float(), torch.stack(self.M)                         # (N, H, m, K), (N, H, m)
        s = torch.einsum("thd,nhmd->thnm", qn, K).masked_fill(~M.permute(1, 0, 2)[None], -1e4).amax(-1)
        if gate == "margin":
            pres = s[:, :, -1]
            if self.buf_k is not None:
                pres = torch.maximum(pres, torch.einsum("thd,mhd->thm", qn, self.buf_k.float()).amax(-1))
            past = s[:, :, :-1].amax(-1) if s.shape[-1] > 1 else torch.full_like(pres, -2.0)
            score = past - pres
        else:
            score = s.amax(-1)                                                          # (T, H)
        if record is not None:
            record.append(score.flatten().cpu())
        skip = 1 if route.endswith("_nf") and len(self.S) > 1 else 0
        route = route.removesuffix("_nf")
        sr = s[:, :, skip:]                                                             # routing candidates
        kk = min(topk or cfg["top_k"], sr.shape[-1])
        content = route[0] in "ro"
        if content or route in ("max", "z"):
            if self.locked is None or q.shape[1] > 1:
                r = sr
                if content:
                    route = route[1:]
                    if tok_mask is not None and tok_mask.shape[0] == sr.shape[0] and tok_mask.any():
                        r = sr[tok_mask]
                if route == "z" and sr.shape[-1] > 1:
                    r = (r - r.mean(-1, keepdim=True)) / r.std(-1, keepdim=True).clamp_min(1e-4)
                self.locked = (r.mean(0) if route == "mean" else r.amax(0)).mean(0).topk(kk).indices + skip
            top = self.locked
        else:
            top = sr.mean((0, 1)).topk(kk).indices + skip
        self.last_top = [self.pos[i] for i in top.tolist()]
        g = torch.softmax(s[:, :, top] / cfg["temperature"], dim=-1)                    # (T, H, k)
        Sk = torch.stack([(self.W if readout == "delta" else self.S)[i] for i in top.tolist()]).float()                     # (k, H, V, K)
        r = torch.einsum("khvd,thd->thkv", Sk, qn) * qn.shape[-1] ** -0.5               # (T, H, k, V)
        o32 = o[0].float()
        r = rms_match(r, o32[:, :, None])
        f = (g[..., None] * r).sum(2)                                                   # (T, H, V)
        if theta is not None:
            keep = (score >= theta).float()
            f = f * keep[..., None]
            self.fused += keep.sum().item()
            self.seen += keep.numel()
        return (o32 + gamma * f)[None].to(o.dtype)


class PagerRun:
    """Pagers for several policies over the paged layers; installed as big_probe's post_hook."""

    def __init__(self, policies, cfg):
        self.cfg = cfg
        self.layers = set(GROUPS[cfg["layers"]])
        # policies: {name: (policy, level)} or (policy, level, cfg overrides), e.g. {"fixed_every": 16}
        self.lp = {name: {li: LayerPager(pol, lev, {**cfg, **(ov[0] if ov else {})}) for li in self.layers}
                   for name, (pol, lev, *ov) in policies.items()}
        self.collect = True
        self.fuse_with = None      # {layer: LayerPager} whose anchors are fused, or None
        self.pos_end = 0
        self.gamma = cfg["gamma"]
        self.theta = None          # {layer: confidence threshold} or None (always fuse)
        self.record = None         # {layer: [gate scores]} or None
        self.gate = "abs"
        self.route, self.topk, self.readout = "mean", None, "state"
        self.tok_masks = {}        # {"r" / "o": bool mask over the question tokens} for content-word routing

    def hook(self, li, o, state, q, k, v, g, beta, kw):
        if li not in self.layers:
            return o
        if self.fuse_with is not None:          # fuse first: a block only sees anchors decided before it
            o = self.fuse_with[li].fuse(o, q, self.gamma, None if self.theta is None else self.theta[li],
                                        None if self.record is None else self.record.setdefault(li, []), self.gate,
                                        self.route, self.topk, self.readout, self.tok_masks.get(self.route[0]))
        if self.collect and state is not None:
            _, kf, vf, la, b = features(q, k, v, g, beta, kw)
            s0 = kw.get("initial_state")
            for pagers in self.lp.values():
                pagers[li].observe(None if s0 is None else s0[0].float(), kf[0], vf[0], la[0], b[0], state[0],
                                   self.pos_end)
        return o

    def n_anchors(self, name):
        return sum(len(p.S) for p in self.lp[name].values()) / len(self.layers)


def blockwise(model, ids, end, device, run, R, nll=False):
    """Prefill ids[:end] in read blocks of R with `run` installed; returns the per-layer states (and the
    per-token NLL of ids[1:end] when nll=True)."""
    P.post_hook = run.hook
    states, losses = {}, []
    try:
        for s in range(0, end, R):
            e = min(end, s + R)
            run.pos_end = e
            h, _, states = run_segment(model, ids[s:e], device, states)
            if nll:
                tgt = torch.tensor(ids[s + 1:e + 1], device=device)
                logits = model.lm_head(h[0, :len(tgt)]).float()
                losses.append(F.cross_entropy(logits, tgt, reduction="none"))
    finally:
        P.post_hook = None
    return (states, torch.cat(losses)) if nll else states


def answer(model, ids, pq, states, device, run, fuse_with, max_new):
    run.collect, run.fuse_with = False, fuse_with
    for lp in (fuse_with or {}).values():
        lp.locked = None
    P.post_hook = run.hook
    try:
        h, pkv, _ = run_segment(model, ids[pq:], device, states)
        return decode(model, h, pkv, max_new)
    finally:
        P.post_hook = None
        run.fuse_with = None


def haystack_prompt(tok, length, rng, c):
    """passkey_prompt with the needle left out (same rng use, same filler count); returns ids and the
    query start."""
    num = str(rng.randint(10000, 99999))
    needle = f"The pass key is {num}. Remember it. {num} is the pass key. "
    fixed = len(tok(HEAD + QUERY + needle, add_special_tokens=False)["input_ids"]) + 1
    per = len(tok(NOISE, add_special_tokens=False)["input_ids"])
    n_noise = max(1, (length - fixed) // per)
    body = HEAD + NOISE * n_noise
    enc = tok(body + QUERY, add_special_tokens=False, return_offsets_mapping=True)
    offs = [(-1, 0)] + enc["offset_mapping"]
    pq = next(i for i, (_, e) in enumerate(offs) if i > 0 and e > len(body))
    return [tok.bos_token_id] + enc["input_ids"], pq


def task_prompt(tok, task, length, depth, rng, c, drop_target=False):
    """recall_sample(task, ...) for multikey / vartrack (same rng use and ids; checked in stage_multi), plus
    the distractor numbers, the token spans (start, end, is_target) of every needle in context order, and the
    query start. drop_target leaves the queried needle(s) out, with the same noise and distractors: the
    control prompt."""
    if task == "passkey":
        num = str(rng.randint(10000, 99999))
        needles = [(depth, f"The pass key is {num}. Remember it. {num} is the pass key. ", True)]
        others = []
        query = "\nWhat is the pass key? The pass key is"
    elif task == "multikey":
        keys = rng.sample(KEY_WORDS, c["multikey_needles"])
        nums = [str(rng.randint(1000000, 9999999)) for _ in keys]
        pos = sorted(rng.uniform(0.05, 0.95) for _ in keys)
        target = rng.randrange(len(keys))
        pos[target] = depth
        needles = [(p, f"One of the special magic numbers for {kw} is: {n}. ", j == target)
                   for j, (p, kw, n) in enumerate(zip(pos, keys, nums))]
        num, others = nums[target], [n for j, n in enumerate(nums) if j != target]
        query = (f"\nWhat is the special magic number for {keys[target]} mentioned in the provided text? "
                 f"The special magic number for {keys[target]} mentioned in the provided text is")
    elif task == "vartrack":
        h = c["vartrack_hops"] + 1
        names = rng.sample(VAR_NAMES, 2 * h)
        num, other = (str(x) for x in rng.sample(range(10000, 100000), 2))

        def chain(vs, n):
            return [f"VAR {vs[0]} = {n}. "] + [f"VAR {b} = VAR {a}. " for a, b in zip(vs, vs[1:])]
        pos = [depth + (0.98 - depth) * i / h for i in range(h)]
        dpos = sorted(rng.uniform(0.02, 0.98) for _ in range(h))
        needles = ([(p, t, True) for p, t in zip(pos, chain(names[:h], num))] +
                   [(p, t, False) for p, t in zip(dpos, chain(names[h:], other))])
        others = [other]
        query = f"\nQuestion: What is the value of VAR {names[h - 1]}? Answer: The value of VAR {names[h - 1]} is"
    else:
        raise ValueError(task)
    head = ("There is important information hidden inside a lot of irrelevant text. Find it and memorize it. "
            "I will quiz you about the important information there.\n")
    fixed = len(tok(head + query + "".join(t for _, t, _ in needles), add_special_tokens=False)["input_ids"]) + 1
    per = len(tok(NOISE, add_special_tokens=False)["input_ids"])
    n_noise = max(1, (length - fixed) // per)
    parts = [(NOISE, None)] * n_noise
    for p, text, tgt in sorted(needles, reverse=True):
        if not (drop_target and tgt):
            parts.insert(min(n_noise, int(round(p * n_noise))), (text, tgt))
    chars, cur = [], len(head)
    for text, tgt in parts:
        if tgt is not None:
            chars.append((cur, cur + len(text.rstrip()), tgt))
        cur += len(text)
    body = head + "".join(t for t, _ in parts)
    enc = tok(body + query, add_special_tokens=False, return_offsets_mapping=True)
    offs = [(-1, 0)] + enc["offset_mapping"]

    def first_tok(ch):
        return next(i for i, (_, e) in enumerate(offs) if i > 0 and e > ch)
    spans = [(first_tok(a), first_tok(b - 1) + 1, tgt) for a, b, tgt in chars]
    return [tok.bos_token_id] + enc["input_ids"], num, others, spans, first_tok(len(body))


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def levels(ctx):
    cal = [r for r in read_jsonl(ctx.logger.path) if r.get("event") == "calibration"]
    if not cal:
        raise RuntimeError("run the calibrate stage first")
    return {"fixed": ("fixed", 0.0), "drift": ("drift", cal[-1]["drift_tau"]), "forget": ("forget", cal[-1]["forget_lam"])}


@torch.no_grad()
def stage_selftest(ctx):
    model, tok = ensure_model(ctx)
    dev, R, cfg = ctx.device, ctx.cfg["block"], ctx.cfg
    ids, num, spans = passkey_prompt(tok, 4096, 0.3, random.Random("pager-st"), make_config(False)["recall"])
    reset()
    _, _, s_full = run_segment(model, ids[:spans[2]], dev)
    run = PagerRun({"fixed": ("fixed", 0.0), "drift": ("drift", 0.3), "forget": ("forget", 50.0)}, cfg)
    s_blk = blockwise(model, ids, spans[2], dev, run, R)
    err = max(((s_full[i].float() - s_blk[i].float()).norm() / s_full[i].float().norm()).item() for i in s_full)
    n_fixed = run.n_anchors("fixed")
    expect = math.ceil(spans[2] / R) // cfg["fixed_every"]
    base = answer(model, ids, spans[2], s_blk, dev, run, None, 12)
    full = decode(model, *run_segment(model, ids[spans[2]:], dev, s_full)[:2], 12)
    zero = dict(cfg, gamma=0.0)
    run0 = PagerRun({"fixed": ("fixed", 0.0)}, zero)
    s0 = blockwise(model, ids, spans[2], dev, run0, R)
    g0 = answer(model, ids, spans[2], s0, dev, run0, run0.lp["fixed"], 12)
    fused = answer(model, ids, spans[2], s_blk, dev, run, run.lp["fixed"], 12)
    res = {"blockwise_state_rel_err": err, "fixed_anchors_per_layer": n_fixed, "expected": expect,
           "drift_anchors": run.n_anchors("drift"), "forget_anchors": run.n_anchors("forget"),
           "base_same_as_unblocked": base == full, "gamma0_noop": g0 == base,
           "fixed_answer": tok.decode(fused), "answer": num,
           "first_layer_top": run.lp["fixed"][min(run.layers)].last_top, "needle_span": list(spans)}
    res["passed"] = bool(err < 2e-2 and n_fixed == expect and res["gamma0_noop"])
    ctx.logger.log("pager_selftest", **res)
    print(f"[selftest] {res}", flush=True)
    if not res["passed"]:
        raise RuntimeError(f"selftest failed: {res}")


@torch.no_grad()
def stage_calibrate(ctx):
    """Bisect drift tau and forget lam so each stores as many anchors per layer as fixed, on a needle-free
    haystack (no test prompt is used)."""
    model, tok = ensure_model(ctx)
    cfg, dev, R = ctx.cfg, ctx.device, ctx.cfg["block"]
    key = run_key({"stage": "calibrate", "v": VERSION, **{k: v for k, v in cfg.items() if not isinstance(v, dict)}})
    if ctx.logger.is_done(key):
        return
    ids, pq = haystack_prompt(tok, cfg["calib_len"], random.Random("calib"), make_config(False)["recall"])
    target = math.ceil(pq / R) // cfg["fixed_every"]
    lo_d, hi_d = 0.0, 2.0                 # drift ratio
    lo_f, hi_f = math.log(1e-2), math.log(1e6)  # log lam
    hist = []
    for it in range(cfg["calib_iters"]):
        tau, lam = (lo_d + hi_d) / 2, math.exp((lo_f + hi_f) / 2)
        run = PagerRun({"drift": ("drift", tau), "forget": ("forget", lam)}, cfg)
        blockwise(model, ids, pq, dev, run, R)
        nd, nf = run.n_anchors("drift"), run.n_anchors("forget")
        hist.append({"tau": tau, "lam": lam, "drift_n": nd, "forget_n": nf})
        print(f"[calibrate] it {it}: tau={tau:.4f} -> {nd:.2f} anchors/layer; lam={lam:.3g} -> {nf:.2f} "
              f"(target {target})", flush=True)
        if nd > target:
            lo_d = tau
        else:
            hi_d = tau
        if nf > target:
            lo_f = math.log(lam)
        else:
            hi_f = math.log(lam)
    best_d = min(hist, key=lambda h: (abs(h["drift_n"] - target), h["tau"]))
    best_f = min(hist, key=lambda h: (abs(h["forget_n"] - target), h["lam"]))
    ctx.logger.log("calibration", drift_tau=best_d["tau"], forget_lam=best_f["lam"], drift_n=best_d["drift_n"],
                   forget_n=best_f["forget_n"], target=target, history=hist, run_key=key)
    ctx.logger.mark_done(key)
    print(f"[calibrate] drift tau={best_d['tau']:.4f} ({best_d['drift_n']:.2f}), forget lam={best_f['lam']:.3g} "
          f"({best_f['forget_n']:.2f}), target {target}", flush=True)


@torch.no_grad()
def stage_recall(ctx):
    model, tok = ensure_model(ctx)
    cfg, dev, R = ctx.cfg, ctx.device, ctx.cfg["block"]
    C, Rc, seed = cfg["recall"], make_config(False)["recall"], make_config(False)["seed"]
    pol = levels(ctx)
    for L in C["lengths"]:
        key = run_key({"stage": "pager_recall", "v": VERSION, "len": L, **{k: v for k, v in cfg.items() if k != "ppl"},
                       "levels": pol, "seed": seed})
        if ctx.logger.is_done(key):
            continue
        t0 = time.perf_counter()
        rows = []
        for d in C["depths"]:
            for i in range(C["per_depth"]):
                rng_seed = f"{seed}-oracle-{L}-{d}-{i}"          # the probes' prompts: paired with them
                ids, num, spans = passkey_prompt(tok, L, d, random.Random(rng_seed), Rc)
                p0, p1, pq = spans
                reset()
                run = PagerRun(pol, cfg)
                states = blockwise(model, ids, pq, dev, run, R)
                c_ids, c_pq = haystack_prompt(tok, L, random.Random(rng_seed), Rc)
                crun = PagerRun(pol, cfg)
                blockwise(model, c_ids, c_pq, dev, crun, R)
                row = {"depth": d, "i": i, "answer": num, "needle_end": p1}
                row["base"] = first_number(tok.decode(answer(model, ids, pq, states, dev, run, None, C["max_new"]))) == num
                for name in pol:
                    out = answer(model, ids, pq, states, dev, run, run.lp[name], C["max_new"])
                    row[name] = first_number(tok.decode(out)) == num
                    # routing diagnostic: share of paged layers whose top-k includes the first anchor after the needle
                    hit, exists = 0, 0
                    for lp in run.lp[name].values():
                        after = [p for p in lp.pos if p >= p1]
                        if after:
                            exists += 1
                            hit += after[0] in lp.last_top
                    row[f"{name}_route_hit"] = hit / max(1, exists)
                    row[f"{name}_needle_anchor_layers"] = exists / len(run.layers)
                    row[f"{name}_anchors"] = run.n_anchors(name)
                    out = answer(model, ids, pq, states, dev, run, crun.lp[name], C["max_new"])
                    row[f"{name}_ctrl"] = first_number(tok.decode(out)) == num
                rows.append(row)
        names = ["base"] + [n for p in pol for n in (p, f"{p}_ctrl")]
        acc = {n: sum(r[n] for r in rows) / len(rows) for n in names}
        by_depth = {n: {str(d): sum(r[n] for r in rows if r["depth"] == d) / sum(r["depth"] == d for r in rows)
                        for d in C["depths"]} for n in names}
        diag = {p: {k: sum(r[f"{p}_{k}"] for r in rows) / len(rows) for k in ("route_hit", "needle_anchor_layers", "anchors")}
                for p in pol}
        ctx.logger.log("pager_recall", length=L, n=len(rows), acc=acc, acc_by_depth=by_depth, diag=diag, rows=rows,
                       levels=pol, run_key=key, wall_s=time.perf_counter() - t0)
        ctx.logger.mark_done(key)
        print(f"[recall] L={L} n={len(rows)} " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()) +
              "  | " + "  ".join(f"{p}: {v['anchors']:.1f} anchors, route hit {v['route_hit']:.2f}" for p, v in diag.items())
              + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)


@torch.no_grad()
def stage_ppl(ctx):
    """PG19 perplexity with fusion in every block (what a deployed pager does), against blockwise base."""
    model, tok = ensure_model(ctx)
    cfg, dev, R, Pc = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg["ppl"]
    pol = levels(ctx)
    key = run_key({"stage": "pager_ppl", "v": VERSION, **{k: v for k, v in cfg.items() if k != "recall"}, "levels": pol})
    if ctx.logger.is_done(key):
        return
    data = long_documents(tok, 16384, 8, ctx.big_out)
    nll = {n: [] for n in ("base",) + tuple(pol)}
    for doc in data["docs"][:Pc["n_docs"]]:
        ids = doc[:Pc["ctx"] + 1].tolist()
        for name in nll:
            reset()
            run = PagerRun({name: pol[name]} if name != "base" else {}, cfg)
            if name != "base":
                run.fuse_with = run.lp[name]   # fuse every block with the anchors this same pass has stored
            _, loss = blockwise(model, ids, Pc["ctx"], dev, run, R, nll=True)
            nll[name].append(loss.cpu())
    out = {}
    for name, ls in nll.items():
        t = torch.stack(ls)
        out[name] = {"ppl": math.exp(t.mean().item()),
                     "by_position": {f"{s}-{s + Pc['bin']}": math.exp(t[:, s:s + Pc["bin"]].mean().item())
                                     for s in range(0, t.shape[1], Pc["bin"])}}
    ctx.logger.log("pager_ppl", ctx_len=Pc["ctx"], n_docs=Pc["n_docs"], source=data["source"], results=out, run_key=key)
    ctx.logger.mark_done(key)
    print("[ppl] " + "  ".join(f"{n}: {v['ppl']:.3f}" for n, v in out.items()), flush=True)


def vname(gamma, q):
    return f"g{gamma}" + ("" if q is None else f"_q{q}")


def gate_thresholds(ctx, part="gate"):
    cal = [r for r in read_jsonl(ctx.logger.path)
           if r.get("event") == "gate_calibration" and r.get("part", "gate") == part]
    if not cal:
        raise RuntimeError("run gate_calib first")
    return {float(q): {int(li): t for li, t in th.items()} for q, th in cal[-1]["thresholds"].items()}


@torch.no_grad()
def stage_gate_calib(ctx, part="gate"):
    """Per-layer quantiles of the best router score with the fixed pager on held-out PG19 books (gamma 0,
    so nothing changes), and how many passkey question tokens clear each of them."""
    model, tok = ensure_model(ctx)
    cfg, dev, R, G = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg[part]
    mode = G.get("mode", "abs")
    key = run_key({"stage": "gate_calib", "part": part, "v": VERSION, **G, "block": R, "layers": cfg["layers"]})
    if ctx.logger.is_done(key):
        return
    data = long_documents(tok, 16384, 8, ctx.big_out)
    rec = {}
    for di in G["calib_docs"]:
        run = PagerRun({"fixed": ("fixed", 0.0)}, cfg)
        run.fuse_with, run.gamma, run.record, run.gate = run.lp["fixed"], 0.0, rec, mode
        blockwise(model, data["docs"][di][:cfg["ppl"]["ctx"]].tolist(), cfg["ppl"]["ctx"], dev, run, R)
    scores = {li: torch.cat(v) for li, v in rec.items()}
    th = {str(q): {str(li): torch.quantile(sc[torch.randperm(sc.numel())[:1_000_000]], q).item()
                   for li, sc in scores.items()} for q in G["quantiles"]}
    # passkey question tokens (16K, depth 0.1, not the evaluation prompts)
    qrec = {}
    for i in range(G["probe_prompts"]):
        ids, num, spans = passkey_prompt(tok, max(G["lengths"]), 0.1, random.Random(f"gate-probe-{i}"),
                                         make_config(False)["recall"])
        run = PagerRun({"fixed": ("fixed", 0.0)}, cfg)
        states = blockwise(model, ids, spans[2], dev, run, R)
        run.gamma, run.record, run.gate = 0.0, qrec, mode
        answer(model, ids, spans[2], states, dev, run, run.lp["fixed"], 1)
    qs = {li: torch.cat(v) for li, v in qrec.items()}
    pass_rate = {q: sum((qs[li] >= th[q][str(li)]).float().mean().item() for li in qs) / len(qs) for q in th}
    ctx.logger.log("gate_calibration", part=part, mode=mode, thresholds=th, question_pass_rate=pass_rate, run_key=key,
                   pg19_score_mean={str(li): sc.mean().item() for li, sc in scores.items()},
                   question_score_mean={str(li): sc.mean().item() for li, sc in qs.items()})
    ctx.logger.mark_done(key)
    print("[gate] thresholds (mean over layers): " +
          ", ".join(f"q{q}: {sum(t.values()) / len(t):.3f}" for q, t in th.items()) +
          "; share of passkey-question token-heads above them: " +
          ", ".join(f"q{q}: {v:.2f}" for q, v in pass_rate.items()), flush=True)


@torch.no_grad()
def stage_gate_eval(ctx, part="gate"):
    """Recall (question fusion) and PG19 perplexity (fusion in every block) for each (gamma, gate) variant
    of the fixed pager."""
    model, tok = ensure_model(ctx)
    cfg, dev, R, G, C = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg[part], ctx.cfg["recall"]
    mode = G.get("mode", "abs")
    ths = gate_thresholds(ctx, part)
    seed, Rc = make_config(False)["seed"], make_config(False)["recall"]
    variants = [tuple(v) for v in G["variants"]]
    for L in G["lengths"]:
        key = run_key({"stage": "gate_recall", "part": part, "v": VERSION, "len": L, **G, "C": C, "th": ths, "block": R})
        if ctx.logger.is_done(key):
            continue
        t0, rows = time.perf_counter(), []
        for d in C["depths"]:
            for i in range(C["per_depth"]):
                ids, num, spans = passkey_prompt(tok, L, d, random.Random(f"{seed}-oracle-{L}-{d}-{i}"), Rc)
                reset()
                run = PagerRun({"fixed": ("fixed", 0.0)}, cfg)
                states = blockwise(model, ids, spans[2], dev, run, R)
                row = {"depth": d, "i": i,
                       "base": first_number(tok.decode(answer(model, ids, spans[2], states, dev, run, None, C["max_new"]))) == num}
                for gamma, q in variants:
                    run.gamma, run.theta, run.gate = gamma, (None if q is None else ths[q]), mode
                    out = answer(model, ids, spans[2], states, dev, run, run.lp["fixed"], C["max_new"])
                    row[vname(gamma, q)] = first_number(tok.decode(out)) == num
                rows.append(row)
        names = ["base"] + [vname(*v) for v in variants]
        acc = {n: sum(r[n] for r in rows) / len(rows) for n in names}
        ctx.logger.log("gate_recall", part=part, mode=mode, length=L, n=len(rows), acc=acc, rows=rows, run_key=key,
                       wall_s=time.perf_counter() - t0)
        ctx.logger.mark_done(key)
        print(f"[gate] recall L={L}: " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()), flush=True)
    Pc = cfg["ppl"]
    key = run_key({"stage": "gate_ppl", "part": part, "v": VERSION, **G, "ppl": Pc, "th": ths, "block": R})
    if ctx.logger.is_done(key):
        return
    data = long_documents(tok, 16384, 8, ctx.big_out)
    res = {}
    for v in [None] + variants:
        name = "base" if v is None else vname(*v)
        losses, fused, seen = [], 0, 0
        for doc in data["docs"][:Pc["n_docs"]]:
            reset()
            run = PagerRun({"fixed": ("fixed", 0.0)}, cfg)
            if v is not None:
                run.fuse_with, run.gamma, run.theta = run.lp["fixed"], v[0], (None if v[1] is None else ths[v[1]])
                run.gate = mode
            _, loss = blockwise(model, doc[:Pc["ctx"] + 1].tolist(), Pc["ctx"], dev, run, R, nll=True)
            losses.append(loss.cpu())
            fused += sum(p.fused for p in run.lp["fixed"].values())
            seen += sum(p.seen for p in run.lp["fixed"].values())
        t = torch.stack(losses)
        res[name] = {"ppl": math.exp(t.mean().item()), "fused_share": (fused / seen) if seen else (None if v is None else 1.0)}
        print(f"[gate] ppl {name}: {res[name]['ppl']:.3f} (fused share {res[name]['fused_share']})", flush=True)
    ctx.logger.log("gate_ppl", part=part, mode=mode, results=res, n_docs=Pc["n_docs"], ctx_len=Pc["ctx"], run_key=key)
    ctx.logger.mark_done(key)


@torch.no_grad()
def stage_verify(ctx):
    """Chosen gated configuration: always-on fusion (every prefill block, then the question), against
    question-only fusion, a no-needle control and the base, on the same prompts."""
    model, tok = ensure_model(ctx)
    cfg, dev, R, V, C = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg["verify"], ctx.cfg["recall"]
    th = gate_thresholds(ctx, V["part"])[V["q"]]
    mode = cfg[V["part"]].get("mode", "abs")
    seed, Rc = make_config(False)["seed"], make_config(False)["recall"]

    def pager():
        run = PagerRun({"fixed": ("fixed", 0.0)}, cfg)
        run.gamma, run.theta, run.gate = V["gamma"], th, mode
        return run
    for L in V["lengths"]:
        key = run_key({"stage": "verify", "v": VERSION, "len": L, **V, "C": C, "th": th, "block": R})
        if ctx.logger.is_done(key):
            continue
        t0, rows = time.perf_counter(), []
        for d in C["depths"]:
            for i in range(C["per_depth"]):
                rs = f"{seed}-oracle-{L}-{d}-{i}"
                ids, num, spans = passkey_prompt(tok, L, d, random.Random(rs), Rc)
                pq = spans[2]

                def ok(out):
                    return first_number(tok.decode(out)) == num
                reset()
                run = pager()
                states = blockwise(model, ids, pq, dev, run, R)
                row = {"depth": d, "i": i,
                       "base": ok(answer(model, ids, pq, states, dev, run, None, C["max_new"])),
                       "gated_question": ok(answer(model, ids, pq, states, dev, run, run.lp["fixed"], C["max_new"]))}
                c_ids, c_pq = haystack_prompt(tok, L, random.Random(rs), Rc)
                crun = pager()
                blockwise(model, c_ids, c_pq, dev, crun, R)
                row["gated_ctrl"] = ok(answer(model, ids, pq, states, dev, run, crun.lp["fixed"], C["max_new"]))
                arun = pager()
                arun.fuse_with = arun.lp["fixed"]
                astates = blockwise(model, ids, pq, dev, arun, R)
                row["prefill_fused_share"] = (sum(p.fused for p in arun.lp["fixed"].values()) /
                                              max(1, sum(p.seen for p in arun.lp["fixed"].values())))
                row["gated_always_on"] = ok(answer(model, ids, pq, astates, dev, arun, arun.lp["fixed"], C["max_new"]))
                rows.append(row)
        names = ["base", "gated_question", "gated_always_on", "gated_ctrl"]
        acc = {n: sum(r[n] for r in rows) / len(rows) for n in names}
        by_depth = {n: {str(d): sum(r[n] for r in rows if r["depth"] == d) / sum(r["depth"] == d for r in rows)
                        for d in C["depths"]} for n in names}
        share = sum(r["prefill_fused_share"] for r in rows) / len(rows)
        ctx.logger.log("verify", length=L, n=len(rows), acc=acc, acc_by_depth=by_depth, rows=rows,
                       prefill_fused_share=share, config=V, run_key=key, wall_s=time.perf_counter() - t0)
        ctx.logger.mark_done(key)
        print(f"[verify] L={L}: " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()) +
              f"  (prefill fused share {share:.3f}; {time.perf_counter() - t0:.0f}s)", flush=True)


@torch.no_grad()
def stage_multi(ctx):
    """Multi-key needle (3 distractor needles) and variable tracking (4 hops + a distractor chain). Every
    policy with the chosen gated fusion on the question, the ungated fixed pager (gamma 0.25), and per policy
    a control whose anchors come from the same prompt without the queried needle(s), distractors kept: it
    can only help through context effects or a distractor, never by retrieving the answer."""
    model, tok = ensure_model(ctx)
    cfg, dev, R, M = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg["multi"]
    Rc, seed = make_config(False)["recall"], make_config(False)["seed"]
    pol = levels(ctx)
    th = gate_thresholds(ctx, M["part"])[M["q"]]
    mode = cfg[M["part"]].get("mode", "abs")
    for task in M["tasks"]:            # the prompts must be exactly the baseline's
        ids, num, _, spans, pq = task_prompt(tok, task, 4096, 0.3, random.Random("multi-check"), Rc)
        ref = recall_sample(task, tok, 4096, 0.3, random.Random("multi-check"), Rc)
        assert ids == ref[0] and num == ref[1], task
        a, b, _ = next(x for x in spans if x[2])
        print(f"[multi] {task} prompt check ok; target span decodes to {tok.decode(ids[a:b])!r}", flush=True)

    def pager():
        run = PagerRun(pol, cfg)
        run.gamma, run.theta, run.gate = M["gamma"], th, mode
        return run
    for task in M["tasks"]:
        for L in M["lengths"]:
            key = run_key({"stage": "multi", "v": VERSION, "task": task, "len": L, **M, "depths": cfg["recall"]["depths"],
                           "th": th, "levels": pol, "block": R, "seed": seed})
            if ctx.logger.is_done(key):
                continue
            t0, rows = time.perf_counter(), []
            for d in cfg["recall"]["depths"]:
                for i in range(M["per_depth"]):
                    rs = f"{seed}-{task}-{L}-{d}-{i}"
                    ids, num, others, spans, pq = task_prompt(tok, task, L, d, random.Random(rs), Rc)
                    c_ids, _, _, _, c_pq = task_prompt(tok, task, L, d, random.Random(rs), Rc, drop_target=True)

                    def judge(out):
                        x = first_number(tok.decode(out))
                        return "ok" if x == num else ("distractor" if x in others else "other")
                    reset()
                    run = pager()
                    states = blockwise(model, ids, pq, dev, run, R)
                    crun = pager()
                    blockwise(model, c_ids, c_pq, dev, crun, R)
                    p1 = next(e for _, e, tgt in spans if tgt)        # end of the (first) target needle
                    row = {"depth": d, "i": i, "answer": num,
                           "base": judge(answer(model, ids, pq, states, dev, run, None, M["max_new"]))}
                    for name in pol:
                        row[name] = judge(answer(model, ids, pq, states, dev, run, run.lp[name], M["max_new"]))
                        row[f"{name}_ctrl"] = judge(answer(model, ids, pq, states, dev, run, crun.lp[name], M["max_new"]))
                        hit, exists = 0, 0
                        for lp in run.lp[name].values():
                            after = [p for p in lp.pos if p >= p1]
                            if after:
                                exists += 1
                                hit += after[0] in lp.last_top
                        row[f"{name}_route_hit"] = hit / max(1, exists)
                        row[f"{name}_anchors"] = run.n_anchors(name)
                    run.gamma, run.theta = cfg["gamma"], None
                    row["fixed_ungated"] = judge(answer(model, ids, pq, states, dev, run, run.lp["fixed"], M["max_new"]))
                    rows.append(row)
                print(f"[multi] {task} L={L} depth {d} done ({time.perf_counter() - t0:.0f}s)", flush=True)
            names = ["base"] + [n for p in pol for n in (p, f"{p}_ctrl")] + ["fixed_ungated"]
            acc = {n: sum(r[n] == "ok" for r in rows) / len(rows) for n in names}
            distr = {n: sum(r[n] == "distractor" for r in rows) / len(rows) for n in names}
            by_depth = {n: {str(d): sum(r[n] == "ok" for r in rows if r["depth"] == d) / sum(r["depth"] == d for r in rows)
                            for d in cfg["recall"]["depths"]} for n in names}
            diag = {p: {k: sum(r[f"{p}_{k}"] for r in rows) / len(rows) for k in ("route_hit", "anchors")} for p in pol}
            ctx.logger.log("multi", task=task, length=L, n=len(rows), acc=acc, distractor=distr, acc_by_depth=by_depth,
                           diag=diag, rows=rows, config=M, levels=pol, run_key=key, wall_s=time.perf_counter() - t0)
            ctx.logger.mark_done(key)
            print(f"[multi] {task} L={L}: " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()) +
                  f"  | distractor answers: " + "  ".join(f"{n}:{a:.2f}" for n, a in distr.items() if a) +
                  "  | " + "  ".join(f"{p} route hit {v['route_hit']:.2f}" for p, v in diag.items()) +
                  f"  ({time.perf_counter() - t0:.0f}s)", flush=True)


def vkey(v):
    return f"{v[0]}{v[1]}_{v[2]}"


@torch.no_grad()
def stage_kc(ctx, part="kc"):
    """Key-conditioned retrieval with the fixed pager and the chosen gated fusion on the question. Variants
    (route, k, readout), see LayerPager.fuse; mean4_state is the pager as run so far. Same prompts as the
    multi stage (paired); ctrl = anchors from the prompt without the queried needle(s)."""
    model, tok = ensure_model(ctx)
    cfg, dev, R, Kc = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg[part]
    Rc, seed = make_config(False)["recall"], make_config(False)["seed"]
    th = gate_thresholds(ctx, Kc["part"])[Kc["q"]]
    mode = cfg[Kc["part"]].get("mode", "abs")
    variants = [tuple(v) for v in Kc["variants"]]
    ids, num, _, spans, pq = task_prompt(tok, "passkey", 4096, 0.3, random.Random("kc-check"), Rc)
    assert (ids, num) == recall_sample("passkey", tok, 4096, 0.3, random.Random("kc-check"), Rc)

    def pager():
        run = PagerRun({"fixed": ("fixed", 0.0)}, cfg)
        run.gamma, run.theta, run.gate = Kc["gamma"], th, mode
        return run
    reset()
    run = pager()
    blockwise(model, ids, pq, dev, run, R)
    ratio = [(w.float().norm() / a.float().norm()).item() for lp in run.lp["fixed"].values() for w, a in zip(lp.W[1:], lp.S[1:])]
    print(f"[kc] passkey check ok; ||W_i|| / ||S_i|| over layers and anchors: mean {sum(ratio) / len(ratio):.3f}, "
          f"min {min(ratio):.3f}, max {max(ratio):.3f}", flush=True)
    for task, L in Kc["cells"]:
        key = run_key({"stage": part, "v": VERSION, "task": task, "len": L, **{k: v for k, v in Kc.items() if k != "cells"},
                       "depths": cfg["recall"]["depths"], "th": th, "block": R, "seed": seed})
        if ctx.logger.is_done(key):
            continue
        t0, rows = time.perf_counter(), []
        for d in cfg["recall"]["depths"]:
            for i in range(Kc["per_depth"]):
                rs = f"{seed}-{task}-{L}-{d}-{i}"
                ids, num, others, spans, pq = task_prompt(tok, task, L, d, random.Random(rs), Rc)
                c_ids, _, _, _, c_pq = task_prompt(tok, task, L, d, random.Random(rs), Rc, drop_target=True)

                def judge(out):
                    x = first_number(tok.decode(out))
                    return "ok" if x == num else ("distractor" if x in others else "other")
                reset()
                run = pager()
                states = blockwise(model, ids, pq, dev, run, R)
                crun = pager()
                blockwise(model, c_ids, c_pq, dev, crun, R)
                row = {"depth": d, "i": i, "answer": num,
                       "base": judge(answer(model, ids, pq, states, dev, run, None, Kc["max_new"]))}
                p1 = next(e for _, e, tgt in spans if tgt)
                # content tokens of the question: rare in the context ("r", 1-3 occurrences, words only, no stopwords), or in the target
                # needle(s) but in no other needle ("o", oracle)
                cnt = Counter(ids[1:pq])
                tgt_ids = {t for a, e, tgt in spans if tgt for t in ids[a:e]}
                oth_ids = {t for a, e, tgt in spans if not tgt for t in ids[a:e]}
                rare = [1 <= cnt[t] <= 3 and tok.decode([t]).strip().isalnum() and
                        tok.decode([t]).strip().lower() not in STOPWORDS for t in ids[pq:]]
                run.tok_masks = {"r": torch.tensor(rare, device=dev),
                                 "o": torch.tensor([t in tgt_ids and t not in oth_ids for t in ids[pq:]], device=dev)}
                row["n_rare"], row["n_oracle"] = int(run.tok_masks["r"].sum()), int(run.tok_masks["o"].sum())
                if i == 0 and d == cfg["recall"]["depths"][0]:
                    print(f"[{part}] {task} L={L} content tokens: " + "  ".join(
                        f"{m}: {[tok.decode([t]) for t, b in zip(ids[pq:], run.tok_masks[m].tolist()) if b]}"
                        for m in "ro"), flush=True)
                for v in variants:
                    run.route, run.topk, run.readout = v
                    row[vkey(v)] = judge(answer(model, ids, pq, states, dev, run, run.lp["fixed"], Kc["max_new"]))
                    hit, exists = 0, 0     # share of layers whose top-k holds the first anchor after the target
                    first = 0              # share of layers whose rank-1 anchor is the prompt's first anchor
                    for lp in run.lp["fixed"].values():
                        after = [p for p in lp.pos if p >= p1]
                        if after:
                            exists += 1
                            hit += after[0] in lp.last_top
                        first += bool(lp.last_top) and lp.last_top[0] == lp.pos[0]
                    row[vkey(v) + "_hit"] = hit / max(1, exists)
                    row[vkey(v) + "_first"] = first / max(1, len(run.lp["fixed"]))
                    row[vkey(v) + "_ctrl"] = judge(answer(model, ids, pq, states, dev, run, crun.lp["fixed"], Kc["max_new"]))
                rows.append(row)
            print(f"[{part}] {task} L={L} depth {d} done ({time.perf_counter() - t0:.0f}s)", flush=True)
        names = ["base"] + [n for v in variants for n in (vkey(v), vkey(v) + "_ctrl")]
        acc = {n: sum(r[n] == "ok" for r in rows) / len(rows) for n in names}
        distr = {n: sum(r[n] == "distractor" for r in rows) / len(rows) for n in names}
        by_depth = {n: {str(d): sum(r[n] == "ok" for r in rows if r["depth"] == d) / sum(r["depth"] == d for r in rows)
                        for d in cfg["recall"]["depths"]} for n in names}
        diag = {vkey(v): {"route_hit": sum(r[vkey(v) + "_hit"] for r in rows) / len(rows),
                          "rank1_first": sum(r[vkey(v) + "_first"] for r in rows) / len(rows)} for v in variants}
        ctx.logger.log(part, task=task, length=L, n=len(rows), acc=acc, distractor=distr, acc_by_depth=by_depth,
                       diag=diag, rows=rows, config=Kc, run_key=key, wall_s=time.perf_counter() - t0)
        ctx.logger.mark_done(key)
        print(f"[{part}] {task} L={L}: " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()) +
              "  | distractor answers: " + "  ".join(f"{n}:{a:.2f}" for n, a in distr.items() if a) +
              "  | route hit: " + "  ".join(f"{n}:{v['route_hit']:.2f}" for n, v in diag.items()) +
              "  | rank-1 = first anchor: " + "  ".join(f"{n}:{v['rank1_first']:.2f}" for n, v in diag.items()) +
              f"  ({time.perf_counter() - t0:.0f}s)", flush=True)


@torch.no_grad()
def stage_budget_calib(ctx):
    """calibrate for every budget of the budget stage: bisect drift tau and forget lam per budget (all in one
    prefill per iteration) so each stores as many anchors per layer as fixed at that budget."""
    model, tok = ensure_model(ctx)
    cfg, dev, R, Bc = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg["budget"]
    key = run_key({"stage": "budget_calib", "v": VERSION, "budgets": Bc["budgets"], "iters": Bc["calib_iters"],
                   **{k: v for k, v in cfg.items() if not isinstance(v, dict)}})
    if ctx.logger.is_done(key):
        return
    ids, pq = haystack_prompt(tok, cfg["calib_len"], random.Random("calib"), make_config(False)["recall"])
    bud = Bc["budgets"]
    target = {b: math.ceil(pq / R) // b for b in bud}
    rd = {b: [0.0, 2.0] for b in bud}                               # drift ratio
    rf = {b: [math.log(1e-2), math.log(1e6)] for b in bud}          # log lam
    hist = {b: [] for b in bud}
    for it in range(Bc["calib_iters"]):
        pol = {}
        for b in bud:
            pol[f"drift{b}"] = ("drift", sum(rd[b]) / 2, {"fixed_every": b})
            pol[f"forget{b}"] = ("forget", math.exp(sum(rf[b]) / 2), {"fixed_every": b})
        run = PagerRun(pol, cfg)
        blockwise(model, ids, pq, dev, run, R)
        for b in bud:
            tau, lam = pol[f"drift{b}"][1], pol[f"forget{b}"][1]
            nd, nf = run.n_anchors(f"drift{b}"), run.n_anchors(f"forget{b}")
            hist[b].append({"tau": tau, "lam": lam, "drift_n": nd, "forget_n": nf})
            rd[b][0 if nd > target[b] else 1] = tau
            rf[b][0 if nf > target[b] else 1] = math.log(lam)
        print(f"[budget_calib] it {it}: " + "  ".join(
            f"b{b}: {h[-1]['drift_n']:.2f}/{h[-1]['forget_n']:.2f} (target {target[b]})" for b, h in hist.items()), flush=True)
    levels_ = {}
    for b in bud:
        bd = min(hist[b], key=lambda h: (abs(h["drift_n"] - target[b]), h["tau"]))
        bf = min(hist[b], key=lambda h: (abs(h["forget_n"] - target[b]), h["lam"]))
        levels_[str(b)] = {"drift_tau": bd["tau"], "forget_lam": bf["lam"], "drift_n": bd["drift_n"],
                           "forget_n": bf["forget_n"], "target": target[b]}
    ctx.logger.log("budget_calibration", levels=levels_, history={str(b): h for b, h in hist.items()}, run_key=key)
    ctx.logger.mark_done(key)
    print("[budget_calib] " + "  ".join(f"b{b}: tau={v['drift_tau']:.4f} ({v['drift_n']:.2f}), lam={v['forget_lam']:.3g} "
                                        f"({v['forget_n']:.2f}), target {v['target']}" for b, v in levels_.items()), flush=True)


@torch.no_grad()
def stage_budget(ctx, part="budget"):
    """Triggers under tighter budgets: fixed / drift / forget at 1 anchor per `budget` read blocks, every
    pager in one prefill, the chosen gated fusion and routing. ctrl = anchors from the prompt without the
    queried needle(s); gap = tokens from the target needle's end to the first anchor after it (per layer).
    part "confirm": the policies listed, prompts from a different seed, and PG19 perplexity."""
    model, tok = ensure_model(ctx)
    cfg, dev, R, Bc = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg[part]
    Rc, seed = make_config(False)["recall"], f'{make_config(False)["seed"]}{Bc.get("seed_tag", "")}'
    policies = Bc.get("policies", POLICIES)
    lv = {}
    if set(policies) - {"fixed"}:
        cal = [r for r in read_jsonl(ctx.logger.path) if r.get("event") == "budget_calibration"]
        if not cal:
            raise RuntimeError("run the budget_calib stage first")
        lv = cal[-1]["levels"]
    pol = {}
    for b in Bc["budgets"]:
        for p_ in policies:
            lev = 0.0 if p_ == "fixed" else lv[str(b)][{"drift": "drift_tau", "forget": "forget_lam"}[p_]]
            pol[f"{p_}{b}"] = (p_, lev, {"fixed_every": b})
    th = gate_thresholds(ctx, Bc["part"])[Bc["q"]]
    mode = cfg[Bc["part"]].get("mode", "abs")

    def pager():
        run = PagerRun(pol, cfg)
        run.gamma, run.theta, run.gate = Bc["gamma"], th, mode
        run.route, run.topk, run.readout = Bc["route"]
        return run
    cells = Bc["cells"]
    if getattr(ctx.args, "cells", None):                        # a shard: only these "task:length" cells
        want = {tuple(c.split(":")) for c in ctx.args.cells.split(",")}
        cells = [c for c in cells if (c[0], str(c[1])) in want]
    for task, L in cells:
        key = run_key({"stage": part, "v": VERSION, "task": task, "len": L,
                       **{k: v for k, v in Bc.items() if k != "cells"}, "levels": pol,
                       "depths": cfg["recall"]["depths"], "th": th, "block": R, "seed": seed})
        if ctx.logger.is_done(key):
            continue
        t0, rows = time.perf_counter(), []
        for d in cfg["recall"]["depths"]:
            for i in range(Bc["per_depth"]):
                rs = f"{seed}-{task}-{L}-{d}-{i}"
                ids, num, others, spans, pq = task_prompt(tok, task, L, d, random.Random(rs), Rc)
                c_ids, _, _, _, c_pq = task_prompt(tok, task, L, d, random.Random(rs), Rc, drop_target=True)

                def judge(out):
                    x = first_number(tok.decode(out))
                    return "ok" if x == num else ("distractor" if x in others else "other")
                reset()
                run = pager()
                states = blockwise(model, ids, pq, dev, run, R)
                crun = pager()
                blockwise(model, c_ids, c_pq, dev, crun, R)
                p1 = next(e for _, e, tgt in spans if tgt)
                row = {"depth": d, "i": i, "answer": num,
                       "base": judge(answer(model, ids, pq, states, dev, run, None, Bc["max_new"]))}
                for name in pol:
                    row[name] = judge(answer(model, ids, pq, states, dev, run, run.lp[name], Bc["max_new"]))
                    hit, gaps = 0, []
                    for lp in run.lp[name].values():
                        after = [p for p in lp.pos if p >= p1]
                        if after:
                            hit += after[0] in lp.last_top
                            gaps.append(after[0] - p1)
                    row[name + "_hit"] = hit / max(1, len(gaps))
                    row[name + "_gap"] = sum(gaps) / len(gaps) if gaps else None
                    row[name + "_anchors"] = run.n_anchors(name)
                    row[name + "_ctrl"] = judge(answer(model, ids, pq, states, dev, run, crun.lp[name], Bc["max_new"]))
                rows.append(row)
            print(f"[{part}] {task} L={L} depth {d} done ({time.perf_counter() - t0:.0f}s)", flush=True)
        names = ["base"] + [n for p in pol for n in (p, p + "_ctrl")]
        acc = {n: sum(r[n] == "ok" for r in rows) / len(rows) for n in names}
        distr = {n: sum(r[n] == "distractor" for r in rows) / len(rows) for n in names}
        by_depth = {n: {str(d): sum(r[n] == "ok" for r in rows if r["depth"] == d) / sum(r["depth"] == d for r in rows)
                        for d in cfg["recall"]["depths"]} for n in names}

        def mean(xs):
            xs = [x for x in xs if x is not None]
            return sum(xs) / len(xs) if xs else None
        diag = {p: {k: mean([r[f"{p}_{k}"] for r in rows]) for k in ("hit", "gap", "anchors")} for p in pol}
        ctx.logger.log(part, task=task, length=L, n=len(rows), acc=acc, distractor=distr, acc_by_depth=by_depth,
                       diag=diag, rows=rows, config=Bc, levels=lv, run_key=key, wall_s=time.perf_counter() - t0)
        ctx.logger.mark_done(key)
        print(f"[{part}] {task} L={L}: " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()) +
              "  | distractor answers: " + "  ".join(f"{n}:{a:.2f}" for n, a in distr.items() if a) +
              "  | anchors/layer, gap, hit: " + "  ".join(
                  f"{p}:{v['anchors']:.1f},{-1 if v['gap'] is None else v['gap']:.0f},{-1 if v['hit'] is None else v['hit']:.2f}"
                  for p, v in diag.items()) + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)
    if not Bc.get("ppl") or getattr(ctx.args, "no_ppl", False):
        return
    Pc = cfg["ppl"]
    key = run_key({"stage": part + "_ppl", "v": VERSION, "ppl": Pc, "levels": pol, "th": th, "block": R,
                   **{k: v for k, v in Bc.items() if k != "cells"}})
    if ctx.logger.is_done(key):
        return
    data = long_documents(tok, 16384, 8, ctx.big_out)
    t0, res = time.perf_counter(), {}
    for name in ["base"] + list(pol):
        losses, fused, seen = [], 0, 0
        for doc in data["docs"][:Pc["n_docs"]]:
            reset()
            run = pager() if name != "base" else PagerRun({}, cfg)
            if name != "base":
                run.fuse_with = run.lp[name]
            else:
                run.collect = False
            _, loss = blockwise(model, doc[:Pc["ctx"] + 1].tolist(), Pc["ctx"], dev, run, R, nll=True)
            losses.append(loss.cpu())
            if name != "base":
                fused += sum(p.fused for p in run.lp[name].values())
                seen += sum(p.seen for p in run.lp[name].values())
        t = torch.stack(losses)
        res[name] = {"ppl": math.exp(t.mean().item()), "fused_share": fused / max(1, seen),
                     "by_position": {f"{s}-{s + Pc['bin']}": math.exp(t[:, s:s + Pc["bin"]].mean().item())
                                     for s in range(0, t.shape[1], Pc["bin"])}}
    ctx.logger.log(part + "_ppl", ctx_len=Pc["ctx"], n_docs=Pc["n_docs"], source=data["source"], results=res,
                   run_key=key, wall_s=time.perf_counter() - t0)
    ctx.logger.mark_done(key)
    print(f"[{part}] PG19 ppl (fusion in every block): " + "  ".join(
        f"{n}: {v['ppl']:.3f}" + (f" (fused {v['fused_share']:.3f})" if n != "base" else "") for n, v in res.items()), flush=True)


@torch.no_grad()
def stage_throughput(ctx):
    """Wall time and peak memory of the paged path on a needle-free haystack: the prefill in one call (the
    base), the same prefill in read blocks of R with no pager ("blocks"), with a fixed pager storing anchors
    ("pager{b}", 1 anchor per b blocks), and with gated fusion in every block as well ("fused{b}"); then
    greedy decoding after the question without and with fusion (mean routes re-route at every token).
    Median of `reps` timed runs after one untimed warm-up run of every mode."""
    model, tok = ensure_model(ctx)
    cfg, dev, R, T = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg["throughput"]
    th = gate_thresholds(ctx, T["part"])[T["q"]]
    mode = cfg[T["part"]].get("mode", "abs")
    Rc = make_config(False)["recall"]
    gpu = torch.cuda.get_device_name(0)
    weights_mb = sum(t.numel() * t.element_size() for t in model.parameters()) / 2 ** 20

    def mb(ts):
        return sum(t.numel() * t.element_size() for t in ts) / 2 ** 20

    def timed(fn):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        return out, time.perf_counter() - t, torch.cuda.max_memory_allocated() / 2 ** 20

    def pager(b, fuse=False):
        run = PagerRun({"fixed": ("fixed", 0.0, {"fixed_every": b})}, cfg)
        run.gamma, run.theta, run.gate = T["gamma"], th, mode
        run.route, run.topk, run.readout = T["route"]
        if fuse:
            run.fuse_with = run.lp["fixed"]
        return run

    def plain():
        run = PagerRun({}, cfg)
        run.collect = False
        return run

    def dec(ids, pq, states, run, fuse_with):
        """question prefill (untimed), then T["decode"] greedy tokens (timed)"""
        run.collect, run.fuse_with = False, fuse_with
        P.post_hook = None if fuse_with is None else run.hook
        try:
            h, pkv, _ = run_segment(model, ids[pq:], dev, states)
            return timed(lambda: decode(model, h, pkv, T["decode"]))
        finally:
            P.post_hook, run.fuse_with = None, None

    def measure(L, reps):
        ids, pq = haystack_prompt(tok, L, random.Random(f"throughput-{L}"), Rc)
        modes = {"full": lambda: run_segment(model, ids[:pq], dev)[2],
                 "blocks": lambda: blockwise(model, ids, pq, dev, plain(), R)}
        for b in T["budgets"]:
            modes[f"pager{b}"] = lambda b=b: blockwise(model, ids, pq, dev, pager(b), R)
            modes[f"fused{b}"] = lambda b=b: blockwise(model, ids, pq, dev, pager(b, True), R)
        res = {"tokens": pq}
        for name, fn in modes.items():
            ts, mem = [], 0.0
            try:
                for _ in range(reps):
                    reset()
                    _, t, m = timed(fn)
                    ts.append(t)
                    mem = max(mem, m)
                res[name] = {"s": sorted(ts)[len(ts) // 2], "tok_s": pq / sorted(ts)[len(ts) // 2], "peak_mb": mem}
            except torch.cuda.OutOfMemoryError:
                res[name] = None
        reset()
        res["state_mb"] = mb(run_segment(model, ids[:pq], dev)[2].values())
        for b in T["budgets"]:
            reset()
            run = pager(b)
            states = blockwise(model, ids, pq, dev, run, R)
            lp = run.lp["fixed"].values()
            res[f"anchors{b}"] = {"per_layer": run.n_anchors("fixed"), "mb": mb(t for x in lp for t in (*x.S, *x.W, *x.K, *x.M)),
                                  "mb_state_only": mb(t for x in lp for t in (*x.S, *x.K, *x.M))}
            for name, fw in (("decode_base", None), (f"decode_fused{b}", run.lp["fixed"])):
                if name in res:
                    continue
                ts, mem = [], 0.0
                for _ in range(reps):
                    _, t, m = dec(ids, pq, states, run, fw)
                    ts.append(t)
                    mem = max(mem, m)
                t = sorted(ts)[len(ts) // 2]
                res[name] = {"ms_tok": 1e3 * t / T["decode"], "peak_mb": mem}
        return res

    measure(min(T["lengths"]), 1)                                                       # warm-up
    for L in T["lengths"]:
        key = run_key({"stage": "throughput", "v": VERSION, "len": L, **{k: v for k, v in T.items() if k != "lengths"},
                       "th": th, "block": R, "gpu": gpu})
        if ctx.logger.is_done(key):
            continue
        t0 = time.perf_counter()
        res = measure(L, T["reps"])
        ctx.logger.log("throughput", length=L, gpu=gpu, weights_mb=weights_mb, res=res, config=T, run_key=key,
                       wall_s=time.perf_counter() - t0)
        ctx.logger.mark_done(key)

        def f(n):
            v = res[n]
            return f"{n} OOM" if v is None else f"{n} {v['s']:.2f}s ({v['tok_s'] / 1e3:.1f}K tok/s, peak {v['peak_mb']:.0f} MB)"
        print(f"[throughput] L={L} ({res['tokens']} tokens, {gpu}): " + "  ".join(
            f(n) for n in res if n in ("full", "blocks") or n.startswith(("pager", "fused"))) +
            "  | decode ms/token: " + "  ".join(f"{n[7:]} {v['ms_tok']:.1f}" for n, v in res.items() if n.startswith("decode")) +
            f"  | state {res['state_mb']:.1f} MB, anchors: " + "  ".join(
                f"b{n[7:]} {v['per_layer']:.1f}/layer {v['mb']:.0f} MB" for n, v in res.items() if n.startswith("anchors")) +
            f"  ({time.perf_counter() - t0:.0f}s)", flush=True)


def multi_table(recs, event="multi"):
    mu = sorted((r for r in recs if r.get("event") == event), key=lambda r: (r["task"], r["length"]))
    lines = []
    for task in sorted({r["task"] for r in mu}):
        rs = [r for r in mu if r["task"] == task]
        c = rs[0]["config"]
        lines += ["", f"## {task} ({event}): gamma {c['gamma']}, {c['part']} gate q{c['q']}, question fusion; ctrl = anchors from "
                  f"the prompt without the queried needle(s); [d] = share answering a distractor", "",
                  "| condition | " + " | ".join(f"{r['length'] // 1024}K (n={r['n']})" for r in rs) + " |",
                  "|---" * (len(rs) + 1) + "|"]
        for n in rs[0]["acc"]:
            cells = []
            for r in rs:
                b = sum(1 for x in r["rows"] if x[n] == "ok" and x["base"] != "ok")
                cc = sum(1 for x in r["rows"] if x["base"] == "ok" and x[n] != "ok")
                cells.append(f"{r['acc'][n]:.2f}" + ("" if n == "base" else f" (+{b}/-{cc}, p={mcnemar_p(b, cc):.3f})") +
                             (f" [d {r['distractor'][n]:.2f}]" if r["distractor"][n] else ""))
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
        if "diag" in rs[0]:
            lines += ["", "Route hit (first anchor after the target needle in the top-k): " + "; ".join(
                f"{r['length'] // 1024}K " + ", ".join(f"{p} {v['route_hit']:.2f}" for p, v in r["diag"].items()) for r in rs)]
        for r in rs:
            lines.append(f"- {r['length'] // 1024}K by depth: " + "; ".join(
                f"{n} " + "/".join(f"{v:.2f}" for v in r["acc_by_depth"][n].values()) for n in r["acc"]))
    return lines


def stage_summary(ctx):
    recs = list(read_jsonl(ctx.logger.path))
    lines = ["# vSSM-Pager (training-free) on Gated DeltaNet 1.3B", ""]
    cal = [r for r in recs if r.get("event") == "calibration"]
    if cal:
        c = cal[-1]
        lines += [f"Calibration (needle-free haystack): drift tau = {c['drift_tau']:.4f} ({c['drift_n']:.1f} anchors/layer), "
                  f"forget lam = {c['forget_lam']:.3g} ({c['forget_n']:.1f}); target {c['target']} (= fixed).", ""]
    rec = sorted((r for r in recs if r.get("event") == "pager_recall"), key=lambda r: r["length"])
    if rec:
        names = list(rec[0]["acc"])
        lines += ["## Passkey (paired; ctrl = anchors from the same prompt without the needle)", "",
                  "| condition | " + " | ".join(f"{r['length'] // 1024}K (n={r['n']})" for r in rec) + " |",
                  "|---" * (len(rec) + 1) + "|"]
        for n in names:
            cells = []
            for r in rec:
                b = sum(1 for x in r["rows"] if x[n] and not x["base"])
                c = sum(1 for x in r["rows"] if x["base"] and not x[n])
                cells.append(f"{r['acc'][n]:.2f}" + ("" if n == "base" else f" (+{b}/-{c}, p={mcnemar_p(b, c):.3f})"))
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
        lines += ["", "| policy | " + " | ".join(f"{r['length'] // 1024}K anchors/layer, route hit" for r in rec) + " |",
                  "|---" * (len(rec) + 1) + "|"]
        for p in rec[0]["diag"]:
            lines.append(f"| {p} | " + " | ".join(f"{r['diag'][p]['anchors']:.1f}, {r['diag'][p]['route_hit']:.2f}"
                                                  for r in rec) + " |")
        lines += ["", "By depth:", ""]
        for r in rec:
            lines.append(f"- {r['length'] // 1024}K: " + "; ".join(
                f"{n} " + "/".join(f"{v:.2f}" for v in r["acc_by_depth"][n].values()) for n in names))
        lines.append("")
    ppl = [r for r in recs if r.get("event") == "pager_ppl"]
    if ppl:
        p = ppl[-1]
        lines += [f"## PG19 perplexity, {p['ctx_len']} tokens, {p['n_docs']} books, fusion in every block", "",
                  "| condition | ppl | " + " | ".join(p["results"]["base"]["by_position"]) + " |",
                  "|---" * (len(p["results"]["base"]["by_position"]) + 2) + "|"]
        for n, v in p["results"].items():
            lines.append(f"| {n} | {v['ppl']:.3f} | " + " | ".join(f"{x:.2f}" for x in v["by_position"].values()) + " |")
    for part in ("gate", "gate2"):
        lines += gate_table(recs, part)
    ver = sorted((r for r in recs if r.get("event") == "verify"), key=lambda r: r["length"])
    if ver:
        lines += ["", f"## Verification: gamma {ver[0]['config']['gamma']}, {ver[0]['config']['part']} gate at "
                  f"q{ver[0]['config']['q']}, fused through the whole prefill", "",
                  "| condition | " + " | ".join(f"{r['length'] // 1024}K (n={r['n']})" for r in ver) + " |",
                  "|---" * (len(ver) + 1) + "|"]
        for n in ver[0]["acc"]:
            cells = []
            for r in ver:
                b = sum(1 for x in r["rows"] if x[n] and not x["base"])
                c = sum(1 for x in r["rows"] if x["base"] and not x[n])
                cells.append(f"{r['acc'][n]:.2f}" + ("" if n == "base" else f" (+{b}/-{c}, p={mcnemar_p(b, c):.3f})"))
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
        lines += ["", "Prefill token-heads fused: " + ", ".join(f"{r['length'] // 1024}K {r['prefill_fused_share']:.3f}"
                                                         for r in ver), ""]
        for r in ver:
            lines.append(f"- {r['length'] // 1024}K by depth: " + "; ".join(
                f"{n} " + "/".join(f"{v:.2f}" for v in r["acc_by_depth"][n].values()) for n in r["acc"]))
    lines += multi_table(recs) + multi_table(recs, "kc") + multi_table(recs, "kc2") + multi_table(recs, "kc3") + multi_table(recs, "kc4")
    path = os.path.join(ctx.out, "pager_summary.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def gate_table(recs, part):
    lines = []
    gr = sorted((r for r in recs if r.get("event") == "gate_recall" and r.get("part", "gate") == part),
                key=lambda r: r["length"])
    gp = [r for r in recs if r.get("event") == "gate_ppl" and r.get("part", "gate") == part]
    gc = [r for r in recs if r.get("event") == "gate_calibration" and r.get("part", "gate") == part]
    if gr and gp:
        base_ppl = gp[-1]["results"]["base"]["ppl"]
        mode = gc[-1].get("mode", "abs") if gc else "abs"
        lines += ["", f"## Perplexity fix ({part}): gamma and {mode} gate (fixed policy); _qX = gate at the X "
                  f"quantile of the PG19 gate score", ""]
        if gc:
            lines += ["Share of passkey-question token-heads that clear each gate: " +
                      ", ".join(f"q{q}: {v:.2f}" for q, v in gc[-1]["question_pass_rate"].items()), ""]
        lines += ["| variant | " + " | ".join(f"recall {r['length'] // 1024}K" for r in gr) +
                  " | PG19 ppl | change | fused share |", "|---" * (len(gr) + 4) + "|"]
        for n in gr[0]["acc"]:
            pr = gp[-1]["results"].get(n, {})
            cells = []
            for r in gr:
                b = sum(1 for x in r["rows"] if x[n] and not x["base"])
                c = sum(1 for x in r["rows"] if x["base"] and not x[n])
                cells.append(f"{r['acc'][n]:.2f}" + ("" if n == "base" else f" (+{b}/-{c})"))
            fs = pr.get("fused_share")
            lines.append(f"| {n} | " + " | ".join(cells) + f" | {pr.get('ppl', float('nan')):.3f} | "
                         f"{100 * (pr.get('ppl', base_ppl) / base_ppl - 1):+.1f}% | {'-' if fs is None else f'{fs:.3f}'} |")
    return lines


STAGES = {"selftest": stage_selftest, "calibrate": stage_calibrate, "recall": stage_recall, "ppl": stage_ppl,
          "gate_calib": stage_gate_calib, "gate_eval": stage_gate_eval,
          "verify": stage_verify, "multi": stage_multi, "kc": stage_kc,
          "kc2": lambda ctx: stage_kc(ctx, "kc2"), "kc3": lambda ctx: stage_kc(ctx, "kc3"),
          "kc4": lambda ctx: stage_kc(ctx, "kc4"),
          "budget_calib": stage_budget_calib, "budget": stage_budget, "throughput": stage_throughput,
          "confirm": lambda ctx: stage_budget(ctx, "confirm"),
          "gate2_calib": lambda ctx: stage_gate_calib(ctx, "gate2"), "gate2_eval": lambda ctx: stage_gate_eval(ctx, "gate2"),
          "summary": stage_summary}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stages", default=",".join(ALL_STAGES))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dtype", default="fp16", choices=["auto", "fp16", "fp32"])
    ap.add_argument("--no-drive", action="store_true")
    ap.add_argument("--cells", default="", help='budget / confirm: run only these cells, e.g. "passkey:32768", '
                    '"none" for none')
    ap.add_argument("--no-ppl", action="store_true", help="budget / confirm: skip the PG19 perplexity")
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU runtime")
    big = output_dir(use_drive=not args.no_drive, subdir="MyDrive/vssm_pager_big", fallback="./vssm_pager_big_out")
    out = os.path.join(big, "pager_quick" if args.quick else "pager")
    os.makedirs(out, exist_ok=True)
    cfg = json.loads(json.dumps(CFG))
    if args.quick:
        cfg.update(json.loads(json.dumps(QUICK)))
    logger = JSONLLogger(os.path.join(out, "pager_metrics.jsonl"))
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
            if s in ("selftest", "calibrate"):
                break
    logger.log("session_end", failed=failed)
    print(f"\n[main] done. failed stages: {failed or 'none'}. log: {logger.path}")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
