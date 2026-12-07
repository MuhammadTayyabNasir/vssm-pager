import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
reps = [
# ---- pager: segment deltas, locked key routing
('''        self.last_top = []
        self.fused = self.seen = 0
        self._new_segment(None)''',
'''        self.last_top = []
        self.fused = self.seen = 0
        self.W = []                # per anchor: content written in its own segment (see fuse, readout "delta")
        self.locked = None         # anchors chosen on the question when route == "max"
        self._new_segment(None)'''),
('''        self.cum = 0.0
        self.S_last = S_last''',
'''        self.cum = 0.0
        self.cumh = None           # per-head sum of log decay since the last anchor
        self.S_last = S_last'''),
('''        self.cum += la.sum(0).mean().item()''',
'''        self.cum += la.sum(0).mean().item()
        self.cumh = la.sum(0) if self.cumh is None else self.cumh + la.sum(0)'''),
('''            self.S.append(Se.half())''',
'''            # W = S_i - prod(a) S_{i-1}: decay is exact, the delta rule's overwrite of older content is ignored
            W = Se if self.S_last is None else Se - torch.exp(self.cumh.float())[:, None, None] * self.S_last.float()
            self.W.append(W.half())
            self.S.append(Se.half())'''),
('''    def fuse(self, o, q, gamma, theta=None, record=None, gate="abs"):''',
'''    def fuse(self, o, q, gamma, theta=None, record=None, gate="abs", route="mean", topk=None, readout="state"):'''),
('''        the query better than the present does."""''',
'''        the query better than the present does.
        route "mean": top-k anchors by the router score averaged over tokens and heads, recomputed at every
        call (so at every decoded token); "max": top-k by the best single token's score (mean over heads),
        chosen on the first multi-token call (the question) and kept while decoding. readout "state" fuses
        S_i q, "delta" fuses W_i q (only the anchor's own segment)."""'''),
('''        top = s.mean((0, 1)).topk(min(cfg["top_k"], len(self.S))).indices''',
'''        kk = min(topk or cfg["top_k"], len(self.S))
        if route == "max":
            if self.locked is None or q.shape[1] > 1:
                self.locked = s.amax(0).mean(0).topk(kk).indices
            top = self.locked
        else:
            top = s.mean((0, 1)).topk(kk).indices'''),
('''        Sk = torch.stack([self.S[i] for i in top.tolist()]).float()''',
'''        Sk = torch.stack([(self.W if readout == "delta" else self.S)[i] for i in top.tolist()]).float()'''),
('''        self.gate = "abs"

    def hook''',
'''        self.gate = "abs"
        self.route, self.topk, self.readout = "mean", None, "state"

    def hook'''),
('''None if self.record is None else self.record.setdefault(li, []), self.gate)''',
'''None if self.record is None else self.record.setdefault(li, []), self.gate,
                                        self.route, self.topk, self.readout)'''),
('''    run.collect, run.fuse_with = False, fuse_with
    P.post_hook = run.hook''',
'''    run.collect, run.fuse_with = False, fuse_with
    for lp in (fuse_with or {}).values():
        lp.locked = None
    P.post_hook = run.hook'''),
# ---- passkey in task_prompt (same as recall_sample)
('''    if task == "multikey":
        keys = rng.sample(KEY_WORDS''',
'''    if task == "passkey":
        num = str(rng.randint(10000, 99999))
        needles = [(depth, f"The pass key is {num}. Remember it. {num} is the pass key. ", True)]
        others = []
        query = "\\nWhat is the pass key? The pass key is"
    elif task == "multikey":
        keys = rng.sample(KEY_WORDS'''),
# ---- config
('''                 "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9}}
QUICK''',
'''                 "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9},
       # key-conditioned retrieval, fixed policy, same prompts as "multi"; variants = (route, k, readout)
       "kc": {"cells": [["passkey", 16384], ["multikey", 8192], ["multikey", 16384], ["vartrack", 8192],
                        ["vartrack", 16384]], "per_depth": 8, "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9,
              "variants": [["mean", 4, "state"], ["max", 1, "state"], ["max", 1, "delta"], ["mean", 4, "delta"],
                           ["max", 2, "delta"]]}}
QUICK'''),
('''
                   "part": "gate2", "gamma": 0.5, "q": 0.9}}''',
'''
                   "part": "gate2", "gamma": 0.5, "q": 0.9},
         "kc": {"cells": [["passkey", 4096], ["multikey", 4096]], "per_depth": 1, "max_new": 16, "part": "gate2",
                "gamma": 0.5, "q": 0.9, "variants": [["mean", 4, "state"], ["max", 1, "delta"]]}}'''),
# ---- stage
('''def multi_table(recs):
    mu = sorted((r for r in recs if r.get("event") == "multi"), key=lambda r: (r["task"], r["length"]))''',
'''def vkey(v):
    return f"{v[0]}{v[1]}_{v[2]}"


@torch.no_grad()
def stage_kc(ctx):
    """Key-conditioned retrieval with the fixed pager and the chosen gated fusion on the question. Variants
    (route, k, readout), see LayerPager.fuse; mean4_state is the pager as run so far. Same prompts as the
    multi stage (paired); ctrl = anchors from the prompt without the queried needle(s)."""
    model, tok = ensure_model(ctx)
    cfg, dev, R, Kc = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg["kc"]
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
        key = run_key({"stage": "kc", "v": VERSION, "task": task, "len": L, **{k: v for k, v in Kc.items() if k != "cells"},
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
                for v in variants:
                    run.route, run.topk, run.readout = v
                    row[vkey(v)] = judge(answer(model, ids, pq, states, dev, run, run.lp["fixed"], Kc["max_new"]))
                    row[vkey(v) + "_ctrl"] = judge(answer(model, ids, pq, states, dev, run, crun.lp["fixed"], Kc["max_new"]))
                rows.append(row)
            print(f"[kc] {task} L={L} depth {d} done ({time.perf_counter() - t0:.0f}s)", flush=True)
        names = ["base"] + [n for v in variants for n in (vkey(v), vkey(v) + "_ctrl")]
        acc = {n: sum(r[n] == "ok" for r in rows) / len(rows) for n in names}
        distr = {n: sum(r[n] == "distractor" for r in rows) / len(rows) for n in names}
        by_depth = {n: {str(d): sum(r[n] == "ok" for r in rows if r["depth"] == d) / sum(r["depth"] == d for r in rows)
                        for d in cfg["recall"]["depths"]} for n in names}
        ctx.logger.log("kc", task=task, length=L, n=len(rows), acc=acc, distractor=distr, acc_by_depth=by_depth,
                       rows=rows, config=Kc, run_key=key, wall_s=time.perf_counter() - t0)
        ctx.logger.mark_done(key)
        print(f"[kc] {task} L={L}: " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()) +
              "  | distractor answers: " + "  ".join(f"{n}:{a:.2f}" for n, a in distr.items() if a) +
              f"  ({time.perf_counter() - t0:.0f}s)", flush=True)


def multi_table(recs, event="multi"):
    mu = sorted((r for r in recs if r.get("event") == event), key=lambda r: (r["task"], r["length"]))'''),
('''        lines += ["", f"## {task}: gamma {c['gamma']}, {c['part']} gate q{c['q']}, question fusion; ctrl = anchors from "''',
'''        lines += ["", f"## {task} ({event}): gamma {c['gamma']}, {c['part']} gate q{c['q']}, question fusion; ctrl = anchors from "'''),
('''        lines += ["", "Route hit (first anchor after the target needle in the top-k): " + "; ".join(
            f"{r['length'] // 1024}K " + ", ".join(f"{p} {v['route_hit']:.2f}" for p, v in r["diag"].items()) for r in rs)]''',
'''        if "diag" in rs[0]:
            lines += ["", "Route hit (first anchor after the target needle in the top-k): " + "; ".join(
                f"{r['length'] // 1024}K " + ", ".join(f"{p} {v['route_hit']:.2f}" for p, v in r["diag"].items()) for r in rs)]'''),
('''    lines += multi_table(recs)''', '''    lines += multi_table(recs) + multi_table(recs, "kc")'''),
('''          "verify": stage_verify, "multi": stage_multi,''', '''          "verify": stage_verify, "multi": stage_multi, "kc": stage_kc,'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("patched", p)
