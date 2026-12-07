import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
reps = [
('''        chosen on the first multi-token call (the question) and kept while decoding. readout "state" fuses''',
'''        chosen on the first multi-token call (the question) and kept while decoding; "z": like "max" on
        scores standardised over the anchors per token and head, so a key that matches one anchor outranks a
        template that matches several (contrastive routing). readout "state" fuses'''),
('''        if route == "max":
            if self.locked is None or q.shape[1] > 1:
                self.locked = s.amax(0).mean(0).topk(kk).indices''',
'''        if route in ("max", "z"):
            if self.locked is None or q.shape[1] > 1:
                r = s
                if route == "z" and s.shape[-1] > 1:
                    r = (s - s.mean(-1, keepdim=True)) / s.std(-1, keepdim=True).clamp_min(1e-4)
                self.locked = r.amax(0).mean(0).topk(kk).indices'''),
# ---- config: second key-conditioned sweep
('''                           ["max", 2, "delta"]]}}
QUICK''',
'''                           ["max", 2, "delta"]]},
       # contrastive (z-scored) routing; mean4_state / mean4_delta are in the kc results on the same prompts
       "kc2": {"cells": [["passkey", 16384], ["multikey", 8192], ["multikey", 16384], ["vartrack", 8192],
                         ["vartrack", 16384]], "per_depth": 8, "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9,
               "variants": [["z", 1, "state"], ["z", 1, "delta"], ["z", 2, "delta"], ["z", 4, "delta"]]}}
QUICK'''),
('''                "gamma": 0.5, "q": 0.9, "variants": [["mean", 4, "state"], ["max", 1, "delta"]]}}''',
'''                "gamma": 0.5, "q": 0.9, "variants": [["mean", 4, "state"], ["max", 1, "delta"]]},
         "kc2": {"cells": [["multikey", 4096]], "per_depth": 1, "max_new": 16, "part": "gate2",
                 "gamma": 0.5, "q": 0.9, "variants": [["z", 1, "delta"]]}}'''),
# ---- stage_kc takes a part; route-hit diagnostic per variant
('''def stage_kc(ctx):''', '''def stage_kc(ctx, part="kc"):'''),
('''    cfg, dev, R, Kc = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg["kc"]''',
'''    cfg, dev, R, Kc = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg[part]'''),
('''        key = run_key({"stage": "kc", "v": VERSION,''', '''        key = run_key({"stage": part, "v": VERSION,'''),
('''                row = {"depth": d, "i": i, "answer": num,
                       "base": judge(answer(model, ids, pq, states, dev, run, None, Kc["max_new"]))}
                for v in variants:
                    run.route, run.topk, run.readout = v
                    row[vkey(v)] = judge(answer(model, ids, pq, states, dev, run, run.lp["fixed"], Kc["max_new"]))''',
'''                row = {"depth": d, "i": i, "answer": num,
                       "base": judge(answer(model, ids, pq, states, dev, run, None, Kc["max_new"]))}
                p1 = next(e for _, e, tgt in spans if tgt)
                for v in variants:
                    run.route, run.topk, run.readout = v
                    row[vkey(v)] = judge(answer(model, ids, pq, states, dev, run, run.lp["fixed"], Kc["max_new"]))
                    hit, exists = 0, 0     # share of layers whose top-k holds the first anchor after the target
                    for lp in run.lp["fixed"].values():
                        after = [p for p in lp.pos if p >= p1]
                        if after:
                            exists += 1
                            hit += after[0] in lp.last_top
                    row[vkey(v) + "_hit"] = hit / max(1, exists)'''),
('''        ctx.logger.log("kc", task=task, length=L, n=len(rows), acc=acc, distractor=distr, acc_by_depth=by_depth,
                       rows=rows, config=Kc, run_key=key, wall_s=time.perf_counter() - t0)''',
'''        diag = {vkey(v): {"route_hit": sum(r[vkey(v) + "_hit"] for r in rows) / len(rows)} for v in variants}
        ctx.logger.log(part, task=task, length=L, n=len(rows), acc=acc, distractor=distr, acc_by_depth=by_depth,
                       diag=diag, rows=rows, config=Kc, run_key=key, wall_s=time.perf_counter() - t0)'''),
('''        print(f"[kc] {task} L={L}: " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()) +
              "  | distractor answers: " + "  ".join(f"{n}:{a:.2f}" for n, a in distr.items() if a) +''',
'''        print(f"[{part}] {task} L={L}: " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()) +
              "  | distractor answers: " + "  ".join(f"{n}:{a:.2f}" for n, a in distr.items() if a) +
              "  | route hit: " + "  ".join(f"{n}:{v['route_hit']:.2f}" for n, v in diag.items()) +'''),
('''            print(f"[kc] {task} L={L} depth {d} done''', '''            print(f"[{part}] {task} L={L} depth {d} done'''),
('''    lines += multi_table(recs) + multi_table(recs, "kc")''',
'''    lines += multi_table(recs) + multi_table(recs, "kc") + multi_table(recs, "kc2")'''),
('''"multi": stage_multi, "kc": stage_kc,''', '''"multi": stage_multi, "kc": stage_kc,
          "kc2": lambda ctx: stage_kc(ctx, "kc2"),'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("patched", p)
