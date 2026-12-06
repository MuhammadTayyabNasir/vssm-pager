"""Per-pager config overrides in PagerRun, stages budget_calib and budget for big_pager.py."""
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
s = s.replace("\r\n", "\n")


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


rep('''                            ["omean_nf", 4, "state"], ["omax_nf", 1, "state"]]}}
QUICK''', '''                            ["omean_nf", 4, "state"], ["omax_nf", 1, "state"]]},
       # triggers under tighter budgets: 1 anchor per `budget` read blocks (4 = the 1 per 1024 tokens used so
       # far), drift / forget re-calibrated per budget; the default routing (mean_nf4_state)
       "budget": {"budgets": [4, 8, 16, 32], "calib_iters": 14,
                  "cells": [["passkey", 8192], ["passkey", 16384], ["multikey", 16384], ["vartrack", 16384]],
                  "per_depth": 8, "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9,
                  "route": ["mean_nf", 4, "state"]}}
QUICK''')
rep('''"gamma": 0.5, "q": 0.9, "variants": [["rmean_nf", 4, "state"], ["omax_nf", 1, "state"]]}}''',
    '''"gamma": 0.5, "q": 0.9, "variants": [["rmean_nf", 4, "state"], ["omax_nf", 1, "state"]]},
         "budget": {"budgets": [4, 8], "calib_iters": 3, "cells": [["passkey", 4096]], "per_depth": 1, "max_new": 16,
                    "part": "gate2", "gamma": 0.5, "q": 0.9, "route": ["mean_nf", 4, "state"]}}''')
rep('''        self.lp = {name: {li: LayerPager(pol, lev, cfg) for li in self.layers} for name, (pol, lev) in policies.items()}''',
    '''        # policies: {name: (policy, level)} or (policy, level, cfg overrides), e.g. {"fixed_every": 16}
        self.lp = {name: {li: LayerPager(pol, lev, {**cfg, **(ov[0] if ov else {})}) for li in self.layers}
                   for name, (pol, lev, *ov) in policies.items()}''')
rep('''def multi_table(recs, event="multi"):''', '''@torch.no_grad()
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
def stage_budget(ctx):
    """Triggers under tighter budgets: fixed / drift / forget at 1 anchor per `budget` read blocks, every
    pager in one prefill, the chosen gated fusion and routing. ctrl = anchors from the prompt without the
    queried needle(s); gap = tokens from the target needle's end to the first anchor after it (per layer)."""
    model, tok = ensure_model(ctx)
    cfg, dev, R, Bc = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg["budget"]
    Rc, seed = make_config(False)["recall"], make_config(False)["seed"]
    cal = [r for r in read_jsonl(ctx.logger.path) if r.get("event") == "budget_calibration"]
    if not cal:
        raise RuntimeError("run the budget_calib stage first")
    lv = cal[-1]["levels"]
    pol = {}
    for b in Bc["budgets"]:
        pol[f"fixed{b}"] = ("fixed", 0.0, {"fixed_every": b})
        pol[f"drift{b}"] = ("drift", lv[str(b)]["drift_tau"], {"fixed_every": b})
        pol[f"forget{b}"] = ("forget", lv[str(b)]["forget_lam"], {"fixed_every": b})
    th = gate_thresholds(ctx, Bc["part"])[Bc["q"]]
    mode = cfg[Bc["part"]].get("mode", "abs")

    def pager():
        run = PagerRun(pol, cfg)
        run.gamma, run.theta, run.gate = Bc["gamma"], th, mode
        run.route, run.topk, run.readout = Bc["route"]
        return run
    for task, L in Bc["cells"]:
        key = run_key({"stage": "budget", "v": VERSION, "task": task, "len": L,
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
            print(f"[budget] {task} L={L} depth {d} done ({time.perf_counter() - t0:.0f}s)", flush=True)
        names = ["base"] + [n for p in pol for n in (p, p + "_ctrl")]
        acc = {n: sum(r[n] == "ok" for r in rows) / len(rows) for n in names}
        distr = {n: sum(r[n] == "distractor" for r in rows) / len(rows) for n in names}
        by_depth = {n: {str(d): sum(r[n] == "ok" for r in rows if r["depth"] == d) / sum(r["depth"] == d for r in rows)
                        for d in cfg["recall"]["depths"]} for n in names}

        def mean(xs):
            xs = [x for x in xs if x is not None]
            return sum(xs) / len(xs) if xs else None
        diag = {p: {k: mean([r[f"{p}_{k}"] for r in rows]) for k in ("hit", "gap", "anchors")} for p in pol}
        ctx.logger.log("budget", task=task, length=L, n=len(rows), acc=acc, distractor=distr, acc_by_depth=by_depth,
                       diag=diag, rows=rows, config=Bc, levels=lv, run_key=key, wall_s=time.perf_counter() - t0)
        ctx.logger.mark_done(key)
        print(f"[budget] {task} L={L}: " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()) +
              "  | distractor answers: " + "  ".join(f"{n}:{a:.2f}" for n, a in distr.items() if a) +
              "  | anchors/layer, gap, hit: " + "  ".join(
                  f"{p}:{v['anchors']:.1f},{-1 if v['gap'] is None else v['gap']:.0f},{-1 if v['hit'] is None else v['hit']:.2f}"
                  for p, v in diag.items()) + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)


def multi_table(recs, event="multi"):''')
rep('''          "kc4": lambda ctx: stage_kc(ctx, "kc4"),''', '''          "kc4": lambda ctx: stage_kc(ctx, "kc4"),
          "budget_calib": stage_budget_calib, "budget": stage_budget,''')
open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", nl))
