"""Stage confirm for big_pager.py: stage_budget generalised (policies, seed tag, PG19 perplexity)."""
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
s = s.replace("\r\n", "\n")


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


rep('''       # wall time and memory of the paged path''', '''       # the chosen configuration (fixed, gate2, mean_nf4_state) at 1 anchor per 1K / 2K tokens on fresh prompts
       # (seed tag), up to 32K, plus PG19 perplexity with fusion in every block
       "confirm": {"budgets": [4, 8], "policies": ["fixed"], "seed_tag": "-confirm",
                   "cells": [["passkey", 8192], ["passkey", 16384], ["passkey", 32768], ["multikey", 8192],
                             ["multikey", 16384], ["vartrack", 8192], ["vartrack", 16384]],
                   "per_depth": 8, "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9,
                   "route": ["mean_nf", 4, "state"], "ppl": True},
       # wall time and memory of the paged path''')
rep('''         "throughput": {"lengths": [2048]''', '''         "confirm": {"budgets": [4], "policies": ["fixed"], "seed_tag": "-confirm", "cells": [["passkey", 4096]],
                     "per_depth": 1, "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9,
                     "route": ["mean_nf", 4, "state"], "ppl": True},
         "throughput": {"lengths": [2048]''')
rep('''def stage_budget(ctx):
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
        pol[f"forget{b}"] = ("forget", lv[str(b)]["forget_lam"], {"fixed_every": b})''',
    '''def stage_budget(ctx, part="budget"):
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
            pol[f"{p_}{b}"] = (p_, lev, {"fixed_every": b})''')
rep('''    for task, L in Bc["cells"]:
        key = run_key({"stage": "budget", "v": VERSION, "task": task, "len": L,''',
    '''    for task, L in Bc["cells"]:
        key = run_key({"stage": part, "v": VERSION, "task": task, "len": L,''')
rep('''            print(f"[budget] {task} L={L} depth {d} done''', '''            print(f"[{part}] {task} L={L} depth {d} done''')
rep('''        ctx.logger.log("budget", task=task, length=L,''', '''        ctx.logger.log(part, task=task, length=L,''')
rep('''        print(f"[budget] {task} L={L}: " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()) +''',
    '''        print(f"[{part}] {task} L={L}: " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()) +''')
rep('''                  for p, v in diag.items()) + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)


@torch.no_grad()
def stage_throughput(ctx):''', '''                  for p, v in diag.items()) + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)
    if not Bc.get("ppl"):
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
def stage_throughput(ctx):''')
rep('''"throughput": stage_throughput,''', '''"throughput": stage_throughput,
          "confirm": lambda ctx: stage_budget(ctx, "confirm"),''')
open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", nl))
