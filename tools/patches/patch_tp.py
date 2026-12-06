"""Stage throughput for big_pager.py: wall time and memory of the paged path."""
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
s = s.replace("\r\n", "\n")


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


rep('''                  "route": ["mean_nf", 4, "state"]}}
QUICK''', '''                  "route": ["mean_nf", 4, "state"]},
       # wall time and memory of the paged path (fixed policy at 1 anchor per `budget` read blocks)
       "throughput": {"lengths": [4096, 8192, 16384, 32768], "reps": 3, "decode": 64, "budgets": [4, 8],
                      "part": "gate2", "gamma": 0.5, "q": 0.9, "route": ["mean_nf", 4, "state"]}}
QUICK''')
rep('''"part": "gate2", "gamma": 0.5, "q": 0.9, "route": ["mean_nf", 4, "state"]}}

''', '''"part": "gate2", "gamma": 0.5, "q": 0.9, "route": ["mean_nf", 4, "state"]},
         "throughput": {"lengths": [2048], "reps": 1, "decode": 8, "budgets": [4], "part": "gate2", "gamma": 0.5,
                        "q": 0.9, "route": ["mean_nf", 4, "state"]}}

''')
rep('''def multi_table(recs, event="multi"):''', '''@torch.no_grad()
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


def multi_table(recs, event="multi"):''')
rep('''          "budget_calib": stage_budget_calib, "budget": stage_budget,''',
    '''          "budget_calib": stage_budget_calib, "budget": stage_budget, "throughput": stage_throughput,''')
open(p, "w", encoding="utf-8", newline="").write(s.replace("\\n", nl) if False else s.replace("\n", nl))
