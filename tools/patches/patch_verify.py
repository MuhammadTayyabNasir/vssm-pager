import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
reps = [
('''                 "variants": [[0.25, 0.5], [0.25, 0.9], [0.25, 0.97], [0.5, 0.9], [0.5, 0.97]],
                 "lengths": [8192, 16384]}}''',
'''                 "variants": [[0.25, 0.5], [0.25, 0.9], [0.25, 0.97], [0.5, 0.9], [0.5, 0.97]],
                 "lengths": [8192, 16384]},
       # the chosen configuration, fused through the whole prefill as a deployed pager would
       "verify": {"part": "gate2", "gamma": 0.5, "q": 0.9, "lengths": [8192, 16384]}}'''),
('''                   "variants": [[0.25, 0.9]], "lengths": [4096]}}''',
'''                   "variants": [[0.25, 0.9]], "lengths": [4096]},
         "verify": {"part": "gate2", "gamma": 0.5, "q": 0.9, "lengths": [4096]}}'''),
('''def stage_summary(ctx):''',
'''@torch.no_grad()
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


def stage_summary(ctx):'''),
('''    for part in ("gate", "gate2"):
        lines += gate_table(recs, part)''',
'''    for part in ("gate", "gate2"):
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
                f"{n} " + "/".join(f"{v:.2f}" for v in r["acc_by_depth"][n].values()) for n in r["acc"]))'''),
('''          "gate2_calib": lambda ctx: stage_gate_calib(ctx, "gate2"),''',
'''          "verify": stage_verify,
          "gate2_calib": lambda ctx: stage_gate_calib(ctx, "gate2"),'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("patched", p)
