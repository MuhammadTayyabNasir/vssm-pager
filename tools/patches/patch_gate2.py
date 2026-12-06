import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
reps = [
# ---- margin gate: fuse only where an old anchor beats the recent context
('''    def fuse(self, o, q, gamma, theta=None, record=None):
        """gamma: fusion weight; theta: confidence gate (fuse a token-head only if its best router score
        over all anchors is >= theta); record: list that collects those best scores."""''',
'''    def fuse(self, o, q, gamma, theta=None, record=None, gate="abs"):
        """gamma: fusion weight; theta: gate threshold (fuse a token-head only if its gate score >= theta);
        record: list that collects the gate scores. gate "abs": score = best router score over all anchors;
        "margin": score = best score over the older anchors minus the best score over the recent context
        (the newest anchor's sketch and the keys written since it), i.e. fuse only where the past matches
        the query better than the present does."""'''),
('''        best = s.amax(-1)                                                               # (T, H)
        if record is not None:
            record.append(best.flatten().cpu())''',
'''        if gate == "margin":
            pres = s[:, :, -1]
            if self.buf_k is not None:
                pres = torch.maximum(pres, torch.einsum("thd,mhd->thm", qn, self.buf_k.float()).amax(-1))
            past = s[:, :, :-1].amax(-1) if s.shape[-1] > 1 else torch.full_like(pres, -2.0)
            score = past - pres
        else:
            score = s.amax(-1)                                                          # (T, H)
        if record is not None:
            record.append(score.flatten().cpu())'''),
('''            keep = (best >= theta).float()''', '''            keep = (score >= theta).float()'''),
('''        self.record = None         # {layer: [best router scores]} or None''',
'''        self.record = None         # {layer: [gate scores]} or None
        self.gate = "abs"'''),
('''                                        None if self.record is None else self.record.setdefault(li, []))''',
'''                                        None if self.record is None else self.record.setdefault(li, []), self.gate)'''),
# ---- config: second sweep with the margin gate (thresholds = per-layer quantiles of the PG19 margin)
('''                "lengths": [8192, 16384]}}''',
'''                "lengths": [8192, 16384]},
       "gate2": {"mode": "margin", "quantiles": [0.5, 0.9, 0.97], "calib_docs": [4, 5], "probe_prompts": 5,
                 "variants": [[0.25, 0.5], [0.25, 0.9], [0.25, 0.97], [0.5, 0.9], [0.5, 0.97]],
                 "lengths": [8192, 16384]}}'''),
('''                  "variants": [[0.25, None], [0.25, 0.99]], "lengths": [4096]}}''',
'''                  "variants": [[0.25, None], [0.25, 0.99]], "lengths": [4096]},
         "gate2": {"mode": "margin", "quantiles": [0.9], "calib_docs": [4], "probe_prompts": 1,
                   "variants": [[0.25, 0.9]], "lengths": [4096]}}'''),
# ---- stages take a part name
('''def gate_thresholds(ctx):
    cal = [r for r in read_jsonl(ctx.logger.path) if r.get("event") == "gate_calibration"]''',
'''def gate_thresholds(ctx, part="gate"):
    cal = [r for r in read_jsonl(ctx.logger.path)
           if r.get("event") == "gate_calibration" and r.get("part", "gate") == part]'''),
('''def stage_gate_calib(ctx):''', '''def stage_gate_calib(ctx, part="gate"):'''),
('''    cfg, dev, R, G = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg["gate"]
    key = run_key({"stage": "gate_calib", "v": VERSION, **G, "block": R, "layers": cfg["layers"]})''',
'''    cfg, dev, R, G = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg[part]
    mode = G.get("mode", "abs")
    key = run_key({"stage": "gate_calib", "part": part, "v": VERSION, **G, "block": R, "layers": cfg["layers"]})'''),
('''        run.fuse_with, run.gamma, run.record = run.lp["fixed"], 0.0, rec''',
'''        run.fuse_with, run.gamma, run.record, run.gate = run.lp["fixed"], 0.0, rec, mode'''),
('''        run.gamma, run.record = 0.0, qrec''', '''        run.gamma, run.record, run.gate = 0.0, qrec, mode'''),
('''    ctx.logger.log("gate_calibration", thresholds=th,''', '''    ctx.logger.log("gate_calibration", part=part, mode=mode, thresholds=th,'''),
('''def stage_gate_eval(ctx):''', '''def stage_gate_eval(ctx, part="gate"):'''),
('''    cfg, dev, R, G, C = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg["gate"], ctx.cfg["recall"]
    ths = gate_thresholds(ctx)''',
'''    cfg, dev, R, G, C = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg[part], ctx.cfg["recall"]
    mode = G.get("mode", "abs")
    ths = gate_thresholds(ctx, part)'''),
('''        key = run_key({"stage": "gate_recall", "v": VERSION,''', '''        key = run_key({"stage": "gate_recall", "part": part, "v": VERSION,'''),
('''                    run.gamma, run.theta = gamma, (None if q is None else ths[q])''',
'''                    run.gamma, run.theta, run.gate = gamma, (None if q is None else ths[q]), mode'''),
('''        ctx.logger.log("gate_recall", length=L,''', '''        ctx.logger.log("gate_recall", part=part, mode=mode, length=L,'''),
('''    key = run_key({"stage": "gate_ppl", "v": VERSION,''', '''    key = run_key({"stage": "gate_ppl", "part": part, "v": VERSION,'''),
('''                run.fuse_with, run.gamma, run.theta = run.lp["fixed"], v[0], (None if v[1] is None else ths[v[1]])''',
'''                run.fuse_with, run.gamma, run.theta = run.lp["fixed"], v[0], (None if v[1] is None else ths[v[1]])
                run.gate = mode'''),
('''    ctx.logger.log("gate_ppl", results=res,''', '''    ctx.logger.log("gate_ppl", part=part, mode=mode, results=res,'''),
# ---- summary: one table per part
('''    gr = sorted((r for r in recs if r.get("event") == "gate_recall"), key=lambda r: r["length"])
    gp = [r for r in recs if r.get("event") == "gate_ppl"]
    gc = [r for r in recs if r.get("event") == "gate_calibration"]
    if gr and gp:
        base_ppl = gp[-1]["results"]["base"]["ppl"]
        lines += ["", "## Perplexity fix: gamma and confidence gate (fixed policy)", ""]''',
'''    for part in ("gate", "gate2"):
        lines += gate_table(recs, part)
    path = os.path.join(ctx.out, "pager_summary.md")
    with open(path, "w") as f:
        f.write("\\n".join(lines) + "\\n")
    print("\\n".join(lines), flush=True)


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
                  f"quantile of the PG19 gate score", ""]'''),
('''                         f"{100 * (pr.get('ppl', base_ppl) / base_ppl - 1):+.1f}% | {'-' if fs is None else f'{fs:.3f}'} |")
    path = os.path.join(ctx.out, "pager_summary.md")
    with open(path, "w") as f:
        f.write("\\n".join(lines) + "\\n")
    print("\\n".join(lines), flush=True)''',
'''                         f"{100 * (pr.get('ppl', base_ppl) / base_ppl - 1):+.1f}% | {'-' if fs is None else f'{fs:.3f}'} |")
    return lines'''),
('''          "gate_calib": stage_gate_calib, "gate_eval": stage_gate_eval,''',
'''          "gate_calib": stage_gate_calib, "gate_eval": stage_gate_eval,
          "gate2_calib": lambda ctx: stage_gate_calib(ctx, "gate2"), "gate2_eval": lambda ctx: stage_gate_eval(ctx, "gate2"),'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("patched", p)
