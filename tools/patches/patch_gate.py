import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
reps = [
# ---- fusion with an optional confidence gate and statistics
('''    def fuse(self, o, q):
        if not self.S:
            return o
        cfg = self.cfg
        qn = F.normalize(q[0].float(), dim=-1)                                          # (T, H, K)
        K, M = torch.stack(self.K).float(), torch.stack(self.M)                         # (N, H, m, K), (N, H, m)
        s = torch.einsum("thd,nhmd->thnm", qn, K).masked_fill(~M.permute(1, 0, 2)[None], -1e4).amax(-1)
''',
'''    def fuse(self, o, q, gamma, theta=None, record=None):
        """gamma: fusion weight; theta: confidence gate (fuse a token-head only if its best router score
        over all anchors is >= theta); record: list that collects those best scores."""
        if not self.S:
            return o
        cfg = self.cfg
        qn = F.normalize(q[0].float(), dim=-1)                                          # (T, H, K)
        K, M = torch.stack(self.K).float(), torch.stack(self.M)                         # (N, H, m, K), (N, H, m)
        s = torch.einsum("thd,nhmd->thnm", qn, K).masked_fill(~M.permute(1, 0, 2)[None], -1e4).amax(-1)
        best = s.amax(-1)                                                               # (T, H)
        if record is not None:
            record.append(best.flatten().cpu())
'''),
('''        r = rms_match(r, o32[:, :, None])
        return (o32 + cfg["gamma"] * (g[..., None] * r).sum(2))[None].to(o.dtype)''',
'''        r = rms_match(r, o32[:, :, None])
        f = (g[..., None] * r).sum(2)                                                   # (T, H, V)
        if theta is not None:
            keep = (best >= theta).float()
            f = f * keep[..., None]
            self.fused += keep.sum().item()
            self.seen += keep.numel()
        return (o32 + gamma * f)[None].to(o.dtype)'''),
('''        self.blocks = 0
        self.last_top = []''',
'''        self.blocks = 0
        self.last_top = []
        self.fused = self.seen = 0'''),
('''        self.fuse_with = None      # {layer: LayerPager} whose anchors are fused, or None
        self.pos_end = 0''',
'''        self.fuse_with = None      # {layer: LayerPager} whose anchors are fused, or None
        self.pos_end = 0
        self.gamma = cfg["gamma"]
        self.theta = None          # {layer: confidence threshold} or None (always fuse)
        self.record = None         # {layer: [best router scores]} or None'''),
('''            o = self.fuse_with[li].fuse(o, q)''',
'''            o = self.fuse_with[li].fuse(o, q, self.gamma, None if self.theta is None else self.theta[li],
                                        None if self.record is None else self.record.setdefault(li, []))'''),
# ---- config
('''       "ppl": {"ctx": 16384, "n_docs": 4, "bin": 2048}}''',
'''       "ppl": {"ctx": 16384, "n_docs": 4, "bin": 2048},
       # perplexity fix: confidence-gated fusion and a gamma sweep, fixed policy only. Gate thresholds are
       # per-layer quantiles of the best router score on PG19 books 4-5 (perplexity is measured on 0-3).
       "gate": {"quantiles": [0.9, 0.99, 0.999], "calib_docs": [4, 5], "probe_prompts": 5,
                "variants": [[0.25, None], [0.1, None], [0.25, 0.9], [0.25, 0.99], [0.25, 0.999],
                             [0.5, 0.99], [0.5, 0.999]],
                "lengths": [8192, 16384]}}'''),
('''         "ppl": {"ctx": 4096, "n_docs": 1, "bin": 1024}}''',
'''         "ppl": {"ctx": 4096, "n_docs": 1, "bin": 1024},
         "gate": {"quantiles": [0.9, 0.99], "calib_docs": [4], "probe_prompts": 1,
                  "variants": [[0.25, None], [0.25, 0.99]], "lengths": [4096]}}'''),
('''ALL_STAGES = ["selftest", "calibrate", "recall", "ppl", "summary"]''',
'''ALL_STAGES = ["selftest", "calibrate", "recall", "ppl", "gate_calib", "gate_eval", "summary"]'''),
# ---- stages
('''def stage_summary(ctx):''',
'''def vname(gamma, q):
    return f"g{gamma}" + ("" if q is None else f"_q{q}")


def gate_thresholds(ctx):
    cal = [r for r in read_jsonl(ctx.logger.path) if r.get("event") == "gate_calibration"]
    if not cal:
        raise RuntimeError("run gate_calib first")
    return {float(q): {int(li): t for li, t in th.items()} for q, th in cal[-1]["thresholds"].items()}


@torch.no_grad()
def stage_gate_calib(ctx):
    """Per-layer quantiles of the best router score with the fixed pager on held-out PG19 books (gamma 0,
    so nothing changes), and how many passkey question tokens clear each of them."""
    model, tok = ensure_model(ctx)
    cfg, dev, R, G = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg["gate"]
    key = run_key({"stage": "gate_calib", "v": VERSION, **G, "block": R, "layers": cfg["layers"]})
    if ctx.logger.is_done(key):
        return
    data = long_documents(tok, 16384, 8, ctx.big_out)
    rec = {}
    for di in G["calib_docs"]:
        run = PagerRun({"fixed": ("fixed", 0.0)}, cfg)
        run.fuse_with, run.gamma, run.record = run.lp["fixed"], 0.0, rec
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
        run.gamma, run.record = 0.0, qrec
        answer(model, ids, spans[2], states, dev, run, run.lp["fixed"], 1)
    qs = {li: torch.cat(v) for li, v in qrec.items()}
    pass_rate = {q: sum((qs[li] >= th[q][str(li)]).float().mean().item() for li in qs) / len(qs) for q in th}
    ctx.logger.log("gate_calibration", thresholds=th, question_pass_rate=pass_rate, run_key=key,
                   pg19_score_mean={str(li): sc.mean().item() for li, sc in scores.items()},
                   question_score_mean={str(li): sc.mean().item() for li, sc in qs.items()})
    ctx.logger.mark_done(key)
    print("[gate] thresholds (mean over layers): " +
          ", ".join(f"q{q}: {sum(t.values()) / len(t):.3f}" for q, t in th.items()) +
          "; share of passkey-question token-heads above them: " +
          ", ".join(f"q{q}: {v:.2f}" for q, v in pass_rate.items()), flush=True)


@torch.no_grad()
def stage_gate_eval(ctx):
    """Recall (question fusion) and PG19 perplexity (fusion in every block) for each (gamma, gate) variant
    of the fixed pager."""
    model, tok = ensure_model(ctx)
    cfg, dev, R, G, C = ctx.cfg, ctx.device, ctx.cfg["block"], ctx.cfg["gate"], ctx.cfg["recall"]
    ths = gate_thresholds(ctx)
    seed, Rc = make_config(False)["seed"], make_config(False)["recall"]
    variants = [tuple(v) for v in G["variants"]]
    for L in G["lengths"]:
        key = run_key({"stage": "gate_recall", "v": VERSION, "len": L, **G, "C": C, "th": ths, "block": R})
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
                    run.gamma, run.theta = gamma, (None if q is None else ths[q])
                    out = answer(model, ids, spans[2], states, dev, run, run.lp["fixed"], C["max_new"])
                    row[vname(gamma, q)] = first_number(tok.decode(out)) == num
                rows.append(row)
        names = ["base"] + [vname(*v) for v in variants]
        acc = {n: sum(r[n] for r in rows) / len(rows) for n in names}
        ctx.logger.log("gate_recall", length=L, n=len(rows), acc=acc, rows=rows, run_key=key,
                       wall_s=time.perf_counter() - t0)
        ctx.logger.mark_done(key)
        print(f"[gate] recall L={L}: " + "  ".join(f"{n}:{a:.2f}" for n, a in acc.items()), flush=True)
    Pc = cfg["ppl"]
    key = run_key({"stage": "gate_ppl", "v": VERSION, **G, "ppl": Pc, "th": ths, "block": R})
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
            _, loss = blockwise(model, doc[:Pc["ctx"] + 1].tolist(), Pc["ctx"], dev, run, R, nll=True)
            losses.append(loss.cpu())
            fused += sum(p.fused for p in run.lp["fixed"].values())
            seen += sum(p.seen for p in run.lp["fixed"].values())
        t = torch.stack(losses)
        res[name] = {"ppl": math.exp(t.mean().item()), "fused_share": (fused / seen) if seen else (None if v is None else 1.0)}
        print(f"[gate] ppl {name}: {res[name]['ppl']:.3f} (fused share {res[name]['fused_share']})", flush=True)
    ctx.logger.log("gate_ppl", results=res, n_docs=Pc["n_docs"], ctx_len=Pc["ctx"], run_key=key)
    ctx.logger.mark_done(key)


def stage_summary(ctx):'''),
# summary: gate tables
('''    path = os.path.join(ctx.out, "pager_summary.md")''',
'''    gr = sorted((r for r in recs if r.get("event") == "gate_recall"), key=lambda r: r["length"])
    gp = [r for r in recs if r.get("event") == "gate_ppl"]
    gc = [r for r in recs if r.get("event") == "gate_calibration"]
    if gr and gp:
        base_ppl = gp[-1]["results"]["base"]["ppl"]
        lines += ["", "## Perplexity fix: gamma and confidence gate (fixed policy)", ""]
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
    path = os.path.join(ctx.out, "pager_summary.md")'''),
('''STAGES = {"selftest": stage_selftest, "calibrate": stage_calibrate, "recall": stage_recall, "ppl": stage_ppl,''',
'''STAGES = {"selftest": stage_selftest, "calibrate": stage_calibrate, "recall": stage_recall, "ppl": stage_ppl,
          "gate_calib": stage_gate_calib, "gate_eval": stage_gate_eval,'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("patched", p)
