import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
reps = [
('''from big_baseline import DEFAULT_MODEL, NOISE, first_number, long_documents, make_config''',
'''from big_baseline import (DEFAULT_MODEL, KEY_WORDS, NOISE, VAR_NAMES, first_number, long_documents, make_config,
                          recall_sample)'''),
('''       "verify": {"part": "gate2", "gamma": 0.5, "q": 0.9, "lengths": [8192, 16384]}}
QUICK''',
'''       "verify": {"part": "gate2", "gamma": 0.5, "q": 0.9, "lengths": [8192, 16384]},
       # multi-key needle and variable tracking with the chosen gated fusion, every policy
       "multi": {"tasks": ["multikey", "vartrack"], "lengths": [2048, 4096, 8192, 16384], "per_depth": 8,
                 "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9}}
QUICK'''),
('''         "verify": {"part": "gate2", "gamma": 0.5, "q": 0.9, "lengths": [4096]}}''',
'''         "verify": {"part": "gate2", "gamma": 0.5, "q": 0.9, "lengths": [4096]},
         "multi": {"tasks": ["multikey", "vartrack"], "lengths": [4096], "per_depth": 1, "max_new": 16,
                   "part": "gate2", "gamma": 0.5, "q": 0.9}}'''),
('''# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def levels(ctx):''',
'''def task_prompt(tok, task, length, depth, rng, c, drop_target=False):
    """recall_sample(task, ...) for multikey / vartrack (same rng use and ids; checked in stage_multi), plus
    the distractor numbers, the token spans (start, end, is_target) of every needle in context order, and the
    query start. drop_target leaves the queried needle(s) out, with the same noise and distractors: the
    control prompt."""
    if task == "multikey":
        keys = rng.sample(KEY_WORDS, c["multikey_needles"])
        nums = [str(rng.randint(1000000, 9999999)) for _ in keys]
        pos = sorted(rng.uniform(0.05, 0.95) for _ in keys)
        target = rng.randrange(len(keys))
        pos[target] = depth
        needles = [(p, f"One of the special magic numbers for {kw} is: {n}. ", j == target)
                   for j, (p, kw, n) in enumerate(zip(pos, keys, nums))]
        num, others = nums[target], [n for j, n in enumerate(nums) if j != target]
        query = (f"\\nWhat is the special magic number for {keys[target]} mentioned in the provided text? "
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
        query = f"\\nQuestion: What is the value of VAR {names[h - 1]}? Answer: The value of VAR {names[h - 1]} is"
    else:
        raise ValueError(task)
    head = ("There is important information hidden inside a lot of irrelevant text. Find it and memorize it. "
            "I will quiz you about the important information there.\\n")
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
def levels(ctx):'''),
('''def stage_summary(ctx):''',
'''@torch.no_grad()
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


def multi_table(recs):
    mu = sorted((r for r in recs if r.get("event") == "multi"), key=lambda r: (r["task"], r["length"]))
    lines = []
    for task in sorted({r["task"] for r in mu}):
        rs = [r for r in mu if r["task"] == task]
        c = rs[0]["config"]
        lines += ["", f"## {task}: gamma {c['gamma']}, {c['part']} gate q{c['q']}, question fusion; ctrl = anchors from "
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
        lines += ["", "Route hit (first anchor after the target needle in the top-k): " + "; ".join(
            f"{r['length'] // 1024}K " + ", ".join(f"{p} {v['route_hit']:.2f}" for p, v in r["diag"].items()) for r in rs)]
        for r in rs:
            lines.append(f"- {r['length'] // 1024}K by depth: " + "; ".join(
                f"{n} " + "/".join(f"{v:.2f}" for v in r["acc_by_depth"][n].values()) for n in r["acc"]))
    return lines


def stage_summary(ctx):'''),
('''    path = os.path.join(ctx.out, "pager_summary.md")
    with open(path, "w") as f:''',
'''    lines += multi_table(recs)
    path = os.path.join(ctx.out, "pager_summary.md")
    with open(path, "w") as f:'''),
('''          "verify": stage_verify,''', '''          "verify": stage_verify, "multi": stage_multi,'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("patched", p)
