"""Round 27 design check (2026-12-17, CPU only, before any GPU row): which selection puts the needed fact in front of
the reader? MuSiQue-Ans dev positions 400-499 (the Round 26 questions, so these numbers are for design only).
per step: full = needed paragraph read whole; ans = a piece of the needed paragraph holding the step's answer is read.
Usage: python tools/stats/r27_coverage.py [first last]"""
import ast, contextlib, json, os, random, re, sys, time, types
import numpy as np
SRC = open("src/big_pager_rwkv7.py", encoding="utf8").read()
ns = {"json": json, "random": random, "time": time, "torch": types.SimpleNamespace(no_grad=contextlib.nullcontext),
      "R": types.SimpleNamespace(enc=lambda tok, t: tok(t, add_special_tokens=False)["input_ids"], prefix=lambda tok: [])}
F = {"st_question", "mh_pool", "mh_split", "mh_manifest", "mh_render", "bm25_terms", "bm25_rank", "lb_norm", "ob_fill"}
for node in ast.parse(SRC).body:
    if isinstance(node, ast.FunctionDef) and node.name in F:
        exec(ast.unparse(node), ns)
    elif isinstance(node, ast.Assign):
        with contextlib.suppress(Exception):
            exec(ast.unparse(node), ns)
from transformers import AutoTokenizer
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained("fla-hub/RWKV7-G1j-7.2B-20260831", trust_remote_code=True)
data = load_dataset("dgslibisey/MuSiQue", revision=ns["MH_REV"], split="validation")
pool = ns["mh_pool"](load_dataset("dgslibisey/MuSiQue", revision=ns["MH_REV"], split="train"))
order = ns["mh_split"](data, 23)
a0, a1 = (int(x) for x in (sys.argv[1:3] or (400, 500)))
bt, rank, norm = ns["bm25_terms"], ns["bm25_rank"], ns["lb_norm"]
dec1, res, toks, t0 = {}, {}, {}, time.time()


def end(t):
    if t not in dec1:
        dec1[t] = any(c in tok.decode([t]) for c in ".!?\n")
    return dec1[t]


def prf(qt, docs):
    o = rank(qt, docs)
    return o, rank(qt + [w for i in o[:3] for w in docs[i]], docs)


for pos in range(a0, a1):
    r = data[order[pos]]
    man = ns["mh_manifest"](tok, r, pool, 131072, order[pos])
    _, body, _, para = ns["mh_render"](tok, r, man, False)
    sp, s = [], 0
    for i, t in enumerate(body):
        if end(t):
            sp.append((s, i + 1)); s = i + 1
    if s < len(body):
        sp.append((s, len(body)))
    txt = [tok.decode(body[a:b]) for a, b in sp]
    pa = [(p["s"], p["e"]) for p in para]
    own_of = np.searchsorted([p[0] for p in pa], [a for a, _ in sp], side="right") - 1
    ttl = [len(tok(p["title"] + ": ", add_special_tokens=False)["input_ids"]) for p in para]
    sd, pd = [bt(t) for t in txt], [bt(tok.decode(body[a:b])) for a, b in pa]
    dec = r["question_decomposition"]
    loc = {p["idx"]: k for k, p in enumerate(para) if p["src"] == "own"}

    def select(q):
        qt, out = bt(q), {}
        s1, s2 = prf(qt, sd); p1, p2 = prf(qt, pd)
        par = lambda o: list(dict.fromkeys(int(own_of[i]) for i in o))
        for b in (800, 1600):
            out[f"sent{b}"] = ns["ob_fill"](s2, sp, b, 1)
            used, seen, keep = 0, set(), []          # same sentence order, each paragraph's title added once
            for i in s2:
                k = own_of[i]; c = sp[i][1] - sp[i][0] + 1 + (0 if k in seen or sp[i][0] == pa[k][0] else ttl[k])
                if used + c > b: continue
                used += c; seen.add(k); keep.append(sp[i])
                if used >= b - 4: break
            out[f"title{b}"] = keep
            out[f"para_bm{b}"] = ns["ob_fill"](p1, pa, b, 1)
            out[f"para_prf{b}"] = ns["ob_fill"](p2, pa, b, 1)
            out[f"parent_bm{b}"] = ns["ob_fill"](par(s1), pa, b, 1)
            out[f"parent_prf{b}"] = ns["ob_fill"](par(s2), pa, b, 1)
        return out

    def cover(sel, d):
        a, b = pa[loc[d["paragraph_support_idx"]]]
        x = [(max(a, u), min(b, v)) for u, v in sel if u < b and v > a]
        return bool(x), sum(v - u for u, v in x) >= b - a, any(norm(d["answer"]) in norm(tok.decode(body[u:v])) for u, v in x)
    for mode in ("once", "steps"):
        for k, d in enumerate(dec):
            if mode == "steps" or k == 0:
                S = select(r["question"].strip() if mode == "once" else ns["st_question"](d["question"], [x["answer"] for x in dec[:k]]))
                for m, v in S.items():
                    toks.setdefault((mode, m), []).append(sum(q - p + 1 for p, q in v))
            for m, v in S.items():
                res.setdefault((mode, m), []).append((pos, k == len(dec) - 1) + cover(v, d))
    if (pos - a0) % 20 == 0:
        print(pos, f"{time.time() - t0:.0f}s", file=sys.stderr, flush=True)
for mode in ("once", "steps"):
    print(f"-- {mode} (true earlier answers filled in)" if mode == "steps" else "-- once (whole question)")
    for (mo, m), v in res.items():
        if mo == mode:
            x = np.array(v, float)
            allq = np.mean([x[x[:, 0] == p][:, 4].all() for p in np.unique(x[:, 0])])
            print(f"{m:15s} touched {x[:, 2].mean():.2f}  full {x[:, 3].mean():.2f}  ans {x[:, 4].mean():.2f}  last-step ans {x[x[:, 1] == 1][:, 4].mean():.2f}  all steps ans {allq:.2f}  tokens {np.mean(toks[mo, m]):.0f}")
