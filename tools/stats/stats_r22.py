"""Round 22 statistics: confirmatory test on fresh questions (written 2026-12-08 before any result; pre-registered in DATA.md).
Data: RMT-team/babilong-1k-samples 128k, samples 500-549, qa1-qa5. OPRM at ONE chunk size per task, frozen from Round 21
(qa1 8K, qa2 8K, qa3 2K, qa4 2K, qa5 2K). Sentence arms frozen since Round 17d/17e.
PRIMARY: sg16 vs frozen-size OPRM pooled over the five tasks, exact two-sided McNemar, alpha 0.05.
SECONDARY: per task sg16 vs OPRM with Holm over 5 tasks; sgfill / sb_fill vs OPRM pooled.
Usage: python tools/stats/stats_r22.py"""
import json, math, os
O = "results/raw/round08_21"
SIZE = {"qa1": "oprm8k", "qa2": "oprm8k", "qa3": "oprm2k", "qa4": "oprm2k", "qa5": "oprm2k"}
OJOB = {"qa1": "cf1x8k", "qa2": "cf2x8k", "qa3": "cf3x2k", "qa4": "cf4x2k", "qa5": "cf5x2k"}
SJOB = {"qa1": "cf1x8k", "qa2": "sh2x128", "qa3": "sh3x128", "qa4": "cf1x8k", "qa5": "cf1x8k"}   # amended 21:20 (cf12x8k split)
ARMS = ("sg16", "sgfill", "sb_fill")


def mc(a, b):
    w = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b)); n = w + l
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n) if n else 1.0
    N = len(a); d = (w - l) / N
    se = math.sqrt(max(0.0, (w + l) - (w - l) ** 2 / N)) / N
    return w, l, p, d, d - 1.96 * se, d + 1.96 * se


def fmt(name, r, n):
    w, l, p, d, lo, hi = r
    return f"  {name:28s} n={n:3d} +{w}/-{l}  p={p:.2e}  diff={d:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def load(job, need, task):
    d, f = {}, f"{O}/{job}/screen/pager_rwkv7_out/pager_rwkv7.jsonl"
    if os.path.exists(f):
        for L in open(f, encoding="utf-8"):
            r = json.loads(L)
            if "sample" in r and need in r and r.get("task") == task and 500 <= r["sample"] < 550:
                d.setdefault(r["sample"], {}).update(r)
    return d


pool = {a: ([], []) for a in ARMS}
per = {}
for t in SIZE:
    W, S = load(OJOB[t], SIZE[t], t), load(SJOB[t], "sel", t)
    if not W or not S:
        print(t, f"missing: OPRM {OJOB[t]} {len(W)} rows, sentences {SJOB[t]} {len(S)} rows"); continue
    com = sorted(set(W) & set(S))
    bad = sum(W[s]["question"].strip() != S[s]["question"].strip() for s in com)
    acc_o = sum(bool(W[s][SIZE[t]]) for s in com) / len(com)
    anyok = sum(bool(W[s][SIZE[t] + "_any"]) for s in com) / len(com)
    print(f"{t} n={len(com)} question mismatches {bad}  OPRM {SIZE[t]} acc={acc_o:.2f} (any chunk {anyok:.2f})  "
          + " ".join(f"{a}={sum(bool(S[s][a]) for s in com) / len(com):.2f}" for a in ARMS))
    y = [bool(W[s][SIZE[t]]) for s in com]
    for a in ARMS:
        x = [bool(S[s][a]) for s in com]
        r = mc(x, y); print(fmt(f"{a} vs OPRM {SIZE[t]}", r, len(com)))
        pool[a][0].extend(x); pool[a][1].extend(y)
        if a == "sg16":
            per[t] = r
if pool["sg16"][0]:
    print("POOLED over available tasks:")
    for a, (x, y) in pool.items():
        print(fmt(f"{a} vs frozen-size OPRM", mc(x, y), len(x)))
    ps = sorted(per.items(), key=lambda kv: kv[1][2]); m = len(ps)
    print("Holm over tasks (sg16 vs OPRM, secondary):")
    stop = False
    for i, (t, r) in enumerate(ps):
        thr = 0.05 / (m - i); ok = (not stop) and r[2] < thr and r[0] > r[1]; stop = stop or not ok
        print(f"  {t}: p={r[2]:.2e} threshold {thr:.4f} -> {'significant' if ok else 'not significant'}")
    w, l, p, *_ = mc(*pool["sg16"])
    print(f"PRIMARY (n={len(pool['sg16'][0])}{', ALL 5 TASKS' if len(per) == 5 else ', INCOMPLETE'}):",
          "CONFIRMED: sg16 beats frozen-size OPRM on fresh questions" if (w > l and p < 0.05)
          else "NOT CONFIRMED on fresh questions")
