"""Round 17e statistics (2026-12-06). Pre-registered in DATA.md before any result.
PRIMARY: held-out sg16 vs sb_m16 (sh3x128 qa3, sh2x128 qa2), exact McNemar, Holm over the 2 tasks, alpha 0.05.
SECONDARY: held-out sgfill vs sb_fill, sg16/sgfill vs sb_fill. ROBUSTNESS: lowercase (sl*) vs the original
Round 17d run on the same samples (sg*x128), paired by sample (question compared after lower-casing).
Usage: python tools/stats/stats_r17e.py"""
import json, math
def mc(a, b):
    w = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b)); n = w + l
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n) if n else 1.0
    N = len(a); d = (w - l) / N; se = math.sqrt(max(0.0, (w + l) - (w - l) ** 2 / N)) / N
    return w, l, p, d, d - 1.96 * se, d + 1.96 * se
def load(j):
    d = {}
    for L in open(f"results/raw/round08_21/{j}/screen/pager_rwkv7_out/pager_rwkv7.jsonl", encoding="utf-8"):
        r = json.loads(L)
        if "sample" in r and "sel" in r:
            d[r["sample"]] = r
    return d
def fmt(name, r):
    w, l, p, d, lo, hi = r
    return f"  {name:22s} +{w}/-{l}  p={p:.2e}  diff={d:+.2f} [{lo:+.2f}, {hi:+.2f}]"
print("== held-out (babilong-1k-samples 128k, samples 500-599) ==")
prim = []
for task, j in (("qa3", "sh3x128"), ("qa2", "sh2x128")):
    D = load(j); rows = [D[s] for s in sorted(D)]
    acc = {a: sum(r[a] for r in rows) / len(rows) for a in ("sg16", "sgfill", "sb_m16", "sb_fill", "gold", "qonly")}
    print(task, j, "n", len(rows), " ".join(f"{a}={v:.2f}" for a, v in acc.items()))
    tok = {a: sum(r["sel_tokens"][a] for r in rows) / len(rows) for a in ("sg16", "sgfill", "sb_m16", "sb_fill")}
    print("  tokens", " ".join(f"{a}={v:.1f}" for a, v in tok.items()))
    ch = {a: sum(bool(r.get("chain_" + a)) for r in rows) / len(rows) for a in ("sg16", "sgfill", "sb_m16", "sb_fill")}
    print("  full chain", " ".join(f"{a}={v:.2f}" for a, v in ch.items()))
    for a, b in (("sg16", "sb_m16"), ("sgfill", "sb_fill"), ("sg16", "sb_fill"), ("sgfill", "sg16")):
        r = mc([x[a] for x in rows], [x[b] for x in rows]); print(fmt(f"{a} vs {b}", r))
        if (a, b) == ("sg16", "sb_m16"):
            prim.append((task, r[2]))
print("PRIMARY Holm (2 tasks):")
srt = sorted(prim, key=lambda t: t[1])
for k, (task, p) in enumerate(srt):
    print(f"  {task}: p={p:.2e}, Holm threshold {0.05/(2-k):.3f} -> {'REJECT H0' if p <= 0.05/(2-k) else 'keep H0'}")
print("== lowercase names (babilong 128k samples 0-99) vs original Round 17d run ==")
for task, jl, jo in (("qa3", "sl3x128", "sg3x128"), ("qa2", "sl2x128", "sg2x128")):
    L, O = load(jl), load(jo); com = sorted(set(L) & set(O))
    bad = sum(L[s]["question"].strip().lower() != O[s]["question"].strip().lower() for s in com)
    print(task, "paired n", len(com), "question mismatches", bad)
    for a in ("sg16", "sgfill", "sb_m16", "sb_fill"):
        r = mc([L[s][a] for s in com], [O[s][a] for s in com])
        print(fmt(f"{a} lower vs orig", r) + f"   ({sum(O[s][a] for s in com)/len(com):.2f} -> {sum(L[s][a] for s in com)/len(com):.2f})")
    for a, b in (("sg16", "sb_m16"), ("sgfill", "sb_fill")):
        print(fmt(f"lower {a} vs {b}", mc([L[s][a] for s in com], [L[s][b] for s in com])))
