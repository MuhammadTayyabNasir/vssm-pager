"""Round 17d/17c-qa2 pairing (2026-12-06): pairs sentence-graph arms (sgNx128) and mf2_graph (mg2x128) with the
Round 17 arms (rcNx128a/b) by sample, checking the question text matches.
Usage: python tools/stats/pool_r17d.py qa3 sg3x128 rc3x128a,rc3x128b   |   python tools/stats/pool_r17d.py qa2 sg2x128,mg2x128 rc2x128a,rc2x128b"""
import json, math, sys
def mc(a, b):
    w = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b)); n = w + l
    return w, l, (min(1, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n) if n else 1)
def load(jobs):
    d = {}
    for j in jobs.split(","):
        for L in open(f"results/raw/round08_21/{j}/screen/pager_rwkv7_out/pager_rwkv7.jsonl", encoding="utf-8"):
            r = json.loads(L)
            if "sample" in r and "question" in r and ("sel" in r):
                d.setdefault(r["sample"], {}).update(r)
    return d
task, new, old = sys.argv[1:4]
A, B = load(new), load(old)
common = sorted(set(A) & set(B))
bad = [s for s in common if A[s]["question"] != B[s]["question"]]
print(task, "paired n", len(common), "question mismatches", len(bad))
rows = [(A[s], B[s]) for s in common]
newarms = [a for a in ["sg16", "sgfill", "sb_m16", "sb_fill", "mf2_graph", "mfr_graph"] if a in rows[0][0]]
oldarms = [a for a in ["graph_auto", "ga_noseed", "sent_bm25prf", "bm25_prf"] if a in rows[0][1]]
for a in newarms: print(f"  {a:12s} {sum(x[a] for x, _ in rows)/len(rows):.2f}")
for b in oldarms: print(f"  {b:12s} {sum(y[b] for _, y in rows)/len(rows):.2f}  tokens {sum(y['sel_tokens'].get(b,0) for _, y in rows)/len(rows):.0f}")
for a in newarms:
    for b in oldarms:
        w, l, p = mc([x[a] for x, _ in rows], [y[b] for _, y in rows]); print(f"  {a} vs {b}: +{w}/-{l} p={p:.4f}")
