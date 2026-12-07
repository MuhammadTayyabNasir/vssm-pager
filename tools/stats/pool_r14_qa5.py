"""Round 14: pair BABILong qa5 128K notes rows (nq5x128*) with OPRM rows (oq5x128*) by sample; exact McNemar.
Usage: python tools/stats/pool_r14_qa5.py nq5x128a,nq5x128b,nq5x128c oq5x128a,oq5x128b,oq5x128c"""
import json
from math import comb

import sys


def load(jobs, ev):
    out = {}
    for job in jobs.split(","):
        p = f"results/raw/round08_21/{job}/screen/pager_rwkv7_out/pager_rwkv7.jsonl"
        out.update({int(r["sample"]): r for r in map(json.loads, open(p, encoding="utf-8")) if r.get("event") == ev})
    return out

def mcn(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)

NJ = sys.argv[1] if len(sys.argv) > 1 else "nq5x128a"
OJ = sys.argv[2] if len(sys.argv) > 2 else "oq5x128a"
N, O = load(NJ, "notes_row"), load(OJ, "teamup_row")
S = sorted(set(N) & set(O))
acc = {m: [int(N[s][m]) for s in S] for m in ["base", "nb_R4", "nbclean_R4", "graph_auto", "bm25_prf"]}
acc["oprm8k"] = [int(O[s]["oprm8k"]) for s in S]
print(f"qa5 128K n={len(S)} paired; base agrees across jobs: {sum(int(N[s]['base'])==int(O[s]['base']) for s in S)}/{len(S)}")
print("acc:", "  ".join(f"{m}={sum(v)/len(S):.2f}" for m, v in acc.items()))
for a in ["graph_auto", "bm25_prf"]:
    for b_ in acc:
        if b_ == a: continue
        w = sum(x and not y for x, y in zip(acc[a], acc[b_])); l = sum(y and not x for x, y in zip(acc[a], acc[b_]))
        print(f"  {a} vs {b_}: +{w}/-{l} p={mcn(w, l):.3g}")
