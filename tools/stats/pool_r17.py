"""Round 17 pooling (2026-12-02): graph_auto vs each reviewer control on qa2/qa3 128K, chain recall per arm,
reader tokens, and the discordance audit (do graph's wins have the complete chain more often than the reverse wins?).
Usage: python tools/stats/pool_r17.py rc3x128a,rc3x128b"""
import json, math, sys
def mc(a, b):
    w = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b)); n = w + l
    return w, l, (min(1, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n) if n else 1)
rows = []
for j in sys.argv[1].split(","):
    for L in open(f"results/raw/round08_21/{j}/screen/pager_rwkv7_out/pager_rwkv7.jsonl", encoding="utf-8"):
        r = json.loads(L)
        if "sel" in r and "sample" in r:
            rows.append(r)
print("n", len(rows))
arms = [a for a in ["graph_auto", "bm25_prf", "ga_noseed", "ga_direct", "mf_graph", "sent_bm25prf", "gold", "gold_m1", "qonly"] if a in rows[0]]
for a in arms:
    print(f"{a:14s} {sum(r[a] for r in rows) / len(rows):.2f}")
for a in arms[1:]:
    if a in ("gold", "gold_m1", "qonly"): continue
    w, l, p = mc([r["graph_auto"] for r in rows], [r[a] for r in rows])
    print(f"graph_auto vs {a}: +{w}/-{l} p={p:.4f}")
if "ga_noseed" in arms and "mf_graph" in arms:
    w, l, p = mc([r["ga_noseed"] for r in rows], [r["mf_graph"] for r in rows]); print(f"ga_noseed vs mf_graph: +{w}/-{l} p={p:.4f}")
ok = [r for r in rows if r.get("chain_ok")]
print("chain_ok", len(ok))
for a in arms:
    if f"chain_{a}" in ok[0]:
        print(f"chain {a:14s} {sum(r[f'chain_{a}'] for r in ok) / len(ok):.2f}  tokens {sum(r['sel_tokens'].get(a, 0) for r in rows) / len(rows):.0f}")
for b in ("sent_bm25prf", "bm25_prf"):
    if b not in arms: continue
    gw = [r for r in ok if r["graph_auto"] and not r[b]]; bw = [r for r in ok if r[b] and not r["graph_auto"]]
    print(f"audit vs {b}: graph wins with full chain {sum(r['chain_graph_auto'] for r in gw)}/{len(gw)}; "
          f"{b} wins with full chain {sum(r[f'chain_{b}'] for r in bw)}/{len(bw)}")
