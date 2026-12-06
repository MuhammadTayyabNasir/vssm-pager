import json, sys
from math import comb
rows = {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    if r["event"] in ("kc", "kc2", "kc3", "kc4"):
        d = rows.setdefault((r["task"], r["length"]), {})
        for x in r["rows"]:
            k = (x["depth"], x["i"])
            for v, s in x.items():
                if isinstance(s, str) and s in ("ok", "other", "distractor") or s in ("ok","other","distr"):
                    d.setdefault(v, {})[k] = s == "ok"
def p(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
pairs = [(a, b) for a in ("rmean_nf4_state","rmax_nf1_state","rmean_nf4_delta","omean_nf4_state","omax_nf1_state") for b in ("base","mean_nf4_state","max_nf1_delta")]
for cell, d in rows.items():
    print(cell, "base n=", len(d.get("base", {})))
    for a, b in pairs:
        if a in d and b in d:
            ks = d[a].keys() & d[b].keys()
            w = sum(d[a][k] and not d[b][k] for k in ks); l_ = sum(d[b][k] and not d[a][k] for k in ks)
            print(f"  {a:15s} vs {b:12s} +{w}/-{l_}  p={p(w, l_):.3f}  ({sum(d[a][k] for k in ks)/len(ks):.2f} vs {sum(d[b][k] for k in ks)/len(ks):.2f})")
