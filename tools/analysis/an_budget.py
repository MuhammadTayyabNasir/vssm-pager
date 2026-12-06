import json, sys
from math import comb
rs = [json.loads(l) for l in open(sys.argv[1]) if '"budget"' in l]
rs = [r for r in rs if r.get("event") == "budget"]
def mcn(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
for r in rs:
    rows = r["rows"]; print(f"\n== {r['task']} {r['length']} n={len(rows)}")
    for b in (4, 8, 16, 32):
        out = []
        for p in ("drift", "forget"):
            x = sum(row[f"{p}{b}"] == "ok" and row[f"fixed{b}"] != "ok" for row in rows)
            y = sum(row[f"{p}{b}"] != "ok" and row[f"fixed{b}"] == "ok" for row in rows)
            out.append(f"{p}{b} vs fixed: +{x}/-{y} p={mcn(x, y):.3g}")
        print("  ", "   ".join(out))
    for p in ("fixed", "forget", "drift"):
        bins = {}
        for b in (4, 8, 16):
            for row in rows:
                g = row.get(f"{p}{b}_gap")
                if g is None: continue
                k = "a<512" if g < 512 else "b<1024" if g < 1024 else "c<2048" if g < 2048 else "d>=2048"
                bins.setdefault(k, []).append(row[f"{p}{b}"] == "ok")
        print("   acc by gap", p, {k: f"{sum(v)/len(v):.2f} (n={len(v)})" for k, v in sorted(bins.items())})
