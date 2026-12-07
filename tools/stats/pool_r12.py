"""Pool Round 12 (Mamba-Codestral 7B, BABILong qa2/qa3 32K) rows and run exact McNemar tests."""
import json, sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "results/raw/round08_21"
JOBS = sys.argv[1:] or ["cm2x32a", "cm2x32b", "cm3x32a", "cm3x32b"]
METHODS = ["base", "nb_R4", "nbclean_R4", "oprm8k", "bm25_prf", "graph", "graph_auto"]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


rows = {}
for job in JOBS:
    for line in (ROOT / job / "screen/pager_rwkv7_out/notes_fla_w0.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("event") != "fla_row":
            continue
        key = (r["task"], r["config"], r["sample"])
        assert key not in rows, f"duplicate {key}"
        rows[key] = r

for task in sorted({k[0] for k in rows}):
    rs = [rows[k] for k in sorted(rows) if k[0] == task]
    n = len(rs)
    print(f"\n## {task} 32K  n={n}  samples {rs[0]['sample']}-{rs[-1]['sample']}")
    print("acc: " + "  ".join(f"{m}={sum(r[m] for r in rs)/n:.2f}" for m in METHODS))
    for ref in ["graph_auto", "graph"]:
        for m in METHODS:
            if m == ref:
                continue
            b = sum(1 for r in rs if r[ref] and not r[m])
            c = sum(1 for r in rs if r[m] and not r[ref])
            print(f"  {ref} vs {m}: +{b}/-{c}  p={mcnemar(b, c):.3g}")
    ws = [r["wall_s"] for r in rs]
    print(f"  wall_s mean {sum(ws)/n:.0f}  n_notes mean {sum(r['n_notes'] for r in rs)/n:.0f}")
    # how often the answer string appears in outputs (substring) vs exact score
    for m in ["graph_auto", "oprm8k", "base"]:
        has = sum(1 for r in rs if r["target"].lower() in r[m + "_out"].lower())
        print(f"  {m}: target substring in output {has}/{n}")
