"""Round 26 decision rules (written 2026-12-16 before any row; docs/plans/plan_round26.md).
Usage: python tools/stats/stats_r26.py"""
import glob, json
import numpy as np

R = {}
for f in glob.glob("results/raw/round26/steps*/screen/pager_rwkv7_out/pager_rwkv7.jsonl"):
    for ln in open(f, encoding="utf-8"):
        r = json.loads(ln)
        if r.get("event") == "steps_row":
            R[r["sample"]] = r
P = [p for p in range(400, 500) if p in R]
print(f"n={len(P)}/100" + ("" if len(P) == 100 else "  PROVISIONAL, no decision"))
if not P:
    raise SystemExit
col = lambda a, ps=P: np.array([R[p][a] for p in ps])
for a in ("gold_once", "gold_steps", "gold_easy", "sb_once", "sb_steps"):
    print(f"  {a:11s} F1 {100 * col(a).mean():5.1f}  em {col(a + '_em').mean():.2f}  " + "  ".join(
        f"{h}-hop {100 * col(a, [p for p in P if R[p]['hops'] == h]).mean():.1f}" for h in (2, 3, 4) if any(R[p]["hops"] == h for p in P)))


def test(a, b):
    d, g, c = col(a) - col(b), np.random.default_rng(26), 0
    for _ in range(100):
        c += int((np.abs((g.integers(0, 2, (1000, len(d))) * 2 - 1) @ d) >= abs(d.sum()) - 1e-9).sum())
    p = (c + 1) / 100001
    print(f"  {a} - {b}: {d.mean():+.3f}, p={p:.4f}")
    return d.mean(), p


(d1, p1), (d2, p2) = test("gold_steps", "gold_once"), test("sb_steps", "sb_once")
for a in ("gold_easy", "gold_steps", "sb_steps"):
    print(f"  {a}: mean F1 per step " + " ".join(f"{np.mean([R[p][a + '_step_f1'][k] for p in P if R[p]['hops'] > k]):.2f}" for k in range(4) if any(R[p]["hops"] > k for p in P))
          + f"; needed page read {np.mean([x for p in P for x in R[p][a + '_sup']]):.2f}")
if len(P) == 100:
    print(f"D1 one-go asking is part of the problem: {d1 >= 0.10 and p1 < 0.05}\nD2 build a splitter: {d2 >= 0.05 and p2 < 0.05}\n"
          f"D3 reader fails single hops: {col('gold_easy').mean() < 0.60}")
