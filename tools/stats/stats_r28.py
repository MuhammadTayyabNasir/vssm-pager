"""Round 28 rules (written 2026-12-19 before any test row; docs/plans/plan_round28.md). Usage: python tools/stats/stats_r28.py"""
import glob, json, re, string
import numpy as np
ARMS = ("sb_once", "auto_sb", "auto_pb", "human_sb")
norm = lambda s: " ".join(re.sub(r"\b(a|an|the)\b", " ", "".join(c for c in s.lower() if c not in string.punctuation)).split())
has = lambda out, ans: any(norm(x) and f" {norm(x)} " in f" {norm(out)} " for x in ans)
R = {}
for f in glob.glob("results/raw/round28/auto[0-9]*/screen/pager_rwkv7_out/pager_rwkv7.jsonl"):
    for ln in open(f, encoding="utf-8"):
        r = json.loads(ln)
        if r.get("event") == "auto_row":
            R[r["sample"]] = r
P = [p for p in range(1090, 1390) if p in R]
print(f"n={len(P)}/300")
if len(P) < 300:
    raise SystemExit("not all rows are in: no scores shown (plan: no verdict before 300)")
col = {a: np.array([R[p][a] for p in P]) for a in ARMS}
for a in ARMS:
    print(f"  {a:9s} F1 {100 * col[a].mean():5.1f}  em {np.mean([R[p][a + '_em'] for p in P]):.2f}  contains {np.mean([has(R[p][a + '_got'][-1], R[p]['answers']) for p in P]):.2f}  "
          + "  ".join(f"{h}-hop {100 * np.mean([R[p][a] for p in P if R[p]['hops'] == h]):.1f}" for h in (2, 3, 4)))
n = np.array([len(R[p]["auto_subs"]) for p in P]); h = np.array([R[p]["hops"] for p in P])
print(f"  auto steps: mean {n.mean():.2f} (true {h.mean():.2f}); same count {np.mean(n == h):.2f}; one step (fallback or single) {np.mean(n == 1):.2f}")


def test(a, b):
    d, g, c = col[a] - col[b], np.random.default_rng(28), 0
    for _ in range(100):
        c += int((np.abs((g.integers(0, 2, (1000, len(d))) * 2 - 1) @ d) >= abs(d.sum()) - 1e-9).sum())
    ci = np.quantile(d[np.random.default_rng(28).integers(0, len(d), (10000, len(d)))].mean(1), [.025, .975])
    p = (c + 1) / 100001
    print(f"  {a} - {b}: {d.mean():+.3f}  95% [{ci[0]:+.3f}, {ci[1]:+.3f}]  p={p:.4f}")
    return d.mean(), p


d1, p1 = test("auto_sb", "sb_once"); d2, p2 = test("auto_pb", "sb_once"); test("human_sb", "auto_sb")
ok1 = d1 > 0 and p1 < 0.05
print("A1 own split beats one go:", ok1, "(significantly WORSE)" if d1 < 0 and p1 < 0.05 else "")
print("A2 own split + paragraphs beats one go:", (d2 > 0 and p2 < 0.05) if ok1 else "not tested (A1 failed)")
