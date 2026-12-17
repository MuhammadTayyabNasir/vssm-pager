"""Round 27 rules (written 2026-12-17 before any row; docs/plans/plan_round27.md). Usage: python tools/stats/stats_r27.py"""
import glob, json, re, string
import numpy as np
ARMS = ("sb_once", "pb_once", "sb_steps", "tb_steps", "pb_steps")
norm = lambda s: " ".join(re.sub(r"\b(a|an|the)\b", " ", "".join(c for c in s.lower() if c not in string.punctuation)).split())
has = lambda out, ans: any(norm(x) and f" {norm(x)} " in f" {norm(out)} " for x in ans)
R = {}
for f in glob.glob("results/raw/round27/para*/screen/pager_rwkv7_out/pager_rwkv7.jsonl"):
    for ln in open(f, encoding="utf-8"):
        r = json.loads(ln)
        if r.get("event") == "para_row":
            R[r["sample"]] = r
P = [p for p in range(940, 1090) if p in R]
print(f"n={len(P)}/150")
if len(P) < 150:
    raise SystemExit("not all rows are in: no scores shown (plan: no verdict before 150)")
col = {a: np.array([R[p][a] for p in P]) for a in ARMS}
for a in ARMS:
    st = [x for p in P for x in R[p][a + "_has"]]
    print(f"  {a:9s} F1 {100 * col[a].mean():5.1f}  em {np.mean([R[p][a + '_em'] for p in P]):.2f}  contains {np.mean([has(R[p][a + '_got'][-1], R[p]['answers']) for p in P]):.2f}"
          f"  needed fact in the text {np.mean(st):.2f}  " + "  ".join(f"{h}-hop {100 * np.mean([R[p][a] for p in P if R[p]['hops'] == h]):.1f}" for h in (2, 3, 4)))
for a in ("sb_steps", "tb_steps", "pb_steps"):
    x = [(h, f) for p in P for h, f in zip(R[p][a + "_has"], R[p][a + "_step_f1"])]
    print(f"  {a}: step F1 when the fact is in the text {np.mean([f for h, f in x if h]):.2f}, when not {np.mean([f for h, f in x if not h] or [0]):.2f}")


def test(a, b):
    d, g, c = col[a] - col[b], np.random.default_rng(27), 0
    for _ in range(100):
        c += int((np.abs((g.integers(0, 2, (1000, len(d))) * 2 - 1) @ d) >= abs(d.sum()) - 1e-9).sum())
    ci = np.quantile(d[np.random.default_rng(27).integers(0, len(d), (10000, len(d)))].mean(1), [.025, .975])
    p = (c + 1) / 100001
    print(f"  {a} - {b}: {d.mean():+.3f}  95% [{ci[0]:+.3f}, {ci[1]:+.3f}]  p={p:.4f}")
    return d.mean(), p


d1, p1 = test("pb_steps", "sb_steps"); d2, p2 = test("pb_once", "sb_once"); test("tb_steps", "sb_steps")
ok1 = d1 > 0 and p1 < 0.05
print("P1 whole paragraphs better, step by step:", ok1, "(significantly WORSE)" if d1 < 0 and p1 < 0.05 else "")
print("P2 whole paragraphs better, whole question:", (d2 > 0 and p2 < 0.05) if ok1 else "not tested (P1 failed)")
