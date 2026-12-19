"""Round 29 rules (written 2026-12-19 before any test row; docs/plans/plan_round29.md). Usage: python tools/stats/stats_r29.py
Family A (alpha 0.025): A1 auto_sb - sb_matched > 0, sign-flip p < 0.025.
Family B (alpha 0.025, fixed order): B1 auto_sb - oprm, lower end of the 97.5% paired bootstrap interval > -0.05;
then B2 auto_sb - oprm > 0, sign-flip p < 0.025. Seed 29, 100,000 flips, 10,000 bootstrap draws. F1 = row[arm]."""
import glob, json
import numpy as np
ARMS = ("oprm", "auto_sb", "sb_matched", "sb_once")
LO, HI, N = 1390, 1790, 400
R = {}
for f in glob.glob("results/raw/round29/fair[0-9]*/screen/pager_rwkv7_out/pager_rwkv7.jsonl"):
    for ln in open(f, encoding="utf-8"):
        r = json.loads(ln)
        if r.get("event") == "fair_row" and LO <= r["sample"] < HI:
            R[r["sample"]] = r
P = [p for p in range(LO, HI) if p in R]
print(f"n={len(P)}/{N}")
if len(P) < N:
    print("missing positions:", [p for p in range(LO, HI) if p not in R][:60])
    raise SystemExit("not all rows are in: no scores shown (plan: no verdict before 400)")
col = {a: np.array([R[p][a] for p in P]) for a in ARMS}
med = lambda a: np.median([R[p][a + "_s"] for p in P])
for a in ARMS:
    print(f"  {a:10s} F1 {100 * col[a].mean():5.1f}  em {np.mean([R[p][a + '_em'] for p in P]):.3f}  raw-F1 {100 * np.mean([R[p][a + '_rawf1'] for p in P]):5.1f}  "
          f"tokens {np.mean([R[p][a + '_tokens'] for p in P]):6.0f}  median s {med(a):6.1f}  answer in text {np.mean([R[p][a + '_has'] for p in P]):.2f}  "
          + "  ".join(f"{h}-hop {100 * np.mean([R[p][a] for p in P if R[p]['hops'] == h]):.1f}" for h in (2, 3, 4)))
n = np.array([len(R[p]["auto_subs"]) for p in P]); h = np.array([R[p]["hops"] for p in P])
print(f"  auto steps: mean {n.mean():.2f} (true {h.mean():.2f}); same count {np.mean(n == h):.2f}; one step {np.mean(n == 1):.2f}")
print(f"  hops: " + ", ".join(f"{k}-hop {int((h == k).sum())}" for k in (2, 3, 4)))


def test(a, b, level):
    d, g, c = col[a] - col[b], np.random.default_rng(29), 0
    for _ in range(100):
        c += int((np.abs((g.integers(0, 2, (1000, len(d))) * 2 - 1) @ d) >= abs(d.sum()) - 1e-9).sum())
    q = (1 - level) / 2
    ci = np.quantile(d[np.random.default_rng(29).integers(0, len(d), (10000, len(d)))].mean(1), [q, 1 - q])
    p = (c + 1) / 100001
    print(f"  {a} - {b}: {d.mean():+.4f}  {100 * level:.1f}% [{ci[0]:+.4f}, {ci[1]:+.4f}]  p={p:.4f}")
    return d.mean(), ci, p


print("PRIMARY")
dA, _, pA = test("auto_sb", "sb_matched", 0.975)
print("  A1 splitting beats one search of equal context budget:", dA > 0 and pA < 0.025)
d = col["auto_sb"] - col["oprm"]
ciB = np.quantile(d[np.random.default_rng(29).integers(0, len(d), (10000, len(d)))].mean(1), [0.0125, 0.9875])
b1 = ciB[0] > -0.05
print(f"  auto_sb - oprm: {d.mean():+.4f}  97.5% [{ciB[0]:+.4f}, {ciB[1]:+.4f}]")
print("  B1 split re-read not worse than OPRM by 0.05:", b1)
if b1:
    dB, _, pB = test("auto_sb", "oprm", 0.975)
    print("  B2 split re-read better than OPRM:", dB > 0 and pB < 0.025)
else:
    print("  B2 split re-read better than OPRM: not tested (B1 failed)")
if ciB[1] < 0:
    print("  (descriptive, not a registered rule) whole 97.5% interval below 0")
print("SECONDARY (exploratory, unadjusted, 95%)")
for a, b in (("sb_matched", "sb_once"), ("auto_sb", "sb_once"), ("sb_once", "oprm"), ("sb_matched", "oprm")):
    test(a, b, 0.95)
w = sum(R[p]["auto_sb_em"] > R[p]["oprm_em"] for p in P); l = sum(R[p]["auto_sb_em"] < R[p]["oprm_em"] for p in P)
print(f"  em auto_sb vs oprm +{w}/-{l}")
print(f"  median s, sb_matched including the split that sets its budget: {np.median([R[p]['sb_matched_s'] + R[p]['plan_s'] for p in P]):.1f}")
