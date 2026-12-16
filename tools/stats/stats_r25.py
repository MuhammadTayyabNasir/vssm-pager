"""Round 25 Stage B statistics (written 2026-12-16, before any test row). Plan: docs/plans/plan_round25.md.
Rows: oftest_row in results/raw/round25/oft*/ except the smoke job. Integrity: ids and settings must match the
manifest, duplicates must agree, and verdicts need every test position with every arm.

PRIMARY, sb_fill minus oprm, paired, tested in this fixed order; stop at the first failure (family alpha 0.05 two-sided):
  H1 not worse: token F1, lower end of the 95% paired bootstrap interval above -0.05
  H2 better:    token F1, paired sign-flip permutation p < 0.05 with a positive difference
  H3 better:    exact match, exact McNemar p < 0.05 with a positive difference
If the whole F1 interval lies below 0, sb_fill is reported as worse, whatever H1 says.
SECONDARY (exploratory, unadjusted): other arms vs oprm; seconds per question; selection diagnostics; hop counts;
questions qonly scores 0 on. Usage: python tools/stats/stats_r25.py"""
import glob, json, math, os
import numpy as np

O = os.environ.get("R25_DIR", "results/raw/round25")
M = json.load(open(os.environ.get("R25_MANIFEST", "tools/stats/r25_manifest.json")))
IDS, RU = {int(p): i for p, i in M["test"].items()}, M["rules"]
ARMS = ["oprm", "sb_fill", "sb_L", "dense_fill", "bm25_chunk", "oprm_top3", "gold", "qonly"]


def mcnemar(x, y):
    w, l = int(((x > 0) & (y == 0)).sum()), int(((y > 0) & (x == 0)).sum())
    n = w + l
    return w, l, min(1.0, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n) if n else 1.0


def boot(d):
    r = np.random.default_rng(RU["seed"])
    m = np.array([d[r.integers(0, len(d), len(d))].mean() for _ in range(RU["boot"])])
    return np.quantile(m, 0.025), np.quantile(m, 0.975)


def flip(d):
    r, o, c = np.random.default_rng(RU["seed"]), abs(d.sum()), 0
    for _ in range(RU["flips"] // 1000):
        c += int((np.abs((r.integers(0, 2, (1000, len(d))) * 2 - 1) @ d) >= o - 1e-9).sum())
    return (c + 1) / (RU["flips"] + 1)


rows = {}
for f in sorted(glob.glob(f"{O}/oft*/screen/pager_rwkv7_out/pager_rwkv7.jsonl")):
    if "oftsmoke" in f:
        continue
    for ln in open(f, encoding="utf-8"):
        r = json.loads(ln)
        if r.get("event") != "oftest_row":
            continue
        p = r["sample"]
        if IDS.get(p) != r["id"] or r["L"] != M["settings"]["L"]:
            raise SystemExit(f"row {p} in {f} does not match the manifest")
        if p in rows:
            if any(rows[p][k] != r[k] for k in ["book_sha"] + [a + "_out" for a in ARMS if a + "_out" in r and a + "_out" in rows[p]]):
                raise SystemExit(f"conflicting duplicate at {p} in {f}")
            continue
        rows[p] = r
P = sorted(p for p in rows if all(a in rows[p] for a in ARMS))
full = P == sorted(IDS)
print(f"complete rows {len(P)}/{len(IDS)}" + ("" if full else "  PROVISIONAL, no verdict"))
if not P:
    raise SystemExit
col = lambda a, ps=None: np.array([float(rows[p][a]) for p in (ps or P)])
d = col("sb_fill") - col("oprm")
lo, hi = boot(d)
pf = flip(d)
w, l, pm = mcnemar(col("sb_fill_em"), col("oprm_em"))
print(f"PRIMARY sb_fill - oprm: F1 diff {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], flip p={pf:.2e}; em +{w}/-{l} p={pm:.2e}")
if full:
    h1 = lo > -RU["ni_margin_f1"]
    h2 = bool(h1 and pf < 0.05 and d.mean() > 0)
    h3 = h2 and pm < 0.05 and w > l
    print(f"  H1 not worse (margin {RU['ni_margin_f1']}): {h1}\n  H2 better F1: {h2}\n  H3 better em: {h3}")
    if hi < 0:
        print("  NOTE: the whole F1 interval is below 0: sb_fill is worse than OPRM")
print("\narm         F1x100  em     tokens  seconds (median)  answer in text  all supports")
for a in ARMS:
    s = f"{a:11s} {100 * col(a).mean():6.2f}  {col(a + '_em').mean():.3f}  {col(a + '_tokens').mean():6.0f}  {np.median(col(a + '_s')):10.1f}"
    print(s + f"        {col(a + '_has').mean():.2f}            {np.mean([rows[p][a + '_nsup'] == rows[p]['n_sup'] for p in P]):.2f}")
print("\nSECONDARY (exploratory, unadjusted), F1 difference from oprm")
for a in ARMS[1:]:
    e = col(a) - col("oprm")
    print(f"  {a:11s} {e.mean():+.4f} [{boot(e)[0]:+.4f}, {boot(e)[1]:+.4f}]")
for lab, ps in (("2-hop", [p for p in P if rows[p]["hops"] == 2]), ("3-4-hop", [p for p in P if rows[p]["hops"] > 2]),
                ("qonly F1 = 0", [p for p in P if rows[p]["qonly"] == 0])):
    if ps:
        e = col("sb_fill", ps) - col("oprm", ps)
        print(f"  sb_fill - oprm, {lab} (n={len(ps)}): {e.mean():+.4f} [{boot(e)[0]:+.4f}, {boot(e)[1]:+.4f}]")
