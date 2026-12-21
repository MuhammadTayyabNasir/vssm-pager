"""Round 31 rules (written 2026-12-21 before any test row; docs/plans/plan_round31.md). Usage: python tools/stats/stats_r31.py [root]
Part A, rule C: auto_sb - sb_multi > 0 AND auto_sb - sb_multi_err > 0, each two-sided sign-flip p < 0.05 (seed 31,
100,000 flips); 95% paired bootstrap intervals (10,000 draws). No scores before 400/400. Part B: seconds only."""
import glob, json, sys
import numpy as np
ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/raw/round31"
LO, HI, N = 1790, 2190, 400
ARMS = ("auto_sb", "sb_multi", "sb_multi_err", "sb_once")


def rows(job, event):
    return [r for f in glob.glob(f"{ROOT}/{job}/screen/pager_rwkv7_out/pager_rwkv7.jsonl")
            for r in map(json.loads, open(f, encoding="utf-8")) if r.get("event") == event]


print("PART B (seconds)")
for B in sorted({r["batch"] for r in rows("optime", "optime_sweep")}):
    s = [r for r in rows("optime", "optime_sweep") if r["batch"] == B]
    print(f"  batch {B:3d}: mean {np.mean([r['s'] for r in s]):6.1f} s (n={len(s)}), peak GB {max(max(r['peak_gb']) for r in s)}")
T = rows("optime", "optime_row")
if T:
    m = {k: np.median([r[k] for r in T]) for k in ("seq_s", "batch_s", "build_s", "query_s", "index_s", "split_s", "split_es_s", "plan_s", "plan_es_s")}
    print(f"  n={len(T)}, batch {T[0]['batch']}; medians " + ", ".join(f"{k} {v:.1f}" for k, v in m.items()))
    print(f"  same chunk as sequential: batched {sum(r['chosen'][0] == r['chosen'][1] for r in T)}, cached {sum(len(set(r['chosen'][2:]) | {r['chosen'][0]}) == 1 for r in T)}"
          f"; largest entropy difference {max(r['ent_diff'] for r in T):.3f}; early stop same steps {sum(r['same_steps'] for r in T)}, same answers {sum(r['same_answers'] for r in T)}")
    qs = sorted({int(k) for r in T for k in r["query"]})
    print("  stored states, query batch: " + ", ".join(f"{k}: {np.median([r['query'][str(k)] for r in T if str(k) in r['query']]):.1f} s (n={sum(str(k) in r['query'] for r in T)})" for k in qs)
          + f"; cache {np.median([r['cache_gb'] for r in T]):.1f} GB; batched phases prefill {np.median([r['phases']['prefill'] for r in T]):.1f}, query {np.median([r['phases']['query'] for r in T]):.1f}")
    best = np.array([min(r["seq_s"], r["batch_s"], r["build_s"] + r["query_s"]) for r in T])
    for k in ("split_s", "split_es_s"):
        x = best / np.array([r["index_s"] + r[k] for r in T])
        print(f"  one question, fastest OPRM / (index + {k}): median {np.median(x):.1f}, min {x.min():.1f}, max {x.max():.1f}")
    print("  questions per book:   " + "  ".join(f"{q:>7d}" for q in (1, 2, 5, 10, 50)))
    for name, a, b in (("OPRM sequential", 0, m["seq_s"]), ("OPRM batched", 0, m["batch_s"]), ("OPRM stored states", m["build_s"], m["query_s"]),
                       ("split", m["index_s"], m["split_s"]), ("split, early stop", m["index_s"], m["split_es_s"])):
        print(f"  {name:20s}  " + "  ".join(f"{a + q * b:7.0f}" for q in (1, 2, 5, 10, 50)))
print("PART A")
R = {r["sample"]: r for r in rows("sh[0-9]*", "short_row") if LO <= r["sample"] < HI}
P = [p for p in range(LO, HI) if p in R]
print(f"n={len(P)}/{N}")
if len(P) < N:
    print("missing positions:", [p for p in range(LO, HI) if p not in R][:60])
    raise SystemExit("not all rows are in: no scores shown (plan: no verdict before 400)")
col = {a: np.array([R[p][a] for p in P], float) for a in ARMS}
for a in ARMS:
    print(f"  {a:12s} F1 {100 * col[a].mean():5.1f}  em {np.mean([R[p][a + '_em'] for p in P]):.3f}  tokens {np.mean([R[p][a + '_tokens'] for p in P]):6.0f}  "
          + "  ".join(f"{h}-hop {100 * np.mean([R[p][a] for p in P if R[p]['hops'] == h]):.1f}" for h in (2, 3, 4))
          + (f"  best-of-k {100 * np.mean([R[p][a + '_oracle'] for p in P]):.1f}" if a + "_oracle" in R[P[0]] else ""))
print("  hops: " + ", ".join(f"{h}-hop {sum(R[p]['hops'] == h for p in P)}" for h in (2, 3, 4))
      + f"; steps mean {np.mean([len(R[p]['auto_subs']) for p in P]):.2f}")


def test(a, b):
    d, g, c = col[a] - col[b], np.random.default_rng(31), 0
    for _ in range(100):
        c += int((np.abs((g.integers(0, 2, (1000, len(d))) * 2 - 1) @ d) >= abs(d.sum()) - 1e-9).sum())
    ci = np.quantile(d[np.random.default_rng(31).integers(0, len(d), (10000, len(d)))].mean(1), [0.025, 0.975])
    p = (c + 1) / 100001
    print(f"  {a} - {b}: {d.mean():+.4f}  95% [{ci[0]:+.4f}, {ci[1]:+.4f}]  p={p:.4f}")
    return d.mean() > 0 and p < 0.05


print("PRIMARY")
ok = [test("auto_sb", b) for b in ("sb_multi", "sb_multi_err")]
print("  C the gain needs the split, not only short reads:", all(ok))
print("EXPLORATORY (unadjusted)")
for a, b in (("auto_sb", "sb_once"), ("sb_multi", "sb_once"), ("sb_multi_err", "sb_once")):
    test(a, b)
