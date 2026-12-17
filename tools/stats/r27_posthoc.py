"""Round 27 post hoc (2026-12-17, after the locked rules were applied; exploratory, no claim)."""
import glob, json
import numpy as np
L = lambda pat, ev: [r for f in glob.glob(pat) for r in map(json.loads, open(f, encoding="utf-8")) if r.get("event") == ev]
A = L("results/raw/round26/steps*/screen/pager_rwkv7_out/*.jsonl", "steps_row"); B = L("results/raw/round27/para*/screen/pager_rwkv7_out/*.jsonl", "para_row")
def t(name, d):
    d, g, c = np.array(d), np.random.default_rng(270), 0
    for _ in range(100):
        c += int((np.abs((g.integers(0, 2, (1000, len(d))) * 2 - 1) @ d) >= abs(d.sum()) - 1e-9).sum())
    ci = np.quantile(d[g.integers(0, len(d), (10000, len(d)))].mean(1), [.025, .975])
    print(f"{name}: n={len(d)} {d.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] p={(c + 1) / 100001:.4f}")
t("steps vs once, sentences, Round 26", [r["sb_steps"] - r["sb_once"] for r in A])
t("steps vs once, sentences, Round 27 (fresh)", [r["sb_steps"] - r["sb_once"] for r in B])
t("steps vs once, sentences, both", [r["sb_steps"] - r["sb_once"] for r in A + B])
t("steps vs once, paragraphs, Round 27", [r["pb_steps"] - r["pb_once"] for r in B])
t("paragraph steps vs sentence once (two changes)", [r["pb_steps"] - r["sb_once"] for r in B])
for a in ("sb_steps", "tb_steps", "pb_steps"):
    al = [all(r[a + "_has"]) for r in B]
    k1 = [r[a + "_step_f1"][0] for r in B if r[a + "_has"][0]]
    print(f"{a}: every needed fact read {np.mean(al):.2f}; final F1 then {np.mean([r[a] for r, x in zip(B, al) if x]):.2f}, else {np.mean([r[a] for r, x in zip(B, al) if not x]):.2f}; "
          f"step 1 F1 when its fact was read {np.mean(k1):.2f} (n={len(k1)})")
# same steps: step 1 has the same question in both arms; fact read in both
x = [(r["sb_steps_step_f1"][0], r["tb_steps_step_f1"][0], r["pb_steps_step_f1"][0]) for r in B if all(r[a + "_has"][0] for a in ("sb_steps", "tb_steps", "pb_steps"))]
print("step 1, fact read in all three arms: n=%d F1 sentences %.2f titled %.2f paragraphs %.2f" % ((len(x),) + tuple(np.mean(x, 0))))
t("  paragraphs - sentences on those", [c - a for a, _, c in x])
