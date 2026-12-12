"""Round 23 statistics: MuSiQue-Ans (dev split, answerable, pinned revision) padded to 128K. Written 2026-12-09 before
any dev or test result and revised the same day after Codex design review r6 (D1, D2, D5-D7), still before any result.
Plan: docs/plans/plan_round23.md. Frozen question lists: tools/stats/r23_manifest.json (make_r23_manifest.py).
Rows: every mhqa_row in results/raw/round23/<job>/ except the smoke job.

Integrity (D1): a row's id must equal the manifest id at its position; the same (task, position) seen in two jobs must
agree on book_sha, id and every arm both logged (else the script stops); verdicts need COMPLETE data: all 20 dev
positions with both OPRM sizes, all 100 P1 positions with sg16 and the chosen OPRM size, all 330 test positions with
sg16 and sb_m16. With incomplete data the script prints PROVISIONAL numbers and no verdict.
Score (D2): em (normalised first answer line equals the answer or an alias) is primary; f1 and cont10 secondary.
OPRM size rule (dev, original text): the size (2K or 8K) with the higher dev em; a tie goes to 8K.
PRIMARY (original text, exact two-sided McNemar, Holm over the two at family alpha 0.05, direction read after Holm):
  P1  sg16 vs OPRM at the dev-chosen size on the 100 P1 positions   (system comparison, not proof of multi-hop)
  P2  sg16 vs sb_m16 (sg16's own reader tokens) on the 330 test positions
  "holds" = Holm-significant and sg16 ahead; "reversed" = Holm-significant and sg16 behind; else "not significant"
  (an inconclusive result is read through its paired interval, not as evidence of no effect).
SECONDARY (reported, no claim): P1/P2 with f1 and cont10; lower-cased book (mhqa_lc: sentence arms, gold, qonly; no
OPRM, so no lower-cased P1); lcs arms (selection on lower-cased text, original reading); sg16_noobj / sg16_noexp vs
sb_m16; sgfill / sb_fill vs OPRM; sgfill vs sb_fill; gold vs gold_m1; by hop count (descriptive); P1 on questions
qonly gets wrong; OPRM any-chunk-right and chunk-holding-all-supports rates; token gaps and empty selections;
incidental answer hits in native distractors and padding.
Usage: python tools/stats/stats_r23.py"""
import glob, json, math, os

O = os.environ.get("R23_DIR", "results/raw/round23")   # override only for the synthetic self-check
M = json.load(open(os.environ.get("R23_MANIFEST", "tools/stats/r23_manifest.json")))
DEV = [int(p) for p in M["dev"]]
TEST = [int(p) for p in M["test"]]
P1 = M["p1_positions"]
IDS = {**{int(p): i for p, i in M["dev"].items()}, **{int(p): i for p, i in M["test"].items()}}
VOLATILE = {"event", "time", "model", "wall_s", "sent_select_s"}


def mc(a, b):
    w = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b)); n = w + l
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n) if n else 1.0
    N = len(a); d = (w - l) / N if N else 0.0
    se = math.sqrt(max(0.0, (w + l) - (w - l) ** 2 / N)) / N if N else 0.0
    return w, l, p, d, d - 1.96 * se, d + 1.96 * se


def fmt(name, r, n):
    w, l, p, d, lo, hi = r
    return f"  {name:38s} n={n:3d} +{w}/-{l}  p={p:.2e}  diff={d:+.3f} [{lo:+.3f}, {hi:+.3f}]"


rows = {}
for f in sorted(glob.glob(f"{O}/*/screen/pager_rwkv7_out/pager_rwkv7.jsonl")):
    if any(x in f.replace("\\", "/") for x in ("/mqsmoke", "/mqpilot")):   # smoke and pilot runs never enter the analysis
        continue
    for L in open(f, encoding="utf-8"):
        r = json.loads(L)
        if r.get("event") != "mhqa_row":
            continue
        k = (r["task"], r["sample"])
        if IDS.get(r["sample"]) != r["id"]:
            raise SystemExit(f"id {r['id']} at {k} does not match the manifest ({IDS.get(r['sample'])}) in {f}")
        old = rows.setdefault(k, {})
        for a, v in r.items():
            if a in VOLATILE or v is None:
                continue
            if a in old and old[a] != v and a not in ("sel", "sel_tokens"):
                raise SystemExit(f"conflicting duplicate at {k}: field {a} differs ({f})")
            if a in ("sel", "sel_tokens"):
                for c, x in v.items():
                    if c in old.setdefault(a, {}) and old[a][c] != x:
                        raise SystemExit(f"conflicting duplicate at {k}: {a}[{c}] differs ({f})")
                    old[a][c] = x
            else:
                old[a] = v


def have(task, pos, arms):
    return [p for p in pos if (task, p) in rows and all(a in rows[(task, p)] for a in arms)]


def col(task, pos, arm):
    return [bool(rows[(task, p)][arm]) for p in pos]


def pair(task, pos, a, b, metric=""):
    pp = have(task, pos, [a + metric, b + metric])
    if metric == "_f1":
        x = [rows[(task, p)][a + metric] for p in pp]; y = [rows[(task, p)][b + metric] for p in pp]
        n = len(pp); d = (sum(x) - sum(y)) / n if n else 0
        return f"  {a + metric} vs {b + metric}: n={n} mean diff {d:+.3f}"
    return fmt(f"{a}{metric} vs {b}{metric}", mc(col(task, pp, a + metric), col(task, pp, b + metric)), len(pp))


# ---- dev: OPRM size
dv = have("mhqa", DEV, ["oprm2k", "oprm8k"])
complete = {"dev": len(dv) == len(DEV)}
if not dv:
    raise SystemExit("no dev rows with both OPRM sizes yet")
a2, a8 = (sum(col("mhqa", dv, n)) / len(dv) for n in ("oprm2k", "oprm8k"))
SIZE = "oprm2k" if a2 > a8 else "oprm8k"
print(f"DEV n={len(dv)}/{len(DEV)}: OPRM 2K em {a2:.2f}, 8K em {a8:.2f} -> {SIZE}"
      + ("" if complete["dev"] else "  INCOMPLETE (size choice provisional)"))

# ---- primary
p1 = have("mhqa", P1, ["sg16", SIZE]); p2 = have("mhqa", TEST, ["sg16", "sb_m16"])
complete["p1"], complete["p2"] = len(p1) == len(P1), len(p2) == len(TEST)
prim = {"P1 sg16 vs " + SIZE: (mc(col("mhqa", p1, "sg16"), col("mhqa", p1, SIZE)), len(p1), len(P1)),
        "P2 sg16 vs sb_m16": (mc(col("mhqa", p2, "sg16"), col("mhqa", p2, "sb_m16")), len(p2), len(TEST))}
print("\n===== PRIMARY (mhqa, em)")
for name, (r, n, need) in prim.items():
    print(fmt(name, r, n) + ("" if n == need else f"  INCOMPLETE ({n}/{need})"))
ps = sorted(prim.items(), key=lambda kv: kv[1][0][2]); m = len(ps); adj, run = {}, 0.0
for i, (name, (r, n, need)) in enumerate(ps):
    run = max(run, min(1.0, (m - i) * r[2])); adj[name] = run
if all(complete.values()):
    print("  Holm-adjusted (two-sided, family alpha 0.05), direction read after:")
    for name, (r, n, need) in prim.items():
        verdict = ("holds" if r[0] > r[1] else "reversed") if adj[name] < 0.05 else "not significant"
        print(f"    {name}: adjusted p={adj[name]:.2e} -> {verdict}")
else:
    print(f"  PROVISIONAL, no verdict: complete = {complete}")

# ---- secondary
for task in ("mhqa", "mhqa_lc"):
    t = have(task, TEST, ["sg16"])
    if not t:
        print(f"\n{task}: no test rows"); continue
    print(f"\n===== SECONDARY {task} (test n={len(t)})")
    arms = [a for a in ("sg16", "sgfill", "sb_m16", "sb_fill", "sg16_lcs", "sgfill_lcs", "sb_m16_lcs", "sb_fill_lcs",
                        "sg16_noobj", "sg16_noexp", "gold", "gold_m1", "qonly", SIZE) if have(task, t, [a])]
    for met in ("", "_f1", "_cont10"):
        print(f"  {'em' if not met else met[1:]}: " + "  ".join(
            f"{a}={sum(rows[(task, p)][a + met] for p in have(task, t, [a + met])) / max(1, len(have(task, t, [a + met]))):.2f}"
            f"(n={len(have(task, t, [a + met]))})" for a in arms))
    sa = [a for a in arms if have(task, t, ["allsup_" + a])]
    print("  answer in selection: " + "  ".join(f"{a}={sum(rows[(task, p)][a + '_has'] for p in t) / len(t):.2f}" for a in sa))
    print("  all supports touched: " + "  ".join(f"{a}={sum(rows[(task, p)]['allsup_' + a] for p in t) / len(t):.2f}" for a in sa))
    print("  reader tokens: " + "  ".join(f"{a}={sum(rows[(task, p)]['sel_tokens'][a] for p in t) / len(t):.0f}" for a in sa))
    print("  empty selections: " + "  ".join(f"{a}={sum(rows[(task, p)]['sel_tokens'][a] == 0 for p in t)}" for a in sa))
    if "sb_m16" in sa:
        gap = [rows[(task, p)]["sel_tokens"]["sg16"] - rows[(task, p)]["sel_tokens"]["sb_m16"] for p in t]
        print(f"  token gap sg16 - sb_m16: mean {sum(gap) / len(gap):+.1f}, min {min(gap)}, max {max(gap)}")
    print(f"  incidental answer hits (non-gold paragraphs containing an answer): native mean "
          f"{sum(rows[(task, p)]['ans_hits_native'] for p in t) / len(t):.2f}, padding mean "
          f"{sum(rows[(task, p)]['ans_hits_pad'] for p in t) / len(t):.2f}")
    pos1 = P1 if task == "mhqa" else []
    for a, b, pos in (("sg16", SIZE, pos1), ("sg16", "sb_m16", TEST), ("sg16_lcs", "sb_m16_lcs", TEST),
                      ("sg16_lcs", SIZE, pos1), ("sg16_noobj", "sb_m16", TEST), ("sg16_noexp", "sb_m16", TEST),
                      ("sgfill", SIZE, pos1), ("sb_fill", SIZE, pos1), ("sgfill", "sb_fill", TEST),
                      ("gold", "gold_m1", TEST), ("gold", "sg16", TEST)):
        if have(task, pos, [a, b]):
            print(pair(task, pos, a, b))
            if (a, b) in (("sg16", SIZE), ("sg16", "sb_m16")):
                print(pair(task, pos, a, b, "_cont10")); print(pair(task, pos, a, b, "_f1"))
    for lab, hop in (("2-hop", lambda h: h == 2), ("3-4-hop", lambda h: h >= 3)):
        for a, b, pos in (("sg16", SIZE, pos1), ("sg16", "sb_m16", TEST)):
            pp = [p for p in have(task, pos, [a, b]) if hop(rows[(task, p)]["hops"])]
            if pp:
                print(fmt(f"{lab}: {a} vs {b}", mc(col(task, pp, a), col(task, pp, b)), len(pp)))
    pp = [p for p in have(task, pos1, ["sg16", SIZE, "qonly"]) if not rows[(task, p)]["qonly"]]
    if pp:
        print(fmt(f"qonly wrong: sg16 vs {SIZE}", mc(col(task, pp, "sg16"), col(task, pp, SIZE)), len(pp)))
    for n in ("oprm2k", "oprm8k"):
        pp = have(task, P1 + DEV, [n])
        if pp:
            print(f"  {n} (n={len(pp)}): em {sum(rows[(task, p)][n] for p in pp) / len(pp):.2f}, some chunk right "
                  f"{sum(rows[(task, p)][n + '_any'] for p in pp) / len(pp):.2f}, some chunk holds all supports "
                  f"{sum(rows[(task, p)][n + '_allsup'] for p in pp) / len(pp):.2f}")
