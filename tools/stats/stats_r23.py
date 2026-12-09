"""Round 23 statistics: MuSiQue-Ans (dev split, answerable) padded to 128K (written 2026-12-09 before any dev or test
result; to be pre-registered in DATA.md with this file). Plan: docs/plans/plan_round23.md.
Questions: a fixed permutation of the answerable dev questions (perm seed 23); positions 0-19 = DEV (only to choose
OPRM's chunk size), positions 20-119 = TEST. Rows: every mhqa_row in results/raw/round23/<job>/ (smoke job excluded).
OPRM size rule (DEV, original text): the size (2K or 8K) with the higher DEV accuracy; a tie goes to 8K.
PRIMARY (TEST, original text, exact two-sided McNemar, Holm over the two at family alpha 0.05):
  P1  sg16 vs OPRM at the DEV-chosen size     (re-reading selected sentences beats chunked prefill)
  P2  sg16 vs sb_m16 (equal reader tokens)    (name links beat keyword search)
  A claim holds only if sg16 is ahead and its Holm-adjusted test is significant; otherwise the paper says it did
  not replicate on MuSiQue (P2 failing scopes the name-link claim to bAbI-style text).
SECONDARY (reported, no claim): the same on the lower-cased copy; by hop count (2 vs 3-4); sgfill and sb_fill vs OPRM;
sgfill vs sb_fill; P1 on questions qonly gets wrong; accuracies of gold and qonly; has / chain recall per arm.
Usage: python tools/stats/stats_r23.py"""
import glob, json, math, os

O = os.environ.get("R23_DIR", "results/raw/round23")   # override only for the synthetic self-check
DEV, TEST = range(0, 20), range(20, 120)


def mc(a, b):
    w = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b)); n = w + l
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n) if n else 1.0
    N = len(a); d = (w - l) / N if N else 0.0
    se = math.sqrt(max(0.0, (w + l) - (w - l) ** 2 / N)) / N if N else 0.0
    return w, l, p, d, d - 1.96 * se, d + 1.96 * se


def fmt(name, r, n):
    w, l, p, d, lo, hi = r
    return f"  {name:34s} n={n:3d} +{w}/-{l}  p={p:.2e}  diff={d:+.2f} [{lo:+.2f}, {hi:+.2f}]"


rows = {}                                              # (task, position) -> merged row
for f in sorted(glob.glob(f"{O}/*/screen/pager_rwkv7_out/pager_rwkv7.jsonl")):
    if "/mqsmoke/" in f.replace("\\", "/"):
        continue
    for L in open(f, encoding="utf-8"):
        r = json.loads(L)
        if r.get("event") == "mhqa_row":
            k = (r["task"], r["sample"])
            if k in rows and rows[k]["id"] != r["id"]:
                raise SystemExit(f"question mismatch at {k}")
            rows.setdefault(k, {}).update({a: v for a, v in r.items() if v is not None})


def get(task, pos, arm):
    return [rows[(task, p)][arm] for p in pos]


def avail(task, positions, arms):
    return [p for p in positions if (task, p) in rows and all(a in rows[(task, p)] for a in arms)]


# ---- OPRM size from DEV
dv = avail("mhqa", DEV, ["oprm2k", "oprm8k"])
if not dv:
    raise SystemExit("no DEV rows with both OPRM sizes yet")
a2, a8 = (sum(get("mhqa", dv, n)) / len(dv) for n in ("oprm2k", "oprm8k"))
SIZE = "oprm2k" if a2 > a8 else "oprm8k"
print(f"DEV n={len(dv)}: OPRM 2K {a2:.2f}, 8K {a8:.2f} -> chosen {SIZE}" + ("" if len(dv) == 20 else "  (INCOMPLETE DEV)"))

for task in ("mhqa", "mhqa_lc"):
    arms = ["sg16", "sgfill", "sb_m16", "sb_fill", "gold", "qonly", SIZE]
    t = avail(task, TEST, ["sg16", "sb_m16"])
    if not t:
        print(f"\n{task}: no TEST rows"); continue
    print(f"\n===== {task} TEST n={len(t)}" + ("" if len(t) == 100 else " (INCOMPLETE)"))
    print("  accuracy: " + "  ".join(f"{a}={sum(get(task, avail(task, t, [a]), a)) / max(1, len(avail(task, t, [a]))):.2f}"
                                       f"(n={len(avail(task, t, [a]))})" for a in arms))
    print("  has:   " + "  ".join(f"{a}={sum(rows[(task, p)][a + '_has'] for p in t) / len(t):.2f}" for a in arms[:4]))
    print("  chain: " + "  ".join(f"{a}={sum(rows[(task, p)]['chain_' + a] for p in t) / len(t):.2f}" for a in arms[:4]))
    print("  reader tokens: " + "  ".join(f"{a}={sum(rows[(task, p)]['sel_tokens'][a] for p in t) / len(t):.0f}" for a in arms[:4]))
    res = {}
    t1 = avail(task, TEST, ["sg16", SIZE])
    if t1:
        res["P1 sg16 vs " + SIZE] = (mc(get(task, t1, "sg16"), get(task, t1, SIZE)), len(t1))
    res["P2 sg16 vs sb_m16"] = (mc(get(task, t, "sg16"), get(task, t, "sb_m16")), len(t))
    for name, (r, n) in res.items():
        print(fmt(name, r, n))
    if task == "mhqa":
        print("  PRIMARY, Holm over P1 and P2 (family alpha 0.05):")
        ps = sorted(res.items(), key=lambda kv: kv[1][0][2]); stop = False
        for i, (name, (r, n)) in enumerate(ps):
            thr = 0.05 / (len(ps) - i); ok = (not stop) and r[2] < thr and r[0] > r[1]; stop = stop or not ok
            print(f"    {name}: p={r[2]:.2e} threshold {thr:.4f} -> {'HOLDS' if ok else 'does not replicate'}")
        if len(res) < 2:
            print("    (P1 missing: no OPRM rows at the chosen size on TEST)")
    print("  secondary:")
    for a, b in (("sgfill", SIZE), ("sb_fill", SIZE), ("sgfill", "sb_fill"), ("gold", "sg16")):
        tt = avail(task, TEST, [a, b])
        if tt:
            print(fmt(f"{a} vs {b}", mc(get(task, tt, a), get(task, tt, b)), len(tt)))
    for lab, hop in (("2-hop", lambda h: h == 2), ("3-4-hop", lambda h: h >= 3)):
        for a, b in (("sg16", SIZE), ("sg16", "sb_m16")):
            tt = [p for p in avail(task, TEST, [a, b]) if hop(rows[(task, p)]["hops"])]
            if tt:
                print(fmt(f"{lab}: {a} vs {b}", mc(get(task, tt, a), get(task, tt, b)), len(tt)))
    tt = [p for p in avail(task, TEST, ["sg16", SIZE, "qonly"]) if not rows[(task, p)]["qonly"]]
    if tt:
        print(fmt(f"qonly wrong: sg16 vs {SIZE}", mc(get(task, tt, "sg16"), get(task, tt, SIZE)), len(tt)))
