"""Round 21 statistics: OPRM chunk-size sweep (written 2026-12-07 before any result; pre-registered in DATA.md).
Per task: OPRM accuracy and any-chunk-right at 2K/4K/16K/32K (os<t>x128) and 8K (earlier oq runs, same samples);
BEST size per task chosen on these same samples (favours OPRM). Test: sg16 / sgfill / sb_fill (Rounds 17d / 20)
vs best-size OPRM, exact McNemar per task and pooled. Keep "sentences beat OPRM" only if sg16 > best OPRM pooled, p<0.05.
Also checks osmoke's 8K answer against oq3x128 sample 0. Usage: python tools/stats/stats_r21.py"""
import json, math, os
O = "results/raw/round08_21"
def mc(a, b):
    w = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b)); n = w + l
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n) if n else 1.0
    N = len(a); d = (w - l) / N
    se = math.sqrt(max(0.0, (w + l) - (w - l) ** 2 / N)) / N
    return w, l, p, d, d - 1.96 * se, d + 1.96 * se
def fmt(name, r, n):
    w, l, p, d, lo, hi = r
    return f"  {name:26s} n={n:3d} +{w}/-{l}  p={p:.2e}  diff={d:+.2f} [{lo:+.2f}, {hi:+.2f}]"
def load(*jobs, need, task=None):
    d = {}
    for j in jobs:
        f = f"{O}/{j}/screen/pager_rwkv7_out/pager_rwkv7.jsonl"
        if not os.path.exists(f):                     # e.g. oq2x128 (qa2 OPRM 8K, samples 0-24) lives in round07
            f = f"results/raw/round07/{j}/screen/pager_rwkv7_out/pager_rwkv7.jsonl"
        if os.path.exists(f):
            for L in open(f, encoding="utf-8"):
                r = json.loads(L)
                if "sample" in r and need in r and (task is None or r.get("task") == task):
                    d.setdefault(r["sample"], {}).update(r)
    return d
S = load("osmoke", need="oprm8k")
if S:
    E = load("oq3x128", need="oprm8k")
    for s in S:
        print(f"path check sample {s}: osmoke oprm8k={S[s]['oprm8k']} out={S[s]['oprm8k_out']!r} | oq3x128 oprm8k={E[s]['oprm8k']} out={E[s]['oprm8k_out']!r}"
              f" -> {'MATCH' if S[s]['oprm8k_out'] == E[s]['oprm8k_out'] else 'DIFFERENT'}")
        print("  sec per size: " + " ".join(f"{k}={S[s][k]:.0f}" for k in S[s] if k.startswith("oprm") and k.endswith("_s")))
TASKS = {"qa1": ("ss1x128", ("oq1x128",)), "qa2": ("sg2x128", ("oq2x128",)), "qa3": ("sg3x128", ("oq3x128",)),
         "qa4": ("ss4x128", ("oq4x128",)), "qa5": ("ss5x128", ("oq5x128a",))}
sizes = ["oprm2k", "oprm4k", "oprm8k", "oprm16k", "oprm32k"]
pool = {a: ([], []) for a in ("sg16", "sgfill", "sb_fill")}
pool8 = {a: ([], []) for a in ("sg16",)}
for t, (sj, oj) in TASKS.items():
    W = load("osAx128", f"os{t[-1]}x128", need="oprm2k", task=t)   # a dedicated os<t> job, if present, overrides osAx128 (DATA.md)   # osAx128 = Round 21b combined qa1-qa4 job
    if not W:
        print(t, f"os{t[-1]}x128 not downloaded yet"); continue
    E = load(*oj, need="oprm8k"); Sn = load(sj, need="sel")
    com = sorted(set(W) & set(E) & set(Sn))
    bad = sum(W[s]["question"].strip() != E[s]["question"].strip() or W[s]["question"].strip() != Sn[s]["question"].strip() for s in com)
    if "oprm8k" in W[com[0]]:                         # os3x128 re-runs 8K: path check against the old run
        same = sum(W[s]["oprm8k_out"] == E[s]["oprm8k_out"] for s in com)
        print(f"  path check {t}: sweep 8K answer equals the earlier OPRM 8K answer on {same}/{len(com)} samples")
    for s in com:
        W[s]["oprm8k"] = E[s]["oprm8k"]; W[s]["oprm8k_any"] = E[s]["oprm8k_diag"]["any_ok"]
    acc = {k: sum(W[s][k] for s in com) / len(com) for k in sizes}
    anyok = {k: sum(bool(W[s][k + "_any"]) for s in com) / len(com) for k in sizes}
    best = max(sizes, key=lambda k: (acc[k], k == "oprm8k"))
    print(f"{t} n={len(com)} question mismatches {bad}")
    print("  OPRM acc  " + " ".join(f"{k}={acc[k]:.2f}" for k in sizes) + f"   best={best}")
    print("  any chunk " + " ".join(f"{k}={anyok[k]:.2f}" for k in sizes))
    print("  sentence  " + " ".join(f"{a}={sum(Sn[s][a] for s in com)/len(com):.2f}" for a in pool))
    for a in pool:
        x, y = [Sn[s][a] for s in com], [W[s][best] for s in com]
        print(fmt(f"{a} vs best OPRM ({best})", mc(x, y), len(com)))
        pool[a][0].extend(x); pool[a][1].extend(y)
    pool8["sg16"][0].extend(Sn[s]["sg16"] for s in com); pool8["sg16"][1].extend(W[s]["oprm8k"] for s in com)
if pool["sg16"][0]:
    print("POOLED over available tasks:")
    for a, (x, y) in pool.items():
        print(fmt(f"{a} vs best-size OPRM", mc(x, y), len(x)))
    x, y = pool8["sg16"]; print(fmt("sg16 vs OPRM 8K (reference)", mc(x, y), len(x)))
    w, l, p, *_ = mc(*pool["sg16"])
    print("DECISION:", "keep 'sentence selection beats OPRM' (sg16 > best-size OPRM, p<0.05)" if (w > l and p < 0.05)
          else "reword the OPRM claim to the 8K setting")
