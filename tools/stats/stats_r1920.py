"""Rounds 19 + 20 statistics (written 2026-12-06 before any result; contrasts as pre-registered in DATA.md).
ROUND 20 PRIMARY: per task (qa1 ss1x128, qa4 ss4x128, qa5 ss5x128) sg16 vs sb_m16, exact McNemar, Holm over 3 tasks.
  SECONDARY: sgfill vs sb_fill per task; each sentence arm vs the earlier bm25_prf / graph_auto / NB R4 / NB-clean R4 /
  OPRM 8K rows on the same samples (Rounds 15/16), paired by sample after checking the question matches.
ROUND 19: (M4) nbclean_R4 vs nb_R4 and graph_auto vs nbclean_R4 within nc3x128 / nc2x128;
  (N1) chain_bank, chainI_bank, chainI_<arm>; writer loss = 1 - chainI_bank, retrieval loss = chainI_bank - chainI_graph_auto;
  (m5) gold_in_tail; (M8) sent_select_s in st3x128. Missing jobs are skipped, so the script runs on partial results.
Usage: python tools/stats/stats_r1920.py"""
import json, math, os, statistics as st
O = "results/raw/round08_21"
def mc(a, b):
    w = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b)); n = w + l
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n) if n else 1.0
    N = len(a); d = (w - l) / N if N else 0.0
    se = math.sqrt(max(0.0, (w + l) - (w - l) ** 2 / N)) / N if N else 0.0
    return w, l, p, d, d - 1.96 * se, d + 1.96 * se
def fmt(name, r, n):
    w, l, p, d, lo, hi = r
    return f"  {name:28s} n={n:3d} +{w}/-{l}  p={p:.2e}  diff={d:+.2f} [{lo:+.2f}, {hi:+.2f}]"
def load(*jobs, need=None):
    d = {}
    for j in jobs:
        f = f"{O}/{j}/screen/pager_rwkv7_out/pager_rwkv7.jsonl"
        if not os.path.exists(f):
            continue
        for L in open(f, encoding="utf-8"):
            r = json.loads(L)
            if "sample" in r and (need is None or need in r):
                d.setdefault(r["sample"], {}).update(r)
    return d
def have(j):
    return os.path.exists(f"{O}/{j}/screen/pager_rwkv7_out/pager_rwkv7.jsonl")
def holm(prim, m):
    for k, (task, p) in enumerate(sorted(prim, key=lambda t: t[1])):
        print(f"  {task}: p={p:.2e}, Holm threshold {0.05/(m-k):.4f} -> {'REJECT H0' if p <= 0.05/(m-k) else 'keep H0'}")

print("==================== ROUND 20: sentence rule on qa1 / qa4 / qa5 (128K) ====================")
R20 = (("qa1", "ss1x128", ("nq1x128",), ("oq1x128",)),
       ("qa4", "ss4x128", ("nq4x128",), ("oq4x128",)),
       ("qa5", "ss5x128", ("nq5x128a", "nq5x128b", "nq5x128c"), ("oq5x128a", "oq5x128b", "oq5x128c")))
arms = ("sg16", "sgfill", "sb_m16", "sb_fill", "qonly")
prim = []
for task, j, nq, oq in R20:
    if not have(j):
        print(task, j, "not downloaded yet"); continue
    D = load(j, need="sel"); rows = [D[s] for s in sorted(D)]
    print(f"{task} {j} n={len(rows)} " + " ".join(f"{a}={sum(r[a] for r in rows)/len(rows):.2f}" for a in arms))
    print("  tokens " + " ".join(f"{a}={sum(r['sel_tokens'][a] for r in rows)/len(rows):.1f}" for a in arms[:4]))
    for a, b in (("sg16", "sb_m16"), ("sgfill", "sb_fill"), ("sg16", "sb_fill"), ("sgfill", "sg16")):
        r = mc([x[a] for x in rows], [x[b] for x in rows]); print(fmt(f"{a} vs {b}", r, len(rows)))
        if (a, b) == ("sg16", "sb_m16"):
            prim.append((task, r[2]))
    E = load(*nq, need="nb_R4"); P = load(*oq, need="oprm8k")
    for nm, src, keys in (("earlier notes run", E, ("nb_R4", "nbclean_R4", "graph_auto", "bm25_prf")), ("earlier OPRM run", P, ("oprm8k",))):
        com = sorted(set(D) & set(src))
        bad = sum(D[s]["question"].strip() != src[s]["question"].strip() for s in com)
        if not com:
            print(f"  {nm}: no overlap"); continue
        print(f"  vs {nm}: paired n={len(com)}, question mismatches {bad} " + " ".join(f"{k}={sum(src[s][k] for s in com)/len(com):.2f}" for k in keys))
        for a in ("sg16", "sgfill", "sb_fill"):
            for k in keys:
                print(fmt(f"{a} vs {k}", mc([D[s][a] for s in com], [src[s][k] for s in com]), len(com)))
if prim:
    print(f"PRIMARY Holm ({len(prim)} of 3 tasks available; threshold uses m=3):"); holm(prim, 3)

print("==================== ROUND 19: NB-clean, writer vs retrieval loss, tail, latency ====================")
for task, j, ref in (("qa3", "nc3x128", "rc3x128a"), ("qa2", "nc2x128", "rc2x128a")):
    if not have(j):
        print(task, j, "not downloaded yet"); continue
    D = load(j, need="nb_R4"); rows = [D[s] for s in sorted(D)]
    conds = [c for c in ("nb_R4", "nbclean_R4", "graph_auto", "gold") if c in rows[0]]
    print(f"{task} {j} n={len(rows)} " + " ".join(f"{c}={sum(r[c] for r in rows)/len(rows):.2f}" for c in conds))
    for a, b in (("nbclean_R4", "nb_R4"), ("graph_auto", "nbclean_R4"), ("graph_auto", "nb_R4")):
        print(fmt(f"{a} vs {b}", mc([x[a] for x in rows], [x[b] for x in rows]), len(rows)))
    R = load(ref, need="graph_auto"); com = sorted(set(D) & set(R))
    if com:
        print(f"  consistency: graph_auto here vs {ref} n={len(com)}: {sum(D[s]['graph_auto'] for s in com)/len(com):.2f} vs {sum(R[s]['graph_auto'] for s in com)/len(com):.2f}, agree {sum(D[s]['graph_auto']==R[s]['graph_auto'] for s in com)}/{len(com)}")
    g = [r for r in rows if "chainI_bank" in r]
    if g:
        n = len(g); m = lambda k: sum(bool(r.get(k)) for r in g) / n
        ib, ig = m("chainI_bank"), m("chainI_graph_auto")
        print(f"  N1 (n={n}): chain_bank={m('chain_bank'):.2f} chainI_bank={ib:.2f} chainI_graph_auto={ig:.2f} "
              + " ".join(f"chainI_{c}={m('chainI_'+c):.2f}" for c in ("bm25_prf", "ga_direct", "ga_noseed") if ("chainI_" + c) in g[0]))
        print(f"  writer loss (1 - chainI_bank) = {1-ib:.2f}; retrieval loss (chainI_bank - chainI_graph_auto) = {ib-ig:.2f}")
        t = [r.get("gold_in_tail", 0) for r in g]
        print(f"  m5 gold_in_tail: rows with >=1 gold sentence in the skipped tail = {sum(x > 0 for x in t)}/{n}; total {sum(t)} of {sum(r.get('gold_n', 0) for r in g)} gold sentences")
if have("st3x128"):
    D = load("st3x128", need="sel"); rows = [D[s] for s in sorted(D)]
    ts = [r["sent_select_s"] for r in rows if "sent_select_s" in r]
    if ts:
        print(f"M8 st3x128 sent_select_s n={len(ts)}: mean {st.mean(ts):.3f} s, median {st.median(ts):.3f} s, max {max(ts):.3f} s")
    ws = [r["wall_s"] for r in rows if "wall_s" in r]
    if ws:
        print(f"   wall_s per sample (all arms incl. reads): mean {st.mean(ws):.1f} s")
else:
    print("st3x128 not downloaded yet")
