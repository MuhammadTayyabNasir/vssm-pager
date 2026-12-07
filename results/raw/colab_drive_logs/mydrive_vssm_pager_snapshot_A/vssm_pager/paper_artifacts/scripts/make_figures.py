"""Build every paper figure, table and number macro from data/results.json.

Nothing in the paper is typed by hand: tables (LaTeX + Markdown), figures (300-dpi PDF + PNG)
and paper/results_macros.tex (numbers quoted in the prose) all come from the logged results.

    python scripts/make_figures.py [results.json] [out_dir]

Defaults: data/results.json and paper/ relative to the repository root.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "results.json")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "paper")
FIG, TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

R = json.load(open(SRC))
S, D = R["slow"], R["decay"]
RB = 128          # read block used for every headline number
BUDGET = 16       # anchors per layer for the policy comparison

# Okabe-Ito palette (colorblind safe)
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "red": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
POL_STYLE = {"fixed": (OI["grey"], "s", "Fixed"), "drift": (OI["blue"], "o", "L2 drift"),
             "surprise": (OI["orange"], "^", "Surprise"), "forget": (OI["red"], "v", "Forget gate"),
             "hybrid": (OI["purple"], "D", "Hybrid")}
POLICIES = ["fixed", "drift", "surprise", "forget", "hybrid"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "axes.spines.top": False, "axes.spines.right": False,
})
COL_W, PAGE_W = 3.5, 7.16   # IEEE column / full text width (inches)


def pick(rows, **kw):
    out = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    return out


def one(rows, **kw):
    out = pick(rows, **kw)
    if len(out) != 1:
        raise KeyError(f"expected one record for {kw}, got {len(out)}")
    return out[0]


def vanilla(rows, **kw):
    # vanilla does not depend on the read block; take whichever block size logged it
    out = [r for r in pick(rows, policy="none", **kw)]
    return out[0]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)


pct = lambda x: 100.0 * x

# ---------------------------------------------------------------------------------------------
# Headline numbers
# ---------------------------------------------------------------------------------------------
pk16 = dict(gap_len=16384)
v16 = vanilla(S["passkey"], **pk16)
d16 = one(S["passkey"], policy="drift", budget=BUDGET, read_block=RB, **pk16)
kv16 = d16["kv_equiv_mb"]
tiers = {(t["tier_config"], t["batched"]): t for t in S["tier"]}
prof = {(p["seq_len"], p["policy"], p.get("path"), p.get("read_block")): p for p in S["profile"]}
van_tps = prof[(8192, "none", "vanilla", RB)]["tok_per_s"]
bat_fixed = prof[(8192, "fixed", "batched", RB)]["tok_per_s"]
bat_forget = prof[(8192, "forget", "batched", RB)]["tok_per_s"]
blk_fixed = prof[(8192, "fixed", "fast", RB)]["tok_per_s"]
exa_fixed = prof[(8192, "fixed", "exact", RB)]["tok_per_s"]
ppl = {(p["ctx_len"], p["policy"], p.get("gamma"), p.get("read_block")): p["ppl"] for p in S["ppl"]}
diag = {(m, r["setting"], r["layer"]): r for m, rows in (("slow", S["diagnose"]), ("decay", D["diagnose"]))
        for r in rows}

macros = {
    "PKVanilla": f"{pct(v16['acc']):.1f}", "PKDrift": f"{pct(d16['acc']):.1f}",
    "PKDriftMB": f"{d16['total_mb']:.2f}", "KVMB": f"{kv16:.1f}",
    "KVRatio": f"{kv16 / d16['total_mb']:.0f}", "PKSeqLen": f"{d16['seq_len']:,}".replace(",", "{,}"),
    "MQVanilla": f"{pct(vanilla(S['mqar'], num_pairs=128)['acc']):.1f}",
    "MQDrift": f"{pct(one(S['mqar'], policy='drift', budget=BUDGET, read_block=RB, num_pairs=128)['acc']):.1f}",
    "VanTPS": f"{van_tps / 1e3:.0f}K", "BatFixedTPS": f"{bat_fixed / 1e3:.0f}K",
    "BatForgetTPS": f"{bat_forget / 1e3:.0f}K", "BlkFixedTPS": f"{blk_fixed / 1e3:.1f}K",
    "ExaFixedTPS": f"{exa_fixed / 1e3:.1f}K", "SlowdownBatched": f"{van_tps / bat_fixed:.1f}",
    "SpeedupBatchedBlock": f"{bat_fixed / blk_fixed:.1f}", "SpeedupBatchedExact": f"{bat_fixed / exa_fixed:.0f}",
    "TierHotAcc": f"{pct(tiers[('all_hot', True)]['acc']):.1f}",
    "TierIntEightAcc": f"{pct(tiers[('hot4_warm8_int8_disk', True)]['acc']):.1f}",
    "TierIntFourAcc": f"{pct(tiers[('hot4_warm8_int4_disk', True)]['acc']):.1f}",
    "TierMinBatTPS": f"{tiers[('hot1_warm1_int8_disk', True)]['tok_per_s'] / 1e3:.0f}K",
    "TierMinBlkTPS": f"{tiers[('hot1_warm1_int8_disk', False)]['tok_per_s'] / 1e3:.1f}K",
    "TierMinBlkPCIe": f"{tiers[('hot1_warm1_int8_disk', False)]['h2d_bytes'] / 2**20:.1f}",
    "TierMinBlkDisk": f"{tiers[('hot1_warm1_int8_disk', False)]['disk_read_bytes'] / 2**20:.1f}",
    "PPLVanilla": f"{ppl[(1024, 'none', 0.0, None)]:.2f}", "PPLFixedLow": f"{ppl[(1024, 'fixed', 0.1, RB)]:.2f}",
    "PPLFixedHigh": f"{ppl[(1024, 'fixed', 0.3, RB)]:.2f}",
    "TrainRecall": f"{pct(S['convergence'][-1]['acc']):.1f}", "DecayTrainRecall": f"{pct(D['convergence'][-1]['acc']):.1f}",
    "SlowLOneOverwrite": f"{pct(diag[('slow', 'mqar_train_len', 1)]['overwrite_share'][0]):.0f}",
    "DecayOverwriteLo": f"{pct(min(min(diag[('decay', s, l)]['overwrite_share']) for s in ('mqar_train_len', 'mqar_512') for l in (0, 1))):.0f}",
    "DecayOverwriteHi": f"{pct(max(max(diag[('decay', s, l)]['overwrite_share']) for s in ('mqar_train_len', 'mqar_512', 'passkey_gap4096') for l in (0, 1))):.0f}",
}
with open(os.path.join(OUT, "results_macros.tex"), "w") as f:
    f.write("% Auto-generated by scripts/make_figures.py from data/results.json -- do not edit by hand.\n")
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ---------------------------------------------------------------------------------------------
# Fig. 1: recall vs memory (passkey, 16K gap)
# ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(COL_W, 2.35))
for pol in POLICIES:
    c, m, lab = POL_STYLE[pol]
    pts = sorted((r["total_mb"], pct(r["acc"])) for r in pick(S["passkey"], policy=pol, read_block=RB, **pk16))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=m, color=c, lw=1.0, ms=3.5, label=lab)
tier_pts = [("all_hot", "FP16 GPU", "o"), ("hot4_warm8_int8_disk", "INT8 RAM+disk", "P"),
            ("hot4_warm8_int4_disk", "INT4 RAM+disk", "X")]
for name, lab, m in tier_pts:
    t = tiers[(name, True)]
    ax.scatter([t["total_mb"]], [pct(t["acc"])], marker=m, s=26, facecolor="white", edgecolor=OI["green"],
               linewidth=1.0, zorder=5, label=f"Drift, {lab}")
ax.axhline(pct(v16["acc"]), color=OI["black"], ls="--", lw=0.8, label="Vanilla GDN (no paging)")
ax.axvline(kv16, color=OI["black"], ls=":", lw=0.8)
ax.text(kv16 * 0.93, 50.5, f"Transformer KV cache\nsame dims, {kv16:.1f} MB\n(analytical size;\nrecall not measured)",
        ha="right", va="bottom", fontsize=6)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
ax.set_xlim(0.15, 30)
ax.set_ylim(45, 80)
ax.set_xlabel("Anchor memory, all tiers + router keys (MB, log scale)")
ax.set_ylabel("Passkey recall at 16K gap (%)")
ax.grid(alpha=0.25, lw=0.4)
ax.legend(loc="upper left", bbox_to_anchor=(0.30, 1.0), ncol=2, frameon=False, handlelength=1.6,
          columnspacing=0.8)
save(fig, "fig1_pareto")

# ---------------------------------------------------------------------------------------------
# Fig. 2: how each layer forgets (overwrite vs decay share of removed state energy)
# ---------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 1.9), sharey=True)
settings = [("mqar_train_len", "MQAR (64 pairs)"), ("passkey_gap4096", "Passkey (4K gap)")]
for ax, (model, title) in zip(axes, (("slow", "(a) Learned decay (default init)"),
                                     ("decay", r"(b) Forced decay ($\alpha_t \leq 0.99$)"))):
    labels, ovw, alpha, xs = [], [], [], []
    x = 0
    for si, (setting, slab) in enumerate(settings):
        for layer in (0, 1):
            r = diag[(model, setting, layer)]
            for h, (o, a) in enumerate(zip(r["overwrite_share"], r["mean_alpha"])):
                xs.append(x)
                ovw.append(pct(o))
                alpha.append(a)
                labels.append(f"L{layer}H{h}")
                x += 1
        x += 0.8
    ax.bar(xs, ovw, width=0.8, color=OI["blue"], label="Delta-rule overwrite")
    ax.bar(xs, [100 - o for o in ovw], bottom=ovw, width=0.8, color=OI["orange"], label="Decay")
    for xi, a in zip(xs, alpha):
        ax.text(xi, 101.5, f"{a:.3f}" if a < 0.9995 else "1.0", ha="center", va="bottom", fontsize=5.2, rotation=90)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=6)
    for si, (_, slab) in enumerate(settings):
        mid = (xs[4 * si] + xs[4 * si + 3]) / 2
        ax.text(mid, -24, slab, ha="center", va="top", fontsize=7)
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title(title, pad=2)
axes[0].set_ylabel("Share of removed state energy (%)")
handles, labs = axes[0].get_legend_handles_labels()
fig.legend(handles, labs, loc="lower left", bbox_to_anchor=(0.06, 0.97), ncol=2, frameon=False, fontsize=6.5)
fig.text(0.98, 0.99, r"numbers above bars: mean forget gate $\alpha_t$", ha="right", va="bottom", fontsize=6)
fig.subplots_adjust(wspace=0.06, bottom=0.27)
save(fig, "fig2_forgetting")

# ---------------------------------------------------------------------------------------------
# Fig. 3: throughput and recall across storage tiers
# ---------------------------------------------------------------------------------------------
order = [("all_hot", "FP16\nGPU only"), ("hot8_warm_int8", "8 hot\nINT8 RAM"),
         ("hot4_warm8_int8_disk", "4 hot, 8 warm\nINT8 + disk"), ("hot4_warm8_int4_disk", "4 hot, 8 warm\nINT4 + disk"),
         ("hot1_warm1_int8_disk", "1 hot, 1 warm\nINT8 + disk")]
fig, ax = plt.subplots(figsize=(COL_W, 2.2))
w = 0.38
for i, (name, lab) in enumerate(order):
    for j, (batched, col, plab) in enumerate(((True, OI["blue"], "Batched (fetch once per layer)"),
                                              (False, OI["orange"], "Per-block (LRU refetch)"))):
        t = tiers[(name, batched)]
        x = i + (j - 0.5) * w
        ax.bar(x, t["tok_per_s"] / 1e3, width=w, color=col, label=plab if i == 0 else None)
        ax.text(x, t["tok_per_s"] / 1e3 * 1.08, f"{pct(t['acc']):.1f}", ha="center", va="bottom", fontsize=5.5,
                rotation=90)
ax.axhline(van_tps / 1e3, color=OI["black"], ls="--", lw=0.8, label=f"Unpaged GDN, T=8192 ({van_tps / 1e3:.0f}K)")
ax.set_yscale("log")
ax.set_ylim(3, 6000)
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
ax.set_xticks(range(len(order)))
ax.set_xticklabels([o[1] for o in order], fontsize=5.6)
ax.set_ylabel("Throughput (K tokens/s, log)")
ax.grid(axis="y", alpha=0.25, lw=0.4)
ax.legend(loc="upper right", frameon=False, fontsize=6)
ax.text(0.01, 0.985, "numbers above bars:\npasskey recall (%)", transform=ax.transAxes, fontsize=5.6, va="top")
save(fig, "fig3_tiers")

# ---------------------------------------------------------------------------------------------
# Tables (LaTeX for the paper, Markdown for slides / the summary)
# ---------------------------------------------------------------------------------------------
def write(name, tex, md):
    open(os.path.join(TAB, f"{name}.tex"), "w").write(tex)
    open(os.path.join(TAB, f"{name}.md"), "w").write(md)


# Table I: main result
mq_v = vanilla(S["mqar"], num_pairs=128)
mq_d = one(S["mqar"], policy="drift", budget=BUDGET, read_block=RB, num_pairs=128)
t_hot, t8, t4 = tiers[("all_hot", True)], tiers[("hot4_warm8_int8_disk", True)], tiers[("hot4_warm8_int4_disk", True)]
rows1 = [
    ("Vanilla GDN (no paging)", "--", f"{pct(v16['acc']):.1f}", f"{pct(mq_v['acc']):.1f}", f"{v16['state_mb']:.2f}$^a$",
     f"{van_tps / 1e3:.0f}K$^b$"),
    ("vSSM-Pager, L2 drift", "FP16 GPU", f"{pct(t_hot['acc']):.1f}", f"{pct(mq_d['acc']):.1f}", f"{t_hot['total_mb']:.2f}",
     f"{t_hot['tok_per_s'] / 1e3:.0f}K"),
    ("vSSM-Pager, L2 drift", "INT8 RAM+disk", f"{pct(t8['acc']):.1f}", "--", f"{t8['total_mb']:.2f}",
     f"{t8['tok_per_s'] / 1e3:.0f}K"),
    ("vSSM-Pager, L2 drift", "INT4 RAM+disk", f"{pct(t4['acc']):.1f}", "--", f"{t4['total_mb']:.2f}",
     f"{t4['tok_per_s'] / 1e3:.0f}K"),
    ("Transformer KV cache$^c$", "FP16 GPU", "n/m", "n/m", f"{kv16:.2f}", "n/m"),
]
tex = [r"\begin{table}[t]", r"\centering",
       r"\caption{Headline result on the 16K-gap passkey task (sequence length " + f"{d16['seq_len']:,}" +
       r" tokens, 48 key--value pairs, 16 queries per sequence) and on MQAR at twice the training length "
       r"(128 pairs). Paged rows use 16 anchors per layer and read block $R=128$.}",
       r"\label{tab:main}", r"\setlength{\tabcolsep}{3pt}", r"\footnotesize",
       r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
       r"Configuration & Storage & \makecell{Passkey\\16K (\%)} & \makecell{MQAR\\128 (\%)} & \makecell{Memory\\(MB)} & Tok/s \\",
       r"\midrule"]
tex += [" & ".join(r) + r" \\" for r in rows1]
tex += [r"\bottomrule", r"\end{tabular}}", r"\vspace{2pt}",
        r"\begin{flushleft}\scriptsize $^a$One recurrent state (all layers). $^b$Unpaged forward at $T=8192$; the "
        r"paged rows are measured on the passkey workload itself (batch 1). $^c$Analytical KV-cache size for an attention "
        r"model with the same layer and head dimensions; no attention model was trained (n/m: not measured). "
        r"MQAR was not repeated under the offload tiers (--).\end{flushleft}", r"\end{table}"]
md = ["| Configuration | Storage | Passkey 16K (%) | MQAR 128 (%) | Memory (MB) | Tok/s |", "|---|---|---|---|---|---|"]
md += ["| " + " | ".join(c.replace("$^a$", " (a)").replace("$^b$", " (b)").replace("$^c$", " (c)") for c in r) + " |"
       for r in rows1]
md += ["", "(a) one recurrent state; (b) unpaged forward at T=8192; (c) analytical KV-cache size, same layer/head dims, "
       "no attention model trained. n/m = not measured; -- = not run under offload tiers."]
write("table1_main", "\n".join(tex) + "\n", "\n".join(md) + "\n")

# Table II: snapshot policy grid (budget 16 anchors per layer, R = 128)
cols = [("slow", "mqar", dict(num_pairs=128), "MQ-128"), ("slow", "mqar", dict(num_pairs=512), "MQ-512"),
        ("slow", "passkey", dict(gap_len=4096), "PK-4K"), ("slow", "passkey", dict(gap_len=16384), "PK-16K"),
        ("decay", "mqar", dict(num_pairs=128), "MQ-128"), ("decay", "passkey", dict(gap_len=1024), "PK-1K"),
        ("decay", "passkey", dict(gap_len=4096), "PK-4K")]
grid = {}
for ci, (model, task, kw, _) in enumerate(cols):
    rows = (S if model == "slow" else D)[task]
    grid[("none", ci)] = pct(vanilla(rows, **kw)["acc"])
    for pol in POLICIES:
        grid[(pol, ci)] = pct(one(rows, policy=pol, budget=BUDGET, read_block=RB, **kw)["acc"])
best = {ci: max(grid[(p, ci)] for p in POLICIES) for ci in range(len(cols))}
names = {"none": "Vanilla (no paging)", **{p: POL_STYLE[p][2] for p in POLICIES}}
tex = [r"\begin{table}[t]", r"\centering",
       r"\caption{Snapshot policies at an equal budget of 16 anchors per layer ($R=128$). Recall in \%. "
       r"MQ-$n$: MQAR with $n$ pairs (training length 64); PK-$g$: passkey with a $g$-token filler gap. "
       r"Best paged policy per column in bold.}", r"\label{tab:policies}", r"\setlength{\tabcolsep}{2.6pt}",
       r"\footnotesize", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{@{}lrrrr|rrr@{}}", r"\toprule",
       r" & \multicolumn{4}{c|}{Learned decay (default init)} & \multicolumn{3}{c}{Forced decay ($\alpha_t\leq 0.99$)} \\",
       "Policy & " + " & ".join(c[3] for c in cols) + r" \\", r"\midrule"]
for pol in ["none"] + POLICIES:
    cells = []
    for ci in range(len(cols)):
        v = grid[(pol, ci)]
        s = f"{v:.1f}"
        cells.append(rf"\textbf{{{s}}}" if pol != "none" and abs(v - best[ci]) < 1e-9 else s)
    tex.append(names[pol] + " & " + " & ".join(cells) + r" \\")
    if pol == "none":
        tex.append(r"\midrule")
tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
md = ["| Policy | " + " | ".join(("slow " if c[0] == "slow" else "decay ") + c[3] for c in cols) + " |",
      "|---" * (len(cols) + 1) + "|"]
for pol in ["none"] + POLICIES:
    md.append(f"| {names[pol]} | " + " | ".join(f"{grid[(pol, ci)]:.1f}" for ci in range(len(cols))) + " |")
write("table2_policies", "\n".join(tex) + "\n", "\n".join(md) + "\n")

# Table III: tiers
tex = [r"\begin{table}[t]", r"\centering",
       r"\caption{Storage tiers under a shrinking GPU budget. Same workload as Table~\ref{tab:main} (L2 drift, 16 anchors "
       r"per layer, about 30 anchors per sequence). Hits are per sequence; MB moved are host-to-GPU and disk reads.}",
       r"\label{tab:tiers}", r"\setlength{\tabcolsep}{2.4pt}", r"\footnotesize",
       r"\begin{tabular}{@{}llrrcrr@{}}", r"\toprule",
       r"Tier config & Path & \makecell{Recall\\(\%)} & \makecell{Tok/s\\(K)} & \makecell{Hits\\hot/warm/cold} & "
       r"\makecell{H2D\\MB} & \makecell{Disk\\MB} \\", r"\midrule"]
md = ["| Tier config | Path | Recall (%) | Tok/s (K) | Hits hot/warm/cold | H2D MB | Disk MB |", "|---|---|---|---|---|---|---|"]
pretty = {"all_hot": "FP16, all GPU", "hot8_warm_int8": "8 hot / INT8 RAM", "hot4_warm8_int8_disk": "4/8, INT8 + disk",
          "hot4_warm8_int4_disk": "4/8, INT4 + disk", "hot1_warm1_int8_disk": "1/1, INT8 + disk"}
for name, _ in order:
    for batched in (True, False):
        t = tiers[(name, batched)]
        cells = [pretty[name] if batched else "", "batched" if batched else "per-block", f"{pct(t['acc']):.1f}",
                 f"{t['tok_per_s'] / 1e3:.1f}",
                 f"{t.get('hot_hits', 0):.0f}/{t.get('warm_hits', 0):.0f}/{t.get('cold_hits', 0):.0f}",
                 f"{t.get('h2d_bytes', 0) / 2**20:.2f}", f"{t.get('disk_read_bytes', 0) / 2**20:.2f}"]
        tex.append(" & ".join(cells) + r" \\")
        md.append("| " + " | ".join([pretty[name]] + cells[1:]) + " |")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("table3_tiers", "\n".join(tex) + "\n", "\n".join(md) + "\n")

print("wrote figures to", FIG, "tables to", TAB, "and", os.path.join(OUT, "results_macros.tex"))
for k, v in macros.items():
    print(f"  {k} = {v}")
