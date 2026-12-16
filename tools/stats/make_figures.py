"""Paper figures. Numbers typed below are copied from paper/main.tex (table named beside each block); the Round 25
panels are computed from results/raw/round25. Usage: python tools/stats/make_figures.py  -> paper/figures/*.pdf, *.png"""
import glob, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

LINK, KEY, OPRM, GREY = "#257de0", "#f47230", "#00b894", "#b4b4b4"     # colour follows the method in every figure
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42,
                     "text.color": INK, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "axes.edgecolor": "#c8c8c8",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def save(fig, name):
    fig.savefig(f"paper/figures/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"paper/figures/{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def wilson(p, n, z=1.96):
    c, d = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - d, c + d


# ---- 1. the two ways of reading
fig, ax = plt.subplots(figsize=(6.6, 2.7))
ax.set(xlim=(0, 100), ylim=(0, 40)); ax.axis("off")


def box(x, y, w, h, t, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=c, lw=1.4))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)


def arrow(x0, x1, y):
    ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="-|>", color=SUB, lw=1.1))


for y0, c, name, hot in ((24, OPRM, "OPRM: read every chunk", range(16)), (4, KEY, "Re-reading: search, then read a few sentences", (2, 7, 12))):
    ax.text(0, y0 + 11.5, name, fontsize=9, fontweight="bold")
    for i in range(16):
        ax.add_patch(Rectangle((i * 1.9, y0), 1.5, 8, fc=c if i in hot else "#ececec", ec="none"))
    ax.text(15, y0 - 2.8, "128K-token book", ha="center", fontsize=7.5, color=SUB)
    arrow(31.5, 36, y0 + 4)
box(37, 23.5, 27, 9, "one fresh read per chunk\n(about 130 reads at 1K)", OPRM); arrow(65, 69, 28)
box(70, 23.5, 29, 9, "keep the answer with the\nlowest entropy", OPRM)
box(37, 3.5, 27, 9, "chosen sentences,\nin book order", KEY); arrow(65, 69, 8)
box(70, 3.5, 29, 9, "one fresh read\n($\\leq$ 800 tokens), answer", KEY)
save(fig, "fig_idea")

# ---- 2. BABILong accuracy per task (tab:main, tab:sent rows 1-2, tab:sentother); same questions per task
tasks = ["qa1\none fact", "qa2\ntwo facts", "qa3\nthree facts", "qa4\ntwo args", "qa5\nrelations"]
n = [50, 100, 100, 50, 100]
S = [("NoteBank R4", GREY, [.24, .04, .02, .02, .11]), ("OPRM 8K", OPRM, [.46, .05, .14, .24, .30]),
     ("Sentences, keyword (sb_m16)", KEY, [.94, .19, .14, .64, .82]), ("Sentences, name links (sg16)", LINK, [.80, .50, .47, .66, .88])]
fig, ax = plt.subplots(figsize=(6.6, 2.9))
for k, (lab, c, v) in enumerate(S):
    x = np.arange(5) + (k - 1.5) * 0.205
    ax.bar(x, v, 0.185, color=c, label=lab)
    e = np.array([wilson(p, m) for p, m in zip(v, n)])
    ax.errorbar(x, v, yerr=[np.maximum(0, np.array(v) - e[:, 0]), e[:, 1] - np.array(v)], fmt="none", ecolor="#555555", elinewidth=0.8)
    for xi, p, hi in zip(x, v, e[:, 1]):
        ax.text(xi, hi + 0.015, f"{p:.2f}", ha="center", fontsize=6.5)
ax.set_xticks(range(5), tasks); ax.set_ylim(0, 1.08); ax.set_ylabel("accuracy"); ax.tick_params(length=0)
ax.yaxis.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=7.5, columnspacing=1.2, handlelength=1)
save(fig, "fig_tasks")

# ---- 3. every pre-registered paired contrast of the sentence rule (Rounds 17e, 20, 22, 23)
G = [("Name links vs keyword search, equal tokens", KEY,
      [("qa1", 2, 9, 50), ("qa2 (held-out)", 48, 10, 100), ("qa3 (held-out)", 36, 4, 100), ("qa4", 5, 4, 50), ("qa5", 10, 4, 100),
       ("MuSiQue", 4, 31, 330)]),
     ("Name links vs OPRM", OPRM,
      [("qa1", 12, 0, 25), ("qa2", 7, 0, 16), ("qa3", 14, 5, 50), ("qa4", 12, 5, 50), ("qa5", 22, 3, 50),
       ("BABILong pooled", 67, 13, 191), ("MuSiQue (OPRM 8K)", 2, 0, 100)])]
fig, ax = plt.subplots(figsize=(6.6, 4.0))
y, ticks = 0, []
for title, c, R in G:
    ax.text(-0.335, y, title, fontsize=8.5, fontweight="bold", va="center", bbox=dict(fc="white", ec="none", pad=1.5)); y += 1
    for lab, w, l, m in R:
        d = (w - l) / m; h = 1.96 * math.sqrt(w + l - (w - l) ** 2 / m) / m
        sig = min(1, 2 * sum(math.comb(w + l, k) for k in range(min(w, l) + 1)) / 2 ** (w + l)) < 0.05   # exact McNemar
        ax.plot([d - h, d + h], [y, y], color=INK if sig else "#9a9a9a", lw=1.6, solid_capstyle="round")
        ax.plot(d, y, "D" if "pooled" in lab else "o", ms=6, mfc="white" if not sig else (LINK if d > 0 else c), mec=INK if sig else "#9a9a9a", mew=1)
        ax.text(0.80, y, f"+{w}/−{l}", fontsize=7.5, va="center", ha="right", color=SUB); ax.text(0.89, y, f"n={m}", fontsize=7.5, va="center", ha="right", color=SUB)
        ticks.append((y, lab)); y += 1
    y += 0.5
ax.axvline(0, color="#8c8c8c", lw=1); ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks]); ax.set_ylim(y - 0.3, -0.7); ax.set_xlim(-0.34, 0.9)
ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6]); ax.set_xlabel("accuracy difference, with 95% interval   (right of 0: name links better)")
ax.xaxis.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
save(fig, "fig_forest")


# ---- 4. OPRM as published: LongBench MuSiQue (Round 25 A2) and 128K dev questions (A3)
def load(pat, ev):
    R = {}
    for f in glob.glob(f"results/raw/round25/{pat}/screen/pager_rwkv7_out/pager_rwkv7.jsonl"):
        for ln in open(f, encoding="utf-8"):
            r = json.loads(ln)
            if r.get("event") == ev:
                R[r["sample"]] = r
    return list(R.values())


def ci(R, a):
    x = np.array([100 * r[a] for r in R]); g = np.random.default_rng(25)
    b = x[g.integers(0, len(x), (10000, len(x)))].mean(1)
    return x.mean(), np.quantile(b, .025), np.quantile(b, .975)


A2, A3 = load("lbm*", "lbmus_row"), load("ofd*", "ofdev_row")
assert len(A2) == 200 and len(A3) == 40
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
OP = [("oprm_f1k", "OPRM\n1K", OPRM), ("oprm_f2k", "OPRM\n2K", OPRM), ("oprm_f3k", "OPRM\n3K", OPRM)]
for ax, R, arms, t in ((axs[0], A2, [("vanilla", "plain\nread", GREY)] + OP, "LongBench MuSiQue, about 16K tokens (n=200)"),
                       (axs[1], A3, OP + [("sb_fill", "keyword\nsentences", KEY), ("gold", "gold\nparagraphs", GREY)], "128K, development questions (n=40)")):
    for i, (a, lab, c) in enumerate(arms):
        m, lo, hi = ci(R, a); print(t[:12], a, round(m, 2), round(lo, 1), round(hi, 1))
        ax.bar(i, m, 0.6, color=c); ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor="#555555", elinewidth=0.9)
        ax.text(i, hi + 1, f"{m:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(arms)), [x[1] for x in arms], fontsize=7.5); ax.set_title(t, fontsize=8.5, loc="left"); ax.tick_params(length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True)
axs[0].set_ylabel("token F1 (×100)"); fig.tight_layout()
save(fig, "fig_oprm")
