"""Evaluation suite sized for a free Colab T4.

  MQAR      multi-query associative recall (Zoology-style), trained small models;
            evaluated far past the training length to stress the fixed state
  passkey   synthetic: a few key/value pairs, a long filler gap, then queries
  WikiText-2 perplexity of a small LM, with and without the pager
  profiler  peak VRAM, tokens/s and bytes moved per tier
  Pareto    recall vs memory (MB) per policy, from the JSONL log
"""
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from logger import read_jsonl
from vssm_pager_core import Pager, _autocast


# --------------------------------------------------------------------------
# Timing / memory helpers
# --------------------------------------------------------------------------
def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def _now(device):
    _sync(device)
    return time.perf_counter()


def _reset_peak(device):
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def _peak_mb(device):
    if torch.device(device).type == "cuda":
        return torch.cuda.max_memory_allocated() / 2 ** 20
    return None


def _mean_reports(reports):
    """Average numeric fields of per-sequence pager reports."""
    if not reports:
        return {}
    out = {}
    keys = dict.fromkeys(k for r in reports for k in r)  # store counters only appear once they fire
    for key in keys:
        vals = [r.get(key, 0) for r in reports]
        if all(isinstance(v, (int, float)) for v in vals):
            out[key] = float(np.mean(vals))
        elif all(isinstance(v, list) for v in vals):
            out[key] = np.mean(np.array(vals, dtype=float), axis=0).tolist()
    return out


def kv_cache_mb(model, seq_len, bytes_per=2):
    """Size of a full-attention KV cache with the same layers/heads (reference line)."""
    c = model.cfg
    return seq_len * c.n_layers * c.n_heads * 2 * c.head_dim * bytes_per / 2 ** 20


def state_mb(model, bytes_per=2):
    """Size of one full recurrent state (= one anchor payload in FP16)."""
    c = model.cfg
    return c.n_layers * c.n_heads * c.head_dim * c.head_dim * bytes_per / 2 ** 20


# --------------------------------------------------------------------------
# MQAR / passkey data
# --------------------------------------------------------------------------
@dataclass
class MQARTask:
    key_vocab: int = 4096
    val_vocab: int = 4096
    filler_vocab: int = 64

    @property
    def vocab_size(self):
        return self.key_vocab + self.val_vocab + self.filler_vocab


def mqar_batch(task, B, num_pairs, num_queries, gap=0, gen=None, device="cpu"):
    """[k1 v1 ... kN vN] [filler x gap] [q1 a1 ... qM aM].

    Keys are distinct within a sequence; queries are distinct context keys. The
    loss/accuracy mask selects inputs that are query keys (target = value).
    Also returns, per query, the distance in tokens back to its context pair.
    """
    if num_pairs > task.key_vocab or num_queries > num_pairs:
        raise ValueError("need num_queries <= num_pairs <= key_vocab")
    keys = torch.stack([torch.randperm(task.key_vocab, generator=gen)[:num_pairs] for _ in range(B)])
    vals = torch.randint(task.val_vocab, (B, num_pairs), generator=gen) + task.key_vocab
    ctx = torch.stack((keys, vals), dim=2).view(B, 2 * num_pairs)
    filler = torch.randint(task.filler_vocab, (B, gap), generator=gen) + task.key_vocab + task.val_vocab
    qi = torch.stack([torch.randperm(num_pairs, generator=gen)[:num_queries] for _ in range(B)])
    qsec = torch.stack((keys.gather(1, qi), vals.gather(1, qi)), dim=2).view(B, 2 * num_queries)
    seq = torch.cat((ctx, filler, qsec), 1)
    x, y = seq[:, :-1], seq[:, 1:]
    qpos = 2 * num_pairs + gap + 2 * torch.arange(num_queries)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, qpos] = True
    dist = qpos.unsqueeze(0) - 2 * qi
    return x.to(device), y.to(device), mask.to(device), dist


def mqar_train_batch_fn(task, B, min_pairs, max_pairs, max_gap, queries, device, seed=0):
    """Batch sampler for training: random #pairs and filler gap per batch."""
    def fn(step):
        g = torch.Generator().manual_seed(seed * 1_000_003 + step)
        n = int(torch.randint(min_pairs, max_pairs + 1, (1,), generator=g))
        gap = int(torch.randint(0, max_gap + 1, (1,), generator=g))
        x, y, m, _ = mqar_batch(task, B, n, min(queries, n), gap, g, device)
        return x, y, m
    return fn


# --------------------------------------------------------------------------
# MQAR / passkey evaluation
# --------------------------------------------------------------------------
@torch.no_grad()
def eval_mqar(model, task, num_pairs, num_queries, gap=0, n_seqs=16, pager_cfg=None, levels=None,
              seed=1234, device="cuda", batch_size=8):
    """Recall accuracy (overall and by query distance) plus speed / memory.

    Every policy sees the identical sequences (fixed CPU generator seed).
    """
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    data = [mqar_batch(task, 1, num_pairs, num_queries, gap, gen, "cpu") for _ in range(n_seqs)]
    use_pager = pager_cfg is not None and pager_cfg.policy != "none"
    hits_all, dist_all, reports = [], [], []
    _reset_peak(device)
    t0 = _now(device)
    if not use_pager:
        for i in range(0, n_seqs, batch_size):
            chunk = data[i:i + batch_size]
            x = torch.cat([d[0] for d in chunk]).to(device)
            y = torch.cat([d[1] for d in chunk]).to(device)
            m = torch.cat([d[2] for d in chunk]).to(device)
            with _autocast(device):
                logits = model(x)
            hits_all.append((logits.argmax(-1) == y)[m].view(len(chunk), -1).cpu())
            dist_all.extend(d[3] for d in chunk)
    else:
        pager = Pager(pager_cfg, len(model.blocks), device, levels)
        try:
            for x, y, m, d in data:
                pager.reset()
                x, y, m = x.to(device), y.to(device), m.to(device)
                with _autocast(device):
                    logits = model(x, pager)
                hits_all.append((logits.argmax(-1) == y)[m].view(1, -1).cpu())
                dist_all.append(d)
                reports.append(pager.report())
        finally:
            pager.close()
    elapsed = _now(device) - t0
    hits = torch.cat(hits_all).float()
    dist = torch.cat(dist_all).float()
    seq_len = data[0][0].shape[1]
    by_dist = {}
    bucket = torch.floor(torch.log2(dist.clamp_min(1)))
    for b in sorted(set(bucket.view(-1).tolist())):
        sel = bucket == b
        by_dist[f"{int(2 ** b)}-{int(2 ** (b + 1)) - 1}"] = float(hits[sel].mean())
    res = {"acc": float(hits.mean()), "acc_by_dist": by_dist, "seq_len": seq_len,
           "tok_per_s": n_seqs * seq_len / elapsed, "peak_vram_mb": _peak_mb(device),
           "kv_equiv_mb": kv_cache_mb(model, seq_len), "state_mb": state_mb(model)}
    res.update(_mean_reports(reports))
    if not use_pager:
        res["total_mb"] = 0.0
    return res


# --------------------------------------------------------------------------
# WikiText-2 perplexity
# --------------------------------------------------------------------------
def load_wikitext2(cache_dir, tokenizer="gpt2"):
    """Token ids for train/validation, cached (on Drive) after the first call."""
    path = os.path.join(cache_dir, f"wikitext2_{tokenizer}.pt")
    if os.path.exists(path):
        return torch.load(path)
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")  # bare "wikitext" is rejected by newer hub clients
    out = {"vocab_size": len(tok)}
    for split in ("train", "validation"):
        text = "\n\n".join(ds[split]["text"])
        ids = tok(text, return_attention_mask=False, verbose=False)["input_ids"]
        out[split] = torch.tensor(ids, dtype=torch.int32)
    tmp = path + ".tmp"
    torch.save(out, tmp)
    os.replace(tmp, path)
    return out


def lm_train_batch_fn(ids, B, seq_len, device, seed=0):
    ids = ids.long()

    def fn(step):
        g = torch.Generator().manual_seed(seed * 1_000_003 + step)
        starts = torch.randint(0, len(ids) - seq_len - 1, (B,), generator=g)
        chunk = torch.stack([ids[s:s + seq_len + 1] for s in starts.tolist()])
        x, y = chunk[:, :-1].to(device), chunk[:, 1:].to(device)
        return x, y, torch.ones_like(x, dtype=torch.bool)
    return fn


@torch.no_grad()
def eval_ppl(model, ids, ctx_len, n_windows, pager_cfg=None, levels=None, device="cuda",
             batch_size=4, n_bins=8):
    """Perplexity over non-overlapping windows, plus perplexity by position bin."""
    model.eval()
    ids = ids.long()
    n_avail = len(ids) // (ctx_len + 1)
    wins = ids[: n_avail * (ctx_len + 1)].view(-1, ctx_len + 1)[:n_windows]
    use_pager = pager_cfg is not None and pager_cfg.policy != "none"
    nll_sum = torch.zeros(ctx_len)
    reports = []
    _reset_peak(device)
    t0 = _now(device)
    if not use_pager:
        for i in range(0, len(wins), batch_size):
            w = wins[i:i + batch_size].to(device)
            with _autocast(device):
                logits = model(w[:, :-1])
            nll = F.cross_entropy(logits.float().transpose(1, 2), w[:, 1:], reduction="none")
            nll_sum += nll.sum(0).cpu()
    else:
        pager = Pager(pager_cfg, len(model.blocks), device, levels)
        try:
            for w in wins:
                pager.reset()
                w = w.unsqueeze(0).to(device)
                with _autocast(device):
                    logits = model(w[:, :-1], pager)
                nll = F.cross_entropy(logits.float().transpose(1, 2), w[:, 1:], reduction="none")
                nll_sum += nll.sum(0).cpu()
                reports.append(pager.report())
        finally:
            pager.close()
    elapsed = _now(device) - t0
    nll_pos = nll_sum / len(wins)
    bins = torch.tensor_split(nll_pos, n_bins)
    res = {"ppl": math.exp(float(nll_pos.mean())), "ctx_len": ctx_len, "n_windows": len(wins),
           "ppl_by_position": [math.exp(float(b.mean())) for b in bins],
           "tok_per_s": len(wins) * ctx_len / elapsed, "peak_vram_mb": _peak_mb(device)}
    res.update(_mean_reports(reports))
    return res


# --------------------------------------------------------------------------
# System profiler
# --------------------------------------------------------------------------
@torch.no_grad()
def profile_system(model, seq_len, pager_cfg=None, levels=None, device="cuda", reps=2, seed=0):
    """Peak VRAM and tokens/s on random tokens, with or without the pager."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(model.cfg.vocab_size, (1, seq_len), generator=g).to(device)
    use_pager = pager_cfg is not None and pager_cfg.policy != "none"
    pager = Pager(pager_cfg, len(model.blocks), device, levels) if use_pager else None
    times, reports = [], []
    try:
        _reset_peak(device)
        for _ in range(reps):
            if pager is not None:
                pager.reset()
            t0 = _now(device)
            with _autocast(device):
                model(x, pager)
            times.append(_now(device) - t0)
            if pager is not None:
                reports.append(pager.report())
    finally:
        if pager is not None:
            pager.close()
    res = {"seq_len": seq_len, "tok_per_s": seq_len / min(times), "peak_vram_mb": _peak_mb(device)}
    res.update(_mean_reports(reports))
    return res


# --------------------------------------------------------------------------
# Pareto plot
# --------------------------------------------------------------------------
def plot_pareto(log_path, out_png, event="mqar_eval", panel_key="num_pairs"):
    """Recall vs anchor memory (MB) per policy; one panel per value of `panel_key`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    recs = [r for r in read_jsonl(log_path) if r.get("event") == event]
    if not recs:
        print(f"[plot] no '{event}' records in {log_path}")
        return None
    recs = [r for r in recs if panel_key in r]
    panels = sorted({r[panel_key] for r in recs})
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), squeeze=False)
    for ax, pv in zip(axes[0], panels):
        rows = [r for r in recs if r[panel_key] == pv]
        series = defaultdict(dict)
        for r in rows:  # keyed by budget: later records win, so a re-run replaces an older point
            series[(r["policy"], r.get("read_block"))][r.get("budget")] = (r.get("total_mb") or 0.0, r["acc"])
        blocks = sorted({rb for (_, rb) in series if rb is not None})
        styles = {rb: s for rb, s in zip(blocks, ("o-", "s--", "^:", "d-."))}
        colors, vanilla_drawn = {}, False
        for (pol, rb), by_budget in sorted(series.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
            pts = sorted(by_budget.values())
            if pol == "none":  # vanilla does not depend on the block size: draw it once
                if not vanilla_drawn:
                    ax.axhline(pts[0][1], ls="--", c="gray", label="vanilla GDN")
                    vanilla_drawn = True
                continue
            if pol not in colors:
                colors[pol] = f"C{len(colors)}"
            ax.plot([p[0] for p in pts], [p[1] for p in pts], styles.get(rb, "o-"), c=colors[pol],
                    label=f"{pol} (R={rb})" if rb else pol)
        kv = rows[0].get("kv_equiv_mb")
        if kv:
            ax.axvline(kv, ls=":", c="k", label=f"full KV cache ({kv:.1f} MB)")
        ax.set_title(f"{event}: {panel_key}={pv} (T={rows[0]['seq_len']})")
        ax.set_xlabel("anchor memory, all tiers + keys (MB)")
        ax.set_ylabel("recall accuracy")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


# --------------------------------------------------------------------------
# Read-block comparison summary
# --------------------------------------------------------------------------
def summarize(log_path, out_md):
    """Markdown tables comparing read-block sizes on every logged benchmark.

    Each cell is the latest record for that setting, so re-runs replace older values.
    The MQAR/passkey tables end with a head-to-head count: for each (setting, policy,
    budget) present at two block sizes, which one recalled more.
    """
    recs = list(read_jsonl(log_path))
    blocks = sorted({r["read_block"] for r in recs if r.get("read_block") is not None})
    lines = [f"# vSSM-Pager summary (read blocks: {', '.join(f'R={b}' for b in blocks) or 'n/a'})", ""]

    def latest(event, keyfn):
        out = {}
        for r in recs:
            if r.get("event") == event:
                out[keyfn(r)] = r
        return out

    for event, setting in (("mqar_eval", "num_pairs"), ("passkey_eval", "gap_len")):
        rows = latest(event, lambda r: (r.get(setting), r["policy"], r.get("budget"), r.get("read_block")))
        if not rows:
            continue
        lines += [f"## {event} (recall; memory MB in brackets)", "",
                  f"| {setting} | policy | budget | " + " | ".join(f"R={b}" for b in blocks) + " |",
                  "|---" * (3 + len(blocks)) + "|"]
        settings = sorted({(k[0], k[1], k[2]) for k in rows}, key=lambda s: (s[0], s[1] != "none", s[1], s[2]))
        wins = defaultdict(int)
        for s in settings:
            cells = []
            accs = {}
            for b in blocks:
                r = rows.get((*s, b))
                if r is None:
                    cells.append("-")
                    continue
                accs[b] = r["acc"]
                cells.append(f"{r['acc']:.3f}" + ("" if s[1] == "none" else f" [{r.get('total_mb', 0):.2f}]"))
            lines.append(f"| {s[0]} | {s[1]} | {s[2]} | " + " | ".join(cells) + " |")
            if s[1] != "none" and len(accs) == len(blocks) == 2:
                a, b = blocks
                wins[f"R={a}" if accs[a] > accs[b] else f"R={b}" if accs[b] > accs[a] else "tie"] += 1
        if wins:
            lines += ["", "Head-to-head (higher recall): " + ", ".join(f"{k}: {v}" for k, v in sorted(wins.items()))]
        lines.append("")

    rows = latest("ppl_eval", lambda r: (r.get("ctx_len"), r["policy"], r.get("gamma"), r.get("read_block")))
    if rows:
        lines += ["## WikiText-2 perplexity", "", "| ctx | policy | gamma | " + " | ".join(f"R={b}" for b in blocks)
                  + " |", "|---" * (3 + len(blocks)) + "|"]
        for s in sorted({k[:3] for k in rows}, key=lambda s: (s[0], s[1] != "none", s[1], s[2] or 0)):
            vals = [rows.get((*s, b)) for b in blocks]
            if s[1] == "none":  # vanilla has no block size (older logs) or is identical across sizes
                v = next((r for r in vals if r), None) or rows.get((*s, None))
                vals = [v] * len(blocks)
            lines.append(f"| {s[0]} | {s[1]} | {s[2]} | "
                         + " | ".join(f"{r['ppl']:.2f}" if r else "-" for r in vals) + " |")
        lines.append("")

    rows = latest("profile", lambda r: (r.get("seq_len"), r["policy"], r.get("path"), r.get("read_block")))
    if rows:
        lines += ["## Throughput (tokens/s) and peak VRAM (MB)", "",
                  "| T | policy | path | " + " | ".join(f"R={b}" for b in blocks) + " |",
                  "|---" * (3 + len(blocks)) + "|"]
        for s in sorted({k[:3] for k in rows}, key=lambda s: (s[0], s[1] != "none", s[1], s[2] or "")):
            vals = [rows.get((*s, b)) for b in blocks]
            lines.append(f"| {s[0]} | {s[1]} | {s[2]} | " + " | ".join(
                f"{r['tok_per_s']:,.0f} ({r['peak_vram_mb']:.0f})" if r and r.get("peak_vram_mb") is not None
                else (f"{r['tok_per_s']:,.0f}" if r else "-") for r in vals) + " |")
        lines.append("")

    rows = latest("diagnose", lambda r: (r.get("setting"), r.get("layer")))
    if rows:
        lines += ["## How each layer forgets (per head)", "",
                  "| setting | layer | overwrite share | mean a | decay half-life (tokens) | mean b |",
                  "|---|---|---|---|---|---|"]
        for (setting, layer), r in sorted(rows.items()):
            f = lambda xs, nd=3: ", ".join(f"{x:.{nd}g}" for x in xs)
            lines.append(f"| {setting} | {layer} | {f(r['overwrite_share'])} | {f(r['mean_alpha'], 4)} | "
                         f"{f(r['half_life_tokens'])} | {f(r['mean_beta'])} |")
        lines.append("")

    rows = latest("tier_eval", lambda r: (r.get("tier_config"), r.get("batched"), r.get("read_block")))
    if rows:
        lines += ["## Tier stress (same workload, shrinking GPU hot tier)", "",
                  "| config | path | R | recall | tok/s | hot/warm/cold hits | GPU<-CPU MB | disk read MB |",
                  "|---|---|---|---|---|---|---|---|"]
        for (name, batched, rb), r in rows.items():
            lines.append(f"| {name} | {'batched' if batched else 'per-block'} | {rb} | {r['acc']:.3f} | "
                         f"{r['tok_per_s']:,.0f} | {r.get('hot_hits', 0):.0f}/{r.get('warm_hits', 0):.0f}/"
                         f"{r.get('cold_hits', 0):.0f} | {r.get('h2d_bytes', 0) / 2 ** 20:.2f} | "
                         f"{r.get('disk_read_bytes', 0) / 2 ** 20:.2f} |")
        lines.append("")

    md = "\n".join(lines)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md)
    return md
