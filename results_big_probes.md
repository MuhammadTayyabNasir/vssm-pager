# Probes on Gated DeltaNet 1.3B: how it forgets, and the oracle-anchor upper bound

Run 2026-11-03 on a Colab T4 (torch 2.11, fla 0.6.0, transformers 5.22, FP16) with `big_probe.py`
(selftest passed: prompts identical to the baseline's, split prefill reproduces the full run to 1.8e-3,
gamma = 0 fusion is a no-op, the energy bookkeeping reproduces the kernel state to 4e-4).
Raw log: `MyDrive/vssm_pager_big/probe/probe_metrics.jsonl`; tables: `.../probe/probe_summary.md`.

## 1. How the pretrained model forgets

Same metric as the pilot: energy a step removes by decay, (1 - a^2)||S||^2, versus by delta-rule
overwrite, (2b - b^2)||a S k||^2; mean over 4 heads, on 2K tokens of PG19 and of the noise haystack.

| layer group | layers | overwrite share | decay half-life (tokens, by head) |
|---|---|---|---|
| local | 0, 1, 2, 5, 6, 12, 18 | 0.00-0.47 | 1-27 |
| mixed | 3, 4, 7, 9, 10, 11, 15, 19, 23 | 0.31-0.60 | up to 126-394 |
| overwrite-heavy | 8, 13, 14, 16, 17, 20, 21, 22 | 0.52-0.90 | up to 61-251 |

Unlike the pilot (84-97% overwrite in every layer), the pretrained 1.3B is **mixed**: decay dominates the
early layers and overwrite dominates about a third of the deeper ones. Per-layer table in `probe_summary.md`.

### What happens to the passkey itself

The needle's written content W = S_after - M S_before is pushed through the rest of the context with the
exact homogeneous map; log10 of the energy left at the query (best head of each layer):

| layers | 4K, depth 0.1 | 16K, depth 0.1 | main cause |
|---|---|---|---|
| local (0, 1, 2, 5, 6, 12, 18) | -17 to -2080 | -61 to -8420 | decay (overwrite share ~0) |
| middle (3, 4, 7, 8, 9, 13, 22, 23) | -0.6 to -3.1 | -2.1 to -9.2 | mostly decay (overwrite 0.03-0.17 at 16K) |
| long-memory (10, 11, 14, 15, 16, 17, 19-21) | -0.1 to -0.8 | -0.1 to -1.8 | mixed |

Even at 16K the needle is still physically present in the long-memory layers (layer 16 keeps ~80% of its
energy; its share of the state RMS stays ~0.26 at both lengths), yet the model answers 0% at depth 0.1.
What collapses between 4K and 16K is the middle layers' copy (10^-0.6..-3.1 -> 10^-2.1..-9.2), almost all by decay.

## 2. Oracle anchor (passkey, n = 40 per length, 8 per depth, same prompts for every condition)

Fusion y = S_t q + gamma * RMSmatch(S_anchor q) in all 24 layers, for the question and answer tokens.
"post" = the state right after the needle (the best a pager could ever retrieve); "pre" = the state right
before it (same position, no passkey: a control). (+b/-c) = prompts fixed / broken vs base; exact McNemar p.

| condition | 4K | 8K | 16K |
|---|---|---|---|
| base | 0.75 | 0.38 | 0.23 |
| post, gamma 0.25 | **1.00** (+10/-0, p=0.002) | **1.00** (+25/-0, p<0.001) | **0.97** (+30/-0, p<0.001) |
| post, gamma 0.5 | 1.00 (+10/-0) | 1.00 (+25/-0) | 0.95 (+29/-0) |
| post, gamma 0.5, fused from the needle on | 1.00 | 1.00 | 0.95 |
| post, gamma 1 | 0.55 | 0.55 | 0.53 |
| post, gamma 2 | 0.12 | 0.12 | 0.15 |
| post, replace (anchor only) | 0.00 | 0.00 | 0.00 |
| pre, gamma 0.25 (control) | 1.00 (+10/-0) | 0.82 (+18/-0) | 0.42 (+8/-0, p=0.008) |
| pre, gamma 0.5 (control) | 0.93 | 0.62 | 0.30 (p=0.38) |
| pre, gamma 1 (control) | 0.17 | 0.07 | 0.00 |

By depth at 16K (base / post gamma 0.5 / pre gamma 0.5): 0.1: 0.00/1.00/0.00, 0.3: 0.00/0.75/0.00,
0.5: 0.00/1.00/0.00, 0.7: 0.12/1.00/0.50, 0.9: 1.00/1.00/1.00.

## What this means

1. **Paging has a large ceiling on a real pretrained model.** With the right anchor, 16K passkey goes from
   0.23 to 0.97, and it never breaks a prompt the base model got right (0 of 40 at every length).
2. **Two effects, and the control separates them.** Fusing *any* earlier state at small gamma helps when
   the needle is still fairly recent (4K; depth 0.7 at 16K): the pre-needle control alone gets 4K to 1.00.
   For far needles it is pure retrieval: at 16K depths 0.1-0.5 the control stays at 0.00 and the real
   anchor reaches 0.75-1.00. Every later pager result must be reported next to a no-content anchor control,
   or part of the gain will be misattributed to retrieval.
3. **gamma must be small (0.25-0.5).** gamma >= 1 hurts, and replacing the readout destroys recall; the
   anchor has to be added to the current readout, not substituted.
4. **Fusing from the needle onwards is as good as fusing only at the question** (gamma 0.5: identical at all
   lengths), so a pager that does not know where the question is loses nothing here. Its perplexity cost
   still has to be measured.
5. **Trigger choice:** this model loses the needle mainly by decay in the layers whose copy collapses, so
   the forget-gate trigger, which lost in the pilot (overwrite-dominated), should be re-tested here rather
   than assumed to lose.

## 3. Layer-group ablation (anchor fused only in some layers; gamma 0.25; same 40 prompts per length)

Groups from section 1: local = 0, 1, 2, 5, 6, 12, 18 (7 layers); middle = 3, 4, 7, 8, 9, 13, 22, 23 (8);
long-memory = 10, 11, 14, 15, 16, 17, 19, 20, 21 (9). Base agrees on 40/40 prompts with the earlier runs.

| condition | layers | 4K | 8K | 16K |
|---|---|---|---|---|
| base | - | 0.75 | 0.38 | 0.23 |
| post, all layers | 24 | 1.00 | 1.00 | 0.97 (+30/-0) |
| **post, middle + long** | **17** | **1.00** | **1.00** | **0.97** (+30/-0) |
| post, long only | 9 | 1.00 | 0.90 | 0.57 (+14/-0) |
| post, middle only | 8 | 0.82 | 0.35 | 0.23 (+0/-0) |
| post, local only | 7 | 0.85 | 0.55 | 0.30 (+3/-0) |
| pre (control), long only | 9 | 1.00 | 0.80 | 0.35 |
| pre (control), middle only | 8 | 1.00 | 0.85 | 0.50 |

16K by depth (0.1 / 0.3 / 0.5 / 0.7 / 0.9):

| condition | 16K by depth |
|---|---|
| base | 0.00 / 0.00 / 0.00 / 0.12 / 1.00 |
| post, middle + long | 1.00 / 0.88 / 1.00 / 1.00 / 1.00 |
| post, long only | 0.00 / 0.12 / 0.75 / 1.00 / 1.00 |
| post, middle only | 0.00 / 0.00 / 0.00 / 0.12 / 1.00 |
| pre, middle only | 0.00 / 0.00 / 0.50 / 1.00 / 1.00 |
| pre, long only | 0.00 / 0.00 / 0.00 / 0.75 / 1.00 |

What it shows:

1. **The local layers are not needed.** Middle + long (17 of 24 layers) matches all 24 at every length,
   so paging can skip the 7 short-memory layers: 29% less anchor memory (8.5 MB instead of 12 MB per
   anchor in FP16) and fewer readouts, at no measured recall cost.
2. **Middle and long layers are complementary, not additive.** Long-memory layers alone recover needles
   up to about half the context back (16K depth 0.5: 0.75), middle layers alone recover nothing beyond
   the base, yet together they recover the farthest needles (depth 0.1: 0.00 -> 1.00). The far needle is
   exactly where the diagnostic showed the middle layers' own copy decaying to 10^-2..-9.
3. **The far-needle gain is real retrieval.** At 16K depths 0.1-0.3 every control stays at 0.00; only the
   post-needle anchor in middle + long layers recovers them.
4. Oddity to keep in mind: in the middle layers alone, the pre-needle control (0.50 at 16K) beats the real
   anchor (0.23). Injecting the needle state into those layers without the long-memory layers seems to
   interfere rather than help; why is not yet understood.

## Next

- Finer ablation inside middle + long (e.g. drop the overwrite-heavy or the weakest-retention layers) to see
  how far below 17 layers paging can go.
- The real pager on these prompts, restricted to the middle + long layers: block-granular snapshots, drift / forget / hybrid triggers, routing over
  many anchors, gamma 0.25-0.5, with the pre-needle control and PG19 perplexity alongside.
