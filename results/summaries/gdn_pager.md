# vSSM-Pager on Gated DeltaNet 1.3B (training-free): first full run

Run 2026-11-03/04 on a Colab T4 (FP16) with `big_pager.py` (selftest passed: block-wise prefill matches the
full prefill to 1.8e-3, fixed stores the expected anchor count, gamma = 0 is a no-op).
Raw log: `MyDrive/vssm_pager_big/pager/pager_metrics.jsonl`; tables: `.../pager/pager_summary.md`.

Setup, all chosen from the probes (`results/summaries/gdn_probes.md`) and fixed before this run:
- paged layers: the 17 middle + long-memory layers (local layers 0, 1, 2, 5, 6, 12, 18 skipped)
- read block R = 256; gamma = 0.25; top-k = 4 anchors per layer; key sketch = 16 most-surprising keys
  of the segment (b * ||v - S_block_start k||); router temperature 0.1
- budget: fixed = one anchor per 4 blocks (1,024 tokens) per layer; drift tau = 0.662 and forget
  lam = 218 were bisected on a **needle-free** haystack to store the same number (15 per layer at 16K)
- recall: fusion on the question and answer tokens; same 40 passkey prompts per length as the probes
- control ("ctrl"): the same pager run on the same prompt with the needle removed, its anchors fused into
  the real prompt (measures what paging gives without any needle content)

## Passkey (n = 40 per length; (+fixed/-broken vs base), exact McNemar p)

| condition | 4K | 8K | 16K |
|---|---|---|---|
| base | 0.72 | 0.38 | 0.23 |
| **fixed** | 1.00 (+11/-0) | **1.00** (+25/-0) | **0.97** (+30/-0, p<0.001) |
| fixed, control | 1.00 | 0.53 | 0.23 (+0/-0) |
| **forget** | 1.00 (+11/-0) | **1.00** (+25/-0) | **0.95** (+29/-0, p<0.001) |
| forget, control | 1.00 | 0.85 | 0.42 |
| drift | 1.00 (+11/-0) | 0.90 (+21/-0) | 0.53 (+12/-0) |
| drift, control | 1.00 | 0.85 | 0.38 |
| oracle anchor (probes, all layers) | 1.00 | 1.00 | 0.97 |

16K by depth (0.1 / 0.3 / 0.5 / 0.7 / 0.9):

| condition | 16K by depth |
|---|---|
| base | 0.00 / 0.00 / 0.00 / 0.12 / 1.00 |
| fixed | 1.00 / 0.88 / 1.00 / 1.00 / 1.00 |
| fixed, control | 0.00 / 0.00 / 0.00 / 0.12 / 1.00 |
| forget | 0.88 / 0.88 / 1.00 / 1.00 / 1.00 |
| drift | 0.12 / 0.12 / 0.38 / 1.00 / 1.00 |

Anchors per layer and routing (share of layers whose top-k at the answer includes the first anchor after
the needle):

| policy | 4K | 8K | 16K |
|---|---|---|---|
| fixed | 4.0, 1.00 | 7.0, 0.95 | 15.0, 0.97 |
| drift | 5.3, 0.96 | 8.9, 0.82 | 16.2, 0.83 |
| forget | 3.5, 0.96 | 7.1, 0.90 | 14.9, 0.94 |

## PG19 perplexity (4 books, 16K tokens, fusion in every block = always-on pager)

| condition | ppl | change |
|---|---|---|
| base | 15.83 | |
| fixed | 16.37 | +3.4% |
| drift | 16.42 | +3.8% |
| forget | 16.28 | +2.9% |

The cost is spread over all positions (+2-6% per 2K bin), including the first 2K where few anchors exist.

## What this means

1. **The training-free pager reaches the oracle.** 16K passkey goes from 0.23 to 0.97 (fixed) / 0.95
   (forget), matching the oracle anchor (0.97), and never breaks a prompt the base model got right.
2. **It is retrieval, not a context effect.** The fixed pager's no-needle control stays exactly at base at
   16K (0.23, every depth), while the pager recovers the far needles (depth 0.1: 0.00 -> 1.00).
3. **Memory:** 15 anchors x 17 layers x 0.5 MB = 128 MB (FP16) at 16K, against ~3.1 GB of KV cache
   for an equal-width Transformer (24x less); INT8 anchors (lossless in the pilot) would halve it.
4. **Trigger ranking flips relative to the pilot.** On this pretrained model, forget (0.95) far beats
   drift (0.53, the pilot's winner) at the same budget. That is consistent with the probe finding that the
   needle is lost mostly by decay here, not overwrite. Drift spends anchors early (5.3 at 4K) and routes
   worse (0.83).
5. **But fixed is as good as forget** on this task: with one anchor per 1,024 tokens, the next uniform
   snapshot after the needle is close enough. A trigger can only show an advantage under a tighter budget
   or with more varied content; that is the next experiment, not a result yet.
6. **Always-on fusion costs ~3% perplexity.** Recall used question-only fusion (the oracle showed the
   two give the same recall); a deployed pager needs either a smaller gamma or confidence-gated fusion
   (fuse only when the router's best score is high) to bring that cost down.

Caveats: one task (single passkey in a repetitive noise haystack), n = 40 per length, one seed. The
blockwise base (0.72 at 4K) differs from the probes' base (0.75) by one prompt: block-wise prefill
changes FP16 rounding slightly.

## Fixing the perplexity cost (2026-11-04)

Fixed policy, same 40 prompts per length. Gate thresholds are per-layer quantiles of a gate score on
held-out PG19 books 4-5; perplexity is measured on books 0-3 (16K tokens, fusion in every block).

**Sweep 1: gamma, and an absolute confidence gate** (fuse a token-head only if its best router score is
high). It fails: passkey-question tokens score *lower* against the anchors than ordinary text does
(only 5% clear the PG19 90th percentile, 0% the 99th), so the gate switches fusion off exactly where it is
needed.

| variant | recall 8K | recall 16K | PG19 ppl | change |
|---|---|---|---|---|
| base | 0.38 | 0.23 | 15.83 | |
| gamma 0.25, always | 1.00 | 0.97 | 16.37 | +3.4% |
| gamma 0.1, always | 0.95 | 0.70 | 15.82 | 0.0% |
| gamma 0.25, abs gate q0.9 | 0.75 | 0.53 | 15.81 | -0.1% |
| gamma 0.25, abs gate q0.99 | 0.38 | 0.23 | 15.82 | 0.0% |

The perplexity cost is very non-linear in gamma (0.1 costs nothing, 0.25 costs 3.4%), but gamma 0.1 loses
the far needles.

**Sweep 2: margin gate.** Fuse a token-head only where the best older anchor matches its query better than
the recent context does (the newest anchor's sketch plus the keys written since it):
score = max_old q.k - max_recent q.k. Ordinary text mostly matches its recent context; a question about
an old needle does not. Share of token-heads above the thresholds: PG19 50 / 10 / 3% versus passkey
question 80 / 32 / 15% (q0.5 / q0.9 / q0.97).

| variant | recall 8K | recall 16K | PG19 ppl | change | PG19 fused share |
|---|---|---|---|---|---|
| gamma 0.25, margin q0.5 | 1.00 | 0.97 | 15.88 | +0.3% | 0.52 |
| gamma 0.25, margin q0.9 | 1.00 | 0.95 | 15.79 | -0.2% | 0.11 |
| gamma 0.25, margin q0.97 | 0.88 | 0.78 | 15.81 | -0.1% | 0.03 |
| **gamma 0.5, margin q0.9** | **1.00** | **1.00** | **15.79** | **-0.2%** | 0.11 |
| gamma 0.5, margin q0.97 | 0.97 | 1.00 | 15.81 | -0.1% | 0.03 |

**Verification of the chosen setting (gamma 0.5, margin gate q0.9), fused through the whole prefill and the
answer, as deployed:**

| condition | 8K | 16K |
|---|---|---|
| base | 0.38 | 0.23 |
| gated, question-only fusion | 1.00 | 1.00 |
| **gated, always-on fusion** | **1.00** (+25/-0) | **1.00** (+31/-0) |
| gated, no-needle control | 0.82 | 0.28 |
| prefill token-heads fused | 18% | 23% |

So the gated pager costs nothing in perplexity (-0.2%, i.e. no measurable harm), recalls 40/40 at 8K and
16K with fusion on everywhere, and its 16K gain is retrieval (control 0.28 vs base 0.23). The margin gate
is training-free: one threshold per layer from unlabeled text.

## Multi-key needle and variable tracking (2026-11-04)

Run on a fresh Colab T4 (new Google account; code pulled from the shared Drive backup and checked by hash;
stage `multi` of `big_pager.py`, hash 6d036ded9cef26fc). The selftest, trigger calibration (drift tau 0.6622,
forget lam 218) and margin-gate thresholds (0.020 / 0.120 / 0.202) reproduced the earlier run exactly. Raw
log: `/content/vssm_pager/vssm_pager_big_out/pager/pager_metrics.jsonl` on that runtime (not on Drive).

The prompts are the baseline's own (`recall_sample`, checked token for token):
- multikey: 4 needles "One of the special magic numbers for <word> is: <7 digits>", one queried
- vartrack: a 4-hop chain VAR A = n, VAR B = VAR A, ... from the requested depth to the end, plus a
  distractor chain with another number

Setup: the chosen gated fusion (gamma 0.5, margin gate q0.9) on the question for each trigger at the
passkey budget (1 anchor per 1,024 tokens per layer), plus the ungated fixed pager (gamma 0.25). The
control ("ctrl") fuses anchors from the same prompt with only the queried needle(s) removed (distractors
kept), so it cannot retrieve the answer. n = 40 per cell (5 depths x 8), paired; [d] = share of answers
that are a distractor's number.

**Multi-key needle**

| condition | 2K | 4K | 8K | 16K |
|---|---|---|---|---|
| base | 0.30 [d 0.50] | 0.28 [d 0.57] | 0.17 [d 0.45] | 0.00 [d 0.33] |
| fixed | 0.35 (+3/-1) | 0.23 (+2/-4) | 0.17 (+2/-2) | **0.20** (+8/-0, p=0.008) [d 0.72] |
| fixed, ctrl | 0.25 | 0.07 | 0.03 | 0.05 |
| forget | 0.28 | 0.28 | 0.17 | **0.17** (+7/-0, p=0.016) [d 0.70] |
| forget, ctrl | 0.28 | 0.23 | 0.07 | 0.03 |
| drift | 0.25 | 0.28 | 0.15 | 0.07 (+3/-0) |
| fixed, ungated gamma 0.25 | 0.33 | 0.20 | 0.20 | 0.15 (+6/-0, p=0.031) |

Route hit (top-k includes the first anchor after the queried needle): fixed 1.00 / 1.00 / 0.96 / 0.90.

**Variable tracking**

| condition | 2K | 4K | 8K | 16K |
|---|---|---|---|---|
| base | 0.45 [d 0.55] | 0.47 [d 0.53] | 0.33 [d 0.10] | 0.23 [d 0.03] |
| fixed | 0.35 (+0/-4) | 0.35 (+2/-7) | 0.30 (+7/-8) | 0.20 (+6/-7) [d 0.75] |
| fixed, ctrl | 0.03 | 0.10 | 0.00 | 0.03 |
| forget | 0.45 | 0.33 | 0.28 | 0.23 (+5/-5) [d 0.68] |
| drift | 0.25 | 0.33 | 0.10 | 0.10 |
| fixed, ungated gamma 0.25 | 0.53 | 0.40 | 0.40 | 0.28 (+6/-4) [d 0.42] |

By depth (0.1 / 0.3 / 0.5 / 0.7 / 0.9), vartrack 16K: base 0.00/0.00/0.00/0.38/0.75; fixed
0.38/0.25/0.00/0.12/0.25. At 8K: base 0.00/0.00/0.25/0.62/0.75; fixed 0.75/0.12/0.00/0.12/0.50.

### What this means

1. **The bottleneck here is binding, not forgetting.** Even at 2K, where nothing is forgotten, the base
   model gets multikey only 0.30 right and answers a *distractor's* number half the time; vartrack is a coin
   flip between the two chains (0.45 / 0.55). Paging restores memory content; it cannot make the 1.3B model
   better at choosing between competing facts than it is at short context.
2. **Multi-key: paging does what it can.** At 16K the base model is at 0.00. Fixed / forget paging restores it to
   0.20 / 0.17 (+8/-0 and +7/-0, significant), about the base's own 8K level, while the
   no-target control stays at 0.05. The target's anchor is routed correctly (0.90), but once the
   numbers are back, the model picks a distractor 70% of the time, as it does at short context.
3. **Variable tracking: no net gain, a depth trade.** Paging recovers chains that start early (8K depth
   0.1: 0.00 -> 0.75) but breaks ones the model already got (depth 0.9: 0.75 -> 0.50 / 0.25). It does so by
   reviving the *distractor* chain, which the base had forgotten at 8K/16K (distractor answers 0.03 ->
   0.75 at 16K). Fusing old readouts brings back every old fact, not just the one the hops need.
   The softer ungated gamma 0.25 does a little better (0.28, d 0.42) than the gated gamma 0.5.
4. **Trigger ranking holds across tasks:** fixed ~ forget > drift (multikey 16K 0.20 / 0.17 / 0.07;
   vartrack 0.20 / 0.23 / 0.10). Forget never beats fixed at this budget.

Caveats: n = 40 per cell (+-~12 points), one seed; the margin gate was calibrated on the fixed policy's
anchors and reused for drift / forget.

## Key-conditioned retrieval (2026-11-04)

Stage `kc` (big_pager.py hash 89f437e462958f82), same runtime, same prompts as the multi stage (paired),
fixed policy, gated fusion gamma 0.5 / margin q0.9 on the question. Two changes, crossed as variants
(route, k, readout):
- **route "max"**: the anchor(s) holding the single best-matching sketch key of any question token (mean over
  heads), chosen once on the question and kept while decoding. Default "mean" averages the router score
  over all question tokens and re-routes at every decoded token.
- **readout "delta"**: fuse W_i q instead of S_i q, where W_i = S_i - prod(a) S_{i-1} is what the anchor's
  own segment wrote (decay exact, the delta rule's overwrite ignored), so an anchor no longer carries the
  older needles it saw. ||W_i|| / ||S_i|| = 0.53 on average (0.12-0.95 over layers).

mean4_state is the pager as run so far; it reproduced the multi stage exactly. n = 40; (+b/-c) vs base.

| variant | passkey 16K | multikey 8K | multikey 16K | vartrack 8K | vartrack 16K |
|---|---|---|---|---|---|
| base | 0.25 | 0.17 | 0.00 | 0.33 | 0.23 |
| mean4_state (default) | **1.00** (+30/-0) | 0.17 | **0.20** (+8/-0) | 0.30 | 0.20 |
| max1_state | 0.47 | 0.15 | 0.03 | 0.25 | 0.17 |
| max1_delta | 0.60 | 0.15 | 0.03 | 0.12 (+2/-10) | 0.12 |
| mean4_delta | **1.00** (+30/-0) | 0.17 | 0.12 (+5/-0) | **0.38** (+9/-7) | **0.30** (+8/-5) |
| max2_delta | **1.00** (+30/-0) | 0.17 | 0.15 (+6/-0) | 0.25 | 0.07 (+0/-6) |
| controls (all variants) | 0.25-0.30 | 0.03-0.10 | 0.00-0.05 | 0.00-0.12 | 0.03-0.12 |

Distractor answers, multikey 16K: mean4_state 0.72, mean4_delta 0.78, max2_delta 0.40, max1 0.12-0.15.
Vartrack 16K: mean4_state 0.75, mean4_delta 0.65, max routing 0.03-0.12 (base 0.03).

### What this means

1. **Routing on a single key match fails.** Top-1 by the best single token loses half the passkeys at 16K
   (1.00 -> 0.47 / 0.60) and nearly all multikey hits (0.20 -> 0.03, -7/+0 vs default). It stops the
   distractor answers (0.72 -> 0.12), but by picking an anchor that holds neither number, not by picking the
   right one.
2. **The distractors come from routing, not from older content riding in the state.** The delta readout
   strips the older needles from each anchor, yet mean4_delta still answers a distractor 78% of the time
   at multikey 16K. The top-4 includes the distractor needles' anchors because the sketch keys match the
   shared template ("special magic number for ... is"), not the one word that tells the needles apart. Key
   sketches by surprise cannot separate needles that differ in one token.
3. **The delta readout is a free improvement elsewhere.** It keeps passkey at 1.00 and is the first variant
   above base on variable tracking (8K 0.38, 16K 0.30 vs base 0.33 / 0.23; vs default +5/-1 at 16K, p=0.22).
   This is consistent with less of the distractor chain coming back (distractor answers 0.75 -> 0.65). Not
   significant at n = 40.
4. Net: none of the variants beats the default on multi-key. Telling apart facts that share a template
   needs a discriminative key, e.g. sketch keys weighted by how rare they are across anchors (IDF-like
   contrast) rather than by surprise, or routing on the question tokens that are not template tokens.

## Contrastive (z-scored) routing (2026-11-05, Kaggle T4)

Stage `kc2` (big_pager.py hash e3de4bfdcbbc9b20), run on Kaggle (private notebook justtayyab/vssm-pager-kc2,
T4, torch 2.11 / transformers 5.20 / fla 0.6.0). The `kc` stage was rerun in the same job; it reproduced the
Colab numbers exactly, and so did calibration (tau 0.6622, lam 218, gate thresholds 0.020/0.120/0.202).
Outputs are in `results/raw/gdn_kc2/`.

Route "z": for every question token and head, the router scores are standardised across the anchors,
z = (s - mean) / std, before the best-token max and the head mean. The anchors are locked on the question, as
with "max". The idea: a key that matches one anchor should outrank a template that matches every needle's anchor.
Same prompts as `kc`, n = 40 per cell, paired. Base answers were checked identical across the two stages.

| variant | passkey 16K | multikey 8K | multikey 16K | vartrack 8K | vartrack 16K |
|---|---|---|---|---|---|
| base | 0.25 | 0.17 | 0.00 | 0.33 | 0.23 |
| mean4_state (default) | **1.00** | 0.17 | **0.20** | 0.30 | 0.20 |
| mean4_delta | **1.00** | 0.17 | 0.12 | **0.38** | **0.30** |
| z1_state | 0.38 | 0.20 | 0.05 | 0.30 | 0.07 |
| z1_delta | 0.47 | 0.12 | 0.07 | 0.25 | 0.07 (-10/+1 vs mean4_delta, p=0.01) |
| z2_delta | **1.00** | 0.07 | 0.05 | 0.23 | 0.05 (-6/+0 vs default, p=0.03) |
| z4_delta | **1.00** | 0.17 | 0.07 | 0.30 | 0.17 |
| z controls | 0.30-0.35 | 0.03-0.10 | 0.00-0.07 | 0.03-0.12 | 0.03-0.12 |

At multikey 16K every z variant is below the default: 0.05-0.07 vs 0.20, and -6 to -8 against +1 or +2
(p = 0.07-0.18 each).

Diagnostics. Route hit is the share of paged layers whose top-k holds the first anchor after the target
needle. "Rank-1 = first" is the share of layers whose rank-1 anchor is the prompt's first anchor (position 1024).

| | passkey 16K | multikey 8K | multikey 16K | vartrack 8K | vartrack 16K |
|---|---|---|---|---|---|
| route hit z1 / z2 / z4 | 0.31 / 1.00 / 1.00 | 0.23 / 0.56 / 0.99 | 0.04 / 0.39 / 0.87 | 0.21 / 0.49 / 0.86 | 0.02 / 0.30 / 0.70 |
| rank-1 = first, z | 0.69-0.72 | 0.85 | 0.84 | 0.91 | 0.89 |
| rank-1 = first, max | 0.55 | 0.51 | 0.49 | 0.50 | 0.41-0.44 |
| distractor answers z4_delta (mean4_delta) | - | 0.65 (0.68) | 0.80 (0.78) | 0.42 (0.53) | 0.25 (0.65) |

### What this means

1. **Contrastive routing does not fix multi-key; it makes it worse.** Within noise, no z variant beats base
   or the default on any multi-key or vartrack cell, and z1/z2 hurt vartrack 16K significantly.
2. **The rank-2 puzzle is solved: an attention-sink-like first anchor.** Under z-scoring the prompt's first
   anchor takes rank 1 in 70-90% of layers, and under max routing in about half. So k = 1 wastes its one slot,
   and k = 2 on passkey works only because the needle's anchor is then rank 2. z makes this worse than max,
   because the first anchor is an outlier on some token for every question: z rewards outliers, whether
   distinctive or not.
   - The cause is not yet pinned down. Candidates: the header's trailing "
" key, which the question's leading
     "
" matches; or the first anchor being the only one whose state still holds the prompt start (BOS-like).
3. **With the sink, z4 behaves like mean4.** Similar hit rates (0.87-0.99 vs 0.89-0.96) and similar
   multikey distractor rates (0.65-0.80 vs 0.68-0.78). The one exception is vartrack 16K, where z4_delta revives
   fewer distractor chains (0.25 vs 0.65) but also fewer correct ones (0.17 vs 0.30). Choosing anchors at the
   whole-state level cannot tell apart needles that share a template, whatever the normalisation.
4. **Consequence for the method.** Routing over 16 surprise-ranked keys per anchor is the bottleneck, not the
   readout. Next options:
   - drop the first anchor, or mask non-content tokens (newlines, BOS) from sketches and queries; a cheap test
     of the sink;
   - route per question token on content words only, e.g. the key word in multikey;
   - accept that on this 1.3B model multi-key is limited by binding (base picks a distractor ~45% even at 8K)
     and present multikey as a limitation. Passkey and single-fact recall are the strong result.
   Keep the default as mean4_state; the delta readout (mean4_delta) stays the best vartrack variant, but not
   significantly.

## Routing without the first anchor (2026-11-05, Kaggle T4, stage `kc3`)

Same 5 cells, prompts, gate (margin q0.9, γ 0.5) and calibration as kc/kc2; base answers are identical, so
every comparison is paired by prompt (n = 40 per cell). Suffix `_nf` = the prompt's first anchor (position
1024) is never a routing candidate; it still exists for the delta readout of anchor 1.
Raw output: `results/raw/gdn_kc3/` (run.log, pager_metrics.jsonl with the kc, kc2 and kc3 rows).

| variant | passkey 16K | multikey 8K | multikey 16K | vartrack 8K | vartrack 16K |
|---|---|---|---|---|---|
| base | 0.25 | 0.17 | 0.00 | 0.33 | 0.23 |
| mean4_state (default, kc) | 1.00 | 0.17 | 0.20 | 0.30 | 0.20 |
| mean_nf4_state | 1.00 | 0.17 | 0.15 | 0.38 | 0.33 |
| mean_nf4_delta | 1.00 | 0.15 | 0.12 | 0.35 | 0.35 |
| max_nf1_delta (max1_delta, kc) | 1.00 (0.60) | 0.17 (0.15) | 0.07 (0.03) | 0.25 (0.12) | 0.15 (0.12) |
| z_nf1_delta (z1_delta, kc2) | 1.00 (0.47) | 0.12 (0.12) | 0.00 (0.07) | 0.20 (0.25) | 0.10 (0.07) |
| z_nf4_delta (z4_delta, kc2) | 1.00 (1.00) | 0.20 (0.17) | 0.12 (0.07) | 0.30 (0.30) | 0.33 (0.17) |
| no-content controls (all _nf) | 0.17-0.40 | 0.03-0.10 | 0.00-0.03 | 0.00-0.23 | 0.03-0.07 |
| rank-1 = first anchor (all _nf) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| route hit mean_nf4 / max_nf1 / z_nf1 / z_nf4 | 0.96 / 0.98 / 1.00 / 1.00 | 0.79 / 0.31 / 0.30 / 0.80 | 0.99 / 0.30 / 0.36 / 0.99 | 0.66 / 0.20 / 0.27 / 0.75 | 0.72 / 0.13 / 0.28 / 0.85 |
| distractor answers mean_nf4_state (mean4_state) | - | 0.68 (0.70) | 0.75 (0.72) | 0.50 (0.65) | 0.65 (0.75) |

Paired tests (+fixed/-broken, exact McNemar):
- passkey 16K: max_nf1_delta vs max1_delta +16/-0, z_nf1_delta vs z1_delta +21/-0 (both p < 1e-4).
- vartrack 16K: z_nf4_delta vs z4_delta +6/-0 (p = 0.031); mean_nf4_state vs mean4_state +5/-0 (p = 0.062);
  mean_nf4_delta vs mean4_state +7/-1 (p = 0.070). Pooled over both vartrack lengths, mean_nf4_state vs
  mean4_state is +11/-3 (p = 0.057).
- multikey 16K: mean_nf4_state vs mean4_state +0/-2 (p = 0.5); vs base +6/-0 (p = 0.031). z_nf1_delta vs
  mean4_state +0/-8 (p = 0.008).
- No _nf variant is significantly better than base on vartrack (best: mean_nf4_delta +9/-4 at 16K, p = 0.27).

### What this means

1. **The sink was the whole reason single-anchor routing failed on passkey.** With anchor 0 excluded, k = 1
   routing (max or z) is 1.00 on passkey 16K, and route hit is 0.98-1.00. The kc "top-1 fails" finding and
   the kc2 "k = 2 works" puzzle are both explained by anchor 0 stealing rank 1. Whatever makes it a sink
   (header newline or BOS-like start state), excluding it is free: no _nf variant lost a passkey prompt.
2. **Excluding it does not fix multi-key.** Even with the sink gone, k = 1 routing finds the right anchor in
   only 13-36% of layers on multikey/vartrack, and accuracy stays at or below base. Top-4 still finds it
   (hit 0.66-0.99) but cannot tell it from the distractors' anchors (distractor answers 0.50-0.80). The
   limit is the template-shared sketch keys, as concluded in kc2, not the sink.
3. **Small, consistent vartrack gain for top-4 without the sink.** All three top-4 _nf variants are better
   than their with-sink versions on vartrack 16K (+2 to +6 net, none breaking more than 1 prompt), and
   mean_nf4_state revives fewer distractor chains (0.50/0.65 vs 0.65/0.75). It is borderline (p 0.03-0.07,
   one seed, many comparisons) and still not significant against base.
4. **Recommendation.** Make anchor-0 exclusion part of the default (mean_nf4_state): free on passkey,
   neutral on multikey 8K, -2 on multikey 16K (n.s.), better on vartrack. Report the sink as a finding.
   Multi-key remains a limitation of this 1.3B model plus whole-anchor routing.

## Content-word routing (2026-11-05, Kaggle T4, stage `kc4`)

Same cells, prompts, gate and calibration as kc3 (paired, n = 40). Routing uses only the question's content
tokens and is locked on the question; anchor 0 excluded (`_nf`) throughout.
- `r` (general): question tokens that occur 1-3 times in the context, words only, no stopwords.
  Example masks: multikey `candle, text`; vartrack the queried variable name; passkey `pass key`.
- `o` (oracle): question tokens found in the target needle(s) and in no other needle. Multikey: exactly the
  key word. Vartrack: the same as `r`.

Raw output: `results/raw/gdn_kc4/`.

| variant | passkey 16K | multikey 8K | multikey 16K | vartrack 8K | vartrack 16K |
|---|---|---|---|---|---|
| base | 0.25 | 0.17 | 0.00 | 0.33 | 0.23 |
| mean_nf4_state (kc3, all question tokens) | 1.00 | 0.17 | 0.15 | 0.38 | 0.33 |
| rmean_nf4_state | 1.00 | 0.15 | 0.15 | 0.33 | 0.17 |
| rmax_nf1_state | 1.00 | 0.17 | 0.17 | 0.28 | 0.15 |
| rmean_nf4_delta | 1.00 | 0.20 | 0.10 | 0.28 | 0.12 |
| omean_nf4_state (oracle) | 1.00 | 0.15 | 0.15 | 0.33 | 0.15 |
| omax_nf1_state (oracle) | 1.00 | 0.17 | 0.20 | 0.28 | 0.17 |
| route hit omax_nf1 (max_nf1_delta, kc3) | 0.98 (0.98) | 0.47 (0.31) | 0.50 (0.30) | 0.21 (0.20) | 0.11 (0.13) |
| distractor answers omax_nf1 / mean_nf4_state | - | 0.60 / 0.68 | 0.33 / 0.75 | 0.35 / 0.50 | 0.12 / 0.65 |

Paired tests (exact McNemar):
- Multikey: no content variant differs from mean_nf4_state (best: omax_nf1 at 16K, +4/-2). Every variant
  beats base at 16K (+6 to +8, p 0.008-0.03), as mean4_state did.
- Vartrack 16K: content routing is worse than mean_nf4_state (+1/-8 to +2/-10, p 0.04-0.11) and no better
  than base.

### What this means

1. **Routing on the right word does not fix multi-key, even with the oracle.** Single-anchor routing on
   the key word alone puts the target's anchor at rank 1 in only ~50% of layers (up from ~30%). Accuracy
   hardly depends on hit rate: omax_nf1 prompts that are answered right have hit 0.55-0.61, wrong ones
   0.44-0.49. So the readout is also at fault: an anchor state holds every earlier needle, and on this model
   the question reads out a distractor about as often as without paging (base picks a distractor 33-45%).
   Content routing does reduce distractor answers (multikey 16K 0.33 vs 0.75), but they mostly turn into
   "other" answers, not correct ones.
2. **Vartrack needs the chain, not the key.** The queried name sits only in the last hop's needle;
   routing there drops the earlier hops that hold the value. Routing on all question tokens over four
   anchors (mean_nf4_state) stays best.
3. **Routing is exhausted on this model.** Across kc-kc4 (17 routing variants), nothing beats
   mean_nf4_state significantly on multikey or vartrack. The default is now **mean_nf4_state** (kc3).
   Multi-key recall is a stated limitation of the 1.3B base (key binding), not something to keep tuning.

## Triggers under tighter budgets (2026-11-05, Kaggle T4, stage `budget`)

Question: once anchors are scarce, does placing them by content (drift = state change, forget = predicted
loss of old content) beat even spacing? Budgets of 1 anchor per 4 / 8 / 16 / 32 read blocks (1 per 1K / 2K /
4K / 8K tokens). Drift tau and forget lam were bisected per budget (14 iterations, `budget_calib`) to store
the same number of anchors per layer as fixed on the calibration prompt: 15.0 / 7.0 / 3.06 / 1.0 for drift and
15.06 / 7.0 / 3.0 / 1.0 for forget, against targets of 15 / 7 / 3 / 1. Routing is mean_nf4_state with gate2
(q0.9, gamma 0.5). There are 40 prompts per cell (5 depths x 8). All 12 pagers run in one prefill, each with
a needle-free ctrl. gap is the number of tokens from the target needle's end to the first anchor after it,
averaged over layers.

| cell | base | fixed / drift / forget, 1 per 1K | 1 per 2K | 1 per 4K | 1 per 8K |
|---|---|---|---|---|---|
| passkey 8K | 0.55 | **1.00** / 0.47 / **1.00** | **1.00** / 0.60 / 0.93 | 0.55 / 0.60 / 0.68 | 0.55 / 0.55 / 0.53 |
| passkey 16K | 0.25 | **1.00** / 0.40 / **1.00** | **0.88** / 0.40 / 0.80 | **0.65** / 0.38 / 0.35 | 0.25 / 0.25 / 0.23 |
| multikey 16K | 0.00 | 0.15 / 0.07 / 0.15 | 0.17 / 0.00 / 0.20 | 0.12 / 0.00 / 0.05 | 0.00 / 0.00 / 0.00 |
| vartrack 16K | 0.23 | **0.30** / 0.10 / 0.28 | 0.28 / 0.07 / 0.23 | 0.20 / 0.15 / 0.12 | 0.23 / 0.20 / 0.23 |

Mean gap in tokens (fixed / drift / forget), passkey 16K: 311 / 1445 / 1488 at 1 per 1K, 721 / 2105 / 1491
at 1 per 2K, and 1877 / 3606 / 2157 at 1 per 4K. The other 16K cells are within about 10% of these, except drift.

Paired tests against fixed at the same budget (McNemar on (depth, i)):
- **Drift.** Worse in 9 of the 12 cell x budget pairs with anchors to spare:
  - passkey: -21/+0 at 8K and -24/+0 at 16K (1 per 1K); -16 and -19 (1 per 2K); 16K at 1 per 4K +4/-15,
    p=0.019;
  - multikey 1 per 2K: -7/+0, p=0.016;
  - vartrack: 1 per 1K +1/-9, p=0.022; 1 per 2K -8/+0, p=0.008.
  - On the test prompts drift also stores more anchors than calibrated (8.9 against 7.0 at 8K / 1 per 1K),
    so its deficit is not due to having fewer anchors.
- **Forget.**
  - It ties at 1 per 1K (+0/-0 on passkey) and is slightly behind at 1 per 2K (-3/+0 on passkey, p=0.25).
  - It is clearly worse on passkey 16K at 1 per 4K (+3/-15, p=0.008).
  - Its one win is passkey 8K at 1 per 4K (+5/-0, p=0.062), where fixed16 has one anchor at 4096, which
    misses all needles past mid-context.

Accuracy by gap, pooled over budgets 1 per 1K–4K:
- passkey 16K, fixed: 0.93 below 512 tokens, 0.79 at 1–2K, 0.44 at 2K or more.
- forget: 1.00 / 0.86 / 0.25 in the same bins.
- drift: 1.00 / 0.29 / 0.00 for below 1K / 1–2K / 2K or more.
- The trigger hardly matters at the same gap. What matters is how soon after the needle the snapshot is taken.

Interpretation:
- **Even spacing is the right policy for this model.**
  - Recall is set by the gap between the needle and the next snapshot. The model's own state keeps a needle
    usable for about 1–2K tokens, and accuracy collapses beyond about 2K.
  - Even spacing minimises the worst-case gap for a given anchor count.
  - Drift fires on large state changes. Those come from the haystack's topic shifts, not from the needle,
    whose write is small. So drift snapshots late (gap 1.4–3.6K) even though routing then finds that anchor
    (hit 0.9–1.0).
  - Forget tracks fixed at loose budgets but drifts late as budgets tighten.
  - This is a negative result for content triggers in training-free paging. It is also a positive design rule:
    to be lossless the budget must keep the gap within the model's retention window.
- **Budget floor.**
  - 1 anchor per 2K tokens is near-lossless on passkey (1.00 at 8K, 0.88 at 16K), and multikey and vartrack
    also hold at this rate.
  - 1 per 4K loses about a third at 16K.
  - 1 per 8K is the base model.
  - That is 7 anchors per layer at 16K, about half the memory of the 1 per 1K default for the same recall,
    except at 16K passkey (-5/40).
- **Multikey and vartrack.**
  - Gains are again small and partly fusion-driven: the ctrl distractor rate at fixed4 is 0.82, against
    0.33 for base.
  - Paging does not supply the key binding the base model lacks.

## Confirmation on fresh prompts, and throughput (2026-11-06, Kaggle 2x T4, stages `confirm`, `throughput`)

This run tests the chosen configuration on prompts no earlier result used (seed tag `-confirm`):
- fixed spacing;
- gate2 margin gate, q0.9, gamma 0.5;
- mean_nf4_state routing;
- 1 anchor per 1K tokens (b4, the old default) and per 2K tokens (b8).

There are 40 prompts per cell, and each pager has a needle-free ctrl. big_pager hash 261ef7585c6ef96d.

Setup: the two GPUs ran in parallel from a shared job queue (`results/raw/gdn_confirm_throughput/`, 72 min wall time in all).
- GPU 0 ran the throughput timing alone, then took confirm jobs.
- GPU 1 ran up to 3 confirm processes at once.

| cell | base | b4 (1 per 1K) | b8 (1 per 2K) | b4 ctrl | b8 ctrl |
|---|---|---|---|---|---|
| passkey 8K | 0.40 | **1.00** | **1.00** | 0.88 | 0.78 |
| passkey 16K | 0.20 | **1.00** | **0.95** | 0.28 | 0.45 |
| passkey 32K | 0.07 | **1.00** | **1.00** | 0.20 | 0.20 |
| multikey 8K | 0.20 | 0.20 | 0.25 | 0.07 | 0.12 |
| multikey 16K | 0.15 | 0.33 | 0.25 | 0.07 | 0.07 |
| vartrack 8K | 0.33 | 0.30 | 0.50 | 0.07 | 0.12 |
| vartrack 16K | 0.23 | 0.50 | 0.33 | 0.03 | 0.07 |

Paired tests (McNemar on (depth, i)):
- **Passkey against base.** p < 1e-6 in every cell:
  - 8K: +24/-0 for both budgets.
  - 16K: +32/-0 (b4), +30/-0 (b8).
  - 32K: +37/-0 for both budgets.
- **b8 against b4.**
  - passkey: 16K -2/+0, and identical at 8K and 32K.
  - multikey and vartrack pooled: +16/-16, p=1.
  - So halving the anchors costs nothing measurable.
- **Multikey + vartrack pooled against base.** b4 +29/-12 (p=0.012), b8 +21/-4 (p=0.0009).
  - These are the first significant gains on these tasks. On the earlier seed (kc3) the gain was about +5,
    and not significant.
- **Against ctrl.** b4 +43/-0 and b8 +37/-0 on multikey + vartrack (p < 1e-10). The gain comes from the
  paged needle content, not from fusion itself, although fusion still raises distractor answers (ctrl
  0.60–0.82).
- **Perplexity.** PG19 with fusion in every block, 16K, 4 books: base 15.826, b4 15.811 (gate open on 10.9% of
  token-heads), b8 15.817 (7.8%). Fusion is neutral on ordinary text.

**Throughput** (Tesla T4, fp16, needle-free haystack, median of 3; decode = greedy tokens after the question):

| context | one-shot prefill | blocks of 256 | + anchors (b8) | + fusion every block (b8) | decode base / fused b8 |
|---|---|---|---|---|---|
| 4K | 1.59 s | 1.72 s | 2.39 s | 2.63 s | 63 / 89 ms/token |
| 8K | 3.22 s | 3.40 s | 5.06 s | 5.71 s | 64 / 97 ms/token |
| 16K | 6.67 s | 6.77 s | 10.05 s | 11.59 s | 64 / 98 ms/token |
| 32K | 13.78 s | 13.52 s | 19.82 s | 23.64 s | 64 / 98 ms/token |

Peak GPU memory at 32K:
- one-shot prefill 3.85 GB;
- blocks 2.26 GB;
- b8 pager 2.53 GB;
- b4 pager 2.79 GB.

Anchor memory at 32K (all 17 paged layers, fp16):
- b4: 30 anchors per layer, 526 MB with the delta copies, 271 MB state only.
- b8: 15 anchors per layer, 263 MB with the delta copies, 135 MB state only.
- For comparison: the live recurrent state is 24 MB and the weights are 2.19 GB.
- The default "state" readout does not need the delta copies (W), so dropping them halves anchor memory.
- Rough comparison (an estimate, not measured): a transformer of the same width (24 layers, d=2048, full
  multi-head KV) would hold about 6.4 GB of KV cache at 32K.

Overhead:
- **Splitting the prefill into blocks:** free (+1.5% at 16K, -2% at 32K).
- **Taking snapshots:** +47% prefill time, from 6.8 to 10.0 s at 16K.
- **Gated fusion in every block:** another +15%.
- **Decode:** fused decoding is about 1.5x slower (98 against 64 ms/token), independent of context length,
  because routing runs over a fixed number of anchors per layer.
- **Where the overhead comes from:** these are unoptimised Python hooks. Each block and layer computes the
  sketch top-k, does several `.item()` host syncs in `observe`, and routes in fp32. A fused kernel could
  remove most of it.
- **Caveat:** the timings were taken while GPU 1 was running 3 other processes (each limited to one CPU
  thread), so they may be slightly pessimistic.

Interpretation:
- **Recall holds on fresh prompts.** The training-free pager turns this 1.3B GDN model's passkey recall from
  0.07–0.40 into 0.95–1.00 at 8K–32K.
- **32K works.** That is twice the longest context tested before, and 1 anchor per 2K tokens is enough there.
- **New default budget: 1 anchor per 2K tokens.** It gives the same recall as 1 per 1K, half the memory, and
  135 MB at 32K with state-only storage.
- **Multikey and vartrack.** The gains are now significant but small in absolute terms (0.25–0.50), still
  bounded by the base model's key binding.

## Next

- Triggers settled (`budget`): fixed spacing wins; the default budget can drop to 1 anchor per 2K tokens.
- Confirmed on fresh prompts up to 32K, throughput measured (`confirm`, `throughput`). New default: 1 anchor
  per 2K tokens, state-only storage. The 1.3B study is complete. Next: a second (larger, ~7B) model to test
  whether multi-key improves when the base binds keys, and whether its retention window allows sparser
  anchors. Optional engineering: fuse the per-block bookkeeping (sketch top-k, `.item()` syncs) to cut the
  +47% prefill overhead.
- Pin down the sink's cause (cheap): mask the newline / first-block keys instead of dropping the anchor.
- Contrastive key sketches: score a sketch key by surprise times how much it differs from the other
  anchors' keys (and the question's template tokens), so a needle's distinctive word is what gets routed on.
- Adopt the delta readout as the default (free on passkey, small gain on vartrack) and confirm on more seeds.
- Report recall relative to the model's short-context ceiling (multikey ~0.30, vartrack ~0.45) as well as
  absolute; a larger or instruction-tuned base would raise that ceiling.
