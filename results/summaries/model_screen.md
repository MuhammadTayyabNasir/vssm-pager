# Second-model screen: which recurrent model forgets without collapsing? (2026-11-06)

RWKV-7 7.2B (results/summaries/rwkv7_first_look.md) gave paging almost nothing to fix. It either remembered (up to 32K) or
collapsed (48K and beyond, where even the oracle anchor scored 0.00). The pager needs a model whose recall
falls at lengths where:
- its perplexity is still flat;
- its wrong answers are still well-formed numbers.

That pattern is forgetting, not breakdown. The Gated DeltaNet 1.3B had it: base passkey was 0.20 at 16K and
the oracle lifted it to 0.97.

`screen_models.py` tests the base model only, with no hooks. Every prompt is prefilled in exact 4K
segments through the model's own recurrent cache. The split check confirms the cache carries all the state.

Measures:
- PG19 perplexity by position up to 48K (2 documents);
- passkey at 4K-48K and multikey (4 needles) at 8K-32K, with 10 prompts per cell at depths 0.1-0.9.

Every miss is classed as one of:
- wrong number (forgetting);
- distractor (another needle's number, so mis-binding);
- no number (refusal, echo or breakdown).

## Round 1 (Kaggle 2x T4, kernel justtayyab/vssm-pager-screen v1, screen_models a0178b5efecfa67c)
Raw output: results/raw/model_screen/round1/.

### DeltaNet 2.7B (fla-hub/delta_net-2.7B-100B; no gate, trained at 2K): collapses
| | 0-4K | 4-8K | 8-12K | 12-16K | 16-20K | 20-48K |
|---|---|---|---|---|---|---|
| PG19 ppl | 13.5 | 23.8 | 66.7 | 165 | 286 | 340-450 |

| cell | ok | wrong number | distractor | no number |
|---|---|---|---|---|
| passkey 4K | 9 | 0 | 0 | 1 |
| passkey 8K | 0 | 0 | 0 | 10 |
| multikey 8K | 2 | 1 | 7 | 0 |
| passkey 16K / 32K / 48K | 0 | 0 | 0 | 10 |
| multikey 16K / 32K | 0 | 0 | 0 | 10 |

The misses read like "the pass key is the pass key is..." at 8K and become punctuation soup by 32K.
Without a forget gate the delta-rule state cannot let go past the training length, and the whole model
breaks down. That is the same failure as RWKV-7 at 48K, only much earlier. Paging cannot fix this.

### RWKV-7 G1j 2.9B and 1.5B (fla-hub/RWKV7-G1j-*-20260831; configured context 16K): remember
| model | PG19 ppl, 4K bins 0-48K | passkey 4K-48K | multikey 8K / 16K / 32K |
|---|---|---|---|
| G1j 2.9B | flat, 10.5-11.9 | 10/10 in every cell | 10 / 10 / 8 (2 distractors, depth 0.5) |
| G1j 1.5B | flat, 11.9-13.8 | 10/10 in every cell | 10 / 10 / 7 (3 distractors, depth 0.5-0.7) |

Even the 1.5B model recalls a single needle perfectly at 48K, three times its configured context, and
its perplexity does not drift. The newer G1 training removed the forgetting window that the pager
needs. The only misses are mis-bindings in the middle of a 32K multikey prompt, which the 1.3B study
found routing cannot fix.

### Round 1 verdict
Neither family qualifies:
- DeltaNet without a forget gate collapses past its training length.
- Modern RWKV-7 does not forget at these lengths.

The model the pager needs sits between the two: a gated recurrence (decay keeps it stable, as with Gated
DeltaNet) trained at short context, so it actually forgets. The Mamba-2 models in round 2 fit that
description:
- scalar per-head decay, which is exactly the gate of Gated DeltaNet without the delta rule;
- mamba2-1.3b and mamba2-2.7b trained at 2K on the Pile, like the GDN 1.3B;
- Mamba-Codestral 7B, trained for long code context.

## Round 2 (kernel justtayyab/vssm-pager-screen2 v3, screen_models 9829a6dad6185264)
Mamba-2 runs through transformers' chunked SSD path (initial states supported, no mamba_ssm). fla must
not be imported for these models: it registers its own Mamba-2, whose torch fallback builds a full L x L
matrix and ran out of memory at 3K tokens (try v1). The split check is exact for all three models
(rel. err 2e-4 to 6e-4).

| model | PG19 ppl 0-4K / 4-8K / 8-12K / 16-20K / 44-48K | passkey 4K / 8K / 16K+ | multikey 8K / 16K+ |
|---|---|---|---|
| mamba2-1.3b (Pile, 2K) | 14.2 / 98.6 / 849 / 6326 / 2266 | 10 / 8 / 0 (all no number) | 2 (5 distractors) / 0 |
| mamba2-2.7b (Pile, 2K) | 16.2 / 10830 / 22015 / 63579 / 230611 | 10 / 0 / 0 | 4 (6 distractors) / 0 |
| Mamba-Codestral 7B | flat, 10.4-13.5 to 48K | 10 / 10 / 10 at 16K, 32K and 48K | 10 / 10 at 16K and 32K |

Raw output: results/raw/model_screen/round2/. Codestral ran at 368 tok/s (split over two T4s, torch SSD path).
Like DeltaNet, the Pile Mamba-2 models collapse past their 2K training
length. A forget gate alone does not prevent that, so Gated DeltaNet's graceful forgetting comes from
its training or architecture as a whole, not just the gate. Codestral, trained for long context,
remembers.

### The pattern so far
Every short-context model collapses, and every long-context model remembers at the lengths tested. A
forgetting window therefore has to be looked for in long-context models, by pushing them past what their
state can hold:
- longer contexts, 64K-128K;
- more needles at once, 8-16 keys, which overflows the state (capacity forgetting).

Round 3 does both, and runs the oracle check automatically wherever base recall turns partial with
well-formed misses.

## Round 3: long contexts and many needles (kernels vssm-pager-sweep v1, vssm-pager-codestral v1)
screen_models c74c0cd27bb1ac22, big_rwkv7 22c83644bd646480. Raw output: results/raw/model_screen/sweep/ and
results/raw/model_screen/codestral/. multikeyN = N needles, 4 if no N is given. Each cell is ok out of 10, with the
miss classes in brackets (w = wrong number, d = distractor, n = no number).

| cell | G1j 1.5B | G1j 2.9B | G1j 7.2B |
|---|---|---|---|
| multikey8 16K | 10 | 10 | - |
| multikey16 16K | 10 | 10 | - |
| multikey8 32K | 9 (1 d) | 9 (1 d) | 9 (1 d) |
| multikey16 32K | 8 (2 d) | 9 (1 d) | 7 (3 d) |
| passkey 64K | 10 | 6 (4 n) | 10 |
| multikey 64K | 4 (1 w, 4 d, 1 n) | 7 (3 d) | - |
| multikey8 64K | 3 (3 w, 3 d, 1 n) | 4 (6 d) | 9 (1 w) |
| passkey 96K | 0 (10 n) | 0 (10 n) | - |
| passkey 128K | 0 (10 n) | 1 (9 n) | 1 (1 w, 8 n) |

PG19 perplexity stays flat to 128K for the 1.5B (8.3-13.7 in every 4K bin) and the 2.9B (7.4-10.9), and to
64K for the 7.2B (11.4-16.6, the last 16K slightly higher).

**The "no number" misses at 96K-128K are not breakdown.** The answers are fluent and on topic, but the key is
gone:
- "the password that allows you to enter the system. It is" (2.9B, 96K)
- "the key that opens the door" (7.2B, 128K)
- near misses such as "51910" for 51913 and "3285819" for 3285810 (7.2B)

This is the forgetting the pager targets. Long-context RWKV-7 has a real window, with the needle faded
while the model still works, at about 64K for multikey and 96K-128K for a single passkey. It is not a
collapse.

### Oracle where the base is partial (chosen automatically, n=10, anchors in all layers)
| model, cell | base | post γ0.25 | post γ0.5 | post γ1 | pre γ0.5 | γ0.25 vs base |
|---|---|---|---|---|---|---|
| 1.5B multikey16 32K | 0.90 | 0.80 | 0.10 | 0.00 | 0.00 | +0 / -1 |
| 1.5B multikey 64K | 0.40 | **0.70** | 0.20 | 0.00 | 0.00 | +3 / -0 |
| 1.5B multikey8 64K | 0.40 | **0.70** | 0.10 | 0.00 | 0.00 | +4 / -1 |
| 2.9B multikey 64K | 0.30 | 0.40 | 0.00 | 0.00 | 0.00 | +3 / -2 |
| 2.9B multikey8 64K | 0.40 | 0.50 | 0.00 | 0.00 | 0.00 | +4 / -3 |

(The oracle prompts use their own seeds, so base differs slightly from the screen table.)

- The post-needle anchor helps in the 64K window: +30 points on the 1.5B, +10 on the 2.9B, where the
  anchor flips answers both ways. The no-content control is always 0.00, so the gain comes from the
  needle's state, not from perturbing the readout.
- As on RWKV-7 g0, γ ≥ 0.5 destroys answers. RWKV-7 tolerates only a light fusion, so the gate, a
  small γ and layer choice matter.
- Passkey 96K/128K was not chosen automatically (base 0-1/10). Round 4 measures the oracle there.

### Mamba-Codestral 7B
| cell | multikey8 16K | multikey16 16K | multikey8 32K | multikey16 32K | passkey 64K | multikey 64K | passkey 128K |
|---|---|---|---|---|---|---|---|
| ok / 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |

PG19 perplexity is flat to 128K (5.2-15.4 per 4K bin). Codestral's state (128 heads x 64 x 128 per layer,
64 layers) holds even 16 needles at 32K and a single passkey at 128K. No cell was partial, so no oracle
ran. Codestral never forgets in the tested range, which makes it a clean negative (about 4.3 GPU h, 383 tok/s).

## Round 4: oracle in G1j's forgetting window
### G1j 7.2B (kernel vssm-pager-oracle7b v1, big_rwkv7 aec4556ddb45ce6c, n=10, raw results/raw/model_screen/oracle7b/)
| cell | base | post γ0.1 | post γ0.25 | post γ0.4 | pre γ0.25 (control) | post γ0.25, upper half only |
|---|---|---|---|---|---|---|
| multikey16 32K | 0.70 | 0.80 | 0.80 | 0.80 | 0.70 | 0.80 |
| passkey 96K | 1.00 | 1.00 | 1.00 | 1.00 | 0.90 | 1.00 |
| **passkey 128K** | **0.20** | 0.30 | **0.60** | **0.70** | **0.00** | 0.10 |

Passkey 128K, each condition against base: γ0.25 +4/-0 (p=0.125), γ0.4 +5/-0 (exact McNemar p=0.06),
control +0/-2, upper half only +1/-2.

- **This is the first clean rescue on a 7B model.** The anchor restores keys the model had partly
  forgotten:
  - "5436. Remember it." becomes "54363";
  - "the key that unlocks the door" becomes "70719";
  - "123456789" becomes "76315".
- The no-content control hurts (0.00). The gain comes from the needle's state, not from perturbing the
  readout.
- Fusion in the upper 16 layers alone does nothing (0.10), so the rescue runs through the lower layers.
  Run 2 tests lower-half-only fusion.
- **RWKV-7 tolerates more fusion in the forgetting window than at collapse.** At 128K, γ0.4 still helps,
  while on g0 at 48K (collapse) even γ0.5 broke answers.
- Confirmation (n=20, γ 0.25/0.4/0.6, control at 0.4, lower half only): kernel vssm-pager-oracle7b2,
  raw results/raw/model_screen/oracle7b2/.

### G1j 1.5B and 2.9B (kernel vssm-pager-oracle2 v1, big_rwkv7 aec4556ddb45ce6c, n=20, raw results/raw/model_screen/oracle2/)
Each condition against base, as wins/losses with exact McNemar p (only p < 0.2 is given). The first 10
prompts of each cell repeat round 3's oracle prompts.

| model, cell | base | post γ0.1 | post γ0.25 | post γ0.4 | pre γ0.25 (control) | γ0.25 lower half | γ0.25 upper half |
|---|---|---|---|---|---|---|---|
| 1.5B multikey 64K | 0.50 | 0.50 | 0.55 (+3/-2) | 0.25 (+1/-6, p=.13) | 0.15 (+0/-7, p=.02) | 0.50 | 0.50 |
| 1.5B multikey8 64K | 0.40 | 0.45 | 0.55 (+4/-1) | 0.20 | 0.10 (+0/-6, p=.03) | 0.40 | 0.50 |
| 1.5B passkey 96K | 0.00 | 0.00 | 0.20 (+4/-0, p=.13) | **0.30 (+6/-0, p=.03)** | 0.00 | 0.05 | 0.00 |
| 1.5B passkey 128K | 0.00 | 0.05 | 0.05 | 0.10 | 0.00 | 0.00 | 0.05 |
| 2.9B multikey 64K | 0.40 | 0.40 | 0.35 | 0.05 (+0/-7, p=.02) | 0.00 (+0/-8, p=.01) | 0.30 | 0.45 |
| 2.9B multikey8 64K | 0.45 | 0.50 | 0.30 | 0.00 (+0/-9, p=.004) | 0.00 (+0/-9, p=.004) | 0.30 | 0.65 (+4/-0, p=.13) |
| 2.9B passkey 96K | 0.05 | 0.10 | 0.10 | 0.05 | 0.00 | 0.10 | 0.05 |
| 2.9B passkey 128K | 0.00 | 0.00 | 0.05 | 0.00 | 0.00 | 0.05 | 0.00 |

- **The small models gain little.**
  - Only the 1.5B at passkey 96K is significant: 0.00 to 0.30 at γ0.4, +6/-0.
  - The +30 points on multikey 64K at n=10 shrank to +5 to +15 at n=20 (n.s.).
  - Where the base is 0.00 at 128K, the exact post-needle state recovers almost nothing (0.05-0.10).
    The needle is no longer readable from these small states even when fused back in.
- **The no-content control hurts significantly** in 4 of 8 cells (up to -9/20). On RWKV-7 any wrong
  anchor does harm, so a real pager needs the gate.
- **Layer halves:**
  - On the 2.9B, multikey8 improves with the upper half only (0.65, +4/-0), while fusing in all layers
    hurts at γ ≥ 0.25.
  - On the 7.2B passkey, the upper half alone did nothing.
  - So the useful layers depend on model and task. Per-layer selection, as the 1.3B probes did, is
    needed before a port.
- **Rescue grows with model size:** the 7.2B gives 0.20 to 0.70 at 128K, against small or no gains for
  the 2.9B and 1.5B.

### G1j 7.2B passkey 128K, confirmation (kernel vssm-pager-oracle7b2 v1, n=20, raw results/raw/model_screen/oracle7b2/)
| condition | acc | vs base (wins / losses, exact McNemar p) |
|---|---|---|
| base | 0.20 | |
| post γ0.25 | 0.50 | +6 / -0, p = 0.031 |
| post γ0.4 | 0.70 | **+10 / -0, p = 0.002** |
| post γ0.6 | **0.75** | **+11 / -0, p = 0.001** |
| pre γ0.4 (control) | 0.00 | +0 / -4 |
| post γ0.4, lower half only | 0.30 | +2 / -0 |

- **Confirmed: the oracle anchor rescues the 7B model from forgetting**, from 0.20 to 0.75. It never
  breaks a correct answer, while the no-content control drives the model to 0.00.
- Neither half of the layers is enough on its own: lower only 0.30 here, upper only 0.10 in run 1. Both
  are needed, as on the 1.3B, where the middle and long-memory layers were complementary.
- In this window γ can be high (0.6 is best so far). At collapse (g0 at 48K) even γ0.5 broke answers.
- Caveat: the first 10 prompts repeat run 1's seeds, but base scored 0/10 on them here against 2/10 in
  run 1. The fp16 kernels are not bit-exact from run to run, and at 128K a key at the edge of forgetting
  can flip. Runs with paired conditions, like this one, are unaffected because every condition shares
  one prefill.

### Mamba-Codestral 7B at 256K (kernel vssm-pager-cod256 v1, big_mamba2 b5e97fb0eb671c7c, n=10, raw results/raw/model_screen/cod256/)
At the user's request the bar went up to 256K (262,120 tokens, about 10 min per prompt, 1.7 GPU h).

| condition | base | post γ0.1 | post γ0.25 | post γ0.5 | pre γ0.25 (control) |
|---|---|---|---|---|---|
| passkey 256K | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

- **Codestral still recalls every key at 256K**, 16x the length where G1j 7.2B forgets. Its 64-layer
  state (128 heads x 64 x 128) holds a single needle at least that far, so there is nothing for a pager
  to rescue in the range a T4 can reach.
- **Fusion is harmless on Mamba-2.** Every condition, including the no-content control, kept 10/10. Only
  the trailing words changed ("The pass key is" instead of "Remember it"). Where RWKV-7 broke under a
  wrong anchor, Mamba-2's scalar-decay readout absorbs it.
- The Mamba-2 wrappers passed their self-test on Kaggle: 64 states [1, 128, 64, 128]; γ = 0 is exact;
  fusing the model's own state changes the logits.

## Round 5: which layers carry the rescue (G1j 7.2B, passkey 128K)
Kernel vssm-pager-layers7b v1, big_rwkv7 7aa6ebe4401381e6, raw results/raw/model_screen/layers7b/, 31 min.

The probe re-ran the 11 prompts that the all-layer anchor rescued in the confirmation run. The post-needle
anchor was fused at γ0.6 into one quarter of the 32 layers at a time (sufficiency), and into all layers
except one quarter (necessity).

| fused into | rescued / 11 |
|---|---|
| none (base) | 0 |
| all 32 layers | **11** |
| only layers 0-7 | 4 |
| only 8-15 | 0 |
| only 16-23 | 0 |
| only 24-31 | 1 |
| all but 0-7 | 2 |
| all but 8-15 | **10** |
| all but 16-23 | 2 |
| all but 24-31 | **0** |

- **Layers 8-15 are not needed.** Dropping them keeps 10/11.
- **Layers 0-7, 16-23 and 24-31 are each necessary and only work together.** Dropping any one of them
  loses the rescue (2, 2 and 0 of 11). No quarter rescues more than 4/11 on its own, and the top
  quarter, whose removal is the most damaging, rescues only 1/11 alone.
- **This differs from the 1.3B Gated DeltaNet.** There the shallow "local" layers could be skipped and
  the middle and long-memory layers did the work. On RWKV-7 the bottom quarter is part of the rescue and
  a middle band (8-15) is not.
- **For the pager port:** page 24 of the 32 layers, {0-7, 16-31}. That saves a quarter of the anchor
  memory and fusion cost with no loss on this task. A finer probe (pairs of layers inside each
  quarter) could trim further.

## Where this leaves the second model
**RWKV-7 G1j 7.2B at 128K is the pager's second model.** It works (fluent text, flat PG19 perplexity),
forgets the needle (passkey 0.20), and the exact post-needle state recovers it (0.75, p = 0.001), with a
harmful no-content control. That reproduces the 1.3B Gated DeltaNet finding on a different
architecture (generalised delta rule, RWKV-7), at 5.5x the size and 64x the context.

Before a full pager port (fixed anchors, routing, gate), the next steps are:
- per-layer selection: done, page layers {0-7, 16-31} (round 5);
- a γ above 0.6;
- multikey at 128K;
- the gate's false-positive rate on needle-free text.
