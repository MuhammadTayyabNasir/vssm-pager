# Pager port to RWKV-7 G1j 7.2B (docs/plans/plan_rwkv7_port.md)

## Steps 0-1: self-test and gate calibration (2026-11-11)
Kaggle 2x T4, kernel vssm-pager-port01 v1, about 35 min. Raw output and code as run: results/raw/rwkv7_port_steps/steps01/.
Code: big_pager_rwkv7 e5154a900b4fb331, big_rwkv7 248391b02eea488d, big_pager 261ef7585c6ef96d (LayerPager).

Setup: 1024-token blocks, 1 anchor per 2K, paged layers {0-7, 16-31}, mean_nf top-4 routing, temperature 0.1.

### Self-test: go
- **Plumbing.** The hooked blockwise prefill matches the plain 4K-segment prefill (max state rel. err
  1.0e-2, fp16). Anchors sit exactly at 2K, 4K, 6K and 8K, and the last one equals the final state
  (1.6e-4).
- **Oracle through the pager.** On 3 passkey-128K prompts that the oracle rescued earlier (layer-probe
  prompts d=0.3/0.7/0.9, i=0), fusing the post-needle state through LayerPager gives text identical to
  big_rwkv7's oracle fusion. So the adapter (state transposed, r as query, k normalised, w as log decay)
  and the fusion are correct.

| prompt | base | oracle (big_rwkv7) | oracle via pager, all layers | oracle via pager, paged layers | pager ungated γ0.25 | pager ungated γ0.6 |
|---|---|---|---|---|---|---|
| d=0.3 | 0 | 1 | 1 | 1 | 1 | 0 |
| d=0.7 | 0 | 1 | 1 | 1 | 1 | 1 |
| d=0.9 | 0 | 1 | 1 | 0 | 0 | 0 |

- **Routing finds the needle anchor.** On every prompt, in all 24 paged layers, the first anchor after the
  needle is among the top 4 of 63 anchors. That is a hit rate of 1.00, also on both gate-probe prompts.
  On the 1.3B model routing had 8 candidates; here it has 63 and does not miss.
- **The real pager rescues 2 of 3 without a gate at γ0.25.** Examples:
  - "35026. Here is the sky..." (base: "the combination of the pass and the back");
  - "54363. Remember it." (base: "5436").
- **At γ0.6 without the gate, the other routed anchors leak haystack text** ("the sky is the sun") and
  break answers. That is the gate's job.
- **The d=0.9 prompt needs layers 8-15.** It also failed with the oracle in the paged layers only, which
  matches the layer probe: dropping 8-15 lost this one prompt. Step 2 should also try paging all 32
  layers.

### Gate calibration: go
Margin score = the best older anchor minus the recent context, per token-head. Thresholds are per-layer
quantiles on 2 needle-free PG19 books x 64K, fusing at γ 0 so nothing changes. The question rows are 2
passkey-128K probe prompts, depth 0.1, not the evaluation seeds.

| quantile | mean threshold | PG19 token-heads above (by construction) | passkey-question token-heads above |
|---|---|---|---|
| q0.5 | 0.072 | 50% | 72.5% |
| q0.9 | 0.354 | 10% | 25.5% |
| q0.97 | 0.503 | 3% | 14.4% |
| q0.99 | 0.582 | 1% | 10.0% |

The question clears the gate 2.5x as often as ordinary text at q0.9 and 10x as often at q0.99, so the
margin gate transfers from the 1.3B model. RWKV-7 is hurt by wrong anchors (the no-content control took
passkey 128K to 0.00), so step 2 should favour strict thresholds (q0.97 / q0.99), where text is almost
never fused.

### Proposed step 2 (passkey 128K, n=20, the confirmation seeds; one prefill per prompt)
Conditions:
- base;
- oracle (all layers, γ0.6);
- pager ungated γ0.25;
- pager gated at q0.9 / q0.97 / q0.99 with γ0.6;
- the best gated configuration with all 32 layers paged.

Control: the same pager on the needle-free prompt (its own prefill), fused into the real prompt.

Cost: ~2 x 3.5 min prefill + ~8 short question passes per prompt, so about 3.5 GPU h.

## Step 2: passkey 128K recall with the real pager (2026-11-11): no-go as configured
Run details:
- Kernel vssm-pager-port2 v1, Kaggle 2x T4.
- Code: big_pager_rwkv7 0d8190dab26bfcbd, big_rwkv7 248391b02eea488d.
- Raw output: `results/raw/rwkv7_port_steps/step2/` (jsonl with a `recall_row` per prompt and every output, stdout, kernel log, code as run).
- Prompts: the 20 confirmation seeds (5 depths x 4); 63 anchors per prompt, 1 per 2K; top-4 routing on mean_nf.

All-layer gate calibration (PG19 2 x 64K) matched step 1:
- mean thresholds: q0.9 0.354, q0.97 0.499, q0.99 0.580;
- question token-heads above them: 24.2% / 13.2% / 9.1%.

| condition | layers | acc | vs base (+/-, McNemar p) | of the 11 oracle rescues | fused share | routing hit |
|---|---|---|---|---|---|---|
| base | - | 0.20 | - | - | - | - |
| oracle (post-needle state, γ0.6) | 32 | **0.75** | +11/-0, p=0.001 | 11 | 1.00 | - |
| pager ungated γ0.25 | 24 | 0.30 | +2/-0, p=0.50 | 2 | 1.00 | 1.00 |
| pager gate q0.9 γ0.6 | 24 | **0.35** | +3/-0, p=0.25 | 3 | 0.25 | 1.00 |
| pager gate q0.97 γ0.6 | 24 | 0.25 | +1/-0 | 1 | 0.14 | 1.00 |
| pager gate q0.99 γ0.6 | 24 | 0.25 | +1/-0 | 1 | 0.10 | 1.00 |
| pager gate q0.97 γ0.6 | 32 | 0.20 | +0/-0 | 0 | 0.13 | 1.00 |
| pager gate q0.99 γ0.6 | 32 | 0.20 | +0/-0 | 0 | 0.09 | 1.00 |
| control: ungated γ0.25 | 24 | 0.05 | +0/-3 | - | 1.00 | - |
| control: gate q0.97 γ0.6 | 24 | 0.20 | +0/-0 | - | 0.13 | - |
| control: gate q0.99 γ0.6 | 24 | 0.20 | +0/-0 | - | 0.09 | - |
| control: gate q0.99 γ0.6 | 32 | 0.10 | +0/-2 | - | 0.09 | - |

What the table shows:
- **Routing is not the bottleneck.** The anchor right after the needle is in the top 4 of 63 on 20/20 prompts.
- **Fusion is the bottleneck.** The plan's step 2 decision point says that when the hit rate is high but the gain is small, the problem is fusion. The oracle fuses one clean post-needle state into every token-head. The pager differs in two ways, either of which could explain most of the gap:
  1. **Dilution.** The readout is a softmax mix of 4 anchors (temperature 0.1), not the needle anchor alone.
  2. **Gate coverage.** Even at q0.9 the gate fuses only 25% of question token-heads. The layer probe showed the rescue needs about three quarters of the layers to work together, so partial coverage loses it. Gating all 32 layers did not help either: 0 rescues.
- **The gates are safe.** Controls at q0.97 / q0.99 on 24 layers stay at base (0.20).
- **Ungated fusion of wrong anchors hurts:** the ungated control fell to 0.05, as the oracle-era no-content control predicted.
- **Where the gains are.** Rescues are concentrated at depth 0.7-0.9, i.e. needles near the question. Shallow needles (0.1-0.5) are never rescued by any pager condition, although the oracle rescues 7 of them.

### Proposed step 2b (diagnostic, ~2.5 GPU h)
Every condition in 2b runs on the 11 oracle-rescued prompts and is paired:
- **forced needle anchor + gate q0.9:** isolates the cost of the gate;
- **routed top-1, ungated, γ0.6:** isolates the cost of dilution (with routing hit 1.00, top-1 should often be the needle anchor);
- **routed top-1 + gate q0.9;**
- **routed top-4 with a sharper temperature (0.02);**
- the rank and the softmax weight of the needle anchor, logged per question token.

If top-1 ungated gets close to the oracle, the fix is sharper routing plus a coarser gate: one decision per prompt or per layer instead of per token-head.

## Step 2b: fusion diagnostic (2026-11-11): the fix is a per-head gate
Run details:
- Kernels vssm-pager-port2ba / port2bb v1, 10 prompts each, together the same 20 passkey-128K prompts as step 2.
- Code: big_pager_rwkv7 3767970eafab73bc. Gate thresholds are step 2's (`thresholds_step2.json`).
- Raw output: `results/raw/rwkv7_port_steps/step2b/{a,b}/`.
- All conditions use the 24 paged layers at γ0.6. "head" gate: a head is fused at every token if any question token clears the PG19 q-threshold in that head. The decision is made on the question and kept while decoding.

| condition | acc | vs base | vs its control | of 11 oracle rescues | fused share |
|---|---|---|---|---|---|
| base | 0.20 | - | - | - | - |
| oracle | 0.75 | +11/-0, p=0.001 | - | 11 | 1.00 |
| top-4, token-head gate q0.9 (= step 2) | 0.35 | +3/-0 | - | 3 | 0.25 |
| needle anchor forced, ungated | 0.05 | +1/-4 | - | 1 | 1.00 |
| needle anchor forced, token-head gate q0.9 | 0.35 | +3/-0 | - | 3 | 0.25 |
| needle anchor forced, head gate q0.9 | 0.65 | +9/-0, p=0.004 | - | 8 | 0.43 |
| top-1, ungated | 0.05 | +1/-4 | +1/-0 (control 0.00) | 1 | 1.00 |
| top-1, token-head gate q0.9 | 0.35 | +3/-0 | +3/-0 (control 0.20) | 3 | 0.25 |
| **top-1, head gate q0.9** | **0.65** | **+9/-0, p=0.004** | **+10/-0, p=0.002 (control 0.15)** | 8 | 0.43 |
| top-1, head gate q0.99 | 0.40 | +4/-0 | +6/-0, p=0.03 (control 0.10) | 3 | 0.19 |
| top-4, temperature 0.02, ungated | 0.25 | +3/-2 | +5/-0 (control 0.00) | 3 | 1.00 |
| top-4, temperature 0.02, token-head gate q0.9 | 0.35 | +3/-0 | +3/-0 (control 0.20) | 3 | 0.25 |

What the table shows:
- **Routing is perfect.** The needle anchor is rank 1 among 63 in essentially every layer (mean rank-1 share 1.00). Top-1 therefore equals the forced anchor. Under step 2's top-4 at temperature 0.1 it got only 0.42 of the softmax weight, but dilution was not what limited accuracy: the sharper softmax does not help either.
- **The gate's granularity was the bottleneck.** Gating each token-head separately fuses 25% of the question and gives 0.35, whatever the routing. Gating per head, decided on the question, fuses 43% and gives 0.65. That is 8 of the 11 oracle rescues, and it breaks no correct prompt.
- **Some gate is still required.** Ungated fusion of the block-boundary anchor breaks answers (0.05), although the ungated oracle (the exact post-needle state, all 32 layers) does not.
- **Safety.** The head-gate control is 0.15 (-1/+0 against base, n.s.); for q0.99 it is 0.10. Wrong anchors cost a little, far less than ungated fusion of wrong anchors (0.00).
- **Caveat.** The configuration was chosen on these 20 prompts, so step 3c re-tests it on 20 fresh seeds.

New default for RWKV-7: route mean_nf top-1, head gate q0.9, γ0.6, layers {0-7, 16-31}, 1 anchor per 2K.

### Steps 3-5 (running in parallel, two Kaggle GPU slots, kernels vssm-pager-port3*)
- Code: big_pager_rwkv7 a4ea36f29622aede, which adds the stages `ppl` and `throughput` and the task / spacing overrides for `diag`.
- Conditions: base, oracle, step-2 reference (top-4 token-head gate q0.9), top-1 head gate q0.9 and q0.97, plus the needle-free control for the head gates.

| kernel | what |
|---|---|
| port3fresha / port3freshb | step 3c: passkey 128K, 20 fresh seeds (i = 4-7) |
| port3ppl | steps 3 + 5: PG19 2 x 128K perplexity with always-on fusion (top-1 head gate q0.9); prefill / decode time and anchor memory at 32K / 64K / 128K |
| port3mk4 / port3mk8 | step 4: multikey 64K, 4 and 8 needles, n=20 |
| port3pk96 | step 4: passkey 96K, n=20 |
| port3sp4k | step 4: passkey 128K with 1 anchor per 4K, the step-2 prompts (paired with step 2b) |

## Steps 3-5 results (2026-11-11/12, kernels vssm-pager-port3*, code a4ea36f29622aede, raw `results/raw/rwkv7_port_steps/step3/<job>/`)
All runs: 24 paged layers, γ0.6, gate thresholds from step 2. "head90" = top-1 routing + head gate at q0.9 (step 2b's fix).

### Step 3c: fresh seeds confirm the fix (passkey 128K, seeds i = 4-7, n=20; kernels port3fresha + port3freshb)
| condition | acc | vs base | vs its control | fused share |
|---|---|---|---|---|
| base | 0.15 | - | - | - |
| oracle | 0.90 | +15/-0, p=0.0001 | - | 1.00 |
| top-4 token-head gate q0.9 (step 2) | 0.40 | +5/-0, p=0.06 | - | 0.25 |
| **top-1 head gate q0.9** | **0.75** | **+12/-0, p=0.0005** | **+11/-0, p=0.001** (control 0.20) | 0.43 |
| top-1 head gate q0.97 | 0.55 | +8/-0, p=0.008 | +9/-0, p=0.004 (control 0.10) | 0.26 |

The configuration chosen in step 2b holds on prompts it was not chosen on. Pooled over the 40 prompts:
- head90 0.70 against base 0.175 (+21/-0);
- the oracle reaches 0.825, so head90 recovers 85% of the oracle's accuracy.

The needle anchor is routing rank 1 on every prompt.

### Step 4: anchor spacing 1 per 4K (passkey 128K, the step-2 prompts, n=20; port3sp4k)
| condition | acc | vs base | vs control |
|---|---|---|---|
| base / oracle | 0.20 / 0.75 | | |
| head90, 1 anchor per 4K | 0.60 | +8/-0, p=0.008 | +8/-0, p=0.008 (control 0.20) |
| head90, 1 anchor per 2K (step 2b, same prompts) | 0.65 | +9/-0 | |

The paired 2K-vs-4K comparison is +1/-0. Halving the anchors costs almost nothing, and anchor memory falls from 960 to 480 MB at 128K.

### Step 4: breadth (port3pk96, port3mk4)
- **Passkey 96K (n=20):** no headroom on these seeds. Base 0.95, every pager condition 1.00, controls 0.90-1.00. The pager does no harm.
- **Multikey 64K, 4 needles (n=20):** no headroom either; base 0.80.
  - Here **the oracle hurts**: 0.25, -11/+0. The ungated post-needle state at γ0.6 turns mid-depth answers into repetition ("the grass is the grass ...").
  - Routing finds the target needle's anchor at rank 1 in only 14% of layers, because the 4 needles share one template.
  - head90 drops to 0.65 (-3), the same as its control (0.65), so the loss comes from fusing wrong anchors, not from the needle.
  - head97 stays at base (0.80; control 0.70).
  - Multikey stays a stated limitation, as on the 1.3B model.
- Multikey 8 needles (port3mk8) is still running.

### Step 3: PG19 perplexity with always-on fusion (2 books x 128K; port3ppl): fails with the head gate
| book | base | head90 | change | fused share of token-heads |
|---|---|---|---|---|
| 1 | 9.235 | 10.072 | +9.1% | 0.49 |
| 2 | 9.902 | 10.504 | +6.1% | 0.46 |

The head gate decides once per call. A prefill block is 1024 tokens, and "any token clears q0.9" is almost always true over 1024 tokens, so half of all text token-heads get fused. On a 20-token question the same rule is selective. The 1.3B model's token-head gate was ppl-neutral, but on RWKV-7 that gate keeps too little for recall.

The fix under test (step 3d, below) is a **windowed gate**: a token-head is fused if its margin score cleared the threshold somewhere in its last W tokens (W = 16 or 64). That makes the decision independent of call length. Thresholds are new per-layer quantiles of that windowed max, calibrated on PG19 books disjoint from the ppl books.

### Step 5: throughput and memory (port3ppl, 2x T4, head90)
| length | prefill base | + anchors | + anchors + fusion | decode ms/token base -> fused | anchor memory (S + sketch) |
|---|---|---|---|---|---|
| 32K | 25 s | 50 s (+96%) | 52 s (+105%) | 177 -> 151 (first run, warm-up) | 240 MB |
| 64K | 51 s | 98 s (+93%) | 107 s (+111%) | 121 -> 155 | 480 MB |
| 128K | 101 s | 196 s (+94%) | 223 s (+122%) | 122 -> 159 (+30%) | 960 MB |

- The overhead is larger than on the 1.3B model (+47% / +15%). The prefill reads 1024-token blocks instead of 4K segments, and every block runs the observe step on 24 layers.
- The code also keeps the W copies (another 768 MB at 128K). They are unused by the state readout and can be dropped.
- With 1 anchor per 4K, anchor memory is 480 MB.

### Step 4: multikey 64K, 8 needles (port3mk8, n=20)
| condition | acc | vs base | fused share |
|---|---|---|---|
| base | 0.65 | | |
| oracle (γ0.6, ungated) | 0.15 | +0/-10, p=0.002 | |
| ref_gate90 (step-2 pager, top-4, token-head gate) | 0.70 | +2/-1 | 0.25 |
| head90 (top-1) | 0.50 | +1/-4, p=0.38 | 0.48 |
| head97 (top-1) | 0.65 | +2/-2 | 0.31 |
| control head90 / head97 | 0.45 / 0.55 | +0/-4 / +0/-2 | |

The same picture as with 4 needles. Base still has most of the answers, the ungated needle state hurts badly, and no pager variant beats base or its control (head97 vs control +4/-2, p=0.69). **Multikey is a limitation on RWKV-7 too.** Several needles share one template, so neither routing nor the readout can pick out the queried one. q0.97 is the safe setting there (no net change).

## Step 3d: windowed gate (2026-11-12, kernels port3winorig / port3winppl / port3winfresh, code 5d3648e891081183)
Raw output: `results/raw/rwkv7_port_steps/step3/{winorig,winppl,winfresh}/`; thresholds in `winppl/pager_rwkv7_out/thresholds_win.json`.
Calibration used PG19 books 3-4 (2 x 64K), disjoint from the ppl books 1-2. It was identical in all three kernels. Mean thresholds of the windowed max:
w16 q0.9/0.97/0.99 = 0.527/0.630/0.694; w64 = 0.584/0.682/0.738 (the token-level q0.9 was 0.354).

### PG19 perplexity, always-on fusion (2 books x 128K)
| config | book 1 | book 2 | mean change | fused share |
|---|---|---|---|---|
| base | 9.235 | 9.902 | | |
| head90 (step 3) | 10.072 (+9.1%) | 10.504 (+6.1%) | +7.6% | 0.47 |
| top1, token-head gate q0.9 | 9.390 (+1.68%) | 10.221 (+3.23%) | +2.5% | 0.14 |
| w16 q0.97 | 9.239 (+0.04%) | 9.987 (+0.86%) | +0.45% | 0.08 |
| w16 q0.99 | 9.234 (-0.01%) | 10.013 (+1.13%) | +0.56% | 0.06 |
| w64 q0.97 | 9.232 (-0.04%) | 9.976 (+0.75%) | +0.36% | 0.08 |
| **w64 q0.99** | **9.198 (-0.41%)** | **9.885 (-0.17%)** | **-0.29%** | 0.06 |

The windowed gate removes the perplexity cost: w64 q0.99 is slightly *better* than base on both books, and every windowed config is within about 1%. The step-2-style token-head gate with top-1 still costs 2.5%.

### Passkey 128K, question-time fusion (n=40 pooled: step-2 prompts i 0-3 + fresh i 4-7)
| condition | step-2 prompts | fresh | pooled | vs base (pooled) | vs control (pooled) | question fused share |
|---|---|---|---|---|---|---|
| base | 0.20 | 0.15 | 0.175 | | | |
| oracle | 0.75 | 0.90 | 0.825 | +26/-0 | | |
| head90 | 0.65 | 0.75 | **0.70** | +21/-0, p=1e-6 | | 0.43 |
| w16 q0.97 | 0.30 | 0.40 | 0.35 | +7/-0, p=0.016 | +5/-0 | 0.13 |
| w16 q0.99 | 0.30 | 0.40 | 0.35 | +7/-0, p=0.016 | +8/-0, p=0.008 | 0.10 |
| w64 q0.97 | 0.30 | 0.40 | 0.35 | +7/-0, p=0.016 | +7/-0, p=0.016 | 0.10 |
| w64 q0.99 | 0.25 | 0.40 | 0.325 | +6/-0, p=0.031 | +7/-0, p=0.016 | 0.08 |
| controls (windowed) | 0.15-0.20 | 0.15-0.25 | 0.15-0.225 | | | |

By depth (pooled, 8 prompts each; 0.1/0.3/0.5/0.7/0.9): base 0/0/0/.25/.63; head90 0/1.00/.75/.88/.88;
w64 q0.99 0/0/0/.75/.88. The windowed gate only rescues near needles. In 15 prompts head90 is right and w64 q0.99 is wrong, all at depths 0.3-0.5.

### What it means
- **There is a trade-off between the two gates.**
  - The windowed gate fixes perplexity (-0.3%), but it keeps only half of the recall gain (0.33 vs 0.70).
  - The per-head gate keeps the recall, but it costs 7.6% perplexity.
- **Why the windowed gate loses recall.** Its thresholds are quantiles of a *maximum over W tokens*, so they are much higher (0.74 vs 0.35). On the question it fuses 8-10% of token-heads against 43% for head90, and the far needles need a fuller readout.
- **Why the per-head gate costs perplexity.** On ordinary text, no length-independent rule with the per-head gate's selectivity exists: over 64 tokens of PG19 some token clears the token-level q0.9 in almost every head.
- **The windowed gate is safe on its own:** significant over base and control, controls at base, perplexity neutral. It is the conservative deployable setting.

## Step 3e: turn-aware gate (2026-11-12/13, kernels port3hyborig / port3hybfresh, code 5b2fc1a5e0fd1263, thresholds_step3e.json 364d3af41202d264)
Raw output: `results/raw/rwkv7_port_steps/step3/{hyborig,hybfresh}/screen/pager_rwkv7_out/`.

A chat system knows where the user's final turn starts, so the two gates can be combined:
- During the whole 128K prefill, the windowed gate (W64, q0.99) is on: anchors are collected and fused block by block. It opens on 9.3% of token-heads.
- On the question turn, the per-head gate (top-1) is used.
- Control: a needle-free prompt prefilled the same way (fused too); its anchors are fused at question time.
- "Prefill-fused base" means the same fused prefill with no question-time fusion. The plain base comes from step 3d on the same prompts.

The perplexity of this setup is the w64 q0.99 row of step 3d (-0.3%), because PG19 has no question turn.

| condition | step-2 prompts | fresh | pooled n=40 | vs prefill-fused base | vs control |
|---|---|---|---|---|---|
| plain base (step 3d) | 0.20 | 0.15 | 0.175 | | |
| prefill-fused base | 0.15 | 0.15 | 0.150 | (vs plain base +2/-3) | |
| **turn-aware, head q0.9** | **0.70** | **0.85** | **0.775** | **+25/-0, p=6e-8** | **+25/-0, p=6e-8** |
| turn-aware, head q0.97 | 0.50 | 0.45 | 0.475 | +13/-0, p=2e-4 | +13/-0 |
| windowed only (w64 q0.99 at the question too) | 0.30 | 0.25 | 0.275 | +5/-0, p=0.06 | |
| control head q0.9 / q0.97 | 0.15 / 0.15 | 0.15 / 0.15 | 0.15 / 0.15 | +1/-1 | |
| for reference: head90 without prefill fusion (step 3d runs) | 0.65 | 0.75 | 0.70 | | |
| for reference: oracle (step 3d runs) | 0.75 | 0.90 | 0.825 | | |

- Turn-aware head90 against plain head90 (same prompts, separate runs): +9/-6 (p=0.61).
- Against the oracle: 7 prompts only the oracle gets, 5 only the pager gets (p=0.77), so the pager is statistically level with the oracle.
- By depth (0.1/0.3/0.5/0.7/0.9), turn-aware head90 scores 0.88/0.63/0.88/0.50/1.00, against 0.00/1.00/0.75/0.88/0.88 for plain head90 and 0.00/0.00/0.00/0.25/0.63 for base.
- With fusion during the prefill, the farthest needles (depth 0.1) are now rescued, which no earlier configuration did. Some 0.3 and 0.7 prompts are lost.

### What it means
- **This is the configuration for the paper.** On RWKV-7 G1j 7.2B at 128K, passkey goes from 0.175 to 0.775, about 94% of the oracle (0.825). It never breaks a prompt the base got right (+25/-0). Its no-needle control stays at base (0.15). PG19 perplexity is unchanged (-0.3%).
- **Fusion during the prefill does no harm.** Alone it leaves recall at base (0.15 vs 0.175, +2/-3), so the step-3d ppl result transfers. It even helps the farthest needles, probably because block-wise fusion keeps re-reading old anchors into the running state.
- **Caveats.**
  - The turn boundary is given to the pager. That is realistic for chat, but it is a piece of side information that the 1.3B setup did not need.
  - q0.97 is about half as effective as q0.9.
  - The paired comparison to the plain conditions crosses runs: fp16 kernels at 128K are not bit-exact, and the plain base matches the prefill-fused base on 35 of 40 prompts.

## Final throughput (2026-11-13, kernel port3tp2, code 9ab8fa1a28a3d9ae, raw `results/raw/rwkv7_port_steps/step3/tp2/`)
Setup: the windowed gate W64 q0.99 (the turn-aware setup's prefill gate), anchors stored without W copies (keep_w false), 2x T4, 32 decode tokens.

| spacing | length | prefill base | + anchors | + anchors + fusion | decode ms/token base -> fused | anchor memory |
|---|---|---|---|---|---|---|
| 2K | 32K | (302 s, first-call warm-up) | 47 s | 51 s | (183 -> 162, warm-up) | 240 MB |
| 2K | 64K | 48 s | 96 s (+99%) | 105 s (+119%) | 126 -> 158 (+25%) | 480 MB |
| 2K | 128K | 96 s | 193 s (+100%) | 220 s (+128%) | 121 -> 163 (+35%) | 960 MB |
| 4K | 32K | 25 s | 48 s (+93%) | 51 s (+107%) | 118 -> 155 (+31%) | 120 MB |
| 4K | 64K | 49 s | 96 s (+98%) | 103 s (+112%) | 122 -> 153 (+25%) | 240 MB |
| 4K | 128K | 97 s | 193 s (+99%) | 211 s (+117%) | 121 -> 156 (+29%) | 480 MB |

- **Memory.** Dropping the W copies removes 768 MB at 128K: 1.73 GB becomes 0.96 GB at 2K spacing, and 0.48 GB at 4K. The live recurrent state plus weights are about 14 GB.
- **Time.** Neither dropping W nor halving the anchors changes prefill time (+99-100% either way).
  - The overhead is the per-block observe step, which runs on 24 layers every 1024 tokens. It computes the surprise sketch (top-16 keys) and does several host syncs. Taking and storing the snapshots costs almost nothing.
  - So the cost is engineering, not the method: a fused kernel, or a sketch computed every few blocks, should remove most of it, as noted for the 1.3B model.
- **Fusion and decode.** Fusion during the prefill adds 12-28%. Decode is 25-35% slower and does not grow with length, because routing is over a fixed number of anchors per layer.
- **Recommended deployment:** 1 anchor per 4K (480 MB at 128K; recall 0.60 vs 0.65 with head90 in step 4). The turn-aware recall at 4K spacing is not yet measured.

## Round 4 (2026-11-15, kernels vssm-pager-r4*, code a03f3637d6a30e8c, raw `results/raw/round04/<job>/`)
Code change: the per-block observe step no longer makes host syncs (`.item()` / `.tolist()`). The fused count is kept on the GPU. A CPU test checked the new step against the old one: same anchors, same fused counts.

### Turn-aware gate on 40 new fresh seeds (passkey 128K, seeds i 8-15, 5 depths; fresh8 + fresh12)
| condition | i 8-11 | i 12-15 | pooled n=40 | vs base | vs control |
|---|---|---|---|---|---|
| base | 0.20 | 0.15 | 0.175 | | |
| **turn-aware, head q0.9** | **0.75** | **0.65** | **0.70** | **+21/-0, p=1e-6** | **+21/-0** |
| turn-aware, head q0.97 | 0.50 | 0.35 | 0.425 | +10/-0, p=0.002 | |
| control head q0.9 | 0.15 | 0.20 | 0.175 | +1/-1 | |

- **The step-3e result holds on unseen seeds:** 0.70 here vs 0.775 there, again with no losses against base.
- Fused share during the prefill: 9.3%, the same as step 3e.

### OPRM rival on passkey 128K (seeds i 0-7, n=40, the step-3e prompts; oprm)
OPRM (training-free) splits the prompt into chunks and prefills each chunk from an empty state. It then keeps the answer whose first token has the lowest entropy.
- Accuracy is **1.00 at 8K chunks and 1.00 at 32K chunks**. It always picks the chunk that holds the needle.
- On the same 40 prompts the turn-aware gate scores 0.775 (step 3e). OPRM gets every prompt the gate misses, so it wins about +9/-0 (cross-run).
- **On single-needle passkey OPRM is clearly better than the pager.** Its cost is one prefill per chunk plus one decode per chunk. It also cannot combine facts that sit in different chunks.

### BABILong qa1, 128k config (n=50, samples 0-49; babia + babib)
| condition | 0-24 | 25-49 | pooled n=50 | vs base |
|---|---|---|---|---|
| base | 0.08 | 0.00 | 0.04 | |
| pager head90 (no prefill fusion) | 0.08 | 0.04 | 0.06 | +1/-0 |
| prefill-fused base | 0.08 | 0.08 | 0.08 | +3/-1 |
| turn-aware head q0.9 | 0.04 | 0.00 | 0.02 | +0/-1 |
| turn-aware head q0.97 | 0.08 | 0.04 | 0.06 | +1/-0 |
| **OPRM 8K chunks** | **0.52** | **0.40** | **0.46** | **+21/-0, p=1e-6** |
| OPRM 32K chunks | 0.36 | 0.20 | 0.28 | +13/-1 |

- **At 128K, RWKV-7 7.2B cannot do BABILong at all (0.04), and the pager does not change that.** The base model does not give a near-miss location. It answers a generic place ("house", "city of New York", "United States"), so the facts are already gone from the state's readout. Pulling one past state back into the question turn does not recover them.
- With q0.9 the turn-aware gate sometimes pushes the answer off-topic (the smoke test showed this too). q0.97 is milder.
- OPRM 8K works because each chunk is short enough for the model. The relevant facts in qa1 usually sit together, so one chunk holds all of them.
- **Honest summary.**
  - The pager rescues passkey-style retrieval of one salient span (0.175 -> 0.70-0.78) at no perplexity cost.
  - It is not a general long-context fix for RWKV-7 at 128K. On a published reasoning-over-facts benchmark it gives nothing.
  - A simple chunking rival beats it on both tasks.
- The 32K runs (b32q1, b32q2, below) test whether the pager helps once the base model can do the task.

### Turn-aware gate at 1 anchor per 4K (passkey 128K, seeds i 0-7, n=40; sp4ka + sp4kb)
| condition | i 0-3 | i 4-7 | pooled n=40 | vs base | vs control |
|---|---|---|---|---|---|
| base | 0.15 | 0.10 | 0.125 | | |
| **turn-aware, head q0.9** | **0.90** | **0.90** | **0.90** | **+31/-0** | **+27/-0** |
| turn-aware, head q0.97 | 0.60 | 0.65 | 0.625 | +20/-0 | |
| control head q0.9 | 0.30 | 0.15 | 0.225 | +4/-0 | |

- **Half the anchors (480 MB at 128K) is not worse. It is the best result so far:** 0.90 vs 0.775 at 2K spacing on the same prompts (step 3e; cross-run).
- One likely reason: with fewer anchors, the top-1 router has fewer wrong candidates to pick.

### Fresh seeds i 16-19 (fresh16)
base 0.15, turn-aware q0.9 0.65 (+10/-0), q0.97 0.45, control 0.20. Pooled over i 8-19 (n=60): 0.683 vs base 0.167.

### Clean throughput with the sync-free observe step (thr, T4, keep_w false)
| length | spacing | base prefill | anchors | anchors + fusion | decode ms/token (base -> pager) | anchor memory |
|---|---|---|---|---|---|---|
| 64K | 2K | 57 s | 59 s (+3%) | 111 s (+94%) | 123 -> 149 | 480 MB |
| 128K | 2K | 114 s | 118 s (+4%) | 235 s (+106%) | 119 -> 151 | 960 MB |
| 32K | 4K | 29 s | 29 s (-1%) | 51 s (+77%) | 119 -> 149 | 120 MB |
| 64K | 4K | 57 s | 59 s (+4%) | 107 s (+87%) | 117 -> 147 | 240 MB |
| 128K | 4K | 114 s | 118 s (+3%) | 223 s (+95%) | 116 -> 149 | 480 MB |

- The first cell (32K, 2K spacing; base 307 s) is the triton warm-up and is dropped.
- **Removing the host syncs fixed the anchor cost: +99% -> +3-4%.** Taking anchors is now almost free.
- Prefill fusion still roughly doubles the prefill (+87-106%). That is the remaining cost: the windowed gate and the routed readout on every block. Decode is +25%.

### BABILong qa1 at 32k (n=50, b32q1) and 64k (samples 0-24, b64a)
| condition | 32k | 64k (n=25) | 128k (n=50) |
|---|---|---|---|
| base | 0.24 | 0.16 | 0.04 |
| pager head90 | 0.20 | 0.20 | 0.06 |
| prefill-fused base | 0.22 | 0.20 | 0.08 |
| turn-aware q0.9 | 0.22 | 0.24 | 0.02 |
| turn-aware q0.97 | 0.22 | 0.20 | 0.06 |
| OPRM 8K | **0.42** (+13/-4 vs base, p=0.049) | 0.36 | **0.46** |
| OPRM 32K | | 0.32 | 0.28 |

- **Even at 32K, where the base model can do some of the task, the pager is neutral** (every pager condition is within 1-3 discordant pairs of base).
- BABILong needs the model to find and reason over facts spread through distractor text. Paging one past state back in does not help with that. The passkey gain is specific to recalling one salient span.
- OPRM 8K beats the turn-aware gate at 32K too (+13/-4 vs +4/-14 pairs).

### Fresh seeds i 20-23 (fresh20) and the pooled unseen-seed total
fresh20: base 0.10, turn-aware q0.9 0.65 (+11/-0), q0.97 0.50, control 0.10.
**Pooled over seeds i 8-23 (n=80 prompts never used for tuning): turn-aware q0.9 0.675 vs base 0.15, +42/-0; vs control +41/-0.**

### BABILong 64k pooled (n=50; b64a + b64b) and qa2 32k (n=50; b32q2)
- qa1 64k: base 0.14, head90 0.20, fbase 0.16, turn-aware q0.9 0.16, q0.97 0.18, **OPRM 8K 0.42**, OPRM 32K 0.24. The pager is neutral. OPRM 8K beats it (+16/-2 vs base).
- qa2 32k (two supporting facts): everything is near floor. Base 0.02, every pager condition 0.02-0.04, OPRM 8K 0.12 (+6/-1, n.s.).

### Fresh seeds i 24-31 (fresh24, fresh28) and the final pooled unseen-seed total (2026-11-16)
| run | base | turn-aware q0.9 | q0.97 | control | q0.9 vs base | q0.9 vs control |
|---|---|---|---|---|---|---|
| fresh24 (i 24-27, n=20) | 0.20 | 0.80 | 0.35 | 0.15 | +12/-0 (p=0.0005) | +13/-0 |
| fresh28 (i 28-31, n=20) | 0.15 | 0.60 | 0.50 | 0.15 | +9/-0 (p=0.004) | +9/-0 |

**Pooled over seeds i 8-31 (n=120 prompts never used for tuning): turn-aware q0.9 0.683 (82/120) vs base 0.158 (19/120), +63/-0; vs control +63/-0.** The control stays at base level in every batch.

### BABILong qa1 16k (b16q1, n=50) and qa3 32k (b32q3, n=50)
- qa1 16k: base 0.42, head90 0.36, fbase 0.40, turn-aware q0.9 0.38, q0.97 0.36, OPRM 8K 0.44. Every pager condition is neutral to slightly negative (+1/-3, +1/-4, n.s.); OPRM is level with base (+8/-7).
- qa3 32k (three supporting facts): base 0.06, head90 0.10, fbase 0.04, turn-aware q0.9 0.10 (+2/-0, n.s.), q0.97 0.08, **OPRM 8K 0.32 (+13/-0 vs base, p=0.0002; beats turn-aware +11/-0, p=0.001)**.
- BABILong qa1 length trend, base / turn-aware q0.9 / OPRM 8K: 16K 0.42/0.38/0.44, 32K 0.24/0.22/0.42, 64K 0.14/0.16/0.42, 128K 0.04/0.02/0.46. The pager is neutral at every length. OPRM holds steady as the context grows, while the base and the pager fall.

### Round 4 complete
All Round 4 jobs on both Kaggle accounts finished 2026-11-16 13:16 (`results/queue_logs/round04_e2.log` ALLDONE). Raw outputs are in `results/raw/round04/<job>/`.

## Round 5 (2026-11-16): OPRM + pager team-up, and OPRM over our own snapshots ("rewind")
Stage `teamup` (big_pager_rwkv7 0ed59e8b2260fa84, `tools/code_history/big_pager_rwkv7.round5_0ed59e8b2260fa84.py`), kernels `vssm-pager-r4t*` on muhammadmobeennasir, queue `tools/kaggle/queue_r5.sh`, raw outputs `results/raw/round05/<job>/`. Chunks / snapshots every 8K tokens, max_new 5, n=50 per task. Conditions: base; pager on the end state (top-1 per-head gate q0.9, and top-3 "combine pages"); OPRM 8K; team-up (OPRM chunks + pager anchors from the whole book); rewind (lowest-entropy answer over the full states kept at each 8K boundary), with and without the pager.

| task | base | pager top-1 | pager top-3 | OPRM 8K | team top-1 | team top-3 | rewind | rewind + pager |
|---|---|---|---|---|---|---|---|---|
| qa3 32k | 0.04 | 0.10 (+3/-0) | 0.10 | **0.32** (+14/-0) | 0.32 (vs OPRM +2/-2) | 0.30 | 0.06 | 0.06 |
| qa2 32k | 0.02 | 0.02 | 0.02 | 0.12 (+6/-1) | 0.12 (vs OPRM +1/-1) | 0.14 (vs OPRM +1/-0) | 0.00 | 0.02 |
| qa1 32k | 0.24 | 0.20 (+1/-3) | 0.20 | **0.42** (+13/-4) | 0.36 (vs OPRM +1/-4) | 0.40 (vs OPRM +2/-3) | 0.16 | 0.24 |
| qa1 64k | 0.14 | 0.18 (+3/-1) | 0.20 (+4/-1) | 0.42 (+16/-2) | **0.48** (+19/-2; vs OPRM +4/-1, p=0.375) | 0.42 (vs OPRM +3/-3) | 0.06 | 0.14 |
| qa1 128k (Round 5b) | 0.04 | 0.04 (+1/-1) | 0.04 | **0.46** (+21/-0) | 0.36 (vs OPRM +2/-7, p=0.18) | 0.36 (vs OPRM +2/-7) | 0.08 | 0.18 |

Any chunk / snapshot right (upper bound of each selection method): qa3 OPRM 0.44, team 0.46 / 0.42, rewind 0.14; qa2 OPRM 0.16, team 0.20 / 0.20, rewind 0.02; qa1 32k OPRM 0.58, team 0.54 / 0.52, rewind 0.18; qa1 64k OPRM 0.66, team 0.62 / 0.56, rewind 0.22.

- **Team-up ties OPRM.** Within an 8K chunk the model barely forgets, so the photos add almost nothing (one or two answers either way).
- **Rewind fails** (0.06 / 0.00), and the snapshots almost never hold the right answer (any-right 0.14 / 0.02). Asking from a full-history state means asking in the long-context regime where the model has already lost the facts. So OPRM's gain comes from **reading short pieces from a clean state**, not from picking the right moment in the book. This is an analysis result for the paper.
- The pager on the end state again gives a small, non-significant gain on qa3 (+3/-0), as in Round 4 (+2/-0).
- **qa1 (one fact), added 19:16:** at 32K the pager hurts slightly (+1/-3) and team-up is a little below OPRM (0.36 vs 0.42, +1/-4). At 64K the pager helps a little (+3/-1, top-3 +4/-1) and team-up top-1 is the best number of the round, 0.48 vs OPRM 0.42 (+4/-1, p=0.375, not significant). Rewind is again worst (0.16 / 0.06; vs OPRM -14 / -19, p≤0.001).
- **Pooled team top-1 vs OPRM over all 200 questions: +8/-8.** Team-up and OPRM are tied; the pager adds nothing reliable on top of OPRM. The 64K result is the only hint that the pager's photos may matter when chunks are read late in a longer book, which would need a 128K run to check.
- **Round 5 complete** (5 jobs, ~7 GPU h on muhammadmobeennasir, all `failed stages: none`).

### Round 5b (2026-11-16/17): qa1 128K check of the 64K team-up hint
Kernels `vssm-pager-r4tq1x128a` / `b` v2 (samples 0-24 / 25-49), same code 0ed59e8b2260fa84, raw `results/raw/round05/tq1x128a_v2/` and `tq1x128b_v2/` (v1 sat QUEUED ~2 h and was cancelled by the user; `results/raw/round05/tq1x128a/` and `tq1x128b/` are a second download of the same v2 results by the watcher). Pooled n=50: base 0.04, pager 0.04, OPRM 0.46 (same as Round 4's 0.46), team top-1 0.36 and top-3 0.36 (both vs OPRM +2/-7), rewind 0.08, rewind + pager 0.18. Any piece right: OPRM 0.74, team 0.64 / 0.64, rewind 0.20.
- **The 64K hint does not hold at 128K: team-up is worse than OPRM** (+2/-7, n.s.). The pager's anchors, now from a 128K book, add noise to the clean 8K reads. Over all 250 BABILong questions, team top-1 vs OPRM is +10/-15.
- The one place the pager helps is on full-history snapshots (rewind 0.08 -> 0.18 with the pager, i.e. exactly the long-context regime it was built for), but that stays far below OPRM.
- Decision: no 256K / 512K runs. Round 5 closes the team-up idea: tie at 32K, hint at 64K, loss at 128K.

## Round 6 (2026-11-17): split the nested question into simple ones, then combine
Stage `split` (big_pager_rwkv7 035eeb6f1f78b66a, `tools/code_history/big_pager_rwkv7.round6_035eeb6f1f78b66a.py`), kernels `justtayyab/vssm-pager-r4sq2a` (samples 0-24) and `muhammadmobeennasir/vssm-pager-r4sq2b` (25-49), raw `results/raw/round06/<job>/`, watcher `tools/kaggle/watch_r6.sh`. BABILong qa2 32k, 8K chunks each read once from an empty state. Per chunk: "copy every sentence that mentions the <object>" (40 tokens, greedy) -> holders = bAbI names in those lines; then "copy every sentence that mentions <holder>" for the last 2 holders. **gather** = copied lines in book order re-read from an empty state + the original question; **chain** = "Where is <latest holder>?" per chunk, latest chunk within 1 nat of the lowest entropy; **OPRM** on the same chunks. Two earlier tries crashed on bugs (moving full states to the CPU; empty string to the tokenizer), ~19 min of the 2nd account.

| n=50 (pooled) | OPRM 8K | gather | chain |
|---|---|---|---|
| accuracy | **0.12** | 0.06 (vs OPRM +1/-4) | 0.04 (+0/-4) |

Diagnostics: a holder was found in 14% of questions; the copied text contained the answer in 8%; OPRM any-chunk-right 16%.
- **Step 1 fails.** The 7.2B model cannot copy the right sentences out of 8K tokens of PG19 text: it invents generic sentences ("The apple is a fruit..."), copies unrelated book text, says "not mentioned", or loops ("Sandra took the milk. Sandra put down the milk. ..."). When it did find the holder the combine step worked (one win over OPRM, #6), so the bottleneck is sub-fact retrieval, not the combining.
- Next version (not run, needs next week's quota): short QA-form sub-questions ("Who took the X? -> The X was taken by ...", then "Where is <name>?"), a repetition penalty, and a final combine that re-reads the sub-questions and their answers (with chunk order) from an empty state.


## Round 7 (2026-11-22): notes + multi-hop (hop loop, entity graph)
Stage `notes` (big_pager_rwkv7 436218001b2f960f), kernels justtayyab/vssm-pager-r4nq2x32, r4nq1x32 and muhammadmobeennasir/vssm-pager-r4nq3x32 (qa2 128K `r4nq2x128` still running), raw `results/raw/round07/<job>/`. 512-token chunks, 2 notes per chunk chosen by native key distinctiveness (NoteBank hop 1), 64-token notes, native-query routing. **nb** = notes replayed after the end state, **nbclean** = notes read from an empty state, **hops** = up to 3 hops looking up names/objects found in the notes, **graph** = notes linked by exact name/object words + book order, latest note per person wins (≤3 per person, ≤16 notes), read from an empty state, **oracle_lex** = upper bound. OPRM 8K is from Round 5 on the same 50 samples (targets match on all 150), paired by `tools/stats/pair_r7.py`.

| BABILong 32K, n=50 | base | NoteBank R4 | hops | **graph** | OPRM 8K | oracle_lex |
|---|---|---|---|---|---|---|
| qa1 (1 fact) | 0.24 | 0.42 | 0.30 | 0.42 | 0.42 | 0.88 |
| qa2 (2 facts) | 0.02 | 0.02 | 0.06 | **0.20** | 0.12 | 0.42 |
| qa3 (3 facts) | 0.04 | 0.16 | 0.12 | **0.38** | 0.32 | 0.42 |

McNemar tests:
- graph vs NoteBank R4: qa2 +10/-1, p=0.012; qa3 +12/-1, p=0.003; qa1 +5/-5.
- graph vs OPRM: qa2 +10/-6, p=0.45; qa3 +8/-5, p=0.58; qa1 +13/-13.
- graph or OPRM right: 0.68 / 0.32 / 0.48.

Notes kept the answer sentences (`graph_has`) in 0.52 / 0.44 / 0.72 of questions.

- **The entity graph is the first method to beat NoteBank's hop 1 significantly on multi-hop** (qa2 and qa3), and the first to score above OPRM on qa2/qa3, though the OPRM gap is not significant at n=50.
- **The free hop loop does not help** (it does not beat NoteBank R4): routing the model's own native query for "Where is X?" picks the wrong notes. What works is linking the notes by exact words and taking the latest fact per person.
- On qa3 the graph reaches 0.38 against an oracle of 0.42, so on this task the graph is near its ceiling.
- qa1: NoteBank, graph and OPRM tie at 0.42; they get different questions right (union 0.68).
- **Caveat for the paper:** the entity words are the bAbI name and object lists, hand-given to the graph, which is a big advantage for BABILong. A fair version needs entities found without a task list (capitalised words or nouns) and a test on RULER / MemoryAgentBench.

### Round 7b (2026-11-22): graph without the bAbI word list (graph_auto)
Code bf750e96849ab547, kernels justtayyab/vssm-pager-r4{gsmoke,ga2x32,ga3x32}, raw `results/raw/round07/<job>/`. graph_auto finds people as capitalised non-stopwords, dropping words in >30% of the book's notes. Things are the question's object. Everything else is the same as graph.
- **qa2 32K, n=50: graph_auto 0.22, graph 0.20, NoteBank R4 0.02, OPRM 0.12.**
  - vs NoteBank: +11/-1, p=0.006.
  - vs OPRM: +10/-5, p=0.30.
  - vs graph: +2/-1.
  - The graph rerun matches Round 7 on all 50 (deterministic).
- Only ~20% of the found "people" are bAbI names; the rest are PG19 names (Bill, Brown) and junk (Illustration, Page). The latest-fact-per-person cap keeps that noise small, so **the gain does not come from the hand-given vocabulary.**
- **qa3 32K** (ga3x32 on muhammadmobeennasir; the justtayyab copy was cancelled while still queued):
  - **graph_auto 0.30**, graph rerun 0.36 (Round 7: 0.38), NoteBank R4 0.16, OPRM 0.32.
  - graph_auto vs NoteBank: +10/-3, p=0.09.
  - graph_auto vs OPRM: +7/-8 (a tie).
  - graph_auto vs Round 7 graph: +3/-7.
  - The graph rerun agrees with Round 7 on 47/50 questions; GPU numerics differ between accounts.
  - Found-agent precision is 0.26.
  - On qa3 the hand-given vocabulary is worth ~0.06-0.08; without it the graph ties OPRM and beats NoteBank only as a trend.
- **qa2 128K (nq2x128, code 436218001b2f960f, muhammadmobeennasir, n=25, 5407 s):**
  - base 0.04, NoteBank R4 0.08, hops 0.12, **graph 0.24**, oracle_lex 0.44.
  - graph vs NoteBank R4 +5/-1, p=0.22.
  - About 486 notes per book.
  - The graph holds its 32K level (0.20) at 4× the length.
  - There is no OPRM run on qa2 128K yet, so no OPRM comparison at this length.
- **OPRM on qa2 128K (Round 7c):**
  - Kernel justtayyab/vssm-pager-r4oq2x128, raw `results/raw/round07/oq2x128/`, n=25 (same samples, 0 target mismatches), 6169 s.
  - base 0.04, **OPRM 8K 0.04**, rewind 0.00.
  - **graph 0.24 vs OPRM +6/-1 (p=0.125).**
  - OPRM collapses on qa2 at 128K: 16 chunks, and no chunk holds both facts. The graph keeps its 32K level, so the graph's advantage grows with length (32K: 0.20 vs 0.12; 128K: 0.24 vs 0.04).

### Round 7d (2026-11-22): reviewer baselines at the same note budget as graph_auto
Code cd266fe613ffdc3c, kernels justtayyab/vssm-pager-r4bsmoke, muhammadmobeennasir/vssm-pager-r4bq2x32 (qa3: bq3x32, also pushed to justtayyab because the 2nd-account copy sat queued), raw `results/raw/round07/<job>/`.

**qa2 32K, n=50:**

| | score | graph_auto vs it |
|---|---|---|
| graph_auto | 0.22 | — |
| graph_rand (no time rule) | 0.18 | +4/-2, p=0.69 |
| bm25 | 0.06 | +10/-2, p=0.039 |
| bm25_prf | 0.10 | +9/-3, p=0.15 |

- The notes each method reads contain the answer in 0.46 / 0.42 / 0.12 / 0.24 of questions (same row order as the table).
- **The graph is not keyword search:** BM25 finds the answer note in only 12% of questions (it never reaches "<person> went to <place>"). Query expansion doubles that but still loses to the graph.
- The time rule helps a little on qa2 (0.22 vs 0.18, n.s.).

**qa3 32K, n=50** (justtayyab bq3x32 v3, raw `results/raw/round07/bq3x32_k1/`):

| | score | graph_auto vs it |
|---|---|---|
| graph_auto | 0.26 | — |
| graph_rand | 0.24 | +6/-5 |
| bm25 | 0.14 | +9/-3, p=0.15 |
| bm25_prf | 0.20 | +9/-6, p=0.61 |

- The notes read contain the answer in 0.68 / 0.56 / 0.24 / 0.64 of questions (same row order).
- **graph_auto is unstable across runs:** 0.26 here vs 0.30 in Round 7b (48/50 answers agree; GPU numerics differ between kernels).
- In this run graph_auto vs NoteBank R4 is +8/-3 and vs OPRM 0.32 is +6/-9.
- **qa3 is the weak spot.** Keyword search with expansion finds the right notes almost as often (0.64 vs 0.68), and the time rule adds nothing measurable (0.26 vs 0.24). qa3 asks "where was X *before* Y", which needs the second-latest location; "keep the latest 3 per person" does not target it. Graph wins clearly only on qa2.

### Round 7e/7f (2026-11-22/23): 128K, more questions and qa3
**qa2 128K, samples 25-49** (muhammadmobeennasir nq2x128b + oq2x128b, code cd266fe613ffdc3c):
- base 0.08, NoteBank R4 0.00, graph 0.20, graph_auto 0.16, bm25_prf 0.00, OPRM 0.04.

**qa2 128K pooled, n=50** (samples 0-49, 0 target mismatches):

| | score | graph vs it |
|---|---|---|
| **graph** | **0.22** | — |
| OPRM 8K | 0.04 | **+10/-1, p=0.012** |
| NoteBank R4 | 0.04 | **+10/-1, p=0.012** |
| base | 0.06 | — |

- **Headline: at 128K the note graph beats both OPRM and NoteBank significantly on 2-fact questions.**
- graph_auto (no word list), only run on 25-49: 0.16 vs OPRM 0.04 (+3/-0).
- Keyword search with expansion scores 0.00 on 25-49 (answer in its notes 4%).

**qa3 128K, samples 0-24** (justtayyab nq3x128):

| | score | vs base |
|---|---|---|
| base | 0.00 | — |
| NoteBank R4 | 0.00 | — |
| **graph** | **0.32** | +8/-0, p=0.008 |
| graph_auto | 0.24 | +6/-0, p=0.031 |
| bm25_prf | 0.16 | — |

- graph_auto vs bm25_prf: +4/-2.
- About 489 notes per book.
- On qa3 the graph keeps its 32K level at 128K, while base and NoteBank drop to 0.
- OPRM qa3 128K: v1 crashed in the rewind part (Triton "cpu tensor" when kept states were moved back to the GPU), so no OPRM number yet. v2 (code 7fa77ebbd93fb773, teamup option `rewind: False`) was pushed 2026-11-23.
- **OPRM qa3 128K** (oq3x128 v2, rewind off, code 7fa77ebbd93fb773, raw `results/raw/round07/oq3x128_v2/`, n=25, 0 target mismatches):
  - base 0.00, **OPRM 0.12** (down from 0.32 at 32K).
  - graph 0.32 vs OPRM +6/-1 (p=0.125).
  - graph_auto 0.24 vs OPRM +4/-1.
  - bm25_prf 0.16 (+4/-3), NoteBank R4 0.00.
  - **OPRM also falls on 3-fact questions at 128K, while the graph holds 0.32.** n=25 is not significant yet.

## Round 8 (2026-11-23)
**8a. BABILong 32K, samples 50-99** (code 7fa77ebbd93fb773; notes on nq2x32c / nq3x32c, OPRM on oq2x32c / oq3x32c; raw `results/raw/round08_21/<job>/`):

| | base | NoteBank R4 | graph | graph_auto | bm25_prf | OPRM |
|---|---|---|---|---|---|---|
| qa2 | 0.08 | 0.06 | 0.24 | 0.28 | 0.16 | 0.16 |
| qa3 | 0.06 | 0.08 | 0.24 | 0.28 | 0.28 | 0.20 |

**Pooled n=100** (samples 0-99, 0 target mismatches; graph_auto for 0-49 from Round 7b ga2x32 / ga3x32_k2):

| | qa2 32K | qa3 32K |
|---|---|---|
| graph | 0.22 | 0.31 |
| graph_auto | **0.25** | 0.29 |
| NoteBank R4 | 0.04 | 0.12 |
| OPRM | 0.14 | 0.26 |
| graph_auto vs NoteBank | **+25/-4, p=0.0001** | **+22/-5, p=0.0015** |
| graph_auto vs OPRM | +22/-11, p=0.080 | +16/-13, p=0.71 |
| graph vs NoteBank | +22/-4, p=0.0005 | +22/-3, p=0.0002 |

- **The graph beats NoteBank significantly on both multi-hop tasks at 32K with 100 questions.**
- At 32K, OPRM is a trend on qa2 and a tie on qa3; at 128K, OPRM collapses (see 7e/7f).
- On qa3 samples 50-99, keyword search with expansion equals graph_auto (0.28), as in Round 7d.

**8b. MemoryAgentBench smoke v1** (code ccab82aa3d6dd5ba, msmoke on both accounts by a duplicate-watcher mistake): every method 0/8.
1. RWKV-7 G1j answered in chat mode ("Assistant: <think>") or restated the question within 10 tokens.
2. NoteBank-style notes keep ~8 of ~30 facts per 512-token chunk, so only 12% of questions had any answer fact in the notes.
3. The graph budget kept the newest notes, not the closest to the question.

v2 (code 29115f58e2c3f32e): every sentence (fact) is a note; graph levels by link distance from the question entities (latest 2 notes per entity, depth 3, budget 32 notes filled closest-first); the answer is forced with "Answer: The answer is". Re-run as msmoke2, then mmh32b / mmh6b / msh32b.

**8c. RWKV-7 G1j 2.9B smoke** (s29smoke): qa2 4K x2: graph 1/2, graph_auto 1/2, base / NoteBank / OPRM 0/2. Full runs s29q2 / s29q3 queued.

**8d. graph_qt smoke** (qsmoke, qa3 4K x2): 0/2 for both graph_auto and graph_qt (too few to judge). gq3x32 queued.

**8e. DeltaNet 1.3B-100B (notes_fla.py):**
- dsmoke and dq1x32 (qa1 32K, n=50 over two workers) ran without errors.
- Scores:

  | base | NoteBank | graph | graph_auto | bm25_prf | OPRM |
  |---|---|---|---|---|---|
  | 0.02 | 0.00 | 0.02 | 0.08 | 0.16 | 0.10 |

- The model cannot answer even from the right notes ("hospital", "middle of the long line"). A 1.3B model trained on 100B tokens with short contexts and no instruction tuning is too weak a reader for BABILong prompts. **Not a usable second architecture; dq23x32 dropped.** A stronger non-RWKV model is needed (e.g. Codestral Mamba-2 7B, which `big_mamba2.py` already loads).
- **MAB smoke v2** (msmoke2, code 29115f58e2c3f32e; multi-hop 6K + 32K rows, 4 questions each): again 0/8 for every method, but now with every fact stored (1,388 / 6,637 notes; the answer is in some note for 8/8).
  - The graph found the right chain at least once (Igor of Kiev -> Olga -> Rodez = the gold answer), but the model's output started ": ... Assistant: <think> Okay," and ran out of tokens. "Answer: The answer is" put RWKV G1 (a chat / reasoning model) into chat mode.
  - The model also answers from real-world knowledge ("United Kingdom", "Vladimir Putin"). FactConsolidation is counterfactual by design (GPT-4o multi-hop 32K = 10%).
  - v3 (code 6607741d48f117dd): RWKV G1 chat format with thinking off ("User: <instruction + pool + question>\n\nAssistant: <think>\n</think>\nThe answer is"). Smoke msmoke3 = multi-hop 32K + single-hop 32K, 8 questions each. The full MAB runs (mmh32b / mmh6b / msh32b) wait until msmoke3 is checked by hand.

### Round 8, finished 2026-11-23 19:15-21:03
**qa3 128K pooled n=50** (samples 0-49; nq3x128 + nq3x128b, OPRM oq3x128 v2 + oq3x128b; 0 target mismatches):

| | score | vs OPRM | vs NoteBank |
|---|---|---|---|
| graph | **0.28** | +11/-4 (p=0.12) | **+14/-0 (p=0.0001)** |
| graph_auto | 0.24 | +9/-4 (p=0.27) | **+12/-0 (p=0.0005)** |
| bm25_prf | 0.14 | +5/-5 | +7/-0 |
| OPRM 8K | 0.14 | — | — |
| NoteBank R4 | 0.00 | — | — |
| base | 0.02 | — | — |

- Samples 25-49 alone: graph 0.24, graph_auto 0.24, OPRM 0.16, NoteBank 0, base 0.04.
- At 128K the graph doubles OPRM on qa3 (not yet significant at n=50) and beats NoteBank and keyword search.

**8c. Second model size, RWKV-7 G1j 2.9B** (s29q2 / s29q3, code 0200ebe5b59a9105 family; notes + OPRM in one notebook; n=50, samples 0-49):

| | base | NoteBank R4 | graph | graph_auto | bm25_prf | OPRM |
|---|---|---|---|---|---|---|
| qa2 32K | 0.08 | 0.10 | 0.14 | **0.16** | 0.06 | 0.08 |
| qa3 32K | 0.06 | 0.08 | **0.26** | 0.16 | 0.16 | 0.10 |

- Paired tests:
  - qa3 graph vs NoteBank: +11/-2, p=0.023.
  - qa3 graph vs OPRM: +12/-4, p=0.077.
  - qa2 graph_auto vs OPRM: +5/-1.
- The ordering seen at 7.2B (graph > NoteBank, OPRM, keywords) holds at 2.9B. Absolute scores are lower, and 2.9B OPRM is much weaker (0.08 / 0.10 vs 0.14 / 0.26 at 7.2B).

**8d. graph_qt (question-aware time cut) fails** (gq3x32, qa3 32K n=50): graph_auto 0.30 vs graph_qt 0.18 (+6/-0 for graph_auto, p=0.031). The answer note is in graph_qt's notes for 0.54 vs 0.68. Cutting the graph at the anchor note drops the facts needed. Dropped; report as a negative ablation.

**8b. MAB smoke v3** (msmoke3, code 6607741d48f117dd, RWKV G1 chat format with thinking off; 32K rows, 8 questions each):
- Single-hop: base 1/8, OPRM 2/8; NoteBank, NoteBank-clean, graph_auto, bm25, bm25_prf all 4/8.
- Multi-hop: 0/8 for every method. The model answers from real-world knowledge ("Vladimir Putin", "Christianity").
- Full runs msh32b, mmh32b, mmh6b (100 questions each) pushed after this check.

### Round 8b: MemoryAgentBench FactConsolidation, full runs (code 6607741d48f117dd; 100 questions each)

| | base | NoteBank R4 (replay) | NoteBank R4 (clean) | **graph_auto** | bm25 | bm25_prf | OPRM 8K |
|---|---|---|---|---|---|---|---|
| single-hop 32K (msh32b) | 0.30 | 0.40 | 0.48 | **0.48** | 0.46 | 0.46 | 0.27 |
| multi-hop 6K (mmh6b) | 0.03 | 0.03 | 0.04 | **0.09** | 0.01 | 0.02 | 0.03 |
| multi-hop 32K (mmh32b) | 0.02 | 0.02 | 0.03 | 0.04 | 0.02 | 0.03 | 0.04 |

**Single-hop 32K:**
- graph_auto vs base +24/-6 (p=0.0014); vs OPRM **+26/-5 (p=0.0002)**; vs NoteBank-replay +17/-9.
- graph_auto equals clean-read NoteBank and keyword search. Expected: one fact needs no links, and every clean-read method finds the answer note (~88%).

**Multi-hop 6K:**
- graph_auto 0.09 vs NoteBank 0.03, OPRM 0.03, base 0.03 (each +9/-3, p=0.15).
- vs bm25 +8/-0 (p=0.008); vs bm25_prf +8/-1 (p=0.039).
- **The only method above the 3% floor.** NoteBank's paper reports 3.0-5.5% on this task. Published long-context LLMs at 32K: GPT-4o 10%, GPT-4o-mini 10%, Claude-3.7-Sonnet 2%.
- The answer note is in graph_auto's selection for only 14% of questions (bm25_prf 32%), so the reader still fails often when it has the chain; counterfactual facts fight the model's prior.

- Multi-hop 32K (mmh32b): the justtayyab copy sat queued about 1 h and shows CANCEL_ACKNOWLEDGED; a copy was pushed to muhammadmobeennasir at ~22:02 (watcher log `results/queue_logs/round08g.log`).

**Multi-hop 32K (mmh32b, muhammadmobeennasir, finished 2026-11-24 02:42, 2544 s; raw `results/raw/round08_21/mmh32b/`):**
- Everything is at the floor: graph_auto 0.04 = OPRM 0.04; the others 0.02-0.03. No difference is significant (graph vs OPRM +3/-3, vs base +3/-1).
- 6,637 notes; the answer is in some note for 96% of questions, but in graph_auto's selection for only 4% (bm25_prf 11%, bm25 6%). Chain recall collapses at 32K: the 32-note budget cannot hold a 3-4 hop chain among ~6.6K facts.
- Reading: on MAB multi-hop the graph helps at 6K (only method above floor) but not at 32K. Paper claim for MAB multi-hop must stay limited to 6K; at 32K this matches published LLMs (GPT-4o 10%, Claude-3.7-Sonnet 2%).

## Round 9 (2026-11-24): BABILong qa3 128K, samples 50-99 -> full n=100
Jobs nq3x128c/oq3x128c (justtayyab, samples 50-74) and nq3x128d/oq3x128d (muhammadmobeennasir, 75-99), code 6607741d48f117dd; raw `results/raw/round08_21/<job>/`.
- 50-74: base 0.04, NoteBank 0.04, graph 0.24, graph_auto 0.32, bm25_prf 0.12, OPRM 0.08.
- 75-99: base 0.00, NoteBank 0.04, graph 0.28, graph_auto 0.28, bm25_prf 0.20, OPRM 0.20.

**qa3 128K, all 100 questions paired** (merged with nq3x128 / oq3x128_v2 = 0-24 and nq3x128b / oq3x128b = 25-49):

| base | NoteBank R4 | bm25_prf | OPRM 8K | graph | **graph_auto** |
|---|---|---|---|---|---|
| 0.02 | 0.02 | 0.15 | 0.14 | 0.27 | **0.27** |

- graph_auto vs OPRM **+21/-8 (p=0.024)**; graph vs OPRM +22/-9 (p=0.029). **Now significant** (was p=0.12 at n=50).
- graph_auto vs bm25_prf +18/-6 (p=0.023); vs NoteBank +26/-1 (p<1e-6).

## Round 10 (2026-11-24/25): links from the model's own features (graph_nf), code bfbcb860f9eee67a
Jobs nfsmoke, nf2x32, nf3x32 (n=50 each), nf3x128a + nf3x128b (qa3 128K, n=50); raw `results/raw/round08_21/<job>/`, watcher log `results/queue_logs/round10.log`. All finished with no failed stages.
- graph_nf: each kept note's text is routed as a query through the native q/k feature votes; keep the latest 2 of the top-8 neighbours, depth 2, cap 16, clean read in book order.
- graph_nf_top: same, but keep the 2 best-voted neighbours (no time rule).

| | NoteBank R4 | **graph_auto** | graph_nf | graph_nf_top | answer note kept (auto / nf / nf_top) |
|---|---|---|---|---|---|
| qa2 32K | 0.02 | **0.20** | 0.08 | 0.10 | 0.46 / 0.30 / 0.20 |
| qa3 32K | 0.14 | **0.30** | 0.20 | 0.22 | 0.68 / 0.54 / 0.44 |
| qa3 128K | 0.00 | **0.22** | 0.12 | 0.20 | 0.44 / 0.24 / 0.26 |

- graph_auto vs graph_nf: +9/-3, +8/-3, +7/-2; pooled over the 150 questions **+24/-8 (p=0.007)**.
- graph_nf still beats NoteBank (qa3 128K +6/-0, p=0.031), and the time rule does not matter for feature links (nf vs nf_top +6/-11 pooled, n.s.).
- **Reading:** the model's own routing features find related notes, but shared names find the answer chain far more often (answer note kept 0.44-0.68 vs 0.24-0.54). **Negative ablation: keep shared-name links as the method; report graph_nf as "native features are not enough to link facts".** The recurrent-specific parts of the claim stay the native-feature note routing plus clean-state replay.

## Round 11 (2026-11-25/26): BABILong qa2 128K -> full n=100, code bfbcb860f9eee67a
Jobs nq2x128c / oq2x128c (samples 50-74), nq2x128d / oq2x128d (75-99), ga2x128a (graph_auto + bm25_prf on 0-24); raw `results/raw/round08_21/<job>/`, log `results/queue_logs/round11.log`. All finished, no failed stages, 0 target mismatches when merged with Round 7e (nq2x128, nq2x128b, oq2x128, oq2x128b).
- 50-74: base 0.08, NoteBank 0.08, graph 0.20, graph_auto 0.16, bm25_prf 0.12, OPRM 0.08.
- 75-99: base 0.00, NoteBank 0.00, graph 0.16, graph_auto 0.08, bm25_prf 0.16, OPRM 0.04.
- 0-24 (ga2x128a): graph_auto 0.32, bm25_prf 0.12.

**qa2 128K, all 100 questions paired:**

| base | NoteBank R4 | OPRM 8K | bm25_prf | graph | **graph_auto** |
|---|---|---|---|---|---|
| 0.05 | 0.04 | 0.05 | 0.10 | 0.20 | **0.18** |

- graph_auto vs OPRM **+17/-4 (p=0.007)**; vs NoteBank **+17/-3 (p=0.003)**; vs base +16/-3 (p=0.004); vs bm25_prf +15/-7 (p=0.13).
- graph vs OPRM **+18/-3 (p=0.0015)**; vs NoteBank +18/-2 (p=0.0004); vs bm25_prf +16/-6 (p=0.053).
- **With qa3 128K (Round 9), both multi-hop tasks at 128K now have n=100 and the graph beats OPRM and NoteBank significantly on both.** Keyword search with expansion is the closest rival (n.s. at 128K).

## Round 12 (2026-11-29, analysed 2026-11-30): second architecture Mamba-Codestral 7B, BABILong qa2/qa3 32K, n=50
Code notes_fla 0d92c87b43a0be5d (`tools/code_history/notes_fla.round12b_0d92c87b43a0be5d.py`; v1 0d90fa48 OOM'd in the OPRM 8K prefill, raw in `results/raw/round08_21/_failed_r12_v1/`). Jobs cm2x32a/cm3x32a (samples 0-24, justtayyab), cm2x32b/cm3x32b (25-49, muhammadmobeennasir); raw `results/raw/round08_21/<job>/screen/pager_rwkv7_out/notes_fla_w0.jsonl`, log `results/queue_logs/round12b.log`. All 4 finished, no failed stages, 50 unique samples per task. Pooled with `tools/stats/pool_r12.py` (exact two-sided McNemar). Mamba path = transformers torch (no mamba_ssm), ~175 s/question, ~129 notes per 32K book.

| Codestral 7B, 32K, n=50 | base | NoteBank R4 | NB clean R4 | OPRM 8K | bm25_prf | graph | **graph_auto** |
|---|---|---|---|---|---|---|---|
| qa2 | 0.02 | 0.02 | 0.02 | 0.00 | 0.04 | 0.04 | **0.06** |
| qa3 | 0.14 | 0.22 | 0.02 | 0.12 | 0.18 | **0.26** | 0.24 |

- **qa2 is at the floor for every method:** graph_auto vs OPRM +3/-0 (p=0.25); vs base / NoteBank +3/-1 (p=0.63). Nothing separates.
- **qa3:** graph_auto vs OPRM +9/-3 (p=0.15), vs base +10/-5 (p=0.30), vs NoteBank +8/-7 (p=1), vs bm25_prf +5/-2 (p=0.45); graph vs OPRM +10/-3 (p=0.092). Only vs NB-clean is significant (+12/-1, p=0.003). Same ordering as RWKV-7 (graph ≥ graph_auto > bm25_prf > OPRM ≈ base), but **not significant at n=50**.
- **Why qa2 fails: the reader stops at hop 1.** Codestral often answers qa2 ("Where is the X?") with the *holder* ("hands of Bill", "possession of Dan") instead of the holder's room. Holder-style answers out of 50: graph 23, graph_auto 19, OPRM 11, base 10, NoteBank 8; on qa3 ~0 for all. The graph does put the holder's facts in front of the model (it answers with the right kind of fact more often), but Codestral does not do the second hop over them. Retrieval reaches the chain; the reader does not compose it. This matches the DeltaNet 1.3B negative (reader too weak) and is a reader-side limit, not a retrieval one.
- **NB clean (the 4 NoteBank notes re-read from an empty state) collapses on qa3 (0.02 vs 0.22 in-state).** For Codestral, 4 hop-1 notes alone are not enough context; the graph's larger linked set (cap 16) read from an empty state recovers (0.24-0.26).
- **The "strong-memory model needs no notes" case does not hold:** Codestral's base is low at 32K (qa2 0.02, qa3 0.14) despite long passkey recall. Multi-hop retrieval at 32K is hard for it as well.
- qa3 answer bias: base says "kitchen" 22/50 (12/50 targets are kitchen), so base 0.14 is partly a prior guess.
- **How to report:** second-architecture check; the method transfers in ordering on qa3 (best of all methods, +9/-3 vs OPRM) but with n=50 it is a trend, not a significant win; qa2 is a floor caused by the reader's hop-2 failure. Do not claim a significant Mamba-2 result. Extending to n=100 (samples 50-99, ~4 more jobs; Round 12 jobs took 1.2-3.7 h each) would be needed for significance on qa3; Codestral at 128K is not worthwhile given the 32K floor on qa2.

## Round 13 (2026-11-30): Codestral qa3 32K extended to n=100
Jobs cm3x32c (samples 50-74, justtayyab) and cm3x32d (75-99, muhammadmobeennasir), same code as Round 12b (notes_fla 0d92c87b). Both finished, no failed stages. Pooled with Round 12's cm3x32a/b: `python tools/stats/pool_r12.py cm3x32a cm3x32b cm3x32c cm3x32d` (exact McNemar). Raw `results/raw/round08_21/<job>/`, log `results/queue_logs/round14.log`.

| Codestral 7B, qa3 32K, n=100 | base | NoteBank R4 | NB clean R4 | OPRM 8K | bm25_prf | graph | **graph_auto** |
|---|---|---|---|---|---|---|---|
| acc | 0.10 | 0.13 | 0.04 | 0.10 | 0.15 | **0.21** | 0.20 |

- **graph_auto vs OPRM +15/-5 (p=0.041); graph vs OPRM +16/-5 (p=0.027); graph vs base +16/-5 (p=0.027).** graph_auto vs base +16/-6 (p=0.053).
- vs NoteBank: graph_auto +14/-7 (p=0.19), graph +13/-5 (p=0.096), not significant. vs bm25_prf: +11/-6 (p=0.33), not significant. graph vs graph_auto +7/-6 (tie).
- Samples 50-99 were harder for every method (base 0.14 at n=50, 0.10 at n=100); the ordering did not change.
- **How to report:** on a second architecture (Mamba-2), graph-guided notes beat OPRM significantly on qa3 32K at n=100. The NoteBank and bm25_prf gaps are trends. qa2 stays at the floor (Round 12, reader-side hop-2 failure).

## Round 14 (2026-11-30, partly done): RULER multi-item 128K + BABILong qa5 128K, RWKV-7 G1j 7.2B
Code big_pager_rwkv7 53f8aa9119d301c7 (`tools/code_history/big_pager_rwkv7.round14_53f8aa9119d301c7.py`). Raw `results/raw/round08_21/<job>/`, log `results/queue_logs/round14.log`.

**Smoke r14smoke (4K, n=2 per task): passed, no failed stages.** At 4K the empty-state readers (nbclean, graph_auto, gather, bm25) often wrote filler numbers ("1, 2, 3, ..." or "1234567") for mv/mq, while in-state base/NoteBank/OPRM read the whole 4K context. n=2 says nothing about accuracy; it only shows the code runs.

**ru128mv (multi-value: 1 key, 4 values; n=25, 11458 s, justtayyab):**

| RULER mv 128K, n=25 | base | NB R4 | NB R8 | NB clean R4 | graph_auto | **gather** | bm25 | OPRM 8K |
|---|---|---|---|---|---|---|---|---|
| score (share of values found) | 0.00 | 0.10 | 0.08 | 0.71 | 0.58 | **0.80** | **0.80** | 0.27 |
| all-found | 0.00 | 0.00 | 0.04 | 0.28 | 0.28 | **0.40** | **0.40** | 0.00 |
| needles in picked notes (all) | - | 0.28 | 0.32 | 0.28 | 0.28 | 0.40 | 0.40 | - |

- **gather all-found vs OPRM +10/-0 (p=0.002); vs base and NoteBank R4 +10/-0 (p=0.002); vs NB R8 +9/-0 (p=0.004).** vs graph_auto / NB clean +3/-0 (p=0.25). **gather = bm25 exactly** (same picks): with one key, the question's rare words (the key) pick the same notes as bm25 at the same budget.
- Ceiling: the note writer kept a needle in 80% of cases (coverage 0.80), which is the gather score. Misses are in the note writer, not the router. The reader got every value it was shown.
- NoteBank in-state (0.10) and base (0.00) fail at 128K; re-reading the same 4 notes from an empty state (NB clean) gives 0.71. **Re-reading notes from an empty state does most of the work; the link rule adds the rest of the coverage.**
- **How to report:** on RULER mv (NoteBank's own benchmark), training-free notes re-read from an empty state beat OPRM and in-state NoteBank significantly. gather does not beat plain bm25 on mv; claim the "notes + empty-state re-read" mechanism, not the link rule.

**All Round 14 jobs finished 2026-11-30 (ALLDONE 15:41), no failed stages.** ru128mq 12141 s (muhammadmobeennasir), ru128mk 9473 s (justtayyab), nq5x128a 5249 s (justtayyab), oq5x128a 6986 s (muhammadmobeennasir).

**RULER 128K, all three tasks (n=25 each, RWKV-7 G1j 7.2B; score = share of values found, all = every value found):**

| task | base | NB R4 | NB R8 | NB clean R4 | graph_auto | **gather** | bm25 | OPRM 8K | coverage |
|---|---|---|---|---|---|---|---|---|---|
| mv score / all | 0.00 / 0.00 | 0.10 / 0.00 | 0.08 / 0.04 | 0.71 / 0.28 | 0.58 / 0.28 | **0.80 / 0.40** | 0.80 / 0.40 | 0.27 / 0.00 | 0.80 |
| mq score / all | 0.01 / 0.00 | 0.11 / 0.00 | 0.10 / 0.00 | 0.62 / 0.08 | 0.60 / 0.16 | **0.77 / 0.32** | 0.72 / 0.28 | 0.26 / 0.00 | 0.77 |
| mk (1 answer) | 0.00 | 0.20 | 0.12 | 0.68 | 0.40 | 0.68 | **0.72** | 0.64 | 0.75 |

- **mq (4 keys, the multi-item case):** gather all-found vs OPRM / base / NB R4 / NB R8 **+8/-0 (p=0.008)**; vs NB clean +6/-0 (p=0.031); vs graph_auto +4/-0 (p=0.125); vs bm25 +1/-0 (p=1). gather and bm25 have all 4 needles in their notes equally often (0.32 each); gather scores 0.77 vs 0.72 and all-found 0.32 vs 0.28, a gap of one question.
- **mk (1 key, 1 value, 3 distractor keys):** gather vs base +17/-0, vs NB R4 +12/-0, vs NB R8 +14/-0 (all p<0.001); vs graph_auto +8/-1 (p=0.039); **vs OPRM +5/-4 (p=1), vs bm25 +0/-1, vs NB clean +1/-1.** With one needle to find, OPRM's chunked prefill works (0.64) and nothing separates.
- **graph_auto is weaker on RULER than on BABILong** (mk 0.40): its capitalised-name links have no names to work with, so it falls back to template words. Expected; gather is the RULER-side rule.
- **Summary for the paper:** on NoteBank's own benchmark at 128K, re-reading routed notes from an empty state lifts NoteBank from ~0.1 to 0.6-0.7, and the rare-word gather rule reaches the note-writer ceiling (coverage 0.75-0.80). It beats OPRM significantly on the multi-item tasks (mv, mq: +10/-0, +8/-0) and ties it on single-needle mk. **gather is not distinguishable from plain bm25 at the same budget** (+0/-0, +1/-0, -1); report it as "a lexical link rule at the same budget as bm25", not as a better retriever. The remaining errors come from the note writer (coverage), not the router or reader.

**BABILong qa5 128K (n=25, paired by sample across nq5x128a and oq5x128a; base agrees in both jobs 25/25; `python tools/stats/pool_r14_qa5.py`):**

| base | NB R4 | NB clean R4 | OPRM 8K | **graph_auto** | bm25_prf |
|---|---|---|---|---|---|
| 0.00 | 0.20 | 0.40 | 0.28 | **0.44** | 0.48 |

- graph_auto vs base +11/-0 (p=0.001), **vs NoteBank R4 +6/-0 (p=0.031)**, vs OPRM +7/-3 (p=0.34), vs NB clean +4/-3, vs bm25_prf +3/-4 (both p=1).
- qa5 (three-argument relations, "who gave X to Y") is mostly single-fact lookup: notes from an empty state (NB clean 0.40) do most of the work. The graph and keyword search tie. graph_auto has the relevant fact in its notes 80% of the time (bm25_prf 88%), but the reader gets only about half of them right.
- **How to report:** qa5 128K is a third BABILong task where graph_auto beats NoteBank significantly and trends above OPRM (n=25, not significant). It ties keyword search. More samples (25-99) would be needed before claiming anything against OPRM.

## Cost table (Round 15, started 2026-11-30)
**Token counts, from the logs we already have** (BABILong qa5 128K, nq5x128a / oq5x128a, n=25; book = 125.4K tokens on average, 488 notes of at most 64 tokens, graph_auto reads 15.5 notes):

| method | once per book | per question | stored besides the state |
|---|---|---|---|
| base | read the book (125K) | question only | nothing |
| NoteBank R4 (in-state) | read + note write (125K) | route (question) + 4 notes (<=256) + question | <=488 notes (<=31K tokens of text + addresses) |
| NB clean / graph_auto / bm25_prf | read + note write (125K) | route + <=16 notes (<=1K) read from an empty state + question | same notes |
| OPRM 8K | nothing reusable | every 8K chunk + question from an empty state (~16 chunks, ~126K+ tokens) | nothing |

- Per question, the notes methods read about 1% of the tokens OPRM reads. The single write pass is shared by every question about the same book; OPRM pays the whole book again for each question.
- Wall time per row (one T4, all conditions in the row; not per method): notes job 210 s (write + base + NB R4 + graph_auto + bm25_prf), OPRM job 279 s (base + OPRM). These do not separate the methods, which is why Round 15 adds a `cost` stage.
**Measured (Round 15, job co2x128, done 2026-12-01 00:11).** Stage `cost`, BABILong qa2 128K, samples 0-5, one Kaggle T4, RWKV-7 G1j 7.2B, cuda-synchronised time per phase, averaged over samples 1-5 (sample 0 = warm-up; it was within 3% anyway). Book = 123.5K tokens, 482 notes. Raw `results/raw/round08_21/co2x128/`; smoke r15smoke (4K) passed.

| method | once per book (s) | per question (s) | tokens read per question | peak GPU GB |
|---|---|---|---|---|
| base | 108.7 (plain read) | 0.8 | question only | 6.9 |
| NoteBank R4 (in-state) | 204.5 (read + note write) | 1.2 (route 0.2 + read 1.0) | 255 | 6.9 |
| NB clean R4 | 204.5 | 1.4 | 314 | 6.9 |
| **graph_auto** | 204.5 | **2.7** (route 0.2 + select <0.1 + read 2.5) | **651** | 7.1 |
| bm25_prf | 204.5 | 4.8 (bm25 ranking on CPU + read) | 658 | 7.1 |
| OPRM 8K | 0 | **135.1** (15-16 chunks) | **124,695** | 7.1 |

Stored per book: RWKV state 34.1 MB (fixed); notes 28.3K tokens = 113 KB of text (23% of the book); note addresses 15.8 MB (fp32 routing keys, 8 layers x heads x 16 dims per note; only needed for routing).

- **Writing notes costs 1.9x a plain read** (204.5 vs 108.7 s), paid once per book.
- **Per question, graph_auto costs 2.7 s vs 135 s for OPRM (50x less) and reads 0.5% of OPRM's tokens.** Total for Q questions on one book: graph_auto 204.5 + 2.7Q, OPRM 135.1Q. **graph_auto is cheaper from the 2nd question on**; one question costs 1.5x OPRM.
- Peak GPU memory is the same for all methods (6.7-7.1 GB, mostly the 7.2B weights): a recurrent state plus text notes adds no GPU memory that grows with length. Notes live on the CPU.
- bm25_prf is slower per question than graph_auto (4.8 vs 2.7 s) because of pure-Python BM25 over 482 notes twice; not optimised, not a method property.
- Sanity: answers in this 6-sample run (base 1, NB 2, graph_auto 2, bm25_prf 2, OPRM 1 of 6) are in line with the qa2 128K results; n=6 is for timing only.


## Round 15 (2026-12-01): BABILong qa5 128K extended to n=100
Jobs nq5x128b/c (samples 25-61 / 62-99, base / NB R4 / graph_auto / bm25_prf) and oq5x128b/c (OPRM 8K), code c1d160a096e19a69 (stages notes/teamup unchanged from Round 14). All finished, no failed stages. Pooled with Round 14's nq5x128a / oq5x128a, paired by sample (base agrees across jobs 100/100): `python tools/stats/pool_r14_qa5.py nq5x128a,nq5x128b,nq5x128c oq5x128a,oq5x128b,oq5x128c`.

| qa5 128K, n=100 | base | NB R4 | NB clean R4 | OPRM 8K | **graph_auto** | bm25_prf |
|---|---|---|---|---|---|---|
| acc | 0.04 | 0.11 | 0.40 | 0.30 | **0.53** | 0.58 |

- **graph_auto vs OPRM +35/-12 (p=0.001); vs NoteBank +43/-1 (p<1e-11); vs NB clean +21/-8 (p=0.024).** vs bm25_prf +12/-17 (p=0.46, tie).
- bm25_prf vs OPRM +41/-13 (p=0.0002).
- **How to report:** qa5 at 128K is the third BABILong task where the graph beats OPRM and NoteBank significantly at n=100 (with qa2 and qa3). On qa5, a lookup with three arguments, keyword search with feedback is as good (no significant difference). The graph's gain over the same notes without links (NB clean) is significant here too.

## Round 16 (2026-12-01/02): BABILong qa1 and qa4 at 128K, n=50 each (pre-specified: graph_auto vs OPRM)
Jobs nq1x128 / oq1x128 (justtayyab), nq4x128 / oq4x128 (muhammadmobeennasir), code 46d5104fbec32952 (qa4 gets its own prompt; qa1 uses the "Where is X?" prompt). All finished, no failed stages; downloaded 2026-12-02 (the laptop was off overnight). Paired by sample (base agrees 50/50 in both): `python tools/stats/pool_r14_qa5.py nq1x128 oq1x128` (and nq4x128 oq4x128).

| 128K, n=50 | base | NB R4 | NB clean R4 | OPRM 8K | graph_auto | bm25_prf |
|---|---|---|---|---|---|---|
| qa1 (single supporting fact) | 0.04 | 0.24 | 0.36 | 0.46 | 0.30 | **0.52** |
| qa4 (two-argument relations) | 0.00 | 0.02 | 0.22 | 0.24 | 0.36 | **0.44** |

- **qa1: the pre-specified contrast goes against us.** graph_auto vs OPRM −6/+14 (p=0.115, not significant); **bm25_prf beats graph_auto +15/−4 (p=0.019)**. graph_auto vs NoteBank +9/−6 (p=0.61).
- **qa4:** graph_auto vs OPRM +12/−6 (p=0.24, not significant); vs NoteBank +17/−0 (p<0.001); bm25_prf vs graph_auto +6/−2 (p=0.29). bm25_prf beats OPRM +14/−4 (p=0.031).
- graph_auto has the answer word in its notes less often than bm25_prf on qa1 (0.30 vs 0.60): for "Where is Mary?" the name links pull in Mary's older moves and other people's notes, and the recency cap crowds out the one needed fact. On a single-fact lookup, expansion is noise.
- **How to report (honest):** the graph helps where the question needs a bridge entity (qa2, qa3) and does not on single-fact (qa1) or relation-lookup (qa4, qa5) tasks, where keyword search with feedback on the same notes is as good or better. The notes + fresh-state re-read (bm25_prf, NB clean) beat NoteBank in-state on every BABILong task. This matches Reviewer 2's M5: report bridge composition and lookup as separate claims.

## Round 17 / 18 partial (2026-12-02 10:52; qa3 128K, n=50 each, all "failed stages: none")
Round 17, rc3x128b (samples 50-99): graph_auto 0.28, bm25_prf 0.16, ga_noseed 0.30, ga_direct 0.10, mf_graph 0.04 (broken writer, see Round 17c), **sent_bm25prf 0.38**, gold 0.98.
- graph_auto vs ga_direct +10/-1 (p=0.012): name expansion helps at matched tokens.
- graph_auto vs ga_noseed +3/-4 (p=1.0): the native seed adds nothing measurable.
- graph_auto vs sent_bm25prf +8/-13 (p=0.38): **sentence-level BM25+PRF with no writer is ahead** at matched tokens (target word in its selection 0.92 vs 0.52).
- graph_auto vs bm25_prf +9/-3 (p=0.15).

Round 18 (samples 0-49; pair with rc3x128a when it lands):
| perturbation | graph_auto | bm25_prf | sent_bm25prf | gold | qonly |
|---|---|---|---|---|---|
| lower (names lower-cased) | 0.06 | 0.22 | 0.34 | 0.98 | 0.02 |
| adj (adjective on objects) | 0.14 | 0.10 | 0.24 | 0.96 | 0.02 |
lower: graph_auto vs bm25_prf +0/-8 (p=0.008), vs sent_bm25prf +1/-15 (p=0.0005). The capitalised-name rule fails when names are lower-cased (note coverage of name sentences reads 0.00 because the diagnostic itself is case-sensitive). The gold reader stays at 0.96-0.98, so the reader is not the problem.

## Round 17 qa3 128K pooled, n=100 (rc3x128a + rc3x128b; `python tools/stats/pool_r17.py rc3x128a,rc3x128b`)
| arm | acc | full gold chain in selection | reader tokens |
|---|---|---|---|
| graph_auto | 0.25 | 0.11 | 801 |
| bm25_prf (same notes) | 0.15 | 0.05 | 799 |
| ga_noseed | 0.23 | 0.11 | 703 |
| ga_direct | 0.13 | 0.00 | 436 (direct hits run out; not budget-matched) |
| mf_graph (broken writer) | 0.04 | 0.00 | 0 |
| **sent_bm25prf (no writer)** | **0.38** | **0.71** | 800 |
| gold / gold minus get | 0.97 / 0.87 | - | - |
- graph_auto vs sent_bm25prf **+11/-24, p=0.041**: sentence-level BM25+PRF beats the graph at matched tokens (pre-specified contrast). Audit: sent_bm25prf's 24 wins have the full chain 19 times; graph's 11 wins only 2 times.
- graph_auto vs ga_direct +15/-3 (p=0.0075), but ga_direct read 436 tokens vs 801, so this is expansion + more tokens, not expansion alone.
- graph_auto vs ga_noseed +6/-4 (p=0.75): no seed credit. graph_auto vs bm25_prf +17/-7 (p=0.064; was p=0.023 in Round 13 on the same samples).
- Diagnosis: native notes cover only 47% of the name sentences, so the chain is rarely in the note bank at all (11%). The bottleneck is the writer's coverage, not the link rule.
- r17csmoke (Round 17c, qa3 4K n=3): failed stages none; gold 1.00, gold_mans 0.33, gold_d 0.33, gold_d_m1 0.00, qonly 0.00. The new gold reads can fail. mf2_graph and mfr_graph store 755 / 713 tokens (native ~814) and find no chain at 4K.

## Round 17 qa2 128K pooled, n=100 (rc2x128a + rc2x128b)
graph_auto 0.18, bm25_prf 0.10, ga_noseed 0.18, ga_direct 0.05 (323 tokens), mf_graph 0.05, **sent_bm25prf 0.44**, gold 1.00, gold minus get 0.63.
- graph_auto vs sent_bm25prf **+10/-36, p=0.0002** (662 vs 660 reader tokens). Full chain in selection: sent_bm25prf 0.85, graph_auto 0.14. Audit: sentence wins with full chain 34/36, graph wins 4/10.
- graph_auto vs ga_direct +13/-0 (p=0.0002; ga_direct reads 323 tokens, not matched); vs ga_noseed +7/-7; vs bm25_prf +15/-7 (p=0.13).

## Round 17c qa3 128K, n=100 (mg3x128; paired with Round 17 by sample)
- Fixed model-free writer: mf2_graph 0.15, random writer mfr_graph 0.14 (+12/-11). Both store ~26,000 tokens (native ~25,000-26,000 in 488 notes). ga_noseed (native writer, same rule) vs mf2_graph +17/-9 (p=0.17); graph_auto vs mf2_graph +18/-8 (p=0.076). Writer credit: not established.
- Gold readers: gold 0.97; minus get 0.87 (+11/-1, p=0.006); minus answer move 0.14 (+83/-0); gold + 20 distractor facts 0.42 (+55/-0 vs gold); distractors minus get 0.27 (+16/-1, p=0.0003). Removing a necessary support impairs the reader, and so do distractor facts: with distractors the reader falls from 0.97 to 0.42.

## Round 18, qa3 128K samples 0-49, paired with rc3x128a (original text)
| perturbation | graph_auto orig -> pert | sent_bm25prf orig -> pert | graph vs sent (perturbed) |
|---|---|---|---|
| lower | 0.22 -> 0.06 (+8/-0, p=0.008) | 0.38 -> 0.34 | +1/-15, p=0.0005 |
| adj | 0.22 -> 0.14 | 0.38 -> 0.24 | +5/-10 |
| para | 0.22 -> 0.22 | 0.38 -> 0.24 (+7/-0, p=0.016) | +5/-6 |
| dist (run 2026-12-05/06) | 0.22 -> 0.22 (+7/-7) | 0.38 -> 0.24 (+9/-2, p=0.065) | +8/-9, p=1.0 |

bm25_prf under dist: 0.14 -> 0.16. Distractor sentences that share names hurt sentence search but not graph_auto.

## Round 17c qa2 128K, n=100 (mg2x128, 2026-12-06; paired with rc2x128a/b, 0 question mismatches)
- mf2_graph 0.06, mfr_graph 0.08 (+6/-8). ga_noseed (native writer, same rule) vs mf2_graph +15/-3 (p=0.0075); graph_auto vs mf2_graph +15/-3 (p=0.0075). Writer credit is established on qa2 but not on qa3 (p=0.17). Both graph arms are still far below sent_bm25prf (0.44).
- Gold readers: gold 1.00, gold_m1 0.63 (+37/-0), gold_mans 0.04 (+96/-0), gold_d 0.67 (+33/-0 vs gold), gold_d_m1 0.37 (+32/-2).

## Round 17d sentence-level graph, 128K, n=100 per task (sg3x128, sg2x128, 2026-12-06). EXPLORATORY: the rule was chosen after seeing Round 17
`python tools/stats/pool_r17d.py qa3 sg3x128 rc3x128a,rc3x128b` (and qa2 with sg2x128,mg2x128 / rc2x128a,rc2x128b). Paired by sample, 0 question mismatches.

| arm | qa3 acc | qa3 tokens | qa3 full chain | qa2 acc | qa2 tokens | qa2 full chain |
|---|---|---|---|---|---|---|
| sg16 (graph rule over sentences, cap 16) | 0.47 | 74 | 0.49 | 0.50 | 49 | 0.59 |
| sb_m16 (sentence BM25+PRF, sg16's tokens) | 0.14 | 72 | 0.05 | 0.19 | 47 | 0.17 |
| sgfill (sg16 + filler, <= 800) | 0.35 | 355 | 1.00 | 0.60 | 170 | 1.00 |
| sb_fill (sentence BM25+PRF, 800) | 0.37 | 798 | 0.70 | 0.40 | 798 | 0.91 |
| sent_bm25prf (Round 17) | 0.38 | 800 | 0.71 | 0.44 | 660 | 0.85 |
| graph_auto (Round 17, native notes) | 0.25 | 801 | 0.11 | 0.18 | 662 | 0.14 |

Paired tests (McNemar):
- At matched tokens: sg16 vs sb_m16 is +38/-5 on qa3 and +40/-9 on qa2 (both p<1e-4).
- Against the Round 17 sentence search at about 10x more tokens: sg16 vs sent_bm25prf is +25/-16 (p=0.21) on qa3 and +26/-20 (p=0.46) on qa2.
- With filler: sgfill vs sent_bm25prf is +9/-12 (p=0.66) on qa3 and +23/-7 (p=0.005) on qa2. sgfill vs sb_fill is +10/-12 on qa3 and +31/-11 (p=0.003) on qa2.
- Against native notes: sg16 vs graph_auto is +32/-10 (p=0.0009) on qa3 and +39/-7 on qa2.

On qa3, sgfill has the full chain 100% of the time but scores below sg16 (+9/-21, p=0.043). The filler sentences act as distractors, which matches the Round 17c gold_d result. Reading: run over sentences rather than native notes, the link rule picks the chain far better than keyword search at equal tokens, and matches 800-token sentence search with about a tenth of the tokens. Not yet confirmed: the rule was designed after Round 17. It depends on capitalised names, and Round 18 "lower" cut graph_auto to 0.06. It needs a held-out sample set and the lowercase perturbation before any claim.

## Round 17e (CONFIRMATORY, 2026-12-06) — held-out questions + lower-cased names
Code 586ecbffffe34cb1. Stats: `python tools/stats/stats_r17e.py` (output `results/raw/round08_21/stats_r17e.txt`).

| job | data | sg16 | sgfill | sb_m16 | sb_fill | gold | qonly | tokens sg16/sgfill/sb_m16/sb_fill | chain sg16/sgfill/sb_m16/sb_fill |
|---|---|---|---|---|---|---|---|---|---|
| sh3x128 | babilong-1k 128k qa3 500-599 | 0.41 | 0.38 | 0.09 | 0.24 | 0.98 | 0.00 | 65/304/64/798 | 0.47/1.00/0.11/0.71 |
| sh2x128 | babilong-1k 128k qa2 500-599 | 0.57 | 0.62 | 0.19 | 0.46 | 1.00 | 0.00 | 43/132/42/798 | 0.70/1.00/0.21/0.93 |
| sl3x128 | babilong 128k qa3 0-99, lower | 0.11 | 0.10 | 0.16 | 0.34 | 0.99 | 0.03 | 40/70/39/798 | 0.00/0.00/0.01/0.70 |
| sl2x128 | babilong 128k qa2 0-99, lower | 0.05 | 0.05 | 0.04 | 0.40 | 1.00 | 0.00 | 28/38/28/798 | 0.00/0.00/0.00/0.91 |

- PRIMARY (pre-registered): held-out sg16 vs sb_m16 qa3 +36/-4 p=1.9e-7, diff +0.32 [0.21, 0.43]; qa2 +48/-10 p=4.5e-7, +0.38 [0.25, 0.51]. Holm over 2 tasks: both rejected -> claim 3 confirmed on held-out bAbI questions.
- Secondary: sgfill vs sb_fill qa3 +23/-9 p=0.020, qa2 +24/-8 p=0.007; sg16 vs sb_fill qa3 +26/-9 p=0.006, qa2 +24/-13 p=0.10; sgfill vs sg16 n.s.
- Robustness (lower vs Round 17d same samples): sg16 qa3 +3/-39, qa2 +0/-45; sgfill +1/-26, +0/-55; sb_fill +2/-5, +4/-4 (unchanged); under lower sgfill loses to sb_fill +2/-26 / +1/-36. The rule needs capitalised names (as predicted).

## Rounds 19 + 20 (2026-12-07; contrasts pre-registered in DATA.md; stats `results/raw/round08_21/stats_r1920.txt`)
- **Round 20, sentence rule on qa1/qa4/qa5 128K.** Primary sg16 vs sb_m16 fails on all three: qa1 0.80 vs 0.94 (+2/-9, p=0.065), qa4 0.66 vs 0.64, qa5 0.88 vs 0.82 (p=0.18). Name links help only on the bridge tasks. Every sentence arm beats NoteBank R4 / NB-clean / graph_auto / OPRM 8K on the same samples (sg16 vs OPRM +21/-4, +23/-2, +59/-1).
- **Round 19, qa2/qa3 128K samples 0-49.** Reset alone: qa3 0.00 -> 0.16 (+8/-0), qa2 0.04 -> 0.06 (+2/-1). Link rule over NB-clean: qa3 +7/-4 (n.s.), qa2 +9/-0 (p=0.004). Intact chain in the whole native bank 0.16 / 0.22, in graph_auto's selection 0.08 / 0.14 (writer loses 78-84%). No gold support in the skipped tail (0/250). Sentence selector 0.32 s per question.
