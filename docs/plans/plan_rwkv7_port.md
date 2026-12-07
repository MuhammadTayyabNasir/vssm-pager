# Plan: the gated pager on RWKV-7 G1j 7.2B (2026-11-11)

## Goal
Show that the training-free recipe settled on the Gated DeltaNet 1.3B rescues a second architecture at 7B scale:
- fixed anchors, 1 per 2K tokens;
- mean_nf4_state routing;
- gate2 margin gate at q0.9.

The test is a real pager that has to find the needle anchor itself, not the oracle. It runs where
RWKV-7 G1j 7.2B forgets (results/summaries/model_screen.md):
- passkey 128K: base 0.20; the oracle anchor in all layers gives 0.75 (+11/-0, p = 0.001) and the
  no-content control 0.00;
- layer probe: the rescue needs layers 0-7, 16-23 and 24-31 together, while 8-15 can be dropped.

Success means all of:
1. passkey 128K clearly above base (McNemar p < 0.05), ideally close to the oracle;
2. a no-needle control at or near base (the gate must block wrong anchors, which hurt badly on RWKV-7);
3. PG19 perplexity at 64K-128K within about 1% of base with fusion always on;
4. overhead comparable to the 1.3B numbers (+47% prefill for anchors, +15% for fusion).

## What carries over unchanged
`big_pager.LayerPager` is architecture-agnostic once its inputs are mapped:

| LayerPager input | Gated DeltaNet 1.3B | RWKV-7 (fla chunk_rwkv7 / fused_mul_recurrent_rwkv7) |
|---|---|---|
| state S (H, V, K) | kernel final state | final state [B, H, K, V] transposed to (H, V, K) |
| query q | q | r (readout o = S^T r, scale 1) |
| key k, value v | k, v | k, v (the write k v^T) |
| log decay la (T, H) | g | w, the per-key log decay, averaged over K |
| write strength b | beta | 1 (RWKV-7 has no scalar write gate; the removal along kk is in the state) |

The following carry over as is:
- `observe`: the sketch keys use the surprise weight ||v - S^T k||;
- `fuse`: routing, margin gate and RMS-matched fusion. The readout is normalised q times S, then RMS-matched,
  so RWKV-7's scale 1 does not matter;
- `PagerRun`, `blockwise` and `answer`;
- the gate calibration logic.

## What has to change
1. **Hook (big_rwkv7.py).**
   - `wrap_kernel` already sees r, w, k, v, kk, a, initial_state and the final state.
   - Add a `P.post_hook(li, o, state, kw)` call like big_probe's, which PagerRun uses to observe and fuse.
   - The token-shift states keep being carried as today. They are not anchored, because the oracle
     rescue came from S alone.
2. **Adapter `features_rwkv7(kw, state)`** returns (k, v, la, b, S0, S_end) in LayerPager's layout. A
   self-test checks it against the float32 reference `ref_rwkv7`: with these inputs, `S_end` must
   equal the reference final state.
3. **Paged layers.** `GROUPS` for RWKV-7 = {0-7, 16-31} (24 of 32), from the round-5 layer probe.
4. **Blocks.** Read blocks of R = 1024 with `fixed_every` 2, i.e. 1 anchor per 2K. At 128K that is 128
   forwards per prompt, against 32 for the 4K segments used so far. The oracle runs give ~613 tok/s;
   expect 10-25% slower from the extra calls.
5. **Devices.** The model is split 16/16 over two T4s. Each layer's anchors live on its own GPU.
   - Anchor memory at 128K, 1/2K: 64 anchors x 24 layers x 0.5 MB (fp16 64 x 64 x 64) = 0.8 GB in all,
     ~0.4 GB per GPU.
   - The W copies (segment deltas) are not needed, since the readout is "state"; skipping them halves
     that.
6. **Gamma.** The oracle was best at 0.6 (0.4: 0.70, 0.6: 0.75), and the 1.3B gate2 used 0.5. Sweep
   0.4 / 0.6 with the gate, and 0.25 without it.

## Risks, checked first
- **Routing has to find the needle anchor in about 64 candidates at 128K.** On the 1.3B there were 8 at 16K.
  - The routing hit rate is logged: is the first anchor after the needle in the top-4?
  - Accuracy is reported with the oracle anchor forced in, to separate routing errors from fusion
    errors.
- **Wrong anchors hurt RWKV-7 much more than the 1.3B.** The no-content control took passkey 128K from
  0.20 to 0.00, and multikey 64K to 0.00-0.15. The gate is the safety mechanism:
  - its false-positive rate on needle-free PG19 is measured before any recall run;
  - the no-needle control is a required condition, not optional.
- **Keys and queries.** r and k come from different projections. RWKV-7 normalises kk, but not
  necessarily k. If the r·k router scores do not separate the needle anchor, the fallbacks are
  key = kk, or routing on the readout norm ||S_i^T r||.
- **fp16 run-to-run drift at 128K** flipped some base answers between identical runs. Every comparison
  stays paired (one prefill, all conditions); the needle-free control needs its own prefill.
- **Quota.** One 128K prompt is about 3.6 min of prefill on 2x T4, so the plan must fit the 30 h/week.

## Stages (new script big_pager_rwkv7.py; one kernel run each, resumable through the jsonl logs)
| step | what | est. GPU time |
|---|---|---|
| 0 selftest | adapter vs float32 reference; blockwise prefill == 4K-segment prefill; LayerPager anchor at the block after the needle == oracle state; fusing a forced oracle anchor through PagerRun reproduces the oracle (passkey 128K, 3 rescued prompts) | 30 min |
| 1 gate_calib | margin scores on 2 needle-free PG19 books at 64K (γ 0, nothing changes): per-layer q0.5 / q0.9 / q0.97 thresholds; share of passkey-question token-heads that clear them | 20 min |
| 2 recall | passkey 128K, n=20, the 20 confirmation prompts. Conditions on one prefill: base, oracle reference, pager ungated γ0.25, pager gate2 q0.9 at γ0.4 and γ0.6, pager q0.97 γ0.6, plus the routing hit rate. Control: the same pager on the needle-free prompt, fused into the real prompt | ~3.5 h |
| 3 ppl | PG19, 2 books x 128K, base vs the chosen gated config fused through the whole prefill | 40 min |
| 4 breadth | multikey 64K (4 and 8 needles, n=20), passkey 96K; anchor spacing 1/2K vs 1/4K at 128K | ~3 h |
| 5 throughput | prefill / decode time and anchor memory at 32K / 64K / 128K, with and without the pager | 30 min |

The total is about 8-9 GPU hours over three kernels:
- steps 0-1 first (a go/no-go gate: if the adapter or the gate is off, stop and fix);
- then step 2;
- then steps 3-5.

The step 2 kernel stays under the 12 h Kaggle session limit, and rows are logged per prompt.

## Decision points
- **After step 0:** if the forced-oracle-anchor condition does not reproduce the oracle (0.75 at γ0.6),
  the adapter or fusion is wrong. Stop.
- **After step 1:** if more than ~10% of needle-free PG19 token-heads clear the q0.9 threshold, or the
  passkey question clears it no more often than text does, the margin gate does not transfer.
  - Try q0.97, then a gate on the readout norm, before step 2.
- **After step 2:**
  - if the pager is far below the oracle and the routing hit rate is low, routing is the bottleneck.
    Next would be key = kk, or routing on the readout norm.
  - if the hit rate is high but the gain is small, it is fusion: try gamma, or W readout.

## Deliverable
A "Second model" section in results/summaries/gdn_pager.md, with the same tables as the 1.3B confirm run:
- accuracy by condition;
- McNemar against base and against the control;
- routing hit rate;
- perplexity;
- throughput and memory.

Raw data goes in results/raw/rwkv7_port_steps/<step>/ and is indexed in DATA.md.
