# How to defend vSSM-Pager

## 1. The one-minute pitch

> Recurrent models like Gated DeltaNet are fast because they squeeze the past into a fixed-size state, but that state overwrites old facts. We keep a trained model untouched and give it a paged memory of its own past states. Snapshots go into GPU, quantized CPU or disk tiers, and a router adds the right ones back at query time. On small models this lifts 16K-gap recall from 48% to 75% using 38× less memory than a KV cache. We found that the obvious "save before the decay gate forgets" trigger is the wrong signal, and we explain why: the delta rule's overwrite, not decay, does most of the forgetting.

## 2. What is new, and how it differs from the closest work

| Work | What it does | Difference from ours |
|---|---|---|
| DART (2608.02032) | Trained attention over Mamba-2 chunk states | We train no backbone weights, place snapshots by content (not fixed chunks), and page anchors across GPU/CPU/disk with INT8/INT4 |
| Log-Linear Attention (2506.04761) | Log-many states on a fixed Fenwick partition, trained | Post-hoc, trigger-based placement, tiered storage |
| LoLA (2505.23666) | Training-free sparse cache of *tokens* for linear attention | We cache *states*; each page has a fixed size no matter how many tokens it covers |
| OPRM (2505.07793) | Training-free; processes input chunks separately, picks the best one | Single pass; we add memory instead of re-chunking the input |
| StateX, Sparse Delta Memory | Enlarge the state (post-)training | No weight changes; complementary |
| FlexGen, vLLM, ShadowKV, KVSwap | Offload or page the *KV cache* | Same systems ideas, applied to *recurrent-state snapshots* |

**Novelty claim, worded safely:**

> To our knowledge, this is the first work to (a) page Gated DeltaNet state snapshots across a quantized GPU/CPU/disk hierarchy without retraining the backbone, (b) compare content-based snapshot triggers at an equal budget, including a forget-gate trigger with a retention lemma, and (c) explain the outcome with an overwrite-versus-decay energy decomposition.

Do not say "first ever memory for SSMs": DART and Log-Linear Attention exist.

The negative result, "the forget trigger does not work, and here is why", is itself a contribution. Present it as a finding, not as a failure.

## 3. Likely questions and honest answers

**Q1. Your models are tiny. Why should anyone care?**
They are. The paper says so in its first limitation. The contribution is a mechanism, a systems design and a diagnostic, each checked under controlled conditions where recall can be measured exactly. The method needs no retraining, so applying it to a pretrained model is the obvious next step. The code has no size-specific parts.

**Q2. Is it really training-free if you fit gates?**
The backbone is frozen. We fit two scalars, one per layer, in 60 steps, so "training-free on the backbone" is the precise wording. With a fixed γ = 0.1 and no fitting at all, perplexity is unchanged, so the method also works with a hand-set gate.

**Q3. Where is the Transformer baseline?**
We did not train one. The 16.12 MB figure is an exact size calculation for an attention model with the same layers and heads. We do not claim anything about its recall or speed: the table says "n/m". Training one is listed as future work.

**Q4. Did you beat DART?**
We did not compare against DART. Our "fixed" policy only mimics uniform spacing. We never claim to beat DART, only that adaptive drift beats uniform spacing at the same budget (+3.4 points on MQ-128, +5.5 on PK-16K).

**Q5. Single seed. Are the differences real?**
At 256 passkey queries the standard error is about 2.9 points. Drift vs fixed (+5.5) and forget vs vanilla on MQ-128 (−4.8) are larger than that. Most other gaps are not, and the paper says so.

**Q6. Why does the forget trigger fail?**
Fig. 2. The trained gates sit at α ≈ 1, so the decay signal is nearly flat. Meanwhile the delta rule erases 82–100% of the state energy through overwrite. Even when α ≤ 0.99 is forced, overwrite still dominates in 7 of 8 heads.

**Q7. Why does paging fail at 2048 pairs?**
Anchors are copies of a state that is already saturated. If the state never held a fact cleanly, no snapshot can hold it either. Paging extends the useful range by a constant factor; it is not a substitute for capacity.

**Q8. Is the batched path exact?**
It computes the same snapshots as the per-block path. Block-boundary states come from an affine prefix scan, and at run time we check them against the kernel's own final state; on a mismatch, the code falls back to the per-block path. A self-test checks that γ = 0 reproduces the unpaged model.

**Q9. What does it cost?**
Throughput drops 2.2× and peak VRAM is about 4× the per-block path. Anchor memory is 0.26–0.53 MB, depending on the tier.

**Q10. Why does INT4 barely hurt?**
Retrieved readouts are RMS-rescaled to the live readout and mixed with weight γ. Small quantization errors in an anchor are therefore damped. Measured cost: 0.8 points.

## 4. Answering "did AI write this?"

- Be transparent. IEEE's policy requires disclosing AI-generated text in the acknowledgments, and the paper does this.
- What you must own:
  - the experimental design decisions;
  - every number, which you can regenerate with `scripts/make_figures.py` from `data/results.json`;
  - the reasoning behind each design choice.
- Before the defense, re-read Sections III–IV and be able to derive equation (1), the RMS match, and the affine scan on a whiteboard.

## 5. Checklist before submission

- [ ] Real author names, affiliations and the GitHub URL in `main.tex`.
- [ ] Check the venue's page limit (the paper is 6 pages now) and its AI-use policy.
- [ ] Optional but strong: 3 seeds for Table II, and one equal-size Transformer run.
- [ ] Re-check any reference that was added after October 2026.
