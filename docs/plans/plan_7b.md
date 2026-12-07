# Plan: vSSM-Pager on a ~7B model (2026-11-06)

## Goal
Show that the pager recipe settled on the 1.3B model carries over to a larger model with no retuning:
fixed policy at 1 anchor per 2K tokens, mean_nf4_state routing, gate2 margin gate (q0.9, gamma 0.5).
Success means a large passkey gain at 16K/32K over the base model, a no-needle control equal to base,
neutral PG19 perplexity, and overhead in line with the 1.3B numbers.

## Model choice
| candidate | type | size (fp16) | fits | verdict |
|---|---|---|---|---|
| pure Gated DeltaNet 7B | GDN | none | - | no public checkpoint (largest is 1.3B; fla-hub DeltaNet tops out at 2.7B) |
| **fla-hub/rwkv7-7.2B-g0** | RWKV-7: generalised delta rule, matrix state, no attention | 14.4 GB | split over both T4s | **primary** |
| Qwen/Qwen3.5-4B / 9B | hybrid, 3 Gated DeltaNet : 1 full-attention layer | 8 / 18 GB | 4B on one T4 | fallback only |

Why not Qwen3.5: its 8 full-attention layers keep an exact KV cache, so the base model already
solves passkey and there is nothing for the pager to fix. Making it a fair test would mean cutting
attention to a sliding window, which changes the model. That would count as a separate experiment.

RWKV-7 is fully recurrent, and its update S <- S (diag(w) - k^ (a*k^)^T) + v k^T belongs to the same
delta-rule family as Gated DeltaNet. The readout is o = S r. fla runs it natively (fla.models.rwkv7),
so the anchor and readout-fusion machinery transfers. The paper's claim then becomes "delta-rule
recurrent models" instead of "Gated DeltaNet" alone.

## What has to change in the code
1. **Model adapter**:
   - Today `big_probe.install` wraps fla's `gated_deltanet` kernels and hooks the `GatedDeltaNet`
     modules.
   - Add an RWKV-7 path: wrap `chunk_rwkv7` / `fused_*_rwkv7` in `fla.layers.rwkv7`, and map
     r->q, k->k, w->decay, initial/final state to the existing P.init / P.states.
   - Check the state layout (K,V vs V,K) with the existing split-prefill self-test.
2. **Loading**: `device_map` over 2 GPUs (layers 0-15 on GPU 0, 16-31 on GPU 1). Anchors and
   fusion tensors must live on their layer's device. Drop the GDN-specific legacy conversion for
   this model.
3. **Layer groups**:
   - GROUPS (local vs mid/long layers) are hard-coded 1.3B indices.
   - Re-derive them with the existing forgetting-profile / needle-fate probes, then page the
     non-local layers.
4. **Kernel**:
   - One model per kernel (it spans both GPUs), so the 5-process queue does not apply.
   - Stages run in sequence in one process, resumable through pager_metrics.jsonl as now.

## Risks, checked first
- **fp16 on T4**:
  - The T4 has no bf16 support, fp32 does not fit (29 GB), and RWKV checkpoints are bf16-trained.
  - Check fp16 for inf/nan and sane PG19 perplexity on a short context.
  - If fp16 fails, fall back to Qwen3.5-4B with sliding-window attention, or rent one bf16 GPU.
- **fla RWKV-7 kernels on sm75**: Gated DeltaNet kernels ran on the T4, but RWKV-7 kernels are
  untested there.
- **Training context**: g0 may be trained at 4K. The baseline stage measures where base recall falls.

## Stages and estimated cost (2x T4, pipeline split; about 6x the 1.3B compute per token)
| step | what | est. time |
|---|---|---|
| 0 smoke | load, fp16 sanity, kernel self-test, split-prefill equality, one 4K passkey | 20-30 min |
| 1 baseline | passkey 1K-32K, PG19 ppl, training-context check | ~40 min |
| 2 probe | forgetting profile + needle fate, which picks the paged layers | ~1 h |
| 3 calibrate | gate2 thresholds on needle-free PG19 | ~30 min |
| 4 confirm | passkey 8K/16K/32K, multikey 16K, vartrack 16K; b8 only + ctrl; 4 depths x 5 | ~5-6 h |
| 5 ppl + throughput | PG19 16K with fusion; prefill/decode timing at 8K-32K | ~1 h |

The total is about 8-9 GPU hours of the 30 h/week quota, in two or three kernel runs. Each run
stays under Kaggle's 12 h session limit.
Step 0 is a go/no-go gate: if fp16 or the kernels fail, the fallback is chosen before any long run.

## Deliverable
A new "Second model" section in results/summaries/gdn_pager.md with the same tables as the 1.3B confirm run:
accuracy by cell, McNemar against base and ctrl, perplexity, and throughput/memory.
