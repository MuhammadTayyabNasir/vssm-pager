# Baseline: pretrained Gated DeltaNet 1.3B (no paging)

Run 2026-11-02 on a Colab T4 (torch 2.11, fla 0.6.0, transformers 5.21) with `big_baseline.py` v2.
Raw log: `MyDrive/vssm_pager_big/baseline_metrics.jsonl`; plot: `MyDrive/vssm_pager_big/baseline_recall.png`.

Model: [linear-moe-hub/Gated-Deltanet-1.3B](https://huggingface.co/linear-moe-hub/Gated-Deltanet-1.3B):
1.148B params, 24 layers, 4 heads x 256, trained at **2,048 tokens** on 100B SlimPajama tokens. Run in FP16
(matches FP32: mean NLL diff 0.0003). One full recurrent state = 12.0 MB (FP16); an equal-width
Transformer KV cache = 192 KB/token (~3.1 GB at 16K).

Loading note: the checkpoint was saved by fla of Dec 2024 (commit d611adaa6c). Current fla needs two
conversions, both verified against that commit's source: the unused `attn.D` is dropped, and the fused MLP
`gate_proj` (2 x 5632 rows; `gate, up = x.chunk(2, -1)`) is split into `gate_proj` + `up_proj`. After
conversion no weight is missing, and a repeated-sentence sanity check gives NLL 0.051.

fla kernels at head_dim 256 on the T4: chunk kernel matches the PyTorch reference to 8.8e-4 (relative),
fused-recurrent to 1.8e-4.

## Synthetic recall (exact match, n = 20 per cell: 5 depths x 4 seeds; +-~10 points)

| task | 1K | 2K | 4K | 8K | 16K |
|---|---|---|---|---|---|
| passkey | 1.00 | 1.00 | 0.70 | 0.50 | 0.20 |
| multi-key needle (3 distractors) | 0.40 | 0.15 | 0.15 | 0.25 | 0.05 |
| variable tracking (4 hops + distractor chain) | 0.25 | 0.45 | 0.45 | 0.30 | 0.30 |

Passkey by depth (fraction of the context before the needle):

| length | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|
| 4K | 0.50 | 0.00 | 1.00 | 1.00 | 1.00 |
| 8K | 0.00 | 0.00 | 0.50 | 1.00 | 1.00 |
| 16K | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |

Past the 2K training length the model only recalls needles near the end of the context: the classic
recurrent-forgetting pattern that paging targets.

## Long-document perplexity (PG19 test, 8 books)

| context | ppl |
|---|---|
| 2K | 12.40 |
| 4K | 13.23 |
| 8K | 14.13 |
| 16K | 14.12 |

Per-1K-bin perplexity stays between 12.6 and 15.9 out to 16K: no blow-up past the training length, so
perplexity is a stability check here, not the main battleground.

## Speed (batch 1, FP16, after warm-up)

| length | prefill tok/s | decode tok/s | peak VRAM MB |
|---|---|---|---|
| 2K | 2,396 | 21.9 | 2,361 |
| 4K | 2,413 | 21.1 | 2,475 |
| 8K | 2,401 | 22.3 | 2,703 |
| 16K | 2,248 | 21.7 | 3,159 |

Prefill is slow for a 1.15B model on a T4 (likely fla's kernels at head_dim 256 on sm75); not yet profiled.
Peak memory grows only ~0.8 GB from 2K to 16K (activations), versus ~2.7 GB more KV cache for a Transformer.
