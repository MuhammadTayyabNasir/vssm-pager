# Baseline: pretrained Gated DeltaNet (no paging)

GPU Tesla T4, torch 2.11.0+cu130, fla 0.6.0, transformers 5.21.0

- chunk_gated_delta_rule: fla ok (rel out 8.8e-04, state 6.4e-04)
- fused_recurrent_gated_delta_rule: fla ok (rel out 1.8e-04, state 2.0e-07)

Model linear-moe-hub/Gated-Deltanet-1.3B: 1.148B params, fp16; one full state 12.0 MB; equal-width Transformer KV cache 192 KB/token

## Long-document perplexity (by position)

| ctx | ppl | by position |
|---|---|---|
| 2048 | 12.40 | 0-1024: 10.5, 1024-2048: 14.6 |
| 4096 | 13.23 | 0-1024: 10.5, 1024-2048: 14.6, 2048-3072: 14.4, 3072-4096: 13.8 |
| 8192 | 14.13 | 0-1024: 10.5, 1024-2048: 14.6, 2048-3072: 14.4, 3072-4096: 13.8, 4096-5120: 14.2, 5120-6144: 15.9, 6144-7168: 15.4, 7168-8192: 14.9 |
| 16384 | 14.12 | 0-1024: 10.5, 1024-2048: 14.6, 2048-3072: 14.4, 3072-4096: 13.8, 4096-5120: 14.2, 5120-6144: 15.9, 6144-7168: 15.4, 7168-8192: 14.9, 8192-9216: 14.3, 9216-10240: 12.8, 10240-11264: 12.6, 11264-12288: 14.6, 12288-13312: 14.7, 13312-14336: 14.9, 14336-15360: 13.4, 15360-16384: 15.8 |

## Synthetic recall (exact match)

| task | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| multikey | 0.40 | 0.15 | 0.15 | 0.25 | 0.05 |
| passkey | 1.00 | 1.00 | 0.70 | 0.50 | 0.20 |
| vartrack | 0.25 | 0.45 | 0.45 | 0.30 | 0.30 |

## Speed (batch 1)

| length | prefill tok/s | decode tok/s | peak VRAM MB |
|---|---|---|---|
| 2048 | 2,396 | 21.9 | 2,361 |
| 4096 | 2,413 | 21.1 | 2,475 |
| 8192 | 2,401 | 22.3 | 2,703 |
| 16384 | 2,248 | 21.7 | 3,159 |
