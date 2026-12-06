| Configuration | Storage | Passkey 16K (%) | MQAR 128 (%) | Memory (MB) | Tok/s |
|---|---|---|---|---|---|
| Vanilla GDN (no paging) | -- | 47.7 | 63.5 | 0.03 (a) | 375K (b) |
| vSSM-Pager, L2 drift | FP16 GPU | 75.4 | 77.4 | 0.53 | 185K |
| vSSM-Pager, L2 drift | INT8 RAM+disk | 75.0 | -- | 0.36 | 115K |
| vSSM-Pager, L2 drift | INT4 RAM+disk | 74.6 | -- | 0.26 | 108K |
| Transformer KV cache (c) | FP16 GPU | n/m | n/m | 16.12 | n/m |

(a) one recurrent state; (b) unpaged forward at T=8192; (c) analytical KV-cache size, same layer/head dims, no attention model trained. n/m = not measured; -- = not run under offload tiers.
