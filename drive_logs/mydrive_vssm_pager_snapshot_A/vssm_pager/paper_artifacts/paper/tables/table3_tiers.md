| Tier config | Path | Recall (%) | Tok/s (K) | Hits hot/warm/cold | H2D MB | Disk MB |
|---|---|---|---|---|---|---|
| FP16, all GPU | batched | 75.4 | 184.8 | 22/0/0 | 0.00 | 0.00 |
| FP16, all GPU | per-block | 75.0 | 14.0 | 951/0/0 | 0.00 | 0.00 |
| 8 hot / INT8 RAM | batched | 75.0 | 152.9 | 0/22/0 | 0.18 | 0.00 |
| 8 hot / INT8 RAM | per-block | 75.0 | 23.9 | 950/2/0 | 0.01 | 0.00 |
| 4/8, INT8 + disk | batched | 75.0 | 114.8 | 0/1/22 | 0.18 | 0.21 |
| 4/8, INT8 + disk | per-block | 75.0 | 21.5 | 826/124/1 | 1.01 | 0.01 |
| 4/8, INT4 + disk | batched | 74.6 | 107.9 | 0/1/21 | 0.09 | 0.12 |
| 4/8, INT4 + disk | per-block | 74.2 | 20.7 | 825/126/1 | 0.52 | 0.01 |
| 1/1, INT8 + disk | batched | 75.0 | 103.4 | 0/0/22 | 0.18 | 0.22 |
| 1/1, INT8 + disk | per-block | 75.0 | 7.7 | 11/35/905 | 7.58 | 8.77 |
