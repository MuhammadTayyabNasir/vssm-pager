# vSSM-Pager: overview for the instructor (slide material)

**Title:** vSSM-Pager: Tiered Paging of Recurrent State Snapshots for Long-Context Recall in Gated DeltaNet

**Code repository:** `vssm-pager/` (git). Push it to GitHub and paste the URL here and in the paper's "Code and Data Availability" section.

## 1. Problem and idea in three lines

1. Linear-recurrent models such as Gated DeltaNet keep a fixed-size state. Old facts get overwritten, so recall at long range collapses.
2. We save copies of the state ("anchors") during the forward pass. We keep them in a GPU / CPU-INT8 / disk hierarchy and add the readouts of the relevant anchors back into the output.
3. No backbone retraining is needed: only 2 scalar gates are fitted.

## 2. Key results

| Claim | Number | Source |
|---|---|---|
| Passkey recall at 16K gap | 47.7% → 75.0% (drift paging) | Table I/II |
| MQAR at 2× training length | 63.5% → 77.4% | Table II |
| Memory vs KV cache of the same dims | 0.42 MB vs 16.12 MB (38×, analytical) | Table I |
| Best trigger | L2 drift; forget gate is worst on MQ-128 (58.7%) | Table II |
| Why the forget gate fails | overwrite removes 82–100% of state energy | Fig. 2 |
| Speed | batched path 169K tok/s vs 375K unpaged (2.2×); 87× faster than a per-token loop | §VI-D |
| Quantization / disk | INT8 −0.4, INT4 −0.8 recall points; ≥103K tok/s with 1 GPU anchor | Table III, Fig. 3 |
| Language modeling | γ = 0.1: no perplexity change; γ = 0.3: +0.8% | §VI-F |

## 3. Cited papers

### Backbones and linear attention

| # | Paper | Authors (year) | Link | How it relates to us |
|---|---|---|---|---|
| 1 | Gated Delta Networks: Improving Mamba2 with Delta Rule | Yang, Kautz, Hatamizadeh (ICLR 2025) | https://arxiv.org/abs/2412.06464 | Our backbone |
| 2 | Gated DeltaNet-2: Decoupling Erase and Write | Hatamizadeh, Choi, Kautz (2026) | https://arxiv.org/abs/2605.22791 | Newer gating; future work |
| 3 | DART: Decoded Attention over Recurrent States | Xu, Qian, Chen, Wang, Liu (2026) | https://arxiv.org/abs/2608.02032 | Closest: trained attention over chunk states. We are training-free, use adaptive triggers, and add tiering |
| 4 | Log-Linear Attention | Guo, Yang, Goel, Xing, Dao, Kim (ICLR 2026) | https://arxiv.org/abs/2506.04761 | Multiple states on a fixed Fenwick partition, trained |
| 5 | Mamba | Gu, Dao (2023) | https://arxiv.org/abs/2312.00752 | Selective SSM background |
| 6 | Transformers are SSMs (Mamba-2) | Dao, Gu (ICML 2024) | https://arxiv.org/abs/2405.21060 | Decay init for the forced-decay variant |
| 7 | Parallelizing Linear Transformers with the Delta Rule | Yang et al. (NeurIPS 2024) | https://arxiv.org/abs/2406.06484 | Chunked delta-rule kernel |
| 8 | Linear Transformers Are Secretly Fast Weight Programmers | Schlag, Irie, Schmidhuber (ICML 2021) | https://arxiv.org/abs/2102.11174 | Origin of the delta rule in linear attention |
| 9 | Transformers are RNNs | Katharopoulos et al. (ICML 2020) | https://arxiv.org/abs/2006.16236 | Linear attention |
| 10 | Gated Linear Attention | Yang et al. (ICML 2024) | https://arxiv.org/abs/2312.06635 | Gated linear attention |
| 11 | Kimi Linear | Kimi Team (2025) | https://arxiv.org/abs/2510.26692 | Channel-wise gated delta rule in production |
| 12 | Gated KalmaNet | Peng et al. (2025) | https://arxiv.org/abs/2511.21016 | Alternative memory update |
| 13 | Gated Slot Attention | Zhang et al. (NeurIPS 2024) | https://arxiv.org/abs/2409.07146 | Bounded-memory gating |
| 14 | Attention Is All You Need | Vaswani et al. (2017) | https://arxiv.org/abs/1706.03762 | KV-cache baseline concept |
| 15 | FLA library | Yang, Zhang (2024) | https://github.com/fla-org/flash-linear-attention | Kernels we call |

### Recall, length generalization, state capacity

| # | Paper | Authors (year) | Link | How it relates to us |
|---|---|---|---|---|
| 16 | Stuffed Mamba | Chen et al. (2024) | https://arxiv.org/abs/2410.07145 | State collapse and capacity |
| 17 | Overflow Prevention (OPRM) | Ben-Kish et al. (COLM 2025) | https://arxiv.org/abs/2505.07793 | Training-free, but chunks the input instead of saving states |
| 18 | Sparse Delta Memory | Cabannes et al. (2026) | https://arxiv.org/abs/2607.07386 | Bigger sparse state (trained) |
| 19 | StateX | Shen et al. (2025) | https://arxiv.org/abs/2509.22630 | Post-training state expansion |
| 20 | Understanding and Improving Length Generalization in Recurrent Models | Buitrago Ruiz, Gu (2025) | https://arxiv.org/abs/2507.02782 | Why recurrent models fail beyond the training length |
| 21 | DeciMamba | Ben-Kish et al. (2024) | https://arxiv.org/abs/2406.14528 | Length extrapolation |
| 22 | Recall with Reasoning | Ma et al. (EMNLP 2025) | https://arxiv.org/abs/2505.03320 | CoT distillation for Mamba recall |
| 23 | Zoology (MQAR) | Arora et al. (2023) | https://arxiv.org/abs/2312.04927 | Our MQAR task |
| 24 | RULER | Hsieh et al. (2024) | https://arxiv.org/abs/2404.06654 | Multi-key needle tasks |
| 25 | Pointer Sentinel Mixture Models (WikiText) | Merity et al. (2016) | https://arxiv.org/abs/1609.07843 | Perplexity dataset |

### Memory, caching and hybrids

| # | Paper | Authors (year) | Link | How it relates to us |
|---|---|---|---|---|
| 26 | LoLA | McDermott et al. (2025) | https://arxiv.org/abs/2505.23666 | Closest training-free work: caches tokens. We cache states |
| 27 | Artificial Hippocampus Networks | Fang et al. (2025) | https://arxiv.org/abs/2510.07318 | Window plus compressed memory |
| 28 | Hybrid Sparse Attention + Token Eviction | He, Garner (2025) | https://arxiv.org/abs/2510.20787 | Hybrid fix for forgetting |
| 29 | Samba | Ren et al. (2024) | https://arxiv.org/abs/2406.07522 | Hybrid SSM and attention |
| 30 | Titans | Behrouz, Zhong, Mirrokni (2024) | https://arxiv.org/abs/2501.00663 | Learned long-term memory |
| 31 | InfLLM | Xiao et al. (NeurIPS 2024) | https://arxiv.org/abs/2402.04617 | Training-free token-block memory |
| 32 | LongMem | Wang et al. (NeurIPS 2023) | https://arxiv.org/abs/2306.07174 | Retrieval memory |
| 33 | Neurocache | Safaya, Yuret (2024) | https://arxiv.org/abs/2407.02486 | Vector retrieval memory |
| 34 | Landmark Attention | Mohtashami, Jaggi (NeurIPS 2023) | https://arxiv.org/abs/2305.16300 | Passkey task; block retrieval |
| 35 | MemGPT | Packer et al. (2023) | https://arxiv.org/abs/2310.08560 | Virtual-memory metaphor |

### KV offload, quantization, serving and scans

| # | Paper | Authors (year) | Link | How it relates to us |
|---|---|---|---|---|
| 36 | FlexGen | Sheng et al. (ICML 2023) | https://arxiv.org/abs/2303.06865 | GPU/CPU/disk offload |
| 37 | vLLM / PagedAttention | Kwon et al. (SOSP 2023) | https://arxiv.org/abs/2309.06180 | Paging the KV cache |
| 38 | ShadowKV | Sun et al. (2024) | https://arxiv.org/abs/2410.21465 | KV offload |
| 39 | KVSwap | Zhang, Xia, Wang (2025) | https://arxiv.org/abs/2511.11907 | Disk KV offload |
| 40 | InstInfer | Pan et al. (2024) | https://arxiv.org/abs/2409.04992 | In-storage offload |
| 41 | HGCA | Deng et al. (2025) | https://arxiv.org/abs/2507.03153 | Hybrid CPU-GPU attention |
| 42 | KIVI | Liu et al. (ICML 2024) | https://arxiv.org/abs/2402.02750 | KV quantization |
| 43 | Data Parallel Algorithms | Hillis, Steele (CACM 1986) | doi:10.1145/7902.7903 | Prefix scan |
| 44 | Parallelizing Linear RNNs | Martin, Cundy (ICLR 2018) | https://arxiv.org/abs/1709.04057 | Scan over linear recurrences |

FG²-GDN (arXiv 2604.19021) is related, but its author list could not be verified, so it was left out of the paper.

## 4. Limitations

| Limitation | Effect | Mitigation / next step |
|---|---|---|
| Tiny self-trained models (2 layers, 128-dim) | May not transfer to large pretrained LMs | Retrofit a pretrained GDN / Qwen3-Next-style model |
| Single seed | Differences under 2–3 points are noise | 3–5 seeds with confidence intervals |
| No attention model trained | KV comparison is size-only | Train an equal-size Transformer |
| DART / Log-Linear / LoLA not reimplemented | No head-to-head comparison | Reimplement DART on the same backbone |
| Fails at 32× the training length | Paging extends range by a constant factor only | Combine with length-generalization training |
| Forced-decay model barely helped | Overwrite dominates even there | Test channel-wise gates (KDA, GDN-2) |
| Batched path uses about 4× VRAM | Peak 360 MB vs 93 MB | Stream boundary states in chunks |
| Fusion gates fitted (2 scalars) | Not fully zero-shot | Gate from statistics, no fitting |

## 5. Future work

1. Pretrained-model retrofit with natural-text long-context benchmarks (RULER, LongBench).
2. Multi-seed statistics and an equal-size attention baseline.
3. Asynchronous prefetch during autoregressive decoding.
4. Triggers for channel-wise gated models (KDA, GDN-2), where decay may matter more.
5. Learned or overwrite-aware triggers, informed by the energy diagnostic.
