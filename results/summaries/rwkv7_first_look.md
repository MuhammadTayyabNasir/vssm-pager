# Second model: RWKV-7 7.2B (fla-hub/rwkv7-7.2B-g0)

## Smoke test (2026-11-06, Kaggle 2x T4, `big_rwkv7.py`, raw output in results/raw/rwkv7_first_look/smoke/)
Result: **go**. Every stage passed in about 15 minutes of GPU time. The 14 GB model downloaded in 73 s
and loaded in 67 s.

| check | result |
|---|---|
| environment | torch 2.11, transformers 5.20, fla 0.6.0; fp16; 6.7 GB weights per T4 (layers 0-15 / 16-31) |
| fla RWKV-7 kernels vs float32 reference (head size 64, fp16 in) | chunk 5.4e-4, fused_recurrent 3.9e-4, fused_mul_recurrent 3.4e-4 relative output error |
| fp16 sanity, PG19 4 x 8K | ppl 14.34, no non-finite logits, max \|hidden\| 175 (fp16 limit 65504) |
| ppl by position | 20.7 (0-1K), 13.9, 12.6, 12.5 (3-4K), then 14.0-14.2 to 8K: probably trained at 4K, mild drift after |
| prefill speed / memory | 647 tok/s at 8K (1.3B: ~2.4K tok/s); peak 9.3 / 9.5 GB at 8K in one call |
| segmented prefill (S + token-shift states carried) | hidden 5.3e-4, state 1.4e-3 relative error, same 16 greedy tokens |
| same, without carrying token shift | hidden 6.4e-2, state 1.6 relative error, different tokens. **Shift states must be carried.** |
| state layout | [B, H, K, V] = [1, 64, 64, 64] per layer (64 heads, not the config's 32); readout S^T r matches the kernel to 2e-4 |

Passkey (6 prompts per length, depths 0.1/0.5/0.9). Oracle anchors fused into the question at gamma 0.5 in all layers:

| length | base | post-needle anchor | pre-needle control |
|---|---|---|---|
| 2K | 1.00 | - | - |
| 4K | 1.00 | - | - |
| 8K | 1.00 | 1.00 | 1.00 |
| 16K | 1.00 | 1.00 | 0.83 |

### What it means
- **The adapter works.** Kernels, fp16, the segmented prefill and the readout are all verified on the T4.
- **No headroom on passkey up to 16K.** The base model is perfect at every length tested, so passkey
  at 8K-16K cannot show a pager gain. (The 1.3B base was at 0.40/0.20 at 8K/16K.)
- **A no-content anchor can hurt.** The pre-needle control broke 1 of 6 prompts at 16K: the answer
  became "the pass key." The margin gate must stay on; fusion without it is unsafe.
- **Memory:** a single-call 8K prefill already uses about 2.6 GB of activations per GPU. 32K+ must use
  the segmented prefill, which is exact, keeps memory flat, and is the pager's normal path.

## Headroom probe: base model only (2026-11-06, stage `headroom`, big_rwkv7 70882710c2f8bb61, 10 prompts per cell, about 40 min; raw output and code as run in results/raw/rwkv7_first_look/headroom/)
Prefill runs in exact 4K segments. The tasks use the 1.3B generator: 4 multikey needles, a vartrack chain
of 4 hops plus a distractor chain.

| task | 8K | 16K | 32K | 64K |
|---|---|---|---|---|
| passkey | 1.00 (smoke) | 1.00 (smoke) | 1.00 | **0.00** |
| multikey | 0.90 | 1.00 | **0.10** | - |
| vartrack | 0.20 | 0.30 | 0.00 | - |

What the wrong answers show:
- **passkey 64K**:
  - The model loses coherence at every depth, even 0.9, where the needle is only about 6K tokens
    before the question. Example answer: "the same as the sky. The sky is blue."
  - So this is a length-generalisation breakdown of the whole state past about 32K, not a forgotten
    needle.
- **multikey 32K**:
  - 4 of the 9 misses give another key's number (a distractor). 4 say the number is "not explicitly
    stated" or answer with a wrong value. 1 makes up a number (123456789).
  - This mix of binding failure and forgetting is the kind of failure the pager targets.
- **vartrack, every length**:
  - The model answers with a variable name ("the value of VAR AAA") instead of following the chain to
    the number.
  - That is a reasoning/format failure that paging cannot fix. Leave vartrack out on this model, or
    report it only as a limitation.

## Oracle check (2026-11-06, stage `oracle`, big_rwkv7 a43fa1e64ae3bba8, kernel v3, 10 prompts per cell, about 40 min; raw output and code as run in results/raw/rwkv7_first_look/oracle/)
Prompts are assembled piece by piece, so the target needle's span is exact. These are different prompts
from the headroom run. Anchors are the exact state right after the target needle ("post") or right
before it (control "pre"). They are fused into all 32 layers during the question and the answer, with no gate.

| cell | base | post γ0.25 | post γ0.5 | post γ1 | pre γ0.5 (control) | post γ0.25 vs base |
|---|---|---|---|---|---|---|
| multikey 32K | 0.50 | 0.60 | 0.40 | 0.00 | 0.00 | +1 / -0 |
| passkey 40K | 0.70 | 0.90 | 0.50 | 0.00 | 0.00 | +2 / -0 |
| passkey 48K | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0 / 0 |
| passkey 64K | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0 / 0 |

### What it means
- **RWKV-7 either remembers or collapses.**
  - Up to 32K the base model recalls a single needle perfectly.
  - Between 40K and 48K it collapses at every depth, including 0.9, where the needle sits close to the
    question. Typical answers: "the number of times the grass is green".
  - The window where a needle is forgotten while the model still works is narrow (about 32-40K) and
    noisy. In that window, base multikey 32K scored 0.10 on the headroom prompts and 0.50 here.
- **The oracle cannot rescue the collapse.** Even the exact post-needle state gives 0.00 at 48K/64K. The
  failure is the whole state going out of distribution, not a lost needle, and that is not what paging
  addresses.
- **In the window, the best possible gain is small.** γ0.25 gives +1/-0 and +2/-0 (n.s. at n=10). On the
  1.3B model the same oracle lifted passkey 16K from 0.23 to 0.97.
- **Ungated fusion is much more harmful here than on the 1.3B model.**
  - γ ≥ 0.5 already breaks correct answers.
  - The no-content control at γ0.5 drives every prompt into repetition ("the sun is the sun is...").
  - On the 1.3B model, a pre-needle control at small γ was harmless or even helped.
  - So on RWKV-7 the gate, a small γ and layer selection would carry all the safety.

### Status
The full pager port is **not** started. With an oracle ceiling of +1 to +2 out of 10, a full port could
at most show "safe, small gain" on RWKV-7. Options: (a) close the RWKV-7 track as a negative/safety result and find a second model that forgets without collapsing; (b) port the gated pager anyway and test it at 32-40K with more prompts, as a safety check (no harm with the gate) plus a small expected gain.
