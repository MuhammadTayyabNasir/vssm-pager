# RWKV-7 G1j 7.2B: Gate Fixes, Final Recipe & Throughput (Nov 12–13, 2026)
## 1\. Step 3d: Windowed Gate Results
  - **Perplexity Fixed: **With the windowed gate (W = 64, q0.99), PG19 perplexity over 2 books × 128K changes by -0.29% (9.235 → 9.198 and 9.902 → 9.885). Every windowed setting stays within ~1% of base.
  - **Recall Trade-off: **The windowed gate keeps only half of the recall gain at 128K: 0.33–0.35 vs 0.70 for the per-head gate (n = 40). It rescues near needles only.
## 2\. Step 3e: Turn-Aware Gate (Final Configuration)
  - **Method: **Windowed gate (W64, q0.99) during the whole prefill, then the per-head gate (top-1) on the user's question turn.
  - **Passkey 128K (n = 40): **0.175 (base) → 0.775 (+25 fixed / -0 broken, p = 6e-8), ~94% of the oracle (0.825). The needle-free control stays at base (0.15). Perplexity unchanged (-0.3%).
  - **Caveat: **The pager is told where the question turn starts (realistic for chat; the 1.3B setup did not need it).
## 3\. Final Throughput (2× T4)
  - **Anchor Memory: **960 MB at 128K with 1 anchor per 2K; 480 MB with 1 per 4K (unused copies removed, 768 MB saved).
  - **Speed: **Removing GPU–CPU syncs cut the anchor-taking cost from +99% to +3–4% of prefill. Prefill fusion still adds +77–106%; decode is ~25% slower (119 → 151 ms/token at 128K).
# Round 4: Confirmation, Real Benchmark & a Rival (Nov 15–16, 2026)
## 1\. Passkey 128K on Unseen Prompts
  - **120 New Prompts (never used for tuning): **Turn-aware gate 0.683 (82/120) vs base 0.158 (19/120); +63 fixed / -0 broken. The control stays at base in every batch.
  - **1 Anchor per 4K: **0.90 vs 0.125 base (n = 40, +31 / -0). Half the memory and the best result so far.
## 2\. BABILong (Real Long-Context Benchmark, n = 50 per cell)
  - **qa1 (one fact), base / pager / OPRM 8K: **16K 0.42 / 0.38 / 0.44; 32K 0.24 / 0.22 / 0.42; 64K 0.14 / 0.16 / 0.42; 128K 0.04 / 0.02 / 0.46.
  - **qa2 (two facts, 32K): **base 0.02, pager 0.02–0.04, OPRM 0.12.
  - **qa3 (three facts, 32K): **base 0.06, pager 0.10 (+2 / -0, not significant), OPRM 0.32.
  - **Finding: **The pager is neutral on BABILong at every length. Its gain is specific to recalling one salient span (passkey).
## 3\. OPRM Rival (training-free: read the book in 8K chunks from an empty state, keep the most confident answer)
  - **Passkey 128K: **1.00 at 8K and 32K chunks (n = 40), beating the pager (0.775).
  - **BABILong: **Holds ~0.42–0.46 on qa1 at every length while base and pager fall; best of all methods on qa2/qa3 too.
# Round 5: OPRM + Pager Team-Up & "Rewind" (Nov 16–17, 2026)
## 1\. Conditions (BABILong, n = 50 per task)
  - **Team-up: **OPRM's 8K chunks, each answered with pager fusion from anchors of the whole book.
  - **Rewind: **OPRM's selection over our own snapshots: ask the question from the full saved state at each 8K mark, keep the most confident answer.
## 2\. Results (base / pager / OPRM / team-up / rewind)
  - **qa3 32K: **0.04 / 0.10 / 0.32 / 0.32 / 0.06
  - **qa2 32K: **0.02 / 0.02 / 0.12 / 0.12 / 0.00
  - **qa1 32K: **0.24 / 0.20 / 0.42 / 0.36 / 0.16
  - **qa1 64K: **0.14 / 0.18 / 0.42 / 0.48 / 0.06
  - **qa1 128K: **0.04 / 0.04 / 0.46 / 0.36 / 0.08
## 3\. Findings
  - **Team-up does not beat OPRM: **+10 / -15 over 250 questions. The 64K hint (0.48 vs 0.42) reversed at 128K (0.36 vs 0.46).
  - **Rewind is worst every time: **Each snapshot already carries the whole book and has already forgotten. OPRM wins because it reads short pieces from a clean memory, not because it picks the right moment. (Analysis result for the paper.)
# Round 6: Splitting the Question (Nov 17, 2026)
  - **Method: **For two-fact questions ("Where is the apple?"), ask each 8K chunk to copy the sentences about the object, find who holds it, copy the sentences about that person, then re-read the copied lines and ask the original question.
  - **Result (qa2 32K, n = 50): **Split + combine 0.06, chain 0.04 vs OPRM 0.12.
  - **Finding: **The 7.2B model cannot copy the right sentences from 8K tokens of novel text (it invents or loops; the holder was found in only 14% of questions). When it did find them, combining worked. The bottleneck is finding the sub-facts, not combining them.
# 4th Meeting: Nov 17, 2026 (Tuesday)
  - **Discussed: **Limits of OPRM.
      - It answers from one chunk at a time, so it cannot combine facts that sit in different chunks (qa2 0.12, qa3 0.32).
      - It picks the answer by confidence (entropy) only, with no notion of order ("latest location").
      - It costs one extra prefill and one decode per chunk.
  - **Paper Given: **NoteBank, "History Replays Itself: Unleashing Long-Context Capability in Linear Attention" (arXiv 2610.15715, KAUST, Oct 2026).
# NoteBank Comparison & Next Direction (Nov 18, 2026)
## 1\. What NoteBank Does
  - **Method: **Before the question is known, it saves short raw-text notes (~64 tokens, 2 per 512 tokens) chosen by the model's own key features, looks them up with the question's query features, and re-reads them through the model. Training-free.
  - **Results: **Gated DeltaNet 1.3B, RULER at 1M tokens: 1.7% → 70.3%; single-needle ~95–98%. Multi-hop is weak (3–5.5% on MemoryAgentBench multi-hop). No BABILong, no OPRM comparison.
## 2\. Overlap with Our Work
  - **NoteBank **already covers raw-text replay for single-hop recall.
  - **MARCH (arXiv 2608.12435) and Memory Caching (Behrouz et al., 2026) **already cover saved recurrent-state anchors with content routing, which is our pager's idea. We will not claim state anchors as new.
## 3\. Why Raw Text Beats State Snapshots
  - **Size: **One RWKV-7 7.2B state = 32 layers × 64 heads × 64 × 64 ≈ 8.4M numbers ≈ 16.8 MB. One 64-token text note ≈ 256 bytes (~65,000× smaller).
  - **Quality: **A state mixes and fades all facts together (our rewind result); a note keeps the exact words and is re-read fresh.
  - **Pruning the state does not work: **Decay changes every entry at every step and each write is a dense 64 × 64 update, so a single fact is spread over the whole state.
## 4\. Planned Contribution (Round 7, next GPU quota)
  - **Focus: **Multi-hop on top of raw-text notes, where NoteBank and OPRM are weak.
  - **Plan:**
      - Job 0: measure state pruning / SVD (why snapshots cannot be shrunk).
      - Job 1: NoteBank-style notes on RWKV-7 7.2B as hop 1 and baseline.
      - Job 2: BABILong qa1/qa2/qa3/qa5 at 32K and 128K vs OPRM, NoteBank and our pager.
      - Job 3: multi-hop lookup: hop 1 by question, hop 2+ by names/objects found in the notes; final read of notes + sub-questions and answers in book order.
      - Job 4: page summaries every 4K, as a page summary (clean read) and as a "state readout" (the model says what its memory still holds).
      - Job 5: confirmation run.
  - **Paper framing: **Analysis of state recall (pager, rewind, OPRM) plus a multi-hop extension of note-based memory. NoteBank, MARCH, Memory Caching, ReadAgent and OPRM are cited and compared openly.
