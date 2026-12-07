# Meeting Prep: 5th Meeting (Dec 8, 2026)
Covers everything since the 4th meeting (Nov 17, 2026). Detailed results are in the sections above; this section is the short version to talk from.

## 1. One-Minute Summary (say this first)
- **Last meeting:** the state pager fixed passkey recall at 128K (0.18 → 0.78) but was neutral on BABILong, and OPRM (8K chunks) beat it. So we changed direction.
- **New direction:** "Remember the words, not the state." Keep the text, pick a few sentences when the question arrives, and re-read them from an empty state in book order. No training; the RWKV-7 7.2B model stays frozen.
- **Main result:** at 128K tokens this beats reading the whole input, NoteBank and OPRM on all five BABILong tasks, using only 50–90 reader tokens (qa1 0.80, qa4 0.66, qa5 0.88 vs OPRM 0.46 / 0.24 / 0.30).
- **Work done:** 57 tests since the last meeting (110 in total), a 15-page paper draft, and a clean GitHub repo with all code and raw outputs.

## 2. What Worked
- **Re-reading from an empty state:** the same 4 notes, read after a state reset, jump from 0.11 to 0.40 on qa5 and from 0.02 to 0.22 on qa4; on qa3 0.00 to 0.16 (+8 / -0).
- **Name links for two- and three-fact questions:** linking notes by shared capitalised names beats OPRM on qa2 (0.18 vs 0.05, p = 0.007) and qa3 (0.27 vs 0.14, p = 0.024) at 128K, n = 100. Same ordering on RWKV-7 2.9B and on a second architecture (Mamba-Codestral 7B, qa3 32K 0.20 vs 0.10, p = 0.041).
- **Name links over sentences:** confirmed on 100 held-out questions per task, with the test fixed before the run: qa3 0.41 vs 0.09, qa2 0.57 vs 0.19 for keyword search at equal tokens (both p < 0.000001).
- **Cost:** about 2.7 s per question vs 135 s for OPRM; picking sentences takes 0.32 s.
- **RULER 128K:** the same idea beats OPRM on multi-value (+10 / -0) and multi-query (+8 / -0) needle tasks.
- **New today (Round 21, OPRM chunk-size sweep, qa5):** OPRM's best chunk size is 2K (0.55, vs 0.35 at 8K), so the reviewer was right that 8K was not OPRM's best. Sentences still win clearly: 0.95 vs 0.55 (+8 / -0, p = 0.008).

## 3. What Failed (all reported in the paper)
- **State pager on BABILong:** no gain at any length. It only helps for one salient span (passkey).
- **Ideas that gave no gain:** OPRM + pager team-up, rewind, splitting the question, a multi-hop loop, a time cut on the graph, links from the model's own features, and the model's routing seed.
- **The model's own note writer:** the whole note bank holds the full fact chain for only 16% (qa3) and 22% (qa2) of questions. Most chains are lost when notes are written, not when they are picked.
- Our original note graph loses to plain sentence keyword search (BM25 + feedback) at the same token budget (qa3 p = 0.041, qa2 p = 0.0002). This is why the method moved from notes to sentences.
- **Capitalisation:** name links need capitalised names. Lower-casing names drops the sentence method from 0.47 to 0.11 (qa3) and 0.50 to 0.05 (qa2); keyword search is not affected.
- **One-fact tasks:** name links do not beat keyword search when no hop is needed (qa1 0.80 vs 0.94).
- **Other benchmarks and models:** MemoryAgentBench multi-hop is at the floor for every method (a Transformer system, CMC, reports about 78%); Gated DeltaNet 1.3B is too weak a reader; Codestral cannot do qa2 at all.
- **Infrastructure:** the Kaggle GPU queue is the main bottleneck (one smoke test waited 5 hours). We tried a TPU today: it sat 3 hours in the queue, and our RWKV kernels need NVIDIA CUDA anyway, so TPU is not an option without a full rewrite.

## 4. Where We Are Now
- **Paper:** 15-page draft with tables, the full experiment log and every negative result. The claim has shifted from "our note graph" to "re-read selected text from an empty state; name links add the hop".
- **Review:** two rounds of a strict AI Reviewer 2 (both reject, 4/5) asked for controls. Rounds 17–20 answered them; a 4th review round comes after Round 21.
- **Running overnight:** the OPRM chunk-size sweep for qa1–qa4, a qa4 backup run, and an 8K check that the new code reproduces the old OPRM answers. The rule was fixed in advance: the claim "sentences beat OPRM" stays only if it holds against OPRM's best chunk size.
- **Repository:** reorganised, README and MIT licence added; private for now.

## 5. Where We Are Moving
- **This week:** finish Round 21, apply the fixed rule, update the paper, run the 4th review round, polish for submission.
- **Possible additions (need your input):** a second multi-hop dataset that is not bAbI; a fix for the capitalisation weakness (for example, finding entities with the model's own features), after a novelty check; the sentence method on a second architecture.

## 6. Questions for the Professor
- **Venue and deadline:** which conference or workshop should we target, and by when?
- **Framing:** the simple sentence selector does most of the work, and the model's own notes and routing did not help. Should the paper lead with the method or with this "what really does the work" analysis?
- **Evidence:** is BABILong + RULER + MemoryAgentBench enough, or do we need a second real multi-hop dataset before submitting?
- **Capitalisation weakness:** fix it before submission, or report it as a limitation?
- **Repository:** make it public now or at submission?
- **Authors:** confirm the author list, order and department lines.
- **Compute:** is there any university GPU access? The Kaggle queue limits how fast we can run experiments.
