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

## 6. Questions He Might Ask (with short answers)
- **What have you done since the last meeting, and how many experiments?** 57 new tests since the last meeting (Rounds 7–20, Nov 18 – Dec 7), on top of the 53 before it, so 110 in total, plus Round 21 (the OPRM chunk-size sweep: qa5 done, qa1–qa4 running overnight). That is 91 Kaggle GPU jobs downloaded since the meeting (72 full runs and 19 smoke tests); every run's raw output and exact code are kept. In short: (1) moved from storing the model's state to storing text and re-reading it from an empty state; (2) built name links between notes, then between sentences; (3) ran every control the reviewer asked for (state reset, note writer, routing, keyword search, lower-cased names, held-out questions); (4) tested a second architecture (Mamba-Codestral 7B), RULER and MemoryAgentBench; (5) wrote the 15-page paper and put all code and data in the GitHub repo.
- **What is new here? NoteBank and CMC already store text and link facts by names.** NoteBank is single-hop and replays its notes into the model's existing state; CMC uses Transformer readers and an LLM or grammar to extract facts. We are the first, as far as we have checked, to give a frozen recurrent model multi-hop recall at 128K with no extraction, no NER and no embeddings, re-reading the text from an empty state. The analysis of which part does the work (reset, writer, selector) is also new.
- **Isn't this just RAG or BM25 keyword search?** On one-fact tasks, yes: keyword search at the same tokens is as good or better (qa1 0.94 vs 0.80), and we say so. On two- and three-fact tasks the name links find the complete chain far more often and win on held-out questions (qa3 0.41 vs 0.09, qa2 0.57 vs 0.19). The recurrent-model part is the empty-state re-read: the same notes replayed into the old state score 0.11, re-read from empty 0.40 (qa5).
- **Why recurrent models and not a Transformer?** Recurrent models keep a fixed-size state, so long inputs are where they fail (0.00–0.05 on BABILong at 128K from the end state). They are cheap at long lengths, so fixing their memory without training is useful. Transformers have their own cache-based methods (CMC reports about 78% on MemoryAgentBench); we cite them and do not claim to beat them.
- **BABILong is synthetic. Does it work on real text?** Partly. It also wins on RULER (multi-value, multi-query) at 128K. On MemoryAgentBench multi-hop every method is at the floor. The name links need capitalised names, which is a real limit. A second, real multi-hop dataset is the main open gap; this is one of our questions to you.
- **Was OPRM tuned fairly, or did you pick a weak setting?** That was a reviewer point, so Round 21 sweeps OPRM chunk sizes from 2K to 32K. We pick OPRM's best size on the same questions, which favours OPRM. On qa5 its best (2K) improves it from 0.35 to 0.55, but sentences still win 0.95 vs 0.55 (p = 0.008). qa1–qa4 finish overnight; the rule for keeping the claim was fixed before the runs.
- **Are the statistics sound? You ran many experiments.** Every comparison is paired on the same questions with an exact McNemar test, with Holm correction and confidence intervals. The early rounds are labelled exploratory. The key sentence result was confirmed on 100 held-out questions per task with the test written down (with time stamps) before the run. Every run, including failures, is in DATA.md and the paper's appendix.
- **Your own model-native parts (note writer, routing) did not help. Is the original idea dead?** The state pager is background now, and we report that the model's note writer loses 78–84% of fact chains and the routing seed adds nothing. What survives and is new: re-reading text from an empty state beats keeping the state, and name links add the hop. We think an honest analysis of what does the work makes a stronger paper than hiding it.
- **How expensive is it?** Writing notes costs about 1.9 times a plain read, once per book. At question time it is about 2.7 s per question vs 135 s for OPRM, and picking sentences takes 0.32 s. The reader sees 50–90 tokens instead of re-reading 128K.
- **Does it work on another model?** The note version keeps the same ordering on RWKV-7 2.9B and on Mamba-Codestral 7B (qa3 32K: 0.20 vs 0.10 for OPRM, p = 0.041); Codestral cannot do qa2 at all. The sentence version has only been run on RWKV-7 7.2B so far.
- **Is n large enough?** Main results use n = 100 per task at 128K; the held-out check uses 100 new questions per task. The OPRM sweep uses 20 per task (100 pooled), because each question costs about 9 GPU-minutes.
- **What happens without capitalised names, for example lower-case text?** The name links collapse (qa3 0.47 to 0.11) while keyword search is unaffected. We report it as a limitation. A possible fix is to find entities with the model's own features, which needs a novelty check first.
- **Is comparing against OPRM at different token budgets fair?** Against keyword search we match reader tokens exactly. OPRM reads all 128K tokens in chunks, so it uses far more compute than our method; winning with fewer tokens is the point, not a hidden advantage.
- **Can others reproduce it?** Yes. All code, the exact code of every run, raw outputs and the job builder are in the GitHub repo (private for now) with a README and MIT licence. Runs use free Kaggle T4 GPUs.
- **When can you submit?** About a week after Round 21 finishes: update the paper, a 4th review round, and polishing. It depends on the venue and on whether we add a second dataset.
