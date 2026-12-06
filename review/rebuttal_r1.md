# Author response to Reviewer 2 (round 1, Codex gpt-6.2-astra, medium) — 2026-12-01

We thank the reviewer for a careful, code-level review. Summary of our response:
- **Conceded and fixed in the text:** M2 (the "latest fact wins" wording), M6 (exploratory vs. confirmatory), M7 (the `has` diagnostic is too weak; the Codestral "reader stops at hop 1" claim is softened), M8 (cold vs. warm cost), m1–m5.
- **Answered with new experiments (Round 17, code 400fde97, queued on Kaggle; Round 16 running):** M1 (native writer and seed measured separately), M2 (expansion vs. direct hits), M4 (a writer-free sentence-level BM25+PRF at the same token budget), plus qa1/qa4 at 128K (Round 16) for M5's breadth point.
- **Defended:** the core claim, narrowed: with a frozen recurrent reader, re-reading a small linked set of verbatim notes from a fresh state beats the published training-free recurrent baseline (OPRM) and the published note method (NoteBank) at 128K on three BABILong tasks (qa2, qa3, qa5, n=100 each), at 0.5% of OPRM's per-question tokens once the book is written.
- **Not done, with reasons:** M3 perturbation suite (planned as Round 18, design below), a same-reader CMC comparator (CMC's extractor needs an LLM or a task grammar; we will state the difference instead of re-implementing it), cached-OPRM serving variants (M8, discussed).

---

## M1. Novelty depends on an unmeasured component (native writing, the seed)
**Partly agree.** The reviewer is right that BM25 was only ever run *after* the native writer chose the corpus, so the value of native writing and of the 4-note native seed was never isolated. Our novelty audit (PLAN_round7, checks 1–6) already concedes that every single ingredient has prior art (NoteBank: native notes + replay; CMC: question-entity traversal + latest-write + source order; Entity-Memory / TIGRAG: lexical entity graphs). Our claim is the combination inside a frozen recurrent reader with no LLM extractor, and the measured finding that this beats OPRM and NoteBank at 128K.
**New experiments (Round 17, qa2 and qa3 128K, n=100 each, paired with all earlier rows by sample):**
- `ga_noseed`: the graph_auto rule with the 4 natively routed notes removed (answers Q2).
- `mf_graph`: a **model-free writer** (per 512-token chunk, the 2 highest mean-IDF sentences, cut to 64 tokens: the same count and size limits as the native writer) followed by the same graph rule, no seed. graph_auto vs. ga_noseed isolates the seed; ga_noseed vs. mf_graph isolates the native writer.
- `sent_bm25prf`: **no writer at all**: BM25+PRF over every sentence of the book, picking sentences up to graph_auto's own token count for that question, read jointly from a fresh state (also M4's request).
**Text change, whatever the result:** if mf_graph ≈ graph_auto, we drop "native note selection" from the contribution and present the method as "a lexical link rule + fresh-state re-read for recurrent readers". If it is lower, we report the writer's measured contribution.

## M2. "Latest fact wins" misdescribes the algorithm
**Agree on wording.** The rule has no subject-relation key and no conflict test; it is a bounded expansion over shared words with a recency cap. We now describe it exactly as implemented: *direct hits (≤6 most recent notes sharing the question's object or names) + the native seed, expanded by the ≤3 most recent notes per linked capitalised word, capped at 16 by recency, read in book order.* "Latest fact wins" is removed from the title-level claims.
We also agree that qa3 accuracy alone does not show a three-fact traversal. **New experiment:** `ga_direct` (direct hits + seed, no name expansion) at the same cap. The expansion is credited only by graph_auto − ga_direct. The existing recency-vs-random control (graph_rand) is reported as what it is: a small, non-significant difference. graph_qt stays a negative ablation.
**Gold-support recall (also M7):** BABILong does not ship supporting-fact ids, but its facts are generated from bAbI templates, so the gold chain can be reconstructed by a deterministic parser (holder of the object, then the holder's last move). We will report, per method, the share of questions whose selected notes contain the *complete* chain (Round 18 analysis; it needs only the logged selections, which Round 17 adds).

## M3. Removing the word list still leaves task-grammar priors
**Agree that portability is not shown by bAbI alone; disagree that the priors leak answers.** The priors (capitalised words as agents, "the <noun>" as things) are generic English heuristics, not bAbI vocabulary: they are what made graph_auto work on RULER keys (badly, mk 0.40) and on FactConsolidation (weakly). We state them explicitly as the method's assumptions and as a limitation. Gold answers never enter selection (selection uses only the question and the notes).
**Planned (Round 18):** the frozen pipeline on meaning-preserving perturbations (lower-cased names, adjectives before objects, paraphrased questions, same-name distractor sentences), with a gold-evidence reader as the upper reference. Cost: one more 4-job batch.

## M4. Baselines answer different questions
**Partly agree.** NoteBank R4 (in-state, 4 notes) and graph_auto (fresh state, ≤16 notes) differ in two ways; our NB-clean arm (the same 4 notes from a fresh state) already separates the state effect where it was run: graph_auto beats NB-clean on qa5 128K (+21/−8, p=0.024) and on Codestral qa3 32K (+12/−1 at n=50). NB-clean was not run on qa2/qa3 at 128K; Round 17's controls do not include it either, so we state this gap. The new `sent_bm25prf` adds the lexical baseline the reviewer asks for (sentence level, no writer, same tokens). On OPRM: we use the published configuration (8K chunks, min-entropy) and also ran 32K chunks on BABILong 128K (Round 4: 8K chunks 0.46 vs 32K chunks 0.28 averaged over the tasks run there), so 8K is OPRM's better setting in our hands; a dev-set sweep of smaller chunks is cheap and will be added. We will state its structural weakness on cross-chunk evidence: that weakness *is* the problem multi-hop memory must solve.
**On BM25-PRF (same notes, same budget):** we agree it is the strongest control and we report it as such: graph_auto beats it on qa3 128K (0.27 vs 0.15, p=0.023), is ahead but not significant on qa2 (p=0.13), and is not significantly different on qa5 (p=0.46). The paper will say the graph's advantage over keyword search holds on the two tasks that need a bridge entity, not on single-fact qa5.

## M5. The cross-benchmark story mixes algorithms and capabilities
**Agree.** We will report three separate claims, each with its own pipeline: (1) multi-hop evidence composition on BABILong qa2/qa3 (graph_auto, frozen); (2) multi-item retrieval on RULER (gather; and we state it is not better than BM25); (3) relation lookup on qa5 (and qa1/qa4 from Round 16). The FactConsolidation variant (all facts stored, depth 3, cap 32) is reported as a separate, task-adapted negative result, not as support. RULER is not called "a head-to-head with published NoteBank numbers" (m3).

## M6. Outcome-dependent extensions and multiplicity
**Agree.** We will mark everything up to Round 15 as exploratory, report paired effect sizes with exact 95% intervals on the discordance rate, and apply Holm correction within each table. The Codestral extension is reported as a two-stage result, with the second half on its own (+6/−2) as the replication. Rounds 16–17 are **confirmatory**: the contrasts, sample sizes and pooling were fixed before launch and are written in DATA.md with the push time (qa1/qa4 n=50: graph_auto vs OPRM; Round 17: graph_auto vs each control, n=100, pooled a+b). On the 0.30→0.26 change on the same 50 questions: the code was the same; 48/50 answers agree and the difference comes from GPU numerics between kernel runs (results Round 8). We will report this run-to-run variation explicitly (±2 questions per 50) as a noise floor next to every paired test.
**Independence (Q4):** BABILong samples draw from bAbI stories over PG19 haystacks; the 128K and 32K splits share stories, so we do not pool across lengths.

## M7. Diagnostics cannot tell the answer word from its proof
**Agree.** `has` is a loose substring test. We rename it "answer word in selection" and stop using it as evidence of chain retrieval. We withdraw the claim that Codestral "reaches the chain but cannot compose it"; we now say only that Codestral often answers qa2 with the holder, which is consistent with either a reading or a retrieval failure. The gold-chain recall analysis (M2) and a gold-support reader replace it.

## M8. Title and speed claim need operating conditions
**Agree on cold vs. warm and on storage.** The paper will give the measured formula (graph_auto 204.5 + 2.7Q s vs. OPRM 135.1Q s), say plainly that one question costs 1.5× OPRM and that the method pays off from the 2nd question on the same book, and count the routing addresses (15.8 MB; fp16 halves it) next to the 113 KB of text and the 34.1 MB state. We drop "memory scaling" wording: one length was timed. A cached-OPRM variant (storing 16 chunk states, about 16 × 34 MB) is discussed as an alternative with its storage cost.
**On the title:** "remember the words, not the state" is supported by a direct contrast on the same tasks (state snapshots: passkey yes, BABILong no; text notes: BABILong yes). We agree they also differ in granularity, so we will phrase it as a finding under our setup, not a law.

## Minor
- **m1** Correct: qa3 "Where was …?" falls back to "It is in the". It is identical for every method (paired comparisons are unaffected); the paper will print the exact prompt per task.
- **m2** Renamed to "reader given every name-containing sentence"; no ceiling claim.
- **m3** The RULER generator (PG19 haystack, our needle templates) and the metric (mean values found; McNemar on all-found) are described exactly; no direct comparison with NoteBank's published RULER numbers.
- **m4** "Tie" replaced by the exact numbers and "no significant difference".
- **m5** Stated; we will report the share of supporting facts in the final incomplete chunk (it is under 512 of ~125K tokens, so we expect it to be small, but we will measure it).

## Questions
- **Q1** Needs the per-question selections, which Round 17 logs; answered with the gold-chain analysis.
- **Q2** Round 17 `ga_noseed` answers it directly.
- **Q3** Answered by the gold-chain analysis (questions where the required fact is evicted by the recency cap).
- **Q4** See M6: prompts, stopwords and caps were fixed in Round 7b–8; Rounds 16–17 are pre-specified.
- **Q5** Both use cases are reported. A prebuilt lexical index is exactly `sent_bm25prf` (Round 17): if it matches graph_auto, we say so.
