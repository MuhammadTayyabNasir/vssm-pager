# Independent review, 2026-12-21

Paper: "Remember the Words, Not the State: Re-reading Selected Sentences Gives Frozen Recurrent LMs Long-Context Multi-Hop Recall" (draft 2026-12-21, 24 pages).
Basis: `paper/main.tex`, `main.pdf` and `references.bib` only. Line numbers refer to `main.tex`. Raw data and code were not checked.

**Score: 4/10 (reject in current form, fixable). Confidence: 4/5.**

## 1. Summary

The paper keeps a 128K-token input as text, selects a few sentences per question with a lexical rule, and lets a frozen RWKV-7 7.2B read only those from an empty state. On BABILong this beats the end state, a port of NoteBank, and an unfiltered OPRM variant. A capitalised-name link rule helps on qa2/qa3 but fails on lower-cased text and on MuSiQue. On MuSiQue padded to 128K, one keyword search is not shown non-inferior to OPRM with its Error filter (18.0 vs 20.9 F1). When the model first splits the question and searches per step, it scores 27.3 vs 21.6 F1 for OPRM and 18.6 for one larger search, at a median 19.4 s vs 230.4 s.

## 2. Strengths

- Unusual honesty: failed pre-registered tests and negative rounds are reported.
- Good controls: fixed evidence with and without reset, matched tokens, gold readers, perturbations, chain coverage.
- OPRM was re-implemented and checked on its own setting before being used as the MuSiQue baseline.
- The final test uses 400 unused questions, a fixed analysis and an equal-total-token control.
- Paired tests throughout. The McNemar p-values recomputed for this review (13 of them, including 67/13, 40/7, 45/35, 31/11, 27/32) match the paper. The per-hop means in Tables 8 and 9 recombine to the reported totals.

## 3. Novelty (special topic A)

Pages were opened on the web on 2026-12-21. "Abstract only" means the full text was not read. Of the long HTML papers, some appendices were not reached. Not finding prior work in a limited search is not proof that none exists.

### Claim 1: selected text re-read from an empty state beats in-state replay and unfiltered OPRM

- **Closest work:** *Overflow Prevention Enhances Long-Context Recurrent LLMs* (OPRM, 2025), https://arxiv.org/html/2505.07793v2
- **Overlap:** large, and larger than the paper admits. Appendix B.2 of OPRM already runs retrieval baselines with a frozen recurrent reader (Falcon-Mamba-Inst-7B): DRAGON dense retrieval and PRP ranking, at the same token budget as one OPRM chunk, on four LongBench document-QA tasks. Averages: plain 26.75, DRAGON 32.88, PRP 34.47, OPRM 36.05. That is "retrieve, then read only the retrieved text with a recurrent model". Appendix B.4 re-reads the top chunks together.
- **Also:** *History Replays Itself* (NoteBank, 2026), https://arxiv.org/html/2610.15715. It resets Mamba-2 before replay (App. C.3), isolates the reset (Table 6: plain 0.0, clean start 13.0, top-4 replay 14.7), and compares its native routing with BM25 and BGE over the same notes (Table 3). At 1M tokens on RULER, BM25 beats native routing for both of its models (64.0 vs 59.8, 52.7 vs 37.6).
- **Really new:** the reset measured with fixed evidence on RWKV-7 at 128K on BABILong.
- **Verdict: method already known; measurement incremental.** Lines 62 and 64 cite OPRM's B.4 but not B.2, and do not mention NoteBank's BM25 comparison. Both omissions make the work look more novel than it is and must be fixed.

### Claim 2: sentence index beats the native note writer

- **Closest work:** *BABILong* (2024), https://arxiv.org/html/2406.10149. It reports sentence retrieval above 512-token chunks on qa1, and retrieval failing on qa2/qa3 because the second fact is not similar to the question.
- **Also:** *Dense X Retrieval* (2023/EMNLP 2024), https://arxiv.org/abs/2312.06648 (abstract only): finer retrieval units beat passages. Not cited. NoteBank Table 3 (above) already shows lexical routing can beat native routing.
- **Really new:** the measured chain coverage of a recurrent model's own writer (16% and 22% of questions, n=50 each).
- **Verdict: incremental.** An index that keeps 100% of the text covers more than one that keeps 23%. The coverage number is useful; the ranking is expected.

### Claim 3: name links over sentences beat keyword search at equal tokens

- **Closest work:** *Multi-step Entity-centric Information Retrieval for Multi-Hop QA* (2019), https://arxiv.org/abs/1909.07598 (abstract only): entities in the first evidence guide the next retrieval. *QASC* (2019), https://arxiv.org/abs/1910.11473 (abstract only): two-step fact retrieval. The 2.9% to 44.4% figure quoted at line 66 is not in the abstract and was not verified here.
- **Also:** *Contract Memory Compiler* (2026), https://arxiv.org/abs/2609.32658 (abstract only): latest-write entity relations, then traversal. *SAG2* (2026), https://arxiv.org/abs/2610.22588 (abstract only): model-free lexical index with term-based expansion, tested on MuSiQue. Not cited.
- **Really new:** nothing in the mechanism. The recency rule fits how bAbI is generated.
- **Verdict: already known as a method; the bAbI result is a narrow, incremental finding.** It should not be a numbered contribution: it fails on real text and on lower-cased text.

### Claim 4: the frozen recurrent model splits the question and re-reads per step

- **Closest work:** *Decomposed Prompting* (2022), https://arxiv.org/abs/2210.02406 (abstract only): sub-tasks with a retrieval module for open-domain multi-hop QA. **Not cited.** *Self-ask* (2022), https://arxiv.org/abs/2210.03350 (abstract only): follow-up questions answered by a search engine. *IRCoT* (2022), https://arxiv.org/abs/2212.10509 (abstract only): includes MuSiQue and small models without extra training. *EfficientRAG* (2024), https://arxiv.org/html/2408.04259v2: LLM decomposition and iterative baselines on MuSiQue, with latency.
- **Also not cited:** *Question Decomposition for Retrieval-Augmented Generation* (2025), https://arxiv.org/html/2507.00355v1: frozen models, at most five sub-queries, and the split dominates latency (16.7 s of 18.9 s), the same pattern as here. *MemReread* (2026), https://arxiv.org/abs/2605.10268 (abstract only): question decomposition plus targeted re-reading of long documents. It is in the .bib file but not in the paper.
- **Checked for the same combination:** *Selective State-Space Adaptation and Retrieval* (2026), https://arxiv.org/html/2607.19326, uses Mamba to select segments for a Transformer reader on MuSiQue, without question splitting. *Studying the Soupability of Documents in State Space Models* (2025), https://arxiv.org/html/2505.24033v2, reads documents independently with a fine-tuned Mamba-2 and merges states (HotpotQA). *Smooth Reading* (2025), https://arxiv.org/html/2507.19353v1, trains RWKV-7 3B to summarise chunk by chunk and keeps the state, i.e. the opposite design choice.
- **Really new:** no work was found that has a frozen recurrent LM write its own sub-questions and answer each from an empty state at 128K. For the pipeline this is a change of reader; every new prompt to a recurrent model normally starts from an empty state.
- **Verdict: incremental.** It is still the strongest claim because it is on real questions, pre-registered and useful. It becomes an insight if the paper shows *why* a recurrent reader needs it (see 5.1).

### Recurrent-memory context

- *HOLA* (2026), https://arxiv.org/abs/2607.02303 (abstract only), adds an exact key-value cache to a trained linear-attention model. *ReContext* (2026), https://arxiv.org/abs/2607.02509 (abstract only), does training-free evidence replay at 128K on Qwen3 and Llama3 while keeping the full context.
- No direct 2026 follow-up that improves OPRM's chunk selection was found in the searches run.

### Papers to add

Must add: Decomposed Prompting; Question Decomposition for RAG; Smooth Reading; ReContext; MemReread; Dense X Retrieval; Soupability; a citation for DRAGON+, which is used at line 310 with no reference. Should add: Selective State-Space Adaptation and Retrieval; SAG2; HOLA. Several are already in `references.bib` but never cited. State OPRM's B.2, Table 8 and Appendix D results in the text.

**Overall novelty:** a careful measurement paper, not a new-method paper. Sold as the first, it is publishable. Sold as the second, it will be rejected.

## 4. Speed (special topic B)

### What is measured

Median 19.4 s (split re-read) vs 230.4 s (OPRM, 1K chunks one at a time), one T4, ratio 11.8, faster on 400 of 400. The timing on our side is honest: sentence splitting, indexing and writing the split are all included for every question.

### Why the headline is not fair as worded

1. **OPRM is timed in a mode its authors do not use.** OPRM processes chunks in parallel. Its Table 8 (RTX A6000, 2K chunks, 128K tokens) gives 26.9 s with OPRM against 36.2 s for a plain read: OPRM is **0.74x** a plain read. Here a plain read takes 108.7 s (line 416) and OPRM 230 s, i.e. **2.1x** a plain read. So most of the factor may come from the implementation. If the published ratio carried over, OPRM would take about 80 s on this T4 and the gain would be about **4x, not 12x**. This is a rough projection: model, chunk size and GPU all differ.
2. **Published numbers are ignored.** Line 418 says batching "would shorten its time" but does not cite Table 8. A reviewer who knows OPRM will see this at once.
3. **Many questions per book can reverse the result.** OPRM's Appendix D says the states of prefix plus chunk can be precomputed, so a question then costs only the short suffix per chunk. For 131 chunks and a suffix of about 40 tokens that is about 5K tokens, roughly 5 s at the plain-read speed of line 416, plus overhead. The split alone takes a median 11.6 s. Cached OPRM could therefore be *faster* than the split re-read from the second question on. The stored states should be about 2 to 3 GB for this model (reviewer's estimate). The paper says caching was not measured only for BABILong (line 416); it is not said for MuSiQue.
4. **The abstract and claim 4 title lead with the ratio.** The title of claim 4 (line 48) says "about a twelfth of its time" with no qualifier; the qualifier comes several lines later.
5. **Tokens are a sound measure but are incomplete.** About 131K vs 2.2K evidence tokens is hardware-independent for the first question. Add the 4-shot prompt, the per-step prompts and generated tokens (the split dominates time), and report one total.
6. **The fastest arm is not the headline arm.** One 800-token search takes 3.9 s and ties OPRM on these questions (21.9 vs 21.6, p=0.87), but was behind in Round 25B (18.0 vs 20.9). The real picture is a quality/time curve with three points.

"Faster on all 400" is true for this implementation, but it adds little: a near-constant 131K-token read always loses to a 2K-token read when run sequentially.

### Should speed be a main contribution?

Yes as a **supporting** part of claim 4, no as a separate claim. Reading fewer tokens is the reason retrieval exists and OPRM's authors already report that retrieval has a similar cost class. "Better F1 while prefilling about 60x fewer evidence tokens" is strong and safe. "12x faster than OPRM" is not safe today.

### How to state it now, without a new run

> "On 400 MuSiQue questions at 128K the split re-read scores 27.3 F1 against 21.6 for OPRM, and prefills about 2.2K evidence tokens plus short prompts per question instead of 131K. On one T4, with OPRM's chunks read sequentially, the median time is 19.4 s against 230.4 s. OPRM can read chunks in parallel (its authors report 0.74x the time of a plain read at 128K) and can cache chunk states across questions; we did not measure either, so the ratio is an upper bound for a tuned OPRM."

### Cheap measurement that would make it convincing (one T4, a few hours)

1. Batched OPRM, 1K chunks, batch sizes 1, 2, 4, 8, 16 and the largest that fits, on 20 of the 400 questions. Check that answers match the sequential run. Report median time and peak memory. Compare against the *best* batch size.
2. Cached OPRM: store the state after prefix plus chunk, time the build once and the per-question suffix pass (batched). Give total time for 1, 2, 5, 10 and 50 questions per book and the crossover point. MuSiQue has one question per book here, so repeated questions on the same book are enough for timing.
3. Our own time by part: tokenise and split, index, search, write split, step reads, answers. Cache our index in the many-question case too.
4. A plain full read on the same GPU, so both methods can be given as a multiple of it.
5. If batched OPRM still loses by 3x or more and caching is reported openly, speed can go in the claim title.

## 5. Major weaknesses

### 5.1 "The gain comes from splitting, not from reading more" is not established (lines 48, 347)

`sb_matched` reads about 2,200 tokens in **one** pass; the split reads 800 tokens in **each of about 2.75** passes. Total tokens are equal, tokens *per state* are not. The larger single read collapses on 3-hop questions (10.9 vs 24.2 for the 800-token read) while it is the better of the two on 2-hop (26.0 vs 23.2). That looks like the recurrent reader failing on longer inputs, which the gold-reader test (0.97 to 0.42 with 20 distractors) also shows. So the control mixes "decomposition" with "short reads". On 2-hop, the split leads the matched search by only 3.1 points. Also give the paired test of the split against `sb_once` in Round 29 (27.3 vs 21.9); it is missing.
Needed control: the same k x 800 tokens for the *whole* question, read as k separate empty-state reads, with the most confident answer kept.

### 5.2 The quality lead over OPRM is thin

The interval is [+0.004, +0.108] and exact match is not significant (45/35, p=0.31). The method has a question splitter and OPRM does not. OPRM with the same sub-questions, or at least dense retrieval plus the same split, is the missing comparison. DRAGON+ scored 20.2 against 18.0 for BM25 in Round 25B and was then dropped.

### 5.3 "On Mamba-2 the reset alone hurts" rests on half the data (abstract line 32; lines 45, 412)

Line 412 gives 0.04 vs 0.13 at n=100 and 0.02 vs 0.22 on the first 50. By subtraction the second 50 are about 0.06 vs 0.04: the effect vanishes and slightly reverses. No p-value is given. This is too unstable for the abstract, and it is at 32K, not 128K. NoteBank's own Table 6 shows a clean start helping Mamba-2 against the plain state (a different comparison, but the paper should discuss it).

### 5.4 The real text is not a long document

MuSiQue "books" are shuffled, mostly random training paragraphs (line 280). Random padding makes keyword search easier than a coherent 128K document would. "Real multi-hop text" should be "real multi-hop questions over concatenated Wikipedia paragraphs". On average 13.65 padding paragraphs contain an answer string, which can inflate or confuse every arm.

### 5.5 One model, one benchmark, no attention baseline

The positive real-text result uses one 7.2B model, one 4-shot prompt and one dataset. There is no Transformer of similar size, either at 128K or reading the same 800 tokens, so a reader cannot judge whether a recurrent reader is a sensible choice, or whether anything here is specific to recurrent models. There is no published iterative-retrieval baseline (self-ask, IRCoT) with the same reader.

### 5.6 The BABILong win is against a weakened OPRM

OPRM's Error filter is off in every BABILong result. The paper says so, but the MuSiQue results show the variant matters a lot (F1 0.02 unfiltered at 8K; about 0.21 with the published setup). The headline p<10^-9 in the abstract is therefore against a baseline the authors know is weak elsewhere. In addition, 66 of the 191 "fresh" questions reuse sentence answers already known from Round 17e (line 276); the abstract calls all 191 fresh.

### 5.7 The paper has no single story

The title promises multi-hop recall from sentences. Section 5.1 is about notes, 5.4 about name links, 5.6 about chunk sizes, 5.9 about splitting. The best result arrives on page 14 and is missing from the conclusion.

## 6. Contradictions and stale text

1. **Conclusion (line 442) omits the question split entirely** and ends by saying the link rule and OPRM were "both at the floor" on MuSiQue. The abstract and Table 9 give 21.6 F1 for OPRM as published. The conclusion predates Rounds 25 to 29.
2. **Limitations line 428** and **claim 1, line 45** also say OPRM is at the floor on MuSiQue without saying "our unfiltered 8K variant".
3. **Index cost:** line 430 says the sentence index needs "a plain read"; lines 80 and 416 say no write pass and no model read. One is wrong.
4. **Line 50** says the paper does not claim transfer beyond bAbI-style text, right after claim 4 does so. "It" must be the name-link rule; say so.
5. **Section 5.12 says graph\_auto costs 2.7 s and OPRM 135.1 s; Section 5.8 says OPRM 230 s.** Different chunk size and task, but a reader sees two OPRM costs with no bridging sentence.
6. **Line 304** says MuSiQue is "near the limit of this 7B reader" (gold em 0.32). Elsewhere gold F1 is 52.9 against 27.3 for the best method, so there is a lot of room.
7. MemoryAgentBench: Table 11 reports only the multi-hop floor; the single-hop win (0.48 vs 0.27) is only in the appendix log.
8. NoteBank R4 is "0.04/0.00" on a subset and "0.04/0.02" on the full set in the same table. Correct, but hard to follow.

## 7. Statistics

- Good: exact paired tests, Holm, fixed test order.
- Add adjusted p-values wherever a contrast supports a claim. The main text holds well over 50 contrasts and mixes adjusted, nominal and exploratory ones.
- No p-values are given for the reset on qa1, qa4, qa5 (line 138) or on Codestral (line 412).
- The paper uses Wald intervals at small n with counts such as 12/0 and 7/0. Use a score interval; line 112 already admits the disagreement with the exact test.
- "Pre-registered" means fixed in the authors' own repository file. Give a public commit hash and date for each, or write "fixed in advance".
- The speed interval [11.6, 12.0] measures variation over questions, not over hardware or implementation. Say so.
- Accuracy is n=16 to 50 per task in Table 6; two of the five tasks do not pass Holm.

## 8. Missing baselines

In order of value: batched and cached OPRM; k separate reads of the undivided question; OPRM given the sub-questions; dense retrieval plus split; self-ask or IRCoT with the same reader; a Transformer of similar size on the same input; OPRM with its Error filter on BABILong.

## 9. Clarity, length, presentation

- 24 pages with 11 tables is at least twice too long. Move Sections 5.1 (notes), 5.6, 5.10, 5.11 and 6 mostly to the appendix.
- Remove lab-diary language: "Round 17e", "A strict review asked" (line 41), "A reviewer asked" (lines 232, 280). Reviewers of this paper have not asked anything yet.
- Arm names (`sg16`, `sb_m16`, `sb_fill`, `sgfill`, `auto_sb`, `ga_noseed`, `mf2_graph`) are unreadable. Use words, and at most five in the main text.
- The abstract is one block of about 310 words with some 25 numbers. Aim for 180 words and 6 numbers.
- Claims 1 and 2 are paragraphs, not claims. One sentence each, with scope.
- Accuracy uses 0 to 1, F1 appears both as 0.17 (Table 7) and 27.3 (Table 9). Use one scale.
- Figure 1 does not show the split method, the best result. Add it. Figure 2 has crowded labels.
- "No rewind" (line 96) is never explained in the main text.
- Remove source comments with internal notes (lines 16-17, 23-24, 70) before posting the source.
- Several cited papers are 2026 preprints; check venues before submission.

## 10. Five changes that would raise the score most

1. **Time batched and cached OPRM** on 20 to 40 of the same questions and report the crossover in questions per book. *Needs a run (small).*
2. **Add the per-read-length control:** the undivided question with k separate 800-token empty-state reads. If the split still wins, the claim is safe; if not, the finding becomes "recurrent readers need short reads", which is arguably more novel. *Needs a run.*
3. **Rebuild the paper around one claim:** short, selected, stepwise reads from an empty state work best for a frozen recurrent reader. Lead with MuSiQue, demote name links to an ablation, rewrite the conclusion, cut to about 9 pages. *Writing only.*
4. **Correct the novelty statement:** report OPRM's retrieval baselines (B.2), parallel timing (Table 8) and cached states (App. D), NoteBank's BM25 routing, and cite the missing decomposition and re-reading papers. *Writing only.*
5. **Show it is not one lucky setting:** a second multi-hop dataset (2WikiMultihopQA or HotpotQA) or a second recurrent model, with OPRM as published and a dense-retrieval-plus-split arm. *Needs a run.*

With items 1 to 4 done and favourable, the score would be about 6. Without a second dataset or model, a higher score is unlikely.

## Author-side check of the main claims (2026-12-21, no paper edits yet)
- Confirmed: the Mamba-2 "reset hurts" effect comes from samples 0-49 (NB-clean 0.02 vs NoteBank 0.22). By subtraction samples 50-99 are 0.06 vs 0.04. The abstract sentence must go; Section 5.11 needs the split by halves.
- Confirmed: the conclusion omits Rounds 25B, 28 and 29 and still says OPRM is at the floor on MuSiQue. The limitation on cost still says a plain read is needed for sentences.
- Second web read (through a page summary, not verbatim; check the PDFs before citing): OPRM Table 8 at 128K, 26.9 s vs 36.2 s for a plain read (Falcon3-Mamba-7B, RTX A6000, L=2000, batch size not stated); App. D proposes, but does not measure, precomputed chunk states; App. B.2 compares with DRAGON (avg 32.88) and PRP (34.47), OPRM 36.05. NoteBank: BM25 beats native routing on RULER 1M (GDN 64.0 vs 59.8, Mamba-2 52.7 vs 37.6); reset without replay on MemoryAgentBench (Mamba-2 8B) 13.0 vs 0.0 plain and 14.5-14.7 with replay.
- Open for a run: OPRM batched and cached timing; unsplit question over k separate 800-token empty-state reads (tests "splitting" against "short reads").
- 2026-12-21 writing fixes done: Mamba-2 sentence out of the abstract and both halves reported; conclusion now has the split result and its limits; "our 8K OPRM" wherever the floor is meant; sentence index needs no model read; hardware corrected (two T4s, model split by layer); "splitting, not reading more" narrowed to one-pass reading; OPRM B.2 and NoteBank's BM25 result credited; four references added (2210.02406, 2507.00355, 2312.06648, 2302.07452). Open: Round 31 (short reads, OPRM clock), length, one-story rewrite, "Round N" labels, second dataset or model.
