# Fresh review: "Remember the Words, Not the State" (main.tex, draft dated 2026-12-16)

Reviewer stance: strict ML-venue reviewer (NeurIPS/ICLR/ACL style). I read `paper/main.tex`, checked the figures, the build log, `references.bib`, `DATA.md` and `results/summaries/rwkv7_main.md`. I re-derived every McNemar win/loss count I could from the reported accuracies and n. Line numbers refer to `main.tex`.

## 1. Summary of the claims

A frozen RWKV-7 7.2B model mostly cannot answer BABILong questions about facts from early in a 128K-token input from its end state. The paper proposes a training-free alternative. It keeps the input as text, picks a few spans per question, and has the model re-read only those spans from an empty state. On BABILong, sentences picked by BM25+PRF or by a capitalised-name link rule ("sg16") beat in-state NoteBank replay and an OPRM chunked-prefill baseline. The paper then uses pre-registered controls to show that the gain comes mostly from the state reset and from storing whole sentences, not from the model's own note writer or routing. The name-link rule only works on bAbI-style text. On MuSiQue it loses to keyword search. Against OPRM as published, keyword sentences are neither shown equal nor shown worse. Letting the model split a MuSiQue question into single-hop steps raises token F1 from 21.2 to 26.8, but those runs read about 2.75 times as many tokens.

## 2. Major problems

**M1. The headline "beats OPRM" result on BABILong uses a weakened OPRM, and the evidence suggests it is weakened in exactly the direction that matters.** (Abstract l.32; Claim 1 l.47; Tables 1, 5, 6, 7; Section 5.6.)
- Every BABILong OPRM number has no Error filter and uses the authors' prompt replaced by ours (l.310, l.417).
- The sweep (Table 6) stops at 2K. Yet on qa3, qa4 and qa5 accuracy rises steadily as chunks get smaller (e.g. qa4: 0.10, 0.10, 0.15, 0.35, 0.45 going from 32K down to 2K). OPRM's own recommended setting, and the best size in the paper's own LongBench reproduction (Round 25A: 1K at 25.2 F1, against 19.5 at 2K), is 1K. This was never run on BABILong.
- Once OPRM was run as published on real text (Section 5.8, Round 25B), the advantage disappeared: sentences scored 18.0 F1 against OPRM's 20.9, with an inconclusive interval.
- So the claim "sentence selection beats OPRM at its best size" (abstract, Section 5.6, Conclusion l.424) is not supported until OPRM-as-published at 1K (with the filter) is run on BABILong. With a monotone trend still rising at the edge of the sweep, a reviewer will assume the gap shrinks further.
- The forest plot (Fig. 2) shows only the weak-OPRM contrasts and leaves out Round 25B.

**M2. Positive results are confined to synthetic text, yet the title and framing are general.** (Title l.22; Abstract; Conclusion.)
- Where the method wins clearly, the text is bAbI facts in PG19 filler. These facts are short, templated, one-sentence and capitalised, so sentence-level BM25 separates them from the filler almost trivially.
- On the one real multi-hop benchmark the results are:
  - the name-link rule loses (P2 reversed);
  - the comparison with OPRM is at the floor (P1);
  - against OPRM as published, inconclusive and numerically behind (25B);
  - question splitting helps, but only with a token-budget confound.
- The title says the method "Gives Frozen Recurrent LMs Long-Context Multi-Hop Recall". On MuSiQue the best arm reaches 26.8 F1, against 52.9 for the gold paragraphs and 20.9 for OPRM, so the title is not supported outside BABILong.

**M3. Claim 4 (question splitting) is confounded by reading budget, and the test meant to remove the confound has not been run.** (Abstract l.32 last sentence; Claim 4 l.50; Section 5.9 l.328.)
- auto_sb reads about 2.75 times 800 tokens; sb_once reads 800. The paper admits "part of the gain may come from reading more" (l.328), but the abstract states the gain without this caveat.
- `DATA.md` (l.146) shows Round 29 is pre-registered for exactly this: sb_matched with budget 800×k, plus OPRM. It is still pending.
- Until it finishes, Claim 4 is a budget-confounded result with no OPRM comparison. The paper should not be finalised before Round 29.
- "As much as the dataset's human-written splits" rests on a non-significant difference (p=0.84). That is not evidence of equivalence; no equivalence margin was set.

**M4. A Mamba-2 result that contradicts the reset story is omitted.** (Claim 1 l.47; Abstract (i) l.34; Table 10 l.379–395.)
- The paper calls the empty-state reset "the largest single effect" and notes that NoteBank uses a reset for Mamba-2.
- In the project's own Codestral (Mamba-2) runs (`rwkv7_main.md`, Rounds 12/13), NB-clean is far worse than in-state NoteBank on qa3 at 32K: 0.04 vs 0.13 at n=100 (0.02 vs 0.22 at n=50, p=0.003 against graph_auto).
- Table 10 has no NB-clean column, and the text never mentions this. On the second architecture, the reset alone is clearly harmful. That bears directly on the paper's main mechanistic claim, and on the "Limitations: One main model" item.

**M5. The paper contradicts itself about which component matters most.** (l.43, l.47, l.173, l.424.)
- The Introduction says "the fresh-state re-read and the choice of sentences over native notes matter most" (l.43).
- Claim 1 says the reset "is the largest single effect" on qa1, qa3, qa4, qa5 and RULER (l.47).
- Section 5.2 ends with "The storage unit is [the main source of the gain]" (l.173).
- On qa1 the reset effect is 0.24 to 0.36 (n=50; no test is reported, and it is probably not significant). The storage-unit effect on the same questions is 0.36 to 0.80. So "largest single effect" is false on qa1 by the paper's own numbers.
- The RULER NB-clean numbers cited as support ("about 0.1 to 0.6–0.7", l.140) are not in any table. Table 10 has no NB-clean column.

**M6. A significance claim in Section 5.11 is impossible as stated.** (l.396; Table 10 l.386.)
- The text says that at 2.9B "nothing is significant at n=50 except graph vs NoteBank on qa3".
- Table 10 shows 0.16 vs 0.08 for that cell, a difference of 4 questions out of 50. The smallest possible exact McNemar p-value for a net difference of 4 is 0.125 (+4/−0). It cannot be significant.
- The record (`rwkv7_main.md`, Round 8c) shows that the significant contrast is the word-list "graph" (0.26, +11/−2, p=0.023), not the graph_auto value (0.16) the table prints under "graph / gather". The table and the text describe different arms. Note also that "graph" uses a hand-made bAbI word list, which should be disclosed if it is cited.

**M7. The Introduction misstates the state-family evidence.** (l.41 vs Table 1 and Section 6.)
- l.41 says snapshots and OPRM "neither helps on multi-fact questions".
- The state-fusion test on BABILong was qa1 only, a single-fact task (Section 6 l.405; log row Round 4).
- OPRM clearly helps over base on multi-fact tasks: qa3 0.14 vs 0.02, qa5 0.30 vs 0.04 (Table 1).
- Section 6 also still contains a `\todo` and no table.

**M8. One headline significance result rests on one of two non-identical runs.** (Table 1 vs Table 2 caption l.147; l.138; l.171.)
- On the same qa3 questions, graph_auto scored 0.27 in one run and 0.25 in the rerun ("GPU non-determinism").
- The abstract and Section 5.1 use the 0.27 run for "graph_auto beats OPRM on qa3 (+21/−8, p=0.024)".
- For the BM25 contrast, the paper itself shows that p moved from 0.023 to 0.064 between runs (l.171).
- The paper should either report the qa3 OPRM contrast with the rerun as well, or treat it as fragile, as it already does for the BM25 contrast.

**M9. The "remaining loss is largely the entropy rule" inference is unsound.** (l.255.)
- The supporting evidence is "any chunk right" of 0.65–1.00 at 2K (64 chunks).
- qa1 and qa4 have a handful of candidate rooms, so with 64 independent guesses some chunk is right by chance most of the time (qa1 reaches 1.00).
- Without a chance baseline (for example, any-chunk-right on chunks with the supporting fact removed), this measures guessing, not retrieval followed by a wrong choice.

**M10. The baselines are ports that were never validated, and simple RAG baselines are missing.**
- NoteBank R4 / NB-clean are "our port to RWKV-7" (l.66). Unlike OPRM in Round 25A, the port was never checked against any number in the NoteBank paper. It is the main "in-state memory" foil, and its scores (0.02–0.24 on BABILong) are low enough to raise doubts about the port.
- The method is, in essence, sparse retrieval followed by a short read: classic RAG with a recurrent reader. There is no comparison with a standard RAG pipeline beyond BM25/DRAGON+ on 25B.
- BABILong's own RAG baselines are not reported or reproduced.
- Dense retrieval (DRAGON+) beat BM25 sentences on MuSiQue (20.2 vs 18.0, l.312), so the paper's main "keyword" arm is not the strongest available selector.

**M11. The paper is not ready to submit.**
- `\todo{}` boxes remain in the Related work (l.72: "settle SPRIG; add 2026 venue entries; re-run the citation check") and in Section 6 (l.405). They render as orange boxes in the PDF.
- The draft date (l.26: 2026-12-16) predates Round 28 (2026-12-19), which the paper reports.
- The main text runs to about page 17 of 23. The abstract and Introduction take three pages, and the Related work starts on page 4. That is roughly twice a typical 8–9 page limit.
- The abstract is two paragraphs of about 700 words with more than 20 p-values. An ML venue will reject this on presentation alone.

## 3. Minor problems

1. **Lab-notebook voice throughout.** "A strict review asked…", "A reviewer asked…" (l.43, l.234, l.282), "Round 17/17c/17d/17e/19/21–28". Readers do not know the rounds. Name the experiments by purpose, and keep round IDs for the appendix.
2. **Section 5.1 title (l.118)** says "Fresh-state re-read beats … chunked prefill". OPRM is also a fresh-state read, so the OPRM comparison is about selection, not reset (the Limitations say so at l.413). Retitle it.
3. **Table 1 mixes n within a column.** The NB-clean column has n=50 for qa2/qa3 (dagger) and n=100 or 50 elsewhere. The footnote also introduces graph_auto 0.24/0.22 on the subset. Give the subset in its own table.
4. **Table 5 (l.216)** has no sgfill column, but the text cites sgfill-vs-sb_fill results (l.228).
5. **The setup's pre-specification statement (l.98) is out of date.** It lists "Rounds 21–23" as pre-registered and omits 25B and 28 (pre-registered) and 26/27 (rules fixed).
6. **The appendix count (l.429)** says "60 in Rounds 7–23, plus Rounds 24 and 25A", but the log runs to Round 28.
7. **Wald intervals with zero cells** (+7/−0 at n=16, +2/−0 at n=100; Fig. 2, Table 8) behave badly. Use Newcombe or exact intervals for paired proportions. The caption's "hollow even where the interval excludes zero" shows the problem.
8. **Scoring is lenient.** "Target word among the first three words of the output" (l.78) lets a hedged answer such as "kitchen or hallway" count as correct. Report a strict-match check for at least the main table.
9. **The "chain" metric in Tables 2 and 3 is token overlap.** "Intact" is used only in Round 19. sgfill showing chain 1.00 on every question in both tasks deserves an explanation; it looks like a lenient metric.
10. **Cost section (l.400).** "One plain read is enough to tokenise and split." Tokenising and splitting need no model read at all, so state the true once-per-book cost (roughly zero). Separately, the 0.5% token figure in the abstract is for graph_auto, which the paper no longer recommends. Give the sentence-rule figure instead.
11. **The OPRM cost is quoted without caching** (l.400). OPRM chunk states could be prefilled once per book and reused across questions, since only the question changes. A cached-OPRM estimate is easy and would make the cost comparison fair.
12. **MuSiQue padding** contains answer strings in 13.65 paragraphs per book on average (l.306). Say whether any "correct" sb_fill or OPRM answer came from a padding paragraph.
13. **"Distractors cut even the gold reader's accuracy by half"** (l.416). qa2 drops 1.00 to 0.67, which is a third.
14. **Related work omits closely related entries that are already in `references.bib`:** Smooth Reading (chunked reading for recurrent LLMs; `smoothreading2025`), "Beyond State Capacity: Why Retrieval Breaks in Mamba" (`yarden2026beyond`), EmbeddingRWKV (`embeddingrwkv2026`), the Entity-Memory Graph retrieval paper (`sun2026entity`), Q-RAG, InfLLM, ReContext. Only 33 of 94 bib entries are cited. It also cites no foundational RAG paper (e.g. Lewis et al. 2020) and no "retrieval vs long context" study (e.g. Xu et al. 2023), which are the obvious frames for this method.
15. **Many 2026 arXiv/misc citations** (NoteBank, MARCH, CMC, TIGRAG, MaSRead) have no venue. The paper's own TODO flags this.
16. **Overfull hboxes** in the log at l.72–73 (the TODO line) and l.356–371 (Table 9).
17. **"Gold without the first-hop paragraph"** scores 0.25 vs 0.32 (Table 8). That suggests many MuSiQue questions are answerable without the first hop, which weakens MuSiQue as a multi-hop test at this reader strength. Discuss it.
18. **Prompt asymmetry.** qa3 uses the prefix "It is in the" because "the regex does not match" (l.480). That is an implementation accident appearing as a method detail; say whether all arms share it (they appear to).
19. **Notation.** `\mcn{a}{b}` is sometimes read from the paper method's side and sometimes from the baseline's (e.g. l.167 "+11/−24" with graph_auto first, after a sentence that names sentence BM25 as the winner). Fix one orientation and state it.

## 4. What is strong

- **Pre-registration and honesty are well above the norm.** Contrasts, analysis scripts, question manifests and decision rules were fixed before the runs. The negative outcomes (P2 reversed on MuSiQue, H1 failing in 25B, the qa1–qa5 primary failing in Round 20, NB writer losses) are reported prominently and change the claims. This is rare and admirable.
- **Bookkeeping is unusually traceable.** `DATA.md` links every number to a code hash and raw output. Every McNemar count I re-derived from the accuracies and n matched (Tables 1, 2, 3, 5, 6, 7, 9, and Round 22 per task and pooled). The Round 28 per-hop F1 averages reproduce the overall F1 exactly.
- **The diagnosis is genuinely useful.** The note writer keeps the complete chain for only 16–22% of questions, while selection loses only about 8 more points. That is a clean, informative decomposition for anyone building NoteBank-style memories.
- **The gold-reader controls are good experimental design.** Removing a support, adding distractors and reading the question only together separate reader limits from retrieval limits.
- **The OPRM re-implementation was validated** on the authors' own setting (Round 25A) before being used, and the paper openly retracts its earlier MuSiQue floor result for OPRM.
- **The perturbation tests** (lower-cased names) expose the surface-form dependence of the link rule instead of hiding it.

## 5. Score and verdict

**Score: 3 / 10 (reject in current form).**

Verdict: a careful, honest measurement study whose clear wins are limited to synthetic bAbI text against a not-fully-tuned OPRM. On real multi-hop text it is inconclusive or confounded, it omits a contradicting Mamba-2 result, and it is still a draft with TODOs, at twice the page limit. Reframing it as a diagnostic or negative-results paper, running OPRM-as-published (1K) on BABILong, and completing Round 29 would make it a credible workshop or findings-track submission.

## 6. Response log (author side)

2026-12-20, writing fixes that need no new run (paper/main.tex, PDF rebuilt, no overfull boxes, no TODO boxes):
- M4 fixed: Table 10 has an NB-clean column (Codestral qa3 0.04 vs NoteBank 0.13, qa2 0.02; RULER 0.71/0.62/0.68; 2.9B not run); Section 5.11 says the reset alone hurts on Mamba-2 and does not carry over.
- M5 fixed: Claim 1 no longer says "largest single effect"; it gives qa1 (storage unit matters more), qa2 (no reset effect) and Mamba-2 (reset hurts). Section 5.2 ends "the storage unit and, on RWKV-7, the empty-state re-read". The RULER NB-clean numbers are now in Table 10.
- M6 fixed: the 2.9B sentence now says graph_auto is n.s.; the significant contrast is the word-list graph (0.26 vs 0.08, +11/-2, p=0.023), with the word list disclosed.
- M7 fixed: the introduction says state fusion did not help on the one BABILong task tried (qa1).
- M8 fixed: the qa3 graph_auto vs OPRM contrast is marked fragile (0.25 in the rerun).
- M9 fixed: "remaining loss is largely the entropy rule" replaced by the chance caveat; no chance baseline measured.
- M11 partly fixed: both TODO boxes removed (Related-work items kept as a LaTeX comment for before submission); date 2026-12-20; abstract 824 -> 274 words. Length (23 pages) not yet cut.
- Minors fixed: 2 (Section 5.1 retitled: "our OPRM"), 5 (pre-specification statement lists 25B, 28, 29; 26/27 rules fixed), 6 (appendix count to Round 28), 10 (sentence rule needs no model read), 13 (distractors: a third to more than half), 16 (overfull boxes).
- Claim 1 and the abstract now say the BABILong OPRM is our variant (no Error filter, our prompt, 2K-32K); Claim 4 says "no difference detected, no equivalence margin" instead of "as much as human splits".
- Still open: M1 (Round 30: OPRM as published on BABILong, built, waiting for quota), M2 (title and framing, after Rounds 29/30), M3 (Round 29 running), M10 (NoteBank port not validated; no standard RAG baseline), M11 length, minors 1, 3, 4, 7, 8, 9, 11, 12, 14, 15, 17, 18, 19.
- 2026-12-21: M3 answered by Round 29 (all three pre-registered rules passed): splitting beats one search of equal context budget (+0.087 F1, p=0.0001) and OPRM as published (+0.057, p=0.014). Exact match vs OPRM is not significant (+45/-35, p=0.31); stated in the paper.
