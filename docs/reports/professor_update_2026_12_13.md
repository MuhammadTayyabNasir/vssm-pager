Dear Sir,

I am attaching the latest draft of our paper, "Remember the Words, Not the State" (19 pages, updated Dec 13). Since the last update, we ran the real-text test that our mock reviewer (OpenAI Codex, used as a strict "Reviewer 2") asked for. It did not go our way, and I have changed the paper to say so. I would like to discuss the issues below and decide the next step with you.

**What we did (Round 23, fixed in advance)**
- Benchmark: MuSiQue, real multi-hop questions over Wikipedia paragraphs (2 to 4 hops), each padded to 128K tokens with unrelated Wikipedia paragraphs.
- Before any scored run, we froze the question lists (20 to choose OPRM's chunk size, 330 to test), the code, and the analysis script, with two main tests.
- Model: the same frozen RWKV-7 7.2B; the selection rules are unchanged from BABILong.

**Results (exact match)**
- Name links vs keyword search (BM25) at the same number of tokens, 330 questions: 0.02 vs 0.10 (+4 / -31, p < 0.00001). Reversed: keyword search wins.
- Name links vs OPRM (8K chunks), 100 questions: 0.02 vs 0.00. Not significant; both are at the floor.
- Reading only the correct (gold) paragraphs: 0.32. Without the first-hop paragraph: 0.25. Question alone: 0.00.
- Secondary result (not a claim): 800 tokens of keyword-picked sentences, re-read from an empty state, beat OPRM, 0.13 vs 0.00 (+13 / -0).

**What changed in the paper**
- The name-link claim is now limited to bAbI-style text (BABILong), and the claim that we beat OPRM is limited to BABILong.
- New Section 5.7 and Table 7 report the MuSiQue test in full; the abstract, claims, limitations and conclusion are narrowed.
- The mock reviewer's latest round gave weak accept (4/5, confidence 4/5) for a focused workshop, with wording fixes only, all applied. It said a 5/5 would need a positive, pre-registered result on real multi-hop text with a reader above the floor.

**Issues and limitations I would like to discuss**
1. Name links do not work on real text. On Wikipedia almost every sentence has capitalised names, so the links pick many unrelated sentences: the name-link pick contained the answer for 9% of questions, keyword search for 40%.
2. The weak point is not only capital letters. I checked the 522 hop links in the 330 test questions (CPU only, no new run). In 74% the linking entity is written in the same sentence as that hop's answer, and only 1 of 522 linking entities has no capital letter. Pronouns or a mention only in the title cover about 11%, and about 13% never name the entity (another name or a paraphrase). So the main problem looks like choosing among too many names, not missing ones.
3. The reader is weak on real text. Even with only the gold paragraphs, the 7B model answers 32%. Any better selection method can gain at most about 20 points over keyword search.
4. One main model. All main results use RWKV-7 7.2B; the smaller checks on other models are not enough to generalise.
5. The positive results are mostly on synthetic text (BABILong). RULER helps a little, but the multi-hop evidence on real text is negative.
6. Cost: the "0.5% of OPRM's tokens" counts only the per-question reading, not building the index once per book.

**Possible next steps (your advice needed)**
- A. Submit now as a focused workshop paper with the narrowed claims and the negative MuSiQue result reported honestly.
- B. Try a better link rule first: break sentences into subject, verb and object and resolve pronouns (for example "he" → the paragraph's subject), so links follow who did what rather than every capitalised word. A literature check is needed first: graph retrieval over such triples (for example HippoRAG, 2024) already exists for multi-hop question answering, so our new part would have to be the recurrent-model setting. We would test selection on CPU first, then run a new pre-registered GPU test on fresh MuSiQue questions (about 2,000 are still unused).
- C. Add a second real dataset where the reader does better (for example 2WikiMultiHopQA or HotpotQA), checking the gold-reader score first.

All code, raw outputs and the full experiment log are in the public repository: https://github.com/MuhammadTayyabNasir/vssm-pager

Regards,
Muhammad Tayyab
