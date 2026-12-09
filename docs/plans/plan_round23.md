# Round 23 plan: replication on a second, non-bAbI multi-hop dataset

Written 2026-12-09, after Codex review round 5 (docs/review/review_r5.md). Status: PLAN, not yet pre-registered.

## Why

Codex (round 5, weak accept 4/5): the single change most likely to raise the score is "a preregistered replication on
a non-bAbI multi-hop benchmark where capitalisation does not identify the bridge entities". It is also the professor
question we already flagged (a second, real multi-hop dataset). Everything so far is BABILong/bAbI (plus RULER needles).

## What we would claim, and what could go wrong

- The paper's main claims are (1) re-reading a few selected sentences from an empty state beats OPRM and in-state
  memory, and (2) name links beat keyword search on bridge (two-/three-fact) questions.
- On real Wikipedia text, (1) may well transfer; (2) may NOT: our link rule is built for bAbI (capitalised names, the
  latest sentence per person, "the <object>"). On Wikipedia every sentence is full of capitalised names, so links may
  fan out to noise. A failure is a real, reportable result; the paper would then scope claim (2) to bAbI-style text.
- The rules stay FROZEN exactly as in Round 17e (no tuning on the new data). That is what makes it a replication.

## Dataset (recommendation: MuSiQue-Ans; HotpotQA as an optional second)

| Option | Why | Against |
|---|---|---|
| **MuSiQue-Ans** (dgslibisey/MuSiQue, dev, ungated) | 2-4 hop questions built to block single-hop shortcuts; gold supporting paragraphs annotated, so chain recall and a gold reader work as in BABILong; widely used | Short contexts (20 paragraphs): we must pad to 128K with distractor paragraphs from other questions (RULER-style) |
| HotpotQA distractor (hotpotqa/hotpot_qa) | The basis of RULER's qa_2 task, so comparable to long-context papers | Many questions are solvable in one hop; strong world-knowledge leakage for a 7B model |
| 2WikiMultihopQA | Evidence triples, comparison/inference questions | Template questions; less standard for long context |
| NoLiMa (2-hop, no literal match) | Exactly "keyword match fails" | Needs world knowledge; tiny; a 7B reader is likely at the floor |

Capitalisation: in MuSiQue padded to 128K, the bridge entities are capitalised but so are thousands of distractor
entities, so capitalisation alone does not identify them. As a second arm we also run a lower-cased copy (as in
Round 17e), which removes the cue entirely.

## Design (to be pre-registered in DATA.md before any job is built)

- **Books:** for each MuSiQue dev question, its gold paragraphs plus randomly drawn paragraphs from other questions
  (fixed seed), shuffled, until 128K RWKV tokens. Gold positions spread uniformly. Exact builder hashed and kept.
- **Splits:** dev = 20 questions (only for choosing OPRM's chunk size among 2K and 8K, as Round 21 showed these two
  matter); test = 100 different questions, 2-hop and 3-4-hop reported separately and pooled.
- **Arms (all frozen):** sg16, sgfill (name links over sentences); sb_m16, sb_fill (sentence BM25+PRF); OPRM at the
  dev-chosen size; gold reader (gold paragraphs only, ceiling); qonly (question only, measures world-knowledge leakage).
- **Scoring:** normalised answer (or any listed alias) contained in the first 10 generated tokens; checked by hand on
  20 outputs in the smoke test before the test runs.
- **Primary tests (exact McNemar, Holm over the two):**
  1. sg16 vs dev-chosen OPRM (does the re-read beat chunked prefill on real multi-hop text?)
  2. sg16 vs sb_m16 at equal tokens (do name links beat keyword search here?)
- **Secondary:** the same on the lower-cased copy; chain recall per arm; by hop count; sgfill / sb_fill pooled.
- Report every outcome. If (2) fails, claim (2) is scoped to bAbI-style text in the abstract and conclusion.

## Steps and cost

1. **Novelty check 8** (web search + Codex, before pre-registration): training-free long-context memory for recurrent
   LMs on MuSiQue / HotpotQA / RULER qa; OPRM results on real multi-hop text; papers citing NoteBank since Dec 6.
   Record in docs/plans/plan_round07.md (novelty log) and docs/references.md. No GPU.
2. **Code:** new stage `mhqa` in src/big_pager_rwkv7.py: book builder, prompt, scorer; reuses the existing sentence
   selectors, OPRM path and reader unchanged. Unit test of the builder on CPU with a few books (light, local).
3. **Smoke (Kaggle, ~0.5 GPU-h):** 3 questions, all arms; hand-check scoring and token lengths. Fits the quota left now.
4. **Pre-register** in DATA.md (with time) + write tools/stats/stats_r23.py before results.
5. **Runs (Kaggle, ~9-10 GPU-h, after the weekly quota reset):** dev OPRM 2K+8K on 20 questions (~2 h); test OPRM at
   the chosen size on 100 (~4-6 h); sentence arms + gold + qonly, original and lower-cased (~1 h). Split over both accounts.
6. **Analysis, paper section, meeting notes, Codex review round 6.**

Rough timeline: steps 1-4 in 1-2 days; step 5 in one day once quota is back; step 6 half a day.

## Decisions for the user / professor

- Dataset: MuSiQue-Ans (recommended) or HotpotQA, or both (both adds ~5 GPU-h).
- n = 100 test questions (recommended; each extra 20 questions costs about 1.1 GPU-h for OPRM 2K).
- Whether to wait for the professor's view on venue/second dataset before spending the GPU hours.
