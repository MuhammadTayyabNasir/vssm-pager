# Round 25 plan: does re-reading retrieved sentences beat a faithful OPRM on real multi-hop text at 128K?

Written 2026-12-14, after novelty check 10 (docs/plans/plan_round07.md). Status: PLAN. Nothing is pre-registered yet;
the scored test is pre-registered in DATA.md only after Stage A passes and the smoke is hand-checked.

## Why

- Codex round 7 (4/5): a 5/5 needs a pre-registered positive result on natural multi-hop text with a reader above the
  floor (issue R7.5).
- Round 23 gave a post-hoc hint: on the 100 P1 questions, sb_fill (sentence BM25+PRF, 800 reader tokens, re-read from
  an empty state) beat OPRM 8K, 0.13 vs 0.00 em, +13/-0, unadjusted p = 2.4e-4. Not pre-registered, so not a claim.
- OPRM's own paper (Ben-Kish et al., COLM 2025, 2505.07793, App. B.2 Table 10) says OPRM beats retrieval (DRAGON,
  PRP) with a recurrent reader, on LongBench_e document QA up to "8K+" tokens, chunk-level retrieval. MuSiQue is not in
  that comparison. A pre-registered test at 128K on MuSiQue, sentence level, is a direct test of that claim.

## The claim we would make (and only this)

"On MuSiQue questions padded to 128K tokens, a frozen RWKV-7 7.2B that re-reads question-ranked sentences from an
empty state answers more questions than the same model with OPRM (run as published), contrary to OPRM's comparison on
short contexts." The method (ranker + re-read) is standard RAG; the contribution is the tested comparison for a
recurrent reader at 128K. If it fails, we report that OPRM holds up and scope the paper's real-text claims down.

## The weak point to fix first: our OPRM is not OPRM as published

Our oprm() (src/big_pager_rwkv7.py) reads each chunk with the question and keeps the lowest first-token entropy answer.
The published method (Section 4.2, Algorithm 1, App. A.3; read verbatim 2026-12-14) differs:

| | Published OPRM | Ours (Round 23) |
|---|---|---|
| Chunk size | L in {1000, 2000, 3000}, best chosen per benchmark | 2K or 8K, chosen on 20 dev questions (8K chosen) |
| IDK filter | suffix 'If the answer does not exist in the passages, return "Error"'; drop a chunk whose argmax first token is "Error" (RWKV ids 33079, 36638); if all say Error keep the first chunk | none |
| Selection | lowest entropy of the first answer token among kept chunks | same, but over all chunks |
| Prompt | LongBench dataset2prompt template, [P, C_i, S], question after each chunk | our MH_INSTR, same layout |
| Metric | F1 (LongBench) | exact match primary, F1 secondary |

At 128K with 8K chunks there are 16 chunks (64 at 2K) and no filter, so a confident wrong answer from a distractor
chunk wins: that alone can explain 0.00. A reviewer will call the Round 23 baseline broken. So:

## Stage A: reproduce OPRM before comparing (not a scored test)

- A1. Add oprm_f(): the published rule exactly (IDK suffix, Error-token filter with RWKV-7's actual "Error" ids checked
  on the G1j tokenizer, keep-first fallback, first-token entropy, L as a parameter). Compare line by line with the
  released code (github.com/assafbk/OPRM); note every difference that remains.
- A2. Sanity check on OPRM's own setting: LongBench musique (THUDM/LongBench, 200 questions, ~11K tokens), LongBench
  prompt, F1 with LongBench's scorer. Arms: plain full read, OPRM-ours, oprm_f at L = 1000/2000/3000.
  PASS if oprm_f beats the plain read in F1 (OPRM's Table 12 reports MuSiQue 8.37 -> 18.4 averaged over four recurrent
  models, RWKV-6 included). If it does not pass, stop and find out why before any 128K run.
- A3. On new dev questions at 128K (below), choose L from {1000, 2000, 3000} by oprm_f F1, exactly as the paper chooses
  L; ties -> 2000. Also log: share of chunks filtered as Error, whether the chosen chunk holds a supporting paragraph,
  whether any kept chunk answers right.
- Cost: A2 about 1-2 GPU-h; A3 about 2-3 GPU-h.

## Stage B: the pre-registered test

- Data: dgslibisey/MuSiQue at the Round 23 pinned revision, dev answerable, the Round 23 permutation (seed 23).
  Positions 0-382 were used by Round 23 and 400-499 by Round 24, so: **dev = 500-539** (40 questions; L choice, smoke),
  **test = 540-739** (200 questions). Books exactly as Round 23 (own 20 paragraphs + train-split padding to 131072
  tokens, shuffled, hash logged). Frozen manifest written before any scored job.
- One prompt for every arm: MH_INSTR plus the OPRM IDK sentence (so the arms differ only in what text is read). An
  "Error" answer scores 0 everywhere.
- Arms:
  - **oprm_f** at the dev-chosen L (the rival, as published).
  - **sb_fill**: sentence BM25+PRF, 800 reader tokens, Round 23 code unchanged, re-read from an empty state (the claim).
  - Secondary arms: sb_L (same ranker filled to L tokens: equal final-read tokens with OPRM's chunk); dense_fill
    (DRAGON+ sentence retriever, 800 tokens; the retriever OPRM compared with); bm25_chunk (BM25 picks one L-token
    chunk: OPRM's chunk-level RAG setting); oprm_cc (OPRM's own multi-chunk variant, top-3 chunks read together, App.
    B.4); gold (supporting paragraphs; reader reference); qonly (no context; knowledge leak).
- **Primary tests (Holm over the two, two-sided, alpha 0.05):**
  1. sb_fill vs oprm_f, exact match, exact McNemar, n = 200.
  2. sb_fill vs oprm_f, token F1, paired sign-flip permutation test (100,000 flips, seed 25).
  "Beats" only if both pass Holm and point the same way. One passing = "mixed", reported as such.
- Power (honest): at 25% discordant pairs, n = 200 gives about 80% power for a 10-point em gain, but little for 5
  points. Round 23's 13/0 split would be far above that; a faithful OPRM will narrow it. An inconclusive result is
  reported with its paired interval, never as "no difference".
- Secondary: all secondary arms vs oprm_f (unadjusted, labelled exploratory); hop strata; questions qonly gets right
  removed; OPRM diagnostics (Error share, chosen chunk holds supports, any kept chunk right); reader tokens and wall
  time per arm; sb_fill selection holds the answer / all supports.
- Integrity: stats script checks ids against the manifest, refuses duplicates with different book hashes, and gives a
  verdict only on complete data (200 pairs for every primary arm). Missing rows are re-run before analysis.

## Steps and cost

1. Novelty check 10: done.
2. Code: oprm_f, LongBench loader and F1 scorer, dense_fill (DRAGON+ encoders), bm25_chunk, oprm_cc, Round 25 manifest
   builder; CPU tests (IDK filter on fake logits, Error ids, F1 against LongBench's scorer on fixed strings).
3. Stage A2 job (one account), then A3 (dev 500-539) and the smoke (3 dev questions, all arms, outputs hand-checked
   without arm labels).
4. Pre-register Stage B in DATA.md (time, manifest hash, code hash, chosen L) before any test job.
5. Test jobs: oprm_f on 200 questions (prefill ~128K + 64-128 question reads each; ~8-12 GPU-h), the other arms
   (~4-6 GPU-h). About 15-20 GPU-h over both accounts, plus Stage A 3-5 GPU-h.
6. Analysis, paper section, Codex review round 8 (medium), professor update.

## Risks

- The reader is weak (Round 23 gold em 0.32): every arm stays low, and reviewers may say so. A second reader
  (a 7B Mamba, e.g. Falcon3-Mamba-7B, which OPRM itself uses) would make it stronger; kept for Round 26.
- One dataset. 2WikiMultihopQA as a second dataset is the obvious follow-up.
- OPRM may come out much stronger once faithful; that is still a publishable, honest correction of Round 23.
- BM25 with PRF is not the strongest retriever; dense_fill and a learned multi-step retriever (Q-RAG 2511.07328) are
  the natural next steps, but adding them does not change the primary test.

## Open decisions

- n = 200 test questions (recommended) vs 300 (+5-6 GPU-h, more power).
- Whether to wait for Round 24 before starting Stage A (they are independent; Round 24 is still queued).

## Log

- 2026-12-14 13:05 PKT: Stage A2 pushed (lbm1-3). Read the authors' code (github.com/assafbk/OPRM
  eval_longbench_oprm.py; transformers_oprm @ 1a3d5995 generation/utils.py): last chunk padded to L with token 261,
  first-token log2 entropy, Error ids 33079/36638 (same in G1j), their RWKV prompt 'Instruction: ... Input: ...
  Response:', 20 new tokens. Codex (medium) compared oprm_f with it: chunk choice matches (docs/review/review_r25_oprmf.md).
- Change before pre-registration: Stage B will use OPRM's own LongBench musique prompt (with the Error sentence) for
  EVERY arm instead of MH_INSTR + Error sentence, so OPRM runs exactly as published and the arms still differ only
  in what is read. stage_ofdev (A3) already does this. Not pushed yet: A3 waits for the A2 result.
- Stage A2 result (2026-12-14 15:44 PKT, all 3 jobs done, n=200): LongBench F1 x100 vanilla 11.02, oprm_f 1K 25.22,
  2K 19.49, 3K 14.62, no-filter 2K 22.70. A2 PASS: the rebuild reproduces OPRM's published gain on its own task
  (their Table 13, Falcon-Mamba: 8.53 -> 20.52). 1K chunks were best; the Error filter did not help here
  (post-hoc, f1k vs nf p=0.31). Round 23's 0.00 for OPRM is therefore a setting effect (8K chunks, 128K, our
  prompt), not a broken method. Next: A3 (dev 500-539 at 128K), which needs the user's go-ahead (about 13 GPU-h).
- Stage A3 result (2026-12-15 03:02 PKT, n=40, dev 500-539 at 128K): F1 x100 oprm_f 1K 20.50, 2K 10.00, 3K 15.62;
  sb_fill 18.92; gold 45.23; qonly 4.01. Rule -> L = 1000 for Stage B (also best in A2). OPRM 1K costs about 335 s
  per question at 128K (sb_fill 2 s), so Stage B's OPRM arm alone is about 19 GPU-h at n=200. Next: write the
  remaining Stage B code (dense_fill, bm25_chunk, oprm_cc, sb_L, manifest, stats), smoke it, pre-register, push.
- 2026-12-16 14:02 PKT (user: "yes run the test"): Stage B code written (stage_oftest, make_r25_manifest.py,
  stats_r25.py, stats checked on simulated data) and a 3-question smoke pushed (oftsmoke, positions 500-502, account 1).
  NOTHING PRE-REGISTERED YET; no test question has been run. Changes before pre-registration, with reasons:
  1. CORRECTION, timing: the A3 seconds were not comparable. OPRM's 335 s included decoding an answer for every kept
     chunk (our diagnostic, not part of OPRM), and sb_fill's 2 s left out sentence selection. stage_oftest times
     selection + read + answer for every arm and decodes only OPRM's chosen chunk. Do not quote the A3 ratio.
  2. oprm_cc replaced by oprm_top3: the paper's CC uses k smaller chunks with total size L (App. B.4, reread
     2026-12-16), not three L-token chunks. Our arm reads the three lowest-entropy kept chunks (3L tokens); it is our
     variant and must not be called CC.
  3. PROPOSED, needs the user's decision: on dev (n=40) sb_fill - oprm F1 is -0.016, SD 0.30, so the two look tied and
     a superiority-only test would most likely be inconclusive. Proposed primary sequence: H1 not worse (F1, margin
     0.05), then H2 better F1, then H3 better em. Power for H1 if truly tied: about 64% at n=200, 91% at n=400.
- 2026-12-16 14:20 PKT: the user offered the remaining Kaggle quota (14 h per account, reset Saturday 2026-12-19) and
  left its use to us. Decision, before any test row: n = 400 (positions 540-939) with the H1 -> H2 -> H3 order above.
  Jobs are kept small; whatever does not fit before Saturday runs after the reset. No verdict and no look at the
  oprm-vs-sb_fill comparison until all 400 rows are in (stats_r25.py prints no verdict on partial data). Pre-registration
  (manifest, code hash, DATA.md row) follows once the smoke is checked.
- 2026-12-16 14:45 PKT: smoke passed (oftsmoke). STAGE B PRE-REGISTERED (DATA.md row; manifest sha 1bef74cbe1c9432e; stats sha 144d982d88b8ec62; n = 400).
  About 265 s per question for all arms, so about 30 GPU-h: oft1-4 (320 questions) now, oft5-6 (80) after 2026-12-19.
- 2026-12-16 14:47 PKT: oft1-4 pushed (positions 540-859), after the pre-registration commit 654fc54. The watcher prints
  only job status, not scores. Disclosure: 96 of the 400 test questions share a single-hop component with dev 500-539
  (manifest audit); dev only chose L.
- Idea for later (user, 2026-12-16): subject-verb-object table or graph with pronouns replaced by names. Triple graphs for
  multi-hop QA exist (HippoRAG 2405.14831, evaluated on MuSiQue). Round 23 audit: pronoun-opened answer sentences are
  17 of 522 links. The verb label, not the names, is the part that could reduce fan-out.
- 2026-12-16 21:23 PKT: oft6 cut to 900-933 and pushed on account 2's remaining quota; new oft7 covers 934-939. Only the sample range
  changed (kernel edited by hand, code blob b8e23afa2ea7f90d kept). Still n = 400, no comparison before all rows are in.
- 2026-12-19 13:56 PKT: STAGE B RESULT, 400/400 rows (oft5, oft7 done, failed stages none, frozen blob). sb_fill - oprm F1 -0.030,
  95% [-0.070, +0.011], sign-flip p=0.15; em +27/-32, p=0.60. H1 FAILED (lower end below -0.05); per the plan we stop
  there: not shown non-inferior, not shown worse. OPRM 20.9 F1 vs sb_fill 18.0; dense_fill 20.2 (exploratory). Cost: median
  230 s vs 4 s per question. Exploratory split: tie on 2-hop, sb_fill behind on 3-4-hop (-0.061). Paper must report H1 as failed.
