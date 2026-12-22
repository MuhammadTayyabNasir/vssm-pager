# Round 31 plan: short reads or splitting? And a fair clock for OPRM (written 2026-12-21, before code)

User go-ahead 2026-12-21: "Yes, small tests first" (before the full Round 30). Not pre-registered until the smoke passes.
Source: docs/review/review_fresh_2026_12_21.md, top changes 1 and 2.

## Part A (score test): is it the split, or just several short reads?
Round 29's control sb_matched read 800 x k tokens in ONE pass; the split reads 800 tokens per pass. sb_matched did worse
than sb_once, so long reads may simply hurt this reader. New control: the same number of short reads, without splitting.
- Data: MuSiQue-Ans dev, same revision and permutation, positions 1790-2189, n=400, never answered by any method.
- **auto_sb**: Rounds 28/29 unchanged. k = its number of steps.
- **sb_multi**: BM25+PRF ranking for the WHOLE question; read 1 = the first 800 tokens (this is sb_once), read 2 = the
  next 800 from the remaining ranking, ... k reads, each from an empty state with the whole question and our prompt.
  Answer = the read with the lowest first-token entropy (OPRM's choice rule, no Error filter).
- **sb_multi_err**: the same k selections with OPRM's prompt (Error sentence) and OPRM's Error filter + entropy choice.
- **sb_once**: read 1 of sb_multi.
- Score: of_scores(st_clean(raw)) token F1 for every arm.
- **Rule C (one claim, both parts needed, so no alpha split):** auto_sb - sb_multi > 0 AND auto_sb - sb_multi_err > 0,
  each two-sided sign-flip p < 0.05 (100,000 flips, seed 31). Pass: "the gain needs the split, not only short reads".
  Fail: the paper says short reads may explain the gain.
- Exploratory: auto_sb - sb_once (replication), both controls - sb_once, by hops, best-of-k oracle per control.
- No scores before 400/400.
- Power (SD 0.37-0.39, n=400): about 0.72 / 0.86 for a true +0.05 / +0.06 against one control; lower for both together.

## Part B (clock only): OPRM batched and with stored chunk states
No score claim. MuSiQue positions 1390-1402 (Round 29 questions, already scored).
- Machine as in every run: Kaggle, two T4s, model split by layer over them (one works at a time).
- Batch sizes 1, 4, 8, 16, 32 on the first 3 questions (a size that runs out of memory is recorded as such); the fastest
  size is then used on 10 other questions, beside size 1.
- **oprm_seq** (Round 29 code), **oprm_batch** (chunks in batches; the chosen chunk's state is kept, not re-read),
  **oprm_cached** (states of all chunks stored once, then only the question is read, in batches).
- **auto_sb** as timed in Round 29, and **auto_es**: the same with decoding stopped once the parsed text can no longer
  change (after the last numbered line; after the first non-empty answer line). OPRM's own answer decoding gets the same
  early stop in the batched and cached arms.
- Checks: batched OPRM must choose the same chunk as the sequential one (differences reported: fp16); auto_es must give
  the same steps and cleaned answers as auto_sb.
- Report: median seconds per question, and total time for m = 1, 2, 5, 10, 50 questions on one book:
  ours = index + m x (split + reads); batched = m x T; cached = build + m x query. We report the crossover even if
  cached OPRM is faster for large m.

## Cost
Part A about 45 s per question: about 5 GPU-h, 2 jobs of 200. Part B about 2.5 GPU-h. Smoke about 0.5. Total about 8.
Round 30 (19 GPU-h) then waits for the reset on 2026-12-26.

## Log
- 2026-12-21: stage_short, stage_optime in src/big_pager_rwkv7.py (blob c70c905745609b99); tools/tests/test_round31.py passed
  (early stop left all 400 Round 29 splits and 1,500 answers unchanged; batched/cached OPRM chooses like oprm_f on 300
  random cases; auto_sb and sb_once equal stage_fair's); test_fair.py still passes; stats_r31.py written and checked on
  simulated rows before any test row.
- 2026-12-21: smoke shsmoke v1 pushed on account 2 (positions 400-402; timing on 1390 and 1393). NOT pre-registered yet.
  Next: read the smoke (batched = sequential choice? memory? times), register (DATA.md row, blob, stats hash), push sh1,
  sh2, optime.
- 2026-12-21 09:20 PKT: smoke shsmoke COMPLETE, no failed stage (raw results/raw/round31/shsmoke). Part A runs as planned, 32-46 s
  per question after the first. Part B on one question: sequential 226 s; batched 4/8/16: 242/226/233 s, batch 32 out of
  memory; stored states: build 109 s + query 12.8 s = 122 s, although it does the same reads as the batched arm. The
  cause of the slower interleaved loop is not known; phase times are now logged. All arms chose the same chunk.
  Split 14.9 s, with early stop 7.5 s, same steps and answers; index 1.9 s.
- Changes before registration (Part B only): (1) OPRM's time for ONE question = the fastest of sequential, batched and
  build + query, per question; (2) stored states are also queried in batches of 32, 64 and 131, fastest counts, so that
  cached OPRM is timed at its best; (3) sweep: sizes 4/8/16 on 2 questions. Part A and rule C unchanged.
- 2026-12-21 PRE-REGISTERED: code blob 7887684bdd294755, stats_r31.py sha f291d9be07ba260f, rule C as written above, DATA.md row added. Jobs sh1 (account 1), sh2 and optime (account 2) pushed after this commit.
- 2026-12-21 09:23 PKT: sh1, sh2, optime v1 pushed, all RUNNING. Expected end about 11:45-12:00 PKT.
- 2026-12-22 RESULT: 400/400, no failed stage, registered blob and stats sha. Rule C PASSED (auto_sb 25.9 F1 vs sb_multi 20.2, +0.057 p=0.011; vs sb_multi_err 18.3, +0.076 p=0.0005). Clock (10 questions): batching did not speed up OPRM here (225 vs 229 s; 205 s of it is the chunk prefill); stored states cost 112 s once and 15 s per question; split 17 s, 8 s with early stop (same steps and answers 10/10). Stored-state OPRM catches the plain split at about 60 questions per book and never the early-stop split.
