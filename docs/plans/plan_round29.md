# Round 29 plan: is the split re-read fair? Against OPRM and against reading more (written 2026-12-19, before code)

User: "Yes, plan it" (2026-12-19), after Round 28. User go-ahead 2026-12-19: "yes, go ahread". Not pre-registered until the smoke passes.

## Why
Round 28 (pre-registered, n=300) showed the model's own split (auto_sb) beats one search (sb_once): 26.8 vs 21.2 F1,
p=0.014. Two questions stay open, both written as caveats in the paper (Section "Splitting the question"):
1. **Is it the splitting or just reading more?** auto_sb reads 800 tokens per step, about 2.75 steps, so about 2,200
   reader tokens; sb_once reads 800.
2. **Does it close the gap to OPRM as published?** Round 25B: sb_fill 18.0 vs OPRM 20.9 (H1 failed). Round 28 had no
   OPRM arm and used other questions.

## Novelty
Nothing new in the method; this is a fairness test of Round 28. Decomposition with per-step retrieval is known
(self-ask 2210.03350, least-to-most 2205.10625, IRCoT 2212.10509, EfficientRAG 2408.04259; docs/references.md R28-*).
The comparison with OPRM (chunked prefill from an empty state, arXiv 2505.07793) for a
frozen recurrent reader at 128K is, as far as our Round 28 search found, not reported elsewhere. No new search planned
unless the design changes.

## Data
MuSiQue-Ans dev, same pinned revision and permutation (seed 23), positions 1390-1789: 400 questions no method has
answered. Same 128K books (training-split padding). n fixed at 400.

## Arms (one row per question)
- **oprm**: OPRM as published, frozen from Round 25B (L=1000, Error filter, entropy choice, its LongBench prompt with
  the Error sentence, 20 new tokens). Reuse oprm_f / of_* code unchanged.
- **auto_sb**: Round 28 unchanged (4-shot split, rows 0/13900/14547/18123, greedy 90 tokens, <=5 steps, fallback whole
  question; per step sentence BM25+PRF 800 tokens, empty-state read; OPRM prompt without the Error sentence).
- **sb_matched** (new): ONE sentence BM25+PRF search for the whole question with budget 800 x k, where k is the number
  of steps auto_sb wrote for that question (k=1 -> 800). Read once, same prompt as auto_sb. This holds total reader
  tokens equal per question.
- **sb_once**: Round 28 unchanged (800 tokens), kept for continuity with Round 28.
Each method keeps the prompt it was validated with (OPRM: with Error sentence, as in Round 25B; ours: as in Round 28).
This is disclosed; it is the fair "each at its own best" comparison.

## Score
Token F1 of the cleaned answer, Round 28's cleaner for our arms, Round 25B's scorer for oprm (both use of_scores;
check they agree on a shared fixture before pre-registration). Exact match secondary.

## Rules (to be frozen before any test row)
Overall alpha 0.05 split in two families, 0.025 each:
- **Family A, splitting vs reading more.** A1: auto_sb - sb_matched > 0, sign-flip p < 0.025 (100,000 flips, seed 29).
- **Family B, against OPRM, fixed order, stop at first failure.** B1 not worse: auto_sb - oprm, lower end of the
  97.5% paired bootstrap interval > -0.05 (same margin as Round 25B). B2 better: sign-flip p < 0.025.
Exploratory (unadjusted): sb_matched - sb_once (does reading more help at all), F1 by 2/3/4 hops, per-question time,
answer-in-text rates.
No score comparison before 400/400 rows; missing positions are rerun with the same code before any verdict.

## Power (from our own data, before any Round 29 row)
Paired SD of F1 differences: 0.39 (Round 28, auto_sb - sb_once), 0.41 (Round 25B, sb_fill - oprm).
Guess for auto_sb - oprm: Round 28 gain +0.055 minus Round 25B gap -0.03 = about +0.025.
- B1 (not worse by 0.05) if the true difference is +0.025: about 0.9 at n=400.
- B2 (better) if +0.025: about 0.2, so B2 will most likely be inconclusive; we say so now.
- A1 at alpha 0.025, n=400: power 0.47 / 0.68 / 0.84 for a true +0.04 / +0.05 / +0.06 (SD 0.37). Reading more may
  explain part of Round 28's gain, so A1 may well fail; that is an answer too.

## Cost (from Rounds 25B and 28 timings, T4)
About 230 s per question for oprm plus about 30 s for the other three arms: about 260 s per question, about 29 GPU-h
for 400. Account use this week so far about 5 h (justtayyab) and about 2 h (muhammadmobeennasir) of about 30 h each,
so it fits: 8 jobs of 50 questions (about 3.6 h each), 4 per account, two at a time. Wall time about 8 hours.

## Steps
1. Code: stage_fair in src/big_pager_rwkv7.py reusing oprm_f and stage_auto's pieces (no change to either); sb_matched
   via sent_select with budget 800 x k. Unit test with the fake model (tools/tests/test_fair.py): oprm and auto_sb
   reproduce Round 25B / Round 28 outputs on cached fixtures; sb_matched budget = 800 x k.
2. Smoke on dev positions 400-402 (never scored): every arm runs, oprm answers match Round 25B's smoke style, timings.
3. Pre-register: DATA.md row, this plan's rules frozen, stats_r29.py (refuses scores before 400/400), commit hash.
4. Push 8 jobs (fair1-8), watcher with RD=round29.
5. At 400/400: stats_r29.py, DATA.md, paper section "Splitting the question" and its caveats, report.

## Risks
- OPRM is the long pole (about 90% of GPU time). A dropped job means rerunning only its positions.
- sb_matched at 2,200-4,000 tokens: the reader may do worse with more text (Round 25B sb_L at 1,000 tokens was no better
  than sb_fill at 800). That would favour auto_sb for a reason worth reporting, not hiding.
- Prompts differ between oprm and our arms (disclosed above).

## Log
- 2026-12-19: plan written. Waiting for the user's go-ahead to write code and spend about 29 GPU-h.
- 2026-12-19 21:50 PKT (user: "yes, go ahread"): stage_fair written (src/big_pager_rwkv7.py), jobs fairsmoke + fair1-8 in
  make_jobs.py, tools/tests/test_fair.py PASSED (auto_sb and sb_once identical to Round 28's stage_auto on 3 real
  questions; sb_matched budget 800 x k, tokens <= budget; OPRM called with L=1000, Error filter, 20 tokens, chosen-only),
  tools/stats/stats_r29.py checked on simulated data and refuses scores before 400/400. Decision fixed here: ONE scorer
  for every arm, of_scores(st_clean(raw)) (Round 25B scored OPRM on its raw output; raw-output F1 is logged as
  <arm>_rawf1 and reported as secondary). Smoke fairsmoke (dev 400-402) pushed on account 1.
- 2026-12-19 (before pre-registration): Codex review (medium, docs/review/review_r29_log.txt). Arms, prompts and scorer:
  no problem found. Accepted and fixed: (a) stats_r29.py computed B2's p before B1 and printed an unregistered
  'worse' verdict; now B2 is computed only if B1 passes and the 'interval below 0' line is labelled descriptive.
  (b) Wording: sb_matched equals auto_sb's context BUDGET (800 x k), not its exact tokens (whole-sentence packing
  leaves different slack; auto_sb also reads k prompts); reported as 'equal context budget'. OPRM prefills every
  1,000-token chunk (about 131 per book) plus the winner; oprm_tokens logs only the chosen chunk, so the paper
  states OPRM's per-question read as about 132K tokens. (c) Timing: sb_matched needs k from the split; stats also
  print sb_matched_s + plan_s. Not changed: the plan's 'fixture comparison' for OPRM is replaced by the fact that
  stage_fair makes the same oprm_f call as stage_oftest (L=1000, idk=True, 20 tokens, 'chosen'; checked by test
  and by Codex), whose chosen-only path matched full decoding 3/3 in the Round 25B smoke. Code (src) unchanged.
- 2026-12-20: smoke passed (3/3, failed stages none; auto_sb/sb_once answers identical to Round 28 autosmoke on 400-402;
  OPRM 538 s first question (warm-up), then 230 s). PRE-REGISTERED: DATA.md row; code blob 6dcf136c5584f84a; stats sha256
  e39f3995130f04d7; n = 400 fixed. fair1-8 pushed after this commit.
- 2026-12-20 16:53 PKT (user: "update"): fair1, fair2, fair5, fair6 COMPLETE, 50/50 rows each, failed stages none
  (12,459 / 13,285 / 14,606 / 12,464 s); 200/400 in, scores not looked at. fair3, fair4 (account 1) and fair7, fair8
  (account 2) pushed 16:55-17:00 PKT (two pushes retried after a connection reset; one version each). No background
  watcher (user rule): statuses are checked when the user asks.
- 2026-12-21 RESULT, 400/400 rows (fair3/4/7/8 downloaded 08:08 PKT; 12,531-13,635 s each; failed stages none). Registered
  stats script unchanged. ALL THREE RULES PASSED: A1 splitting beats one search of equal context budget (+0.087 F1,
  p=0.0001); B1 not worse than OPRM as published (97.5% lower end +0.004 > -0.05); B2 better than OPRM (+0.057,
  p=0.0136 < 0.025). F1 x100: auto_sb 27.3, oprm 21.6, sb_once 21.9, sb_matched 18.6. One bigger search does not help
  (it scores below one 800-token search, n.s.), so Round 28's gain comes from splitting, not from reading more.
  Cost: median 19 s per question (including the split) vs 230 s for OPRM. Caveats: MuSiQue only, one model, one
  prompt per method, padded books; 4-hop questions stay low for every method (16.1 at best).
