# Round 30 plan: OPRM as published on BABILong (written 2026-12-20, before code)

User: "Yes, plan it" (2026-12-20), after the fresh independent review (docs/review/review_fresh_2026_12_20.md, score 3/10).
User go-ahead to build: "Yes, build it" (2026-12-20). Not pre-registered; nothing pushed.

## Why
The review's first major point: every BABILong "beats OPRM" result (Rounds 11-22) uses OUR OPRM: no Error filter, our
BABILong prompt, and chunks of 2K-32K. OPRM run as published (Round 25: their LongBench prompt, Error filter, 1K chunks,
reproduced on LongBench MuSiQue 11.0 -> 25.2 F1) was only ever run on MuSiQue, where our method was not shown
non-inferior (Round 25B: 18.0 vs 20.9 F1). In Round 21, OPRM got better as chunks shrank (qa4 0.10 at 32K -> 0.45 at 2K),
and the sweep stopped at 2K. So the BABILong headline may be a weak-baseline effect. This round tests it.

## What OPRM's authors did (checked 2026-12-20, arXiv 2505.07793 v2, HTML read in full by a fetch agent)
- They never evaluate on BABILong (benchmarks: associative recall, LongBench / LongBench-E, LongBench v2, InfiniteBench,
  NIAH, SQuAD-based document retrieval). So "as published" on BABILong can only mean: their method and their QA prompt.
- Chunk size L is tuned per model from {1000, 2000, 3000} on LongBench; no experiment uses L < 1000.
- The Error filter is used for their document-QA tasks (single- and multi-document QA), not for summarisation or code.
  BABILong is document QA, so the filter applies.
Our choice, fixed now: L = 1000 (their smallest setting; best in our Round 25 A2 on LongBench and A3 at 128K), the
Error filter on, their LongBench multi-document QA prompt (of_prompt with idk=True), 20 new tokens, chosen chunk only
decoded. This is the exact Round 25B call (oprm_f), only the text changes. No dev tuning of L: 1K was already chosen twice
on other data, and tuning on BABILong would need about 8 extra GPU-h.

## Novelty
Not a method round; it is a baseline-strength check that a reviewer asked for. No new literature search needed.

## Data
RMT-team/babilong-1k-samples, config 128k, tasks qa1-qa5, samples 600-649 (n = 50 per task, 250 in all). The highest
sample used before is 599 (Round 17e used 500-599 for qa2/qa3; Round 22 used 500-549 for all tasks), so 600-649 is
fresh for every method. n is fixed.

## Arms
- **oprm_pub**: OPRM as published (above). An "Error" answer counts as wrong.
- **sg16**: the sentence name-link rule, frozen since Round 17e, run through stage_mfgold unchanged (the Round 22 path,
  with conds sg16, sb_fill, qonly), our BABILong prompt.
- **sb_fill**: sentence BM25+PRF, 800 tokens, same stage (secondary).
- **qonly**: question only (floor check).
Each method uses the prompt it was built for (as in Round 22 and Round 29); disclosed.

## Score
babi_ok (the target word in the answer), the BABILong scorer used for every BABILong result in the paper, for every arm.

## Rules (to be frozen before any test row)
- **PRIMARY P1:** sg16 vs oprm_pub pooled over the 250 questions, exact two-sided McNemar, p < 0.05; the direction is
  read after the test. If sg16 wins: the BABILong claim survives OPRM as published. If OPRM wins: the paper says the
  BABILong advantage was a weak-baseline effect and drops it from the abstract. If neither: say so.
- Secondary (Holm over the 5 tasks): sg16 vs oprm_pub per task. Exploratory: sb_fill vs oprm_pub pooled; oprm_pub vs
  Round 22's OPRM on different questions (descriptive only); share of questions where every chunk said Error.
- No comparison before 250/250 rows; missing rows are rerun with the same code.

## Power
Round 22 (same tasks, our OPRM): sg16 +0.28 pooled, wins/losses 67/13 of 191. If the published OPRM halves that gap
(+0.14) with about 25% discordant pairs, P1 has power above 0.95 at n = 250. If the two are truly tied, P1 will be
inconclusive, which is itself the answer to the reviewer.

## Cost (from Round 25B timings, T4)
oprm_pub about 230 s per 128K question (131 chunks of 1K + the chosen one): about 16 GPU-h for 250. The sentence arms
cost about 40 s per question including the index (Round 22: 6,000 s cap for 150): about 3 GPU-h. Total about 19 GPU-h,
in 6 jobs (one per task for OPRM, qa1-qa5 50 questions each at about 3.2 h; one job for all sentence arms).
Kaggle allows 2 GPU jobs at a time per account.

Quota: after Round 29 (8 x about 3.7 h) this week's use will be about 20 h (justtayyab) and 17 h (muhammadmobeennasir)
of about 30 h each, so about 23 h left in total. Rule fixed now: start Round 30 this week only if Round 29 needs no
reruns and at least 20 GPU-h remain across both accounts; otherwise after the reset on Saturday 2026-12-26.

## Steps
1. Code: a small stage `oprmbabi` that loads BABILong-1k like stage_oprmsweep, builds OPRM's prompt from the BABILong
   context and question (of_prompt idk=True), calls oprm_f(L=1000, idk=True, 20 tokens, "chosen") and scores with
   babi_ok; logs the chosen chunk, the Error count and seconds. No change to oprm_f, stage_mfgold or babi_ok.
2. Test on CPU with a fake model (tools/tests/test_oprmbabi.py): prompt text, chunk cuts, Error handling, scoring.
3. Smoke on already-used samples (qa1 and qa3 128K, samples 0-1): every arm runs; OPRM time per question.
4. Fresh independent review (no Codex) of the code and the stats script, then pre-register (DATA.md row,
   code blob, stats_r30.py hash).
5. Push, watch, analyse at 250/250, write into the paper (abstract, claims, Section on OPRM, Limitations).

## Risks
- OPRM's LongBench prompt calls the context "passages"; BABILong's book is one story with facts inside. That is how a
  user of OPRM would run it on new data; we keep it and say so.
- If many chunks answer something other than Error (the facts are short and the filler is a novel), the entropy choice
  may pick a wrong chunk: that is the method, not a bug.
- The quota is tight this week; the start rule above handles it.

## Log
- 2026-12-20: plan written. Waiting for the user's go-ahead to build it and spend about 19 GPU-h.
- 2026-12-20 (user: "Yes, build it"): built, nothing pushed. Changes before any row, with reasons:
  1. SCORER: babi_ok reads only the first 3 words, but OPRM's prompt invites full sentences ('Mary is in the bathroom'),
     which babi_ok would mark wrong. Primary scorer for EVERY arm is now ob_score6 (target among the first 6 words of
     the first non-empty line, 'Answer:' removed), recomputed in stats_r30.py from the logged raw outputs; babi_ok is
     reported as secondary. Our sentence arms decode at most 5 tokens (stage_mfgold max_new), OPRM 20, as published.
  2. JOBS: one job per task (ob1-ob5), each running stage_mfgold (sg16, sb_fill, qonly; Round 22 path unchanged) then
     stage_oprmbabi on the same 50 questions; smoke obsmoke on qa1/qa3 samples 0-1.
  3. stats_r30.py: Holm step-down fixed (after the first non-significant task the rest are n.s.), found on simulated data.
  tools/tests/test_oprmbabi.py PASSED. Fresh independent review of code and stats running (Codex no longer used).
- 2026-12-20: fresh independent review of code and stats (docs/review/review_r30_fresh.md): code matches the plan, McNemar and
  Holm correct, no crash risk. ONE real unfairness, fixed before any row: the 6-word scorer cut off OPRM's natural qa4
  sentence ('The kitchen is east of the bedroom', target at word 7) and gave a 20-token list credit for any item.
  New PRIMARY scorer for every arm (stats_r30.py fw): the FIRST word of the first non-empty line that is a possible
  answer of the task (all targets of its 50 test rows) and not a word of the question; correct if it equals the
  target. s6 and babi_ok are secondary. Checked on hand cases (qa1/qa4/qa5 sentences, lists, Error). The smoke will be
  read for OPRM's real answer styles before pre-registration; any further scorer change must come before then.
- 2026-12-21 08:2x PKT: smoke obsmoke v1 pushed on account 1 (justtayyab), RUNNING. Code blob c5437fc69dbac1ce; test_oprmbabi passed. Quota reported by the user before the smoke: 10 h 29 min (account 1), 12 h (account 2). Not pre-registered yet. Planned split: 2 of ob1-ob5 on account 1, 3 on account 2 (about 3.8 h each), so account 2 is tight.
- 2026-12-21: smoke obsmoke v1 COMPLETE, downloaded to results/raw/round30/obsmoke. Full run waits for the quota reset (2026-12-26); Round 31 goes first (user decision).
- 2026-12-21 smoke check: sg16 0/4, sb_fill 1/4, OPRM 0/4 under the target-word reading (n=4, no claim). Checked for a bug:
  the only shared function changed since Round 22 (cf1x8k) that these arms use is sent_select, and only by options that are off by
  default. Both qa1 questions have large sg16 selections (181, 233 tokens); in earlier runs such questions score
  0.29-0.36 against 0.93-0.97 when the selection is under 150 tokens. With qa3 near 0.45, 0/4 is unlucky, not a fault.
  OPRM answers in sentences, places or a repeated "Response:"; about 200 s per question.
- 2026-12-22 PRE-REGISTERED (user asked to use the 8 h + 7 h left): rules and fw scorer as above, blob 7887684bdd294755, stats_r30.py sha 22d020f684f2addd. ob1, ob2 (account 1) and ob3, ob4 (account 2) pushed; ob4 has a 9,000 s OPRM time cap to stay inside the quota, so its last positions and ob5 run after the reset.
- 2026-12-22 16:56 PKT: ob1-ob4 COMPLETE, no failed stage: qa1, qa2, qa3 50/50; qa4 oprm 46/50 (time cap), sentence 50/50. 196/250; nothing compared. After the 2026-12-26 reset push ob4b (qa4 646-649, account 1) and ob5 (qa5, account 2), both built with blob 7887684bdd294755.
- 2026-12-22 16:58 PKT: 1 h left per account. Pushed ob4b (qa4 646-649, acct 1), ob5b (qa5 611-617, acct 1), ob5a (qa5 600-610, acct 2), blob 7887684bdd294755. ob5 is thereby split; after the 2026-12-26 reset only qa5 618-649 (32 questions) plus any missing positions remain. Same code, same n, nothing compared.
- 2026-12-22 20:21 PKT: ob4b (4/4), ob5a (11/11), ob5b (7/7) COMPLETE, no failed stage: 218/250, nothing compared. ob5c (qa5 618-621) pushed on account 2 with its last 29 min. After the reset: qa5 622-649 (28) plus any missing.
- 2026-12-23 09:44 PKT: ob5c COMPLETE (4/4), no failed stage: 222/250, nothing compared. Left: qa5 622-649 (28), job ob5d built (account 1, about 2 GPU-h), push after the 2026-12-26 reset (not ob5, which would repeat 600-621).
- 2026-12-26 11:05 PKT: quota reset. The last 28 pushed as two halves with the same code blob 7887684bdd294755 and settings: ob5d qa5 622-635 (account 1), ob5e 636-649 (account 2). Nothing compared yet.
- 2026-12-26 15:10 PKT: ob5d, ob5e COMPLETE (14+14), no failed stage: 250/250. stats_r30.py (sha 22d020f684f2addd) run once: P1 sg16 better, +107/-6, p=5.2e-25 (0.656 vs 0.252). Written into main.tex (Section oprmbabi) and main_short.tex.
