# Round 27 plan: whole paragraphs or loose sentences for the recurrent reader? (written 2026-12-17 07:24 PKT, before code and before any row)

User: "yes test it" (2026-12-17), with 90 min of GPU quota left on account 1 and 30 min on account 2.

## Why
Round 26: with searched sentences, 61 of 70 failures of sb_steps began at a step whose page was touched by the selection.
The selection is loose sentences without their page title, so "he was born in ..." has no name. Hypothesis: whole
paragraphs (title included) at the SAME number of tokens are easier to read.

## What is not new
Retrieval granularity (sentence, proposition, passage) and "retrieve small, read the parent" are known ideas (e.g. Dense X
Retrieval, arXiv 2312.06648). No novelty claim; this decides which selection our method should use.

## Design choice made on CPU first
tools/stats/r27_coverage.py on positions 408-447 (Round 26 questions, design only) compares paragraph rankers. Rule: use
para_bm (BM25 over paragraphs) unless para_prf (with PRF) has a higher "all steps ans" at 800 tokens in steps mode.

## Data
MuSiQue-Ans dev, pinned revision, permutation seed 23, **positions 940-1089 (150 questions, never read by any method)**.
Same 128K books. Single-hop facts can be shared with earlier positions (disclosed for Round 25 too); nothing is trained.

## Arms (Round 26 prompt, cleaning and 20 new tokens; every selection at most 800 tokens, read from an empty state)
- sb_once / pb_once: sentence BM25+PRF / whole paragraphs, whole question.
- sb_steps / pb_steps: the same two searches per sub-question, own earlier answers filled in.
- tb_steps: the SAME sentence ranking as sb_steps, but each paragraph's title is put before its first chosen sentence
  (titles count in the 800). Separates "the title was missing" from "the paragraph was cut up".
The sub-questions are MuSiQue's own (written by people): *_steps are upper references, not a usable system.

## Score and rules (fixed now)
Token F1 of the cleaned last answer; paired sign-flip test, 100,000 flips, seed 27; n fixed at 150, no verdict before all
150 rows are in. In this fixed order, stopping at the first failure:
- P1 (primary): pb_steps - sb_steps > 0 with p < 0.05.
- P2: pb_once - sb_once > 0 with p < 0.05.
If P1 is significantly negative, report whole paragraphs as worse. tb_steps - sb_steps is reported as explanation only.
Also reported: em, containment of the answer (Round 26's lenient mark, now named in advance as secondary), and per step
whether the needed answer was inside the read text.
Power: with Round 26's spread (SD about 0.47 per pair) 150 questions detect about 0.11 F1 with 80% power; smaller
effects will look like a tie.
Round 25 Stage B (locked) is not changed by any result here.

## Cost
About 70 min including loading on account 1; the stage stops cleanly after 4,500 s, the rest would run after 2026-12-19.

## Log
- 2026-12-17 07:35 PKT, before the push: coverage on 408-447 (40 questions, 800 tokens, true earlier answers; results/raw/round27/).
  Steps mode, share of questions with every step's answer in the read text: sentences 0.62, sentences with titles 0.62,
  para_bm 0.82, para_prf 0.78. Rule -> **para_bm (prf false)**. Whole question at once: sentences 0.25, para_bm 0.07,
  para_prf 0.12, so P2 is expected to fail; the arms are kept as fixed above. Any gain in P1 can therefore come from
  finding more as well as from easier reading; stats_r27.py splits step F1 by whether the fact was in the text.
- tools/tests/test_para.py: all passed (the sentence arm equals sent_select's sb_fill token for token).
- Stage stop 4,500 s; no verdict before all 150 rows.

## Result (2026-12-17, n=150)
P1 fails: whole paragraphs +0.048 F1 over loose sentences, 95% [-0.025, +0.119], p=0.19. P2 not tested. Titles did not help
(-0.041, p=0.14). The hypothesis "loose sentences are harder to read" is NOT supported: when the fact was in the text,
step F1 was 0.57 (sentences), 0.50 (with titles), 0.53 (paragraphs). Round 26's hand reading is corrected accordingly.
Losses split in two: every needed fact is read for only 0.45-0.55 of questions, and even then the final F1 is about 0.45.
Post hoc: small steps beat the whole question on fresh questions (sentences +0.087, p=0.008; pooled with Round 26 +0.078,
p=0.004). Not pre-registered as a test, and the steps are human-written. Next candidate: an automatic splitter, with
a novelty check, its own pre-registered test and fresh questions (positions 1090+).
