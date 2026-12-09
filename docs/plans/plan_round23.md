# Round 23 plan: replication on a second, non-bAbI multi-hop dataset

Written 2026-12-09, after Codex review round 5 (docs/review/review_r5.md); design revised the same day after Codex design review r6. Status: PLAN, not yet pre-registered (smoke 2 pending).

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

## Design (revised 2026-12-09 after Codex design review r6, docs/review/review_r6_design.md; to be pre-registered in DATA.md before any scored job)

- **Data:** dgslibisey/MuSiQue at pinned revision c8f4f8c9465fb69d31a8eae894c3fd509c4ca321, dev split (2417 answerable).
  Questions in a fixed random order (seed 23). Frozen lists in tools/stats/r23_manifest.json
  (tools/stats/make_r23_manifest.py): **dev** = positions 0-19 (only to choose OPRM's chunk size, 2K vs 8K; tie -> 8K);
  **test** = positions 20-352 without the smoke positions 200-202 (**330 questions**, D7); **P1 subset** = positions
  20-119 (the 100 questions that also get OPRM). Overlap audit: 21 test questions share a single-hop component with
  a dev question (dev only picks OPRM's size; reported); none with the smoke questions.
- **Books (D3, D4):** the question's own 20 paragraphs (gold + MuSiQue's hard distractors) plus padding paragraphs
  drawn at random from the **train** split (never a paragraph with one of the question's own titles; no answer-based
  filter, incidental answer hits are counted), until the original rendering reaches 131072 tokens; then shuffled
  (seed 23000 + index). One paragraph list per question serves both renderings; the lower-cased copy is about 5%
  longer (~137.5K). Book hash logged per row.
- **Answers and scoring (D2):** every arm generates up to 24 tokens (the longest shortest-alias is 21 tokens; median 3)
  and stops at the first line. PRIMARY score: normalised first line equals the answer or an alias (em). Secondary:
  token F1 and the old containment-in-10-tokens. The smoke outputs are hand-checked without arm labels.
- **Arms (original text):** sg16, sgfill (name links over sentences); sb_m16 (BM25+PRF at sg16's own reader tokens),
  sb_fill (800 tokens); **lcs** versions of all four (selection on lower-cased sentence text and question, reading
  the original spans: removes the capital-letter cue from selection only); **diagnostics** sg16_noobj (no "the X"
  object word) and sg16_noexp (no name expansion) (D5); gold (supporting paragraphs; a reference, not a ceiling);
  **gold_m1** (gold without the first-hop paragraph) (D6); qonly; OPRM at 2K and 8K on dev, at the chosen size on P1
  (also logged: some chunk right; some chunk holds every supporting paragraph).
- **Lower-cased copy (mhqa_lc):** sentence arms, gold, gold_m1, qonly. No OPRM, so no lower-cased P1.
- **Primary tests (exact two-sided McNemar on em; Holm over the two, direction read after Holm):**
  1. P1: sg16 vs OPRM at the dev-chosen size, n = 100 (a system comparison, not proof of multi-hop reasoning).
  2. P2: sg16 vs sb_m16 at equal tokens, n = 330 (name links vs keyword search; attributed to the whole frozen rule
     unless the diagnostics isolate the links).
  Power (Codex, 30% discordant pairs): P2 at n = 330 has about 85% power for a 10-point gain; P1 at n = 100 about 66%
  for 15 points, so an inconclusive P1 is read through its paired interval, never as "no effect".
- **Secondary:** f1 / cont10 versions; lcs and lower-cased results; diagnostics vs sb_m16; sgfill / sb_fill vs OPRM;
  gold vs gold_m1; hop strata (descriptive); P1 where qonly is wrong; OPRM any-chunk and all-supports-chunk rates;
  token gaps and empty selections; incidental answer hits. "allsup" = the selection touches every supporting
  paragraph (any overlap), not proof that the facts were read.
- **Integrity (D1):** tools/stats/stats_r23.py checks ids against the manifest, stops on conflicting duplicates (book
  hash, id or any arm differing between jobs), and gives a verdict only with complete data (20 dev with both sizes,
  100 P1 pairs, 330 P2 pairs); otherwise it prints provisional numbers. Missing rows are re-run before analysis.
- Report every outcome. If P2 fails, the name-link claim is scoped to bAbI-style text in the abstract and conclusion.

## Steps and cost

1. Novelty check 8: done (docs/plans/plan_round07.md).
2. Code (stage_mhqa and helpers in src/big_pager_rwkv7.py) and CPU test (tools/tests/test_mhqa_builder.py): done,
   revised after review r6.
3. Smoke (positions 200-202, all arms, ~0.6 GPU-h): mqsmoke2 (revised code). mqsmoke (first version) is obsolete.
4. Pre-register in DATA.md (with time, manifest and code hashes) once smoke 2 passes the blind scoring check.
5. Runs after the weekly quota reset (estimates): dev OPRM 2K+8K on 20 questions (~2 GPU-h); OPRM at the chosen size
   on the 100 P1 questions (~3-6 GPU-h); sentence, lcs, diagnostic, gold, gold_m1, qonly arms on 330 questions plus
   the lower-cased copy (~8-10 GPU-h). About 15-18 GPU-h over both accounts.
6. Analysis, paper section, meeting notes, Codex review round 7.

## Decisions for the user / professor

- Dataset: MuSiQue-Ans (recommended) or HotpotQA, or both (both adds ~5 GPU-h).
- n = 100 test questions (recommended; each extra 20 questions costs about 1.1 GPU-h for OPRM 2K).
- Whether to wait for the professor's view on venue/second dataset before spending the GPU hours.
