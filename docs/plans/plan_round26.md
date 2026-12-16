# Round 26 plan: is the reader or the one-shot question the bottleneck on MuSiQue? (diagnostic, written 2026-12-16, before code)

User idea (2026-12-16): divide the question and solve the parts one by one.

## Why
Round 23, 330 questions, strict exact match (counted 2026-12-16, post hoc): 36 right with sb_fill; 59 lost where the gold
read is right but the selection misses something; 21 lost where the selection holds everything and gold is right; 214
(65%) where the reader fails even on the gold paragraphs. Better search alone can reach at most about the gold score.

## What is not new
Decomposing a question and answering the parts in turn is known (self-ask, IRCoT, both cited in the paper). MuSiQue
itself ships the decompositions. This round makes no novelty claim; it decides where to work next.

## Data
MuSiQue-Ans dev, pinned revision, permutation seed 23, positions 400-499 (100 questions). Round 24 used their paragraph
texts for word tagging only; no method has answered them. Same 128K books as Rounds 23 and 25.

## Arms (one prompt for all: OPRM's LongBench prompt WITHOUT the Error sentence, 20 new tokens)
- gold_once: all gold paragraphs, the whole question.
- gold_steps: all gold paragraphs, the dataset's sub-questions in order; "#k" is replaced by the model's OWN answer k.
- gold_easy: each sub-question with only its own paragraph and the TRUE earlier answers. Upper reference: can the reader
  do one hop at all?
- sb_once: sentence BM25+PRF, 800 tokens, whole question.
- sb_steps: per sub-question (own earlier answers filled in) a new sentence BM25+PRF search, 800 tokens, then a read.
"E >> r" sub-questions become "What is the r of E?". An arm's answer is its last step's answer. The sub-questions are
written by people, so *_steps are upper references for any automatic splitter, not a usable system.

## Score and rules (fixed now)
Token F1 of the cleaned answer (first non-empty line, "Answer:"/"Response:" and outer punctuation removed; reasoning or
chat openings count as empty), the same cleaning for every arm. Paired sign-flip test, 100,000 flips, seed 26.
- D1: gold_steps - gold_once at least +0.10 with p < 0.05 -> asking in one go is a real part of the problem.
- D2: sb_steps - sb_once at least +0.05 with p < 0.05 -> build an automatic splitter next (after a novelty check).
- D3: gold_easy below 0.60 -> the reader fails single hops; change the reader before anything else.
D1 and D2 fail and D3 does not fire -> errors are in joining or in the sub-question wording; read the outputs by hand.
Exploratory: this is a decision aid, not a claim. A claim needs fresh questions (positions 940+).

## Cost
About 1 minute per question, under 2 GPU-h. Runs after the quota reset (2026-12-19), behind oft5 and oft6.

## Result (2026-12-16, n=100)
No rule fires: D1 +0.089 F1 (p=0.062), D2 +0.065 (p=0.17), D3 gold_easy 65.8. Both step effects are positive but miss the
bars fixed in advance, so no splitter is built on this evidence alone. Hand reading (post hoc): (1) the reader does most
single hops when it sees only the right page (0.72 lenient); (2) with searched sentences the failure is mostly reading,
not finding: 61 of 70 failures start at a step whose page was touched by the selection. "Touched" is generous: the
selection holds loose sentences of a page without its title, so the needed sentence itself may be missing.
Candidate next test: read a few whole paragraphs (with titles) instead of scattered sentences, at equal tokens.
