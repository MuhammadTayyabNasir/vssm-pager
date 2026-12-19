# Round 28 plan: can the reader split the question itself? (written 2026-12-19, before any test row)

User: "limit refreshed push what ever you want to on kaggle" (2026-12-19). Follows Rounds 26-27: with MuSiQue's
human-written sub-questions, asking step by step beat asking in one go (post hoc, +0.078 F1, n=250, p=0.004).

## Novelty check (2026-12-19, web search; nothing claimed beyond this)
Question decomposition for retrieval QA is well known: self-ask, least-to-most, IRCoT (cited in the paper), and on
MuSiQue e.g. EfficientRAG (arXiv 2408.04259), SEARCH-R (arXiv 2604.24515, trains a small decomposer), Hi-Q (arXiv
2608.30468, reports self-ask and least-to-most on MuSiQue with GPT-3.5). All use attention readers. We found no work
where a frozen recurrent (RWKV/Mamba) model splits the question and each step re-searches a 128K book and reads from an
empty state. That pairing is the narrow new part; it is an engineering result, not a new idea.

## Method
The same frozen RWKV-7 7.2B writes the split: a fixed 4-shot prompt (MuSiQue TRAIN rows 0, 13900, 14547, 18123, the
first answerable 2hop, 3hop2, 3hop1, 4hop1 in train order; "E >> r" written as "What is the r of E?"), greedy, at most
90 tokens, numbered lines continuing "1.", at most 5 steps; nothing usable -> the whole question as one step.
Each step: #k filled with the model's own answer k, a new search, a read from an empty state (Round 26 prompt and
cleaning, 20 tokens). The answer is the last step's answer.

## Arms (800 tokens each)
- sb_once: our method (sentence BM25+PRF, whole question).
- auto_sb: the model's own split, sentence BM25+PRF per step.
- auto_pb: the model's own split, whole paragraphs by BM25 per step.
- human_sb: MuSiQue's split, sentence search per step (reference, not a system).

## Data
MuSiQue-Ans dev, pinned revision, permutation seed 23, **positions 1090-1389 (300 fresh questions)**, same 128K books.
Jobs auto1 (1090-1239, account 1) and auto2 (1240-1389, account 2). n fixed at 300; no verdict before all rows are in.
Smoke on 400-405 (already used) only checks that the split is parsed; a parse fix after it is logged here before the test.

## Rules (fixed now), token F1 of the cleaned last answer, paired sign-flip test, 100,000 flips, seed 28
In fixed order, stopping at the first failure:
- A1 (primary): auto_sb - sb_once > 0 with p < 0.05.
- A2: auto_pb - sb_once > 0 with p < 0.05.
If A1 is significantly negative, report the automatic split as harmful. Secondary, reported: em, answer containment,
human_sb - auto_sb (how much a better splitter could add), steps written vs true hops, share falling back to one step.
Power: SD about 0.47 per pair -> 300 questions detect about 0.077 F1 with 80% power.

## Log
- 2026-12-19 10:20 PKT: smoke autosmoke (400-405, account 2): 6/6 rows, failed stages none; the model wrote 2-4 numbered
  steps every time, parsed as intended (no fallback). About 12 s per split, 31-46 s per question after the first
  (first includes kernel compile). No parse change. Rules above unchanged.
- 2026-12-19 RESULT, 300/300 rows (auto1, auto2; failed stages none). F1 x100 sb_once 21.2, auto_sb 26.8, auto_pb 26.2,
  human_sb 26.3. A1 PASSED (+0.055, 95% [+0.012, +0.099], p=0.014); A2 PASSED (+0.050 [+0.005, +0.094], p=0.029).
  Exploratory: the model's own split is as good as MuSiQue's human split (-0.005, p=0.84); the gain is on 2- and 3-hop
  questions, none on 4-hop (17.9 vs 18.0). Still far below gold (Round 26: about 47-66).
