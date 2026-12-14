# Round 24: can the frozen reader's own token vectors tag names, subjects and objects? (feasibility, 2026-12-14)

User idea (2026-12-14): instead of a parser or capital letters, tag each word as name / subject / verb / object from
the hidden vector RWKV-7 already computes while reading, by comparing it to a few category vectors. Novelty check 9
(plan_round07.md) says tagging from hidden states is not new (EMBER, ToMMeR, Probe-Don't-Prompt, HyperAddress);
the possibly new part is narrow (a recurrent reader's own per-token outputs, computed during its single read, used to
pick spans it re-reads). Evidence that roles may be weak in hidden units: Denning et al. 2025 (2504.16884). So this is
a cheap go/stop check, NOT a paper claim. Written before any code or run.

## Data (fixed now)
- MuSiQue-Ans dev, answerable, pinned revision, permutation seed 23 (as Round 23). Positions 400-449 = FIT,
  450-499 = TEST. Never used before (Round 23 used 0-382).
- Paragraphs: every supporting paragraph of each question plus its first two non-supporting ones, "Title: text",
  ASCII-only (keeps character offsets exact), deduplicated by text; TEST paragraphs whose text is in FIT are dropped.
- Labels (silver, spaCy en_core_web_sm, computed on CPU once and embedded): per word, binary NAME (entity type in
  PERSON NORP FAC ORG GPE LOC PRODUCT EVENT WORK_OF_ART LAW LANGUAGE), SUBJ (dep nsubj / nsubjpass), OBJ (dep dobj /
  pobj), VERB (POS VERB). A word's label goes to its first model token; other tokens are not scored.
- Lower-cased copy: the same text lower-cased (same length), labels carried over by character offset.

## Reads (Kaggle, one job, RWKV-7 G1j 7.2B, fp16)
- short: each paragraph alone from an empty state.
- deep (TEST only): the paragraph after a fixed 16,384-token prefix of train-split paragraphs (as inside a long book).
- Vectors: residual-stream output of layers 4, 8, 12, 16, 20, 24, 28, 31, at the scored tokens.

## Taggers
- proto (no gradient): per layer, standardise with FIT mean/std; class means of positive and negative FIT tokens;
  predict positive if cosine to the positive mean is larger.
- logreg (reference, a trained probe): logistic regression, balanced classes, C=1.
- Layer per (label, tagger): best F1 on a fixed 20% of FIT paragraphs (original case, short); refit on all FIT.
- Controls (no model): word identity (the majority FIT label of the lower-cased word; unseen word = negative), and
  for NAME the capital-letter rule (capitalised and not sentence-initial).

## Metric and go/stop rule (fixed before the run)
F1 of the positive class on TEST. GO for a role-based selector design only if the **proto** tagger, at its pre-chosen
layer, reaches on **lower-cased** TEST text:
1. NAME F1 >= 0.80;
2. SUBJ F1 >= 0.70 and OBJ F1 >= 0.70, each at least 0.05 above the word-identity control;
3. and on the **deep** read, NAME, SUBJ and OBJ F1 each within 0.05 of the short read (original case).
If only logreg passes, the idea continues only as "a small trained probe" (no "training-free" wording). If neither
passes, role tagging from the reader's vectors is dropped. VERB is reported, not used in the rule.
Limits: silver labels (spaCy errors cap the scores); one model; ~50 questions per split.
