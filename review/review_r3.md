## Summary

On BABILong at 128K, a frozen RWKV-7 answers more qa2, qa3 and qa5 questions when it re-reads selected notes from an empty state than with end-state replay or uncached 8K OPRM. At comparable reader-token budgets, sentence BM25+PRF beats name linking over native notes on qa2 and qa3. Over sentences, name linking beats BM25+PRF on held-out questions from the same generator, but lower-casing names removes the advantage.

## Round-2 issues

| Issue | Verdict | Reason |
|---|---|---|
| M1 | RESOLVED | The seed and writer now have separate paired contrasts with comparable writer storage. A writer advantage is established on qa2; the qa3 estimate is inconclusive. |
| M2 | PARTLY | Line 78 correctly includes names from all direct hits. Direct-only retrieval exhausts its candidates at 323–436 tokens, leaving expansion confounded with extra evidence, as line 145 acknowledges. |
| M3 | RESOLVED | Paired perturbations and gold-reader controls expose the capitalization dependency. Sentence-chain recall falls to zero on both tasks under lower-casing, and the authors withdraw portability. |
| M4 | PARTLY | Token-matched sentence BM25+PRF reverses the native-note result. The same-four-note reset control on qa2/qa3 at 128K and a development-set OPRM chunk sweep remain missing. |
| M5 | RESOLVED | The paper distinguishes RULER gathering, qa5 lookup and the FactConsolidation floor. It confines the positive bridge result to BABILong. |
| M6 | RESOLVED | Round 17d is labeled exploratory. Round 17e tests the prespecified primary contrast on untouched questions, reports paired difference intervals and applies Holm across the two tasks. |
| M7 | PARTLY | Gold-support removal impairs the RWKV reader, and discordant selections are audited. The paper still confuses selected-chain overlap with bank coverage and revives the untested Codestral diagnosis. |
| M8 | PARTLY | Line 234 gives cold and warm costs, crossover and the uncached comparator. Sentence-selector latency remains a TODO, and line 31 extends a qa2 cost measurement across three tasks. |
| m1 | PARTLY | Line 299 supplies the qa3 fallback but abbreviates qa4/qa5 and leaves RULER and MAB prompts pending. |
| m5 | NOT RESOLVED | Line 250 still requests the skipped-tail count. Report affected gold supports and questions per task. |

## Numerical audit

The abstract and claims list match the reported accuracies, discordances and rounded *p*-values, with one consequential **metric mismatch**. At lines 33 and 47, 11–14% describes chains overlapping `graph_auto`’s **selected notes**. Whole-bank coverage was not established by that statistic. The 0.5% figure at line 31 is numerically correct for warm qa2: 651/124,695 = 0.522%. [Selection results](results_port_rwkv7.md#L876) · [qa2 audit](results_port_rwkv7.md#L893) · [Cost](results_port_rwkv7.md#L824)

All accuracy, chain and rounded token cells in `tab:sent` (lines 166–174) match. All body values in `tab:perturb` (lines 194–202) also match, including discordance directions. Its caption at line 188 applies the 0.96–0.98 gold range and samples 0–49 to a table whose lower block uses 0–99 and has gold accuracies **0.99/1.00**. Scope the caption to the upper block. [Exploratory rows](results_port_rwkv7.md#L917) · [Held-out statistics](kaggle_out_r8/stats_r17e.txt#L2) · [Perturbations](results_port_rwkv7.md#L900) · [Lower-case runs](results_port_rwkv7.md#L941)

## Overclaims and fixes

| Line | Quoted claim | Fix |
|---|---|---|
| 31 | “facts read early … are mostly gone” | Report low end-state answer accuracy. The experiment measures access through the reader. |
| 42, 46 | “at a tenth of the tokens”; “the largest single effect” | Distinguish the win against token-matched BM25 from the comparison against 660–800-token BM25. Give reset effects only where measured. |
| 115 | “so linking adds to the re-read there” | Attribute the qa5 difference to the full selector, which also changes the number of notes. |
| 143–152 | “The native seed adds nothing”; “it needs every support” | Say no seed gain was detected and identify the two support removals that reduced aggregate accuracy. |
| 207 | “which does not move” | Report BM25’s 0.37→0.34 and 0.40→0.40 as changes without a detected paired effect. |
| 230, 247 | “does not take the second hop, even when the selection contains the chain” | Report Codestral’s holder-name errors. A Codestral gold-chain read would test the proposed cause. |
| 239, 254 | “however many copies are kept” | Limit the conclusion to the tested state-fusion configuration and tasks. |

## New issues

**N1.** The chain metric credits any token overlap with each gold sentence, potentially crediting truncated facts. Recompute intact-support coverage both before and after selection. This would distinguish writer loss from retrieval loss. [Scoring code](big_pager_rwkv7.py#L1964)

**n1.** Line 89 says all tasks use 100 samples, while qa1/qa4 use 50. Give task-specific denominators.

**n2.** The abstract promises accessible raw outputs, while line 302 describes a private repository. Supply a reviewer-accessible snapshot.

## Recommendation

**Weak accept, confidence 4/5, for a focused empirical NLP or long-context evaluation workshop.** The held-out gains of 32 and 38 percentage points support the narrow sentence-retrieval claim. The writer-bottleneck explanation needs the bank-level measurement before it can carry comparable weight.