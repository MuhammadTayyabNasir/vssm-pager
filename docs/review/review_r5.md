## Summary

On 128K-token BABILong inputs, a frozen RWKV-7 answers more questions correctly when it re-reads selected text from an empty state, with the contribution of the reset varying by task. The native note writer discards most intact support chains on qa2 and qa3, while name linking over sentences beats token-matched BM25+PRF on held-out questions from the same generator and loses that advantage under lower-casing. The frozen sentence selector also beats independently tuned OPRM across the 191 completed Round 22 question pairs, with Holm-significant gains on three of five tasks.

## Round-4 dispositions

| Issue | Verdict | Reason |
|---|---|---|
| P1 | RESOLVED | Round 22 tests the registered pooled contrast on questions separate from OPRM size selection, using a frozen sg16. |
| P2 | RESOLVED | Downloaded outputs reproduce the sweep, the qa3 path check agrees on 20/20 answers, and the duplicate qa4 run agrees on all 11 overlapping samples at every rerun size. |
| p1 | RESOLVED | Line 204 now says the nominal qa1 result, *p*=0.027, misses the first Holm threshold of 0.0167. |
| M2 | PARTLY | Line 146 correctly discloses that expansion changes both evidence and token count because direct hits run out at 323–436 tokens. |
| M4 | RESOLVED | Round 19 isolates the same-four-note reset on both bridge tasks, and Round 22 evaluates OPRM at separately selected sizes. |
| M7 | RESOLVED | Lines 303 and 358 describe Codestral’s holder errors and leave their cause open. |
| m1 | RESOLVED | Lines 377–381 supply the qa4/qa5 instructions, RULER question variants and MemoryAgentBench template. |
| n1 | RESOLVED | Line 31 assigns the main comparison’s denominators to the correct tasks. |
| n2 | RESOLVED | The tracker records public release and line 384 supplies the repository URL and licence, although I could not independently verify anonymous access. |
| Round-4 overclaims | PARTLY | The chain-overlap definition and qa1 state-fusion wording are fixed, but selector attribution, equivalence language and significance still slip in the passages below. |

## Numerical audit

**One comparison-direction mismatch, no incorrect cell values.** At line 33, “BM25 … beats our entity graph” introduces +11/−24 and +10/−36 in **graph-first** order. Report BM25-first counts of **+24/−11** on qa3 and **+36/−10** on qa2. The two-sided *p*-values are unchanged.

The remaining abstract numbers at lines 31 and 33 agree to stated precision, including 651/124,695 = 0.522% for warm qa2 tokens, the 52–93 mean-token range, reset contrasts, intact-chain losses, held-out discordances and lower-casing scores. Every size, denominator, accuracy, discordance and rounded *p*-value in `tab:oprmsweep` (lines 214–226) and `tab:fresh` (237–249) agrees with the final statistics. Round 21’s qa2 +12/−0 uses the 8K tie-break. The exact pooled *p*-values are 1.07×10⁻⁶ and 6.42×10⁻¹⁰, respectively.

## Round 22

**Adequate for the pooled claim.** The December 8 registration at 21:04 fixed the primary contrast. The 21:20 amendment fixed the qa1/qa2 time budgets before results, and all five tasks had zero question mismatches. The gain is 54/191 = **28.3 percentage points** (reported 95% interval 20–37). This estimates the gain over completed questions, with qa3–qa5 contributing 150/191 pairs. Line 254 correctly identifies qa1, qa2 and qa5 as passing Holm. “Fresh” needs the qualification already present at line 233 wherever the abstract or conclusion might imply entirely unseen outcomes: the questions were fresh for OPRM tuning, and qa2/qa3 sg16 answers were already known from Round 17e.

## Remaining overclaims

- Line 367, “link rule carries qa2.” Credit the full selector, which also changes note count.
- Lines 50 and 319, “ties or beats” and “as good or better.” Say “no significant sg16 advantage was detected” on qa1/qa4/qa5.
- Line 206, “For sg16 all are [significant].” Name the four baseline comparisons explicitly. The same paragraph gives *p*=0.06 against native-note BM25+PRF on qa4.
- Line 328, “sentence-level retrieval does not [miss most multi-hop chains].” Attribute complete retention to the **sentence index**. Held-out sg16 retrieves the chain on 47% of qa3 questions.

## New issues

- **Q1.** Line 254 omits the registered pooled secondary contrasts. Add sgfill +65/−10 and `sb_fill` +60/−20 as secondary results.
- **q1.** Lines 55–56 and 321–322 contain broken cross-references. Restore the two `\ref` commands.

**Recommendation: weak accept, confidence 4/5**, for a focused empirical NLP or long-context evaluation workshop. The single change most likely to raise my score is a preregistered replication on a non-bAbI multi-hop benchmark where capitalisation does not identify the bridge entities.