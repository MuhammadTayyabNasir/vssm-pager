## Summary

On 128K-token BABILong inputs, re-reading selected text from an empty state improves frozen RWKV-7 accuracy, with the reset and the choice of evidence contributing differently by task. On qa2 and qa3, the native note writer discards most intact support chains, and sentence-level name linking beats token-matched BM25+PRF on held-out questions from the same generator. The linking advantage disappears under lower-casing and is undetected on qa1, qa4 and qa5, while the short sentence selector beats test-selected OPRM pooled across the five tasks.

## Round-3 issues

| Issue | Verdict | Reason |
|---|---|---|
| M2 | PARTLY | Line 146 acknowledges that direct hits exhaust their candidates at 323–436 tokens. Expansion still changes both evidence and budget. |
| M4 | PARTLY | Round 19 supplies the missing same-four-note reset controls on qa2/qa3. Round 21 supplies a useful five-size stress test, but the requested independently tuned OPRM comparison remains open. |
| M7 | PARTLY | Gold ablations and intact-bank measurements support the RWKV diagnosis. Line 335 still says Codestral’s “reader stops at hop 1,” although line 280 correctly describes that explanation as untested. |
| M8 | RESOLVED | Line 284 scopes the warm cost to qa2, reports the crossover against uncached OPRM, and gives qa3 selector latency over 20 questions. |
| m1 | PARTLY | The MAB template is present. Lines 353 and 355 still abbreviate the qa4/qa5 instructions and RULER mk/mq wording. |
| m5 | RESOLVED | Among samples 0–49, the tail contains 0/100 qa2 and 0/150 qa3 supports, affecting 0/50 questions on each task. Line 301 scopes the conclusion correctly. |
| N1 | RESOLVED | Intact-chain coverage in the bank and selection is 16%→8% on qa3 and 22%→14% on qa2. This directly separates writer loss from selection loss. |
| n1 | PARTLY | Line 90 gives the correct task denominators. Line 31 still leaves “n=100 per task” ambiguous next to the five-task result. |
| n2 | NOT RESOLVED | Line 360 identifies a private repository and leaves reviewer access as a TODO. |

## Numerical audit

- **Lines 31 and 299:** “smaller chunks better on four of five tasks” is incorrect relative to 8K. Smaller chunks strictly improve qa3/qa4/qa5, tie 8K on qa2, and lose on qa1.
- **Line 31:** Give 100 questions for qa2/qa3/qa5 and 50 for qa1/qa4 in the main comparison. Replace “50–90-token” with **52–93 mean reader tokens** on qa1/qa4/qa5.
- The remaining abstract and claims-list numbers agree to reported precision, including the warm qa2 ratio of 651/124,695 = 0.522%, the intact-chain percentages and the held-out discordances. All accuracy and rounded token cells in `tab:sentother` (lines 195–199) agree. All accuracy, discordance and rounded *p*-value cells in `tab:oprmsweep` (lines 220–226) agree with `stats_r21_provisional.txt`. On qa2, +12/−0 uses the 8K tie-break. The equally accurate 4K choice gives +13/−1.

## Round 21 and new issues

**P1.** The preregistered comparison is fair as a stress test. Test labels give OPRM its highest observed accuracy among five sizes on each task. Equal pooling answers a specific question about these five tasks weighted equally. The observed gain is 33 percentage points (+40/−7, nominal *p*=1.07×10⁻⁶), with individual significance only on qa2 and qa5. The comparator was selected using these outcomes, and the sentence rule had already seen the original bridge-task samples during development. **Fix:** reserve confirmatory inference for fresh questions with both methods frozen after development. Line 231 states the pooled scope well, but line 305’s “either beats … OPRM on all five” exceeds it.

**P2.** Lines 210–231 present the sweep as final. The supplied record still uses live-log outcomes for qa1–qa3, although the qa3 8K path check passed 20/20. **Fix:** regenerate the table from downloaded per-question outputs, including the preregistered duplicate-qa4 agreement check.

**p1.** Line 204 says “sgfill beats … on qa1” at *p*=0.027. The Round 20 plan specifies Holm across three tasks for this contrast too. **Fix:** report the nominal result and that it misses the first Holm threshold of 0.0167.

## Other overclaims

- **Lines 33, 116:** “the link rule carries the gain.” Credit the full qa2 selector, which also changes the number of notes read.
- **Lines 33, 42, 48:** “unaffected,” “ties,” and “gives nothing” imply equivalence. Report the observed differences and say which paired tests detected a gain.
- **Lines 47, 206:** “Every sentence arm beats” conflates higher observed accuracy with statistical support. On qa1, `sb_fill` versus OPRM is +15/−8, *p*=0.21. Say every arm scored higher and attach significance to the named contrasts.
- **Lines 123, 289:** Replace “complete … chain is inside the selection” with the Round 17 token-overlap definition. Replace “compose facts written far apart on … qa1” with the measured single-fact retrieval result.

**Recommendation: Weak accept, confidence 4/5, for a focused empirical NLP or long-context evaluation workshop.** The held-out bridge-task result and direct measurement of writer loss carry the paper.