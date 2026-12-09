You are the same strict Reviewer 2 (round 6, design review). Your round-5 review is docs/review/review_r5.md; your top request was a pre-registered replication on a non-bAbI multi-hop benchmark where capitalisation does not identify bridge entities. The authors have built it but NOT yet pre-registered or run it (only a 3-question smoke run on questions outside dev/test is running). Review the DESIGN before they spend ~10 GPU-hours and freeze it.

Read only: docs/plans/plan_round23.md; tools/stats/stats_r23.py; the last row of DATA.md (Round 23 smoke); and in src/big_pager_rwkv7.py the functions mh_norm, mh_ok, mh_split, mh_pool, mh_book, stage_mhqa (locate them with rg -n; do NOT read the whole 3400-line file; sent_select and ga_rule are the frozen selectors, read them only if needed). Skim paper/main.tex abstract and conclusion only to know what the claims are.

Answer, concisely (under 900 words), in this structure:
1. Fatal or major design flaws that would make you reject the replication (leakage, unfair comparisons, scoring bias, book construction, split, power, multiple testing, the "frozen" bAbI-specific obj heuristic on Wikipedia questions, long MuSiQue answers vs a 10-token containment scorer, world-knowledge leakage, etc.). For each: the concrete fix.
2. Changes that are cheap and would clearly raise your score (each with a one-line reason).
3. Is n=100 test enough given plausible effect sizes? Recommend n.
4. Anything outside Round 23 that still blocks acceptance of the paper, in priority order (max 5 items).
5. Verdict: if run as designed with your fixes, and the results come out either way, would the paper's score change, and how.
Be specific: cite function names / line numbers. No praise.
