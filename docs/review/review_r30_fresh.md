# Round 30 fresh review (2026-12-20, before any row)

Scope: plan_round30.md, stats_r30.py, test_oprmbabi.py, make_jobs.py "ob*" entries, and the named functions in
src/big_pager_rwkv7.py. `python tools/tests/test_oprmbabi.py` was run on CPU: ALL OPRMBABI TESTS PASSED.

1. **Code vs plan: no problem found.** stage_oprmbabi (src/big_pager_rwkv7.py:4474-4504) uses of_prompt(idk=True),
   oprm_f(L=1000, idk=True, 20 tokens, "chosen") from OB_DEFAULT (4460), on the same dataset, config, split and samples
   600-649 as the mfgold call (make_jobs.py:452-466). It logs chosen chunk, Error count and seconds. oprm_f, babi_ok
   and stage_mfgold are unchanged.

2. **Unfair differences between arms.**
   - **The 6-word scorer cuts off qa4 full-sentence answers (src/big_pager_rwkv7.py:4464-4471, stats_r30.py:11-14).**
     For "What is the kitchen east of?" the natural OPRM sentence "The kitchen is east of the bedroom" puts the
     target at word 7, so it is marked wrong. sg16 gets a bare "Answer:" and answers in a single word, so the bias
     hurts only OPRM. The qa1-qa3 and qa5 sentence forms put the target within 6 words.
   - Minor, and the other way: OPRM has 20 tokens and sg16 has 5 (MG_DEFAULT max_new, :2047). Any-of-6-words gives
     credit to a hedged list ("kitchen, garden, hallway"), and only OPRM has room to write one. The plan discloses
     the length difference but not this side effect.
   - Prompts differ by design (disclosed). Questions and targets match: stats_r30.py:38 asserts it.

3. **stats_r30.py against the rules: no problem found.** The exact two-sided McNemar (:17-21) is correct. P1 is pooled
   over 250 (:51). The Holm step-down (:56-62) is correct. No scores are shown before 250/250 (:35-37). Only small
   omission: the plan's descriptive "oprm_pub vs Round 22 OPRM" line is not computed. Also, the glob (:25) is
   relative, so the script must run from the repo root.

4. **Crash and log risks: no problem found.** "oprmbabi" is registered (:4638) and parsed (:4670, :4712). Every field
   that stats reads is logged (sg16_out, sb_fill_out, qonly_out, oprm_pub_out/_ok3/_err/_n/_s). Job budgets are
   6000 s + 30000 s, which fits inside the 12 h Kaggle limit (about 11,500 s expected for OPRM). A budget stop leaves
   rows missing, but stats refuses to score them and the plan says to rerun. Rerun folders such as ob3b still match
   `ob[0-9]*`, and the last row read wins.
