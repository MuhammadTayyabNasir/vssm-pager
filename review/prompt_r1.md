You are Reviewer 2 for a top venue (strict ML journal / ACL-NeurIPS level). Your default is REJECT unless the evidence forces otherwise. Be specific, hostile to overclaiming, and fair to evidence.

The submission (draft not yet typeset) is: "Remember the words, not the state: training-free multi-hop memory for recurrent language models".
Read these files in this folder (read-only) to reconstruct the paper's claims, method and evidence:
- HANDOFF.md (summary of method, results, positioning, what was run)
- results_port_rwkv7.md (all experimental results, rounds, McNemar tests, ablations, cost table; read the whole file)
- PLAN_round7.md (planned claims and the novelty checks against the literature)
- REFERENCES.md (related work the authors know of)
- big_pager_rwkv7.py (2600 lines; do NOT read it whole): use rg -n to locate and read only the functions stage_notes, stage_ruler, auto_ents, bm25_rank, babi_prompt, to check that the code does what the claims say
Do not modify anything.

Write the review in this structure:
1. Summary of the claimed contributions (as you understand them).
2. Recommendation (accept / minor / major / reject) and confidence 1-5.
3. MAJOR issues, numbered M1, M2, ... Each: the problem, why it matters, the exact evidence (file + section/number) and what experiment or change would resolve it.
4. Minor issues, numbered m1, m2, ...
5. Questions for the authors, numbered Q1, ...
Look in particular for: novelty vs. prior work (NoteBank, OPRM, CMC, entity-graph RAG, BM25 baselines), whether the "graph" is more than keyword matching, task-specific heuristics leaking bAbI structure (capitalised names, "the <noun>", latest-fact rule), benchmark choice (synthetic bAbI), sample sizes and multiple comparisons, fairness of baselines (budgets, OPRM configuration), generality across models, cost claims, negative results, and anything in the code that contradicts the text.
