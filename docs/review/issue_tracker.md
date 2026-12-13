# Reviewer 2 issue tracker (Codex gpt-6.2-astra, medium) — updated 2026-12-01

Round 1: reject 4/5. Round 2: reject 4/5, **weak accept 4/5 if** matched lexical controls and chain evidence substantiate the qa3 gain (docs/review/review_r2.md).

| # | Issue | R2 verdict | What we do | Where / status | Keep the claim only if |
|---|---|---|---|---|---|
| M1 | Native writer and native seed never measured | PARTLY | ga_noseed (seed), mf_graph (model-free max-IDF writer, same count/size limits; stored tokens logged for both) | Round 17 (code 9da76a39), queued | graph_auto > ga_noseed (seed credit); ga_noseed > mf_graph (writer credit). Otherwise drop that credit and present the method as lexical linking + fresh-state re-read |
| M2 | "Latest fact wins" wrong; expansion not shown | PARTLY | Exact rule description in the paper (incl. that all direct hits supply names); ga_direct filled to graph_auto's reader tokens; gold chain recall per arm | Round 17 | graph_auto > ga_direct at matched tokens AND graph_auto recovers more complete gold chains |
| M3 | Task-grammar priors (caps, "the X") | NOT RESOLVED | Paired perturbations (lower-case names, adjectives, paraphrases, same-name distractors) with question-only and gold-evidence readers | Round 18 (to build after Round 17 smoke) | Retrieval advantage survives perturbations where the gold reader stays accurate; else state as a limitation and drop portability |
| M4 | Baselines don't isolate the gain | PARTLY | sent_bm25prf at matched reader tokens (separators counted); bm25_prf selections logged; OPRM chunk sweep on dev data; state Round 4's 8K vs 32K is qa1 only | Round 17; sweep TBD | graph_auto > sent_bm25prf at comparable actual tokens |
| M5 | Mixed cross-benchmark story | PARTLY | Report three separate claims; FactConsolidation as negative; transfer needs a frozen pipeline on a second bridge task | text; second bridge task = open (candidates: qa3-style bridge on a non-bAbI dataset) | — |
| M6 | Peeking / multiplicity | PARTLY | Rounds ≤15 exploratory; Rounds 16-17 pre-specified (DATA.md with push times); paired accuracy-difference CIs; untouched stories for a confirmatory run | text + CI script TBD; untouched-story run = open | — |
| M7 | Diagnostics can't tell answer word from proof | PARTLY | Selections, seed survival, pre-cap counts logged; gold chain validated by simulating bAbI facts (babi_chain); gold and gold-minus-get reads; audit graph_auto vs bm25_prf discordances | Round 17 | Gold reader accurate and gold-minus-get impaired; graph's wins have more complete chains than BM25-PRF's reverse wins |
| M8 | Cost/title conditions | PARTLY | Cold 207.2 s vs 135.1 s, crossover 2 questions, 0.5% is warm; title claim scoped to measured setup; cached OPRM named as unmeasured | text | — |
| m1 | Exact prompts | PARTLY | Print every task's exact prompt in the appendix | text | — |
| m2-m4 | Labels / RULER / "tie" | RESOLVED | — | — | — |
| m5 | Skipped final chunk | PARTLY | Count gold supports in the skipped tail (from gold_ids vs the last complete chunk) | Round 17 logs allow it | — |

Necessary for acceptance (R2): all Round 17 controls; Round 18 complete-chain recall (now inside Round 17) and perturbations. Optional: Round 16 qa1/qa4 (report both outcomes).

## Smoke check 2026-12-02 (r17smoke / r18smoke, qa3 4K n=2, both "failed stages: none")
- sel, sel_tokens, seed, seed_kept, ga_precap, chain_*, gold, qonly, perturb all logged as designed; matched budgets hold (graph_auto 417 vs bm25_prf 410 / sent_bm25prf 414 / ga_direct 291 reader tokens).
- **Flaw 1 (M1 writer contrast): mf_graph is a straw man.** Mean-IDF favours tiny fragments: 14 notes store 86-96 tokens vs the native writer's 814-854, and none contain bAbI facts (selection empty, score 0). Fix: fill each chunk's 2x64-token budget with the highest-IDF sentences (length floor), so stored tokens match the native writer. Run as a follow-up (Round 17c).
- **Flaw 2 (M7 necessary support): gold_m1 cannot fail.** Removing the get from a gold-only context leaves only the holder's moves, so the answer is still the room before the target (gold_m1 = gold = 1 on all 4 smoke rows). Fix: (a) gold minus the answer-bearing move, (b) gold plus the other people's facts, with and without the get. Round 17c.
- Running jobs (rc3x128a/b, pq3lower/adj) are unaffected for ga_noseed, ga_direct, sent_bm25prf, chain recall, gold and the perturbations.

## Status 2026-12-06 (all Round 17/17c/17d/18 jobs done)
- M1 writer credit: qa2 ga_noseed vs mf2_graph +15/-3 (p=0.0075); qa3 +17/-9 (p=0.17). Partly answered: established on qa2 only.
- M7 necessary support: answered on both tasks. gold_mans is 0.14 on qa3 and 0.04 on qa2; gold_d_m1 drops from gold_d by +16/-1 on qa3 and +32/-2 on qa2.
- M3 perturbations: all 4 done. graph_auto survives para and dist but breaks under lower (0.22 to 0.06). sent_bm25prf drops under para and dist.
- Main contrast (graph vs keyword): lost with native notes. Round 17d (exploratory) reverses it at the sentence level (sg16 vs sb_m16 is +38/-5 on qa3 and +40/-9 on qa2). It needs a confirmatory held-out run plus lowercase before it is claimed.

## Novelty check r3 (Codex, medium, web search, 2026-12-06; docs/review/novelty_r3.md)
- Claim 1 (fresh-state re-read): partly anticipated. NoteBank's default replays onto the end state, but it resets Mamba-2 before replay (App. C.3, Table 6), and OPRM App. B.4 re-reads selected chunks in one pass. Fixed: the paper claims no novelty for the reset, renames the baselines (default vs reset variant), and claims only the RWKV-7 128K measurement.
- Claim 2 (sentences beat the native writer): partly anticipated (BABILong qa1 sentence vs chunk retrieval; LoCoMo; Yuan et al. 2603.02473). Reworded with Codex's wording; new part = measured chain coverage of the native writer.
- Claim 3 (name links over sentences): partly anticipated by QASC (1910.11473, lexical two-step chaining, 2.9% -> 44.4% two-fact recall). Cited; no exact predecessor for the full token-matched comparison found.
- No paper citing NoteBank or OPRM that extends them to multi-hop was found (the forward-citation index was inaccessible, so this is provisional).

## Round 17e result (2026-12-06, pre-registered)
- Main contrast at the sentence level CONFIRMED on held-out questions: sg16 vs sb_m16 +36/-4 (qa3), +48/-10 (qa2), both p<1e-6, Holm pass. Secondary sgfill vs sb_fill also significant on both tasks.
- M3: the sentence rule breaks under lower-cased names (0.47->0.11, 0.50->0.05; chain 0), sentence BM25 at 800 tokens does not move. Stated as the main limitation; no portability claim.
- Paper: all \pending boxes filled; next = Codex Reviewer 2 round 3.

## Round 3 review (Codex, medium, 2026-12-06; docs/review/review_r3.md): WEAK ACCEPT, confidence 4/5 (focused empirical NLP / long-context workshop)
Resolved: M1, M3, M5, M6. Partly: M2, M4, M7, M8, m1. Not resolved: m5.
Fixed in text the same day: 11-14% is now chain recall of graph_auto's selection (not bank coverage); 0.5% scoped to qa2; "tenth of the tokens" split into equal-token win vs tie with 800-token BM25; reset "largest effect" scoped to qa1/qa4/qa5/RULER; seed "no gain detected"; qa5 gain credited to the full selector; gold-reader wording; perturbation caption split by block; BM25 under lower "no paired change detected"; Codestral second-hop claim marked untested; state-fusion conclusion scoped; qa1/qa4 n=50.
Open (need work):
- N1: chain metric is token overlap; recompute intact-support coverage of the whole native note bank vs of the selection (from logs, CPU) -> separates writer loss from retrieval loss.
- m5: count gold supports in the skipped final chunk per task (CPU, logs).
- M4: NB-clean (same four notes, empty state) on qa2/qa3 128K; OPRM chunk sweep (GPU).
- M8: sentence-selector latency (\todo).
- m1: RULER and MAB prompts in the appendix.
- n2: reviewer-accessible snapshot of the private repo at submission.

## Round 19/20 results (2026-12-07)
- N1 RESOLVED: intact chain in the whole native bank 0.16 (qa3) / 0.22 (qa2); in graph_auto selection 0.08 / 0.14. Writer loss 0.78-0.84, retrieval loss 0.08. Paper abstract, claim 2 and controls text updated.
- m5 RESOLVED: 0 of 250 gold supports in the skipped tail (qa2/qa3 128K samples 0-49).
- M4 (NB-clean) RESOLVED: reset carries qa3 (+8/-0), link rule carries qa2 (+9/-0 over NB-clean). OPRM chunk sweep = Round 21, running.
- M8 RESOLVED: sentence selector 0.32 s per question.
- Round 20: name links do not beat sentence BM25 on qa1/qa4/qa5 (primary failed, reported); sentence arms beat all note arms and OPRM 8K there. Claim 3 stays on qa2/qa3.

## Round 4 (Codex, medium, 2026-12-08): weak accept, confidence 4/5 (docs/review/review_r4.md)
- Numbers: "smaller chunks better on four of five" -> three of five (qa3-qa5; tie qa2, worse qa1); per-task n and 52-93 mean reader tokens in the abstract. FIXED.
- P1 (Round 21 is a stress test, not fresh confirmation): stated in Sec. 5.6, limitations and conclusion. FIXED (wording). Confirmatory test = Round 22 (pre-registered 2026-12-08 21:04, DATA.md): babilong-1k 128k samples 500-549, OPRM at the Round 21 size per task (qa1/qa2 8K, qa3-qa5 2K) vs frozen sg16, pooled n=250; jobs cf3x2k, cf4x2k, cf5x2k, cf12x8k running. Also answers M4 (OPRM tuned on separate questions).
- P2 (table from live logs): RESOLVED 2026-12-08 13:42: downloaded jsonl gives identical numbers (stats_r21.txt); duplicate qa4 (11 samples) agrees with os4x128 on every size.
- p1 (sgfill qa1 p=0.027 misses Holm 0.0167): FIXED.
- Overclaims: "link rule carries the gain" -> full selector; "unaffected/ties/gives nothing" -> observed differences / not detected; "every sentence arm beats" -> scores higher, sg16 significant; chain caption = token-overlap definition; qa1 "compose facts" -> single-fact retrieval; conclusion "either beats". FIXED.
- M7 Codestral log row "reader stops at hop 1" -> cause untested. FIXED. m1 full qa4/qa5 and RULER mk/mq prompts. FIXED.
- n2 repository private: RESOLVED 2026-12-08: repository made public by the user; paper says "public, MIT licence".
- Stale file name results_port_rwkv7.md -> results/summaries/rwkv7_main.md in the paper. FIXED.
- Still PARTLY by design: M2 (direct hits run out of candidates at 323-436 tokens, so expansion cannot be budget-matched; stated in the paper). Remaining paper TODOs: SPRIG/venue citations (line 64), pager details table (Sec. 6).
- P1/M4 RESOLVED 2026-12-09: Round 22 fresh-question test (pre-registered) confirms sg16 > frozen-size OPRM pooled, +67/-13, n=191, p=6.4e-10 (Holm: qa1, qa2, qa5 significant; qa3, qa4 not). Paper Sec. 5.6 Table 6, abstract, limitations, conclusion, log.

## Round 5 (Codex, medium, 2026-12-09): weak accept, confidence 4/5 (docs/review/review_r5.md)
- P1, P2, p1, M4, M7, m1, n1, n2 RESOLVED by the reviewer; M2 PARTLY (by design, disclosed).
- Abstract BM25 vs graph counts now BM25-first (+24/-11, +36/-10). FIXED.
- Overclaims: log row "link rule carries qa2" -> full selector; "ties or beats"/"as good or better" -> no significant advantage detected; "For sg16 all are" -> four named baselines; conclusion "sentence-level retrieval does not" -> the sentence index keeps all chains. FIXED.
- Q1 secondary pooled contrasts (sgfill +65/-10, sb_fill +60/-20) added to Sec. 5.6; "fresh" qualified (fresh for OPRM tuning and qa1/qa4/qa5 sentence runs; qa2/qa3 sentence answers known from Round 17e). FIXED.
- q1 two broken \ref (Related work, Limitations). FIXED.
- Single change most likely to raise the score: a pre-registered replication on a non-bAbI multi-hop benchmark where capitalisation does not identify the bridge entities. OPEN (needs a dataset choice; see novelty/plan).

## Round 6 (design review of Round 23, 2026-12-09; docs/review/review_r6_design.md, prompt prompt_r6_design.md, medium effort)
Verdict unchanged 4/5; both primaries winning after fixes -> 5/5; mixed or null with narrowed claims stays 4/5; overclaiming nulls -> 3/5.
| # | Issue | Planned fix | Status |
|---|---|---|---|
| D1 | stats can certify an incomplete run (overwrites, dev n>=1, P2 alone if P1 missing, Holm with direction inside) | manifest of ids/book hashes; reject conflicting duplicates; require all 20 dev + all planned test pairs; two-sided Holm first, direction after | done 2026-12-09 (code/plan; awaits smoke 2) |
| D2 | 10-token containment scorer biased by answer length / contradictory outputs | audit alias token lengths; larger max_new, cut at first line; primary = normalised alias exact match on first line; F1 + containment secondary; blind smoke audit | done 2026-12-09 (code/plan; awaits smoke 2) |
| D3 | lower-cased copy changes which paragraphs fit | one paragraph manifest per question used for both; extra arm: select on lower-cased text, read original spans; say which lower contrasts run | done 2026-12-09 (code/plan; awaits smoke 2) |
| D4 | padding drawn from the evaluated split; answer-based padding filter | pin dataset revision; padding from the train split; report incidental answer hits | done 2026-12-09 (code/plan; awaits smoke 2) |
| D5 | P2 tests the whole frozen rule (obj heuristic, recency) | keep primary; add obj="" and expansion-off diagnostics; report token gaps, empty selections, fixed-budget BM25 | done 2026-12-09 (code/plan; awaits smoke 2) |
| D6 | P1 is a system comparison, not proof of multi-hop | gold-minus-one-support control; report OPRM *_any and chunk-with-all-supports; rename chain -> "all supports touched" | done 2026-12-09 (code/plan; awaits smoke 2) |
| D7 | power: n=100 too small | 330 test questions for the cheap sentence arms (P2), 100 for OPRM (P1) | done 2026-12-09 (code/plan; awaits smoke 2) |
| P | paper: scope to RWKV-7 7.2B; qualify the 0.5% efficiency figure; keep reset claims to matched-evidence comparisons | wording | done 2026-12-09 (abstract, contribution 1, conclusion, three new limitation items) |
Notes on how the fixes were applied: D2 answer lengths audited with the RWKV tokenizer on all 2417 dev questions (shortest valid answer: median 3 tokens, p99 10, max 21; no empty target), so max_new = 24 for every arm with a first-line stop (mh_answer). D3: one paragraph list per question; it is fitted to 131072 tokens in the ORIGINAL rendering, and the lower-cased copy of the same list is about 5% longer (~137.5K), because fitting both would shorten the primary books to ~125K. D4: dataset pinned (c8f4f8c9...), padding from the train split; 206 of 330 test questions have a supporting paragraph whose text also occurs in train, but padding never uses a paragraph with one of the question's own titles, so no gold paragraph is duplicated. D7: test = 330 questions (P2), P1 = 100 of them.

## Round 7 (Codex, gpt-6.2-astra medium, 2026-12-13): review of the paper after the MuSiQue replication
Verdict: weak accept, 4/5, confidence 4/5. No deviation invalidates the replication; no rerun needed. Review: docs/review/review_r7.md.
| # | Issue | Fix | Status |
|---|---|---|---|
| R7.1 | Scope still loose: "does not transfer to real text" (Intro); Conclusion "worked better in our tests"; Claim 1 mixes RULER note result with BABILong sentence claim; Limitations "positive multi-hop results" | Intro now "the frozen selector lost to matched BM25+PRF on padded MuSiQue-Ans"; Conclusion limited to BABILong (and RULER with notes); Claim 1 separates notes (RULER) from sentences; Limitations says "positive name-link results" | done |
| R7.2 | Unsupported mechanism claims: "questions do need more than one hop", "links fan out" stated as fact, secondary inference "fresh-state re-read still helps" | Rewritten as the measured drop (0.32 to 0.25); fan-out labelled a hypothesis without a fact-level audit; padding answer hits (13.65 per book) reported; secondary sentence ends at the paired result | done |
| R7.3 | OPRM diagnostic mixed two marginals over 120 dev+test questions | Recomputed on the 100 P1 questions from raw rows: right answer in some chunk 0/100, chunk with all supports 2/100 | done |
| R7.4 | Equivalence language ("keyword search does as well"); P1 interval missing | "no advantage of the name-link rule detected on qa1, qa4, qa5"; P1 interval [-0.007, +0.047] added; secondary p labelled unadjusted | done |
| R7.5 | 5/5 would need a pre-registered positive result on natural multi-hop text with a reader above floor | Not done; noted as future work | open |

