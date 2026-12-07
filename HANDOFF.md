# vSSM-Pager / "Remember the words, not the state" — handoff (updated 2026-11-29)

Read this first when continuing in a new Claude account or session. Everything needed is in this folder
(`C:\Users\dell\Downloads\research_paper\vssm_pager`). Claude memory lives in
`C:\Users\dell\.claude\projects\C--Users-dell-Downloads-research-paper\memory\` (local, survives an account switch on
this PC); this file duplicates the essentials in case it does not.

## 1. What the paper is now
- **Topic:** training-free multi-hop long-context memory for **recurrent LMs** (RWKV-7 G1j 7.2B, also 2.9B; second
  architecture Mamba-Codestral 7B in progress).
- **Method:**
  - Store raw-text **notes**: NoteBank-style, 512-token chunks, 2 notes per chunk, chosen by the model's own key features.
  - At question time, pick notes in two ways:
    - **routing** by the model's own query features;
    - an **entity graph**: notes linked by shared capitalised names, latest fact per person wins, cap 16 notes.
  - Re-read the picked notes **from an empty state, in book order**.
- **Tagline:** "Remember the words, not the state."
- **Analysis part:** the older state-snapshot "pager" experiments (store states vs store words).
- **The user's top priority is novelty.** Every new idea must be checked against the literature (see §5). The user
  repeatedly asks "ensure it is novel".

## 2. Headline results (all in `results_port_rwkv7.md`, McNemar paired tests)
**BABILong at 128K, n=100:**

| | base | NoteBank R4 | OPRM 8K | bm25_prf | graph | graph_auto |
|---|---|---|---|---|---|---|
| qa2 128K (Round 11) | 0.05 | 0.04 | 0.05 | 0.10 | 0.20 | 0.18 |
| qa3 128K (Round 9) | 0.02 | 0.02 | 0.14 | 0.15 | 0.27 | 0.27 |

- qa2: graph_auto vs OPRM +17/-4 (p=0.007); vs NoteBank +17/-3 (p=0.003).
- qa3: graph_auto vs OPRM +21/-8 (p=0.024).

**BABILong at 32K, n=100 (Round 8):**

| | graph_auto | NoteBank | OPRM |
|---|---|---|---|
| qa2 32K | 0.25 | 0.04 (p=1e-4) | 0.14 (trend) |
| qa3 32K | 0.29 | 0.12 (p=0.0015) | 0.26 (tie) |

**Other results:**
- **RWKV-7 2.9B:** keeps the same ordering.
- **MemoryAgentBench FactConsolidation:**
  - single-hop 32K: graph_auto 0.48 vs OPRM 0.27;
  - multi-hop 6K: 0.09 (only method above the floor);
  - multi-hop 32K: floor for every method.
  - Do **not** present MAB as competitive: CMC reports ~78%.
- **Negative ablations, to report as such:**
  - graph_qt (time cut);
  - graph_nf (links from native features; Round 10, graph_auto wins +24/-8, p=0.007);
  - hop loop;
  - question splitting;
  - team-up and rewind (Rounds 5–6);
  - DeltaNet 1.3B (too weak a reader).

## 3. Running now / next steps
- **Round 12 DONE (analysed 2026-11-30, `tools/pool_r12.py`, results_port_rwkv7.md "Round 12"):** Codestral 7B,
  32K, n=50. qa2 = floor for every method (graph_auto 0.06, OPRM 0.00): the reader answers with the holder ("hands of
  Bill") and never does hop 2. qa3: graph 0.26, graph_auto 0.24, NoteBank 0.22, bm25_prf 0.18, base 0.14, OPRM 0.12;
  same ordering as RWKV-7 but n.s. (graph_auto vs OPRM +9/-3, p=0.15). Report as a second-architecture trend, not a
  significant win. Codestral base is low at 32K, so the "needs no notes" case does not hold. Optional: qa3 samples
  50–99 for n=100. Codestral 128K is not worthwhile. The details below are kept for reference.
- **Round 13 DONE 2026-11-30:** pooled n=100, graph_auto 0.20 / graph 0.21 vs OPRM 0.10 (+15/-5 p=0.041; +16/-5
  p=0.027) - a significant second-architecture result on qa3 32K (results_port_rwkv7.md Round 13). Details kept below.
  Codestral qa3 32K samples 50–99. Jobs: `cm3x32c` (50–74) on
  justtayyab and `cm3x32d` (75–99) on muhammadmobeennasir. Same code as Round 12b. Log: `kaggle_out_r13_queue.log`.
  - To resume the watcher: `bash tools/kaggle/watch_r8b.sh "1:cm3x32c 2:cm3x32d" "" > kaggle_out_r13b_queue.log`
  - When done:
    1. Run `python tools/pool_r12.py cm3x32a cm3x32b cm3x32c cm3x32d` for qa3 at n=100.
    2. Add a Round 13 section to results_port_rwkv7.md and update the Round 13 row in DATA.md.
- **Round 12 (was running since 2026-11-29 07:36):** Mamba-Codestral 7B, BABILong qa2/qa3 32K, samples 0–49.
  - Jobs and accounts:
    - justtayyab: `cm2x32a`, `cm3x32a`;
    - muhammadmobeennasir: `cm2x32b`, `cm3x32b`.
  - Watcher: `kaggle_out_r12b_queue.log`; outputs go to `kaggle_out_r8/<job>/`.
  - Code: `notes_fla.py` 0d92c87b43a0be5d.
  - v1 failed with an out-of-memory error in the OPRM 8K single-pass prefill; v2 prefills in 2K blocks. The smoke
    test (`cmsmoke`) passed.
  - The Kaggle runs keep going if this Claude session closes, but the local watcher that downloads results may
    stop. **To resume it** (it only checks and downloads; it pushes nothing new):
    `bash tools/kaggle/watch_r8b.sh "1:cm2x32a 1:cm3x32a 2:cm2x32b 2:cm3x32b" "" > kaggle_out_r12c_queue.log`
  - **When the runs finish:**
    1. Pool rows from `kaggle_out_r8/cm*/screen/pager_rwkv7_out/notes_fla_w0.jsonl` (event `fla_row`).
    2. Run McNemar tests: graph_auto vs nb_R4 / oprm8k / base / bm25_prf.
    3. Add a "Round 12" section to `results_port_rwkv7.md` and mark the Round 12 row in `DATA.md` done.
  - If Codestral's base is already high at 32K (it remembers passkeys to 256K), report that as "a strong-memory model
    needs no notes" and consider qa2/qa3 128K for it.
- **Full to-do list (rebuilt 2026-11-30 against the Round 7 plan in `PLAN_round7.md`):**
  - **Done:**
    - Round 7 jobs 1 (notes), 2 (hop loop, negative), 2g (entity graph = main method), 4 (MemoryAgentBench) and 6
      (qa2/qa3 128K, n=100).
    - Round 12 (Codestral qa2/qa3 32K, n=50).
    - Round 13 (Codestral qa3 32K n=100: graph_auto vs OPRM p=0.041).
    - Round 14 (RULER mv/mq/mk 128K + qa5 128K).
    - Round 15 (done 2026-12-01): measured cost table (graph_auto 2.7 s/question vs OPRM 135 s; note write 1.9x a plain
      read, once per book) and qa5 128K at n=100 (graph_auto 0.53 vs OPRM 0.30, p=0.001; ties bm25_prf 0.58).
  - **Review (2026-12-01):** Codex gpt-6.2-astra (MEDIUM effort only, user rule) as strict Reviewer 2: R1 and R2 both
    reject 4/5; R2 says weak accept if Round 17 controls + gold-chain evidence substantiate the qa3 gain. Files in `review/`;
    the action list is `review/issue_tracker.md`. Run codex with `< /dev/null` (otherwise it waits on stdin).
  - **Round 16 DONE (2026-12-02):** qa1 128K graph_auto 0.30 < OPRM 0.46 (n.s.) and < bm25_prf 0.52 (p=0.019);
    qa4 graph_auto 0.36 vs OPRM 0.24 (n.s.), bm25_prf 0.44. The graph helps on bridge tasks (qa2/qa3) only.
  - **Running: Rounds 17 + 18 (pushed 2026-12-02 07:42):** watcher `kaggle_out_r18_queue.log`; r17smoke and r18smoke first,
    then rc3x128a/b, pq3lower, pq3adj, rc2x128a/b, pq3para, pq3dist as slots free (2 per account).
  - Round 17 details (code 9da76a39): reviewer controls on
    qa2/qa3 128K n=100 (rc2x128a/b, rc3x128a/b; smoke r17smoke). Pool: graph_auto vs each control, chain recall per arm.
  - **Left, roughly in order:**
    1. ~~Novelty check 6~~ **DONE 2026-11-30** (`PLAN_round7.md`): claims hold; add S2LMR 2611.28995 (trained, solves
       BABILong) to positioning; 2610.19709 + 2609.33093 support the Analysis section. New refs C17-C19, F24-F28.
    2. **RULER gather + 3. BABILong qa5 128K: Round 14 DONE 2026-11-30.** RULER 128K n=25: gather beats OPRM on mv (+10/-0 p=0.002) and mq (+8/-0
       p=0.008), ties on mk (+5/-4); gather = bm25 at the same budget on all three; NB clean (empty-state re-read)
       0.6-0.7 vs NB in-state ~0.1. qa5 128K n=25: graph_auto 0.44 vs NB 0.20 (p=0.031), vs OPRM 0.28 (p=0.34),
       ties bm25_prf 0.48. Full tables in results_port_rwkv7.md Round 14. New stage `ruler` in
       big_pager_rwkv7 53f8aa9119d301c7 (mk/mv/mq at 128K; conds base, nb_R4/R8, nbclean_R4, graph_auto unchanged,
       gather = rare-word links with no fixed R, bm25, OPRM 8K). qa5 gets its own prompt (qa1-qa3 unchanged).
       Watcher `kaggle_out_r14_queue.log` also tracks Round 13 (the r13 watcher was stopped). If it dies, resume with the
       jobs still running listed as active (`1:job 2:job`) and the unpushed ones as todo. Original push command:
       `bash tools/kaggle/watch_r8b.sh "<running>" "r14smoke gate=r14smoke:ru128mv gate=r14smoke:ru128mq gate=r14smoke:nq5x128a gate=r14smoke:oq5x128a gate=r14smoke:ru128mk" > kaggle_out_r14_queue.log`
       Then pool the results; RULER rows have event `ruler_row` and score = string_match_all.
    4. ~~Cost table~~ DONE 2026-12-01 (results_port_rwkv7.md, Cost table section).
    5. ~~References + .bib~~ DONE 2026-12-01: `paper/references.bib` (85 entries, `tools/build_bib.py`); only B3 SPRIG and B11 unresolved.
    6. Write the paper with the positioning in §5, citing CMC prominently.
    7. Update the presentation and meeting notes (`meeting_update_2026-11-17.md` is from before Rounds 7-13).
  - **Dropped:**
    - Round 7 job 5, page summaries: superseded by the graph, never run.
    - Codestral 128K: qa2 is already at the floor at 32K.
- **Kaggle budget:** about 9-10 jobs were left as of 2026-11-25. Rounds 12 and 13 used 6, so roughly 3-4 remain this
  week. RULER + qa5 may need next week's quota.

## 4. How to run experiments (Kaggle, two accounts)
- **Accounts:** justtayyab (token `C:\Users\dell\.kaggle\access_token`) and muhammadmobeennasir (token
  `C:\Users\dell\.kaggle2\access_token`, used through `. tools/kaggle/k2env.sh` / `$K2`).
  - **Never print tokens.**
  - **Never use the sister's account (mahmoodna).**
  - Each account gets 2 GPU sessions at once (queued runs count) and about 30 GPU h per week.
- **Kaggle CLI:** `~/.local/bin/kaggle.exe` (2.2.5, installed with uv).
- **Define jobs** in `tools/kaggle/make_round4.py` (dict `JOBS`).
  - Main script `big_pager_rwkv7.py` (stages notes / teamup / mab).
  - Jobs whose args start with `@notes_fla.py` use the second-architecture script.
- **Build per account:**
  ```bash
  cd tools/kaggle
  OWNER=justtayyab python make_round4.py <jobs>            # then mv vssm-pager-r4<job> k1/
  OWNER=muhammadmobeennasir python make_round4.py <jobs>   # then mv vssm-pager-r4<job> k2/
  ```
  - Kernels embed the code (lzma + base64), so no dataset upload is needed.
- **Push and watch** (run in the background):
  ```bash
  bash tools/kaggle/watch_r8b.sh "<acct:job already running ...>" "<jobs to push, in order; gate=<smoke>:<job> waits for the smoke>" > kaggle_out_rNN_queue.log
  ```
  - The watcher pushes to whichever account has a free slot, downloads finished runs into `kaggle_out_r8/<job>/`, and
    prints the summary lines.
- **Windows:** a background-task stop does not kill the watcher loop. Use PowerShell `Stop-Process` on processes whose
  command line matches `watch_r8b`.
- **After every run (user rule):**
  1. Keep the raw outputs.
  2. Copy the exact code to `tools/code_history/<file>.roundNN_<sha16>.py`. The sha is computed with CRLF→LF, as
     `make_round4.py` prints it.
  3. Add or update a row in `DATA.md`.
  4. Never delete anything on Kaggle without asking. Git push only when asked.
- **Gotchas:**
  - Importing `fla` re-registers mamba2 (OOM): load Mamba models without fla.
  - Mamba runs on Kaggle use transformers' torch path (no mamba_ssm): about 370 tok/s, and an 8K single-pass prefill
    runs out of memory.
  - RWKV G1 needs the chat format with thinking off for MAB.
  - fp16 at 128K is not bit-exact across runs.

## 5. Novelty position (checks 1–5 in `PLAN_round7.md`; papers in `REFERENCES.md` A–F)
- **Prior work we must not claim:**
  - state anchors and fusion: MARCH, Memory Caching;
  - raw-text notes plus native routing: NoteBank 2610.15715, our hop-1 baseline;
  - entity graph + latest-write-wins + traverse from question entities + source-order read: **Contract Memory Compiler
    (CMC) 2609.32658** (Transformer readers, LLM or grammar extraction) — **must cite prominently**;
  - LLM-free co-occurrence graph: TIGRAG;
  - word-linked fragment walk: MaSRead;
  - attention-steered graph: HyperAddress 2610.35412.
- **Still novel (verified 2026-11-25, check 5):**
  1. Multi-hop memory for a **recurrent** LM: stored raw-text notes, chosen and routed by the model's own features,
     replayed from a **clean state** in book order.
  2. Linking without relation extraction, NER, embeddings or an LLM (raw sentences + shared capitalised names +
     latest-fact rule).
  3. The state-snapshot vs text-note analysis.
  4. BABILong qa2/qa3 to 128K vs NoteBank and OPRM on RWKV-7 7.2B / 2.9B (+ Mamba-2).
- **No paper citing NoteBank or extending it to multi-hop was found** as of 2026-11-30 (check 6). Re-check before submission.
- **Rule:** add every related paper to `REFERENCES.md` the moment it is found.

## 6. Key files
| File | What |
|---|---|
| `big_pager_rwkv7.py` | main RWKV-7 code (current bfbcb860f9eee67a): notes, graph, graph_auto, graph_nf, bm25, OPRM (teamup), MAB |
| `notes_fla.py` | same method for FLA models + Mamba-2 (current 0d92c87b43a0be5d) |
| `results_port_rwkv7.md` | all results, round by round (Rounds 4–11 = the paper's numbers) |
| `DATA.md` | index of every run: code hash, raw path, status |
| `PLAN_round7.md` | plan + novelty checks 1–5 |
| `REFERENCES.md` | related work A–F with check status |
| `related_closest_2026-11-23.md` | full-text notes on the closest papers |
| `tools/kaggle/` | job builder, watcher, account folders k1/ k2/ |
| `tools/code_history/` | exact code of every round |
| `presentation/vssm_pager_tour.html` | local copy of the presentation (the claude.ai artifact "vSSM-Pager Tour" belongs to the old Claude account) |
| `meeting_update_2026-11-17.md` | last meeting notes (out of date: before Rounds 7–12) |

## 2026-12-02 14:40 status
- Kaggle weekly GPU quota (30 h) reached on BOTH accounts at 12:48. Not run yet (kernels built in tools/kaggle/k1 and k2): sg3x128, sg2x128 (Round 17d sentence-level graph, smoke r17dsmoke passed), mg2x128 (Round 17c qa2), pq3dist (Round 18). Restart: `bash tools/kaggle/watch_r8b.sh "" "sg3x128 sg2x128 mg2x128 pq3dist"`.
- Round 17 decided the main contrast against us: sentence BM25+PRF beats graph_auto on qa3 (+24/-11, p=0.041) and qa2 (+36/-10, p=0.0002) at matched tokens; native notes rarely hold the full chain (11-14% vs 71-85%). Results in results_port_rwkv7.md.

## 2026-12-06 status
- All queued jobs are done ("failed stages: none"): sg3x128, sg2x128, mg2x128, pq3dist. Results are in results_port_rwkv7.md, under Round 17c qa2, Round 17d and the Round 18 table.
- Round 17d (exploratory): the graph_auto link rule run over book sentences (sg16, about 50-75 tokens) beats sentence BM25+PRF at matched tokens on qa3 (+38/-5) and qa2 (+40/-9). It ties 660-800-token sent_bm25prf on both tasks. sgfill beats sent_bm25prf on qa2 (+23/-7, p=0.005).
- Writer credit on qa2: ga_noseed vs mf2_graph is +15/-3 (p=0.0075), but it is not established on qa3.
- pq3dist: graph_auto is unchanged at 0.22, while sent_bm25prf falls from 0.38 to 0.24.
- Next: a confirmatory Round 17d run on held-out samples (100-199) plus lowercased text, before the sentence-graph claim goes into the paper.
- **Running (2026-12-07 09:10): Round 21 OPRM chunk sweep** (stage oprmsweep, jobs osmoke then os1..os5x128, qa1-qa5 128K samples 0-19, 2K/4K/16K/32K). Watcher `kaggle_out_r21_queue.log`; stats `tools/stats_r21.py` (pre-registered decision rule in DATA.md). Round 20 DONE (paper sec:sentother). Round 19: qa3 done, nc2x128 (qa2) running; stats `tools/stats_r1920.py`. After all land: fold R19/R21 into the paper (abstract, claims 1-3, m5/N1/M4 text), records, report, Google Doc, push, Codex review r4.
- **Earlier (2026-12-06 22:51): Rounds 19 + 20.** One watcher `kaggle_out_r1920_queue.log` (old r19/r20 watchers killed). Kaggle: r20smoke + ss5x128 on justtayyab, r19smoke + nc3x128 on muhammadmobeennasir; ss1x128/ss4x128 wait for r20smoke, nc2x128/st3x128 for r19smoke. agent786 kit2/kit3 runs were cancelled by the user to free slots. Resume if it dies: `bash tools/kaggle/watch_r8b.sh "2:r19smoke 1:r20smoke 1:ss5x128 2:nc3x128" "gate=r20smoke:ss1x128 gate=r20smoke:ss4x128 gate=r19smoke:nc2x128 gate=r19smoke:st3x128" > kaggle_out_r1920_queue.log` (drop finished ones from the first list).
- Paper draft (2026-12-06): `paper/main.tex` builds `paper/main.pdf` (10 pages, latexmk). It states the claims after the Round 17 controls; yellow `\pending{}` boxes are Round 17e numbers, orange `\todo{}` boxes are open items. Round 17e watcher: `kaggle_out_r17f_queue.log`. After 17e: fill in the boxes, then Codex review round 3 (medium; stdin from /dev/null).
- Round 17e DONE (2026-12-06 16:17): held-out sg16 vs sb_m16 confirmed (+36/-4 qa3, +48/-10 qa2, Holm pass); lower-cased names break the sentence rule (0.11/0.05) while sb_fill is unchanged. Numbers: results_port_rwkv7.md, kaggle_out_r8/stats_r17e.txt. Paper boxes filled (13 pages). Next: Codex Reviewer 2 round 3 on paper/main.tex, then the open 	odo items.
