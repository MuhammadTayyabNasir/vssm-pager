"""Kaggle job builder (started as the Round 4 builder, 2026-11-15; every later round adds its jobs to JOBS below).
Usage: OWNER=<kaggle user> python tools/kaggle/make_jobs.py <job> [<job> ...]
Writes a self-contained kernel to tools/kaggle/k1/vssm-pager-r4<job>/ (OWNER justtayyab) or tools/kaggle/k2/... (any other
owner), with the code from src/ embedded (lzma + base64) and hash-checked. Push it with: kaggle kernels push -p <that folder>."""
import base64, hashlib, json, lzma, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMPL = open(os.path.join(ROOT, "tools/kaggle/kernels_built/vssm-pager-port3hybfresh/kg_hybfresh_template.py")).read()
EMB = ["big_pager_rwkv7.py", "big_rwkv7.py", "thresholds_step3e.json", "notes_fla.py", "roleprobe_data.json"]  # last: Round 24 data
PF = {"opt": {"topk": 1, "gate": "win", "W": 64}, "q": "w64:0.99", "gamma": 0.6}
HYB = [["hyb_head90", {"topk": 1, "gate": "head"}, 0.9], ["hyb_head97", {"topk": 1, "gate": "head"}, 0.97]]
def prompts(seeds): return json.dumps([[d, i] for d in (0.1, 0.3, 0.5, 0.7, 0.9) for i in seeds])
def diag(seeds, **kw): return ["--stages", "diag", "--prompts", prompts(seeds), "--diag", json.dumps(
    {"length": 131072, "prefill_fuse": PF, "conditions": HYB, "control": ["hyb_head90"], **kw})]
JOBS = {
    "smoke": ("smoke test of round 4: sync-free observe (throughput 128K), BABILong qa1 x2, OPRM x1",
              ["--stages", "throughput,babi,oprm", "--throughput", json.dumps({"lengths": [131072], "spacings": [2048], "keep_w": False}),
               "--config", json.dumps(PF), "--babi", json.dumps({"samples": [0, 2], "oprm_chunks": [32768]}),
               "--prompts", "[[0.5, 8]]", "--oprm", json.dumps({"chunks": [32768]})]),
    "fresh8": ("turn-aware gate, passkey 128K, new fresh seeds i 8-11", diag(range(8, 12))),
    "fresh12": ("turn-aware gate, passkey 128K, new fresh seeds i 12-15", diag(range(12, 16))),
    "sp4ka": ("turn-aware gate at 1 anchor per 4K tokens, passkey 128K, seeds i 0-3", ["--spacing", "4096"] + diag(range(0, 4))),
    "sp4kb": ("turn-aware gate at 1 anchor per 4K tokens, passkey 128K, seeds i 4-7", ["--spacing", "4096"] + diag(range(4, 8))),
    "oprm": ("OPRM rival (chunked prefill, lowest-entropy chunk), passkey 128K, seeds i 0-7, chunks 8K/32K",
             ["--stages", "oprm", "--prompts", prompts(range(0, 8)), "--oprm", json.dumps({"chunks": [8192, 32768]})]),
    "babia": ("BABILong qa1 128k samples 0-24: base, head90, turn-aware gate, OPRM 8K/32K",
              ["--stages", "babi", "--babi", json.dumps({"samples": [0, 25]})]),
    "babib": ("BABILong qa1 128k samples 25-49: base, head90, turn-aware gate, OPRM 8K/32K",
              ["--stages", "babi", "--babi", json.dumps({"samples": [25, 50]})]),
    "b32q1": ("BABILong qa1 32k samples 0-49: base, head90, turn-aware gate, OPRM 8K (base can do the task at 32K)",
              ["--stages", "babi", "--babi", json.dumps({"config": "32k", "tasks": ["qa1"], "samples": [0, 50], "oprm_chunks": [8192]})]),
    "b32q2": ("BABILong qa2 32k samples 0-49: base, head90, turn-aware gate, OPRM 8K (two supporting facts)",
              ["--stages", "babi", "--babi", json.dumps({"config": "32k", "tasks": ["qa2"], "samples": [0, 50], "oprm_chunks": [8192]})]),
    "thr": ("clean throughput re-measure with the sync-free observe step: warm-up at 32K, then 64K and 128K, spacing 2K/4K",
            ["--stages", "throughput", "--throughput", json.dumps({"lengths": [32768, 65536, 131072], "spacings": [2048, 4096], "keep_w": False}),
             "--config", json.dumps(PF)]),
    # second account (muhammadmobeennasir, 2026-11-15 18:20): OWNER=muhammadmobeennasir python make_jobs.py fresh16 ...
    "fresh16": ("turn-aware gate, passkey 128K, new fresh seeds i 16-19", diag(range(16, 20))),
    "fresh20": ("turn-aware gate, passkey 128K, new fresh seeds i 20-23", diag(range(20, 24))),
    "b64a": ("BABILong qa1 64k samples 0-24: base, head90, turn-aware gate, OPRM 8K/32K (length trend 32K/64K/128K)",
             ["--stages", "babi", "--babi", json.dumps({"config": "64k", "samples": [0, 25]})]),
    "b64b": ("BABILong qa1 64k samples 25-49: base, head90, turn-aware gate, OPRM 8K/32K (length trend 32K/64K/128K)",
             ["--stages", "babi", "--babi", json.dumps({"config": "64k", "samples": [25, 50]})]),
    # second account, extra jobs (2026-11-15 18:45, user: "keep running, run everything")
    "fresh24": ("turn-aware gate, passkey 128K, new fresh seeds i 24-27", diag(range(24, 28))),
    "fresh28": ("turn-aware gate, passkey 128K, new fresh seeds i 28-31", diag(range(28, 32))),
    "b16q1": ("BABILong qa1 16k samples 0-49: base, head90, turn-aware gate, OPRM 8K (length trend down to 16K)",
              ["--stages", "babi", "--babi", json.dumps({"config": "16k", "tasks": ["qa1"], "samples": [0, 50], "oprm_chunks": [8192]})]),
    "b32q3": ("BABILong qa3 32k samples 0-49: base, head90, turn-aware gate, OPRM 8K (three supporting facts)",
              ["--stages", "babi", "--babi", json.dumps({"config": "32k", "tasks": ["qa3"], "samples": [0, 50], "oprm_chunks": [8192]})]),
    # Round 5 (2026-11-16, user: run the team-up, and OPRM over our own snapshots): stage teamup, 2nd account
    "tsmoke": ("Round 5 smoke test: teamup stage (base, pager top-1/top-3, OPRM, team-up, rewind) on BABILong qa1 4k x2, chunk 2K",
               ["--stages", "teamup", "--teamup", json.dumps({"config": "4k", "tasks": ["qa1"], "samples": [0, 2], "chunk": 2048, "max_new": 5})]),
    "tq3x32": ("Round 5: OPRM + pager team-up and rewind (OPRM over our snapshots), BABILong qa3 32k samples 0-49, chunk 8K",
               ["--stages", "teamup", "--teamup", json.dumps({"config": "32k", "tasks": ["qa3"], "samples": [0, 50], "max_new": 5})]),
    "tq2x32": ("Round 5: OPRM + pager team-up and rewind, BABILong qa2 32k samples 0-49, chunk 8K",
               ["--stages", "teamup", "--teamup", json.dumps({"config": "32k", "tasks": ["qa2"], "samples": [0, 50], "max_new": 5})]),
    "tq1x64": ("Round 5: OPRM + pager team-up and rewind, BABILong qa1 64k samples 0-49, chunk 8K",
               ["--stages", "teamup", "--teamup", json.dumps({"config": "64k", "tasks": ["qa1"], "samples": [0, 50], "max_new": 5})]),
    "tq1x32": ("Round 5: OPRM + pager team-up and rewind, BABILong qa1 32k samples 0-49, chunk 8K",
               ["--stages", "teamup", "--teamup", json.dumps({"config": "32k", "tasks": ["qa1"], "samples": [0, 50], "max_new": 5})]),
    # Round 5b (2026-11-16 evening, user: ~6 GPU h left): does team-up beat OPRM at 128K? (64K hint: 0.48 vs 0.42, +4/-1)
    "tq1x128a": ("Round 5b: OPRM + pager team-up and rewind, BABILong qa1 128k samples 0-24, chunk 8K",
                 ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa1"], "samples": [0, 25], "max_new": 5})]),
    "tq1x128b": ("Round 5b: OPRM + pager team-up and rewind, BABILong qa1 128k samples 25-49, chunk 8K",
                 ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa1"], "samples": [25, 50], "max_new": 5})]),
    # Round 6 (2026-11-17, user: split the nested question into simple ones and combine; ~1 GPU h per account)
    "sq2x32": ("Round 6: split question (copy object / holder sentences per chunk, re-read them, chain), BABILong qa2 32k, stops at 40 min",
               ["--stages", "split", "--split", json.dumps({"config": "32k", "tasks": ["qa2"], "samples": [0, 50], "budget_s": 2400})]),
    "sq3x32": ("Round 6: split question (copy object / holder sentences per chunk, re-read them), BABILong qa3 32k, stops at 40 min",
               ["--stages", "split", "--split", json.dumps({"config": "32k", "tasks": ["qa3"], "samples": [0, 50], "budget_s": 2400})]),
    # after two crashed tries on the 2nd account (~19 min used): qa2 only, split over both accounts
    "sq2a": ("Round 6: split question, BABILong qa2 32k samples 0-24, stops at 45 min (justtayyab)",
             ["--stages", "split", "--split", json.dumps({"config": "32k", "tasks": ["qa2"], "samples": [0, 25], "budget_s": 2700})]),
    "sq2b": ("Round 6: split question, BABILong qa2 32k samples 25-49, stops at 25 min (muhammadmobeennasir, ~40 min left)",
             ["--stages", "split", "--split", json.dumps({"config": "32k", "tasks": ["qa2"], "samples": [25, 50], "budget_s": 1500})]),
    # Round 7 (2026-11-22, user: run the multi-hop experiments on both accounts): notes / hops / graph stage
    "nsmoke": ("Round 7 smoke test: notes stage (NoteBank-style notes, hop loop, entity graph, oracle_lex) on BABILong qa2 4k x2",
               ["--stages", "notes", "--notes", json.dumps({"config": "4k", "tasks": ["qa2"], "samples": [0, 2], "budget_s": 900})]),
    "nq2x32": ("Round 7: notes / hops / graph, BABILong qa2 32k samples 0-49",
               ["--stages", "notes", "--notes", json.dumps({"config": "32k", "tasks": ["qa2"], "samples": [0, 50], "budget_s": 30000})]),
    "nq3x32": ("Round 7: notes / hops / graph, BABILong qa3 32k samples 0-49",
               ["--stages", "notes", "--notes", json.dumps({"config": "32k", "tasks": ["qa3"], "samples": [0, 50], "budget_s": 30000})]),
    # second notebook per account (user: 2 accounts x 2 notebooks in parallel)
    "nq1x32": ("Round 7: notes / hops / graph, BABILong qa1 32k samples 0-49 (single-hop sanity check of hop 1)",
               ["--stages", "notes", "--notes", json.dumps({"config": "32k", "tasks": ["qa1"], "samples": [0, 50], "budget_s": 30000})]),
    "nq2x128": ("Round 7: notes / hops / graph, BABILong qa2 128k samples 0-24",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [0, 25], "budget_s": 39000})]),
    # Round 7b (2026-11-22, user: build the graph without the bAbI word list): graph vs graph_auto only (same samples as nq*)
    "gsmoke": ("Round 7b smoke test: graph + graph_auto on BABILong qa2 4k x2",
               ["--stages", "notes", "--notes", json.dumps({"config": "4k", "tasks": ["qa2"], "samples": [0, 2], "budget_s": 900, "conds": ["graph", "graph_auto"]})]),
    "ga2x32": ("Round 7b: graph vs graph_auto (no task word list), BABILong qa2 32k samples 0-49",
               ["--stages", "notes", "--notes", json.dumps({"config": "32k", "tasks": ["qa2"], "samples": [0, 50], "budget_s": 30000, "conds": ["graph", "graph_auto"]})]),
    "oq2x128": ("Round 7c: OPRM 8K baseline (no pager arms: fuse []), BABILong qa2 128k samples 0-24 (same as nq2x128)",
                ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [0, 25], "max_new": 5, "fuse": []})]),
    # Round 7d (2026-11-22, novelty check 2): reviewer baselines at the same note budget as graph_auto
    "bsmoke": ("Round 7d smoke test: graph_auto, graph_rand, bm25, bm25_prf on BABILong qa2 4k x2",
               ["--stages", "notes", "--notes", json.dumps({"config": "4k", "tasks": ["qa2"], "samples": [0, 2], "budget_s": 900, "conds": ["graph_auto", "graph_rand", "bm25", "bm25_prf"]})]),
    "bq2x32": ("Round 7d: graph_auto vs graph_rand (no time rule) vs BM25 vs BM25+PRF, BABILong qa2 32k samples 0-49",
               ["--stages", "notes", "--notes", json.dumps({"config": "32k", "tasks": ["qa2"], "samples": [0, 50], "budget_s": 30000, "conds": ["graph_auto", "graph_rand", "bm25", "bm25_prf"]})]),
    "bq3x32": ("Round 7d: graph_auto vs graph_rand (no time rule) vs BM25 vs BM25+PRF, BABILong qa3 32k samples 0-49",
               ["--stages", "notes", "--notes", json.dumps({"config": "32k", "tasks": ["qa3"], "samples": [0, 50], "budget_s": 30000, "conds": ["graph_auto", "graph_rand", "bm25", "bm25_prf"]})]),
    # Round 7e (2026-11-22): qa2 128K samples 25-49 for significance (graph vs OPRM was +6/-1 on 0-24)
    "nq2x128b": ("Round 7e: base / NoteBank R4 / graph / graph_auto / bm25_prf, BABILong qa2 128k samples 25-49",
                 ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [25, 50], "budget_s": 39000, "conds": ["base", "nb_R4", "graph", "graph_auto", "bm25_prf"]})]),
    "oq2x128b": ("Round 7e: OPRM 8K baseline (fuse []), BABILong qa2 128k samples 25-49",
                 ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [25, 50], "max_new": 5, "fuse": []})]),
    # Round 7f (2026-11-22): qa3 at 128K, does the OPRM collapse repeat on 3-fact questions?
    "nq3x128": ("Round 7f: base / NoteBank R4 / graph / graph_auto / bm25_prf, BABILong qa3 128k samples 0-24",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 25], "budget_s": 39000, "conds": ["base", "nb_R4", "graph", "graph_auto", "bm25_prf"]})]),
    "oq3x128": ("Round 7f: OPRM 8K baseline (fuse [], rewind off; v1 crashed in rewind), BABILong qa3 128k samples 0-24",
                ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 25], "max_new": 5, "fuse": [], "rewind": False})]),
    # Round 8a (2026-11-23): samples 50-99 at 32K (more questions; qa3 vs OPRM was a tie with run-to-run noise)
    "nq3x32c": ("Round 8a: base / NoteBank R4 / graph / graph_auto / bm25_prf, BABILong qa3 32k samples 50-99",
                ["--stages", "notes", "--notes", json.dumps({"config": "32k", "tasks": ["qa3"], "samples": [50, 100], "budget_s": 30000, "conds": ["base", "nb_R4", "graph", "graph_auto", "bm25_prf"]})]),
    "oq3x32c": ("Round 8a: OPRM 8K (fuse [], rewind off), BABILong qa3 32k samples 50-99",
                ["--stages", "teamup", "--teamup", json.dumps({"config": "32k", "tasks": ["qa3"], "samples": [50, 100], "max_new": 5, "fuse": [], "rewind": False})]),
    "nq2x32c": ("Round 8a: base / NoteBank R4 / graph / graph_auto / bm25_prf, BABILong qa2 32k samples 50-99",
                ["--stages", "notes", "--notes", json.dumps({"config": "32k", "tasks": ["qa2"], "samples": [50, 100], "budget_s": 30000, "conds": ["base", "nb_R4", "graph", "graph_auto", "bm25_prf"]})]),
    "oq2x32c": ("Round 8a: OPRM 8K (fuse [], rewind off), BABILong qa2 32k samples 50-99",
                ["--stages", "teamup", "--teamup", json.dumps({"config": "32k", "tasks": ["qa2"], "samples": [50, 100], "max_new": 5, "fuse": [], "rewind": False})]),
    # Round 8b (2026-11-23): MemoryAgentBench FactConsolidation (NoteBank's multi-hop benchmark)
    "msmoke": ("Round 8b smoke test: mab stage on every FactConsolidation multi-hop row, 2 questions each (lists sources)",
               ["--stages", "mab", "--mab", json.dumps({"source_has": ["mh"], "questions": [0, 2], "budget_s": 2400})]),
    "mmh32": ("Round 8b: MemoryAgentBench FactConsolidation multi-hop 32K, 100 questions",
              ["--stages", "mab", "--mab", json.dumps({"source_has": ["mh", "32k"], "questions": [0, 100], "budget_s": 30000})]),
    "msh32": ("Round 8b: MemoryAgentBench FactConsolidation single-hop 32K, 100 questions",
              ["--stages", "mab", "--mab", json.dumps({"source_has": ["sh", "32k"], "questions": [0, 100], "budget_s": 30000})]),
    # Round 8c (2026-11-23): second model size, RWKV-7 G1j 2.9B (32 layers, same settings); notes + OPRM in one job
    "s29smoke": ("Round 8c smoke test: RWKV-7 G1j 2.9B, notes + OPRM on BABILong qa2 4k x2",
                 ["--model", "fla-hub/RWKV7-G1j-2.9B-20260831", "--stages", "notes,teamup",
                  "--notes", json.dumps({"config": "4k", "tasks": ["qa2"], "samples": [0, 2], "budget_s": 900, "conds": ["base", "nb_R4", "graph", "graph_auto", "bm25_prf"]}),
                  "--teamup", json.dumps({"config": "4k", "tasks": ["qa2"], "samples": [0, 2], "max_new": 5, "fuse": [], "rewind": False})]),
    "s29q2": ("Round 8c: RWKV-7 G1j 2.9B, notes (base / NoteBank / graph / graph_auto / bm25_prf) + OPRM, BABILong qa2 32k samples 0-49",
              ["--model", "fla-hub/RWKV7-G1j-2.9B-20260831", "--stages", "notes,teamup",
               "--notes", json.dumps({"config": "32k", "tasks": ["qa2"], "samples": [0, 50], "budget_s": 30000, "conds": ["base", "nb_R4", "graph", "graph_auto", "bm25_prf"]}),
               "--teamup", json.dumps({"config": "32k", "tasks": ["qa2"], "samples": [0, 50], "max_new": 5, "fuse": [], "rewind": False})]),
    "s29q3": ("Round 8c: RWKV-7 G1j 2.9B, notes (base / NoteBank / graph / graph_auto / bm25_prf) + OPRM, BABILong qa3 32k samples 0-49",
              ["--model", "fla-hub/RWKV7-G1j-2.9B-20260831", "--stages", "notes,teamup",
               "--notes", json.dumps({"config": "32k", "tasks": ["qa3"], "samples": [0, 50], "budget_s": 30000, "conds": ["base", "nb_R4", "graph", "graph_auto", "bm25_prf"]}),
               "--teamup", json.dumps({"config": "32k", "tasks": ["qa3"], "samples": [0, 50], "max_new": 5, "fuse": [], "rewind": False})]),
    # Round 8d (2026-11-23): question-aware time rule for qa3 ("before the Y": read the graph as of the latest Y note)
    "qsmoke": ("Round 8d smoke test: graph_auto vs graph_qt on BABILong qa3 4k x2",
               ["--stages", "notes", "--notes", json.dumps({"config": "4k", "tasks": ["qa3"], "samples": [0, 2], "budget_s": 900, "conds": ["graph_auto", "graph_qt"]})]),
    "gq3x32": ("Round 8d: graph_auto vs graph_qt (question-aware time cut), BABILong qa3 32k samples 0-49",
               ["--stages", "notes", "--notes", json.dumps({"config": "32k", "tasks": ["qa3"], "samples": [0, 50], "budget_s": 30000, "conds": ["graph_auto", "graph_qt"]})]),
    # Round 8e (2026-11-23): second architecture, FLA DeltaNet 1.3B (100B tokens); one worker per T4
    "dsmoke": ("Round 8e smoke test: DeltaNet 1.3B notes / graph / OPRM, BABILong qa2 + qa3 4k x2 (one job per GPU)",
               ["@notes_fla.py", "--model", "fla-hub/delta_net-1.3B-100B", "--jobs", json.dumps([
                   {"task": "qa2", "config": "4k", "samples": [0, 2]}, {"task": "qa3", "config": "4k", "samples": [0, 2]}])]),
    "dq23x32": ("Round 8e: DeltaNet 1.3B notes / graph / OPRM, BABILong qa2 and qa3 32k samples 0-49 (one task per GPU)",
                ["@notes_fla.py", "--model", "fla-hub/delta_net-1.3B-100B", "--jobs", json.dumps([
                    {"task": "qa2", "config": "32k", "samples": [0, 50]}, {"task": "qa3", "config": "32k", "samples": [0, 50]}])]),
    "dq1x32": ("Round 8e: DeltaNet 1.3B notes / graph / OPRM, BABILong qa1 32k samples 0-49 split over 2 GPUs",
               ["@notes_fla.py", "--model", "fla-hub/delta_net-1.3B-100B", "--jobs", json.dumps([
                   {"task": "qa1", "config": "32k", "samples": [0, 25]}, {"task": "qa1", "config": "32k", "samples": [25, 50]}])]),
    # Round 8b v2 (2026-11-23): MAB with every fact stored as a note, graph budget by link distance, forced answer
    "msmoke2": ("Round 8b v2 smoke test: mab stage (all sentences as notes, level-ranked graph) on the multi-hop 6K + 32K rows, 4 questions each",
                ["--stages", "mab", "--mab", json.dumps({"source_has": ["mh"], "rows": [0, 1], "questions": [0, 4], "budget_s": 2400})]),
    "msmoke3": ("Round 8b v3 smoke test: mab with the RWKV G1 chat format (thinking off), multi-hop 32K and single-hop 32K rows, 8 questions each",
                ["--stages", "mab", "--mab", json.dumps({"source_has": ["32k"], "questions": [0, 8], "budget_s": 2400})]),
    "mmh32b": ("Round 8b v2: MemoryAgentBench FactConsolidation multi-hop 32K, 100 questions",
               ["--stages", "mab", "--mab", json.dumps({"source_has": ["mh", "32k"], "questions": [0, 100], "budget_s": 30000})]),
    "msh32b": ("Round 8b v2: MemoryAgentBench FactConsolidation single-hop 32K, 100 questions",
               ["--stages", "mab", "--mab", json.dumps({"source_has": ["sh", "32k"], "questions": [0, 100], "budget_s": 30000})]),
    "mmh6b": ("Round 8b v2: MemoryAgentBench FactConsolidation multi-hop 6K, 100 questions",
              ["--stages", "mab", "--mab", json.dumps({"source_has": ["mh", "6k"], "questions": [0, 100], "budget_s": 30000})]),
    # Round 8f (2026-11-23): qa3 128K samples 25-49 for significance (graph vs OPRM +6/-1 on 0-24)
    "nq3x128b": ("Round 8f: base / NoteBank R4 / graph / graph_auto / bm25_prf, BABILong qa3 128k samples 25-49",
                 ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [25, 50], "budget_s": 39000, "conds": ["base", "nb_R4", "graph", "graph_auto", "bm25_prf"]})]),
    "oq3x128b": ("Round 8f: OPRM 8K (fuse [], rewind off), BABILong qa3 128k samples 25-49",
                 ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [25, 50], "max_new": 5, "fuse": [], "rewind": False})]),
    # Round 9 (2026-11-24): qa3 128K samples 50-99 (4 jobs of 25) for graph vs OPRM significance
    "nq3x128c": ("Round 9: base / NoteBank R4 / graph / graph_auto / bm25_prf, BABILong qa3 128k samples 50-74",
                 ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [50, 75], "budget_s": 39000, "conds": ["base", "nb_R4", "graph", "graph_auto", "bm25_prf"]})]),
    "oq3x128c": ("Round 9: OPRM 8K (fuse [], rewind off), BABILong qa3 128k samples 50-74",
                 ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [50, 75], "max_new": 5, "fuse": [], "rewind": False})]),
    "nq3x128d": ("Round 9: base / NoteBank R4 / graph / graph_auto / bm25_prf, BABILong qa3 128k samples 75-99",
                 ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [75, 100], "budget_s": 39000, "conds": ["base", "nb_R4", "graph", "graph_auto", "bm25_prf"]})]),
    "oq3x128d": ("Round 9: OPRM 8K (fuse [], rewind off), BABILong qa3 128k samples 75-99",
                 ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [75, 100], "max_new": 5, "fuse": [], "rewind": False})]),
    # Round 10 (2026-11-24): native-feature links (graph_nf: latest routed neighbours; graph_nf_top: best-voted, no time rule)
    "nfsmoke": ("Round 10 smoke: native-feature link graph, BABILong qa2+qa3 4k x2",
                ["--stages", "notes", "--notes", json.dumps({"config": "4k", "tasks": ["qa2", "qa3"], "samples": [0, 2], "budget_s": 1500, "conds": ["nb_R4", "graph_auto", "graph_nf", "graph_nf_top"]})]),
    "nf2x32": ("Round 10: NoteBank R4 / graph_auto / graph_nf / graph_nf_top, BABILong qa2 32k samples 0-49",
                ["--stages", "notes", "--notes", json.dumps({"config": "32k", "tasks": ["qa2"], "samples": [0, 50], "budget_s": 39000, "conds": ["nb_R4", "graph_auto", "graph_nf", "graph_nf_top"]})]),
    "nf3x32": ("Round 10: NoteBank R4 / graph_auto / graph_nf / graph_nf_top, BABILong qa3 32k samples 0-49",
                ["--stages", "notes", "--notes", json.dumps({"config": "32k", "tasks": ["qa3"], "samples": [0, 50], "budget_s": 39000, "conds": ["nb_R4", "graph_auto", "graph_nf", "graph_nf_top"]})]),
    "nf3x128a": ("Round 10: NoteBank R4 / graph_auto / graph_nf / graph_nf_top, BABILong qa3 128k samples 0-24",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 25], "budget_s": 39000, "conds": ["nb_R4", "graph_auto", "graph_nf", "graph_nf_top"]})]),
    "nf3x128b": ("Round 10: NoteBank R4 / graph_auto / graph_nf / graph_nf_top, BABILong qa3 128k samples 25-49",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [25, 50], "budget_s": 39000, "conds": ["nb_R4", "graph_auto", "graph_nf", "graph_nf_top"]})]),
    # Round 11 (2026-11-25): qa2 128K to n=100 (samples 50-99 all methods; graph_auto + bm25_prf on 0-24)
    "nq2x128c": ("Round 11: base / NoteBank R4 / graph / graph_auto / bm25_prf, BABILong qa2 128k samples 50-74",
                 ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [50, 75], "budget_s": 39000, "conds": ["base", "nb_R4", "graph", "graph_auto", "bm25_prf"]})]),
    "oq2x128c": ("Round 11: OPRM 8K (fuse [], rewind off), BABILong qa2 128k samples 50-74",
                 ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [50, 75], "max_new": 5, "fuse": [], "rewind": False})]),
    "nq2x128d": ("Round 11: base / NoteBank R4 / graph / graph_auto / bm25_prf, BABILong qa2 128k samples 75-99",
                 ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [75, 100], "budget_s": 39000, "conds": ["base", "nb_R4", "graph", "graph_auto", "bm25_prf"]})]),
    "oq2x128d": ("Round 11: OPRM 8K (fuse [], rewind off), BABILong qa2 128k samples 75-99",
                 ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [75, 100], "max_new": 5, "fuse": [], "rewind": False})]),
    "ga2x128a": ("Round 11: graph_auto / bm25_prf, BABILong qa2 128k samples 0-24 (fills the 7e gap)",
                 ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [0, 25], "budget_s": 39000, "conds": ["graph_auto", "bm25_prf"]})]),
    # Round 12 (2026-11-29): second architecture, Mamba-2 (Codestral 7B, split over 2 T4s); native key B, query C
    "cmsmoke": ("Round 12 smoke: Mamba-Codestral 7B notes / graph / OPRM, BABILong qa2+qa3 4k x2",
               ["@notes_fla.py", "--model", "mistralai/Mamba-Codestral-7B-v0.1", "--jobs", json.dumps([{"task": "qa2", "config": "4k", "samples": [0, 2]}, {"task": "qa3", "config": "4k", "samples": [0, 2]}])]),
    "cm2x32a": ("Round 12: Mamba-Codestral 7B notes / graph / OPRM, BABILong qa2 32k samples 0-24",
               ["@notes_fla.py", "--model", "mistralai/Mamba-Codestral-7B-v0.1", "--jobs", json.dumps([{"task": "qa2", "config": "32k", "samples": [0, 25]}])]),
    "cm2x32b": ("Round 12: Mamba-Codestral 7B notes / graph / OPRM, BABILong qa2 32k samples 25-49",
               ["@notes_fla.py", "--model", "mistralai/Mamba-Codestral-7B-v0.1", "--jobs", json.dumps([{"task": "qa2", "config": "32k", "samples": [25, 50]}])]),
    "cm3x32a": ("Round 12: Mamba-Codestral 7B notes / graph / OPRM, BABILong qa3 32k samples 0-24",
               ["@notes_fla.py", "--model", "mistralai/Mamba-Codestral-7B-v0.1", "--jobs", json.dumps([{"task": "qa3", "config": "32k", "samples": [0, 25]}])]),
    "cm3x32b": ("Round 12: Mamba-Codestral 7B notes / graph / OPRM, BABILong qa3 32k samples 25-49",
               ["@notes_fla.py", "--model", "mistralai/Mamba-Codestral-7B-v0.1", "--jobs", json.dumps([{"task": "qa3", "config": "32k", "samples": [25, 50]}])]),
    "cm3x32c": ("Round 13: Mamba-Codestral 7B notes / graph / OPRM, BABILong qa3 32k samples 50-74 (extend Round 12 to n=100)",
               ["@notes_fla.py", "--model", "mistralai/Mamba-Codestral-7B-v0.1", "--jobs", json.dumps([{"task": "qa3", "config": "32k", "samples": [50, 75]}])]),
    "cm3x32d": ("Round 13: Mamba-Codestral 7B notes / graph / OPRM, BABILong qa3 32k samples 75-99 (extend Round 12 to n=100)",
               ["@notes_fla.py", "--model", "mistralai/Mamba-Codestral-7B-v0.1", "--jobs", json.dumps([{"task": "qa3", "config": "32k", "samples": [75, 100]}])]),
    # Round 14 (2026-11-30): RULER multi-item (Round 7 job 3, NoteBank's benchmark) and BABILong qa5 128K, RWKV-7 7.2B
    "r14smoke": ("Round 14 smoke: RULER mk/mv/mq 4K x2 + notes and OPRM on BABILong qa5 4k x2",
                 ["--stages", "ruler,notes,teamup",
                  "--ruler", json.dumps({"tasks": ["mk", "mv", "mq"], "length": 4096, "samples": [0, 2], "n_docs": 1}),
                  "--notes", json.dumps({"config": "4k", "tasks": ["qa5"], "samples": [0, 2], "budget_s": 3000, "conds": ["base", "nb_R4", "graph_auto", "bm25_prf"]}),
                  "--teamup", json.dumps({"config": "4k", "tasks": ["qa5"], "samples": [0, 2], "max_new": 5, "fuse": [], "rewind": False})]),
    "ru128mv": ("Round 14: RULER multivalue 128K samples 0-24: base / NoteBank R4,R8 / graph_auto / gather / bm25 / OPRM 8K",
                ["--stages", "ruler", "--ruler", json.dumps({"tasks": ["mv"], "length": 131072, "samples": [0, 25]})]),
    "ru128mq": ("Round 14: RULER multiquery 128K samples 0-24: base / NoteBank R4,R8 / graph_auto / gather / bm25 / OPRM 8K",
                ["--stages", "ruler", "--ruler", json.dumps({"tasks": ["mq"], "length": 131072, "samples": [0, 25]})]),
    "ru128mk": ("Round 14: RULER multikey 128K samples 0-24: base / NoteBank R4,R8 / graph_auto / gather / bm25 / OPRM 8K",
                ["--stages", "ruler", "--ruler", json.dumps({"tasks": ["mk"], "length": 131072, "samples": [0, 25]})]),
    "nq5x128a": ("Round 14: base / NoteBank R4 / graph_auto / bm25_prf, BABILong qa5 128k samples 0-24",
                 ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa5"], "samples": [0, 25], "budget_s": 39000, "conds": ["base", "nb_R4", "graph_auto", "bm25_prf"]})]),
    "oq5x128a": ("Round 14: OPRM 8K (fuse [], rewind off), BABILong qa5 128k samples 0-24",
                 ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa5"], "samples": [0, 25], "max_new": 5, "fuse": [], "rewind": False})]),
    # Round 15 (2026-11-30): cost table (stage cost, per-phase timing) + BABILong qa5 128K samples 25-99 (extend to n=100)
    "r15smoke": ("Round 15 smoke: cost stage on BABILong qa2 4k x2 (OPRM chunk 1024 so it has several chunks)",
                 ["--stages", "cost", "--cost", json.dumps({"config": "4k", "tasks": ["qa2"], "samples": [0, 2], "oprm_chunk": 1024})]),
    "co2x128": ("Round 15: cost per method (plain read, note write, route, reads, OPRM 8K; time / tokens / memory), BABILong qa2 128k samples 0-5",
                ["--stages", "cost", "--cost", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [0, 6]})]),
    "nq5x128b": ("Round 15: base / NoteBank R4 / graph_auto / bm25_prf, BABILong qa5 128k samples 25-61",
                 ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa5"], "samples": [25, 62], "budget_s": 39000, "conds": ["base", "nb_R4", "graph_auto", "bm25_prf"]})]),
    "nq5x128c": ("Round 15: base / NoteBank R4 / graph_auto / bm25_prf, BABILong qa5 128k samples 62-99",
                 ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa5"], "samples": [62, 100], "budget_s": 39000, "conds": ["base", "nb_R4", "graph_auto", "bm25_prf"]})]),
    "oq5x128b": ("Round 15: OPRM 8K (fuse [], rewind off), BABILong qa5 128k samples 25-61",
                 ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa5"], "samples": [25, 62], "max_new": 5, "fuse": [], "rewind": False})]),
    "oq5x128c": ("Round 15: OPRM 8K (fuse [], rewind off), BABILong qa5 128k samples 62-99",
                 ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa5"], "samples": [62, 100], "max_new": 5, "fuse": [], "rewind": False})]),
    # Round 16 (2026-12-01): BABILong qa1 + qa4 128K (complete qa1-qa5), n=50 each; qa4 gets its own prompt
    "r16smoke": ("Round 16 smoke: notes + OPRM on BABILong qa1 and qa4 4k x2",
                 ["--stages", "notes,teamup",
                  "--notes", json.dumps({"config": "4k", "tasks": ["qa1", "qa4"], "samples": [0, 2], "budget_s": 3000, "conds": ["base", "nb_R4", "graph_auto", "bm25_prf"]}),
                  "--teamup", json.dumps({"config": "4k", "tasks": ["qa1", "qa4"], "samples": [0, 2], "max_new": 5, "fuse": [], "rewind": False})]),
    "nq1x128": ("Round 16: base / NoteBank R4 / graph_auto / bm25_prf, BABILong qa1 128k samples 0-49",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa1"], "samples": [0, 50], "budget_s": 39000, "conds": ["base", "nb_R4", "graph_auto", "bm25_prf"]})]),
    "oq1x128": ("Round 16: OPRM 8K (fuse [], rewind off), BABILong qa1 128k samples 0-49",
                ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa1"], "samples": [0, 50], "max_new": 5, "fuse": [], "rewind": False})]),
    "nq4x128": ("Round 16: base / NoteBank R4 / graph_auto / bm25_prf, BABILong qa4 128k samples 0-49",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa4"], "samples": [0, 50], "budget_s": 39000, "conds": ["base", "nb_R4", "graph_auto", "bm25_prf"]})]),
    "oq4x128": ("Round 16: OPRM 8K (fuse [], rewind off), BABILong qa4 128k samples 0-49",
                ["--stages", "teamup", "--teamup", json.dumps({"config": "128k", "tasks": ["qa4"], "samples": [0, 50], "max_new": 5, "fuse": [], "rewind": False})]),
    # Round 17 (2026-12-01): reviewer controls (Codex review M1/M2/M4): no native seed, no name expansion,
    # model-free writer + same rule, sentence-level bm25+PRF at graph_auto's token budget; qa2/qa3 128K n=100
    "r17smoke": ("Round 17 smoke: reviewer controls on BABILong qa3 4k x2",
                 ["--stages", "notes", "--notes", json.dumps({"config": "4k", "tasks": ["qa3"], "samples": [0, 2], "budget_s": 3000, "conds": ["graph_auto", "bm25_prf", "ga_noseed", "ga_direct", "mf_graph", "sent_bm25prf", "gold"]})]),
    "rc2x128a": ("Round 17: reviewer controls (graph_auto / bm25_prf / no seed / direct hits at matched tokens / model-free writer / sentence bm25+PRF / gold chain + gold readers), BABILong qa2 128k samples 0-49",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [0, 50], "budget_s": 39000, "conds": ["graph_auto", "bm25_prf", "ga_noseed", "ga_direct", "mf_graph", "sent_bm25prf", "gold"]})]),
    "rc2x128b": ("Round 17: reviewer controls (graph_auto / bm25_prf / no seed / direct hits at matched tokens / model-free writer / sentence bm25+PRF / gold chain + gold readers), BABILong qa2 128k samples 50-99",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [50, 100], "budget_s": 39000, "conds": ["graph_auto", "bm25_prf", "ga_noseed", "ga_direct", "mf_graph", "sent_bm25prf", "gold"]})]),
    "rc3x128a": ("Round 17: reviewer controls (graph_auto / bm25_prf / no seed / direct hits at matched tokens / model-free writer / sentence bm25+PRF / gold chain + gold readers), BABILong qa3 128k samples 0-49",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 50], "budget_s": 39000, "conds": ["graph_auto", "bm25_prf", "ga_noseed", "ga_direct", "mf_graph", "sent_bm25prf", "gold"]})]),
    "rc3x128b": ("Round 17: reviewer controls (graph_auto / bm25_prf / no seed / direct hits at matched tokens / model-free writer / sentence bm25+PRF / gold chain + gold readers), BABILong qa3 128k samples 50-99",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [50, 100], "budget_s": 39000, "conds": ["graph_auto", "bm25_prf", "ga_noseed", "ga_direct", "mf_graph", "sent_bm25prf", "gold"]})]),
    # Round 18 (2026-12-01): reviewer M3, meaning-preserving perturbations on qa3 128K samples 0-49 (paired with rc3x128a)
    "r18smoke": ("Round 18 smoke: distract perturbation on BABILong qa3 4k x2",
                 ["--stages", "notes", "--notes", json.dumps({"config": "4k", "tasks": ["qa3"], "samples": [0, 2], "budget_s": 3000, "perturb": "distract", "conds": ["graph_auto", "bm25_prf", "sent_bm25prf", "gold", "qonly"]})]),
    "pq3lower": ("Round 18: perturbation lower, graph_auto / bm25_prf / sentence bm25+PRF / gold chain + gold readers / question only, BABILong qa3 128k samples 0-49",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 50], "budget_s": 39000, "perturb": "lower", "conds": ["graph_auto", "bm25_prf", "sent_bm25prf", "gold", "qonly"]})]),
    "pq3adj": ("Round 18: perturbation adj, graph_auto / bm25_prf / sentence bm25+PRF / gold chain + gold readers / question only, BABILong qa3 128k samples 0-49",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 50], "budget_s": 39000, "perturb": "adj", "conds": ["graph_auto", "bm25_prf", "sent_bm25prf", "gold", "qonly"]})]),
    "pq3para": ("Round 18: perturbation para, graph_auto / bm25_prf / sentence bm25+PRF / gold chain + gold readers / question only, BABILong qa3 128k samples 0-49",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 50], "budget_s": 39000, "perturb": "para", "conds": ["graph_auto", "bm25_prf", "sent_bm25prf", "gold", "qonly"]})]),
    "pq3dist": ("Round 18: perturbation distract, graph_auto / bm25_prf / sentence bm25+PRF / gold chain + gold readers / question only, BABILong qa3 128k samples 0-49",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 50], "budget_s": 39000, "perturb": "distract", "conds": ["graph_auto", "bm25_prf", "sent_bm25prf", "gold", "qonly"]})]),
    # Round 17c (2026-12-02): the smoke run showed mf_graph is a straw man (86 stored tokens vs 814) and gold_m1
    # cannot fail; fixed writer (mf_notes2, native-shaped notes) + random writer + gold readers that can fail.
    # No native write pass (stage mfgold), so a 128K sample costs a few short reads.
    "r17csmoke": ("Round 17c smoke: fixed model-free writer + gold variants, BABILong qa3 4k x3",
                  ["--stages", "mfgold", "--mfgold", json.dumps({"config": "4k", "tasks": ["qa3"], "samples": [0, 3], "budget_s": 3000})]),
    "mg3x128": ("Round 17c: model-free writers (idf / random) + graph rule, gold / minus get / minus answer move / with distractors (+/- get), question only, BABILong qa3 128k samples 0-99",
                ["--stages", "mfgold", "--mfgold", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 100], "budget_s": 39000})]),
    "mg2x128": ("Round 17c: model-free writers (idf / random) + graph rule, gold / minus get / minus answer move / with distractors (+/- get), question only, BABILong qa2 128k samples 0-99",
                ["--stages", "mfgold", "--mfgold", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [0, 100], "budget_s": 39000})]),
    # Round 17d (2026-12-02, EXPLORATORY, asked for after Round 17 qa3 pooled): graph_auto rule over every sentence
    # (no writer, no seed) vs sentence bm25+PRF at matched tokens (sg16 vs sb_m16; sgfill vs sb_fill at 800 tokens)
    "r17dsmoke": ("Round 17d smoke: sentence-level graph rule vs sentence bm25+PRF, BABILong qa3 4k x3",
                  ["--stages", "mfgold", "--mfgold", json.dumps({"config": "4k", "tasks": ["qa3"], "samples": [0, 3], "budget_s": 3000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "qonly"]})]),
    "sg3x128": ("Round 17d: sentence-level graph rule (cap 16 / filled to 800 tokens) vs sentence bm25+PRF (matched tokens), BABILong qa3 128k samples 0-99",
                ["--stages", "mfgold", "--mfgold", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 100], "budget_s": 39000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "qonly"]})]),
    "sg2x128": ("Round 17d: sentence-level graph rule (cap 16 / filled to 800 tokens) vs sentence bm25+PRF (matched tokens), BABILong qa2 128k samples 0-99",
                ["--stages", "mfgold", "--mfgold", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [0, 100], "budget_s": 39000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "qonly"]})]),
    # Round 17e (2026-12-06, CONFIRMATORY for Round 17d; contrasts fixed before any result, see DATA.md): held-out
    # questions from RMT-team/babilong-1k-samples 128k (samples 500-599, never used) and lower-cased names on the
    # Round 17d samples (paired with sg3x128 / sg2x128). Code unchanged except the dataset / perturb options.
    "r17esmoke": ("Round 17e smoke: held-out set + lower-cased names, sentence-level graph vs sentence bm25+PRF, BABILong-1k qa3 4k samples 500-502",
                  ["--stages", "mfgold", "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "perturb": "lower", "config": "4k", "tasks": ["qa3"], "samples": [500, 503], "budget_s": 3000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "gold", "qonly"]})]),
    # Round 19 (2026-12-06): review r3 M4 (NB-clean on qa2/qa3 128K), N1 (intact chain in the whole native bank),
    # m5 (gold in skipped tail), M8 (sentence-selector latency). Paired with rc3x128a / rc2x128a (samples 0-49).
    "r19smoke": ("Round 19 smoke: NoteBank R4 / NB-clean R4 / graph_auto / gold + bank chain logging, BABILong qa3 4k x2",
                 ["--stages", "notes", "--notes", json.dumps({"config": "4k", "tasks": ["qa3"], "samples": [0, 2], "R": [4], "budget_s": 3000, "conds": ["nb_R4", "nbclean_R4", "graph_auto", "gold"]})]),
    "nc3x128": ("Round 19: NoteBank R4 / NB-clean R4 / graph_auto / gold chain (bank + intact), BABILong qa3 128k samples 0-49",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 50], "R": [4], "budget_s": 39000, "conds": ["nb_R4", "nbclean_R4", "graph_auto", "gold"]})]),
    "nc2x128": ("Round 19: NoteBank R4 / NB-clean R4 / graph_auto / gold chain (bank + intact), BABILong qa2 128k samples 0-49",
                ["--stages", "notes", "--notes", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [0, 50], "R": [4], "budget_s": 39000, "conds": ["nb_R4", "nbclean_R4", "graph_auto", "gold"]})]),
    "st3x128": ("Round 19: sentence-selector latency (sg16 / sgfill / sb arms), BABILong qa3 128k samples 0-19",
                ["--stages", "mfgold", "--mfgold", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 20], "budget_s": 39000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill"]})]),
    # Round 20 (2026-12-06): the frozen Round 17d sentence rule on the remaining BABILong tasks (qa1, qa4, qa5 128K),
    # same samples as Round 16 (qa1/qa4 0-49) and Round 15 (qa5 0-99), to fill the comparison table
    "r20smoke": ("Round 20 smoke: sentence-level arms on BABILong qa1/qa4/qa5 4k x2",
                ["--stages", "mfgold", "--mfgold", json.dumps({"config": "4k", "tasks": ["qa1", "qa4", "qa5"], "samples": [0, 2], "budget_s": 39000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "qonly"]})]),
    "ss1x128": ("Round 20: sentence-level graph vs sentence bm25+PRF, BABILong qa1 128k samples 0-49",
                ["--stages", "mfgold", "--mfgold", json.dumps({"config": "128k", "tasks": ["qa1"], "samples": [0, 50], "budget_s": 39000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "qonly"]})]),
    "ss4x128": ("Round 20: sentence-level graph vs sentence bm25+PRF, BABILong qa4 128k samples 0-49",
                ["--stages", "mfgold", "--mfgold", json.dumps({"config": "128k", "tasks": ["qa4"], "samples": [0, 50], "budget_s": 39000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "qonly"]})]),
    "ss5x128": ("Round 20: sentence-level graph vs sentence bm25+PRF, BABILong qa5 128k samples 0-99",
                ["--stages", "mfgold", "--mfgold", json.dumps({"config": "128k", "tasks": ["qa5"], "samples": [0, 100], "budget_s": 39000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "qonly"]})]),
    "sh3x128": ("Round 17e: held-out sentence-level graph vs sentence bm25+PRF, BABILong-1k qa3 128k samples 500-599",
                ["--stages", "mfgold", "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa3"], "samples": [500, 600], "budget_s": 39000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "gold", "qonly"]})]),
    "sh2x128": ("Round 17e: held-out sentence-level graph vs sentence bm25+PRF, BABILong-1k qa2 128k samples 500-599",
                ["--stages", "mfgold", "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa2"], "samples": [500, 600], "budget_s": 39000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "gold", "qonly"]})]),
    "sl3x128": ("Round 17e: lower-cased names, sentence-level graph vs sentence bm25+PRF, BABILong qa3 128k samples 0-99",
                ["--stages", "mfgold", "--mfgold", json.dumps({"perturb": "lower", "config": "128k", "tasks": ["qa3"], "samples": [0, 100], "budget_s": 39000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "gold", "qonly"]})]),
    "sl2x128": ("Round 17e: lower-cased names, sentence-level graph vs sentence bm25+PRF, BABILong qa2 128k samples 0-99",
                ["--stages", "mfgold", "--mfgold", json.dumps({"perturb": "lower", "config": "128k", "tasks": ["qa2"], "samples": [0, 100], "budget_s": 39000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "gold", "qonly"]})]),
    "ga3x32": ("Round 7b: graph vs graph_auto (no task word list), BABILong qa3 32k samples 0-49",
               ["--stages", "notes", "--notes", json.dumps({"config": "32k", "tasks": ["qa3"], "samples": [0, 50], "budget_s": 30000, "conds": ["graph", "graph_auto"]})]),
    # Round 21 (2026-12-07, Codex review M4, user: "Run the sweep too"): OPRM chunk-size sweep, teamup OPRM path
    "osmoke": ("Round 21 smoke: OPRM chunk sweep 2K-32K (incl. 8K, checked against oq3x128 sample 0), BABILong qa3 128k sample 0",
               ["--stages", "oprmsweep", "--oprmsweep", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 1], "chunks": [2048, 4096, 8192, 16384, 32768]})]),
    "os1x128": ("Round 21: OPRM chunk sweep 2K/4K/16K/32K (8K from earlier runs), BABILong qa1 128k samples 0-19",
                ["--stages", "oprmsweep", "--oprmsweep", json.dumps({"config": "128k", "tasks": ["qa1"], "samples": [0, 20], "chunks": [2048, 4096, 16384, 32768], "budget_s": 39000})]),
    "os2x128": ("Round 21: OPRM chunk sweep 2K/4K/16K/32K (8K from earlier runs), BABILong qa2 128k samples 0-19",
                ["--stages", "oprmsweep", "--oprmsweep", json.dumps({"config": "128k", "tasks": ["qa2"], "samples": [0, 20], "chunks": [2048, 4096, 16384, 32768], "budget_s": 39000})]),
    "os3x128": ("Round 21: OPRM chunk sweep 2K/4K/8K/16K/32K (8K = path check vs oq3x128; replaces the smoke, which sat 5 h in the queue), BABILong qa3 128k samples 0-19",
                ["--stages", "oprmsweep", "--oprmsweep", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 20], "chunks": [2048, 4096, 8192, 16384, 32768], "budget_s": 39000})]),
    "os4x128": ("Round 21: OPRM chunk sweep 2K/4K/16K/32K (8K from earlier runs), BABILong qa4 128k samples 0-19",
                ["--stages", "oprmsweep", "--oprmsweep", json.dumps({"config": "128k", "tasks": ["qa4"], "samples": [0, 20], "chunks": [2048, 4096, 16384, 32768], "budget_s": 39000})]),
    "osAx128": ("Round 21b (user: combine qa1-qa4 in one notebook, queue too slow for 4 jobs): OPRM chunk sweep 2K/4K/16K/32K, BABILong qa3, qa2, qa1, qa4 (in that order) 128k samples 0-19; per-sample rows logged, so a time cut only loses the tail of qa4",
                ["--stages", "oprmsweep", "--oprmsweep", json.dumps({"config": "128k", "tasks": ["qa3", "qa2", "qa1", "qa4"], "samples": [0, 20], "chunks": [2048, 4096, 16384, 32768], "budget_s": 40500})]),
    "oc3x128": ("Round 21b path check (owed): OPRM 8K via stage_oprmsweep, BABILong qa3 128k samples 0-19; every answer must equal oq3x128",
                ["--stages", "oprmsweep", "--oprmsweep", json.dumps({"config": "128k", "tasks": ["qa3"], "samples": [0, 20], "chunks": [8192], "budget_s": 39000})]),
    "os5x128": ("Round 21: OPRM chunk sweep 2K/4K/16K/32K (8K from earlier runs), BABILong qa5 128k samples 0-19",
                ["--stages", "oprmsweep", "--oprmsweep", json.dumps({"config": "128k", "tasks": ["qa5"], "samples": [0, 20], "chunks": [2048, 4096, 16384, 32768], "budget_s": 39000})]),
    # Round 22 (2026-12-08 21:05, pre-registered in DATA.md; Codex review r4 P1/M4): fresh questions (babilong-1k 128k samples
    # 500-549), OPRM at the chunk size frozen from Round 21 per task, sentence arms frozen since Round 17e. Code unchanged.
    "cf3x2k": ("Round 22: OPRM 2K (frozen from Round 21), BABILong-1k qa3 128k samples 500-549",
               ["--stages", "oprmsweep", "--oprmsweep", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa3"], "samples": [500, 550], "chunks": [2048], "budget_s": 40000})]),
    "cf4x2k": ("Round 22: OPRM 2K (frozen from Round 21), BABILong-1k qa4 128k samples 500-549",
               ["--stages", "oprmsweep", "--oprmsweep", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa4"], "samples": [500, 550], "chunks": [2048], "budget_s": 40000})]),
    "cf5x2k": ("Round 22: OPRM 2K (frozen from Round 21), BABILong-1k qa5 128k samples 500-549",
               ["--stages", "oprmsweep", "--oprmsweep", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa5"], "samples": [500, 550], "chunks": [2048], "budget_s": 40000})]),
    "cf12x8k": ("Round 22: sentence arms on BABILong-1k qa1/qa4/qa5 128k samples 500-549, then OPRM 8K (frozen from Round 21) on qa1 and qa2",
                ["--stages", "mfgold,oprmsweep",
                 "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa1", "qa4", "qa5"], "samples": [500, 550], "budget_s": 6000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "qonly"]}),
                 "--oprmsweep", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa1", "qa2"], "samples": [500, 550], "chunks": [8192], "budget_s": 35000})]),
    # Round 22 amendment (2026-12-08 21:20, before any result; GPU quota left: justtayyab 4 h, muhammadmobeennasir 8 h):
    # cf12x8k withdrawn (never started) and split; qa1/qa2 OPRM 8K sample counts are set by these time budgets.
    "cf1x8k": ("Round 22: sentence arms on BABILong-1k qa1/qa4/qa5 128k samples 500-549, then OPRM 8K (frozen) on qa1, time-capped",
               ["--stages", "mfgold,oprmsweep",
                "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa1", "qa4", "qa5"], "samples": [500, 550], "budget_s": 3000, "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "qonly"]}),
                "--oprmsweep", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa1"], "samples": [500, 550], "chunks": [8192], "budget_s": 3000})]),
    "cf2x8k": ("Round 22: OPRM 8K (frozen) on BABILong-1k qa2 128k samples 500-549, time-capped",
               ["--stages", "oprmsweep", "--oprmsweep", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa2"], "samples": [500, 550], "chunks": [8192], "budget_s": 2200})]),
    # Round 23 (2026-12-09, Codex review r5 top request; plan docs/plans/plan_round23.md): MuSiQue-Ans at 128K.
    # Smoke on permutation positions 200-202 (outside dev 0-19 and test 20-119), so no scored question is seen.
    "mqsmoke": ("Round 23 smoke: MuSiQue-Ans dev padded to 128K, perm positions 200-202, all arms incl. OPRM 2K/8K; then the lower-cased copy (sentence arms, gold, qonly)",
                ["--stages", "mhqa", "--mhqa", json.dumps({"samples": [200, 203], "lower": "both", "lower_conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "gold", "qonly"], "budget_s": 5000})]),
    "mqsmoke2": ("Round 23 smoke 2 (code revised after Codex design review r6): MuSiQue-Ans pinned revision, train-split padding, perm positions 200-202, all arms (sentence, lcs, diag, gold, gold_m1, qonly, OPRM 2K/8K; em/f1/cont10, 24-token answers cut at the first line); then the lower-cased copy",
                 ["--stages", "mhqa", "--mhqa", json.dumps({"samples": [200, 203], "lower": "both", "lower_conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "gold", "gold_m1", "qonly"], "budget_s": 6000})]),
    "mqpilot": ("Round 23 pilot (after smoke 2; decision rule in DATA.md): MuSiQue-Ans perm positions 353-382 (outside dev/test/smoke), sentence arms, gold, gold_m1, qonly; no OPRM",
                ["--stages", "mhqa", "--mhqa", json.dumps({"samples": [353, 383], "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "gold", "gold_m1", "qonly"], "budget_s": 5400})]),
    # Round 23 main runs (pre-registered in DATA.md; pushed by tools/kaggle/round23_runner.sh after the quota reset).
    "mqdev": ("Round 23 dev: OPRM 2K and 8K on MuSiQue-Ans perm positions 0-19 (chooses OPRM's size for P1)",
              ["--stages", "mhqa", "--mhqa", json.dumps({"samples": [0, 20], "conds": ["oprm"], "oprm_chunks": [2048, 8192], "budget_s": 40000})]),
    **{j: (f"Round 23 test: all non-OPRM arms, then the lower-cased copy, MuSiQue-Ans perm positions {a}-{b - 1} (smoke 200-202 skipped)",
           ["--stages", "mhqa", "--mhqa", json.dumps({"samples": [a, b], "skip": [200, 201, 202], "lower": "both",
                                                     "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "lcs", "diag", "gold", "gold_m1", "qonly"],
                                                     "lower_conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "gold", "gold_m1", "qonly"], "budget_s": 19000})])
       for j, a, b in (("mqs1", 20, 131), ("mqs2", 131, 242), ("mqs3", 242, 353))},
    **{j: (f"Round 23 P1: OPRM at the dev-chosen size ({os.environ.get('R23_SIZE', 'unset')}), MuSiQue-Ans perm positions {a}-{b - 1}",
           ["--stages", "mhqa", "--mhqa", json.dumps({"samples": [a, b], "conds": ["oprm"], "oprm_chunks": [int(os.environ.get("R23_SIZE", "0"))], "budget_s": 40000})])
       for j, a, b in (("mqp1a", 20, 70), ("mqp1b", 70, 120))},
    # Round 23 P1 split (2026-12-12, user: use all four Kaggle slots): mqp1a/mqp1b (queued, never started) replaced by four jobs of 25.
    **{j: (f"Round 23 P1: OPRM at the dev-chosen size ({os.environ.get('R23_SIZE', 'unset')}), MuSiQue-Ans perm positions {a}-{b - 1}",
           ["--stages", "mhqa", "--mhqa", json.dumps({"samples": [a, b], "conds": ["oprm"], "oprm_chunks": [int(os.environ.get("R23_SIZE", "0"))], "budget_s": 40000})])
       for j, a, b in (("mqq1", 20, 45), ("mqq2", 45, 70), ("mqq3", 70, 95), ("mqq4", 95, 120))},
    # Round 24 (2026-12-14, user: "Yes, build it"): role-probe feasibility, plan docs/plans/plan_round24.md
    "rprobe": ("Round 24 feasibility: NAME/SUBJ/OBJ/VERB tagging from RWKV-7 token vectors (proto and logreg), MuSiQue dev positions 400-499",
               ["--stages", "roleprobe"]),
    # Round 25 Stage A2 (2026-12-14, user: "Yes, start Stage A"; plan docs/plans/plan_round25.md): OPRM as published
    # on its own setting, LongBench musique (200 questions), split over three slots.
    **{j: (f"Round 25 A2: OPRM as published (L=1K/2K/3K, Error filter) vs plain read vs no-filter OPRM, LongBench musique rows {a}-{b - 1}",
           ["--stages", "lbmus", "--lbmus", json.dumps({"samples": [a, b], "budget_s": 39000})])
       for j, a, b in (("lbm1", 0, 67), ("lbm2", 67, 134), ("lbm3", 134, 200))},
    # Round 25 Stage A3 (2026-12-14, user: "Yes, push A3"): OPRM as published at 128K on new dev positions 500-539,
    # chooses L for Stage B (F1, ties -> 2000); smoke arms sb_fill, gold, qonly under the same prompt. Four slots of 10.
    **{j: (f"Round 25 A3: OPRM as published (L=1K/2K/3K) + sb_fill/gold/qonly at 128K, MuSiQue-Ans dev perm positions {a}-{b - 1}",
           ["--stages", "ofdev", "--ofdev", json.dumps({"samples": [a, b], "budget_s": 39000})])
       for j, a, b in (("ofd1", 500, 510), ("ofd2", 510, 520), ("ofd3", 520, 530), ("ofd4", 530, 540))},
    # Round 25 Stage B smoke (2026-12-16, user: "yes run the test"): all arms on 3 already-used dev questions, never scored.
    "oftsmoke": ("Round 25 Stage B smoke: all arms, MuSiQue-Ans dev perm positions 500-502 (not part of the test)",
                 ["--stages", "oftest", "--oftest", json.dumps({"samples": [500, 503], "any": True, "budget_s": 12000})]),
    # Round 25 Stage B (pre-registered 2026-12-16, tools/stats/r25_manifest.json): 400 test questions, positions 540-939.
    # oft1-4 before the quota reset of 2026-12-19, oft5-6 after it.  Kernels of oft6 (cut to 900-933) and oft7 (934-939)
    # were edited by hand from the frozen build on 2026-12-16 (same code blob, only the sample range): do not rebuild them.
    **{j: (f"Round 25 Stage B (pre-registered): keyword sentences vs OPRM as published, MuSiQue-Ans at 128K, perm positions {a}-{b - 1}",
           ["--stages", "oftest", "--oftest", json.dumps({"samples": [a, b], "budget_s": 39000})])
       for j, a, b in (("oft1", 540, 620), ("oft2", 620, 700), ("oft3", 700, 780), ("oft4", 780, 860), ("oft5", 860, 900), ("oft6", 900, 940))},
    # Round 26 (2026-12-16, user: "yes we can divide questions and ask him to solve one by one"): plan docs/plans/plan_round26.md
    "steps1": ("Round 26 diagnostic: whole question vs sub-questions in turn, MuSiQue-Ans dev perm positions 400-499 at 128K",
               ["--stages", "steps", "--steps", json.dumps({"samples": [400, 500], "budget_s": 7200})]),
    # Round 27 (2026-12-17, user: "yes test it"): plan docs/plans/plan_round27.md
    "para1": ("Round 27: whole paragraphs vs loose sentences at 800 tokens, MuSiQue-Ans dev perm positions 940-1089 at 128K",
              ["--stages", "para", "--para", json.dumps({"samples": [940, 1090], "prf": False, "budget_s": 4500})]),
    # Round 28 (2026-12-19, user: "push what ever you want to on kaggle"): plan docs/plans/plan_round28.md
    "autosmoke": ("Round 28 smoke: the reader splits the question itself, dev perm positions 400-405 (already used, no claim)",
                  ["--stages", "auto", "--auto", json.dumps({"samples": [400, 406]})]),
    "auto1": ("Round 28 (pre-registered): the reader splits the question itself, MuSiQue-Ans dev perm positions 1090-1239 at 128K",
              ["--stages", "auto", "--auto", json.dumps({"samples": [1090, 1240], "budget_s": 30000})]),
    "auto2": ("Round 28 (pre-registered): the reader splits the question itself, MuSiQue-Ans dev perm positions 1240-1389 at 128K",
              ["--stages", "auto", "--auto", json.dumps({"samples": [1240, 1390], "budget_s": 30000})]),
    "fairsmoke": ("Round 29 smoke: oprm / auto_sb / sb_matched / sb_once, dev perm positions 400-402 (already used, no claim)",
                  ["--stages", "fair", "--fair", json.dumps({"samples": [400, 403]})]),
    "fair1": ("Round 29 (pre-registered): split re-read vs OPRM vs matched tokens, MuSiQue-Ans dev perm positions 1390-1439 at 128K",
              ["--stages", "fair", "--fair", json.dumps({"samples": [1390, 1440], "budget_s": 30000})]),
    "fair2": ("Round 29 (pre-registered): split re-read vs OPRM vs matched tokens, MuSiQue-Ans dev perm positions 1440-1489 at 128K",
              ["--stages", "fair", "--fair", json.dumps({"samples": [1440, 1490], "budget_s": 30000})]),
    "fair3": ("Round 29 (pre-registered): split re-read vs OPRM vs matched tokens, MuSiQue-Ans dev perm positions 1490-1539 at 128K",
              ["--stages", "fair", "--fair", json.dumps({"samples": [1490, 1540], "budget_s": 30000})]),
    "fair4": ("Round 29 (pre-registered): split re-read vs OPRM vs matched tokens, MuSiQue-Ans dev perm positions 1540-1589 at 128K",
              ["--stages", "fair", "--fair", json.dumps({"samples": [1540, 1590], "budget_s": 30000})]),
    "fair5": ("Round 29 (pre-registered): split re-read vs OPRM vs matched tokens, MuSiQue-Ans dev perm positions 1590-1639 at 128K",
              ["--stages", "fair", "--fair", json.dumps({"samples": [1590, 1640], "budget_s": 30000})]),
    "fair6": ("Round 29 (pre-registered): split re-read vs OPRM vs matched tokens, MuSiQue-Ans dev perm positions 1640-1689 at 128K",
              ["--stages", "fair", "--fair", json.dumps({"samples": [1640, 1690], "budget_s": 30000})]),
    "fair7": ("Round 29 (pre-registered): split re-read vs OPRM vs matched tokens, MuSiQue-Ans dev perm positions 1690-1739 at 128K",
              ["--stages", "fair", "--fair", json.dumps({"samples": [1690, 1740], "budget_s": 30000})]),
    "fair8": ("Round 29 (pre-registered): split re-read vs OPRM vs matched tokens, MuSiQue-Ans dev perm positions 1740-1789 at 128K",
              ["--stages", "fair", "--fair", json.dumps({"samples": [1740, 1790], "budget_s": 30000})]),
    # Round 31 (2026-12-21): short reads without splitting, and OPRM's clock batched / with stored states (plan_round31.md)
    "shsmoke": ("Round 31 smoke: split vs k short reads (dev perm positions 400-402, already used) + OPRM batch timing (1390, 1393), no claim",
                ["--stages", "short,optime", "--short", json.dumps({"samples": [400, 403]}),
                 "--optime", json.dumps({"sweep": [1390, 1391], "samples": [1393, 1394]})]),
    "sh1": ("Round 31 A (pre-registered): split vs k short reads of the whole question, MuSiQue-Ans dev perm positions 1790-1989 at 128K",
            ["--stages", "short", "--short", json.dumps({"samples": [1790, 1990]})]),
    "sh2": ("Round 31 A (pre-registered): split vs k short reads of the whole question, MuSiQue-Ans dev perm positions 1990-2189 at 128K",
            ["--stages", "short", "--short", json.dumps({"samples": [1990, 2190]})]),
    "optime": ("Round 31 B: seconds for OPRM sequential / batched / stored states and the split re-read, MuSiQue positions 1390-1402, no scores",
               ["--stages", "optime", "--optime", json.dumps({"sweep": [1390, 1392], "sizes": [4, 8, 16], "samples": [1393, 1403]})]),
    # Round 30 (2026-12-20): OPRM as published on BABILong-1k 128k samples 600-649 vs the frozen sentence arms (plan_round30.md)
    "obsmoke": ("Round 30 smoke: sentence arms + OPRM as published, BABILong-1k qa1/qa3 128k samples 0-1 (already used, no claim)",
                ["--stages", "mfgold,oprmbabi", "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa1", "qa3"], "samples": [0, 2], "budget_s": 3000, "conds": ["sg16", "sb_fill", "qonly"]}),
                 "--oprmbabi", json.dumps({"tasks": ["qa1", "qa3"], "samples": [0, 2], "budget_s": 6000})]),
    "ob1": ("Round 30 (pre-registered): sentence arms then OPRM as published (L=1000, Error filter), BABILong-1k qa1 128k samples 600-649",
            ["--stages", "mfgold,oprmbabi", "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa1"], "samples": [600, 650], "budget_s": 6000, "conds": ["sg16", "sb_fill", "qonly"]}),
             "--oprmbabi", json.dumps({"tasks": ["qa1"], "samples": [600, 650], "budget_s": 30000})]),
    "ob2": ("Round 30 (pre-registered): sentence arms then OPRM as published (L=1000, Error filter), BABILong-1k qa2 128k samples 600-649",
            ["--stages", "mfgold,oprmbabi", "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa2"], "samples": [600, 650], "budget_s": 6000, "conds": ["sg16", "sb_fill", "qonly"]}),
             "--oprmbabi", json.dumps({"tasks": ["qa2"], "samples": [600, 650], "budget_s": 30000})]),
    "ob3": ("Round 30 (pre-registered): sentence arms then OPRM as published (L=1000, Error filter), BABILong-1k qa3 128k samples 600-649",
            ["--stages", "mfgold,oprmbabi", "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa3"], "samples": [600, 650], "budget_s": 6000, "conds": ["sg16", "sb_fill", "qonly"]}),
             "--oprmbabi", json.dumps({"tasks": ["qa3"], "samples": [600, 650], "budget_s": 30000})]),
    "ob4": ("Round 30 (pre-registered): sentence arms then OPRM as published (L=1000, Error filter), BABILong-1k qa4 128k samples 600-649",
            ["--stages", "mfgold,oprmbabi", "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa4"], "samples": [600, 650], "budget_s": 6000, "conds": ["sg16", "sb_fill", "qonly"]}),
             "--oprmbabi", json.dumps({"tasks": ["qa4"], "samples": [600, 650], "budget_s": 9000})]),
    "ob4b": ("Round 30 (pre-registered): the 4 qa4 positions ob4 did not reach (time cap), same code, OPRM only",
             ["--stages", "oprmbabi", "--oprmbabi", json.dumps({"tasks": ["qa4"], "samples": [646, 650], "budget_s": 6000})]),
    "ob5a": ("Round 30 (pre-registered): part of ob5, qa5 positions 600-610, split to fit the remaining quota; same code",
             ["--stages", "mfgold,oprmbabi", "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa5"], "samples": [600, 611], "budget_s": 6000, "conds": ["sg16", "sb_fill", "qonly"]}),
              "--oprmbabi", json.dumps({"tasks": ["qa5"], "samples": [600, 611], "budget_s": 2900})]),
    "ob5b": ("Round 30 (pre-registered): part of ob5, qa5 positions 611-617, split to fit the remaining quota; same code",
             ["--stages", "mfgold,oprmbabi", "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa5"], "samples": [611, 618], "budget_s": 6000, "conds": ["sg16", "sb_fill", "qonly"]}),
              "--oprmbabi", json.dumps({"tasks": ["qa5"], "samples": [611, 618], "budget_s": 1900})]),
    "ob5c": ("Round 30 (pre-registered): part of ob5, qa5 positions 618-621, last minutes of the quota; same code",
             ["--stages", "mfgold,oprmbabi", "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa5"], "samples": [618, 622], "budget_s": 6000, "conds": ["sg16", "sb_fill", "qonly"]}),
              "--oprmbabi", json.dumps({"tasks": ["qa5"], "samples": [618, 622], "budget_s": 900})]),
    "vlsmoke": ("Round 32 smoke: one sample per task",
                ["--stages", "vlink", "--vlink", json.dumps({"samples": [20, 21], "budget_s": 1500})]),
    "vl1": ("Round 32 (development, used samples): sentence-vector links, BABILong 128k qa1-qa5 samples 0-9",
            ["--stages", "vlink", "--vlink", json.dumps({"samples": [0, 10], "budget_s": 9000})]),
    "ob5d": ("Round 30 (pre-registered): the rest of ob5, qa5 positions 622-635; same code",
             ["--stages", "mfgold,oprmbabi", "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa5"], "samples": [622, 636], "budget_s": 6000, "conds": ["sg16", "sb_fill", "qonly"]}),
              "--oprmbabi", json.dumps({"tasks": ["qa5"], "samples": [622, 636], "budget_s": 30000})]),
    "ob5e": ("Round 30 (pre-registered): the rest of ob5, qa5 positions 636-649; same code",
             ["--stages", "mfgold,oprmbabi", "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa5"], "samples": [636, 650], "budget_s": 6000, "conds": ["sg16", "sb_fill", "qonly"]}),
              "--oprmbabi", json.dumps({"tasks": ["qa5"], "samples": [636, 650], "budget_s": 30000})]),
    "ob5": ("Round 30 (pre-registered): sentence arms then OPRM as published (L=1000, Error filter), BABILong-1k qa5 128k samples 600-649",
            ["--stages", "mfgold,oprmbabi", "--mfgold", json.dumps({"dataset": "RMT-team/babilong-1k-samples", "config": "128k", "tasks": ["qa5"], "samples": [600, 650], "budget_s": 6000, "conds": ["sg16", "sb_fill", "qonly"]}),
             "--oprmbabi", json.dumps({"tasks": ["qa5"], "samples": [600, 650], "budget_s": 30000})]),
}
OWNER = os.environ.get("OWNER", "justtayyab")
EXTRA = ["big_baseline.py", "big_pager.py", "big_probe.py", "logger.py"]  # the code dataset's files, embedded for the 2nd account
def blob(name):
    f = os.path.join(ROOT, "src", name) if name in EMB else os.path.join(ROOT, "tools/kaggle/ds_mobeen", name)
    b = open(f, "rb").read().replace(bytes([13, 10]), bytes([10]))
    return hashlib.sha256(b).hexdigest()[:16], base64.b64encode(lzma.compress(b)).decode()
for job in sys.argv[1:] or JOBS:
    doc, args = JOBS[job]
    if args and args[0].startswith("@"):        # 2026-11-23: another entry script (e.g. @notes_fla.py)
        cmd = [sys.executable and "PY", "-u", args[0][1:]] + args[1:]
    else:
        cmd = [sys.executable and "PY", "-u", "big_pager_rwkv7.py", "--thresholds", "thresholds_step3e.json"] + args
    src = TMPL.split('"""', 2)
    names = EMB + (EXTRA if OWNER != "justtayyab" else [])
    body = src[2].replace("#EMBED#", "\n".join(f"EMBED[{n!r}] = {blob(n)!r}" for n in names))
    if OWNER != "justtayyab":
        body = body.replace('assert src, "code dataset not mounted"\ncode = os.path.dirname(src[0])',
                            'code = os.path.dirname(src[0]) if src else "/nonexistent"')
    i0 = body.index("cmd = ["); i1 = body.index("\n", i0)
    body = body[:i0] + "cmd = [sys.executable] + " + repr(cmd[1:]) + body[i1:]
    body = body.replace("pager_rwkv7_hybfresh.log", f"pager_rwkv7_r4{job}.log")
    d = os.path.join(ROOT, "tools/kaggle", "k1" if OWNER == "justtayyab" else "k2", f"vssm-pager-r4{job}")
    os.makedirs(d, exist_ok=True)
    code = f"vssm_pager_r4{job}.py"
    open(os.path.join(d, code), "w", newline="\n").write(f'"""vSSM-Pager on RWKV-7 G1j 7.2B, round 4: {doc}."""' + body)
    json.dump({"id": f"{OWNER}/vssm-pager-r4{job}", "title": f"vssm-pager-r4{job}", "code_file": code, "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{OWNER}/vssm-pager-code"] if OWNER == "justtayyab" else [], "competition_sources": [],
               "kernel_sources": [], "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=2)
    print(job, {n: blob(n)[0] for n in EMB})
