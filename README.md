# Remember the Words, Not the State

**Re-reading Selected Sentences Gives Frozen Recurrent LMs Long-Context Multi-Hop Recall**

Muhammad Tayyab, Information Technology University (ITU), Lahore, Pakistan

Paper draft: [`paper/main.pdf`](paper/main.pdf) (LaTeX source [`paper/main.tex`](paper/main.tex))

---

## In one paragraph

A recurrent language model such as RWKV-7 squeezes its whole input into a fixed-size state. On 128K-token inputs it almost never answers questions about facts it read early: 0.00–0.05 on BABILong qa1–qa5. We test a training-free fix for a **frozen** RWKV-7 G1j 7.2B: keep the *text* of short spans, pick a few when the question arrives, and re-read them **from an empty state** in book order. Re-reading 50–90 well-chosen tokens beats reading the whole book, NoteBank-style notes replayed into the end state, and OPRM chunked prefill. We then ask which part does the work, using controls fixed before each run. Three parts matter: the clean re-read, storing **sentences** instead of the model's own notes, and, on the two-hop and three-hop tasks only, linking sentences by shared names.

## Main results

RWKV-7 G1j 7.2B, BABILong at 128K tokens. All numbers are accuracy.

| task | base (whole book) | NoteBank R4 | OPRM 8K | name links over notes (graph_auto) | **name links over sentences (sg16)** | sentence BM25+PRF, same tokens (sb_m16) |
|---|---|---|---|---|---|---|
| qa1, one fact (n=50) | 0.04 | 0.24 | 0.46 | 0.30 | 0.80 | **0.94** |
| qa2, two facts (n=100) | 0.05 | 0.04 | 0.05 | 0.18 | **0.50** | 0.19 |
| qa3, three facts (n=100) | 0.02 | 0.02 | 0.14 | 0.27 | **0.47** | 0.14 |
| qa4, two arguments (n=50) | 0.00 | 0.02 | 0.24 | 0.36 | **0.66** | 0.64 |
| qa5, three arguments (n=100) | 0.04 | 0.11 | 0.30 | 0.53 | **0.88** | 0.82 |
| tokens read per question | ~125K | ≤1K | ~125K | ≤1K | 50–90 | 50–90 |

- **Sentences beat every earlier method on all five tasks.** On qa1, qa4 and qa5, sg16 beats NoteBank, NoteBank with a state reset, graph_auto and OPRM 8K on the same questions (all p < 0.01). Example: on qa5, +59 wins / −1 loss against OPRM.
- **Name links only help when a hop is needed.** On qa2 and qa3 they beat keyword search at equal tokens. A test fixed in advance confirmed this on 100 held-out questions per task: qa3 0.41 vs 0.09 (+36/−4), qa2 0.57 vs 0.19 (+48/−10), both p < 10⁻⁶. On qa1, qa4 and qa5 the same pre-registered test fails, and keyword search ties or wins.
- **The model's own note writer is the bottleneck.** Its whole note bank keeps the complete fact chain for only 16% (qa3) and 22% (qa2) of questions. Selection loses only 8 more points.
- **Where the clean re-read helps:** the same notes read from an empty state instead of the end state go 0.11 → 0.40 (qa5), 0.02 → 0.22 (qa4) and 0.00 → 0.16 (qa3), but not on qa2 (0.04 → 0.06).
- **Main limitation:** the name-link rule needs capitalised names. With lower-cased names it falls to 0.11 / 0.05, while 800-token sentence BM25 is unchanged.
- **Cost:** picking sentences takes 0.32 s per question. OPRM reads about 125K tokens per question (135 s on a T4).

All significance tests are exact McNemar tests on paired questions. The paper reports every negative result, and Appendix A lists every experiment.

## Repository layout

```
vssm-pager/
├── README.md, LICENSE
├── DATA.md                 index of every run: what it tested, contrasts fixed in advance, code hash, raw folder, result
├── paper/                  paper source (main.tex), bibliography, built PDF
├── src/                    experiment code (unchanged since each run; file hashes match DATA.md)
├── tools/
│   ├── kaggle/             job builder, watcher, account kernels (k1/, k2/), kernels as built for past rounds
│   ├── stats/              statistics per round (exact McNemar, Wald CIs, Holm)
│   ├── code_history/       exact copy of the experiment script as each round ran it
│   └── analysis/, patches/ small one-off checks from the early rounds
├── results/
│   ├── raw/                raw outputs of every run, one folder per phase or round
│   ├── summaries/          results notebooks, one per phase
│   └── queue_logs/         Kaggle queue and watcher logs, one per round
├── docs/
│   ├── review/             simulated reviews, novelty checks, issue tracker
│   ├── plans/, reports/    plans and plain-language reports
│   ├── presentation/       meeting presentation and explainer page
│   ├── references.md       related work collected during the project
│   └── handoff.md          working notes: what is running and how to resume
└── archive/                pilot code on small models (Oct 2026) and a mirror of the first Kaggle account
```

| path | what it is |
|---|---|
| [`src/big_pager_rwkv7.py`](src/big_pager_rwkv7.py) | **Main experiment script.** All BABILong, RULER, MemoryAgentBench, cost and OPRM stages, run with `--stages` (see below) |
| [`src/big_rwkv7.py`](src/big_rwkv7.py), [`src/notes_fla.py`](src/notes_fla.py) | RWKV-7 loading and recurrent-state helpers (flash-linear-attention); NoteBank-style note writer |
| [`src/big_pager.py`](src/big_pager.py), [`src/big_baseline.py`](src/big_baseline.py), [`src/big_probe.py`](src/big_probe.py) | The earlier state pager and its baselines (Gated DeltaNet 1.3B); also imported by the main script |
| [`src/screen_models.py`](src/screen_models.py), [`src/big_mamba2.py`](src/big_mamba2.py) | Second-model screen (RWKV-7, Mamba-2, Mamba-Codestral) |
| [`tools/kaggle/make_jobs.py`](tools/kaggle/make_jobs.py) | Defines every Kaggle job (name → stage and settings) and builds a self-contained kernel with the code from `src/` embedded and hash-checked |
| [`tools/kaggle/watch_jobs.sh`](tools/kaggle/watch_jobs.sh) | Watcher: pushes queued jobs to free GPU slots, holds jobs behind a smoke test, downloads finished runs |
| [`results/raw/`](results/raw/) | Per-question JSONL rows (answers, selections, token counts, chain coverage) and full logs. Rounds 8–21 are in `round08_21/<job>/` |
| [`results/summaries/rwkv7_main.md`](results/summaries/rwkv7_main.md) | Results notebook for the RWKV-7 text-memory work, round by round |
| [`docs/review/`](docs/review/) | Reviewer 2 rounds 1–3, novelty checks, and the issue tracker with how each point was answered |
| [`docs/reports/report_simple_2026_12_06.md`](docs/reports/report_simple_2026_12_06.md) | Plain-language summary of what worked and what failed |

**Raw-data folders** (`results/raw/`): `pilot_2026_10_18` and `colab_drive_logs` (pilot and Gated DeltaNet runs on Colab), `gdn_*` (Gated DeltaNet 1.3B state pager on Kaggle), `rwkv7_first_look`, `model_screen`, `rwkv7_port_steps` (state pager on RWKV-7), `round04`–`round07`, and `round08_21` (all text-memory rounds from Round 8 on). [`DATA.md`](DATA.md) maps each run to its folder.

**Naming.** Folders and files use lowercase `snake_case`. Rounds are zero-padded (`round04`). Kaggle job names keep their original short form (for example `sh3x128` = sentence held-out, qa3, 128K), because they are the kernel names on Kaggle and appear in every log.

## Methods (names used in code and logs)

| name | what it does |
|---|---|
| `base` | The model reads the whole book and answers from its end state |
| `nb_R4` | NoteBank (our port): the model writes ≤64-token notes while reading; the 4 notes routed by its own key/query features are replayed onto the end state |
| `nbclean_R4` | The same 4 notes, read from an empty state |
| `graph_auto` | Name-link rule over the model's notes: notes that mention the question's object, plus the latest notes of every capitalised name in them (≤16 notes), re-read from an empty state |
| `bm25_prf` | BM25 with pseudo-relevance feedback over the same notes |
| `sg16` / `sgfill` | Name-link rule over **all sentences** of the book: 16 sentences / filled up to 800 tokens |
| `sb_m16` / `sb_fill` | Sentence BM25+PRF at sg16's token count / at 800 tokens |
| `oprm8k` | OPRM (Ben-Kish et al. 2025): each 8K chunk read alone from an empty state; the lowest-entropy answer is kept |
| `gold`, `qonly` | Reader given only the gold fact chain / only the question (upper and lower references) |

## Reproducing

**Hardware.** Every reported run used one NVIDIA T4 (16 GB) on Kaggle. A 128K-token book takes about 2 minutes to read with RWKV-7 7.2B in fp16.

**Software.** PyTorch, `transformers`, `datasets` and `flash-linear-attention==0.6.0` (installed by each kernel). The model is [`fla-hub/RWKV7-G1j-7.2B-20260831`](https://huggingface.co/fla-hub/RWKV7-G1j-7.2B-20260831). The data is [`RMT-team/babilong`](https://huggingface.co/datasets/RMT-team/babilong) and, for the held-out test, `RMT-team/babilong-1k-samples`.

**Run one stage directly** (on a GPU machine with the packages above):

```bash
# sentence-level selection on qa3 at 128K (name links vs BM25+PRF, gold and question-only readers)
python src/big_pager_rwkv7.py --stages mfgold --mfgold '{"config": "128k", "tasks": ["qa3"], "samples": [0, 100], "conds": ["sg16", "sgfill", "sb_m16", "sb_fill", "gold", "qonly"]}'

# note-based arms: base, NoteBank, NoteBank from an empty state, name links over notes, BM25+PRF over notes
python src/big_pager_rwkv7.py --stages notes --notes '{"config": "128k", "tasks": ["qa2"], "samples": [0, 50], "conds": ["base", "nb_R4", "nbclean_R4", "graph_auto", "bm25_prf"]}'

# OPRM 8K baseline
python src/big_pager_rwkv7.py --stages teamup --teamup '{"config": "128k", "tasks": ["qa3"], "samples": [0, 25], "max_new": 5, "fuse": [], "rewind": false}'
```

Each run writes `pager_rwkv7_out/pager_rwkv7.jsonl` (one row per question) and prints accuracies and paired tests.

**Run a job exactly as in the paper (Kaggle).** Each job in `tools/kaggle/make_jobs.py` is named after its round in [`DATA.md`](DATA.md) (for example `sh3x128` is the held-out qa3 test):

```bash
OWNER=<your-kaggle-username> python tools/kaggle/make_jobs.py sh3x128
kaggle kernels push -p tools/kaggle/k1/vssm-pager-r4sh3x128   # k2/ for any other owner
```

**Recompute the statistics** from the raw outputs in this repository (CPU only):

```bash
python tools/stats/stats_r17e.py     # held-out confirmation and lower-cased names (Round 17e)
python tools/stats/stats_r1920.py    # NoteBank reset, chain coverage, qa1/qa4/qa5 (Rounds 19-20)
python tools/stats/stats_r21.py      # OPRM chunk-size sweep (Round 21)
```

## How the experiments were run

- **Every run is logged.** [`DATA.md`](DATA.md) has one row per run with its date, code hash, raw-output folder and outcome, including failed and negative runs.
- **Tests fixed before results.** From Round 16 on, each round's primary contrast was written into `DATA.md` before any result existed. Rounds up to 15 are marked exploratory in the paper.
- **Held-out confirmation.** The sentence-level design was found after seeing the controls, so it was confirmed on questions never used before (BABILong-1k, samples 500–599).
- **Exact code.** Each Kaggle kernel embeds the scripts it ran, hash-checked. `tools/code_history/` keeps a copy per round.
- **Count.** 110 individual tests so far: 53 on the earlier state-pager direction, 57 on the text-memory direction.

## Status

The paper is a draft. Still open:
- **Real text (Round 23, MuSiQue at 128K).** The name-link rule does not carry over: keyword search over sentences beats it (0.10 vs 0.02 exact match, n=330). The name-link claims are limited to BABILong-style text.
- **OPRM as published (Round 25).** Earlier OPRM runs here lack its error filter. A re-implementation from the authors' code reproduces its gain on LongBench MuSiQue. A 400-question comparison with keyword-selected sentences at 128K is being prepared.

## Citation

```bibtex
@misc{tayyab2026rememberwords,
  title  = {Remember the Words, Not the State: Re-reading Selected Sentences Gives Frozen Recurrent LMs Long-Context Multi-Hop Recall},
  author = {Tayyab, Muhammad},
  year   = {2026},
  note   = {Draft. Information Technology University (ITU), Lahore},
  url    = {https://github.com/MuhammadTayyabNasir/vssm-pager}
}
```

## License

Code is released under the [MIT License](LICENSE). The BABILong data and the RWKV-7 model weights keep their own licenses.
