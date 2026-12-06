# vSSM-Pager

Tiered paging of recurrent-state snapshots for long-context recall in Gated DeltaNet.

During inference, vSSM-Pager saves copies of the Gated DeltaNet state ("anchors") at points chosen by a trigger. It stores them in a GPU FP16 / CPU INT8-INT4 / disk hierarchy. At query time it adds the RMS-matched readouts of the top-k anchors to the live output. The backbone stays frozen; only one scalar fusion gate per layer is fitted.

The paper is in [`paper/main.pdf`](paper/main.pdf); the numbers are in [`paper_results_summary.md`](paper_results_summary.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/vssm_pager_core.py` | Gated DeltaNet model, pager, three execution paths (exact, per-block, batched with an affine prefix scan), calibration, diagnostics |
| `src/triggers.py` | Fixed, L2 drift, surprise, forget-gate (with retention lemma) and hybrid snapshot triggers |
| `src/memory_manager.py` | Tiered store: hot GPU FP16, warm CPU INT8/INT4 (group absmax), cold disk with prefetch |
| `src/benchmark.py` | MQAR, multi-key passkey and WikiText-2 benchmarks, throughput profiler, summaries |
| `src/run_experiment.py` | Staged, resumable experiment runner |
| `src/logger.py` | JSONL logging and run keys |
| `data/results.json` | Measured results behind every table and figure |
| `scripts/make_figures.py` | Rebuilds `paper/figures`, `paper/tables` and `paper/results_macros.tex` from `data/results.json` |
| `paper/` | IEEE conference paper (LaTeX source, bibliography, figures, tables) |
| `docs/` | Instructor overview with a citations table, defense guide, Excel-ready CSV sheets |

## Reproduce

Training and evaluation were run on a free Colab T4.

```bash
pip install -r requirements.txt
cd src
python run_experiment.py --stages selftest --no-drive
python run_experiment.py --read-block 128 --no-drive
python run_experiment.py --read-block 128 --model-variant decay --no-drive
```

- Stages: `selftest, train_mqar, gates, mqar_grid, passkey, diagnose, tier_stress, wikitext, profile, plot`.
- `--quick` runs a small smoke test.
- On Colab, omit `--no-drive` to log to `MyDrive/vssm_pager`.

Rebuild figures, tables and the paper locally (needs only matplotlib and a TeX installation):

```bash
python scripts/make_figures.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Headline results

All results come from small self-trained models with a single seed.

| | Vanilla GDN | vSSM-Pager (L2 drift) |
|---|---|---|
| Passkey recall, 16K gap | 47.7% | 75.0% |
| MQAR recall, 2× training length | 63.5% | 77.4% |
| Memory | 0.03 MB (state) | 0.42 MB (vs 16.12 MB analytical KV cache, 38×) |
| Throughput, T = 8192 | 375K tok/s | 169K tok/s (batched path) |

## Limitations

- The models are tiny (2 layers, 128 dimensions).
- Each result is a single seed.
- No attention model was trained; the KV-cache size is analytical.
- DART was not reimplemented.
- Paging does not help at 32× the training length.

Section VII of the paper discusses these in full.
