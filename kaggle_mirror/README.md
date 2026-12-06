# Kaggle account mirror (justtayyab), 2026-11-13

A full local copy of everything on the Kaggle account, made with `tools/kaggle/mirror_account.sh` (re-run it to refresh).

| folder | what |
|---|---|
| `kernels/<name>/source/` | the kernel script as last pushed, plus `kernel-metadata.json` (`kaggle kernels pull -m`) |
| `kernels/<name>/output/` | every output file of the kernel's latest version, unfiltered (`kaggle kernels output`) |
| `kernels/<name>/status.txt` | final status of the latest version |
| `datasets/vssm-pager-code/` | the private code dataset: big_baseline.py, big_probe.py, big_pager.py, big_rwkv7.py, logger.py, a copy of the 1.3B routing/budget metrics (`pager_metrics.jsonl`, 88 events: kc, kc2, kc3, kc4, budget) and the dataset metadata |
| `kernels_list.txt`, `datasets_list.txt` | what was on the account |

Contents: 29 kernels (28 vssm-pager kernels + `notebook52ea32dca1`, an empty starter notebook that was never run and has no output), 1 dataset, 24 MB.

Check against the existing raw-data folders (`kaggle_out*`, indexed in `DATA.md`): all 349 mirrored output files are byte-identical (after CRLF normalisation) to files already kept there, so no run output was missing locally. New in this mirror: the kernel sources as pushed, and the code dataset.

Limit: the Kaggle CLI serves only the latest version of each kernel's output. Kernels that were re-pushed for several stages (e.g. `vssm-pager-kc2` for kc2, kc3, kc4, budget and confirm/throughput) had their earlier versions' outputs downloaded when each version finished; those are in `kaggle_out/`, `kaggle_out_kc3/`, `kaggle_out_kc4/`, `kaggle_out_budget/` and `kaggle_out_tp/`.
