# Colab restore and rerun (vSSM-Pager, 1.3B Gated DeltaNet)

The local `../big_pager.py` is the source of truth (hash e3de4bfdcbbc9b20). The shared Drive folder
`1phF6CL6zO1HETx9eZ5i6iFgufDoUEpik` (subfolder `code/`) still holds the pre-multi version, so a fresh
runtime rebuilds the current file from that copy plus the patches here.

Hashes are SHA-256 over the file with CRLF normalised to LF, first 16 hex characters.

| step | file | hash after |
|---|---|---|
| Drive copy | big_pager_drive_premulti.py | (pre-multi) |
| 1 | patch_multi.py: task_prompt, stage `multi` | 6d036ded9cef26fc |
| 2 | patch_kc.py: delta readout, max routing, stage `kc` | 89f437e462958f82 |
| 3 | patch_z.py: z (contrastive) routing, stage `kc2`, route-hit diagnostic | be7c4f8796645068 |
| 4 | patch_diag.py: "rank-1 = first anchor" diagnostic | e3de4bfdcbbc9b20 |

`patches.b64` is the four patch files as a base64 xz tarball, for pasting into one Colab cell.
`check_prompts.py` is a tokenizer-only check that `task_prompt` reproduces `recall_sample`; it needs no GPU:

    python check_prompts.py ..

## On a fresh T4 runtime

1. Download the code. File IDs:
   - logger.py: 1RqGN2N07pARp1HiMqopbPjPjAUSN96Yp
   - big_baseline.py: 1w64MmIpEnVfucwd4TJDyG2gR9tYqoOsQ
   - big_probe.py: 1JEahE5tkeluc2D7_ikIO-C4MKGFTsrhN
   - big_pager.py (pre-multi): 1zYmKYvsUulmrbIqFxiI_7fvSCtp8uhq7

   Use `gdown.download(id=..., output="/content/vssm_pager/<name>")` for each.
2. Unpack `patches.b64` to /content/patches. Run patch_multi, patch_kc, patch_z and patch_diag on
   /content/vssm_pager/big_pager.py, checking the hash after each step against the table.
3. Install the kernel: `pip install -q flash-linear-attention==0.6.0`.
4. Start the run:

       cd /content/vssm_pager && nohup python big_pager.py --no-drive --stages selftest,calibrate,gate2_calib,kc,kc2,summary > /content/kc2.log 2>&1 &

   - calibrate and gate2_calib are recomputed; they reproduced exactly on the last account switch.
   - kc is included so the kc2 rows can be paired with mean4_state / mean4_delta for McNemar tests.
   - Expect about 1.5 h each for kc and kc2.
5. Poll the log:

       grep -E '^\[kc2?\].*L=[0-9]+:|Traceback|failed stages' /content/kc2.log

   Metrics are in /content/vssm_pager/vssm_pager_big_out/pager/pager_metrics.jsonl.

`--no-drive` outputs are lost on a runtime reset. Copy the jsonl off the runtime as soon as the run finishes:
download it, or mount Drive and copy it.
