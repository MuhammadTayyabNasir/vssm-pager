# GPU check on a second Kaggle account (2026-11-13)

Purpose: test whether a second Kaggle account (owned by a family member) could run the T4 GPU kernels.
Kernel `gpu-check`, machine_shape NvidiaTeslaT4, enable_gpu true. Only read-only CLI calls and this kernel were run on that account.

- v1 (`code/gpu_check_v1.py`): failed at `nvidia-smi` (FileNotFoundError: no such file). Its log was replaced by v2's output on Kaggle and was not saved; the traceback is quoted from the session transcript: `FileNotFoundError: [Errno 2] No such file or directory: 'nvidia-smi'`.
- v2 (`code/gpu_check_v2.py`, raw output in `v2/`): `nvidia-smi present: False`, `torch 2.11.0+cpu cuda available: False devices: 0`, 4 CPUs.

Result: the account gets CPU-only machines; GPU access needs Kaggle identity verification, which failed for that account.
Decision: no experiments are run on that account. Kaggle allows one account per person, and an extra account used to get more GPU quota risks suspending the main account (justtayyab), which holds all experiment kernels.
