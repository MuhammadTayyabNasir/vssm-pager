import shutil, os
print("nvidia-smi present:", bool(shutil.which("nvidia-smi")), flush=True)
print("KAGGLE accelerator env:", {k: v for k, v in os.environ.items() if "ACCEL" in k or "GPU" in k or "CUDA" in k}, flush=True)
try:
    import torch
    print("torch", torch.__version__, "cuda available:", torch.cuda.is_available(), "devices:", torch.cuda.device_count(), flush=True)
    for d in range(torch.cuda.device_count()):
        print(d, torch.cuda.get_device_name(d), flush=True)
except Exception as e:
    print("torch error:", e, flush=True)
print("cpus:", os.cpu_count(), flush=True)
