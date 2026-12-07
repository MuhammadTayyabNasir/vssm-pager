import subprocess, sys
subprocess.run(["nvidia-smi", "-L"])
import torch
print("cuda available:", torch.cuda.is_available(), "devices:", torch.cuda.device_count(), flush=True)
for d in range(torch.cuda.device_count()):
    print(d, torch.cuda.get_device_name(d), round(torch.cuda.get_device_properties(d).total_memory / 2**30, 1), "GB", flush=True)
x = torch.randn(4096, 4096, device="cuda"); print("matmul ok:", float((x @ x).sum()) != 0.0, flush=True)
