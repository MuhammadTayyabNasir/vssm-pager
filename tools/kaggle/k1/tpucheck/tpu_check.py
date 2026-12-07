# Minimal Kaggle TPU check: environment, devices, timed matmul, CUDA-kernel availability.
import os, subprocess, sys, time, json
t0 = time.time(); R = {"start": time.strftime("%H:%M:%S")}
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=300).stdout.strip()
    except Exception as e: return f"ERR {e}"
R["python"] = sys.version.split()[0]
R["accel_devs"] = sh("ls /dev | grep -i -E 'accel|vfio' | head")
R["nvidia_smi"] = sh("nvidia-smi -L 2>&1 | head -3")
R["pip"] = sh("pip list 2>/dev/null | grep -i -E '^(jax|jaxlib|libtpu|torch|torch.xla|triton|flax|transformers|tensorflow) ' ")
R["mem"] = sh("free -g | head -2"); R["cpus"] = os.cpu_count()
try:
    import jax, jax.numpy as jnp
    R["jax_devices"] = [str(d) for d in jax.devices()]
    x = jnp.ones((8192, 8192), jnp.bfloat16); f = jax.jit(lambda a: a @ a)
    f(x).block_until_ready(); s = time.time()
    for _ in range(10): y = f(x)
    y.block_until_ready(); dt = (time.time() - s) / 10
    R["jax_matmul_8k_bf16_s"] = round(dt, 4); R["jax_tflops_1core"] = round(2 * 8192**3 / dt / 1e12, 1)
except Exception as e: R["jax_err"] = repr(e)[:400]
try:
    import torch; R["torch"] = torch.__version__; R["torch_cuda"] = torch.cuda.is_available()
    import torch_xla, torch_xla.core.xla_model as xm
    d = xm.xla_device(); a = torch.randn(4096, 4096, device=d, dtype=torch.bfloat16)
    b = (a @ a).sum(); xm.mark_step(); R["torch_xla_ok"] = float(b.cpu()) == float(b.cpu()); R["torch_xla_dev"] = str(d)
except Exception as e: R["torch_xla_err"] = repr(e)[:400]
try:
    import triton; R["triton"] = triton.__version__
except Exception as e: R["triton_err"] = repr(e)[:200]
R["total_s"] = round(time.time() - t0, 1)
print(json.dumps(R, indent=1)); open("/kaggle/working/tpu_check.json", "w").write(json.dumps(R, indent=1))
