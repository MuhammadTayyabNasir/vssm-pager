"""vSSM-Pager second-model screen, round 2 (results_screen.md): Mamba-2 models through transformers' torch
path (chunked SSD with initial states; no mamba_ssm needed). Phase A, one model per T4: mamba2-2.7b and
mamba2-1.3b (Pile, 2K context, the same regime as the Gated DeltaNet 1.3B). Phase B: Mamba-Codestral 7B
split over both T4s. Outputs stay in /kaggle/working (screen_out/*.jsonl, screen_*.log)."""
import base64, glob, hashlib, lzma, os, shutil, subprocess, sys, threading, time

src = glob.glob("/kaggle/input/**/big_baseline.py", recursive=True)
assert src, "code dataset not mounted"
code = os.path.dirname(src[0])
W = "/kaggle/working/screen"
os.makedirs(W, exist_ok=True)
for p in sorted(glob.glob(f"{code}/*.py")):
    shutil.copy(p, W)
# screen_models.py and the current big_rwkv7.py travel inside this script (dataset uploads were stalling)
EMBED = {}
#EMBED#
for name, (h, data) in EMBED.items():
    b = lzma.decompress(base64.b64decode(data))
    assert hashlib.sha256(b).hexdigest()[:16] == h, name
    open(f"{W}/{name}", "wb").write(b)
for p in sorted(glob.glob(f"{W}/*.py")):
    print(os.path.basename(p), hashlib.sha256(open(p, "rb").read().replace(bytes([13, 10]), bytes([10]))).hexdigest()[:16], flush=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention==0.6.0"], check=True)
subprocess.run(["nvidia-smi", "-L"])
results = {}


def run(model, tag, gpus, extra=()):
    t0 = time.time()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpus}
    with open(f"/kaggle/working/screen_{tag}.log", "w") as log:
        proc = subprocess.Popen([sys.executable, "-u", "screen_models.py", "--model", model, "--tag", tag,
                                 "--out", "/kaggle/working/screen_out", *extra],
                                cwd=W, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            if "Warning" not in line:
                print(f"[{tag}] {line}", end="", flush=True)
            log.write(line); log.flush()
        rc = proc.wait()
    results[tag] = (rc, round(time.time() - t0))


threads = [threading.Thread(target=run, args=("AntonV/mamba2-2.7b-hf", "mamba2_2.7b", "0")),
           threading.Thread(target=run, args=("AntonV/mamba2-1.3b-hf", "mamba2_1.3b", "1"))]
for t in threads:
    t.start()
for t in threads:
    t.join()
run("mistralai/Mamba-Codestral-7B-v0.1", "codestral_7b", "0,1", ("--split",))
print("results (rc, seconds):", results, flush=True)
sys.exit(int(any(rc for rc, _ in results.values())))
