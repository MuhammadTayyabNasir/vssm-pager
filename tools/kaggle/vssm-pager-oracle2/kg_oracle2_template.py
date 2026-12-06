"""vSSM-Pager second model, RWKV-7 G1j oracle check in its forgetting window (results_screen.md, round 4).
The sweep found that G1j stays fluent with flat PG19 perplexity to 128K but loses the needle: passkey 96K /
128K (answers like "the password that allows you to enter the system"), multikey 64K. There the 1.5B
oracle lifted multikey 64K from 0.40 to 0.70 at gamma 0.25. This run: n=20 per cell, finer gammas, a
pre-needle control at the working gamma, and fusion in the lower / upper half of the layers only.
GPU 0: G1j 1.5B, GPU 1: G1j 2.9B. Outputs stay in /kaggle/working (oracle_*/, *.log)."""
import base64, glob, hashlib, json, lzma, os, shutil, subprocess, sys, threading, time

src = glob.glob("/kaggle/input/**/big_baseline.py", recursive=True)
assert src, "code dataset not mounted"
code = os.path.dirname(src[0])
W = "/kaggle/working/screen"
os.makedirs(W, exist_ok=True)
for p in sorted(glob.glob(f"{code}/*.py")):
    shutil.copy(p, W)
# the new / changed scripts travel inside this script (dataset uploads were stalling)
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
OUT = "/kaggle/working"
CELLS = [["multikey", 65536], ["multikey", 65536, 8], ["passkey", 98304], ["passkey", 131072]]
CONDITIONS = [["base", None, 0.0], ["post_g0.1", "post", 0.1], ["post_g0.25", "post", 0.25],
              ["post_g0.4", "post", 0.4], ["pre_g0.25", "pre", 0.25],
              ["post_g0.25_lo", "post", 0.25, "lo"], ["post_g0.25_hi", "post", 0.25, "hi"]]
results = {}


def run(cmd, tag, gpus):
    t0 = time.time()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpus}
    with open(f"{OUT}/{tag}.log", "w") as log:
        proc = subprocess.Popen([sys.executable, "-u", *cmd], cwd=W, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            if "Warning" not in line:
                print(f"[{tag}] {line}", end="", flush=True)
            log.write(line); log.flush()
        rc = proc.wait()
    results[tag] = (rc, round(time.time() - t0))


def job(model, tag, gpu):
    run(["big_rwkv7.py", "--stages", "oracle", "--model", model, "--out", f"{OUT}/oracle_{tag}",
         "--oracle-cells", json.dumps(CELLS), "--oracle-conditions", json.dumps(CONDITIONS), "--per-depth", "4"],
        f"oracle_{tag}", gpu)


threads = [threading.Thread(target=job, args=("fla-hub/RWKV7-G1j-1.5B-20260831", "rwkv7g1j_1.5b", "0")),
           threading.Thread(target=job, args=("fla-hub/RWKV7-G1j-2.9B-20260831", "rwkv7g1j_2.9b", "1"))]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("results (rc, seconds):", results, flush=True)
sys.exit(int(any(rc for rc, _ in results.values())))
