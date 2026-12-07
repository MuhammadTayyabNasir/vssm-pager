"""vSSM-Pager second model, RWKV-7 G1j 7.2B oracle check in its forgetting window (results_screen.md, round 4).
The sweep found that G1j 7.2B recalls passkey 64K perfectly but at 128K answers fluently with a faded or
wrong key (1/10, PG19 perplexity still sane), and misses 3/10 on 16-needle multikey 32K. This run measures
the oracle-anchor ceiling there, split over both T4s. Outputs stay in /kaggle/working (oracle_*/, *.log)."""
import base64, glob, hashlib, json, lzma, os, shutil, subprocess, sys, time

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
CELLS = [["multikey", 32768, 16], ["passkey", 131072], ["passkey", 98304]]
CONDITIONS = [["base", None, 0.0], ["post_g0.1", "post", 0.1], ["post_g0.25", "post", 0.25],
              ["post_g0.4", "post", 0.4], ["pre_g0.25", "pre", 0.25], ["post_g0.25_hi", "post", 0.25, "hi"]]
t0 = time.time()
cmd = [sys.executable, "-u", "big_rwkv7.py", "--stages", "oracle", "--model", "fla-hub/RWKV7-G1j-7.2B-20260831",
       "--out", f"{OUT}/oracle_rwkv7g1j_7.2b", "--oracle-cells", json.dumps(CELLS),
       "--oracle-conditions", json.dumps(CONDITIONS), "--per-depth", "2"]
with open(f"{OUT}/oracle_rwkv7g1j_7.2b.log", "w") as log:
    proc = subprocess.Popen(cmd, cwd=W, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        if "Warning" not in line:
            print(line, end="", flush=True)
        log.write(line); log.flush()
    rc = proc.wait()
print("exit code", rc, f"{time.time() - t0:.0f}s", flush=True)
sys.exit(rc)
