"""vSSM-Pager second model, RWKV-7 G1j 7.2B layer probe at passkey 128K (results_screen.md, round 5).
Which layers carry the oracle rescue (base 0.20 -> 0.75 at gamma 0.6 with anchors in all 32 layers)? Only the
11 prompts that the all-layer anchor rescued in the confirmation run (base wrong, post_g0.6 right) are re-run.
Each is prefilled once; the question is answered with the post-needle anchor (gamma 0.6) fused in each quarter
of the layers alone (sufficiency) and in all layers but one quarter (necessity). Split over both T4s.
Outputs stay in /kaggle/working (oracle_*/, *.log)."""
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
CELLS = [["passkey", 131072]]
PROMPTS = [[0.1, 1], [0.1, 2], [0.3, 0], [0.3, 1], [0.3, 2], [0.3, 3], [0.5, 1], [0.5, 2], [0.7, 0], [0.7, 2], [0.9, 0]]
Q = [list(range(8 * k, 8 * k + 8)) for k in range(4)]
CONDITIONS = ([["base", None, 0.0], ["all_g0.6", "post", 0.6]]
              + [[f"only_q{k}", "post", 0.6, Q[k]] for k in range(4)]
              + [[f"drop_q{k}", "post", 0.6, [l for j in range(4) if j != k for l in Q[j]]] for k in range(4)])
t0 = time.time()
cmd = [sys.executable, "-u", "big_rwkv7.py", "--stages", "oracle", "--model", "fla-hub/RWKV7-G1j-7.2B-20260831",
       "--out", f"{OUT}/oracle_rwkv7g1j_7.2b_layers", "--oracle-cells", json.dumps(CELLS),
       "--oracle-conditions", json.dumps(CONDITIONS), "--per-depth", "4", "--oracle-prompts", json.dumps(PROMPTS)]
with open(f"{OUT}/oracle_rwkv7g1j_7.2b_layers.log", "w") as log:
    proc = subprocess.Popen(cmd, cwd=W, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        if "Warning" not in line:
            print(line, end="", flush=True)
        log.write(line); log.flush()
    rc = proc.wait()
print("exit code", rc, f"{time.time() - t0:.0f}s", flush=True)
sys.exit(rc)
