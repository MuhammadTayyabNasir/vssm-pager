"""vSSM-Pager port to RWKV-7 G1j 7.2B, step 3e: turn-aware gate. Windowed gate (W64, q0.99) on during the whole prefill, per-head gate (q0.9 / q0.97) on the final question turn; passkey 128K, fresh prompts; needle-free control prefill also fused."""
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
t0 = time.time()
cmd = [sys.executable, "-u", 'big_pager_rwkv7.py', '--stages', 'diag', '--thresholds', 'thresholds_step3e.json', '--prompts', '[[0.1, 4], [0.1, 5], [0.1, 6], [0.1, 7], [0.3, 4], [0.3, 5], [0.3, 6], [0.3, 7], [0.5, 4], [0.5, 5], [0.5, 6], [0.5, 7], [0.7, 4], [0.7, 5], [0.7, 6], [0.7, 7], [0.9, 4], [0.9, 5], [0.9, 6], [0.9, 7]]', '--diag', '{"length": 131072, "prefill_fuse": {"opt": {"topk": 1, "gate": "win", "W": 64}, "q": "w64:0.99", "gamma": 0.6}, "conditions": [["hyb_head90", {"topk": 1, "gate": "head"}, 0.9], ["hyb_head97", {"topk": 1, "gate": "head"}, 0.97], ["hyb_w64_0.99", {"topk": 1, "gate": "win", "W": 64}, "w64:0.99"]], "control": ["hyb_head90", "hyb_head97"]}']
with open(f"{OUT}/pager_rwkv7_hybfresh.log", "w") as log:
    proc = subprocess.Popen(cmd, cwd=W, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = []
    for line in proc.stdout:
        if "Warning" not in line:
            print(line, end="", flush=True)
        log.write(line); log.flush()
        out.append(line)
    rc = proc.wait()
rc = rc or int(not any("failed stages: none" in l for l in out))
print("exit code", rc, f"{time.time() - t0:.0f}s", flush=True)
sys.exit(rc)
