"""vSSM-Pager port to RWKV-7 G1j 7.2B, step 3c: fresh-seed passkey 128K confirmation of the step-2b fix (top-1 routing + per-head gate), seeds i=4,5. big_pager_rwkv7.py on both T4s; rows logged per prompt; outputs in /kaggle/working."""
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
cmd = [sys.executable, "-u", "big_pager_rwkv7.py", '--stages', 'diag', '--thresholds', 'thresholds_step2.json', '--prompts', '[[0.1, 4], [0.1, 5], [0.3, 4], [0.3, 5], [0.5, 4], [0.5, 5], [0.7, 4], [0.7, 5], [0.9, 4], [0.9, 5]]', '--diag', '{"conditions": [["ref_gate90", {"gate": "tokenhead"}, 0.9], ["top1_head90", {"topk": 1, "gate": "head"}, 0.9], ["top1_head97", {"topk": 1, "gate": "head"}, 0.97]], "control": ["top1_head90", "top1_head97"], "length": 131072}', "--out", f"{OUT}/pager_rwkv7_out"]
with open(f"{OUT}/pager_rwkv7_fresha.log", "w") as log:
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
