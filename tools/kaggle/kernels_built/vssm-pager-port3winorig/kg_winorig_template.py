"""vSSM-Pager port to RWKV-7 G1j 7.2B, step 3d: windowed gate (W 16/64, PG19 q0.97/0.99), passkey 128K on the step-2 prompts. big_pager_rwkv7.py on both T4s; rows logged per prompt; outputs in /kaggle/working."""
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
cmd = [sys.executable, "-u", "big_pager_rwkv7.py", '--stages', 'win_calib,diag', '--thresholds', 'thresholds_step2.json', '--prompts', '[[0.1, 0], [0.1, 1], [0.1, 2], [0.1, 3], [0.3, 0], [0.3, 1], [0.3, 2], [0.3, 3], [0.5, 0], [0.5, 1], [0.5, 2], [0.5, 3], [0.7, 0], [0.7, 1], [0.7, 2], [0.7, 3], [0.9, 0], [0.9, 1], [0.9, 2], [0.9, 3]]', '--diag', '{"length": 131072, "conditions": [["top1_head90", {"topk": 1, "gate": "head"}, 0.9], ["w16_0.97", {"topk": 1, "gate": "win", "W": 16}, "w16:0.97"], ["w16_0.99", {"topk": 1, "gate": "win", "W": 16}, "w16:0.99"], ["w64_0.97", {"topk": 1, "gate": "win", "W": 64}, "w64:0.97"], ["w64_0.99", {"topk": 1, "gate": "win", "W": 64}, "w64:0.99"]], "control": ["w16_0.97", "w16_0.99", "w64_0.97", "w64_0.99"]}', "--out", f"{OUT}/pager_rwkv7_out"]
with open(f"{OUT}/pager_rwkv7_winorig.log", "w") as log:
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
