"""vSSM-Pager port to RWKV-7 G1j 7.2B, step 2 (plan_rwkv7_port.md): big_pager_rwkv7.py --stages gate_calib,recall --all-layers,
split over both T4s. gate_calib: margin-gate thresholds for all 32 layers on needle-free PG19 at 64K. recall: passkey
128K, the 20 confirmation prompts, base vs oracle vs the real pager (ungated, gated at PG19 q0.9 / q0.97 / q0.99, paged
layers {0-7, 16-31} or all 32) and a needle-free control; one prefill per prompt (plus the control), rows
logged per prompt. Outputs stay in /kaggle/working (pager_rwkv7_out/, *.log)."""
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
cmd = [sys.executable, "-u", "big_pager_rwkv7.py", "--stages", "gate_calib,recall", "--all-layers", "--out", f"{OUT}/pager_rwkv7_out"]
with open(f"{OUT}/pager_rwkv7_step2.log", "w") as log:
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
