"""vSSM-Pager second model, oracle-anchor check (results_rwkv7.md): fla-hub/rwkv7-7.2B-g0 in fp16, split over
both T4s by layer, one process. Code comes from the private dataset vssm-pager-code; outputs (log and
rwkv7_out/smoke.jsonl) stay in /kaggle/working."""
import glob, hashlib, os, shutil, subprocess, sys, time

src = glob.glob("/kaggle/input/**/big_rwkv7.py", recursive=True)
assert src, "code dataset not mounted (or big_rwkv7.py missing)"
code = os.path.dirname(src[0])
for p in sorted(glob.glob(f"{code}/*.py")):
    print(os.path.basename(p), hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:16], flush=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention==0.6.0"], check=True)
subprocess.run(["nvidia-smi", "-L"])
subprocess.run(["df", "-h", "/root", "/kaggle/working", "/tmp"])
subprocess.run(["free", "-g"])
t0 = time.time()
subprocess.run([sys.executable, "-c", "from huggingface_hub import snapshot_download; "
                "snapshot_download('fla-hub/rwkv7-7.2B-g0')"], check=True)
print(f"model download {time.time() - t0:.0f}s", flush=True)

W = "/kaggle/working/rwkv7"
os.makedirs(W, exist_ok=True)
for p in glob.glob(f"{code}/*.py"):
    shutil.copy(p, W)
with open("/kaggle/working/rwkv7_oracle.log", "w") as log:
    proc = subprocess.Popen([sys.executable, "-u", "big_rwkv7.py", "--stages", "oracle"],
                            cwd=W, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = []
    for line in proc.stdout:
        if "Warning" not in line:
            print(line, end="", flush=True)
        log.write(line); log.flush()
        out.append(line)
    rc = proc.wait()
rc = rc or int(not any("failed stages: none" in l for l in out))
print("exit code", rc, flush=True)
sys.exit(rc)
