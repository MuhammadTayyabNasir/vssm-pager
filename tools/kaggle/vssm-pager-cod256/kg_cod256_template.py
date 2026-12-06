"""vSSM-Pager: Mamba-Codestral 7B at 256K (results_screen.md, round 4). Codestral scored 10/10 on every cell up to
passkey 128K, so the limit was never reached. Here passkey at 256K: each prompt is prefilled once through the
native cache, cut at the needle, and the question is answered under every condition, giving the base model and
the oracle-anchor rescue (the exact post-needle state fused into the readout; pre-needle control) in one pass.
Split over both T4s. Outputs stay in /kaggle/working (oracle_codestral_7b/, *.log)."""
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

subprocess.run(["nvidia-smi", "-L"])
OUT = "/kaggle/working"
CELLS = [["passkey", 262144]]
CONDITIONS = [["base", None, 0.0], ["post_g0.1", "post", 0.1], ["post_g0.25", "post", 0.25],
              ["post_g0.5", "post", 0.5], ["pre_g0.25", "pre", 0.25]]
t0 = time.time()
cmd = [sys.executable, "-u", "big_mamba2.py", "--model", "mistralai/Mamba-Codestral-7B-v0.1", "--tag", "codestral_7b_256k",
       "--split", "--out", f"{OUT}/oracle_codestral_7b", "--cells", json.dumps(CELLS),
       "--conditions", json.dumps(CONDITIONS), "--per-depth", "2"]
with open(f"{OUT}/oracle_codestral_7b_256k.log", "w") as log:
    proc = subprocess.Popen(cmd, cwd=W, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        if "Warning" not in line:
            print(line, end="", flush=True)
        log.write(line); log.flush()
    rc = proc.wait()
print("exit code", rc, f"{time.time() - t0:.0f}s", flush=True)
sys.exit(rc)
