"""vSSM-Pager second-model sweep (results_screen.md, round 3): find where long-context RWKV-7 starts to forget
while it still works, then measure the oracle-anchor ceiling there.
Per T4: RWKV-7 G1j 1.5B (GPU 0) and 2.9B (GPU 1). Each runs perplexity to 128K and recall cells with more
needles (8 / 16) and longer contexts (64K-128K). The cells where base recall is partial and the misses are
well-formed numbers then get the oracle check (big_rwkv7 stage `oracle`). Afterwards G1j 7.2B is swept, split
over both T4s. Outputs stay in /kaggle/working (screen_out/, oracle_*/, *.log)."""
import base64, glob, hashlib, json, lzma, os, shutil, subprocess, sys, threading, time

src = glob.glob("/kaggle/input/**/big_baseline.py", recursive=True)
assert src, "code dataset not mounted"
code = os.path.dirname(src[0])
W = "/kaggle/working/screen"
os.makedirs(W, exist_ok=True)
for p in sorted(glob.glob(f"{code}/*.py")):
    shutil.copy(p, W)
# screen_models.py and big_rwkv7.py travel inside this script (dataset uploads were stalling)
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
CELLS = [["multikey", 16384, 8], ["multikey", 16384, 16], ["multikey", 32768, 8], ["multikey", 32768, 16],
         ["passkey", 65536], ["multikey", 65536], ["multikey", 65536, 8], ["passkey", 98304], ["passkey", 131072]]
CELLS_7B = [["multikey", 32768, 8], ["multikey", 32768, 16], ["passkey", 65536], ["multikey", 65536, 8],
            ["passkey", 131072]]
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
    return rc


def pick_oracle_cells(jsonl, k=3):
    """Cells where the base model forgets but still works: partial accuracy, and most misses are numbers
    (wrong or a distractor's) rather than breakdown. Cheapest first."""
    rows = [json.loads(l) for l in open(jsonl)] if os.path.exists(jsonl) else []
    good = []
    for r in rows:
        if r.get("event") != "recall":
            continue
        c = r["counts"]
        miss = 10 - c["ok"]
        if 1 <= c["ok"] <= 8 and c["wrong_number"] + c["distractor"] >= max(1, miss / 2):
            cell = [r["task"], r["length"]] + ([r["needles"]] if r["label"] != r["task"] else [])
            good.append((r["length"], cell))
    return [c for _, c in sorted(good)[:k]]


def model_job(model, tag, gpu):
    run(["screen_models.py", "--model", model, "--tag", tag, "--out", f"{OUT}/screen_out", "--ppl-len", "131072",
         "--cells", json.dumps(CELLS)], f"screen_{tag}", gpu)
    cells = pick_oracle_cells(f"{OUT}/screen_out/screen_{tag}.jsonl")
    print(f"[{tag}] oracle cells: {cells}", flush=True)
    if cells:
        run(["big_rwkv7.py", "--stages", "oracle", "--model", model, "--out", f"{OUT}/oracle_{tag}",
             "--oracle-cells", json.dumps(cells)], f"oracle_{tag}", gpu)


threads = [threading.Thread(target=model_job, args=("fla-hub/RWKV7-G1j-1.5B-20260831", "rwkv7g1j_1.5b", "0")),
           threading.Thread(target=model_job, args=("fla-hub/RWKV7-G1j-2.9B-20260831", "rwkv7g1j_2.9b", "1"))]
for t in threads:
    t.start()
for t in threads:
    t.join()
run(["screen_models.py", "--model", "fla-hub/RWKV7-G1j-7.2B-20260831", "--tag", "rwkv7g1j_7.2b", "--split",
     "--out", f"{OUT}/screen_out", "--ppl-len", "65536", "--cells", json.dumps(CELLS_7B)], "screen_rwkv7g1j_7.2b", "0,1")
print("results (rc, seconds):", results, flush=True)
sys.exit(int(any(rc for rc, _ in results.values())))
