"""vSSM-Pager second-model sweep (results_screen.md, round 3): Mamba-Codestral 7B (Mamba-2, split over both
T4s, transformers' chunked SSD path). Perplexity to 128K and recall with more needles (8 / 16) and longer
contexts (64K-128K); then the oracle-anchor check (big_mamba2.py) on the cells where base recall is partial
and the misses are well-formed numbers. Outputs stay in /kaggle/working (screen_out/, oracle_*/, *.log)."""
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
MODEL, TAG = "mistralai/Mamba-Codestral-7B-v0.1", "codestral_7b"
CELLS = [["multikey", 16384, 8], ["multikey", 16384, 16], ["multikey", 32768, 8], ["multikey", 32768, 16],
         ["passkey", 65536], ["multikey", 65536], ["passkey", 131072]]
results = {}


def run(cmd, tag):
    t0 = time.time()
    with open(f"{OUT}/{tag}.log", "w") as log:
        proc = subprocess.Popen([sys.executable, "-u", *cmd], cwd=W, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            if "Warning" not in line:
                print(f"[{tag}] {line}", end="", flush=True)
            log.write(line); log.flush()
        rc = proc.wait()
    results[tag] = (rc, round(time.time() - t0))
    return rc


def pick_oracle_cells(jsonl, k=2):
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


run(["screen_models.py", "--model", MODEL, "--tag", TAG, "--split", "--out", f"{OUT}/screen_out",
     "--ppl-len", "131072", "--cells", json.dumps(CELLS)], f"screen_{TAG}")
cells = pick_oracle_cells(f"{OUT}/screen_out/screen_{TAG}.jsonl")
print(f"oracle cells: {cells}", flush=True)
if cells:
    run(["big_mamba2.py", "--model", MODEL, "--tag", TAG, "--split", "--out", f"{OUT}/oracle_{TAG}",
         "--cells", json.dumps(cells)], f"oracle_{TAG}")
print("results (rc, seconds):", results, flush=True)
sys.exit(int(any(rc for rc, _ in results.values())))
