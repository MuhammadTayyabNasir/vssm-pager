"""vSSM-Pager on Kaggle (2x T4). Each GPU runs its own steps first (a --quick smoke; on GPU 0 also the
throughput timing, alone, since timings need an otherwise idle GPU), then starts `SLOTS` worker processes
that pull jobs from one shared queue (heaviest first), so a GPU that finishes early takes over the remaining
work. Every job is a separate process with its own copy of the model, code and metrics log under
/kaggle/working (kept as the notebook's output). Code comes from the private dataset vssm-pager-code."""
import glob, hashlib, os, queue, shutil, subprocess, sys, threading

C = "--stages confirm"
PRE = {  # GPU: jobs run one after another before the GPU joins the queue
    "0": [("smoke0", "--quick --stages calibrate,gate2_calib,throughput"),
          ("throughput", "--stages selftest,calibrate,gate2_calib,throughput,summary")],
    "1": [("smoke1", "--quick --stages calibrate,gate2_calib,confirm")],
}
SLOTS = {"0": 2, "1": 3}   # concurrent processes per GPU on the queue (at most 5 in all: host RAM / GPU memory)
JOBS = queue.Queue()
for j in [("confirm_pk32k", f"{C} --cells passkey:32768 --no-ppl"),
          ("confirm_pk16k", f"{C} --cells passkey:16384 --no-ppl"),
          ("confirm_mk16k", f"{C} --cells multikey:16384 --no-ppl"),
          ("confirm_vt16k", f"{C} --cells vartrack:16384 --no-ppl"),
          ("confirm_ppl", f"{C} --cells none"),
          ("confirm_pk8k", f"{C} --cells passkey:8192 --no-ppl"),
          ("confirm_mk8k", f"{C} --cells multikey:8192 --no-ppl"),
          ("confirm_vt8k", f"{C} --cells vartrack:8192 --no-ppl")]:
    JOBS.put(j)

src = glob.glob("/kaggle/input/**/big_pager.py", recursive=True)
assert src, "code dataset not mounted"
code = os.path.dirname(src[0])
for p in sorted(glob.glob(f"{code}/*.py")):
    print(os.path.basename(p), hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:16], flush=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention==0.6.0"], check=True)
subprocess.run(["nvidia-smi", "-L"])
subprocess.run([sys.executable, "-c", "import torch, transformers, fla; print(torch.__version__, transformers.__version__, "
                "fla.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0))"], check=True)
# fetch the model once, so the jobs do not download into the same cache at the same time
subprocess.run([sys.executable, "-c", "from huggingface_hub import snapshot_download; "
                "snapshot_download('linear-moe-hub/Gated-Deltanet-1.3B')"], check=True)
rcs = {}


def job(gpu, name, args):
    W = f"/kaggle/working/{name}"
    os.makedirs(f"{W}/vssm_pager_big_out/pager", exist_ok=True)
    for p in glob.glob(f"{code}/*.py"):
        shutil.copy(p, W)
    if os.path.exists(f"{code}/pager_metrics.jsonl"):                      # earlier results: finished runs skip
        shutil.copy(f"{code}/pager_metrics.jsonl", f"{W}/vssm_pager_big_out/pager/")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    if name != "throughput":
        env["OMP_NUM_THREADS"] = "1"           # leave the CPU cores to the timed job
    print(f"[gpu{gpu}] start {name}", flush=True)
    with open(f"/kaggle/working/{name}.log", "w") as log:
        proc = subprocess.Popen([sys.executable, "-u", "big_pager.py", "--no-drive", *args.split()], cwd=W, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = []
        for line in proc.stdout:
            if "Warning" not in line:
                print(f"[{name}] {line}", end="", flush=True)
            log.write(line); log.flush()
            out.append(line)
        rc = proc.wait()
    rcs[name] = rc or int(not any("failed stages: none" in l for l in out))
    print(f"[gpu{gpu}] {name} exit code {rcs[name]}", flush=True)
    return rcs[name]


def worker(gpu):
    while True:
        try:
            name, args = JOBS.get_nowait()
        except queue.Empty:
            return
        if job(gpu, name, args) and not name.endswith("_retry"):
            JOBS.put((f"{name}_retry", args))  # one retry (e.g. a transient out-of-memory); results from the
            rcs.pop(name)                       # retry's own log, the failed one stays on disk


def lane(gpu):
    for name, args in PRE[gpu]:
        if job(gpu, name, args) and name.startswith("smoke"):
            print(f"[gpu{gpu}] smoke failed: this GPU takes no queue jobs", flush=True)
            return
    ws = [threading.Thread(target=worker, args=(gpu,)) for _ in range(SLOTS[gpu])]
    for t in ws:
        t.start()
    for t in ws:
        t.join()


threads = [threading.Thread(target=lane, args=(g,)) for g in PRE]
for t in threads:
    t.start()
for t in threads:
    t.join()
left = []
while not JOBS.empty():
    left.append(JOBS.get_nowait()[0])
print("exit codes", rcs, "| never run:", left or "none", flush=True)
sys.exit(int(any(rcs.values()) or bool(left)))
