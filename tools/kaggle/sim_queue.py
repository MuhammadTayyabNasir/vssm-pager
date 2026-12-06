"""Run the kernel's scheduling code with job() replaced by a sleep (1 s = 1 min); check every job runs once
and see when each GPU goes idle. Durations: estimates, with 3 processes sharing a GPU at 1.5x each."""
import sys, time, threading
src = open(sys.argv[1]).read()
head, tail = src.split("src = glob.glob", 1)
tail = tail[tail.index("rcs = {}"):]
pre, post = tail.split("threads = [", 1)
ns = {}
exec(head, ns); exec(pre, ns)
cost = {"smoke0": 5, "smoke1": 5, "throughput": 30, "confirm_pk32k": 25, "confirm_pk16k": 12, "confirm_mk16k": 12,
        "confirm_vt16k": 12, "confirm_ppl": 5, "confirm_pk8k": 6, "confirm_mk8k": 6, "confirm_vt8k": 6}
fail_once = set(sys.argv[2:])
t0, log, lock = time.time(), [], threading.Lock()
busy = {"0": 0, "1": 0}
def job(gpu, name, args):
    with lock: busy[gpu] += 1
    shared = 1.5 if not name.startswith(("smoke", "throughput")) else 1.0
    time.sleep(cost[name.removesuffix("_retry")] * shared / 10)
    with lock:
        busy[gpu] -= 1
        log.append((round((time.time() - t0) * 10), gpu, name))
    rc = 1 if name in fail_once else 0
    fail_once.discard(name)
    ns["rcs"][name] = rc
    return rc
ns["job"] = job
exec("threads = [" + post.replace("sys.exit", "print"), ns)
for t, g, n in sorted(log): print(f"t={t:3d} min  gpu{g}  done {n}")
