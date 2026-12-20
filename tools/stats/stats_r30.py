"""Round 30 rules (written 2026-12-20 before any test row; docs/plans/plan_round30.md). Usage: python tools/stats/stats_r30.py
PRIMARY P1: sg16 vs oprm_pub pooled over BABILong-1k 128k qa1-qa5 samples 600-649 (n=250), exact two-sided McNemar,
p < 0.05, direction read after the test. Score for EVERY arm (fixed after the fresh review, before any row): fw, the
FIRST word of the first non-empty line ('Answer:' removed) that is a possible answer of that task (the set of all
targets of the task's 50 test rows) and is not a word of the question; correct if it equals the target. So
"The kitchen is east of the bedroom" -> bedroom, "Mary is in the garden" -> garden, and a list "kitchen, garden" counts
only its first item. Secondary: Holm over the 5 tasks; s6 (target in the first 6 words) and babi_ok (3 words, as
logged); exploratory sb_fill vs oprm_pub pooled."""
import glob, json, re
from math import comb
TASKS, LO, HI = ("qa1", "qa2", "qa3", "qa4", "qa5"), 600, 650


def s6(out, target):
    line = next((ln for ln in out.split("\n") if ln.strip()), "")
    line = re.sub(r"^\s*(answer|response)\s*:\s*", "", line, flags=re.I)
    return int(target.lower() in re.findall(r"[a-z]+", line.lower())[:6])


def fw(out, target, question, vocab):
    line = next((ln for ln in out.split("\n") if ln.strip()), "")
    line = re.sub(r"^\s*(answer|response)\s*:\s*", "", line, flags=re.I)
    qw = set(re.findall(r"[a-z]+", question.lower()))
    first = next((w for w in re.findall(r"[a-z]+", line.lower()) if w in vocab and w not in qw), "")
    return int(first == target.lower())


def mcn(a, b):
    w, l = sum(x > y for x, y in zip(a, b)), sum(x < y for x, y in zip(a, b))
    n, k = w + l, min(w, l)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return w, l, p


S, O = {}, {}
for f in glob.glob("results/raw/round30/ob[0-9]*/screen/pager_rwkv7_out/pager_rwkv7.jsonl"):
    for ln in open(f, encoding="utf-8"):
        r = json.loads(ln)
        if r.get("task") in TASKS and LO <= r.get("sample", -1) < HI:
            if r.get("event") == "mfgold_row":
                S[(r["task"], r["sample"])] = r
            elif r.get("event") == "oprmbabi_row":
                O[(r["task"], r["sample"])] = r
K = [(t, j) for t in TASKS for j in range(LO, HI) if (t, j) in S and (t, j) in O]
print(f"n={len(K)}/250 (sentence rows {len(S)}, oprm rows {len(O)})")
if len(K) < 250:
    print("missing:", [(t, j) for t in TASKS for j in range(LO, HI) if (t, j) not in K][:40])
    raise SystemExit("not all rows are in: no scores shown (plan: no verdict before 250)")
bad = [k for k in K if S[k]["question"].strip() != O[k]["question"].strip() or S[k]["target"] != O[k]["target"]]
assert not bad, f"question mismatch {bad[:5]}"
VOC = {t: {S[k]["target"].lower() for k in K if k[0] == t} for t in TASKS}
F = lambda r, out: fw(out, r["target"], r["question"], VOC[r["task"]])
arm = {"oprm_pub": lambda k: F(O[k], O[k]["oprm_pub_out"]),
       "sg16": lambda k: F(S[k], S[k]["sg16_out"]),
       "sb_fill": lambda k: F(S[k], S[k]["sb_fill_out"]),
       "qonly": lambda k: F(S[k], S[k]["qonly_out"])}
six = {"oprm_pub": lambda k: s6(O[k]["oprm_pub_out"], O[k]["target"]), "sg16": lambda k: s6(S[k]["sg16_out"], S[k]["target"])}
ok3 = {"oprm_pub": lambda k: O[k]["oprm_pub_ok3"], "sg16": lambda k: S[k]["sg16"], "sb_fill": lambda k: S[k]["sb_fill"],
       "qonly": lambda k: S[k]["qonly"]}
V = {a: {k: f(k) for k in K} for a, f in arm.items()}
print("accuracy (fw, first possible answer word), per task and pooled; [babi_ok 3-word as logged]")
for a in arm:
    per = "  ".join(f"{t} {sum(V[a][k] for k in K if k[0] == t) / 50:.2f}" for t in TASKS)
    print(f"  {a:9s} {per}  pooled {sum(V[a].values()) / 250:.3f}  [{sum(ok3[a](k) for k in K) / 250:.3f}]")
w, l, p = mcn([V["sg16"][k] for k in K], [V["oprm_pub"][k] for k in K])
d = (w - l) / 250
print(f"PRIMARY P1 sg16 vs oprm_pub pooled: +{w}/-{l}, p={p:.3g}, diff {d:+.3f}")
print("  verdict:", ("sg16 better" if w > l else "OPRM as published better") if p < 0.05 else "no significant difference")
print("SECONDARY: per task, Holm over 5")
res = sorted(((mcn([V["sg16"][k] for k in K if k[0] == t], [V["oprm_pub"][k] for k in K if k[0] == t]), t) for t in TASKS),
             key=lambda x: x[0][2])
stop = False
for i, ((w_, l_, p_), t) in enumerate(res):
    sig = (not stop) and p_ < 0.05 / (5 - i)
    stop = stop or not sig                      # Holm step-down: after the first non-significant test, the rest are n.s.
    print(f"  {t}: +{w_}/-{l_}  p={p_:.3g}  Holm threshold {0.05 / (5 - i):.4f}  {'sig' if sig else 'n.s.'}")
w2, l2, p2 = mcn([V["sb_fill"][k] for k in K], [V["oprm_pub"][k] for k in K])
print(f"EXPLORATORY sb_fill vs oprm_pub pooled: +{w2}/-{l2}, p={p2:.3g}")
w4, l4, p4 = mcn([six["sg16"](k) for k in K], [six["oprm_pub"](k) for k in K])
print(f"  same contrast with s6 (target in first 6 words): +{w4}/-{l4}, p={p4:.3g}")
w3, l3, p3 = mcn([ok3["sg16"](k) for k in K], [ok3["oprm_pub"](k) for k in K])
print(f"  same contrast with babi_ok (3 words): +{w3}/-{l3}, p={p3:.3g}")
allerr = sum(O[k]["oprm_pub_err"] == O[k]["oprm_pub_n"] for k in K)
print(f"  OPRM: every chunk said Error on {allerr}/250; answer 'Error' on {sum('error' in O[k]['oprm_pub_out'].lower() for k in K)}/250;"
      f" median s {sorted(O[k]['oprm_pub_s'] for k in K)[125]:.0f}")
