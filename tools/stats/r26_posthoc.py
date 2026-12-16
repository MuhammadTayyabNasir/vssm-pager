"""Round 26 post hoc reading (2026-12-16, after the decision rules were applied; exploratory, no claim).
lenient = a normalised answer alias appears as whole words in the cleaned answer (up to 20 tokens)."""
import glob, json, math, re, string
import numpy as np
norm = lambda s: " ".join(re.sub(r"\b(a|an|the)\b", " ", "".join(c for c in s.lower() if c not in string.punctuation)).split())
has = lambda out, ans: any(norm(x) and f" {norm(x)} " in f" {norm(out)} " for x in ans)
R = [json.loads(l) for f in glob.glob("results/raw/round26/steps*/screen/pager_rwkv7_out/*.jsonl") for l in open(f, encoding="utf-8")]
R = [r for r in R if r.get("event") == "steps_row"]
N, A = len(R), ("gold_once", "gold_steps", "gold_easy", "sb_once", "sb_steps")
L = {a: np.array([has(r[a + "_got"][-1], r["answers"]) for r in R]) for a in A}
for a in A:
    print(f"{a:11s} strict em {np.mean([r[a + '_em'] for r in R]):.2f}  lenient {L[a].mean():.2f}")
for a, b in (("gold_steps", "gold_once"), ("sb_steps", "sb_once")):
    w, l = int((L[a] & ~L[b]).sum()), int((L[b] & ~L[a]).sum()); n = w + l
    print(f"{a} vs {b}, lenient: +{w}/-{l}, p={min(1, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n):.3f}")
for a in ("gold_easy", "gold_steps", "sb_steps"):
    ok = [has(g, [t]) for r in R for g, t in zip(r[a + "_got"], r["true_steps"])]
    print(f"{a}: steps right, lenient {np.mean(ok):.2f}; answers longer than 8 words {np.mean([len(g.split()) > 8 for r in R for g in r[a + '_got']]):.2f}")
long_ok = after = after_ok = 0
for r in R:                                             # a right but long earlier answer goes into the next question
    for k in range(r["hops"] - 1):
        g = r["sb_steps_got"][k]
        if has(g, [r["true_steps"][k]]) and len(g.split()) > 8:
            long_ok += 1
            j = next((i for i in range(k + 1, r["hops"]) if g and g in r["sb_steps_q"][i]), None)
            if j:
                after += 1; after_ok += has(r["sb_steps_got"][j], [r["true_steps"][j]])
print(f"sb_steps: right but longer than 8 words {long_ok}; next step that uses one right {after_ok}/{after}")
