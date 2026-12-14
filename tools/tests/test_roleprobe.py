"""CPU test for Round 24 (no torch, no model): the pure functions of stage_roleprobe (pulled out with ast) on
synthetic vectors, and the consistency of src/roleprobe_data.json. Usage: python tools/tests/test_roleprobe.py"""
import ast
import json

import numpy as np

SRC = "src/big_pager_rwkv7.py"
WANT = {"rp_f1", "rp_proto_fit", "rp_proto_predict", "rp_logreg_fit", "rp_logreg_predict", "RP_LAYERS"}
tree = ast.parse(open(SRC, encoding="utf-8").read())
nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in WANT)
         or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in WANT for t in n.targets))]
ns = {}
exec(compile(ast.Module(nodes, []), SRC, "exec"), ns)

# 1. F1
assert ns["rp_f1"]([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
assert ns["rp_f1"]([1, 0, 1, 0], [0, 1, 0, 1]) == 0.0
assert abs(ns["rp_f1"]([1, 1, 0, 0], [1, 0, 1, 0]) - 0.5) < 1e-9

# 2. taggers on synthetic vectors: a signal direction is found; pure noise is not
rng = np.random.default_rng(0)
n, d = 3000, 256
y = (rng.random(n) < 0.2).astype(int)
X = rng.normal(size=(n, d)) * rng.uniform(0.5, 50, d)       # very different feature scales (as hidden states)
X[:, 7] += 3.0 * 50 * y                                       # one informative, large-scale feature
X[:, 11] += 2.0 * y
tr, te = slice(0, 2000), slice(2000, n)
for tg in ("proto", "logreg"):
    fit, pred = ns[f"rp_{tg}_fit"], ns[f"rp_{tg}_predict"]
    f = ns["rp_f1"](y[te], pred(fit(X[tr], y[tr]), X[te]))
    yr = rng.permutation(y)
    fr = ns["rp_f1"](yr[te], pred(fit(X[tr], yr[tr]), X[te]))
    print(f"{tg}: signal F1 {f:.3f}, shuffled-label F1 {fr:.3f}")
    # proto (cosine to class means, as planned) is diluted by the 254 noise dimensions: it must find the signal,
    # not match logreg
    assert f > (0.6 if tg == "proto" else 0.8) and fr < 0.45 and f > fr + 0.3, (tg, f, fr)

# 3. data file
D = json.load(open("src/roleprobe_data.json", encoding="utf-8"))
assert set(D["labels"]) == {"NAME", "SUBJ", "OBJ", "VERB"} and len(D["prefix_ids"]) == 16384
fit_text = {p["text"] for p in D["fit"]}
assert not any(p["text"] in fit_text for p in D["test"]), "TEST paragraph also in FIT"
assert all(400 <= p["pos"] < 450 for p in D["fit"]) and all(450 <= p["pos"] < 500 for p in D["test"])
for p in D["fit"] + D["test"]:
    assert p["text"].isascii() and len(p["words"]) == len(p["orig"]["tok"]) == len(p["lower"]["tok"])
    for key in ("orig", "lower"):
        t = p[key]["tok"]
        assert t == sorted(t) and len(set(t)) == len(t) and t[-1] < len(p[key]["ids"])
    for w in p["words"]:
        assert p["text"][w["s"]:w["s"] + len(w["w"])] == w["w"]
nw = lambda S, lab: sum(w[lab] for p in S for w in p["words"])
print("fit/test paragraphs", len(D["fit"]), len(D["test"]), "| positives fit/test:",
      {lab: (nw(D["fit"], lab), nw(D["test"], lab)) for lab in D["labels"]})
print("controls", D["controls"])
print("ALL ROLEPROBE TESTS PASSED")
