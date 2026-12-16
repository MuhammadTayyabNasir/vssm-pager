"""CPU test for Round 26 (stage_steps): answer cleaning, sub-question filling, and the whole stage on three real
questions with a fake reader that answers each step correctly. Run: python tools/tests/test_steps.py"""
import ast, contextlib, hashlib, json, os, random, sys, time, types

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = open(os.path.join(ROOT, "src", "big_pager_rwkv7.py"), encoding="utf8").read()
tree = ast.parse(SRC)
F = {"st_clean", "st_question", "stage_steps", "mh_pool", "mh_split", "mh_manifest", "mh_render", "_sentences", "sent_select", "auto_ents",
     "ga_rule", "bm25_terms", "bm25_rank", "lb_norm", "lb_f1", "of_scores"}


class Tok:
    def decode(self, ids): return "".join(map(chr, ids))


calls, rows, truth = [], [], {}
tc = types.SimpleNamespace(no_grad=contextlib.nullcontext, cuda=types.SimpleNamespace(empty_cache=lambda: None))
ns = {"torch": tc, "json": json, "random": random, "time": time,
      "R": types.SimpleNamespace(enc=lambda tok, t: [ord(c) for c in t], prefix=lambda tok: [])}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in F:
        node.decorator_list = []
        ns_src = ast.unparse(node)
        exec(ns_src, ns)
    elif isinstance(node, ast.Assign):
        with contextlib.suppress(Exception):
            exec(ast.unparse(node), ns)
c, q = ns["st_clean"], ns["st_question"]
assert c("\nAnswer: Paris.\nmore") == "Paris" and c(' "National War College"') == "National War College"
assert c(" <think>Okay") == "" and c("\n\nResponse: Harvard University") == "Harvard University" and c(" \n") == ""
assert c("Okinawa") == "Okinawa"
assert q("Yaxing Coach >> headquarters location", []) == "What is the headquarters location of Yaxing Coach?"
assert q("How long had #2 been the capital city of #1 ?", ["A", "B"]) == "How long had B been the capital city of A ?"
assert q("who is #1", [""]) == "who is unknown"


def fake_decode(model, tok, h, pkv, n):
    return " " + truth.get(h, "Wrong") + "\n\nQuestion: x"


ns.update(prefill=lambda m, ids, n, r: (ids, None), of_first=lambda m, qq, st: (qq, None, 0, 0), of_decode=fake_decode,
          of_prompt=lambda tok, question, idk: ([], question), log=lambda ctx, ev, **r: rows.append((ev, r)))
from datasets import load_dataset
d = load_dataset("dgslibisey/MuSiQue", revision=ns["MH_REV"], split="validation")
o = ns["mh_split"](d, 23)
for p in range(400, 500):                                # every step must point at a supporting paragraph, refs valid
    r = d[o[p]]
    for k, s in enumerate(r["question_decomposition"]):
        para = [x for x in r["paragraphs"] if x["idx"] == s["paragraph_support_idx"]]
        assert len(para) == 1 and para[0]["is_supporting"]
        assert "#" not in q(s["question"], [x["answer"] for x in r["question_decomposition"][:k]]).replace("# ", ""), s
for p in range(400, 403):
    for k, s in enumerate(d[o[p]]["question_decomposition"]):
        truth[q(s["question"], [x["answer"] for x in d[o[p]]["question_decomposition"][:k]])] = s["answer"]
ns["stage_steps"](types.SimpleNamespace(model=None, tok=Tok(), steps={"samples": [400, 403], "length": 30000}))
rr = [r for e, r in rows if e == "steps_row"]
assert len(rr) == 3
for r in rr:
    assert r["gold_steps"] == r["gold_easy"] == r["sb_steps"] == 1.0 and r["gold_once"] == r["sb_once"] == 0.0
    assert all(r["gold_steps_sup"]) and all(r["gold_easy_sup"]) and len(r["sb_steps_got"]) == r["hops"]
print("ALL STEPS TESTS PASSED")
