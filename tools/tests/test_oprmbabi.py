"""CPU test for Round 30 (stage_oprmbabi): the scorer, and that the stage calls OPRM exactly as Round 25B (their prompt
with the Error sentence, L=1000, idk=True, 20 tokens, chosen-only) on the BABILong text, and that an Error answer and the
real oprm_f chunking (1K chunks, last padded, Error chunks dropped, lowest entropy kept) work on a fake model.
Run: python tools/tests/test_oprmbabi.py"""
import ast, contextlib, os, time, types

SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "big_pager_rwkv7.py"), encoding="utf8").read()
F = {"ob_score6", "babi_ok", "stage_oprmbabi", "of_prompt", "of_chunks", "of_select", "oprm_f"}
V = {"OB_DEFAULT", "OF_IDK", "OF_PAD", "OF_EOS", "OF_START", "OF_INPUT", "OF_END", "OF_PRE", "OF_Q", "OF_IDK_TXT"}
tc = types.SimpleNamespace(no_grad=contextlib.nullcontext, cuda=types.SimpleNamespace(empty_cache=lambda: None))
ns = {"torch": tc, "time": time, "R": types.SimpleNamespace(enc=lambda tok, t: [ord(c) for c in t])}
for node in ast.parse(SRC).body:
    names = {n.id for t in getattr(node, "targets", []) for n in ast.walk(t) if isinstance(n, ast.Name)}
    if isinstance(node, ast.FunctionDef) and node.name in F:
        node.decorator_list = []
        exec(ast.unparse(node), ns)
    elif isinstance(node, ast.Assign) and names & V:
        exec(ast.unparse(node), ns)

S6, OK3 = ns["ob_score6"], ns["babi_ok"]
assert S6(" Mary is in the bathroom.", "bathroom") == 1 and OK3(" Mary is in the bathroom.", "bathroom") == 0
assert S6("Answer: bathroom\nkitchen", "kitchen") == 0 and S6("\n\nbathroom", "bathroom") == 1
assert S6(" Error", "bathroom") == 0 and S6("", "x") == 0
assert S6(" The football is in the garden", "garden") == 1 and S6(" one two three four five six garden", "garden") == 0
assert ns["OB_DEFAULT"]["L"] == 1000 and ns["OB_DEFAULT"]["max_new"] == 20 and ns["OB_DEFAULT"]["samples"] == [600, 650]

# 1) the stage passes the right arguments to oprm_f
calls, rows = [], []
data = [{"input": "x" * 2500 + " Mary went to the garden. " + "y" * 100, "question": "Where is Mary?", "target": "garden"}] * 3


def fake_ds(name, cfg, split):
    assert name == "RMT-team/babilong-1k-samples" and cfg == "128k"
    return data


real_oprm = ns["oprm_f"]
ns["oprm_f"] = lambda m, t, pre, body, q, L, idk, mx, dec: (calls.append((pre, body, q, L, idk, mx, dec)) or
                                                            (" Mary is in the garden.", {"chosen": 2, "n_chunks": 3, "n_error": 1}))
ns["log"] = lambda c, ev, **r: rows.append((ev, r))
import datasets
datasets.load_dataset = fake_ds
ns["stage_oprmbabi"](types.SimpleNamespace(model=None, tok=None, oprmbabi={"samples": [0, 2]}))
rr = [r for e, r in rows if e == "oprmbabi_row"]
assert len(rr) == 2 and len(calls) == 2
pre, body, q, L, idk, mx, dec = calls[0]
txt = "".join(chr(c) for c in q)
assert (L, idk, mx, dec) == (1000, True, 20, "chosen")
assert 'return "Error"' in txt and "Question: Where is Mary?" in txt
assert body == [ord(c) for c in data[0]["input"].strip()]
assert pre[:len(ns["OF_START"])] == ns["OF_START"]
assert rr[0]["oprm_pub"] == 1 and rr[0]["oprm_pub_ok3"] == 0 and rr[0]["oprm_pub_err"] == 1 and rr[0]["oprm_pub_n"] == 3

# 2) the real oprm_f on a fake model: chunk 0 says Error with the lowest entropy, chunk 2 holds the fact
ns["oprm_f"] = real_oprm
seen = []
ns["prefill"] = lambda m, ids, n, r: (seen.append(len(ids)) or ids, None)
def fake_first(m, q, st):
    has = any(c == ord("M") for c in st)                       # the chunk with "Mary"
    first = ns["OF_IDK"][0] if not has and len(seen) == 1 else 5
    return ("ans" if has else "no", st), None, (1.0 if has else (0.1 if first in ns["OF_IDK"] else 3.0)), first
ns["of_first"] = fake_first
ns["of_decode"] = lambda m, t, h, p, n: " Mary is in the garden." if h[0] == "ans" else " kitchen"
pre, q = ns["of_prompt"](None, "Where is Mary?", idk=True)
body = [ord(c) for c in data[0]["input"]]
out, dg = ns["oprm_f"](None, None, pre, body, q, 1000, True, 20, "chosen")
assert dg["n_chunks"] == 3 and dg["n_error"] == 1 and dg["chosen"] == 2 and S6(out, "garden") == 1
assert all(n == len(pre) + 1000 for n in seen[:3])           # every chunk padded to L
print("ALL OPRMBABI TESTS PASSED")
