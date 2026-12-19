"""CPU test for Round 28 (stage_auto): prompt, parsing, filling, and the stage on 3 real questions with a fake reader
that splits like MuSiQue and answers every step right. Run: HF_HUB_OFFLINE=1 python tools/tests/test_auto.py"""
import ast, contextlib, json, os, random, time, types
SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "big_pager_rwkv7.py"), encoding="utf8").read()
F = {"st_clean", "st_question", "stage_auto", "au_prompt", "au_parse", "au_fill", "pa_prf", "ob_fill", "mh_pool", "mh_split", "mh_manifest",
     "mh_render", "_sentences", "sent_select", "auto_ents", "ga_rule", "bm25_terms", "bm25_rank", "lb_norm", "lb_f1", "of_scores"}
tc = types.SimpleNamespace(no_grad=contextlib.nullcontext, cuda=types.SimpleNamespace(empty_cache=lambda: None))
ns = {"torch": tc, "json": json, "random": random, "time": time,
      "R": types.SimpleNamespace(enc=lambda tok, t: tok(t, add_special_tokens=False)["input_ids"], prefix=lambda tok: [])}
for node in ast.parse(SRC).body:
    if isinstance(node, ast.FunctionDef) and node.name in F:
        node.decorator_list = []
        exec(ast.unparse(node), ns)
    elif isinstance(node, ast.Assign):
        with contextlib.suppress(Exception):
            exec(ast.unparse(node), ns)
P, Fi = ns["au_parse"], ns["au_fill"]
assert P(" Who is X?\n2. Where was #1 born?\n\nQuestion: z", "Q", 5) == ["Who is X?", "Where was #1 born?"]
assert P(" <think>hmm", "Q?", 5) == ["Q?"] and P("", " Q? ", 5) == ["Q?"]
assert P(" a\n3. b", "Q", 5) == ["a"] and len(P("".join(f" s\n{k}." for k in range(2, 9)) + " s", "Q", 5)) == 5
assert Fi("Where was #1 born in #3?", ["Ali", "B"]) == "Where was Ali born in unknown?" and Fi("#1", [""]) == "unknown"
from transformers import AutoTokenizer
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained("fla-hub/RWKV7-G1j-7.2B-20260831", trust_remote_code=True)
d = load_dataset("dgslibisey/MuSiQue", revision=ns["MH_REV"], split="validation")
tr = load_dataset("dgslibisey/MuSiQue", revision=ns["MH_REV"], split="train")
o = ns["mh_split"](d, 23)
shot = [(tr[i]["question"], [ns["st_question"](x["question"], [f"#{k + 1}" for k in range(4)]) for x in tr[i]["question_decomposition"]]) for i in ns["AUTO_SHOTS"]]
assert [tr[i]["id"].split("__")[0] for i in ns["AUTO_SHOTS"]] == ["2hop", "3hop2", "3hop1", "4hop1"]
assert all(tr[i]["answerable"] for i in ns["AUTO_SHOTS"])
print(ns["au_prompt"](shot, "Who is the child of the actor in Love in Pawn?"))
truth, plan, rows = {}, {}, []
for p in range(400, 403):
    r = d[o[p]]; dd = r["question_decomposition"]
    plan[r["question"].strip()] = " " + "\n".join(f"{k + 1}. " * (k > 0) + ns["st_question"](x["question"], [f"#{m + 1}" for m in range(4)]) for k, x in enumerate(dd)) + "\n\nQuestion:"
    for k, x in enumerate(dd):
        truth[ns["st_question"](x["question"], [y["answer"] for y in dd[:k]])] = x["answer"]
    truth[r["question"].strip()] = "nope"
def fake_first(m, q, st):
    return (tok.decode(q), st), None, 0, 0
def fake_decode(m, t, h, p, n):
    q, st = h
    if st and "Simple questions:" in tok.decode(st):        # the splitting call: find the question in the prompt
        k = tok.decode(st).rsplit("Question: ", 1)[1].split("\nSimple questions:")[0]
        return plan[k]
    return " " + truth.get(q.split("Question: ")[-1].split("\nAnswer:")[0].strip(), "Wrong") + "\n"
ns.update(prefill=lambda m, ids, n, r: (ids[:n], None), of_first=fake_first, of_decode=fake_decode,
          of_prompt=lambda t, q, idk: ([], ns["R"].enc(t, f"Question: {q}\nAnswer:")), log=lambda c, ev, **r: rows.append((ev, r)))
ns["stage_auto"](types.SimpleNamespace(model=None, tok=tok, auto={"samples": [400, 403], "length": 30000}))
rr = [r for e, r in rows if e == "auto_row"]
assert len(rr) == 3
for r in rr:
    print(r["sample"], r["auto_subs"], {a: r[a] for a in ("sb_once", "auto_sb", "auto_pb", "human_sb")})
    assert len(r["auto_subs"]) == r["hops"] and r["sb_once"] == 0
    assert r["auto_sb"] == r["auto_pb"] == r["human_sb"] == 1.0, r
print("ALL AUTO TESTS PASSED")
