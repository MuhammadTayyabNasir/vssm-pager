"""CPU test for Round 27 (stage_para) with the real tokenizer and a fake reader: the sentence arm equals sent_select's
sb_fill, whole paragraphs are whole, titles appear once, budgets hold. Run: HF_HUB_OFFLINE=1 python tools/tests/test_para.py"""
import ast, contextlib, json, os, random, time, types
SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "big_pager_rwkv7.py"), encoding="utf8").read()
F = {"st_clean", "st_question", "stage_para", "pa_prf", "pa_titled", "ob_fill", "mh_pool", "mh_split", "mh_manifest", "mh_render", "_sentences",
     "sent_select", "auto_ents", "ga_rule", "bm25_terms", "bm25_rank", "lb_norm", "lb_f1", "of_scores"}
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
# pa_titled by hand: paragraph 0 = [0,10), paragraph 1 = [10,20); title 2 tokens
f = ns["pa_titled"]
assert f([2, 1], [(0, 5), (5, 10), (10, 20)], [0, 0, 1], [0, 10], [[7, 7], [8, 8]], 30, 1) == [([7, 7], (5, 10)), ([], (10, 20))]
assert f([0, 1], [(0, 5), (5, 10), (10, 20)], [0, 0, 1], [0, 10], [[7, 7], [8, 8]], 30, 1) == [([], (0, 5)), ([], (5, 10))]
assert f([2, 1], [(0, 5), (5, 10), (10, 20)], [0, 0, 1], [0, 10], [[7, 7], [8, 8]], 14, 1) == [([], (10, 20))]
from transformers import AutoTokenizer
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained("fla-hub/RWKV7-G1j-7.2B-20260831", trust_remote_code=True)
reads, rows = [], []
ns.update(prefill=lambda m, ids, n, r: (reads.append(ids) or ids, None), of_first=lambda m, q, st: (q, None, 0, 0),
          of_decode=lambda m, t, h, p, n: " Paris\n", of_prompt=lambda t, q, idk: ([], q), log=lambda c, ev, **r: rows.append((ev, r)))
L = 30000
ns["stage_para"](types.SimpleNamespace(model=None, tok=tok, para={"samples": [400, 403], "length": L}))
d = load_dataset("dgslibisey/MuSiQue", revision=ns["MH_REV"], split="validation")
pool = ns["mh_pool"](load_dataset("dgslibisey/MuSiQue", revision=ns["MH_REV"], split="train"))
o, nl, D, it = ns["mh_split"](d, 23), ns["R"].enc(tok, "\n"), ns["MH_DEFAULT"], iter(reads)
got = [r for e, r in rows if e == "para_row"]
assert len(got) == 3
for r, p in zip(got, range(400, 403)):
    _, body, _, para = ns["mh_render"](tok, d[o[p]], ns["mh_manifest"](tok, d[o[p]], pool, L, o[p]), False)
    _, st, en = ns["_sentences"](tok, body)
    whole = {tuple(body[x["s"]:x["e"]] + nl) for x in para}
    for a in ("sb_once", "pb_once", "sb_steps", "tb_steps", "pb_steps"):
        for q, n, g in zip(r[a + "_q"], r[a + "_tokens"], r[a + "_got"]):
            ids = next(it)
            assert len(ids) == n <= 800 and g == "Paris"
            if a[:2] == "sb":
                old = ns["sent_select"](tok, body, st, en, q, "", D["per_person"], D["graph_cap"], 800, D["df_max"], len(nl))["sb_fill"]
                assert ids == [t for s, e in old for t in body[s:e] + nl]
            if a[:2] == "pb":
                assert n > 400 and len(r[a + "_sup"]) == r["hops"]
                while ids:                          # must split exactly into whole paragraphs
                    k = next(len(w) for w in whole if tuple(ids[:len(w)]) == w)
                    ids = ids[k:]
    print(p, "tokens", {a: r[a + "_tokens"] for a in ("sb_steps", "tb_steps", "pb_steps")})
    if p == 400:
        print(ascii(tok.decode(reads[2 + r["hops"]])[:500]))
assert next(it, None) is None
print("ALL PARA TESTS PASSED")
