"""CPU unit test of the Round 23 MuSiQue book builder (no torch, no model). Pulls the pure-Python functions out of
src/big_pager_rwkv7.py with ast (mh_*, _sentences, auto_ents, bm25_*, ga_rule, sent_select), the RWKV World
tokenizer from the local HF cache, and MuSiQue validation rows saved from the HF datasets-server rows API.
It only uses rows OUTSIDE the Round 23 dev/test positions (perm seed 23, positions 0-352), so no selection result here
comes from a question that will be scored. Usage: python tools/tests/test_mhqa_builder.py <dir with rows_*.json>"""
import ast, glob, json, random, sys, time
from types import SimpleNamespace
from transformers import AutoTokenizer

SRC = "src/big_pager_rwkv7.py"
WANT = {"mh_norm", "mh_ok", "MH_TURN", "mh_is_content", "mh_extract", "mh_done", "mh_score", "mh_manifest", "mh_render", "MH_REV", "MH_SENT", "mh_split", "mh_pool", "mh_book", "_sentences", "auto_ents", "bm25_terms", "bm25_rank",
        "ga_rule", "sent_select", "MH_INSTR", "MH_DEFAULT", "CAP_STOP", "BM25_STOP"}
tree = ast.parse(open(SRC, encoding="utf-8").read())
nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in WANT)
         or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in WANT for t in n.targets))]
tok = AutoTokenizer.from_pretrained("fla-hub/rwkv7-7.2B-g0", trust_remote_code=True)
enc = lambda t, x: t(x, add_special_tokens=False)["input_ids"]
ns = {"random": random, "R": SimpleNamespace(enc=enc, prefix=lambda t: []), "torch": None}
exec(compile(ast.Module(nodes, []), SRC, "exec"), ns)
g = SimpleNamespace(**ns)

rows = []
for f in sorted(glob.glob(f"{sys.argv[1]}/rows_*.json")):
    off = int(f.rsplit("_", 1)[1].split(".")[0])
    rows += [(off + k, r["row"]) for k, r in enumerate(json.load(open(f, encoding="utf-8"))["rows"])]
perm = list(range(2417)); random.Random(23).shuffle(perm); scored = set(perm[:353])
rows = [(i, r) for i, r in rows if i not in scored]
from datasets import load_dataset                    # padding from the train split, as on Kaggle (D4)
pool = g.mh_pool(load_dataset("dgslibisey/MuSiQue", revision=g.MH_REV, split="train"))
print(f"{len(rows)} rows outside dev/test, pool {len(pool)} paragraphs")

# scorer
assert g.mh_ok(" Miquette Giraudy, a French", ["Miquette Giraudy"]) == 1
assert g.mh_ok("The United States.", ["United States"]) == 1
assert g.mh_ok("Giraud", ["Miquette Giraudy"]) == 0
assert g.mh_ok("1961", ["1961"]) == 1 and g.mh_ok("19611", ["1961"]) == 0
assert g.mh_ok("not sure", ["", "Sure"]) == 1     # empty alias ignored, real alias matched
ids = lambda x: enc(tok, x)
sc, _ = g.mh_score(tok, ids(" Miquette Giraudy\n\nQuestion: who"), ["Miquette Giraudy"]); assert sc["em"] == 1 and sc["f1"] == 1
sc, _ = g.mh_score(tok, ids(" Not Miquette Giraudy but Steve"), ["Miquette Giraudy"]); assert sc["em"] == 0 and sc["cont10"] == 1 and 0 < sc["f1"] < 1
sc, _ = g.mh_score(tok, ids("\n The United States."), ["USA", "United States"]); assert sc["em"] == 1
sc, _ = g.mh_score(tok, ids(" Paris"), ["London"]); assert sc == {"em": 0, "f1": 0.0, "cont10": 0}
# real smoke-2 outputs (positions 200-202, not scored)
E = g.mh_extract
assert E("\n\n<answer>\n1954\n</answer><|endoftext|>You are a smart") == "1954"
assert E("\n\n<answer>\n2014\n</answer>\n\n<context>\n\nThe 2014 United") == "2014"
assert E(" MediaNews Group\n\n") == "MediaNews Group"
assert E("\n\n<context-answer>\nThe Daily News\n</context-answer>\n\n<context>") == "The Daily News"
assert E("\n\n<|Context1|>\n<|Context2|>\n<|Context3|>\n<|") == "<|"          # no real answer; scores 0
assert E("\n\nAssistant: <think>Okay, let's tackle this question.") == ""
assert E("\n\nA:\n<think>Okay, let's tackle this question.") == "A:"            # scores 0 (no alias "A")
assert E("<answer>Digital First Media</answer>") == "Digital First Media"
sc, _ = g.mh_score(tok, ids("\n\n<answer>\nMediaNews Group\n</answer>"), ["Digital First Media", "MediaNews Group"]); assert sc["em"] == 1
D = g.mh_done
assert not D("\n\n") and not D("\n\n<answer>\n") and D("\n\n<answer>\n1954\n") and D("<answer>1954</answer>")
assert D(" MediaNews Group\n") and not D(" MediaNews Group") and D("\n\nAssistant: <think>") and not D("\n\n<context>\n")
L = 131072
for lower in (False, True):
    for i, r in rows[:4]:
        t0 = time.time()
        pre, body, q, ans, para = g.mh_book(tok, r, pool, L, i, lower)
        n = len(pre) + len(body) + len(q)
        assert (L - 400 < n <= L) if not lower else (L < n <= 1.1 * L), n
        assert para[0]["s"] == 0 and all(a["e"] == b["s"] for a, b in zip(para, para[1:])) and para[-1]["e"] == len(body)
        gold = [p for p in para if p["gold"]]
        sup = [p for p in r["paragraphs"] if p["is_supporting"]]
        assert len(gold) == len(sup) and {p["title"] for p in gold} == {p["title"] for p in sup}
        for p in gold:                                   # spans hold exactly the paragraph's tokens
            want = f"{p['title']}: " + next(s["paragraph_text"] for s in sup if s["title"] == p["title"])
            assert body[p["s"]:p["e"]] == enc(tok, (want.lower() if lower else want) + "\n\n")
        own = {p["title"] for p in r["paragraphs"]}
        na = [g.mh_norm(a) for a in ans if g.mh_norm(a)]
        for p in para[:]:
            if p["title"] not in own:
                assert not any(f" {a} " in f" {g.mh_norm(tok.decode(body[p['s']:p['e']]))} " for a in na)
        again = g.mh_book(tok, r, pool, L, i, lower)
        assert again[1] == body                          # deterministic
        if lower:
            assert tok.decode(body[:2000]) == tok.decode(body[:2000]).lower()
        print(f"  #{i} lower={lower} {len(r['question_decomposition'])}hop tokens={n} paras={len(para)} "
              f"gold at {[round(p['s'] / len(body), 2) for p in gold]} ({time.time() - t0:.1f}s)")

# D3: one manifest serves both renderings (same paragraphs, same order; both fit 131072)
for i, r in rows[4:7]:
    man = g.mh_manifest(tok, r, pool, L, i)
    po, bo, qo, pa_o = g.mh_render(tok, r, man, False)
    pl, bl, ql, pa_l = g.mh_render(tok, r, man, True)
    assert [p["title"] for p in pa_o] == [p["title"] for p in pa_l]
    assert L - 400 < len(po) + len(bo) + len(qo) <= L and len(pl) + len(bl) + len(ql) <= 1.1 * L
    assert sum(m[3] == "own" for m in man) == 20 and all(m[4] >= 0 for m in man if m[3] == "own")
    print(f"  #{i} shared manifest: {len(man)} paragraphs, tokens orig {len(po) + len(bo) + len(qo)} lower {len(pl) + len(bl) + len(ql)}")

# selectors run end to end on two books (selection only; no reader). has = answer inside the selection,
# chain = selection touches every supporting paragraph.
for i, r in rows[:2]:
    pre, body, q, ans, para = g.mh_book(tok, r, pool, L, i, False)
    t0 = time.time()
    sid, starts, ends = g._sentences(tok, body)
    qs = r["question"].strip()
    import re
    mo = re.search(r"the (\w+)", qs); obj = mo.group(1).lower() if mo else ""
    ss = g.sent_select(tok, body, starts, ends, qs, obj, 3, 16, 800, 0.3, 1, extra=True)
    ql = qs.lower(); ml = re.search(r"the (\w+)", ql)
    ss.update({k + "_lcs": v for k, v in g.sent_select(tok, body, starts, ends, ql, ml.group(1) if ml else "", 3, 16, 800, 0.3, 1, lower=True).items()})
    gsp = [(p["s"], p["e"]) for p in para if p["gold"]]
    print(f"  #{i} {len(ends)} sentences, selection {time.time() - t0:.0f}s, q={qs!r} ans={ans[0]!r} obj={obj!r}")
    for c, sp in ss.items():
        txt = " ".join(tok.decode(body[s:e]) for s, e in sp)
        chain = all(any(s < ge and e > gs for s, e in sp) for gs, ge in gsp)
        print(f"    {c}: {len(sp)} sentences, {sum(e - s + 1 for s, e in sp)} tokens, has={g.mh_ok(txt, ans)} chain={chain}")
print("ALL BUILDER TESTS PASSED")
