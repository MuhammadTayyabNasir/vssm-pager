"""CPU test for Round 25 Stage A (OPRM as published): scorer, chunking, padding, IDK filter, chunk choice.
Functions are pulled out of src/big_pager_rwkv7.py with ast (torch is not needed locally); the model is faked.
Run: python tools/tests/test_oprm_f.py"""
import ast
import os
import re
import string
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = open(os.path.join(ROOT, "src", "big_pager_rwkv7.py"), encoding="utf8").read()
tree = ast.parse(SRC)
WANT_F = {"of_prompt", "lb_norm", "lb_f1", "of_scores", "of_chunks", "of_select", "oprm_f", "ob_fill", "ob_topk"}
WANT_V = {"OF_IDK", "OF_PAD", "OF_EOS", "OF_START", "OF_INPUT", "OF_END", "OF_PRE", "OF_Q", "OF_IDK_TXT"}
code = []
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in WANT_F:
        code.append(ast.get_source_segment(SRC, node))
    names = {n.id for t in getattr(node, "targets", []) for n in ast.walk(t) if isinstance(n, ast.Name)}
    if isinstance(node, ast.Assign) and names & WANT_V:
        code.append(ast.get_source_segment(SRC, node))


class FakeTorch:
    class cuda:
        @staticmethod
        def empty_cache():
            pass


class FakeR:
    @staticmethod
    def enc(tok, text):
        return [ord(c) for c in text]


ns = {"torch": FakeTorch, "R": FakeR}
exec("\n\n".join(code), ns)


# --- LongBench reference (metrics.py @ THUDM/LongBench 2e00731, copied verbatim minus unused imports)
def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth):
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction)
    recall = 1.0 * num_same / len(ground_truth)
    return (2 * precision * recall) / (precision + recall)


def qa_f1_score(prediction, ground_truth):
    return f1_score(normalize_answer(prediction).split(), normalize_answer(ground_truth).split())


def lb_ref(pred, answers):
    return max(qa_f1_score(pred, g) for g in answers)


cases = [("Maria Bello", ["Maria Bello"]), ("The answer is Maria Bello.", ["Maria Bello"]),
         ("Error", ["Paris"]), ("", ["x"]), ("an Apple, the apple", ["apple"]),
         ("Kevin James\n\nQuestion: who", ["Kevin James", "James"]), ("1997–1998 season", ["1997"]),
         ("U.S. Army", ["United States Army", "US Army"])]
for p, a in cases:
    assert abs(ns["lb_f1"](p, a) - lb_ref(p, a)) < 1e-12, (p, a, ns["lb_f1"](p, a), lb_ref(p, a))
sc = ns["of_scores"]("\n Maria Bello\nmore text", ["Maria Bello"])
assert sc["em"] == 1 and sc["f1_line"] == 1.0 and sc["f1"] < 1.0, sc
assert ns["of_scores"]("Error", ["Paris"]) == {"f1": 0.0, "f1_line": 0.0, "em": 0}
print("scorer matches LongBench qa_f1_score on", len(cases), "cases")

# --- prompt text equals the authors' script (eval_longbench_oprm.py, hotpotqa/2wikimqa/musique branch)
their_pre = ('Answer the question based on the given passages. Only give me the answer and do not output any other '
             'words.\n\nThe following are given passages.\n ')
their_q_idk = ('\n\nAnswer the question based on the given passages. Only give me the answer and do not output any '
               'other words. If the answer does not exist in the passages, return "Error".\n\nQuestion: ' + "Q?" + '\nAnswer: ')
their_q = ('\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other '
           'words.\n\nQuestion: ' + "Q?" + '\nAnswer: ')
pre, q = ns["of_prompt"](None, "Q?", True)
assert pre == [62994, 59, 33] + FakeR.enc(None, their_pre) + [261, 33192, 59, 33]
assert q == FakeR.enc(None, their_q_idk) + [261, 53671, 59]
assert ns["of_prompt"](None, "Q?", False)[1] == FakeR.enc(None, their_q) + [261, 53671, 59]
print("prompt matches the authors' script")

# --- chunking: cuts every L tokens, last shorter
assert ns["of_chunks"](10, 4) == [(0, 4), (4, 8), (8, 10)]
assert ns["of_chunks"](8, 4) == [(0, 4), (4, 8)]
assert ns["of_chunks"](3, 4) == [(0, 3)]

# --- IDK filter and choice
sel = ns["of_select"]
assert sel([5, 33079, 7], [3.0, 0.1, 2.0]) == (2, [0, 2])          # Error chunk dropped even with lowest entropy
assert sel([33079, 36638], [1.0, 0.5]) == (0, [])                    # all Error -> chunk 0
assert sel([33079, 9], [0.1, 9.0], idk=False) == (0, [0, 1])         # no filter -> plain min entropy
assert sel([4, 4, 4], [2.0, 1.0, 1.0]) == (1, [0, 1, 2])             # ties -> first lowest (torch.min behaviour)
print("IDK filter and selection ok")

# --- oprm_f with a fake model: padding to L on the last chunk, query after every chunk, decode only kept chunks
seen, decoded = [], []
CONTENT = {101: (0.9, 50), 202: (0.2, 33079), 303: (0.5, 51)}       # first context token of a chunk -> (entropy, top)


def fake_prefill(model, ids, end, run):
    seen.append(list(ids))
    return {"ids": list(ids)}, {}


def fake_first(model, q, st):
    ent, top = CONTENT[st["ids"][len(PRE)]]
    return ("h", st["ids"]), "pkv", ent, top


def fake_decode(model, tok, h, pkv, max_new):
    decoded.append(h[1][len(PRE)])
    return f"ans{h[1][len(PRE)]}"


ns.update(prefill=fake_prefill, of_first=fake_first, of_decode=fake_decode)
PRE, Q = [1, 2], [9]
ctx_ids = [101, 1, 1, 202, 1, 1, 303]                                # L=3 -> chunks [101,1,1] [202,1,1] [303]
out, dg = ns["oprm_f"](None, None, PRE, ctx_ids, Q, 3, True, 20, "kept")
assert seen[2] == PRE + [303] + [261, 261], seen[2]                  # last chunk padded with '\n\n' to L
assert all(s[:2] == PRE for s in seen)
assert dg["chosen"] == 2 and out == "ans303", dg                     # chunk 1 (lowest entropy) is an Error chunk
assert dg["n_error"] == 1 and sorted(decoded) == [101, 303], decoded
seen.clear(), decoded.clear()
out, dg = ns["oprm_f"](None, None, PRE, ctx_ids, Q, 3, False, 20, "chosen")
assert dg["chosen"] == 1 and out == "ans202" and decoded == [202], (dg, decoded)
print("oprm_f fake-model test ok")
# --- Stage B helpers
sp = [(0, 10), (10, 15), (15, 40), (40, 44)]
assert ns["ob_fill"]([2, 0, 3, 1], sp, 17, 1) == [(0, 10), (40, 44)]        # 26 does not fit; 11 + 5 = 16 >= 17 - 4
assert ns["ob_fill"]([1, 0, 2], sp, 100, 1) == [(0, 10), (10, 15), (15, 40)]
assert ns["ob_topk"]([5, 33079, 7, 8, 9], [3.0, 0.1, 1.0, 2.0, 0.5], 3) == [2, 3, 4]   # Error chunk 1 is skipped
assert ns["ob_topk"]([33079, 36638], [1.0, 0.5], 3) == [0]
print("stage B helper tests ok")
print("ALL OPRM_F TESTS PASSED")
