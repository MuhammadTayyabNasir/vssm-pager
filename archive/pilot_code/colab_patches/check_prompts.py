"""Tokenizer-only check: task_prompt reproduces recall_sample's ids, and the spans cover the needles."""
import ast, random, re, sys
from transformers import AutoTokenizer

src_dir = sys.argv[1]
ns = {"random": random, "re": re}


def grab(path, names):
    tree = ast.parse(open(path, encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), path, "exec"), ns)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) in names for t in node.targets):
            exec(compile(ast.Module([node], []), path, "exec"), ns)


grab(f"{src_dir}/big_baseline.py", {"recall_sample", "make_config", "first_number", "NOISE", "KEY_WORDS", "VAR_NAMES"})
grab(f"{src_dir}/big_pager.py", {"task_prompt"})
tok = AutoTokenizer.from_pretrained("linear-moe-hub/Gated-Deltanet-1.3B")
Rc = ns["make_config"](False)["recall"]
n = 0
for task in ("passkey", "multikey", "vartrack"):
    for L in (2048, 16384):
        for d in (0.1, 0.5, 0.9):
            for i in range(3):
                rs = f"0-{task}-{L}-{d}-{i}"
                ids, num, others, spans, pq = ns["task_prompt"](tok, task, L, d, random.Random(rs), Rc)
                ref = ns["recall_sample"](task, tok, L, d, random.Random(rs), Rc)
                assert ids == ref[0] and num == ref[1], (task, L, d, i)
                assert tok.decode(ids[pq:]).lstrip().startswith(("What", "Question")), tok.decode(ids[pq:pq + 5])
                tg = [s for s in spans if s[2]]
                assert len(tg) == (1 if task != "vartrack" else Rc["vartrack_hops"] + 1)
                assert len(spans) == (1 if task == "passkey" else Rc["multikey_needles"] if task == "multikey" else 2 * (Rc["vartrack_hops"] + 1))
                first = tok.decode(ids[tg[0][0]:tg[0][1]])
                assert num in first, (first, num)
                c_ids, _, _, c_spans, c_pq = ns["task_prompt"](tok, task, L, d, random.Random(rs), Rc, drop_target=True)
                assert not any(s[2] for s in c_spans) and num not in tok.decode(c_ids)
                assert len(c_spans) == len(spans) - len(tg)
                assert abs(len(c_ids) - len(ids)) < 40 * len(tg), (len(c_ids), len(ids))
                n += 1
                if i == 0 and d == 0.5:
                    print(task, L, "len", len(ids), "ctrl", len(c_ids), "| target:", repr(first),
                          "| others:", others, "| spans:", spans[:3])
print("all ok:", n, "prompts")
