"""CPU test for Round 31: early stopping never changes the parsed steps or cleaned answers (on all saved Round 29 texts),
sh_groups are disjoint and start with sb_once's selection, stage_short gives Round 29's auto_sb and sb_once on 3 real
questions, and batched / cached OPRM choose like oprm_f. Run: HF_HUB_OFFLINE=1 python tools/tests/test_round31.py"""
import ast, contextlib, glob, json, os, random, time, types
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
SRC = open(os.path.join(ROOT, "src", "big_pager_rwkv7.py"), encoding="utf8").read()
F = {"st_clean", "st_question", "stage_fair", "stage_short", "mu_setup", "sh_groups", "au_prompt", "au_parse", "au_fill", "pa_prf", "ob_fill",
     "mh_pool", "mh_split", "mh_manifest", "mh_render", "_sentences", "sent_select", "auto_ents", "ga_rule", "bm25_terms", "bm25_rank",
     "lb_norm", "lb_f1", "of_scores", "of_select", "of_chunks", "ot_line_done", "ot_plan_done", "ot_oprm", "ot_build", "ot_merge", "oprm_f"}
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

# 1. early stop on every saved text, cut at every character
plans, outs = [], []
for f in glob.glob(os.path.join(ROOT, "results/raw/round29/fair[1-8]/screen/pager_rwkv7_out/pager_rwkv7.jsonl")):
    for ln in open(f, encoding="utf8"):
        r = json.loads(ln)
        if r.get("event") == "fair_row":
            plans.append((r["plan_raw"], r["question"])); outs += r["auto_sb_out"] + [r["oprm_out"]]
def cut(t, stop):
    return next((t[:i] for i in range(1, len(t) + 1) if stop(t[:i])), t)
saved = 0
for t, q in plans:
    c = cut(t, ns["ot_plan_done"](5)); saved += len(c) / len(t)
    assert ns["au_parse"](c, q, 5) == ns["au_parse"](t, q, 5), (t, c)
for t in outs:
    assert ns["st_clean"](cut(t, ns["ot_line_done"])) == ns["st_clean"](t), t
print(f"early stop: {len(plans)} plans, {len(outs)} answers unchanged; mean share of the plan text kept {saved / max(1, len(plans)):.2f}")
assert len(plans) == 400

# 2. batched / cached OPRM vs oprm_f with a fake model: state = chunk id, fixed entropies and first tokens
class V:                                                  # a batch-first "tensor"
    def __init__(s, x): s.x = list(x); s.shape = (len(s.x),)
    def __getitem__(s, k): return V(s.x[k])
    def clone(s): return V(s.x)
for seed in range(300):
    g = random.Random(seed); n = g.randint(1, 40)
    E = [g.choice([1.0, 2.0, g.random()]) for _ in range(n)]; Fi = [g.choice([33079, 36638, 5, 6]) if seed % 7 else 33079 for _ in range(n)]
    ctx = [k for k in range(n) for _ in range(10)][: 10 * n - g.randint(0, 9)]
    ns.update(prefill=lambda m, ids, e, r: ({0: V([ids[1]])}, None), of_first=lambda m, q, st: (st[0].x[0], None, E[st[0].x[0]], Fi[st[0].x[0]]),
              of_decode=lambda m, t, h, p, mx: f"a{h}", ot_decode=lambda m, t, h, p, mx, s: f"a{h}",
              ot_run=lambda m, b, init=None: (None, {0: V([x[1] for x in b])}), ot_first=lambda m, q, st, k: ([E[c] for c in st[0].x], [Fi[c] for c in st[0].x]))
    a, da = ns["oprm_f"](None, None, [-1], ctx, [], 10, True, 20, "chosen")
    B = g.choice([1, 4, 8, 32])
    ns["ot_sync"] = lambda: None
    tc.cat = lambda vs: V([y for v in vs for y in v.x])
    build = lambda: ns["ot_build"](None, [-1], ctx, 10, B)
    caches = [None, build()] + [ns["ot_merge"](build(), q) for q in (32, 131)] + [ns["ot_merge"](ns["ot_merge"](build(), 32), 131)]
    assert len(caches[-1]) == 1 and caches[-1][0][0] == n
    for cache in caches:
        b, db = ns["ot_oprm"](None, None, [-1], ctx, [], 10, B, 20, cache)
        assert a == b and da["chosen"] == db["chosen"], (seed, a, b)
print("batched and cached OPRM choose like oprm_f on 300 random cases")

# 3. stage_short vs stage_fair on real questions with a fake reader
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("fla-hub/RWKV7-G1j-7.2B-20260831", trust_remote_code=True)
rows = []
def fake_first(m, q, st):
    s = tok.decode(st); return (tok.decode(q), s), None, (hash(s) % 1000) / 100, 5
def fake_decode(m, t, h, p, n):
    q, s = h
    return " Who is it?\n2. Where was #1 born?\n\nQuestion" if "Simple questions:" in s else f" {s.split()[-1] if s.split() else 'x'} {len(s)}\n"
ns.update(prefill=lambda m, ids, e, r: (ids[:e], None), of_first=fake_first, of_decode=fake_decode,
          of_prompt=lambda t, q, idk: ([], ns["R"].enc(t, f"Question: {q}{' E' if idk else ''}\nAnswer:")), log=lambda c, ev, **r: rows.append((ev, r)),
          oprm_f=lambda *a: ("x", {"chosen": 0, "spans": [(0, 1)], "n_error": 0}))
for s in ("stage_fair", "stage_short"):
    ns[s](types.SimpleNamespace(model=None, tok=tok, fair={"samples": [400, 402], "length": 20000}, short={"samples": [400, 402], "length": 20000}))
A = {r["sample"]: r for e, r in rows if e == "fair_row"}; S = [r for e, r in rows if e == "short_row"]
assert len(A) == len(S) == 2
for r in S:
    a = A[r["sample"]]
    assert r["auto_subs"] == a["auto_subs"] and r["auto_sb_raws"] == a["auto_sb_out"] and r["auto_sb"] == a["auto_sb"]
    assert r["sb_once_out"] == a["sb_once_out"] == r["sb_multi_raws"][0] and r["sb_once_tokens"] == a["sb_once_tokens"]
    assert len(r["sb_multi_raws"]) == len(r["auto_subs"]) == 2 and len(set(r["sb_multi_raws"])) == 2
    assert r["sb_multi_out"] == r["sb_multi_raws"][min(range(2), key=lambda i: r["sb_multi_ents"][i])]
    assert 800 < r["sb_multi_tokens"] <= 1600 and r["sb_multi_err_tokens"] == r["sb_multi_tokens"]
sp = [(i * 50, i * 50 + 49) for i in range(60)]; o = list(range(60)); random.Random(1).shuffle(o)
g = ns["sh_groups"](o, sp, 800, 1, 3)
assert g[0] == ns["ob_fill"](o, sp, 800, 1) and len({x for y in g for x in y}) == sum(map(len, g)) == 48
print("ALL ROUND 31 TESTS PASSED")
