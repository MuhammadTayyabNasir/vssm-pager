"""Round 14 local check (no torch / GPU): runs the pure-Python parts of big_pager_rwkv7.py's new code with the real
RWKV-7 tokenizer - ruler_sample / ruler_score, the qa5 branch of babi_prompt, and the gather link-word rule.
Functions are pulled out of the source with ast, so the file is tested as written."""
import ast
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from transformers import AutoTokenizer

SRC = Path(__file__).resolve().parents[2] / "src" / "big_pager_rwkv7.py"
tree = ast.parse(SRC.read_text(encoding="utf-8"))
want = {"mf_notes2", "gold_variants", "babi_perturb", "babi_unperturb", "babi_chain", "ga_rule", "mf_notes", "ruler_sample", "ruler_score", "babi_prompt", "auto_ents", "bm25_terms", "babi_ok", "_sentences"}
want_vars = {"RU_ADJ", "RU_NOUN", "RU_INSTR", "BABI_INSTR", "BABI_INSTR_QA5", "BABI_INSTR_QA4", "QA4_DIRS", "NAMES", "P_ADJ", "P_ROOMS", "_MOVE", "_GET", "_DROP", "CAP_STOP", "BM25_STOP", "RU_DEFAULT"}
nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in want)
         or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in want_vars for t in n.targets))]
tok = AutoTokenizer.from_pretrained("fla-hub/rwkv7-7.2B-g0", trust_remote_code=True)
R = SimpleNamespace(enc=lambda t, s: t(s, add_special_tokens=False)["input_ids"], prefix=lambda t: [])
g = {"R": R, "re": re}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SRC), "exec"), g)
fails = 0


def check(cond, msg):
    global fails
    print(("ok   " if cond else "FAIL ") + msg)
    fails += not cond


# --- RULER samples on a synthetic book (no PG19 download needed locally)
text = " ".join(f"The old man walked to the river on day {i}. He saw a boat and a bird near the mill." for i in range(900))
hay = R.enc(tok, text)
for task in ("mk", "mv", "mq"):
    for j in range(3):
        rng = random.Random(14 * 100003 + j * 7 + ["mk", "mv", "mq"].index(task))
        pre, body, q, answers, spans, asked = g["ruler_sample"](tok, hay, task, 16384, rng)
        n_need = 4
        check(len(spans) == n_need, f"{task}#{j}: {len(spans)} needles")
        check(len(answers) == (1 if task == "mk" else 4), f"{task}#{j}: {len(answers)} answers")
        check(abs(len(pre) + len(body) + len(q) - 16384) <= 2, f"{task}#{j}: length {len(pre) + len(body) + len(q)}")
        nd_txt = [tok.decode(body[s:e]) for s, e in spans]
        check(all("special magic numbers for" in t for t in nd_txt), f"{task}#{j}: needle spans decode to needles")
        check(all(any(a in t for t in nd_txt) for a in answers), f"{task}#{j}: every answer is in a needle span")
        qt = tok.decode(q)
        check(all(k in qt for k in asked), f"{task}#{j}: question names the asked keys")
        # needles start right after a sentence end
        check(all(s == 0 or any(c in tok.decode([body[s - 1]]) for c in ".!?") for s, _ in spans),
              f"{task}#{j}: needles start after a sentence end")
        sid, starts, ends = g["_sentences"](tok, body)
        check(all(starts.count(s) == 1 for s, _ in spans), f"{task}#{j}: needle starts a sentence")
        if j == 0:
            print("     Q:", qt.strip()[:160], "| A:", answers)
check(g["ruler_score"]("1234567, 7654321 and 1111111", ["1234567", "7654321", "2222222", "1111111"]) == 0.75,
      "ruler_score partial")

# --- gather link words on toy notes: needles must outrank filler
pre, body, q, answers, spans, asked = g["ruler_sample"](tok, hay, "mq", 16384, random.Random(5))
notes = [tok.decode(body[s:e]) for s, e in spans] + [f"The old man walked to the river on day {i}." for i in range(60)]
qs = tok.decode(q)
words = [set(g["bm25_terms"](t)) for t in notes]
dfw = {}
for w_ in words:
    for w in w_:
        dfw[w] = dfw.get(w, 0) + 1
link = {w for w in g["bm25_terms"](qs) if 0 < dfw.get(w, 0) <= 0.3 * len(notes)}
linked = sorted([i for i in range(len(notes)) if words[i] & link], key=lambda i: (-len(words[i] & link), -i))
check(set(linked[:4]) == {0, 1, 2, 3}, f"gather: needles rank first (link words {sorted(link)})")

# --- babi_prompt: qa1-3 unchanged, qa5 new branch
row2 = {"question": "Where is the football?", "input": "Mary got the football there. Mary went to the kitchen."}
row3 = {"question": "Where was the apple before the hallway?", "input": "x."}
row5 = {"question": "Who gave the milk to Jeff?", "input": "Fred gave the milk to Jeff."}
_, _, q2 = g["babi_prompt"](tok, row2)
_, _, q3 = g["babi_prompt"](tok, row3)
p5, _, q5 = g["babi_prompt"](tok, row5)
check(tok.decode(q2).endswith("Answer: The football is in the"), "qa2 prompt unchanged: " + repr(tok.decode(q2)[-40:]))
check(tok.decode(q3).endswith("Answer: It is in the"), "qa3 prompt unchanged: " + repr(tok.decode(q3)[-30:]))
check(tok.decode(q5).endswith("Answer:") and "giving objects" in tok.decode(p5), "qa5 prompt: " + repr(tok.decode(q5)[-40:]))
check(g["babi_ok"](" Fred.", "Fred") == 1 and g["babi_ok"](" the milk", "milk") == 1, "babi_ok on qa5 answers")

# --- Round 16: qa1 unchanged ("Where is Mary?"), qa4 new branch, qa5 untouched
row1 = {"question": "Where is Mary?", "input": "Mary went to the kitchen."}
row4a = {"question": "What is the kitchen east of?", "input": "The kitchen is east of the hallway."}
row4b = {"question": "What is north of the bedroom?", "input": "The garden is north of the bedroom."}
_, _, q1 = g["babi_prompt"](tok, row1)
p4, _, q4 = g["babi_prompt"](tok, row4a)
p4b, _, q4b = g["babi_prompt"](tok, row4b)
check(tok.decode(q1).endswith("Answer: Mary is in the"), "qa1 prompt: " + repr(tok.decode(q1)[-30:]))
check(tok.decode(q4).endswith("Answer:") and "rooms are placed" in tok.decode(p4), "qa4 prompt a: " + repr(tok.decode(q4)[-45:]))
check("rooms are placed" in tok.decode(p4b), "qa4 prompt b")
check("giving objects" in tok.decode(p5) and "rooms" not in tok.decode(p5), "qa5 still gets the qa5 instruction")
check(g["babi_ok"](" The hallway.", "hallway") == 1, "babi_ok on qa4 answer")

# --- Round 17: ga_rule / mf_notes on a toy bAbI-like book
story = []
for i in range(120):
    story.append(f"The old man walked to the river on day {i}.")
    if i == 30:
        story.append("Mary picked up the apple there.")
    if i == 60:
        story.append("Mary went to the kitchen.")
    if i == 90:
        story.append("Mary travelled to the garden.")
bt = R.enc(tok, " ".join(story))
_, st_, en_ = g["_sentences"](tok, bt)
mfn = g["mf_notes"](tok, bt, st_, en_, 128, 2, 64, 0.3)
check(len(mfn) > 0 and all(n["e"] - n["s"] <= 64 for n in mfn), f"mf_notes: {len(mfn)} notes, <= 64 tokens")
txt = " | ".join(n["text"] for n in mfn)
check(sum(k in txt for k in ("apple there", "the kitchen", "the garden")) >= 2, "mf_notes keeps the rare fact sentences")
tn = [{"s": i, "e": i + 1, **dict(zip(("caps", "things"), g["auto_ents"](t)))} for i, t in
      enumerate(["Mary picked up the apple there.", "Mary went to the kitchen.", "The old man walked to the river.",
                 "Mary travelled to the garden.", "John went to the hallway."])]
k1 = g["ga_rule"](tn, "Where is the apple?", "apple", [], 3, 16)
k2 = g["ga_rule"](tn, "Where is the apple?", "apple", [], 3, 16, expand=False)
check(k1 == [0, 1, 3] and k2 == [0], f"ga_rule expand {k1} / direct {k2}")

# --- Round 17b: babi_chain (gold chain by simulating the facts)
facts = [(0, "Mary went to the kitchen."), (1, "John moved to the garden."), (2, "Mary picked up the apple there."),
         (3, "Mary travelled to the hallway."), (4, "Daniel went to the office."), (5, "Mary journeyed to the bedroom.")]
c2 = g["babi_chain"](facts, "Where is the apple?", "bedroom")
check(c2 is not None and c2[0] == [2, 5] and c2[1] == [2], f"babi_chain qa2: {c2}")
c3 = g["babi_chain"](facts, "Where was the apple before the bedroom?", "hallway")
check(c3 is not None and c3[0] == [2, 3, 5] and c3[2] == "hallway", f"babi_chain qa3: {c3}")
check(g["babi_chain"](facts, "Where is the apple?", "garden") is None, "babi_chain rejects a chain that disagrees with the target")
f2 = facts + [(6, "Mary dropped the apple."), (7, "Mary went to the garden.")]
c4 = g["babi_chain"](f2, "Where is the apple?", "bedroom")
check(c4 is not None and c4[0] == [2, 5], f"babi_chain after a drop the object stays: {c4}")
f3 = [(0, "Sandra grabbed the milk there."), (1, "Sandra went to the office.")]
c5 = g["babi_chain"](f3, "Where is the milk?", "office")
check(c5 is not None and c5[0] == [0, 1], f"babi_chain get before any move: {c5}")
# --- Round 18: perturbations keep the gold chain recoverable and the answer unchanged
row = {"input": "Mary went to the kitchen. The man slept. Mary picked up the apple there. Mary travelled to the hallway. "
                 + "It rained. " * 40 + "Mary journeyed to the bedroom.", "question": "Where is the apple?", "target": "bedroom"}
for kind in ("lower", "adj", "para", "distract"):
    pr = g["babi_perturb"](row, kind, 3)
    sents = [x.strip() + "." for x in pr["input"].split(".") if x.strip()]
    fx = [(k, g["babi_unperturb"](t)) for k, t in enumerate(sents)]
    fx = [(k, t) for k, t in fx if any(n in t for n in g["NAMES"])]
    ch = g["babi_chain"](fx, row["question"], row["target"])
    check(ch is not None and ch[2] == "bedroom", f"perturb {kind}: chain {ch} | q={pr['question']!r}")
pl = g["babi_perturb"](row, "lower", 0)
check("Mary" not in pl["input"] and "mary went" in pl["input"], "lower removes capitals")
check("the red apple" in g["babi_perturb"](row, "adj", 0)["input"], "adj adds adjective")
check(g["babi_perturb"](row, "para", 0)["question"] == "Where can the apple be found?", "para rewrites question")
pd = g["babi_perturb"](row, "distract", 0)
check(pd["input"].count(". ") > row["input"].count(". "), "distract inserts sentences")
pq3 = g["babi_perturb"]({"input": "x.", "question": "Where was the apple before the hallway?", "target": "t"}, "para", 0)
check(pq3["question"] == "Where was the apple right before the hallway?", "para qa3")
# --- Round 17c: native-shaped model-free writer and gold readers that can fail
for rank in ("idf", "rand"):
    m2 = g["mf_notes2"](tok, bt, st_, en_, 128, 2, 64, 0.3, rank=rank, seed=1)
    nch = len(bt) // 128
    avg = sum(n["e"] - n["s"] for n in m2) / max(1, len(m2))
    check(len(m2) <= 2 * nch and len(m2) >= nch and all(n["e"] - n["s"] <= 64 for n in m2),
          f"mf_notes2 {rank}: {len(m2)} notes for {nch} chunks, <= 64 tokens")
    check(avg >= 20, f"mf_notes2 {rank}: notes are native-sized (avg {avg:.1f} tokens; old mf_notes avg "
                     f"{sum(n['e'] - n['s'] for n in mfn) / max(1, len(mfn)):.1f})")
    check(len({(n["s"]) for n in m2}) == len(m2) and all(a["e"] <= b["s"] for a, b in zip(m2, m2[1:])),
          f"mf_notes2 {rank}: notes do not overlap")
fx = facts + [(6, "Sandra went to the garden."), (7, "John travelled to the kitchen.")]
c3b = g["babi_chain"](fx, "Where was the apple before the bedroom?", "hallway")
gv = g["gold_variants"](fx, c3b[0], c3b[1], "hallway")
check(gv["gold"] == [2, 3, 5] and gv["gold_m1"] == [3, 5], f"gold_variants gold/m1 {gv['gold']} {gv['gold_m1']}")
check(gv.get("gold_mans") == [2, 5], f"gold_mans drops the move into the answer room: {gv.get('gold_mans')}")
check(gv["gold_d"] == [0, 1, 2, 3, 4, 5] and gv["gold_d_m1"] == [0, 1, 3, 4, 5], f"gold_d {gv['gold_d']} / gold_d_m1 {gv['gold_d_m1']}")
gv2 = g["gold_variants"](facts, c2[0], c2[1], "bedroom")
check(gv2.get("gold_mans") == [2] and gv2["gold_d"] == [0, 1, 2, 3, 4, 5], f"gold_variants qa2 {gv2}")
print("FAILURES (all):", fails)
sys.exit(int(fails > 0))
