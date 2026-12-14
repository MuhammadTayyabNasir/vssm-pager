"""Round 24 data (plan: docs/plans/plan_round24.md). CPU only: builds src/roleprobe_data.json with the FIT/TEST
paragraphs, their token ids (original and lower-cased), silver word labels from spaCy en_core_web_sm mapped to the
first token of each word, a fixed 16,384-token deep-read prefix from the train split, and the two no-model controls
(word identity; capital rule for NAME), scored here on TEST.

Usage: python tools/stats/make_roleprobe_data.py
"""
import hashlib
import json
import random
import sys

import spacy
from datasets import load_dataset
from transformers import AutoTokenizer

import ast
from types import SimpleNamespace

SRC = "src/big_pager_rwkv7.py"     # the Round 23 helpers (mh_split / mh_pool / MH_REV), pulled out without torch
_tree = ast.parse(open(SRC, encoding="utf-8").read())
_want = {"mh_split", "mh_pool", "MH_REV"}
_nodes = [n for n in _tree.body if (isinstance(n, ast.FunctionDef) and n.name in _want)
          or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in _want for t in n.targets))]
_ns = {"random": random}
exec(compile(ast.Module(_nodes, []), SRC, "exec"), _ns)
g = SimpleNamespace(**_ns)

FIT, TEST, PREFIX = (400, 450), (450, 500), 16384
LABELS = ("NAME", "SUBJ", "OBJ", "VERB")
ENT = {"PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE"}

tok = AutoTokenizer.from_pretrained("fla-hub/rwkv7-7.2B-g0", trust_remote_code=True)
nlp = spacy.load("en_core_web_sm")
data = load_dataset("dgslibisey/MuSiQue", revision=g.MH_REV, split="validation")
order = g.mh_split(data, 23)


def paras(lo, hi):
    out = []
    for pos in range(lo, hi):
        r = data[order[pos]]
        sup = [p for p in r["paragraphs"] if p["is_supporting"]]
        non = [p for p in r["paragraphs"] if not p["is_supporting"]][:2]
        for p in sup + non:
            t = f"{p['title']}: {p['paragraph_text']}"
            if t.isascii():
                out.append({"pos": pos, "sup": bool(p["is_supporting"]), "text": t})
    seen, uniq = set(), []
    for p in out:
        if p["text"] not in seen:
            seen.add(p["text"])
            uniq.append(p)
    return uniq


def offsets(ids):
    """Character start of every token (exact for ASCII text: checked against the full decode)."""
    st, prev = [], ""
    for i in range(len(ids)):
        st.append(len(prev))
        prev = tok.decode(ids[: i + 1])
    return st, prev


def build(p):
    doc = nlp(p["text"])
    words = []
    for w in doc:
        if w.is_space or w.is_punct:
            continue
        words.append({"s": w.idx, "w": w.text, "sent0": bool(w.is_sent_start),
                      "NAME": int(w.ent_type_ in ENT), "SUBJ": int(w.dep_ in ("nsubj", "nsubjpass")),
                      "OBJ": int(w.dep_ in ("dobj", "pobj")), "VERB": int(w.pos_ == "VERB")})
    for key, text in (("orig", p["text"]), ("lower", p["text"].lower())):
        ids = tok(text, add_special_tokens=False)["input_ids"]
        st, full = offsets(ids)
        if full != text:
            return None
        lab = []
        for w in words:          # first token whose span covers the word's first character
            j = max(i for i, s in enumerate(st) if s <= w["s"])
            lab.append(j)
        if len(set(lab)) != len(lab):
            return None           # two words share a token: skip the paragraph (keeps one label per token)
        p[key] = {"ids": ids, "tok": lab}
    p["words"] = words
    return p


fit = [q for q in (build(p) for p in paras(*FIT)) if q]
fit_text = {p["text"] for p in fit}
test = [q for q in (build(p) for p in paras(*TEST)) if q and q["text"] not in fit_text]

pool = g.mh_pool(load_dataset("dgslibisey/MuSiQue", revision=g.MH_REV, split="train"))
rng, pre = random.Random(24), []
while len(pre) < PREFIX:
    t, x = pool[rng.randrange(len(pool))][:2]
    pre += tok(f"{t}: {x}\n\n", add_special_tokens=False)["input_ids"]
pre = pre[:PREFIX]


def f1(y, p):
    tp = sum(a and b for a, b in zip(y, p))
    fp = sum((not a) and b for a, b in zip(y, p))
    fn = sum(a and (not b) for a, b in zip(y, p))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


ctrl = {}
for lab in LABELS:
    vote = {}
    for p in fit:
        for w in p["words"]:
            vote.setdefault(w["w"].lower(), []).append(w[lab])
    maj = {k: int(sum(v) * 2 > len(v)) for k, v in vote.items()}
    y = [w[lab] for p in test for w in p["words"]]
    ctrl[f"word_identity_{lab}"] = round(f1(y, [maj.get(w["w"].lower(), 0) for p in test for w in p["words"]]), 4)
    ctrl[f"base_rate_{lab}"] = round(sum(y) / len(y), 4)
yn = [w["NAME"] for p in test for w in p["words"]]
ctrl["capital_rule_NAME_orig"] = round(f1(yn, [int(w["w"][:1].isupper() and not w["sent0"]) for p in test for w in p["words"]]), 4)
ctrl["capital_rule_NAME_lower"] = 0.0  # no capitals left after lower-casing

out = {"plan": "docs/plans/plan_round24.md", "fit_positions": FIT, "test_positions": TEST, "labels": LABELS,
       "spacy": f"{spacy.__version__}/{nlp.meta['version']}", "tokenizer": "fla-hub/rwkv7-7.2B-g0",
       "prefix_ids": pre, "fit": fit, "test": test, "controls": ctrl}
b = json.dumps(out, separators=(",", ":")).encode()
open("src/roleprobe_data.json", "wb").write(b)
nw = lambda S: sum(len(p["words"]) for p in S)
print(f"fit {len(fit)} paragraphs / {nw(fit)} words; test {len(test)} / {nw(test)}; prefix {len(pre)} tokens; "
      f"sha16 {hashlib.sha256(b).hexdigest()[:16]}; {len(b) / 1e6:.1f} MB")
print(json.dumps(ctrl, indent=1))
