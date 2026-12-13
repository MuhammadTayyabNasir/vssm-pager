"""Round 23 failure audit (CPU only, dataset text only; no model, no new scored run).

For each later hop of each of the 330 Round 23 test questions, take MuSiQue's decomposition: the bridge entity is
the previous hop's answer, and the hop's supporting paragraph should connect it to this hop's answer. We split the
paragraph like the selectors do (a sentence ends after . ! ? or a newline; "Title: text" is one unit, so the title
sticks to the first sentence only) and ask how the bridge entity reaches the sentence holding this hop's answer:

  same_sentence      the bridge entity is written (case-sensitively) in the answer sentence
  same_sentence_ci   only after lower-casing
  title_only         the bridge entity is (in) the paragraph title but not in the answer sentence
  other_sentence     named elsewhere in the paragraph, not in the answer sentence
  absent             not written in the paragraph at all (alias / paraphrase / implicit)
  no_answer_sent     this hop's answer string is not in the paragraph (alias mismatch)

and whether the answer sentence opens with a pronoun or a definite description ("the company", "it", "he").
Also: how many of the bridge entities have no capital letter at all.

Usage: python tools/stats/audit_r23_links.py [out.txt]
"""
import json
import re
import sys
from collections import Counter

from datasets import load_dataset

man = json.load(open("tools/stats/r23_manifest.json", encoding="utf-8"))
data = load_dataset(man["dataset"], revision=man["revision"], split=man["split"])
pos = {r["id"]: i for i, r in enumerate(data)}
test_idx = [pos[v] for v in man["test"].values()]

PRON = {"he", "she", "it", "they", "his", "her", "its", "their", "him", "them", "this", "these", "that", "those"}


def sents(text):
    out, cur = [], ""
    for ch in text:
        cur += ch
        if ch in ".!?\n":
            out.append(cur)
            cur = ""
    if cur.strip():
        out.append(cur)
    return out


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def opener(sent):
    w = re.findall(r"[A-Za-z']+", sent)
    if not w:
        return "other"
    if w[0].lower() in PRON:
        return "pronoun"
    if w[0].lower() == "the":
        return "the_X"
    return "other"


cat, open_c, hops_seen = Counter(), Counter(), Counter()
nocap, total_bridge = 0, 0
per_q_bad = 0
examples = {}
for qi in test_idx:
    r = data[qi]
    paras = {p["idx"]: p for p in r["paragraphs"]}
    dec = r["question_decomposition"]
    q_bad = False
    for k in range(1, len(dec)):
        bridge = norm(dec[k - 1]["answer"])
        ans = norm(dec[k]["answer"])
        p = paras.get(dec[k]["paragraph_support_idx"])
        if p is None or not bridge:
            cat["missing"] += 1
            continue
        total_bridge += 1
        if not re.search(r"[A-Z]", bridge):
            nocap += 1
        title, text = p["title"], p["paragraph_text"]
        unit = sents(f"{title}: {text}")
        a_s = [s for s in unit if ans.lower() in s.lower()]
        if not a_s:
            c = "no_answer_sent"
        elif any(bridge in s for s in a_s):
            c = "same_sentence"
        elif any(bridge.lower() in s.lower() for s in a_s):
            c = "same_sentence_ci"
        elif bridge.lower() in title.lower() or title.lower() in bridge.lower():
            c = "title_only"
        elif bridge.lower() in text.lower():
            c = "other_sentence"
        else:
            c = "absent"
        cat[c] += 1
        hops_seen[len(dec)] += 1
        if c not in ("same_sentence", "same_sentence_ci"):
            q_bad = True
            if a_s:
                open_c[(c, opener(a_s[0]))] += 1
            examples.setdefault(c, (r["question"], dec[k]["question"], bridge, title, a_s[0][:160] if a_s else ""))
    per_q_bad += q_bad

n = sum(v for k, v in cat.items() if k != "missing")
lines = [f"Round 23 link audit: {len(test_idx)} test questions, {n} later-hop links (missing {cat['missing']})",
         "How the bridge entity reaches the sentence that holds this hop's answer (selector sentence units):"]
for k in ["same_sentence", "same_sentence_ci", "title_only", "other_sentence", "absent", "no_answer_sent"]:
    lines.append(f"  {k:18s} {cat[k]:4d}  {cat[k] / n:.0%}")
lines.append(f"questions with at least one link not in the answer sentence: {per_q_bad}/{len(test_idx)}")
lines.append(f"bridge entities with no capital letter: {nocap}/{total_bridge} ({nocap / total_bridge:.0%})")
lines.append("answer-sentence opener when the link is not in it (category, opener): " +
             ", ".join(f"{a}/{b} {v}" for (a, b), v in sorted(open_c.items())))
lines.append("one example per category (question | sub-question | bridge | title | answer sentence):")
for k, v in examples.items():
    lines.append(f"  [{k}] " + " | ".join(v))
txt = "\n".join(lines)
print(txt)
if len(sys.argv) > 1:
    open(sys.argv[1], "w", encoding="utf-8").write(txt + "\n")
