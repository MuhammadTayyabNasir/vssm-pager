# Our paper, explained simply (6 December 2026, version 2)

*"Remember the Words, Not the State". This version answers four questions:*
1. *What did we do at every stage, from the very first one?*
2. *How do we compare with existing techniques and papers?*
3. *Is it a win or a failure?*
4. *Does anything do the same job better, with the same budget or a bigger one?*

---

## 0. The problem in one story

A friend reads a **very long book** (128,000 words). They don't keep the words. They keep **one small blurry mental picture** that changes with every sentence. At the end you ask:

> "Where was the apple before the kitchen?"

The answer was on page 40, and by now it has been painted over. Your friend guesses.

That friend is our model, **RWKV-7 (7.2 billion parameters)**, a "recurrent" model. Recurrent models are fast and cheap because they keep only that small picture (the "state"). The price is that they forget.

**Our rule for ourselves:** no training. The model stays frozen; we only change how we feed it text.

**The test is BABILong.** Tiny facts ("John picked up the apple. John went to the garden.") are hidden inside a huge old novel, and then a question is asked.
- **qa1** = 1 fact needed (easy)
- **qa2** = 2 facts chained (apple → John → garden)
- **qa3** = 3 facts chained (hardest)
- **qa4** = room directions
- **qa5** = who gave what to whom

A score of 0.40 means 40 out of 100 questions right.

---

## 1. Every stage, from the start

### Stage 1: "Take photos of the mental picture" (October to Nov 16)

**Idea:** while reading, save **photos (snapshots) of the model's memory** every few pages, and mix them back in when the question comes.

| Step | What we did | Easy example | Result |
|---|---|---|---|
| Pilot (Oct) | Photo idea on a tiny model we trained ourselves | A toy version, to check the idea isn't silly | ✅ Helped recall; toy-sized only |
| Model screen (Nov 6) | Tried 3 real models to find one that forgets "cleanly" | Like testing 3 students to see who forgets but doesn't panic | RWKV-7 7.2B chosen; DeltaNet 2.7B breaks after 8K words |
| Gated DeltaNet 1.3B | Photo idea on a real small model | Find one secret number hidden in 16K words ("passkey") | ✅ **0.20 → 1.00** |
| Steps 0–3e (RWKV-7, 128K) | Photo idea on our big model, with smart "gates" deciding when to use a photo | Find the secret number in 128K words | ✅ **0.175 → 0.775**, and 0.70 on 40 brand-new tests. Normal reading not harmed |
| **Round 4** | Compared with **OPRM** (an existing method, COLM 2025) | Same secret-number test, plus real BABILong questions | ❌ **OPRM gets 1.00.** On BABILong our photos gave **no gain** (0.02–0.08 vs 0.04) |
| Round 5 | Photos + OPRM together; "rewind" | Help OPRM with our photos | ❌ No better than OPRM alone |
| Round 6 | Let the model copy the important sentences itself | "Underline the important lines, then answer" | ❌ The model can't find the right lines |

**Lesson:** a photo of a messy desk doesn't let you read a letter buried in the pile. **You need the words themselves.** So we changed direction.

### Stage 2: "Keep the words: sticky notes plus a fresh mind" (Nov 17 to 30)

**Idea:**
1. While reading, the model copies a few short pieces of text it finds important. These are **sticky notes**. This is how **NoteBank**, an existing paper, does it.
2. At the question, **pick a few notes** and let the model read them with a **fresh, empty mind**.

**Our way of picking notes is the "name-link rule".** For "Where was the apple before the kitchen?":
1. Find notes saying **"the apple"** → "John picked up the apple."
2. That note names **John**, so also grab John's latest notes → "John went to the garden."
3. Read only these → answer **garden**.

It is a detective following a trail of names.

| Round | What we did | Result |
|---|---|---|
| 7 | First name-link version, on 32K-word books | ✅ Beats NoteBank on qa2/qa3 |
| 7b–f | Made it automatic: any **Capitalised Word** counts as a name (**graph_auto**) | ✅ Works as well as the hand-made version |
| 8a | More questions (100 per task at 32K) | ✅ Beats NoteBank clearly; beats OPRM on qa2 |
| 8b | A second benchmark, **MemoryAgentBench** (NoteBank's own) | ✅ One-fact questions: 0.48 vs OPRM 0.27. ❌ Multi-fact: **everyone scores ~0**, including us |
| 8c | Smaller RWKV-7 (2.9B) | Same order of winners, but too few questions to be sure |
| 8d | A "smarter" time rule | ❌ Worse |
| 8e | A weaker reader model (DeltaNet 1.3B) | ❌ Too weak to use notes at all |
| 9 and 11 | qa3 and qa2 at full 128K, 100 questions | ✅ **qa3 0.27 vs OPRM 0.14; qa2 0.18 vs OPRM 0.05** |
| 10 | Links chosen by the model's internal features instead of names | ❌ Worse than simple names |
| 12/13 | A different model family (Mamba-2, Codestral 7B) | ✅ Beats OPRM on qa3. ❌ qa2 at the floor |
| 14 | RULER (another benchmark) and qa5 | ✅ Fresh-mind reading beats OPRM. The name rule only **ties** keyword search there |
| 15 | **Cost** | ✅ **2.7 seconds per question vs OPRM's 135 seconds** |
| 16 | qa1 and qa4 | ❌ On qa1 plain **keyword search beats us**; qa4 is a tie |

### Stage 3: "Which part really works?" (Dec 1–6, the strict review)

Codex, playing a harsh reviewer, said: *"You changed many things at once. Prove which piece gives the gain."* So we ran **controls**: remove one ingredient and see if the cake still rises.

| Round | Question | Result |
|---|---|---|
| 17 | Do the model's own **first note suggestions** (the "seed") help? | ❌ **No gain detected** |
| 17 | What if we skip notes and search **every sentence** with plain **keyword search** (BM25)? | 😮 **Keyword search over sentences beat our graph over notes** |
| 17 | Why? Do the picked notes even contain the needed facts? | 😮 The full chain was in our picked notes only **11–14%** of the time. The model's note-writer drops most facts |
| 17c | Is the model's note-writer better than a simple rule-based writer? | Only on **qa2** |
| 17c | **Gold test:** hand the model ONLY the perfect facts | ✅ **0.97–1.00**. The model CAN reason; **finding** the facts is the hard part |
| 17c | Remove one fact from the perfect chain | ❌ Drops to 0.04–0.14, so **every link is needed** |
| **17d** | **New idea:** run the name-link rule over **all sentences**, not over the model's notes | 🎉 **0.47 vs 0.14 (qa3), 0.50 vs 0.19 (qa2)** against keyword search reading the same number of words, using only ~50–75 words |
| **17e** | Was 17d luck? We tested it on **100 brand-new questions** per task, with the test rules written down first | 🎉 **Confirmed: 0.41 vs 0.09 (qa3), 0.57 vs 0.19 (qa2)** |
| 17e | Names written in **lowercase** ("mary") | ❌ **Our rule breaks** (0.11 and 0.05). Keyword search doesn't care (0.34 and 0.40) |
| 18 | Other disguises: "the red apple", reworded question, fake sentences with the same names | ✅ Survives rewording and fakes (keyword search gets hurt by those). ❌ Breaks on lowercase |
| **19 (waiting for GPU)** | Last checks: fresh-mind effect on qa2/qa3, where facts get lost, the skipped last page, speed | ⏳ ~9–11 GPU-hours |

---

## 2. Head-to-head: us vs existing techniques

### 2a. Methods we actually ran ourselves (same frozen model, same questions, BABILong 128K)

Scores are out of 1.00. "Words read" means how much text the model reads at question time.

| Method | Where it comes from | qa2 | qa3 | qa5 | qa1 | qa4 | Words read per question |
|---|---|---|---|---|---|---|---|
| Base (model reads the book once, then answers) | the plain model | 0.05 | 0.02 | 0.04 | 0.04 | 0.00 | 0 extra |
| **NoteBank** (notes pushed into the old messy mind) | NoteBank paper, 2026 | 0.04 | 0.02 | 0.11 | 0.24 | 0.02 | ~250 |
| NoteBank, but notes read with a fresh mind | NoteBank's own variant | not yet (Round 19) | not yet | 0.40 | 0.36 | 0.22 | ~250 |
| **OPRM** (re-read the whole book in 8K pieces) | Ben-Kish et al., COLM 2025 | 0.05 | 0.14 | 0.30 | 0.46 | 0.24 | **128,000** (the whole book, every question) |
| Keyword search (BM25+PRF) over notes | classic search (1990s) | 0.10 | 0.15 | **0.58** | **0.52** | **0.44** | ~400 |
| Our graph over notes (graph_auto) | us, Stage 2 | 0.18 | 0.27 | 0.53 | 0.30 | 0.36 | ~400 |
| Keyword search over **all sentences** (800 words) | classic search, used on BABILong qa1 by the BABILong paper | 0.40 | 0.37 | – | – | – | 800 |
| **Our name links over sentences (sg16)** | us, Stage 3 | 0.50 | **0.47** | – | – | – | **~50–75** |
| Our name links + filler (sgfill) | us, Stage 3 | **0.60** | 0.35 | – | – | – | ~170–350 |
| **Perfect facts only (gold, the ceiling)** | – | 1.00 | 0.97 | – | – | – | ~30 |

*The new-question test (Round 17e) gave similar numbers: sg16 0.57 / 0.41 vs keyword search 0.46 / 0.24 at 800 words.*

**How to read this table:**
- On the **chain tasks (qa2, qa3)**, our sentence method is the **best of everything we tested**, and it reads the **fewest words**: about 1,700× fewer than OPRM.
- On **qa1, qa4 and qa5**, plain **keyword search** is as good as or better than our graph. Our sentence method **was not run** on those tasks, so that is an open hole.
- We are still far from the **ceiling** (0.97–1.00). Finding the facts is still the weak step.

### 2b. Methods from other papers that we did NOT run (they need training or a different kind of model)

| Technique | Paper | What it needs | How it compares |
|---|---|---|---|
| **Trained multi-step retriever** + small Transformer reader | S2LMR (Hu & Ji, Nov 2026) | Training a retriever on labelled data | **Much better:** they report qa3 fact accuracy above 0.95, even at 10 million words. It solves BABILong, but needs training data and a different kind of model |
| **Trained memory model** (1.4B) with fact labels | ImReasoner (Ko et al., ACL 2026) | 50+ training epochs, supporting-fact labels | **Similar to slightly better** on qa2 at 128K: about 0.51 (read from their chart, approximate) vs our 0.50–0.60. Without full labels, they drop to ~0.14–0.27 |
| RMT / Mamba trained on bAbI | BABILong paper and others | Training on the task | RMT ~0.16–0.23 on qa2 at 32K; trained Mamba ~0. We are better, with no training |
| Graph-RAG systems (HippoRAG, GraphRAG, TIGRAG) | 2024–2026 | A big Transformer reader, usually an LLM to build the graph or embeddings | Similar idea (entity graphs). Never tested with a recurrent model or on BABILong 128K, so no direct number |
| Word-chaining retrieval | QASC (2020) | – | The same "follow a word to the next sentence" idea, for science questions. We cite it as prior work |
| Big Transformer LLMs with a 128K window (GPT-4-class) | various | A huge model and much more memory per token | **Not run by us.** We have no verified number to compare, so the paper makes no claim against them |

---

## 3. So: win or failure?

**A narrow win, with honest limits.**

### ✅ Win
- Among **training-free methods on a frozen recurrent model**, our sentence + name-link method is the **best we know of on the chain tasks (qa2, qa3)**. It beats NoteBank, OPRM and keyword search.
- It is **confirmed on new questions** with a pre-registered test (p < 0.000001).
- It is **cheap**: it reads ~50–75 words per question, against OPRM's whole book.
- The first idea, "notes plus a fresh mind", is **~50× faster** than OPRM per question.

### ❌ Failure / limits
- **Our first idea (photos of memory) failed** on real questions. OPRM beat it.
- **Our original "smart" parts did nothing:** the model's own note seed added nothing, and the model's note-writer helped only on qa2. The real hero turned out to be **"use sentences + a fresh mind"**, not our clever notes.
- **Lowercase names break the method.** It only works when names have capital letters, as in bAbI's clean English.
- **Only tested on bAbI-style text.** No second, natural multi-hop dataset yet.
- **On simple tasks (qa1),** plain keyword search wins.
- **The ideas are not brand-new:** the fresh mind (NoteBank, OPRM), sentences over chunks (BABILong, LoCoMo) and word-chaining (QASC) all exist. What is new is the measurement and the confirmed comparison.

---

## 4. Is there something that does the job better?

| Budget | Better option? |
|---|---|
| **Same budget** (frozen recurrent model, no training, few words read) | **No: nothing we tested or found beats us on qa2/qa3.** On qa1/qa4/qa5, **keyword search** ties or beats our note graph; the sentence version wasn't run there |
| **More reading** (re-read the whole book, like OPRM) | **No.** OPRM reads ~1,700× more words and scores lower on qa2/qa3 |
| **Training allowed** (trained retrievers, trained memory models) | **Yes.** S2LMR (trained retriever) basically solves BABILong. ImReasoner (trained with fact labels) is about equal to slightly better on qa2. They need training data and labels; we don't |
| **A much bigger model** (GPT-4-class Transformer with a 128K window) | **Unknown.** We didn't test it and have no verified numbers. Likely strong, but far more expensive per token |

> 🧒 In short: **if you can't train and you're stuck with a fast recurrent model, our method is the best trick we know for multi-step questions. If you can train a retriever, that wins.**

---

## 5. Where the paper stands now

| Item | Status |
|---|---|
| Paper | ✅ `paper/main.pdf`, 13 pages, all numbers filled and checked against the raw files |
| Code + raw data | ✅ Private repo `MuhammadTayyabNasir/vssm-pager` |
| Novelty check | ✅ Done; the paper credits earlier work and claims only the new parts |
| Strict review | Round 1: reject → Round 2: reject (weak accept if controls hold) → **Round 3: weak accept, 4/5** |
| Fits | A focused NLP / long-context **workshop** now. A main conference would need a natural (non-bAbI) multi-hop dataset and a fix for the lowercase problem |
| Waiting | Round 19 (~9–11 GPU-hours), then strict review round 4 |

### Gaps worth closing (suggestions)
1. **Run the sentence method on qa1, qa4 and qa5** (~1.5 GPU-hours). Right now the comparison table has holes there.
2. **A second dataset with real text** (for example HotpotQA-style questions in a long haystack) and a link rule that doesn't need capital letters. This is the main thing standing between a workshop paper and a conference paper.
3. **Optional:** a bigger Transformer baseline or a trained retriever, run by us, so the "more budget" row has our own numbers.
