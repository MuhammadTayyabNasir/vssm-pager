# Hostile audit, 2026-12-26

Target: Round 30 headline (BABILong-1k 128K, n=250: sg16 0.656 vs OPRM as published 0.252), the paper numbers around
it, and the MuSiQue split-the-question result. No GPU or Kaggle runs; no paper or code edits.

## Verdict

No label leakage and no scoring or arithmetic error that creates the gap. The raw rows give the reported numbers.
But the headline is a system-against-system comparison with a large uncontrolled difference (prompt and answer
prefix), on a task family where a one-chunk method cannot work and where the name-link rule exploits bAbI's shape.
It should not be read as "the selection method is 2.6 times better than OPRM". Score: 4/10 as a claim of a better
method on long context; the arithmetic itself is sound.

## Checked and found correct

- `tools/stats/stats_r30.py` output matches the raw rows: per task OPRM .08/.02/.04/.42/.70, sg16 .80/.50/.46/.60/.92,
  sb_fill .62/.46/.30/.56/.72, question-only .14/0/.02/0/0; pooled +107/-6. Both paper tables agree with these.
- "Target anywhere in OPRM's output" recomputed: 63/250, the same as the primary scorer. With the 3-word scorer sg16
  still wins every task (37/0, 25/0, 23/1, 14/4, 12/1). The gap is not a scoring artefact.
- `sent_select` (src/big_pager_rwkv7.py:1382) sees only the sentences and the question. No answer, supporting-fact
  label or task id enters the selection. CAP_STOP is a generic word list.
- `oprm_f` (3599) and `of_select` (3590): 1K cuts, last chunk padded, each chunk from an empty state, first-token
  Error filter, lowest first-token entropy, 20 tokens. This agrees with the earlier code-against-authors review
  (docs/review/review_r25_oprmf.md) and the LongBench reproduction (Round 25A). The authors' repository was not
  fetched again for this audit.
- The short paper's compressed BABILong table recomputes from the full paper's per-task tables.

## Problems, ranked

### 1. Different prompts, with an answer prefix only for our arms. CONFIRMED (effect size SUSPECTED)

- sg16, sb_fill and question-only use `babi_prompt` (658-682): a task-specific instruction, "use the latest
  location", and for qa1/qa2 the forced prefix "Answer: Mary is in the" ("It is in the" for qa3). The next word
  can hardly be anything but a room.
- OPRM uses the generic LongBench prompt (3517-3529, 4491): "passages", an Error instruction, no prefix.
- OPRM names any of the possible answers on only 15/50 (qa1), 1/50 (qa2), 4/50 (qa3) outputs. The rest is novel
  text, "Error", "<think>" and similar. Question-only with our prompt already scores 0.14 on qa1.
- The paper does not say this in the Round 30 section (main.tex around line 281-300) or in main_short. The Round 30
  plan calls it "disclosed"; the only disclosure found is for the question-splitting comparison.
- Our own OPRM variant with our prompt, same dataset family, other questions (Round 22): .28/.00/.20/.44/.44,
  against published .08/.02/.04/.42/.70.

Estimated effect of the single most important missing control (OPRM 1K with the sg16 prompt): OPRM about 0.30-0.40
pooled, so the gap goes from 0.40 to about 0.26-0.36. Basis: per-task best of Rounds 22 and 30 gives 0.33; adding the
best values of Rounds 15/21 gives 0.40. These are other questions and small n. sg16 would very likely still win.

Cheapest experiment: a 2x2 on the same 250. (a) sg16 spans read with the OPRM prompt (spans are logged in `sel`,
under 1 GPU-h). (b) OPRM 1K with `babi_prompt` (about 16 GPU-h, or 20 questions per task first).

### 2. The baseline reads one 1K chunk; the tasks need facts spread over 128K. CONFIRMED

- qa2/qa3 need two or three facts from different places: OPRM scores 0.02/0.04.
- Where does it fail? The 128K text is not cached locally, so this uses a proxy: the logged sg16 spans of 9 tokens or
  less (mostly fact sentences). Chosen chunk holds at least one such span (by chance in brackets): qa1 16/50 (1.0),
  qa2 14/50 (1.7), qa3 5/50 (2.5), qa4 32/50 (0.7), qa5 43/50 (2.7). It holds the last one: qa1 6, qa2 5, qa3 3,
  qa4 18, qa5 12.
- So chunk selection works far above chance. It fails mainly because one chunk rarely holds the needed or latest
  facts (qa1-qa3). Where one fact is enough, reading is reasonable: given a fact chunk, qa5 33/43 and qa4 19/32
  correct; otherwise 2/7 and 2/18.
- No multi-chunk OPRM control (their top-ranked-chunks-together pass) was run on BABILong.

Cheapest experiment: top-3 or top-8 OPRM chunks read together with the same prompt as sg16, 250 questions
(about 16 GPU-h; the chunk pass can be shared with 1b). Also a CPU-only check of which chunks hold the true facts,
which needs the 128K split downloaded.

### 3. The Error filter is bypassed on BABILong. CONFIRMED (effect on accuracy SUSPECTED)

- The filter checks only the first token. 53/250 final answers still contain "error"; 43/250 begin with "Response"
  (the prompt ends "Answer: \n\nResponse:" and the model repeats it, then says Error). Not every chunk said Error on
  any question, so these chunks passed the filter and then won on entropy.
- On MuSiQue the same happens rarely (5/400 begin with "Response").
- This is the method as written, not a coding error, but the baseline is visibly malfunctioning on this input.

Cheapest experiment: log every kept chunk's text (decode="kept") on 50 questions and drop those containing "Error".

### 4. What the gain is made of. CONFIRMED

- Removing the filler with plain keyword search: OPRM 0.25 to sb_fill 0.53 (about +0.28, prompt effect included).
- The capital-letter rule on top: sb_fill 0.53 to sg16 0.66 (+0.12), at about 70 against 800 tokens.
- That +0.12 is not all "names": Round 30 has no equal-token keyword arm (sb_m16). In earlier rounds sb_m16 scored
  .94/.64/.82 on qa1/qa4/qa5 against sg16 .80/.66/.88, so on the lookup tasks name links add nothing. The rule's own
  contribution is on qa2/qa3 (held-out +0.38/+0.32 against sb_m16).
- bAbI regularity: on qa5 the sg16 selection is almost only the facts (about 347 of 415 spans are 9 tokens or less,
  mean 73 tokens, answer present 50/50). Short sentences made of capitalised names are exactly the inserted facts.
  With lower-cased names qa3 falls from 0.47 to 0.11.
- When the answer is not in the sg16 selection it is right on 1 of 51 cases, so no lucky-guess inflation there.

Cheapest experiment: add sb_m16 to the Round 30 questions (under 1 GPU-h).

### 5. A limitation in the full paper is now false. CONFIRMED

main.tex line 459: OPRM "is run without its error filter, with our prompt and with no cache in all BABILong results".
Round 30 ran the filter and the authors' prompt on BABILong.

### 6. MuSiQue "split beats OPRM". Numbers CONFIRMED, conclusions overreach

- Raw script output matches: 27.3 vs 21.6 F1, p=0.0136. But the registered interval starts at +0.004 and exact match
  is 45/35, p=0.31.
- One search without the split ties OPRM (21.9 vs 21.6). The whole gain is the split, and OPRM was never given the
  split. "OPRM run per step" is the missing control. Round 31 tested short reads over keyword results, not this.
- Speed: "19 s instead of 230 s" compares with OPRM reading chunks one by one. The paper's own timing has
  stored-state OPRM at 15 s per question (after 112 s per book) against 17 s for the split. The short abstract and
  intro omit this. For many questions per book or a fair cache, "faster" does not hold without early stop.
- The books are padded and shuffled Wikipedia paragraphs, which favours keyword search (the paper says so).
- One model, one 4-shot prompt, one benchmark.

Cheapest experiment: OPRM per step with the model's logged sub-questions and stored chunk states, first 100 of the
Round 29 questions (roughly 5 GPU-h from the Round 31 timings; check before launch).

### 7. The short paper's compressed table shows a weak OPRM setting. CONFIRMED

It lists "OPRM 8K (our variant)" (.10 bridge, .33 lookup). The full paper's own sweep shows 2K is much better on
qa3-qa5 (.25/.45/.55 against .15/.15/.35, n=20). Show the best size, or drop the row.

## Claims to tone down

- Short abstract: "0.66 against 0.25 for OPRM as published". Add: synthetic bAbI only, different prompts (ours with
  task instruction and answer prefix), OPRM's single chunk cannot combine facts, rule needs capitalised names.
- Short abstract and intro, main claim 4: "at 19 s instead of 230 s", "faster per question", "a twelfth of its time".
  Add "with chunks read one at a time; stored chunk states cost 15 s per question".
- "Beats OPRM as published on MuSiQue": say token F1 only, small margin, OPRM not given the split.
- Full paper, Round 30 section: "not an artefact of scoring" is true, but say nothing yet rules out the prompt.

## Not verified

- The 128K text was not available offline, so true fact positions per chunk were not checked (proxy used above).
- No GPU reruns. Rounds before 29 other than the values quoted from the paper's tables were not recomputed.
