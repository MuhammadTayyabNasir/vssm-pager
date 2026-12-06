You are a strict Reviewer 2 checking NOVELTY only, for the paper draft paper/main.tex ("Remember the Words, Not the State"). Read paper/main.tex (abstract, intro claims, related work, method). Read REFERENCES.md and related_closest_2026-11-23.md for what the authors already know. Do not read the code.

Use web search to look for prior work published up to now (2026) that already does any of:
(a) training-free long-context memory for a frozen RECURRENT / linear-attention LM (RWKV, Mamba, DeltaNet, GLA) that stores raw TEXT spans and re-reads selected spans from an empty / reset state;
(b) entity/name-link or co-occurrence graphs over sentences for multi-hop retrieval without an LLM, NER or embeddings, compared with BM25 at matched tokens;
(c) papers showing sentence-level retrieval beats model-written notes/summaries (NoteBank-style) for multi-hop;
(d) any paper citing NoteBank (arXiv 2610.15715) or OPRM that extends them to multi-hop.
Search for at least: NoteBank follow-ups, "Contract Memory Compiler", TIGRAG, MaSRead, HyperAddress, JRT/"just read twice", "re-read" recurrent LLM, BABILong multi-hop retrieval RWKV, sentence graph multi-hop BM25 baseline.

Write (under 700 words):
1. For each of the three claims in the intro: NOVEL / PARTLY ANTICIPATED / ANTICIPATED, with the closest papers (title, arXiv id or venue, year) and what exactly overlaps.
2. Papers the authors must cite that are missing from REFERENCES.md (with ids).
3. Any sentence in the draft that overstates novelty, quoted, with a corrected wording.
Be precise; do not invent citations: give only papers you actually found, with links.
