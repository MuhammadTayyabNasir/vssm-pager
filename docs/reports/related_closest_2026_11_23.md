# Closest papers, full read (2026-11-23)

## Sun, "Entity-Memory Graph Retrieval Improves Evidence Coverage in Long-Conversation QA" (Tsinghua; arXiv 2608.27925v1, 28 Aug 2026)
- **Graph:**
  - Memory node = verbatim dialogue turn.
  - Entity nodes come from a **gpt-3.5-turbo extractor** (temperature 0.3), plus speaker links.
  - Edges: entity-memory mention edges and next/previous chronological memory edges.
- **Retrieval:**
  - Entity gate: BM25 match of question entities to entity nodes, degree-discounted.
  - Fused with dense cosine of OpenAI text-embedding-3-small: alpha 0.30 entity + beta 0.70 semantic.
  - One-hop chronological expansion (lambda 0.5), then dense backfill to top-k 25.
- **Reader:** gpt-3.5-turbo (Transformer API model). Benchmark: LoCoMo (1,986 questions, 10 conversations). No BABILong, no long-book haystack, no recurrent model.
- **Results:** evidence recall@25 79.75 -> 84.48 (+4.7 points, p=0.0002), but **final-answer F1 unchanged** (42.07 -> 42.57, not supported). "Does not establish a final-answer F1 gain."
- **How we differ:**
  1. No LLM extractor and no embedding model: entities by capitalisation + document-frequency filter, matching by exact words.
  2. Inside a pretrained recurrent LM; notes are chosen by the model's own key features (no turn segmentation given).
  3. Time is used as "latest notes per entity win" (state tracking), not just ±1 neighbour recovery.
  4. **Our gain is in final accuracy** (qa2 128K 0.22 vs 0.04, p=0.012), not only recall.
  5. Long-book haystack (32K / 128K BABILong) vs dialogue logs.
- **Reuse:** their matched-control framing (same notes, same reader, same budget, only retrieval changes) is exactly what our bm25 / graph_rand arms do. Say so.

## Ko et al., "ImReasoner: Improving Memory-based Language Models for Reasoning-in-a-Haystack Tasks" (IBM Research / Princeton; ACL 2026 long, pp. 606-622)
- Builds on MemReasoner (Ko et al. 2024) / Larimar.
- **Architecture:** sentence encoder, then a GRU for temporal order, then an episodic memory (pseudo-inverse write/read), iterative query update (hops), then a decoder.
- **ImReasoner adds:**
  - inference-time filtering (first pass keeps the nearest contexts, < 1k lines, then re-encodes order);
  - staged training (50 epochs reconstruction only, then the answer loss).
- **Trained** 1.4B model on bAbI, with or without supporting-fact supervision (0%, 1%, 100%).
- **Benchmarks:** bAbI tasks 1-2, BABILong 0-128K (task 1 and task 2 only; no qa3), BABILong-soft (in-distribution distractors).
- **BABILong task 2 numbers:** read from their Fig. 3b heat map, so approximate; check the appendix before quoting.

  | model | 32K | 64K | 128K |
  |---|---|---|---|
  | ImReasoner, 100% supporting-fact supervision | ~61% | ~55% | ~51% |
  | weaker settings / MemReasoner | ~14-27% | — | — |
  | RMT (bAbI-trained) | ~16-23% | — | — |
  | Mamba (bAbI-trained) | 0 | 0 | 0 |

- They also say BABILong-finetuned RMT/Mamba scores reflect training exposure, not generalisation.
- **How we differ:**
  1. Training-free; no supporting-fact labels; a general pretrained 7.2B LM, not a bAbI-trained 1.4B memory model.
  2. We run qa3 too.
- **Our qa2 128K 0.22** is in the range of their weakly-supervised / RMT numbers and below their fully-supervised ImReasoner (~51%). We must say that plainly: trained, label-supervised memory models still win on bAbI-style tasks; ours needs no training data.
- Their "filter first, then re-encode order on the kept lines" is close in spirit to our "pick notes, then re-read in book order from a clean state". Cite it as the trained analogue.
- **Reuse:** BABILong-soft (distractors of the same template) is a hard test for our graph too (every distractor names a bAbI person). Possible extra experiment.
