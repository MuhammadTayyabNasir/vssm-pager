# Round 7 plan: multi-hop only (rewritten 2026-11-18)

User decision 2026-11-18: drop single-hop work and spend the quota on multi-hop.

Why: single-hop is solved by others (NoteBank ~95-100 % single-needle at 1M; OPRM 1.00 on our passkey 128K). Multi-hop is
weak for everyone:

| method | benchmark | multi-hop score |
|---|---|---|
| our pager | BABILong qa2 / qa3 32K (RWKV-7 7.2B) | 0.02 / 0.10 |
| OPRM 8K | BABILong qa2 / qa3 32K | 0.12 / 0.32 |
| our split-question (Round 6) | BABILong qa2 32K | 0.06 |
| NoteBank | MemoryAgentBench FactConsolidation multi-hop | 3.0 % (Mamba-2-8B), 5.5 % (Qwen3.5-9B) |
| NoteBank | RULER multiquery / multivalue at 1M | 25-62 % / 19-62 % depending on backbone |

Prior work not to claim as new: text replay for single-hop (NoteBank arXiv 2610.15715), state anchors / fusion (MARCH arXiv
2608.12435, Memory Caching Behrouz 2026), page gists (ReadAgent), question decomposition (Self-Ask, IRCoT).

Model: RWKV-7 G1j 7.2B, Kaggle 2x T4, both accounts. Baselines on the same chunks in every job: plain, OPRM 8K,
NoteBank hop-1 (reimplemented, or their code if public).

| # | Job | What | Tasks | GPU (est.) |
|---|---|---|---|---|
| 1 | `notes` | Notes on RWKV-7 (512-token chunks, 2 notes per chunk by native-key distinctiveness, 64-token notes, native-query routing, replay R = 1/2/4) = NoteBank hop-1. Smoke, then only as the baseline/starting point for hops. Single-hop is kept only as a 25-question sanity check (qa1 32K) that hop 1 works. | qa1 32K (sanity), qa2/qa3 32K | ~2 h |
| 2 | `hops` | **Main method.** Hop 1 by the question; read the retrieved notes for names / objects; hop 2+ looks up those entities; stop at 3 hops or when nothing new is found. Final read from a clean state: notes in book order + sub-questions and their answers + the original question. Arms: rule-based sub-questions (upper bound) vs model-written; repetition penalty. | BABILong qa2, qa3 32K | ~6 h |
| 2g | `graph` | (user idea 2026-11-20) Notes as a graph: node = note (exact text, page, position); edges = shared entity words (names / objects, exact match, built by the computer) and book order (time). Lookup = start at the notes the question addresses, walk entity edges (BFS, or personalized PageRank as in HippoRAG), keep the latest note per entity ("conflict resolution": Sandra's newest place wins). Final read as in job 2. Compare with the plain hop loop of job 2. Prior work to cite: GraphRAG, HippoRAG, Zep/Graphiti temporal KG, Mem0, Vertex AI Memory Bank. | BABILong qa2, qa3 32K | ~3 h |
| 3 | `gather` | Same loop for multi-item retrieval: keep looking up until no new matching note ("gather all", no fixed R) vs NoteBank top-R. | RULER multiquery, multivalue, multikey 128K | ~3 h |
| 4 | `mab` | Direct comparison on NoteBank's own multi-hop benchmark: MemoryAgentBench FactConsolidation single-hop / multi-hop, plain vs notes hop-1 vs our hops. | FactConsolidation-sh / -mh | ~4 h |
| 5 | `summ` | Page summaries every 4K as a map for hop selection (page summary from a clean read; state readout). Only as an arm of job 2. | qa2/qa3 32K | ~3 h |
| 6 | `long` | Best multi-hop setting at 128K, plus qa5. | BABILong qa2/qa3/qa5 128K | ~8 h |
| 7 | `confirm` | Best setting, more questions, both accounts. | as needed | rest |

Order: 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7. Stop or change course after job 2 if hops do not beat OPRM on qa2/qa3 32K.

Dropped from the earlier plan: passkey runs, single-hop BABILong comparisons, the pruning / SVD / delta measurement (kept as an
optional analysis only if quota remains).

## Novelty check (2026-11-20, web search; abstracts only, a full arXiv check is still needed before writing)
| Part | Already done by | Status for us |
|---|---|---|
| raw-text notes + replay in linear attention | NoteBank (2610.15715) | baseline, not a claim |
| recurrent-state anchors / merging | MARCH (2608.12435), Memory Caching | analysis only |
| persistent memory added to pretrained Mamba | HMM, "Mamba with Hierarchical Memory" (2608.02347): trained (+2 % params), passkey + LongBench-E | cite; ours is training-free |
| training-free graph + text memory for multi-hop QA | Co-E (2607.23278): Transformer LLMs, prompted LLM extraction, no BABILong | closest; cite and contrast |
| entity graph + PageRank for multi-hop retrieval | HippoRAG, GraphRAG; graph-wired compression TopoCompress (2608.30811) | cite |
| chunk compression + selective recall for multi-hop | LycheeMemory (2602.08382, RL-trained), LongAttnComp (trained) | cite |
| entity extraction / dedup / conflict resolution | Vertex AI Memory Bank, Zep/Graphiti, Mem0 (agent products) | cite |
| **our combination**: training-free, inside a recurrent model (RWKV-7 7.2B), notes chosen by native features, entity graph built by exact word match with time order and latest-fact-wins, multi-hop on BABILong + RULER multi-item + MemoryAgentBench, vs NoteBank and OPRM on the same chunks | not found in the search | the claim, if the numbers beat OPRM / NoteBank |

Page compression: no new job. Extractive compression = notes (job 1), abstractive = summaries (job 5); learned soft compression
(gist tokens, LongAttnComp, HMM) needs training and is out of scope. The Memory-Bank idea we take is the per-entity "latest
fact" table (conflict resolution), as part of job 2g.

Every job: smoke test first, time budget guard (`budget_s`), raw outputs under `results/raw/round07/<job>/`, code copy in
`tools/code_history/`, row in `DATA.md`.

## Novelty check 2 (2026-11-22, after Round 7/7b; arXiv/ACL/SciSpace search, abstracts only)
Our claim: a training-free entity graph over NoteBank-style native notes inside a recurrent LM (RWKV-7 7.2B). Edges are exact word matches (names found automatically) plus book order, and the latest notes per entity win. It beats NoteBank hop 1 on BABILong multi-hop and ties or beats OPRM.

| Closest work | What it does | Overlap | Difference / what to do |
|---|---|---|---|
| Entity-Memory graph retrieval (Sun, arXiv 2608.27925, Aug 2026) | verbatim memory nodes, shared-entity links, chronological edges, dense backfill; LoCoMo dialogue QA, GPT-3.5 reader | **highest on graph design** (verbatim nodes + entity edges + time edges) | Transformer RAG over dialogue; LLM extractor; evidence recall up, no F1 gain. Ours: notes chosen by recurrent-model features, latest-fact-wins, accuracy gain on BABILong. Must cite and contrast. |
| SPRIG (Wang 2025) | NER co-occurrence graph + PPR, CPU-only, LLM-free graph building | entity graph built by plain code | RAG over a corpus for Transformers. Cite; it also reports that strong lexical hybrids are often enough -> **we need a BM25 baseline**. |
| MemReasoner / ImReasoner (Ko et al., arXiv 2503.07903; ACL 2026) | memory-augmented LM with ordered memory, hops over facts, BABILong 0-128K | **highest on task** (order + hops on BABILong) | Trained (staged training), own small architecture. Ours: training-free, pretrained 7.2B recurrent LM. Must cite; compare numbers if table available. |
| Co-E (2607.23278) | training-free graph + text working memory, multi-hop QA | training-free graph + text | Transformer LLM with prompted extraction; HotpotQA-style. Cite. |
| HippoRAG, GraphRAG, TIGRAG, HyperReCo, EviReform | entity/graph RAG for multi-hop | general idea | Transformer RAG over corpora. Cite as background. |
| NoteBank (2610.15715) | native-feature notes + replay in linear attention | our hop 1 | No multi-hop method; we extend it. Baseline. |
| HOLA "Hippocampus for Linear Attention" (2607.02303) | exact KV cache chosen by delta-rule write size in Gated DeltaNet | exact memory for linear attention | Trained 340M; no multi-hop. Cite. |
| HMM Mamba hierarchical memory (2608.02347), ReContext (2607.02509), Q-RAG, LUCID | memory / evidence replay / trained retrieval | partial | trained, or Transformer only. Cite. |

Verdict: no paper found that combines a training-free method, a recurrent LM, native-feature notes, a word-match entity graph with latest-fact-wins, and BABILong vs NoteBank/OPRM. **The individual parts are known.** Graph RAG with entity and time edges is well established, so the paper must claim the combination and the recurrent-model setting, not "entity graphs for multi-hop".
Reviewer-proofing jobs this adds (in order):
1. BM25 / keyword note retrieval at the same note budget.
2. Graph without the time rule (all notes per entity), to show latest-fact-wins matters.
3. RULER multi-hop / variable tracking, or MemoryAgentBench FactConsolidation-mh, so the result is not BABILong-only.
4. Compare with MemReasoner/ImReasoner BABILong numbers.
5. A full-text read of Sun 2608.27925 and ImReasoner before writing.

## Novelty check 3 (2026-11-24): "has anyone done this without an LLM or embeddings?"
Searches: training-free entity graph without LLM extraction / embeddings; rule-based co-occurrence graph RAG; recurrent LM + entity-linked notes; BABILong qa2/qa3 heuristic retrieval with a recency rule. Full-text reads (via fetch agent) of the two closest hits.

| Paper | What it does | Overlap | Difference from ours |
|---|---|---|---|
| TIGRAG (Bonifazi et al., arXiv 2606.30093, Jun 2026) | LLM-free token co-occurrence graph (NLTK tokens, window 4) + Personalized PageRank + BM25; 2-hop expansion with spaCy NER on the top chunk | **closest: graph built without an LLM** | Reranks with Nomic **embeddings** (removing them: R@2 78.6 -> 51.1); spaCy NER; no recency / latest-fact rule; chunks ordered by cosine, not book order; Transformer reader (Gemma-3 27B); HotpotQA/2Wiki/MuSiQue only, ~600-token contexts; no BABILong, no recurrent LM. |
| Pulsar Attention (Sood, Acharya, Nayak, arXiv 2607.20457, Aug 2026) | distributed inference: keeps 32-token chunks with max IDF of block-level counts, read in original order | rare-token chunk selection with no model; BABILong qa1/qa3/qa5 at 16K (qa3 44% on Llama-3.1-8B) | Query-independent; **no entity links, no multi-hop expansion, no recency rule**; Transformer only; no qa2. Cite as statistical selection baseline. |
| ProGraph (2607.19359), Co-E (2607.23278) | graph memory for agents / multi-hop QA | entity graph, training-free | LLM-written profiles / LLM extraction; Transformers. |
| BABILong paper (2406.10149) | RAG on qa2/qa3 falls below chance | motivates us | no graph method. |

Verdict (unchanged, sharper): graphs built without an LLM exist (TIGRAG), and rare-token selection exists (Pulsar), so "LLM-free graph" alone is **not** novel. Still not found anywhere: (a) a memory for a **recurrent** LM whose notes are chosen by the model's own key features; (b) linking by shared names with a **latest-fact-wins** rule and **book-order clean replay**; (c) no embeddings and no NER at all; (d) evaluated on BABILong qa2/qa3 up to 128K and MAB against NoteBank / OPRM. Paper must cite TIGRAG and Pulsar explicitly and state these four differences. Our bm25 / bm25_prf arms already stand in for TIGRAG-style keyword retrieval (without its embedding reranker).

## Novelty check 4 (2026-11-24): full-text reads of FactConsolidation methods — REAL OVERLAP FOUND
| Paper | Method | Overlap with ours | What they do NOT do |
|---|---|---|---|
| **Contract Memory Compiler (CMC)** — Song et al. (CityU HK / Tencent / MIT), arXiv 2609.32658, 26 Sep 2026 | LLM (or hand-written grammar adapter) extracts subject-relation-object assertions; replayed in source order, **last write to a (subject, relation) key wins**; BFS from **entities named in the question** over current edges (up to 5 hops, surface-form match, no NER); returns **original records in source order**; one reader call | **Very high: same core recipe as our graph** (entity links + latest-fact-wins + traverse from question names + read in book order). FactConsolidation MH 78% pooled (61% at 262K), MQuAKE MH 97% | Transformer readers only (Qwen3.5 4B/9B, Llama-3.1-8B, HY4); needs relation extraction (LLM or task grammar); no recurrent model, no native-feature notes, no state replay; no BABILong |
| Don't Ask the LLM to Track Freshness — Reddy & Challaram, arXiv 2606.01435, May 2026 | BM25 over facts, LLM extracts candidates, Python max() over serial number; LLM hop decomposition for MH | deterministic latest-wins; FactConsolidation | uses LLM for extraction/decomposition; GPT-4o family; no graph, no recurrent |
| P-Mem / Memory of Memory — Qin & Lu (NUS), arXiv 2609.25054, Sep 2026 | LLM extractor + typed provenance graph, arrival-order supersession, embedding key matching | latest-wins, key graph | LLM + embeddings; Qwen3-4B transformer |
| Write What Matters (FWR) — Chen & Cheng, arXiv 2610.34180, Oct 2026 | trained write gate + slot routing for recurrent multi-slot memory (RAVEN/FLA) | recurrent memory, choose what to write | trained, tiny (~2M), synthetic tasks only, no text notes |

**Consequence (must change the paper's claim):**
- "Entity graph + latest-fact-wins + traverse from question entities + read in source order" is **prior work (CMC, Sep 2026)**. We can NOT claim the graph recipe as our contribution. CMC's grammar-adapter variant is even LLM-free.
- Our MAB numbers (MH 6K 0.09) are far below CMC (90% at 6K) and Reddy (30% MH avg). Do not present MAB as a competitive result; present it as "a 7B recurrent reader is the bottleneck: the graph has the chain in only 14% / 4% of questions and fails to read counterfactual chains".
- What is still not found in any paper: (1) memory for a **recurrent / linear-attention LM** where what to store is chosen by the model's **own key features** and notes are **replayed from a clean state** instead of saving state snapshots; (2) the **state-snapshot analysis** (pager: passkey 0.16 -> 0.68, rewind fails, 16.8 MB/state vs ~256 B/note); (3) linking **without relation extraction** (raw sentences + shared capitalised names, no grammar, no LLM); (4) results on **BABILong qa2/qa3 to 128K** vs NoteBank / OPRM on RWKV-7 7.2B and 2.9B.
- New positioning: "Remember the words, not the state" — for recurrent LMs, store text and re-read it (structured, in book order) instead of saving or compressing state; the multi-hop link step is the recurrent-model analogue of CMC's resolve-then-traverse, made extraction-free. Cite CMC prominently as the Transformer/LLM-extraction counterpart.
- To make the graph part ours again (optional experiment): link notes by the **model's own key features** (native-feature entity links, no capitalisation rule), which no Transformer/LLM paper can do the same way.

## Novelty check 5 (2026-11-25): after Round 10, all four claims re-checked
Searches (web extended x8, SciSpace): training-free multi-hop memory for linear-attention / RWKV / Mamba / GDN; papers citing NoteBank; re-reading selected text in recurrent LMs; BABILong qa2/qa3 128K training-free; entity-linked latest-fact retrieval for SSMs; Nov 2026 arXiv. Full-text reads (fetch agent): 2611.32969, 2610.35412, 2610.25250.

| Paper | Closest point | Why it does not overlap |
|---|---|---|
| Read the Route / HyperAddress (2610.35412, Oct 2026) | attention heads steer an entity hypergraph walk | LLM-built index, NV-Embed, Transformer reader; no recency, no recurrent replay; HotpotQA/2Wiki/MuSiQue |
| MaSRead (2608.11218) | word-linked graph walk to multi-hop fragments | KV-cache fragments of a Transformer; no latest-fact rule; synthetic stores |
| PRECOG (2608.02560) | SSM memory for retrieval | stores **states** (our analysis argues the opposite: store words) |
| MuRA (2610.25250), Eliciting Recall (2611.32969), MERLIN (2610.37645) | multi-hop / recall in linear attention | all **trained**; no text notes |
| MemReread, ReMemR1, PI-Mem, Q-RAG | rereading / multi-step retrieval for long context | RL-trained Transformer agents |
| JRT (2407.05483) | re-reading helps recurrent LMs | re-reads the whole prompt; no selection, no links |

No paper citing NoteBank was found; no multi-hop extension of NoteBank exists.

**Verdict: the four claims from check 4 still hold.** Nobody (a) builds multi-hop memory for a recurrent LM by replaying stored raw-text notes from a clean state; (b) links notes with shared names and a latest-fact rule and no extraction, NER or embeddings, for a recurrent reader; (c) reports the state-snapshot vs text-note analysis; (d) reports BABILong qa2/qa3 at 128K vs NoteBank and OPRM. Round 10 shows the native-feature links (graph_nf) do not beat shared names, so do **not** claim novelty for feature-based linking; claim the combination above and cite CMC, TIGRAG, MaSRead and HyperAddress as the Transformer/LLM-side relatives.

## Novelty check 6 (2026-11-30): after Round 12 (Codestral), before RULER/qa5 and writing
Searches (web extended x9): NoteBank multi-hop extensions and citing papers; training-free re-read memory for RWKV/Mamba (Nov 2026); BABILong qa2/qa3 128K for SSMs with entity graphs; CMC follow-ups; Mamba-2/Codestral retrieval and memory; store-text-vs-state for linear attention; RULER MQ/MV gather for recurrent models; Nov 2026 arXiv multi-hop memory for linear attention. Full-text reads (fetch agent, HTML, partial): 2610.19709, 2611.28995, 2609.33093, 2607.19326, 2611.27973, 2611.07631, and the NoteBank project page.

| Paper | Closest point | Why it does not overlap |
|---|---|---|
| S2LMR (2611.28995, 21 Nov 2026) | multi-step retrieval on BABILong qa1-qa5 to 10M (qa3 fact EM >0.95), RULER ~100 | **trained** bi-encoder + Transformer reader (Qwen3-4B); no recurrent LM, no native-feature notes, no entity graph. Reviewers will cite it: trained retrievers solve BABILong. Our claim must be explicitly *training-free, inside a recurrent LM, using only the model's own features* |
| Beyond State Capacity (2610.19709, Oct 2026) | Codestral-Mamba retrieval failure analysed | diagnosis only (input gates lag relevance by ~10 layers); no memory method. **Supports** our Round 12 reading of Codestral (it finds the chain but does not compose hop 2) as a reader-side limit; cite in Analysis |
| How Linear Attention Remembers (2609.33093, Sep 2026) | causal study of write/state/readout in GLA/GDN (+RWKV7) | analysis, no method; recall hinges on the fact-time write and drops with more keys. **Supports** "store the words, not the state"; cite in Analysis |
| MemOnce (2611.27973, 20 Nov 2026) | GDN-hybrid memory, chronological retrieval | trained; stores compressed hidden **states**, cosine top-K; no entity links; does not cite NoteBank |
| MEMOIR (2611.07631, 5 Nov 2026) | training-free text memory with a supersede (newer-wins) rule | API Transformer agents; supersede via cosine + LLM judge, not shared-name latest-fact; LoCoMo/LongMemEval only |
| MaLoRA/MaRA (2607.19326) | Mamba used for retrieval | trained adapter for Transformer backbones; MuSiQue/2Wiki |
| Stable GDN-2 (2611.34051), Muir (2611.08376), GSA-2 (2610.02816) | RULER MQ/MV on recurrent models | trained architectures, no external memory |
| CMC follow-ups | none found | CMC (2609.32658) still the closest prior art for the graph recipe |
| NoteBank project page | — | still "code coming soon"; no v2, no multi-hop, no BABILong. Benchmarks: RULER 6 retrieval tasks 4K-1M, LongBench v1/v2, MemoryAgentBench |

No paper citing NoteBank was found (MemOnce shows it only as a Hugging Face "related" item; it does not cite it). No multi-hop extension of NoteBank exists.

**Verdict: the four claims from checks 4-5 still hold.** Nobody (a) builds multi-hop memory for a recurrent LM by replaying stored raw-text notes from a clean state; (b) links notes by shared names + latest-fact rule with no extraction, NER or embeddings for a recurrent reader; (c) reports the state-snapshot vs text-note analysis; (d) reports BABILong qa2/qa3 at 128K vs NoteBank and OPRM on recurrent LMs (now also Mamba-2 Codestral as a second architecture, a trend only).
**Changes to positioning:**
1. Add S2LMR and Q-RAG explicitly: "trained multi-step retrievers reach >0.9 on BABILong qa3; we ask how far a training-free memory inside the recurrent model itself gets". Never compare raw numbers as if equal setting.
2. Use 2610.19709 and 2609.33093 as independent evidence in the Analysis section (Mamba retrieval breaks at the gate/write, not only capacity; recurrent recall hinges on the fact-time write). Do not overclaim them as confirming our method.
3. RULER gather job (next): NoteBank reports RULER MQ/MV at 4K-1M; a head-to-head on the same tasks is the most direct comparison and is still not done by anyone with a multi-hop/gather extension.

## Novelty check 7 (2026-12-06, Codex gpt-6.2-astra medium + web search; docs/review/novelty_r3.md)
- Reset-before-re-read is NOT ours: NoteBank resets Mamba-2 (App. C.3, Table 6); OPRM App. B.4 re-reads selected chunks. Claim only the RWKV-7 128K measurement.
- Sentences > native notes: partly anticipated (BABILong qa1 sentence retrieval; LoCoMo; Yuan et al. 2603.02473). Ours = native-writer chain coverage (11-14%).
- Name links over sentences: partly anticipated by QASC (1910.11473). No exact predecessor for the token-matched BM25+PRF comparison with per-entity recency.
- Still no paper extending NoteBank/OPRM to multi-hop found (provisional: forward-citation index not reachable).

## Novelty check 8 (2026-12-09, before Round 23; web search extended x5 + arXiv API)
Searches: training-free long-context memory for RWKV/Mamba on MuSiQue/HotpotQA at 128K; papers citing NoteBank; OPRM on
real multi-hop QA; LLM-free entity linking / sentence selection for multi-hop QA; training-free Mamba context extension on LongBench.
- No paper found that gives a frozen recurrent LM multi-hop recall at 128K by re-reading selected text; no NoteBank
  follow-up on multi-hop found (citing-paper lists still not reachable; one citation counted on awesomepapers, unnamed).
- OPRM's own paper evaluates LongBench v2 and notes single-chunk reading works even on cross-segment tasks; no OPRM
  result on MuSiQue at 128K found. Round 23 would be the first such comparison we know of.
- New related work (added to the paper): Godbole et al. 2019 (1909.07598, entity-centric multi-step retrieval by
  string-matched entities) and Yadav et al. 2019 (1911.07176, unsupervised justification-sentence selection) — lexical,
  training-free evidence chaining for multi-hop QA, same tradition as QASC; we claim no novelty for lexical chaining
  itself. DeciMamba (2406.14528) and LongMamba (2504.16053): training-free Mamba context extension evaluated on LongBench
  HotpotQA/MuSiQue; they change the state update and do not keep text. Q-RAG (already cited) uses MuSiQue/HotpotQA with
  a trained retriever.
- Verdict: claims unchanged; Round 23 is a replication, not a new claim. MambaExtend (ICLR 2025) seen but not verified; not cited.

## Novelty check 9 (2026-12-14, after Round 23 audit; user idea: tag name/subject/verb/object from the reader's own token vectors instead of a parser; web search extended x2 + standard x3, arXiv API for every paper below, HippoRAG/GraphRAG full HTML read)
- Idea: while the frozen RWKV reads the book once, classify each token's role (name, subject, verb, object) by comparing its hidden vector to a few prototype vectors; link sentences by (role, entity) matches to the question instead of every capitalised word. Motivation: Round 23 audit (bridge entities are capitalised 521/522 and co-occur with the answer sentence 74%; the failure is choosing among too many names).
- Probing itself is old: Tenney et al. 2019 (1905.05950) show POS/NER/roles are decodable from BERT layers; Li et al. 2025 (2506.02132) probe 25 modern Transformers. NER from decoder hidden states with small probes: EMBER (2403.11747), ToMMeR (2510.19410, <300K params, zero-shot mention detection). Prototype/nearest-neighbour few-shot NER is old (Huang et al. 2012.14978). -> tagging names from hidden states is NOT new.
- Roles specifically: Denning et al. 2025 (2504.16884) find "little evidence" of thematic roles in LLM hidden units, but some attention heads capture them; 2605.09187 finds role structure emerges but becomes distributed with scale. -> a hidden-state role probe may be weak; RWKV has no attention maps to fall back on. Risk.
- Probe instead of LLM extraction inside a multi-hop RAG pipeline: Poliakov & Shvai 2026 (2607.03929, "Probe, Don't Prompt") replace GPT-3.5 metadata extraction with a logistic probe on a small LM's hidden states (MultiHop-RAG; metadata filter, not a graph; trained probe). -> "probe replaces the LLM extractor" is NOT new as a pipeline idea.
- Model internals steering multi-hop graph retrieval: HyperAddress (Liu et al. 2026, 2610.35412) uses "addressing" attention heads of an LLM to set PPR restart/transition weights on a hypergraph; MuSiQue/2Wiki/HotpotQA, beats baselines. -> closest prior art to "the model's own internals choose the links". Transformer, retrieval over a corpus, needs attention heads.
- Recurrent models: no probing of RWKV hidden states for POS/NER/roles found; for Mamba only retrieval/sentence probes (Yarden et al. 2610.19709 linear probes on recurrent states; Lost in State Space 2605.00253 sentence tasks). Gap is real but small.
- HippoRAG (2405.14831) limits, from the paper: GPT-3.5 NER + OpenIE; on 100 MuSiQue errors, NER 48%, OpenIE 28%, PPR 24% (appendix F, via summary, re-check before citing numbers); concept-centric graph "leaves many contextual signals unused"; OpenIE F1 drops on long passages; indexing ~$15/60 min per 10K passages (GPT-3.5). GraphRAG (2404.16130): GPT-4 entity/relation extraction on 600-token chunks, targets global sensemaking with LLM-judge evaluation, no MuSiQue/HotpotQA QA; vector RAG more direct; exact-string entity matching; 281 min indexing on one corpus.
- Verdict: tagging roles/names from hidden states, and replacing LLM extraction with a probe, are both done. What is possibly new is narrow: a role/entity probe on a recurrent reader's own per-token outputs, computed for free during its single read of a 128K book, used to pick spans that the same frozen model re-reads from an empty state. It must beat BM25 and a HyperAddress/HippoRAG-style selector at equal tokens to matter, and it needs labelled examples (no longer "no training"). Prior evidence (2504.16884; our own graph_nf loss in Round 16) says role information in hidden states may be weak. Recommended: a cheap feasibility probe first (one short Kaggle job: RWKV-7 per-token outputs on a few hundred MuSiQue paragraphs, labels from a CPU parser, prototype/linear probe accuracy for name/subject/object, with and without lower-casing) before any claim or design.

## Novelty check 10 (2026-12-14; question: if Round 25 uses an existing sentence ranker + fresh-state re-read vs OPRM, what is new? web search extended x4 + standard x1; OPRM HTML v2 read by a fetch agent; arXiv API for every new paper)

- Not new: retrieve-then-read itself; RAG vs long context for transformers (Self-Route 2407.16833; Li et al. 2501.01880; EBG 2610.26951, which finds long-context transformers beat chunked RAG on multi-fact questions); re-reading helps recurrent recall (JRT, F15); question-first cueing (2611.40596).
- OPRM (2505.07793) already compares itself with RAG: Appendix B.2 / Table 10, Falcon-Mamba-Inst-7B reader, DRAGON (dense) and PRP retrievers, chunk granularity, LongBench_e document QA (HotpotQA, 2WikiMQA, MultiFieldQA, Qasper), length groups 0-4K/4K-8K/8K+. Avg: baseline 26.75, +DRAGON 32.88, +PRP 34.47, +OPRM (with IDK filter) 36.05. OPRM claims it beats RAG, gap largest at 8K+. MuSiQue is in OPRM's multi-hop table (Table 12, OPRM vs no-OPRM only, LB 8.37 -> 18.4) but NOT in the RAG comparison. No BM25, no sentence granularity, no 128K, no RWKV-7 in the RAG comparison. Their limitations say single-chunk decoding cannot capture cross-chunk dependencies. (Table 10/12 numbers came via a fetch summary; check the PDF before quoting.)
- Opposite thesis exists: PRECOG (2608.02560) injects stored SSM states instead of re-reading and matches in-context RAG (1.2B, edge).
- Verdict: the method (ranker + re-read) is not new. What can be new is the empirical claim, stated as a test of OPRM's own RAG claim: on natural multi-hop text at 128K (MuSiQue), with a frozen RWKV-7 7.2B, sentence-level retrieval re-read from an empty state beats OPRM at equal reader tokens, pre-registered. This contradicts/extends OPRM Table 10 (which tested short LongBench contexts, chunk-level dense retrieval, Mamba). Narrow but defensible; a Findings/workshop-level empirical result, not a main-track method.
- Must-dos for fairness (reviewers will ask): run OPRM as published (entropy selection + IDK filter, their chunk size), report F1 as well as exact match, include DRAGON-style dense retrieval and BM25 at sentence and chunk level, equal token budget, and the gold-paragraph reader ceiling (Round 23: 0.32). Our Round 23 OPRM 8K score on P1 questions was 0.00 (floor): check our OPRM implementation against OPRM's MuSiQue numbers before the run, or a reviewer will call the baseline broken.
