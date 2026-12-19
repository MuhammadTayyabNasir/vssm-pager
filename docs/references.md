# References for the paper (started 2026-11-22)

Every paper we must cite, with why and where. The "Check" column says how sure we are of the details:
- **ok**: link or ID was opened and read.
- **id**: the ID comes from a search result; open it before citing.
- **todo**: name only; find the ID or authors.

Before submission, open every link and copy the exact title, authors and venue into a .bib file. Do not cite anything still marked id or todo.

**.bib built 2026-12-01:** `paper/references.bib` (85 entries: 79 arXiv, metadata from the arXiv API, raw XML in `docs/references_raw/`; 6 by hand: ImReasoner ACL 2026, FLA, BM25, Lavrenko & Croft, UMass TREC 2004 (RM3), McNemar). Rebuild with `python tools/build_bib.py`; check report `docs/references_raw/bib_report.md` (every title matched). Still unresolved: B3 SPRIG (not on arXiv; found via SciSpace, find the venue or drop it) and B11 Vertex AI Memory Bank (product docs, cite only if used). Venues for 2026 conference papers still to be added by hand when known.

Working tagline: *Remember the words, not the state: training-free multi-hop memory for recurrent language models.*

## A. Must cite and contrast (closest work; reviewers will name these)
| # | Paper | ID / venue | Check | Why we cite it / how we differ | Paper section |
|---|---|---|---|---|---|
| A1 | NoteBank, "History Replays Itself: Unleashing Long-Context Capability in Linear Attention" (KAUST) | arXiv 2610.15715 (Oct 2026) | ok (PDF read); bib `notebank2026` | Our hop 1 and main baseline. Single-hop only; weak on multi-hop (3-5.5% MAB). We extend it to multi-hop. | Related, Method, Results |
| A2 | Entity-Memory Graph Retrieval Improves Evidence Coverage in Long-Conversation QA (Shumao Sun, Tsinghua) | arXiv 2608.27925v1 (28 Aug 2026) | ok (full PDF read, see docs/reports/related_closest_2026_11_23.md); bib `sun2026entity` | Closest graph design: verbatim nodes, entity edges, time edges. Transformer RAG, LLM extractor, recall up but no F1 gain. | Related |
| A3 | MemReasoner: "Can Memory-Augmented LMs Generalize on Reasoning-in-a-Haystack Tasks?" (Das, Ko et al.; first author Payel Das) | arXiv 2503.07903 | ok (arXiv API 2026-12-01; bib `das2025memreasoner`) | Ordered memory + hops on BABILong; trained. | Related |
| A4 | ImReasoner: Improving Memory-based Language Models for Reasoning-in-a-Haystack Tasks (Ching-Yun Ko, Payel Das, Sihui Dai, Georgios Kollias, Subhajit Chaudhury, Aurelie C. Lozano, Pin-Yu Chen; IBM Research, Princeton) | ACL 2026 (Vol. 1 Long), pp. 606-622 | ok (PDF pp. 1-8 read, see docs/reports/related_closest_2026_11_23.md; bib `ko2026imreasoner`) | BABILong 0-128K, inference-time memory updates + staged training. Compare numbers. | Related, Results |
| A5 | Overflow Prevention / OPRM (Ben-Kish et al.) | COLM 2025, arXiv 2505.07793 | ok (earlier draft); bib `benkish2025oprm` | Training-free chunk baseline. Collapses on qa2 128K (0.04). | Related, Results |
| A6 | MARCH | arXiv 2608.12435 | ok (arXiv API 2026-12-01; bib `march2026`) | State anchors with content routing = our pager idea. Not claimed as new. | Related, Analysis |
| A7 | Memory Caching (Behrouz et al., 2026) | 2602.24281 | ok (arXiv API 2026-12-01; bib `behrouz2026memcaching`) | Cached recurrent states. Not claimed as new. | Related, Analysis |
| A8 | Co-E: Co-Evolving Graph and Text Memory for Training-Free Multi-Hop QA (Man, Nguyen) | arXiv 2607.23278 | ok (arXiv API 2026-12-01; bib `man2026coe`) | Training-free graph + text memory; Transformer, prompted extraction. | Related |

## B. Graph / entity retrieval for multi-hop (background)
| # | Paper | ID | Check | Note |
|---|---|---|---|---|
| B1 | HippoRAG (Gutiérrez et al.) | 2405.14831 | ok (arXiv API 2026-12-01; bib `gutierrez2024hipporag`) | Entity graph + Personalized PageRank |
| B2 | GraphRAG (Edge et al., Microsoft) | 2404.16130 | ok (arXiv API 2026-12-01; bib `edge2024graphrag`) | LLM-built entity graph |
| B3 | SPRIG: Linear, CPU-Only Graph Retrieval for Multi-Hop QA (Wang) | 2025, id via SciSpace | id | NER co-occurrence graph, LLM-free; notes lexical hybrids often suffice -> our BM25 baseline |
| B4 | TIGRAG: RAG via Token Co-occurrence Graphs (Bonifazi et al.) | 2026 | ok (arXiv API 2026-12-01; bib `bonifazi2026tigrag`) | Token co-occurrence graph |
| B5 | HyperReCo (Zhao, Luo, Dong) | 2026 | ok (arXiv API 2026-12-01; bib `zhao2026hyperreco`) | Hypergraph evidence linking |
| B6 | EviReform (Xu, Li) | 2026 | ok (arXiv API 2026-12-01; bib `xu2026evireform`) | Evidence-guided query reformulation |
| B7 | TopoCompress | arXiv 2608.30811 | ok (arXiv API 2026-12-01; bib `topocompress2026`) | Graph-wired compression |
| B8 | GNN-Ret (Li, Guo, Zhang) | 2024 | ok (arXiv API 2026-12-01; bib `li2024gnnret`) | Passage graph via shared keywords |
| B9 | Zep / Graphiti temporal knowledge graph | 2501.13956 | ok (arXiv API 2026-12-01; bib `rasmussen2025zep`) | Time-aware entity memory |
| B10 | Mem0 (Chhikara et al., 2025) | 2504.19413 | ok (arXiv API 2026-12-01; bib `chhikara2025mem0`) | Agent memory, update / conflict resolution |
| B11 | Vertex AI Memory Bank (Google) | product docs | todo | "Latest fact" consolidation idea |

## C. Memory for recurrent / linear-attention models
| # | Paper | ID | Check | Note |
|---|---|---|---|---|
| C1 | HOLA: A Hippocampus for Linear Attention | arXiv 2607.02303 | ok (HTML read); bib `hola2026` | Exact KV cache in GDN, trained 340M; RULER, no multi-hop |
| C2 | Mamba with Hierarchical Memory (HMM) | arXiv 2608.02347 | ok (arXiv API 2026-12-01; bib `hmm2026`) | Trained (+2% params) |
| C3 | ReContext: Recursive Evidence Replay (Zhao et al.) | arXiv 2607.02509 | ok (abstract); bib `zhao2026recontext` | Training-free evidence replay; Transformers only |
| C4 | LycheeMemory | arXiv 2602.08382 | ok (arXiv API 2026-12-01; bib `lycheememory2026`) | Chunk compression + recall, RL-trained |
| C5 | LUCID | arXiv 2602.10410 | ok (arXiv API 2026-12-01; bib `lucid2026`) | BABILong gains, fine-tuned |
| C6 | Q-RAG | arXiv 2511.07328 | ok (arXiv API 2026-12-01; bib `qrag2025`) | Trained multi-step retriever, BABILong + RULER |
| C7 | LoLA (McDermott et al.) | arXiv 2505.23666 | ok (earlier draft); bib `mcdermott2025lola` | Training-free token cache for linear attention |
| C8 | DART: Decoded Attention over Recurrent States (Qian et al.) | arXiv 2608.02032 | ok (earlier draft); bib `qian2026dart` | Trained attention over chunk states |
| C9 | Stuffed Mamba (Chen et al.) | arXiv 2410.07145 | ok (earlier draft); bib `chen2024stuffed` | State collapse / capacity -> our analysis |
| C10 | Length generalization in recurrent models (Buitrago Ruiz, Gu) | arXiv 2507.02782 | ok (earlier draft); bib `buitrago2025length` | Why recall fails past training length |
| C11 | Smooth Reading | arXiv 2507.19353 | ok (arXiv API 2026-12-01; bib `smoothreading2025`) | RWKV-7 fails needles at 256K |
| C12 | RWKV-X | arXiv 2504.21463 | ok (arXiv API 2026-12-01; bib `rwkvx2025`) | RWKV-7 retrieval limit ~28K |
| C13 | EmbeddingRWKV | arXiv 2601.07861 | ok (arXiv API 2026-12-01; bib `embeddingrwkv2026`) | Reusable RWKV states |
| C14 | Titans (Behrouz et al.) | arXiv 2501.00663 | ok (earlier draft); bib `behrouz2025titans` | Learned long-term memory |
| C15 | InfLLM (Xiao et al.) | arXiv 2402.04617 | ok (earlier draft); bib `xiao2024infllm` | Training-free block memory (Transformer) |
| C16 | LongAttnComp | 2606.01336 | ok (arXiv API 2026-12-01; bib `ji2026longattncomp`) | Learned compression for multi-hop |
| C17 | Beyond State Capacity: Why Retrieval Breaks in Mamba (Yarden, Ben-Artzy, Schwartz; HUJI) | arXiv 2610.19709 (14 Oct 2026) | ok (HTML ~50% read, 2026-11-30); bib `yarden2026beyond` | Diagnosis, no method: Mamba-2 (Nvidia-Mamba 8B, **Codestral-Mamba 7B**) key-value retrieval fails because the input gates lag relevance by ~10 layers, not only state capacity. Supports our Codestral reading-failure analysis (Round 12) | Analysis |
| C18 | How Linear Attention Remembers (Lee, Park, Kim, Ko; KAIST/Yonsei) | arXiv 2609.33093 (27 Sep 2026) | ok (HTML ~45% read, 2026-11-30); bib `lee2026linear` | Causal interventions on GLA/GDN (+ RWKV7 appendix): recall depends on the fact-time write; recall drops 30-40 pts from 1 to 16 keys. Supports "store the words, not the state" | Analysis |
| C19 | KDA+: Understanding and Mitigating Recurrent State Instability (Zhang et al.; v1 snippet called it Stable Gated DeltaNet-2) | arXiv 2611.34051 (Nov 2026) | ok (arXiv API 2026-12-01; bib `zhang2026kdaplus`) | Trained architecture; RULER 128K +6.8 vs GDN-2 incl. MQ/MV. Background for RULER on recurrent models | Related |
| C20 | Quick and (not so) Dirty: unsupervised justification-sentence selection (Yadav, Bethard, Surdeanu; EMNLP 2019) | arXiv 1911.07176 | ok (arXiv API 2026-12-09); bib `yadav2019rocc` | Lexical, training-free sentence selection for multi-hop QA |
| C21 | Multi-step Entity-centric IR for Multi-Hop QA (Godbole et al.; MRQA 2019) | arXiv 1909.07598 | ok (arXiv API 2026-12-09); bib `godbole2019entity` | String-matched entity chaining across paragraphs |
| C22 | DeciMamba (Ben-Kish et al.; ICLR 2025) | arXiv 2406.14528 | ok (arXiv API 2026-12-09); bib `benkish2025decimamba` | Training-free Mamba length extrapolation; LongBench HotpotQA/MuSiQue |
| C23 | LongMamba (Ye et al.; ICLR 2025) | arXiv 2504.16053 | ok (arXiv API 2026-12-09); bib `ye2025longmamba` | Training-free receptive-field enlargement; LongBench multi-hop QA |
| C24 | BERT Rediscovers the Classical NLP Pipeline (Tenney, Das, Pavlick; ACL 2019) | arXiv 1905.05950 | ok (arXiv API 2026-12-14) | POS/NER/SRL decodable from BERT layers; probing background |
| C25 | Embedded NER using Probing Classifiers / EMBER (Popovič et al.) | arXiv 2403.11747 | ok (arXiv API 2026-12-14) | NER from decoder-only hidden states with probes |
| C26 | ToMMeR: entity mention detection from LLMs (Morand et al.) | arXiv 2510.19410 | ok (arXiv API 2026-12-14) | <300K-param probe on early LLM layers, zero-shot mention detection |
| C27 | Model Internal Sleuthing (Li et al.) | arXiv 2506.02132 | ok (arXiv API 2026-12-14) | Probing 25 modern Transformers for lexical/inflectional features |
| C28 | Do Large Language Models know who did what to whom? (Denning, Guo, Snefjella) | arXiv 2504.16884 | ok (arXiv API 2026-12-14) | Little thematic-role info in hidden units; some attention heads capture it |
| C29 | Emergent Semantic Role Understanding in Language Models | arXiv 2605.09187 | ok (arXiv API 2026-12-14) | Role structure emerges from LM pre-training, more distributed at scale |
| C30 | Probe, Don't Prompt (Poliakov, Shvai) | arXiv 2607.03929 | ok (arXiv API 2026-12-14) | Hidden-state probe replaces GPT-3.5 metadata extractor in multi-hop RAG |
| C31 | Read the Route / HyperAddress (Liu, Chen, Yuan) | arXiv 2610.35412 | ok (arXiv API 2026-12-14) | LLM addressing heads steer PPR multi-hop retrieval; MuSiQue/2Wiki/HotpotQA; closest prior art to model-internal linking |
| C32 | Beyond State Capacity: Why Retrieval Breaks in Mamba (Yarden et al.) | arXiv 2610.19709 | ok (arXiv API 2026-12-14) | Linear probes on Mamba recurrent states for retrieval |
| C33 | Lost in State Space: Probing Frozen Mamba Representations | arXiv 2605.00253 | ok (arXiv API 2026-12-14) | Frozen Mamba token outputs as sentence features |
| C34 | Retrieval Augmented Generation or Long-Context LLMs? / Self-Route (Li et al.) | arXiv 2407.16833 | ok (arXiv API 2026-12-14) | RAG vs long context for transformers; hybrid router. Not recurrent |
| C35 | Long Context vs. RAG for LLMs: An Evaluation and Revisits (Li et al.) | arXiv 2501.01880 | ok (arXiv API 2026-12-14) | RAG vs long-context survey/eval, transformers |
| C36 | The Bottleneck Is Retrieval, Not Reading (EBG) | arXiv 2610.26951 | ok (arXiv API 2026-12-14) | Similarity retrieval finds any relevant chunk far more often than all chunks a multi-fact query needs; long-context transformers avoid this |
| C37 | When Less Memory Helps: Selective Recall and Compression Pressure in Recurrent Models | arXiv 2611.40596 | ok (arXiv API 2026-12-14) | RWKV-7 cued recall works mostly by token matching; question-first helps |
| C38 | PRECOG: Structured Memory for Edge LMs via O(1) SSM State Injection | arXiv 2608.02560 | ok (arXiv API 2026-12-14) | Opposite thesis: inject stored SSM states instead of re-reading; matches in-context RAG at 1.2B |
| C39 | Q-RAG: Long Context Multi-step Retrieval | arXiv 2511.07328 | ok (arXiv API 2026-12-14) | Learned multi-step retriever for long-context multi-hop QA; candidate strong picker |

## D. Models, benchmarks, tools, statistics
| # | Paper | ID | Check | Note |
|---|---|---|---|---|
| D1 | RWKV-7 "Goose" | arXiv 2503.14456 | ok (arXiv API 2026-12-01; bib `peng2025rwkv7`) | Our backbone (G1j 7.2B, fla-hub) |
| D2 | Gated Delta Networks (Yang, Kautz, Hatamizadeh) | ICLR 2025, arXiv 2412.06464 | ok (earlier draft); bib `yang2025gdn` | NoteBank backbone; planned 2nd model |
| D3 | Mamba-2 (Dao, Gu) | ICML 2024, arXiv 2405.21060 | ok (earlier draft); bib `dao2024mamba2` | Possible 2nd model |
| D4 | FLA library (Yang, Zhang) | github.com/fla-org/flash-linear-attention | ok (zip read; bib `fla2024`) | Kernels / model code |
| D5 | BABILong (Kuratov et al.) | arXiv 2406.10149 | ok (arXiv API 2026-12-01; bib `kuratov2024babilong`) | Main benchmark (qa1/qa2/qa3) |
| D6 | bAbI (Weston et al., 2015) | 1502.05698 | ok (arXiv API 2026-12-01; bib `weston2015babi`) | Original tasks |
| D7 | RULER (Hsieh et al.) | arXiv 2404.06654 | ok (earlier draft); bib `hsieh2024ruler` | Planned 2nd benchmark |
| D8 | MemoryAgentBench | 2507.05257 | ok (arXiv API 2026-12-01; bib `hu2025memoryagentbench`) | NoteBank's multi-hop benchmark (FactConsolidation) |
| D9 | PG19 (Rae et al., 2019) | 1911.05507 | ok (arXiv API 2026-12-01; bib `rae2020pg19`) | Haystack text in BABILong, our perplexity runs |
| D10 | Okapi BM25 (Robertson & Zaragoza, 2009) | Found. Trends IR 3(4) 2009 | ok (by hand; bib `robertson2009bm25`) | Keyword baseline |
| D11 | Pseudo-relevance feedback / RM3 (Lavrenko & Croft 2001; Abdul-Jaleel et al. 2004) | SIGIR 2001; TREC 2004 | ok (by hand; bib `lavrenko2001relevance`, `abduljaleel2004umass`) | bm25_prf baseline |
| D12 | McNemar test (McNemar, 1947) | Psychometrika 12(2) 1947 | ok (by hand; bib `mcnemar1947`) | Paired significance tests |
| D13 | Diagnosing Evidence Utilization ... Matched Evidence Conditions (Xia) | arXiv 2606.06758 | ok (abstract); bib `xia2026evidence` | Lexical retrieval < full context; motivation |

## E. Question decomposition / page summaries (cite only if we keep those arms)
| # | Paper | ID | Check | Note |
|---|---|---|---|---|
| E1 | Self-Ask (Press et al.) | 2210.03350 | ok (arXiv API 2026-12-01; bib `press2023selfask`) | Question decomposition (Round 6) |
| E2 | IRCoT (Trivedi et al.) | 2212.10509 | ok (arXiv API 2026-12-01; bib `trivedi2023ircot`) | Interleaved retrieval + reasoning |
| E3 | ReadAgent (Lee et al.) | 2402.09727 | ok (arXiv API 2026-12-01; bib `lee2024readagent`) | Page gists (summary idea) |

The earlier draft's other references (vLLM, FlexGen, KV offload, etc.) are in
`results/raw/colab_drive_logs/mydrive_vssm_pager_snapshot_A/vssm_pager/paper_artifacts/docs/instructor_overview.md`. Keep only what the new framing uses.

## F. Found in the closest papers' related work (2026-11-23), to check
| # | Paper | ID | Check | Note |
|---|---|---|---|---|
| F1 | LoCoMo (Maharana et al., 2024) | 2402.17753 | ok (arXiv API 2026-12-01; bib `maharana2024locomo`) | long-conversation memory benchmark (Sun's benchmark) |
| F2 | A-Mem (Xu et al., 2025) | 2502.12110 | ok (arXiv API 2026-12-01; bib `xu2025amem`) | linked memory notes |
| F3 | APEX-MEM (Banerjee et al., 2026), Mnemis (Tang et al., 2026), GAM (Wu et al., 2026), TiMem (Li et al., 2026) | 2604.14362, 2602.15313, 2604.12285, 2601.02845 | ok (arXiv API 2026-12-01; bib `banerjee2026apexmem`, `tang2026mnemis`, `wu2026gam`, `li2026timem`) | temporal / graph conversational memory |
| F4 | MemoryBank (Zhong et al., 2024) | 2305.10250 | ok (arXiv API 2026-12-01; bib `zhong2024memorybank`) | memory with time-dependent forgetting |
| F5 | Larimar (Das et al., 2024) | 2403.11901 | ok (arXiv API 2026-12-01; bib `das2024larimar`) | episodic memory base of MemReasoner / ImReasoner |
| F6 | RMT (Bulatov et al., 2022) | 2207.06881 | ok (arXiv API 2026-12-01; bib `bulatov2022rmt`) | recurrent memory transformer, BABILong baseline |
| F7 | RAPTOR (Sarthi et al., 2024), MemoRAG (Qian et al., 2024) | 2401.18059, 2409.05591 | ok (arXiv API 2026-12-01; bib `sarthi2024raptor`, `qian2024memorag`) | tree / global memory over long inputs |
| F8 | TIGRAG: Efficient RAG via Token Co-occurrence Graphs (Bonifazi et al., arXiv 2606.30093, 2026) | 2606.30093 | ok (full text 2026-11-24); bib `bonifazi2026tigrag` | **must cite (section A)**: LLM-free co-occurrence graph + PPR, but embedding rerank, spaCy NER, no recency rule, Transformer reader |
| F9 | Dropping the Anchor / Pulsar Attention (Sood, Acharya, Nayak, arXiv 2607.20457, 2026) | 2607.20457 | ok (full text 2026-11-24); bib `sood2026pulsar` | max-IDF chunk selection, BABILong qa1/3/5 16K; no entity links; cite |
| F10 | ProGraph: Profile-Graph Memory for LLM Agents (arXiv 2607.19359, 2026); Co-E: Co-Evolving Graph and Text Memory (arXiv 2607.23278, 2026) | 2607.19359; 2607.23278 | ok (arXiv API 2026-12-01; bib `prograph2026`) | LLM-built graph memory; background |
| F11 | **Contract Memory Compiler: Resolve, Then Traverse** (Song et al., arXiv 2609.32658, Sep 2026) | 2609.32658 | ok (full text 2026-11-24); bib `song2026cmc` | **MUST CITE (section A, closest)**: latest-write-wins graph + BFS from question entities + records in source order; Transformer readers; LLM/grammar extraction |
| F12 | Reliable Post-Retrieval Assembly for Agent Memory (Reddy & Challaram, arXiv 2606.01435; v1 title "Don't Ask the LLM to Track Freshness") | 2606.01435 | ok (full text 2026-11-24); bib `reddy2026assembly` | must cite: deterministic serial-number recency on FactConsolidation; LLM extraction |
| F13 | Provenant Memory / Memory of Memory (Qin & Lu, arXiv 2609.25054, 2026) | 2609.25054 | ok (partial full text); bib `qin2026provenant` | cite: supersession provenance graph, LLM + embeddings |
| F14 | Write What Matters (Chen & Cheng, arXiv 2610.34180, 2026) | 2610.34180 | ok (full text); bib `chen2026writewhat` | cite: trained write gating for recurrent memory |
| F15 | Just Read Twice / JRT-Prompt (Arora et al., ICML 2024) | 2407.05483 | ok (abstract); bib `arora2024jrt` | cite: re-reading the whole prompt helps recurrent LMs recall; NoteBank's baseline. We re-read only selected notes, linked for multi-hop | Related |
| F16 | MaSRead: Content-Addressed Reading of Replicated Latent Stores (Baquero, Brito, Resende, 2026) | 2608.11218 | ok (abstract); bib `baquero2026masread` | **cite in Related**: graph walk over word-linked fragments reaches multi-hop evidence. KV-cache fragments of a Transformer, no recency rule, no recurrent model, no BABILong | Related |
| F17 | PRECOG / SMC: SSM state injection for retrieval (Madan Gopal et al., 2026) | 2608.02560 | ok (abstract); bib `madangopal2026precog` | **cite in Analysis**: stores SSM states and injects them at query time; the opposite of our "remember the words, not the state" finding | Analysis |
| F18 | Read the Route / HyperAddress (Liu et al., Oct 2026) | 2610.35412 | ok (full text, partial); bib `liu2026readroute` | attention heads steer entity-hypergraph PPR; LLM-built index, Transformer only; closest to our negative graph_nf ablation | Related, Ablation |
| F19 | MuRA: multi-hop retrieval attention in hybrids (Eitan, Yehudai, Maron, Oct 2026) | 2610.25250 | ok (full text, partial); bib `eitan2026mura` | trained architecture, synthetic function composition | Related |
| F20 | Eliciting the Recall Capacity of Linear Attention (Lindqvist, Orvieto, Nov 2026) | 2611.32969 | ok (full text); bib `lindqvist2026recall` | trained (sentence repetition + TLCE); recall scales with state size -> motivates notes | Intro |
| F21 | The Key Handoff: Retrieval in Hybrid LMs (Kale, Başer, Vishwanath, Sep 2026) | 2609.32942 | ok (arXiv API 2026-12-01; bib `kale2026keyhandoff`) | bridge-entity two-hop analysis (bAbI-style) in hybrids | Analysis |
| F22 | MemReread (2026), ReMemR1 (ICLR 2026) | 2605.10268, 2509.23040 | ok (arXiv API 2026-12-01; bib `memreread2026`, `rememr1_2026`) | RL-trained Transformer memory agents that reread; not recurrent, not training-free | Related |
| F23 | Studying the Soupability of Documents in State Space Models (Jafari et al., 2025) | 2505.24033 | ok (arXiv API 2026-12-01; bib `jafari2025souping`) | fine-tuned Mamba-2 state merging for multi-hop | Related |
| F24 | S2LMR: Supervised Sequential Long-Context Multi-Step Retriever (Hu, Ji; Buffalo) | 2611.28995 (21 Nov 2026) | ok (HTML ~35% read, 2026-11-30); bib `hu2026s2lmr` | **Trained** bi-encoder multi-step retriever + Qwen3-4B reader; BABILong qa1-qa5 to 10M (qa3 fact EM >0.95), RULER ~100. Transformer, no notes chosen by a recurrent LM, no entity graph. Must state clearly that trained retrievers solve BABILong; our claim is training-free inside a recurrent LM | Related |
| F25 | Selective State-Space Adaptation and Retrieval / MaLoRA-MaRA (Dokme, Heck; Georgia Tech) | 2607.19326 | ok (HTML ~25% read, 2026-11-30); bib `dokme2026mara` | Trained Mamba adapter that retrieves segments for a Transformer; MuSiQue/2Wiki. Not recurrent-LM memory | Related |
| F26 | MemOnce: A Scalable Memory Architecture for LLMs (Nie et al.) | 2611.27973 (20 Nov 2026) | ok (HTML ~27% read, 2026-11-30); bib `nie2026memonce` | Trained hybrid (GDN + memory sparse attention); stores compressed hidden states, cosine top-K in chronological order. Does not cite NoteBank. Stores states, not words | Related |
| F27 | MEMOIR: A Training-Free Memory Lifecycle for Long-Horizon LLM Agents (Anand et al.) | 2611.07631 (5 Nov 2026) | ok (HTML ~30% read, 2026-11-30); bib `anand2026memoir` | Training-free agent text memory with SUPERSEDE conflict rule (cosine + LLM judge), LoCoMo/LongMemEval; API Transformers. Background for latest-fact rules | Related |
| F28 | CItruS: Chunked Instruction-aware State Eviction (EMNLP 2024) | aclanthology 2024.emnlp-main.338 | ok (arXiv API 2026-12-01; bib `bai2024citrus`) | Training-free KV eviction, BABILong qa1-qa3 to 128K on Llama-3-8B. Transformer baseline-level background | Related |
| F-new1 | QASC: A Dataset for Question Answering via Sentence Composition (Khot, Clark, Guerquin, Jansen, Sabharwal) | AAAI 2020, arXiv 1910.11473 | ok (arXiv API 2026-12-06; found by Codex novelty check r3); bib `khot2020qasc` | Non-neural two-step retriever follows words of the first sentence to a second: complete two-fact recall 2.9% -> 44.4% at equal sentence count. Anticipates lexical sentence chaining; our rule adds per-entity recency and token-matched BM25+PRF | Related |
| F-new2 | Diagnosing Retrieval vs. Utilization Bottlenecks in LLM Agent Memory (Yuan, Su, Yao) | arXiv 2603.02473 (Mar 2026) | ok (arXiv API 2026-12-06; Codex r3); bib `yuan2026diagnosing` | Raw chunks vs extracted facts vs summaries x BM25/cosine/hybrid on LoCoMo; raw storage matches or beats lossy writers. Precedent for our "sentences beat native notes" | Related |
| A1-note | NoteBank reset variant (2610.15715 App. C.3, Table 6) | - | ok (HTML read 2026-12-06) | Default replays onto a copy of the end state (no reset); Mamba-2 uses lambda=0 reset before replay; Table 6: clean start alone vs reset+replay on MAB (multi-hop 2.0 / 3.0 / 2.5). Our NB-clean = their reset variant: no novelty claim for the reset | Related, Method |
| R27-1 | Dense X Retrieval: What Retrieval Granularity Should We Use? (Chen, Wang, Chen, Yu, Ma, Zhao, Zhang, Yu) | arXiv 2312.06648 | ok (arXiv API 2026-12-17) | Retrieval unit size (passage, sentence, proposition) for QA; why Round 27's paragraph-vs-sentence question is not claimed as new |
| R28-1 | EfficientRAG: Efficient Retriever for Multi-Hop Question Answering | arXiv 2408.04259 | found by web search 2026-12-19, not read in full | Small-model iterative retriever on MuSiQue; LLM decomposition baseline |
| R28-2 | SEARCH-R: Structured Entity-Aware Retrieval with Chain-of-Reasoning Navigator for Multi-hop QA | arXiv 2604.24515 | found by web search 2026-12-19, not read in full | Trains a smaller sub-question decomposer; MuSiQue |
| R28-3 | Hi-Q: Hierarchical Evidence-guided Query Refinement for Multi-Hop QA | arXiv 2608.30468 | found by web search 2026-12-19, not read in full; verify numbers before citing | Reports self-ask and least-to-most on MuSiQue with GPT-3.5 |
