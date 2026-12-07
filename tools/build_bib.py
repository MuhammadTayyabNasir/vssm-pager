"""Build paper/references.bib from docs/references.md entries (2026-12-01).
arXiv entries: metadata (title, authors, year, primary class) is fetched from the arXiv API and the raw Atom XML is
kept in docs/references_raw/. Each entry carries words its title must contain; a miss is reported as a MISMATCH and the entry
is left out of the .bib. Non-arXiv entries (books, venues, URLs) are written by hand below.
Usage: python tools/build_bib.py   ->  paper/references.bib, docs/references_raw/bib_report.md"""
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "docs" / "references_raw"
RAW.mkdir(exist_ok=True)
(ROOT / "paper").mkdir(exist_ok=True)

# (bib key, docs/references.md row, arXiv id, words the title must contain, lower case)
ARXIV = [
    ("notebank2026", "A1", "2610.15715", "history replays itself"),
    ("sun2026entity", "A2", "2608.27925", "entity-memory graph"),
    ("das2025memreasoner", "A3", "2503.07903", "reasoning-in-a-haystack"),
    ("benkish2025oprm", "A5", "2505.07793", "overflow prevention"),
    ("march2026", "A6", "2608.12435", ""),
    ("behrouz2026memcaching", "A7", "2602.24281", "memory caching"),
    ("man2026coe", "A8", "2607.23278", "co-evolving"),
    ("gutierrez2024hipporag", "B1", "2405.14831", "hipporag"),
    ("edge2024graphrag", "B2", "2404.16130", "local to global"),
    ("bonifazi2026tigrag", "B4/F8", "2606.30093", "co-occurrence"),
    ("zhao2026hyperreco", "B5", "2609.32327", "hyperreco"),
    ("xu2026evireform", "B6", "2608.13006", "evireform"),
    ("li2024gnnret", "B8", "2406.06572", "graph neural network enhanced retrieval"),
    ("topocompress2026", "B7", "2608.30811", ""),
    ("rasmussen2025zep", "B9", "2501.13956", "zep"),
    ("chhikara2025mem0", "B10", "2504.19413", "mem0"),
    ("hola2026", "C1", "2607.02303", "hippocampus"),
    ("hmm2026", "C2", "2608.02347", "hierarchical memory"),
    ("zhao2026recontext", "C3", "2607.02509", "evidence replay"),
    ("lycheememory2026", "C4", "2602.08382", ""),
    ("lucid2026", "C5", "2602.10410", ""),
    ("qrag2025", "C6", "2511.07328", "q-rag"),
    ("mcdermott2025lola", "C7", "2505.23666", "lola"),
    ("qian2026dart", "C8", "2608.02032", ""),
    ("chen2024stuffed", "C9", "2410.07145", "stuffed mamba"),
    ("buitrago2025length", "C10", "2507.02782", "length generalization"),
    ("smoothreading2025", "C11", "2507.19353", "smooth reading"),
    ("rwkvx2025", "C12", "2504.21463", "rwkv-x"),
    ("embeddingrwkv2026", "C13", "2601.07861", ""),
    ("behrouz2025titans", "C14", "2501.00663", "titans"),
    ("xiao2024infllm", "C15", "2402.04617", "infllm"),
    ("ji2026longattncomp", "C16", "2606.01336", "longattncomp"),
    ("yarden2026beyond", "C17", "2610.19709", "mamba"),
    ("lee2026linear", "C18", "2609.33093", "linear attention"),
    ("zhang2026kdaplus", "C19", "2611.34051", "kda+"),  # v1 snippet title "Stable Gated DeltaNet-2"; renamed in v3, same authors/abstract
    ("peng2025rwkv7", "D1", "2503.14456", "goose"),
    ("yang2025gdn", "D2", "2412.06464", "gated delta"),
    ("dao2024mamba2", "D3", "2405.21060", "transformers are ssms"),
    ("kuratov2024babilong", "D5", "2406.10149", "babilong"),
    ("weston2015babi", "D6", "1502.05698", "towards ai-complete"),
    ("hsieh2024ruler", "D7", "2404.06654", "ruler"),
    ("hu2025memoryagentbench", "D8", "2507.05257", "memory"),
    ("rae2020pg19", "D9", "1911.05507", "compressive transformers"),
    ("xia2026evidence", "D13", "2606.06758", "evidence"),
    ("press2023selfask", "E1", "2210.03350", "compositionality gap"),
    ("trivedi2023ircot", "E2", "2212.10509", "interleaving retrieval"),
    ("lee2024readagent", "E3", "2402.09727", "gist"),
    ("maharana2024locomo", "F1", "2402.17753", "long-term conversational memory"),
    ("xu2025amem", "F2", "2502.12110", "a-mem"),
    ("banerjee2026apexmem", "F3", "2604.14362", "apex-mem"),
    ("tang2026mnemis", "F3", "2602.15313", "mnemis"),
    ("wu2026gam", "F3", "2604.12285", "gam"),
    ("li2026timem", "F3", "2601.02845", "timem"),
    ("zhong2024memorybank", "F4", "2305.10250", "memorybank"),
    ("das2024larimar", "F5", "2403.11901", "larimar"),
    ("bulatov2022rmt", "F6", "2207.06881", "recurrent memory transformer"),
    ("sarthi2024raptor", "F7", "2401.18059", "raptor"),
    ("qian2024memorag", "F7", "2409.05591", "memorag"),
    ("sood2026pulsar", "F9", "2607.20457", ""),
    ("prograph2026", "F10", "2607.19359", ""),
    ("song2026cmc", "F11", "2609.32658", "contract memory compiler"),
    ("reddy2026assembly", "F12", "2606.01435", "post-retrieval assembly"),  # v1 "Don't Ask the LLM to Track Freshness"; renamed in v2
    ("qin2026provenant", "F13", "2609.25054", ""),
    ("chen2026writewhat", "F14", "2610.34180", "write what matters"),
    ("arora2024jrt", "F15", "2407.05483", "just read twice"),
    ("baquero2026masread", "F16", "2608.11218", ""),
    ("madangopal2026precog", "F17", "2608.02560", ""),
    ("liu2026readroute", "F18", "2610.35412", ""),
    ("eitan2026mura", "F19", "2610.25250", ""),
    ("lindqvist2026recall", "F20", "2611.32969", "recall"),
    ("kale2026keyhandoff", "F21", "2609.32942", "handoff"),
    ("memreread2026", "F22", "2605.10268", ""),
    ("rememr1_2026", "F22", "2509.23040", ""),
    ("jafari2025souping", "F23", "2505.24033", "soup"),
    ("hu2026s2lmr", "F24", "2611.28995", "retriever"),
    ("dokme2026mara", "F25", "2607.19326", "state-space"),
    ("nie2026memonce", "F26", "2611.27973", "memonce"),
    ("anand2026memoir", "F27", "2611.07631", "memoir"),
    ("bai2024citrus", "F28", "2406.12018", "citrus"),
]

# Published venues: rows marked so in docs/references.md, plus well-known venues of older papers. Written as a note.
VENUE = {"benkish2025oprm": "COLM 2025", "yang2025gdn": "ICLR 2025", "dao2024mamba2": "ICML 2024",
         "arora2024jrt": "ICML 2024", "bai2024citrus": "EMNLP 2024", "rememr1_2026": "ICLR 2026",
         "gutierrez2024hipporag": "NeurIPS 2024", "hsieh2024ruler": "COLM 2024",
         "kuratov2024babilong": "NeurIPS 2024 Datasets and Benchmarks Track", "press2023selfask": "Findings of EMNLP 2023",
         "trivedi2023ircot": "ACL 2023", "lee2024readagent": "ICML 2024", "maharana2024locomo": "ACL 2024",
         "zhong2024memorybank": "AAAI 2024", "das2024larimar": "ICML 2024", "bulatov2022rmt": "NeurIPS 2022",
         "sarthi2024raptor": "ICLR 2024", "xiao2024infllm": "NeurIPS 2024", "rae2020pg19": "ICLR 2020"}

MANUAL = r"""
@inproceedings{ko2026imreasoner,
  title     = {{ImReasoner}: Improving Memory-based Language Models for Reasoning-in-a-Haystack Tasks},
  author    = {Ko, Ching-Yun and Das, Payel and Dai, Sihui and Kollias, Georgios and Chaudhury, Subhajit and Lozano, Aurelie C. and Chen, Pin-Yu},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages     = {606--622},
  year      = {2026}
}

@misc{fla2024,
  title        = {{FLA}: A {Triton}-Based Library for Hardware-Efficient Implementations of Linear Attention Mechanism},
  author       = {Yang, Songlin and Zhang, Yu},
  year         = {2024},
  howpublished = {\url{https://github.com/fla-org/flash-linear-attention}}
}

@article{robertson2009bm25,
  title   = {The Probabilistic Relevance Framework: {BM25} and Beyond},
  author  = {Robertson, Stephen and Zaragoza, Hugo},
  journal = {Foundations and Trends in Information Retrieval},
  volume  = {3},
  number  = {4},
  pages   = {333--389},
  year    = {2009}
}

@inproceedings{lavrenko2001relevance,
  title     = {Relevance-Based Language Models},
  author    = {Lavrenko, Victor and Croft, W. Bruce},
  booktitle = {Proceedings of the 24th Annual International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages     = {120--127},
  year      = {2001}
}

@inproceedings{abduljaleel2004umass,
  title     = {{UMass} at {TREC} 2004: Novelty and {HARD}},
  author    = {Abdul-Jaleel, Nasreen and Allan, James and Croft, W. Bruce and Diaz, Fernando and Larkey, Leah and Li, Xiaoyan and Smucker, Mark D. and Wade, Courtney},
  booktitle = {Proceedings of the Thirteenth Text REtrieval Conference (TREC 2004)},
  year      = {2004}
}

@article{mcnemar1947,
  title   = {Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages},
  author  = {McNemar, Quinn},
  journal = {Psychometrika},
  volume  = {12},
  number  = {2},
  pages   = {153--157},
  year    = {1947}
}
"""


def fetch(ids):
    url = "https://export.arxiv.org/api/query?max_results=100&id_list=" + ",".join(ids)
    for t in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "bib-builder/1.0"}),
                                          timeout=90).read()
        except Exception as e:                       # arXiv asks for slow retries
            print("retry", t, e)
            time.sleep(10 * (t + 1))
    raise SystemExit("arXiv API unreachable")


def esc(s):
    s = re.sub(r"\s+", " ", s).strip()
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
meta = {}
ids = [a[2] for a in ARXIV]
for k in range(0, len(ids), 40):
    raw = fetch(ids[k:k + 40])
    (RAW / f"arxiv_batch{k // 40}.xml").write_bytes(raw)
    for e in ET.fromstring(raw).findall("a:entry", ns):
        aid = e.find("a:id", ns).text.rsplit("/", 1)[-1]
        aid = re.sub(r"v\d+$", "", aid)
        title = e.find("a:title", ns)
        if title is None or not e.findall("a:author", ns):
            continue
        meta[aid] = {"title": re.sub(r"\s+", " ", title.text).strip(),
                     "authors": [a.find("a:name", ns).text for a in e.findall("a:author", ns)],
                     "year": e.find("a:published", ns).text[:4],
                     "cat": e.find("x:primary_category", ns).get("term")}
    time.sleep(3)

out, report = [], ["# .bib build report (tools/build_bib.py)", "", "| key | row | arXiv | status | title (from arXiv) | first author |", "|---|---|---|---|---|---|"]
for key, row, aid, must in ARXIV:
    m = meta.get(aid)
    if not m:
        report.append(f"| {key} | {row} | {aid} | NOT FOUND | | |")
        continue
    ok = must in m["title"].lower()
    report.append(f"| {key} | {row} | {aid} | {'ok' if ok else 'MISMATCH'} | {m['title']} | {m['authors'][0]} |")
    if not ok:
        continue
    names = " and ".join(esc(a) for a in m["authors"][:15]) + (" and others" if len(m["authors"]) > 15 else "")
    out.append(f"@misc{{{key},\n  title         = {{{{{esc(m['title'])}}}}},\n  author        = {{{names}}},\n"
               f"  year          = {{{m['year']}}},\n  eprint        = {{{aid}}},\n  archivePrefix = {{arXiv}},\n"
               f"  primaryClass  = {{{m['cat']}}}"
               + (f",\n  note          = {{Published at {VENUE[key]}}}" if key in VENUE else "") + "\n}\n")
(ROOT / "paper" / "references.bib").write_text(
    "% Built by tools/build_bib.py on " + time.strftime("%Y-%m-%d") + " from the arXiv API (raw XML in docs/references_raw/).\n"
    "% Published venues still to be added by hand where a paper appeared at a conference.\n\n"
    + "\n".join(out) + MANUAL, encoding="utf-8")
(RAW / "bib_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
bad = [r for r in report[4:] if "| ok |" not in r]
print(f"{len(out)} arXiv entries written, {len(bad)} problems, + {MANUAL.count('@')} manual")
print("\n".join(bad))
