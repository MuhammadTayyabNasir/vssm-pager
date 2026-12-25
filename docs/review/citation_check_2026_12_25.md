# Citation check, 2026-12-25

Scope: the 37 references cited in paper/main.tex and paper/main_short.tex.

## Bibliographic data
- 32 with arXiv ids, compared with the arXiv API: titles and author lists match. Three years differ from the
  arXiv year (DeciMamba, QASC, MuSiQue) because the entries give the venue year (ICLR 2025, AAAI 2020, TACL 2022).
- McNemar 1947, UMass at TREC 2004: found on Crossref. BM25 (Robertson and Zaragoza): found; Crossref's volume and
  pages differ from the usual 3:333-389, not resolved. Lavrenko and Croft 2001 (the Crossref request returned
  nothing) and the FLA software entry were not checked against an outside record.

## Claims
Full arXiv HTML searched for the specific statements about OPRM (retrieval baselines, combined chunks, stored chunk
states), NoteBank (state reset, BM25 on RULER at 1M), DeciMamba and LongMamba (LongBench, MuSiQue), BABILong
(sentence retrieval on qa1), LoCoMo, QASC (2.9% to 44.4%) and CMC (grammar adapter, source order). Other citations
were compared with the abstract only, or are standard method citations that were not reread.

## Found and fixed
- main.tex, introduction: LoCoMo (Maharana et al.) was cited for "raw storage matching or beating extracted facts
  and summaries". That paper reports the opposite for extracted observations (about 5% better than raw logs; session
  summaries did not help). The statement is now attributed to Yuan et al. only, and the LoCoMo finding is stated.
  The short version did not contain the sentence.
