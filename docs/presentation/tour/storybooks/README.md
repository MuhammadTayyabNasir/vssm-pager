# vSSM-Pager storybooks (offline copies)

These are offline copies of the 7 Gemini Storybook books made from `../storybook_prompts.md`, saved on 2026-11-16 from the share links. Open `index.html` to read them; it needs no internet.

- `raw/bookN.json`: the page text and the picture ids exactly as they appear on the share page, plus the Gemini link.
- `img/`: the pictures (cover = `_00`).
- `build_books.py`: re-downloads any missing picture and rebuilds the HTML pages (`python build_books.py`).

## Places where Gemini changed the facts
| Book | Page | Gemini wrote | Correct |
|---|---|---|---|
| 0 | 7 | Omar scored 85 out of 100 | OPRM scored 100 out of 100 on passkey 128K |
| 0 | 8 | facts from "five different parts" of the book | BABILong needs 1–3 facts (qa1–qa3) |
| 0 | 9 | the judge is called "Judge Barnaby" | Judge Manzoor |
| 5 | 6 | fewer photos helped because RWKV could "focus on the big picture" | 0.90 at 4K spacing is a different set of 40 prompts (seeds 0–7); we don't know why it is higher |
| 5 | 10 | the fox is called "Vulpis" | Omar |
| 6 | 4 | the camera robot scored 4 out of 100 on BABILong 128K | base 0.04, pager 0.02 |

Everything else matches the research numbers (`../storybook_prompts.md`, table at the end).
