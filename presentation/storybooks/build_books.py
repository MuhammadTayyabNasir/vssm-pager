"""Build offline storybook pages from the Gemini Storybook share links (2026-11-16).
raw/bookN.json holds the text (t) and image ids (u, cover first) copied from each share page.
Downloads the images to img/bookN_XX.jpg and writes bookN.html plus index.html."""
import json, os, sys, urllib.request, html
D = os.path.dirname(os.path.abspath(__file__))
P = "https://lh3.googleusercontent.com/gg/"
CSS = ("body{margin:0;background:#f6efe3;color:#2b2420;font:19px/1.6 Georgia,serif}main{max-width:760px;margin:auto;padding:24px 16px}"
       "h1{text-align:center;font-size:32px}figure{margin:0 0 36px;background:#fff;border-radius:14px;box-shadow:0 2px 12px #0002;overflow:hidden}"
       "img{width:100%;display:block}figcaption{padding:16px 22px}.n{color:#a07a50;font-size:14px}a{color:#8a5a2b}nav{text-align:center;margin:20px 0}")
os.makedirs(os.path.join(D, "img"), exist_ok=True)
books = sorted(f for f in os.listdir(os.path.join(D, "raw")) if f.endswith(".json"))
from concurrent.futures import ThreadPoolExecutor
def fetch(job):  # download all images in parallel first (one at a time was ~1 per minute)
    p, url = job
    if os.path.exists(p) and os.path.getsize(p) > 1000: return
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60)
        open(p, "wb").write(r.read())
    except Exception as e:
        print(p, e, file=sys.stderr)
jobs = []
for f in books:
    for i, u in enumerate(json.load(open(os.path.join(D, "raw", f), encoding="utf-8"))["u"]):
        jobs.append((os.path.join(D, "img", f"book{f[4:-5]}_{i:02d}.jpg"), P + u + "=s0-mp2"))
with ThreadPoolExecutor(12) as ex: list(ex.map(fetch, jobs))
idx = []
for f in books:
    n = f[4:-5]; b = json.load(open(os.path.join(D, "raw", f), encoding="utf-8"))
    imgs = []
    for i, u in enumerate(b["u"]):
        p = os.path.join(D, "img", f"book{n}_{i:02d}.jpg")
        if not os.path.exists(p) or os.path.getsize(p) < 1000:
            try:
                urllib.request.urlretrieve(P + u + "=s0-mp2", p)
            except Exception as e:
                print(f"book{n} image {i}: {e}", file=sys.stderr); p = None
        imgs.append(p and f"img/book{n}_{i:02d}.jpg")
    t = html.escape(f"Book {n}: {b['title']}")
    h = [f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{t}</title><style>{CSS}</style></head><body><main>',
         f'<nav><a href="index.html">All books</a> · <a href="{b["link"]}">Gemini original</a></nav><h1>{t}</h1>']
    if imgs and imgs[0]: h.append(f'<figure><img src="{imgs[0]}" alt="Cover"></figure>')
    for i, s in enumerate(b["t"]):
        j = b["map"][i] if "map" in b else i + 1  # image index for page i (cover is 0)
        im = imgs[j] if j < len(imgs) and imgs[j] else None
        tag = f"<img src='{im}' alt='Page {i+1}'>" if im else ""
        h.append(f'<figure>{tag}<figcaption><div class="n">Page {i+1}</div>{html.escape(s)}</figcaption></figure>')
    h.append("</main></body></html>")
    open(os.path.join(D, f"book{n}.html"), "w", encoding="utf-8").write("\n".join(h))
    idx.append((n, b["title"], imgs[0] if imgs else None))
    print(f"book{n}: {len(b['t'])} pages, {sum(1 for x in imgs if x)}/{len(imgs)} images")
cards = "".join(f'<figure><a href="book{n}.html">{"<img src=%r alt=%r>" % (c, "") if c else ""}<figcaption>Book {n}: {html.escape(t)}</figcaption></a></figure>' for n, t, c in idx)
open(os.path.join(D, "index.html"), "w", encoding="utf-8").write(
    f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>vSSM-Pager Storybooks</title><style>{CSS}</style></head>'
    f'<body><main><h1>The vSSM-Pager Storybooks</h1>{cards}</main></body></html>')
