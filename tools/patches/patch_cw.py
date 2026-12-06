"""Content-word routing (route prefixes "r" / "o") and stage kc4 for big_pager.py."""
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
s = s.replace("\r\n", "\n")


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


rep('''                            ["z_nf", 1, "delta"], ["z_nf", 4, "delta"]]}}
QUICK''', '''                            ["z_nf", 1, "delta"], ["z_nf", 4, "delta"]]},
       # content-word routing: route on the question's rare tokens ("r") or the oracle key tokens ("o") only;
       # compare with the kc3 rows (mean_nf4_state)
       "kc4": {"cells": [["passkey", 16384], ["multikey", 8192], ["multikey", 16384], ["vartrack", 8192],
                         ["vartrack", 16384]], "per_depth": 8, "max_new": 16, "part": "gate2", "gamma": 0.5, "q": 0.9,
               "variants": [["rmean_nf", 4, "state"], ["rmax_nf", 1, "state"], ["rmean_nf", 4, "delta"],
                            ["omean_nf", 4, "state"], ["omax_nf", 1, "state"]]}}
QUICK''')
rep('''"variants": [["z_nf", 1, "delta"], ["mean_nf", 4, "state"]]}}''',
    '''"variants": [["z_nf", 1, "delta"], ["mean_nf", 4, "state"]]},
         "kc4": {"cells": [["multikey", 4096]], "per_depth": 1, "max_new": 16, "part": "gate2",
                 "gamma": 0.5, "q": 0.9, "variants": [["rmean_nf", 4, "state"], ["omax_nf", 1, "state"]]}}''')
rep('''    def fuse(self, o, q, gamma, theta=None, record=None, gate="abs", route="mean", topk=None, readout="state"):''',
    '''    def fuse(self, o, q, gamma, theta=None, record=None, gate="abs", route="mean", topk=None, readout="state",
             tok_mask=None):''')
rep('''first anchor out of routing; it takes rank 1 in most layers under max/z routing. readout "state" fuses
        S_i q, "delta" fuses W_i q (only the anchor's own segment)."""''',
    '''first anchor out of routing; it takes rank 1 in most layers under max/z routing. An "r" or "o" prefix
        (e.g. "rmean_nf") routes on the question tokens in tok_mask only (content words) and locks the choice
        like "max". readout "state" fuses S_i q, "delta" fuses W_i q (only the anchor's own segment)."""''')
rep('''        sr = s[:, :, skip:]                                                             # routing candidates
        kk = min(topk or cfg["top_k"], sr.shape[-1])
        if route in ("max", "z"):
            if self.locked is None or q.shape[1] > 1:
                r = sr
                if route == "z" and sr.shape[-1] > 1:
                    r = (sr - sr.mean(-1, keepdim=True)) / sr.std(-1, keepdim=True).clamp_min(1e-4)
                self.locked = r.amax(0).mean(0).topk(kk).indices + skip''',
    '''        sr = s[:, :, skip:]                                                             # routing candidates
        kk = min(topk or cfg["top_k"], sr.shape[-1])
        content = route[0] in "ro"
        if content or route in ("max", "z"):
            if self.locked is None or q.shape[1] > 1:
                r = sr
                if content:
                    route = route[1:]
                    if tok_mask is not None and tok_mask.shape[0] == sr.shape[0] and tok_mask.any():
                        r = sr[tok_mask]
                if route == "z" and sr.shape[-1] > 1:
                    r = (r - r.mean(-1, keepdim=True)) / r.std(-1, keepdim=True).clamp_min(1e-4)
                self.locked = (r.mean(0) if route == "mean" else r.amax(0)).mean(0).topk(kk).indices + skip''')
rep('''        self.route, self.topk, self.readout = "mean", None, "state"
''', '''        self.route, self.topk, self.readout = "mean", None, "state"
        self.tok_masks = {}        # {"r" / "o": bool mask over the question tokens} for content-word routing
''')
rep('''                                        self.route, self.topk, self.readout)''',
    '''                                        self.route, self.topk, self.readout, self.tok_masks.get(self.route[0]))''')
rep('''                p1 = next(e for _, e, tgt in spans if tgt)
                for v in variants:''', '''                p1 = next(e for _, e, tgt in spans if tgt)
                # content tokens of the question: rare in the context ("r", 1-3 occurrences), or in the target
                # needle(s) but in no other needle ("o", oracle)
                cnt = Counter(ids[1:pq])
                tgt_ids = {t for a, e, tgt in spans if tgt for t in ids[a:e]}
                oth_ids = {t for a, e, tgt in spans if not tgt for t in ids[a:e]}
                run.tok_masks = {"r": torch.tensor([1 <= cnt[t] <= 3 for t in ids[pq:]], device=dev),
                                 "o": torch.tensor([t in tgt_ids and t not in oth_ids for t in ids[pq:]], device=dev)}
                row["n_rare"], row["n_oracle"] = int(run.tok_masks["r"].sum()), int(run.tok_masks["o"].sum())
                if i == 0 and d == cfg["recall"]["depths"][0]:
                    print(f"[{part}] {task} L={L} content tokens: " + "  ".join(
                        f"{m}: {[tok.decode([t]) for t, b in zip(ids[pq:], run.tok_masks[m].tolist()) if b]}"
                        for m in "ro"), flush=True)
                for v in variants:''')
rep('''multi_table(recs, "kc3")''', '''multi_table(recs, "kc3") + multi_table(recs, "kc4")''')
rep('''"kc3": lambda ctx: stage_kc(ctx, "kc3"),''', '''"kc3": lambda ctx: stage_kc(ctx, "kc3"),
          "kc4": lambda ctx: stage_kc(ctx, "kc4"),''')
rep('''import traceback
''', '''import traceback
from collections import Counter
''')
open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", nl))
