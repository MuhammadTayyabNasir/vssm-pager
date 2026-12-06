import sys
sys.path.insert(0, sys.argv[1])
import torch
import big_pager as B

H, K, V, m, N, T = 2, 8, 8, 4, 6, 5
cfg = {"sketch_keys": m, "top_k": 4, "temperature": 0.1, "fixed_every": 4}
lp = B.LayerPager("fixed", 0.0, cfg)
torch.manual_seed(0)
basis = torch.eye(K)
for n in range(N):
    lp.S.append(torch.randn(H, V, K).half()); lp.W.append(torch.randn(H, V, K).half())
    key = torch.randn(H, m, K) * 0.05
    key[:, 0] = basis[n]                    # anchor n's sketch matches direction n
    lp.K.append(key.half()); lp.M.append(torch.ones(H, m, dtype=torch.bool)); lp.pos.append(1024 * (n + 1))
q = torch.zeros(1, T, H, K)
q[0, :, :, 0] = 1.0                         # template tokens all match anchor 0 (the sink) ...
q[0, :2, :, 1] = 0.9                        # ... and anchors 1, 2 a bit
q[0, 1, :, 2] = 0.9
q[0, 3, :, :] = 0; q[0, 3, :, 4] = 1.0      # the content token matches anchor 4 only
o = torch.randn(1, T, H, V)
mask = torch.tensor([False, False, False, True, False])
for route, k in [("rmax_nf", 1), ("rmean_nf", 1), ("omean_nf", 2), ("max_nf", 1), ("mean", 1), ("rmax", 1)]:
    lp.locked = None
    out = lp.fuse(o, q, 0.5, route=route, topk=k, tok_mask=mask)
    print(route, k, lp.last_top, tuple(out.shape))
lp.locked = None
lp.fuse(o, q, 0.5, route="rmax_nf", topk=1, tok_mask=torch.zeros(T, dtype=torch.bool))
print("empty mask -> all tokens:", lp.last_top)
lp.fuse(o[:, :1], q[:, :1], 0.5, route="rmax_nf", topk=1, tok_mask=mask)
print("decode step keeps the lock:", lp.last_top)

from transformers import AutoTokenizer
import random
tok = AutoTokenizer.from_pretrained(B.DEFAULT_MODEL)
Rc = B.make_config(False)["recall"]
from collections import Counter
for task in ("passkey", "multikey", "vartrack"):
    ids, num, others, spans, pq = B.task_prompt(tok, task, 8192, 0.3, random.Random(f"x-{task}"), Rc)
    cnt = Counter(ids[1:pq])
    tgt = {t for a, e, g in spans if g for t in ids[a:e]}
    oth = {t for a, e, g in spans if not g for t in ids[a:e]}
    print(task, "r:", [tok.decode([t]) for t in ids[pq:] if 1 <= cnt[t] <= 3 and tok.decode([t]).strip().isalnum() and tok.decode([t]).strip().lower() not in B.STOPWORDS],
          "o:", [tok.decode([t]) for t in ids[pq:] if t in tgt and t not in oth])
