import sys, random, torch, torch.nn.functional as F
sys.path.insert(0, sys.argv[1])
import big_rwkv7 as R
# reference vs the official RWKV-7 recurrence written in [V, K] layout
g = torch.Generator().manual_seed(1); B,T,H,K = 1,20,2,8
kk = F.normalize(torch.randn(B,T,H,K,generator=g),dim=-1); ag = torch.rand(B,T,H,K,generator=g)
r,k,v = (torch.randn(B,T,H,K,generator=g) for _ in range(3)); w = -0.6*torch.rand(B,T,H,K,generator=g)
s0 = torch.randn(B,H,K,K,generator=g)*0.1
o,S = R.ref_rwkv7(r,w,k,v,-kk,kk*ag,s0)
Svk = s0.transpose(-1,-2).clone(); outs=[]
for t in range(T):
    a,b = -kk[:,t], kk[:,t]*ag[:,t]
    Svk = Svk @ (torch.diag_embed(w[:,t].exp()) + a[...,:,None]*b[...,None,:]) + v[:,t][...,:,None]*k[:,t][...,None,:]
    outs.append(torch.einsum("bhvk,bhk->bhv", Svk, r[:,t]))
print("ref vs official:", (torch.stack(outs,1)-o).abs().max().item(), (Svk.transpose(-1,-2)-S).abs().max().item())
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("fla-hub/rwkv7-7.2B-g0", trust_remote_code=True)
print("bos", tok.bos_token_id, "prefix", R.prefix(tok), type(tok).__name__)
ids, num, (p0,p1,pq) = R.passkey_prompt(tok, 4096, 0.5, random.Random(0))
print(len(ids), num, p0, p1, pq, repr(tok.decode(ids[p0:p1])), repr(tok.decode(ids[pq:])), repr(tok.decode(ids[:30])))
