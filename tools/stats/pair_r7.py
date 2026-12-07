import json,sys
from math import comb
def rows(p,ev):
    return {d['sample']:d for d in map(json.loads,open(p)) if d['event']==ev}
def mcn(b,c):
    n=b+c
    if n==0: return 1.0
    k=min(b,c); return min(1.0,2*sum(comb(n,i) for i in range(k+1))/2**n)
for t in ['1','2','3']:
    o=rows(f'results/raw/round05/tq{t}x32/screen/pager_rwkv7_out/pager_rwkv7.jsonl','teamup_row')
    g=rows(f'results/raw/round07/nq{t}x32/screen/pager_rwkv7_out/pager_rwkv7.jsonl','notes_row')
    ks=sorted(set(o)&set(g)); mism=sum(o[k]['target']!=g[k]['target'] for k in ks)
    oa=[o[k]['oprm8k'] for k in ks]
    print(f'qa{t} n={len(ks)} target_mismatch={mism} OPRM={sum(oa)/len(ks):.2f}', end='')
    for arm in ['nb_R4','hops','graph']:
        a=[g[k][arm] for k in ks]; b=sum(x and not y for x,y in zip(a,oa)); c=sum(y and not x for x,y in zip(a,oa))
        print(f' | {arm}={sum(a)/len(ks):.2f} vsOPRM +{b}/-{c} p={mcn(b,c):.4f}', end='')
    both=sum(g[k]['graph'] or o[k]['oprm8k'] for k in ks)
    print(f' | graph-or-OPRM={both/len(ks):.2f}')
