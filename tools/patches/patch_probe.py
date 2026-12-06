import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
reps = [
("""    sum log(overwrite ratio) (meaningful for write=False, where they add up to log ||S_T||^2/||S_0||^2).\"\"\"
    H = k.shape[1]
    dec = torch.zeros(H, dtype=torch.float64, device=k.device)
    ovw, lov = torch.zeros_like(dec), torch.zeros_like(dec)
    a = la.exp()
    for t in range(k.shape[0]):
        at, bt = a[t], b[t]
""", """    sum log(overwrite ratio) (meaningful for write=False, where they add up to log ||S_T||^2/||S_0||^2).
    With write=False the map is linear, so S is renormalised every step (old content can fall below the
    FP32 range over thousands of tokens); the ratios are scale-free and S_T is scaled back at the end.\"\"\"
    H = k.shape[1]
    dec = torch.zeros(H, dtype=torch.float64, device=k.device)
    ovw, lov, lscale = torch.zeros_like(dec), torch.zeros_like(dec), torch.zeros_like(dec)
    a = la.exp()
    for t in range(k.shape[0]):
        if not write:
            n = S.pow(2).sum((-1, -2)).sqrt().clamp_min(1e-30)
            S = S / n[:, None, None]
            lscale += torch.log(n).double()
        at, bt = a[t], b[t]
"""),
("""        S = Sa + torch.einsum("hv,hk->hvk", upd, k[t])
    return S, dec, ovw, 2 * la.double().sum(0), lov""",
"""        S = Sa + torch.einsum("hv,hk->hvk", upd, k[t])
    if not write:
        S = S * lscale.exp().float()[:, None, None]
    return S, dec, ovw, 2 * la.double().sum(0), lov"""),
("""    k_, v_, la_, b_ = feats[0][1]
    W0 = torch.randn_like(s_k[0][0].float())
    WT, _, _, lda, lov = propagate(W0, k_, v_, la_, b_, write=False)
    direct = torch.log(WT.pow(2).sum((-1, -2)) / W0.pow(2).sum((-1, -2)))""",
"""    k_, v_, la_, b_ = (x[:64] for x in feats[ctx.n_layers // 2][1])  # short span: no FP32 underflow
    W0 = torch.randn_like(s_k[0][0].float())
    WT, _, _, lda, lov = propagate(W0, k_, v_, la_, b_, write=False)
    direct = torch.log(WT.double().pow(2).sum((-1, -2)) / W0.double().pow(2).sum((-1, -2)))"""),
("""                    "check_log10_direct": torch.log10(eT / e0).tolist(),""",
"""                    "log10_needle_energy": torch.log10(e0).tolist(),"""),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("patched", p)
