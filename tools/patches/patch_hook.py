import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
reps = [
('''P = SimpleNamespace(layer=None, states={}, init={}, anchors=None, gamma=0.0, layers=None, on_features=None)''',
'''P = SimpleNamespace(layer=None, states={}, init={}, anchors=None, gamma=0.0, layers=None, on_features=None,
                    post_hook=None)  # post_hook(li, o, state, q, k, v, g, beta, kw) -> o: used by big_pager.py'''),
('''            o = (rms_match(r, o32) if P.gamma is None else o32 + P.gamma * rms_match(r, o32)).to(o.dtype)
        return o, state''',
'''            o = (rms_match(r, o32) if P.gamma is None else o32 + P.gamma * rms_match(r, o32)).to(o.dtype)
        if P.post_hook is not None:
            o = P.post_hook(li, o, state, q, k, v, g, beta, kw)
        return o, state'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("patched", p)
