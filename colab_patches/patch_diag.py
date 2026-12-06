import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
reps = [
('''                    hit, exists = 0, 0     # share of layers whose top-k holds the first anchor after the target
                    for lp in run.lp["fixed"].values():
                        after = [p for p in lp.pos if p >= p1]
                        if after:
                            exists += 1
                            hit += after[0] in lp.last_top
                    row[vkey(v) + "_hit"] = hit / max(1, exists)''',
'''                    hit, exists = 0, 0     # share of layers whose top-k holds the first anchor after the target
                    first = 0              # share of layers whose rank-1 anchor is the prompt's first anchor
                    for lp in run.lp["fixed"].values():
                        after = [p for p in lp.pos if p >= p1]
                        if after:
                            exists += 1
                            hit += after[0] in lp.last_top
                        first += bool(lp.last_top) and lp.last_top[0] == lp.pos[0]
                    row[vkey(v) + "_hit"] = hit / max(1, exists)
                    row[vkey(v) + "_first"] = first / max(1, len(run.lp["fixed"]))'''),
('''        diag = {vkey(v): {"route_hit": sum(r[vkey(v) + "_hit"] for r in rows) / len(rows)} for v in variants}''',
'''        diag = {vkey(v): {"route_hit": sum(r[vkey(v) + "_hit"] for r in rows) / len(rows),
                          "rank1_first": sum(r[vkey(v) + "_first"] for r in rows) / len(rows)} for v in variants}'''),
('''              "  | route hit: " + "  ".join(f"{n}:{v['route_hit']:.2f}" for n, v in diag.items()) +''',
'''              "  | route hit: " + "  ".join(f"{n}:{v['route_hit']:.2f}" for n, v in diag.items()) +
              "  | rank-1 = first anchor: " + "  ".join(f"{n}:{v['rank1_first']:.2f}" for n, v in diag.items()) +'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("patched", p)
