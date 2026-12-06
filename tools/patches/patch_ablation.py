import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
reps = [
('''QUICK = {''',
'''# layer groups from the needle-fate probe (results_big_probes.md): where the passkey's own copy is gone
# by 4K (local), fades by 16K mostly through decay (middle), or survives (long-memory)
GROUPS = {"local": [0, 1, 2, 5, 6, 12, 18], "middle": [3, 4, 7, 8, 9, 13, 22, 23],
          "long": [10, 11, 14, 15, 16, 17, 19, 20, 21]}
GROUPS["mid_long"] = sorted(GROUPS["middle"] + GROUPS["long"])
CFG["ablation"] = {"lengths": [4096, 8192, 16384], "depths": [0.1, 0.3, 0.5, 0.7, 0.9], "per_depth": 8,
                   "max_new": 12,
                   # (name, anchor, gamma, region, layer group); gamma 0.25 was best on all layers
                   "conditions": [("base", None, 0.0, "question"),
                                  ("post_all_g0.25", "post", 0.25, "question"),
                                  ("post_local", "post", 0.25, "question", "local"),
                                  ("post_middle", "post", 0.25, "question", "middle"),
                                  ("post_long", "post", 0.25, "question", "long"),
                                  ("post_mid_long", "post", 0.25, "question", "mid_long"),
                                  ("pre_middle", "pre", 0.25, "question", "middle"),
                                  ("pre_long", "pre", 0.25, "question", "long")]}
QUICK = {'''),
('''         "oracle2": {"lengths": [4096], "depths": [0.1, 0.9], "per_depth": 2}}''',
'''         "oracle2": {"lengths": [4096], "depths": [0.1, 0.9], "per_depth": 2},
         "ablation": {"lengths": [4096], "depths": [0.1, 0.9], "per_depth": 2}}'''),
('''ALL_STAGES = ["selftest", "diagnose", "oracle", "oracle2", "summary"]''',
'''ALL_STAGES = ["selftest", "diagnose", "oracle", "oracle2", "ablation", "summary"]'''),
('''P = SimpleNamespace(layer=None, states={}, init={}, anchors=None, gamma=0.0, on_features=None)''',
'''P = SimpleNamespace(layer=None, states={}, init={}, anchors=None, gamma=0.0, layers=None, on_features=None)'''),
('''        if P.anchors is not None:
            r = readout''',
'''        if P.anchors is not None and (P.layers is None or li in P.layers):
            r = readout'''),
('''    P.states, P.init, P.anchors, P.gamma, P.on_features = {}, {}, None, 0.0, None''',
'''    P.states, P.init, P.anchors, P.gamma, P.layers, P.on_features = {}, {}, None, 0.0, None, None'''),
('''                for name, anchor, gamma, region in O["conditions"]:
                    P.anchors = None if anchor is None else (s_pre if anchor == "pre" else s_post)
                    P.gamma = gamma''',
'''                for name, anchor, gamma, region, *group in O["conditions"]:
                    P.anchors = None if anchor is None else (s_pre if anchor == "pre" else s_post)
                    P.gamma = gamma
                    P.layers = set(GROUPS[group[0]]) if group else None'''),
('''                    P.anchors = None
                rows.append(row)''',
'''                    P.anchors, P.layers = None, None
                rows.append(row)'''),
('''          "oracle2": lambda ctx: stage_oracle(ctx, "oracle2"), "summary": stage_summary}''',
'''          "oracle2": lambda ctx: stage_oracle(ctx, "oracle2"), "ablation": lambda ctx: stage_oracle(ctx, "ablation"),
          "summary": stage_summary}'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("patched", p)
