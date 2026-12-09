"""Round 23 manifest (Codex design review r6 D1/D4/D7; written 2026-12-09 before any dev or test result).
Freezes which MuSiQue questions are dev / test, the pinned dataset revision, the settings and the code hash, and audits
overlap between partitions (shared single-hop components; test supporting paragraphs that also occur in the padding
pool). CPU only. Usage: python tools/stats/make_r23_manifest.py  -> tools/stats/r23_manifest.json"""
import hashlib, json, random, sys
sys.path.insert(0, "src")
from datasets import load_dataset

REV = "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"
SMOKE = [200, 201, 202]
dev_d = load_dataset("dgslibisey/MuSiQue", revision=REV, split="validation")
train = load_dataset("dgslibisey/MuSiQue", revision=REV, split="train")
order = [i for i in range(len(dev_d)) if dev_d[i]["answerable"]]
random.Random(23).shuffle(order)                    # identical to mh_split(data, 23)
DEV = list(range(0, 20))
TEST = [p for p in range(20, 353) if p not in SMOKE]        # 330 positions; smoke 200-202 excluded
P1 = TEST[:100]                                              # OPRM test subset = positions 20-119
assert len(TEST) == 330 and P1 == list(range(20, 120))
b = open("src/big_pager_rwkv7.py", "rb").read().replace(bytes([13, 10]), bytes([10]))
comp = lambda p: {d["id"] for d in dev_d[order[p]]["question_decomposition"]}
dev_c = set().union(*(comp(p) for p in DEV)); smoke_c = set().union(*(comp(p) for p in SMOKE))
pool_txt = {p["paragraph_text"] for r in train for p in r["paragraphs"]}
sup = lambda p: [x["paragraph_text"] for x in dev_d[order[p]]["paragraphs"] if x["is_supporting"]]
audit = {"test_sharing_component_with_dev": sum(bool(comp(p) & dev_c) for p in TEST),
         "test_sharing_component_with_smoke": sum(bool(comp(p) & smoke_c) for p in TEST),
         "test_with_support_paragraph_in_train_pool": sum(any(t in pool_txt for t in sup(p)) for p in TEST),
         "dev_with_support_paragraph_in_train_pool": sum(any(t in pool_txt for t in sup(p)) for p in DEV)}
hops = lambda ps: {h: sum(len(dev_d[order[p]]["question_decomposition"]) == h for p in ps) for h in (2, 3, 4)}
man = {"written": "2026-12-09", "dataset": "dgslibisey/MuSiQue", "revision": REV, "split": "validation",
       "pad_split": "train", "perm_seed": 23, "n_answerable": len(order), "smoke_positions": SMOKE,
       "dev": {str(p): dev_d[order[p]]["id"] for p in DEV},
       "test": {str(p): dev_d[order[p]]["id"] for p in TEST},
       "p1_positions": P1, "hops_test": hops(TEST), "hops_p1": hops(P1),
       "code_sha256_16": hashlib.sha256(b).hexdigest()[:16],
       "settings": {"length": 131072, "max_new": 24, "graph_cap": 16, "per_person": 3, "df_max": 0.3,
                    "sg_budget": 800, "oprm_chunks_dev": [2048, 8192]}, "audit": audit}
json.dump(man, open("tools/stats/r23_manifest.json", "w"), indent=1)
print(json.dumps({k: v for k, v in man.items() if k not in ("dev", "test", "p1_positions")}, indent=1))
