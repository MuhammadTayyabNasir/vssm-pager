"""Round 25 Stage B manifest: freezes test questions, settings, rules and code hash before any test job.
CPU only. Usage: python tools/stats/make_r25_manifest.py <n_test>  -> tools/stats/r25_manifest.json"""
import hashlib, json, random, sys
from datasets import load_dataset

N = int(sys.argv[1])
REV = "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"
d = load_dataset("dgslibisey/MuSiQue", revision=REV, split="validation")
order = [i for i in range(len(d)) if d[i]["answerable"]]
random.Random(23).shuffle(order)                    # identical to mh_split(data, 23)
TEST = list(range(540, 540 + N))
comp = lambda p: {x["id"] for x in d[order[p]]["question_decomposition"]}
dev_c = set().union(*(comp(p) for p in range(500, 540)))
b = open("src/big_pager_rwkv7.py", "rb").read().replace(b"\r\n", b"\n")
man = {"dataset": "dgslibisey/MuSiQue", "revision": REV, "split": "validation", "pad_split": "train", "perm_seed": 23,
       "n_answerable": len(order), "n_test": N, "test": {str(p): d[order[p]]["id"] for p in TEST},
       "hops": {h: sum(len(d[order[p]]["question_decomposition"]) == h for p in TEST) for h in (2, 3, 4)},
       "audit": {"test_sharing_component_with_dev_500_539": sum(bool(comp(p) & dev_c) for p in TEST)},
       "settings": {"L": 1000, "budget": 800, "topk": 3, "max_new": 20, "length": 131072},
       "rules": {"ni_margin_f1": 0.05, "boot": 10000, "flips": 100000, "seed": 25},
       "code_sha256_16": hashlib.sha256(b).hexdigest()[:16]}
json.dump(man, open("tools/stats/r25_manifest.json", "w"), indent=1)
print(json.dumps({k: v for k, v in man.items() if k != "test"}, indent=1))
