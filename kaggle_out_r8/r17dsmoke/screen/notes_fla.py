"""Round 8e (2026-11-23): the notes / entity-graph method on a second architecture (FLA DeltaNet; any FLA model whose
layers have attn.{q,k}_conv1d or attn.{q,k}_proj). Same conditions as big_pager_rwkv7's notes + OPRM stages, on
BABILong. Small models fit one GPU, so with several GPUs the job list is split and one worker runs per GPU.

  base        the end state answers the question
  nb_R4       NoteBank hop 1: top-4 notes by native-query routing replayed after the end state
  nbclean_R4  the same 4 notes read from an empty state
  graph       entity graph with the bAbI name / object lists (as Round 7)
  graph_auto  entity graph without word lists (capitalised words, document-frequency filter; as Round 7b)
  bm25_prf    BM25 + pseudo-relevance feedback at graph_auto's note budget
  oprm8k      OPRM: each 8K chunk read alone from an empty state, lowest-entropy answer

Native features: per layer/head the key and query after the short convolution (or the projections when the layer
has none). Distinctiveness d = 1 - cos(k, mean k of the 512-token chunk); address = 16 random query coordinates at
the most distinctive token of the note (NoteBank).

Round 12 (2026-11-29): Mamba-2 models (e.g. mistralai/Mamba-Codestral-7B-v0.1, transformers' Mamba2ForCausalLM).
The native key is B and the native query is C (per token, per group: B, C are (groups, state_size)), captured by
wrapping transformers' module-level mamba2_chunk_scan (prefill path; every routed segment is > 1 token). Groups
play the role of heads. A 7B model does not fit one T4 in fp16, so it is split by layer over all visible GPUs and
runs as one worker."""
import argparse
import copy
import json
import os
import re
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

from big_pager_rwkv7 import (BABI_INSTR, BABI_OBJECTS, NAMES, _pick, _sentences, auto_ents, babi_ok, bm25_rank,
                             bm25_terms, mcnemar)

DEFAULT_MODEL = "fla-hub/delta_net-1.3B-100B"
CONDS = ["base", "nb_R4", "nbclean_R4", "graph", "graph_auto", "bm25_prf", "oprm8k"]


MAMBA = ("mamba2",)


def model_type(name):
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download(name, "config.json")) as f:
        return json.load(f)["model_type"]


def load(name, dev):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if model_type(name) in MAMBA:
        # no fla import: fla registers its own Mamba-2 whose torch fallback builds an L x L matrix per head
        n = torch.cuda.device_count()
        kw = {"device_map": "auto", "max_memory": {i: "13GiB" for i in range(n)}} if n > 1 else {"device_map": {"": 0}}
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, **kw).eval()
    else:
        import fla  # noqa: F401  (registers the FLA model classes)
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    return model, tok


def is_mamba(model):
    return model.config.model_type in MAMBA


def blocks(model):
    return (model.model if hasattr(model, "model") else model.backbone).layers


def attn_of(layer):
    for n in ("attn", "mixer", "attention"):
        if hasattr(layer, n):
            return getattr(layer, n)
    raise RuntimeError(f"no attention module in {type(layer).__name__}: {[n for n, _ in layer.named_children()]}")


class MambaHook:
    """Mamba-2: captures per-token B (key) and C (query), (T, groups, state_size), at the indexed layers."""
    cur = None

    def __init__(self, model, layers, d_rho=16, seed=0):
        import transformers.models.mamba2.modeling_mamba2 as mod
        self.layers, self.mode, self.buf, self.hs, self.layer = set(layers), None, {}, [], None
        self.layers = list(layers)
        if not getattr(mod.mamba2_chunk_scan, "_notes", False):
            orig = mod.mamba2_chunk_scan

            def fn(*args, **kw):
                h = MambaHook.cur
                if h is not None and h.mode is not None and h.layer in h.layers:
                    B = args[3] if len(args) > 3 else kw["B"]
                    C = args[4] if len(args) > 4 else kw["C"]
                    h.buf[h.layer] = {"k": B[0].float(), "q": C[0].float()}
                return orig(*args, **kw)
            fn._notes = True
            mod.mamba2_chunk_scan = fn
        MambaHook.cur = self
        for li in self.layers:
            m = blocks(model)[li].mixer
            self.hs.append(m.register_forward_pre_hook(lambda mm, a, idx=li: setattr(self, "layer", idx)))
        cfg = model.config
        self.H, self.K = cfg.n_groups, cfg.state_size
        g = torch.Generator().manual_seed(seed)
        self.coords = {li: torch.stack([torch.randperm(self.K, generator=g)[:d_rho] for _ in range(self.H)])
                       for li in self.layers}

    def take(self):
        return Hook.take(self)


class Hook:
    """Captures per-token keys / queries (heads split) at the indexed layers."""

    def __init__(self, model, layers, d_rho=16, seed=0):
        self.layers, self.mode, self.buf, self.hs = layers, None, {}, []
        g = torch.Generator().manual_seed(seed)
        self.coords = {}
        for li in layers:
            a = attn_of(model.model.layers[li])
            H = a.num_heads
            src = {}
            for which in ("q", "k"):
                m = getattr(a, f"{which}_conv1d", None) if getattr(a, "use_short_conv", False) else None
                src[which] = (m, True) if m is not None else (getattr(a, f"{which}_proj"), False)
                self.hs.append(src[which][0].register_forward_hook(self._mk(li, which, H, src[which][1])))
            K = a.head_k_dim
            self.coords[li] = torch.stack([torch.randperm(K, generator=g)[:d_rho] for _ in range(H)])   # (H, d)
        self.H, self.K = H, K

    def _mk(self, li, which, H, is_conv):
        def f(mod, inp, out):
            if self.mode is None:
                return
            x = out[0] if isinstance(out, tuple) else out
            x = x[0].float()                                        # (T, H*K)
            x = x.view(x.shape[0], H, -1)                           # (T, H, K)
            self.buf.setdefault(li, {})[which] = x
        return f

    def take(self):
        out = {}
        for li in self.layers:
            b = self.buf.get(li, {})
            q, k = b.get("q"), b.get("k")
            if q is None or k is None:
                raise RuntimeError(f"no features captured at layer {li} (mode {self.mode}): the hook is not live")
            c = self.coords[li].to(q.device)
            rc = torch.gather(q, 2, c[None].expand(q.shape[0], -1, -1))                          # (T, H, d)
            if self.mode == "write":
                kh = F.normalize(k, dim=-1)
                mu = F.normalize(kh.mean(0), dim=-1)
                out[li] = ((1 - (kh * mu).sum(-1)).cpu(), rc.cpu())
            else:
                out[li] = rc.cpu()
        self.buf = {}
        return out


@torch.no_grad()
def fwd(model, ids, c, dev):
    """One forward continuing from cache c (modified); returns last-token logits and the cache."""
    if is_mamba(model):
        b = model.backbone
        x = torch.tensor([ids], device=b.get_input_embeddings().weight.device)
        out = b(input_ids=x, cache_params=c, use_cache=True)
        w = model.lm_head.weight
        return model.lm_head(out.last_hidden_state[:, -1].to(w.device, w.dtype)), out.cache_params
    out = model(input_ids=torch.tensor([ids], device=dev), past_key_values=c, use_cache=True)
    return out.logits[:, -1], out.past_key_values


@torch.no_grad()
def seg(model, ids, cache, dev):
    """Prefill ids continuing from cache (a deep copy is taken, so the caller's cache is unchanged)."""
    c = copy.deepcopy(cache) if cache is not None else None
    return fwd(model, ids, c, dev)


@torch.no_grad()
def answer(model, q, cache, dev, max_new):
    lg, c = seg(model, q, cache, dev)
    lp = torch.log_softmax(lg.float(), -1)
    ent = float(-(lp.exp() * lp).sum())
    toks = []
    for _ in range(max_new):
        nxt = int(lg.argmax(-1))
        toks.append(nxt)
        lg, c = fwd(model, [nxt], c, dev)
    return ent, toks


def prompt(tok, row):
    q = row["question"].strip()
    m = re.match(r"Where (?:is|was) (.+?)(?: before .*)?\?", q)
    subj = m.group(1) if m else "it"
    lead = subj[0].upper() + subj[1:]
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    pre = bos + tok(BABI_INSTR, add_special_tokens=False)["input_ids"]
    body = tok(row["input"].strip(), add_special_tokens=False)["input_ids"]
    verb = "was" if q.startswith("Where was") else "is"
    qq = tok(f"\n</context>\n\nQuestion: {q}\nAnswer: {lead} {verb} in the", add_special_tokens=False)["input_ids"]
    return pre, body, qq


@torch.no_grad()
def run_job(model, tok, job, dev, log):
    from datasets import load_dataset
    T = {"chunk": 512, "notes_per_chunk": 2, "B": 64, "tail": 32, "max_new": 5, "graph_cap": 16, "per_person": 3,
         "df_max": 0.3, "oprm_chunk": 8192, "conds": CONDS, **job}
    conds, C, mx = T["conds"], T["chunk"], T["max_new"]
    nL = len(blocks(model))
    layers = T.get("layers") or sorted({round(i * (nL - 1) / 7) for i in range(8)})
    hk = (MambaHook if is_mamba(model) else Hook)(model, layers)
    nl = tok("\n", add_special_tokens=False)["input_ids"]
    names_re = re.compile(r"\b(" + "|".join(NAMES) + r")\b")
    data = load_dataset("RMT-team/babilong", T["config"], split=T["task"])
    rows, t0 = [], time.perf_counter()
    for j in range(*T["samples"]):
        tp = time.perf_counter()
        r0 = data[j]
        pre, body, q = prompt(tok, r0)
        ok = lambda out: babi_ok(out, r0["target"])
        qs = r0["question"].strip()
        mo = re.search(r"the (\w+)", qs)
        obj = mo.group(1).lower() if mo else ""
        row = {"task": T["task"], "config": T["config"], "sample": j, "target": r0["target"], "question": qs}
        sid, starts, ends = _sentences(tok, body)
        hk.mode = None
        _, cache = seg(model, pre, None, dev)
        dtok = torch.zeros(len(body))
        Dbuf, Rbuf, notes = {}, {}, []
        for a in range(0, len(body), C):
            b = min(a + C, len(body))
            hk.mode = "write"
            _, cache = seg(model, body[a:b], cache, dev)
            buf = hk.take()
            hk.mode = None
            D = torch.stack([buf[li][0] for li in layers], 1)
            Rc = torch.stack([buf[li][1] for li in layers], 1)
            dtok[a:b] = D.mean((1, 2))
            for t in range(a, b):
                Dbuf[t], Rbuf[t] = D[t - a], Rc[t - a]
            for t in [t for t in Dbuf if t < a - T["tail"]]:
                del Dbuf[t], Rbuf[t]
            if b - a < C:
                continue
            lo = max(0, a - T["tail"])
            allowed = [(lo, b)]
            for _ in range(T["notes_per_chunk"]):
                sp = _pick(dtok, allowed, sid, starts, ends, T["B"])
                if sp is None:
                    break
                s, e = sp
                Dn = torch.stack([Dbuf[t] for t in range(s, e)])
                Rn = torch.stack([Rbuf[t] for t in range(s, e)])
                idx = Dn.argmax(0)
                addr = torch.gather(Rn, 0, idx[None, :, :, None].expand(1, -1, -1, Rn.shape[-1]))[0]
                notes.append({"s": s, "e": e, "addr": F.normalize(addr, dim=-1), "text": tok.decode(body[s:e])})
                s0, e0 = starts[sid[s]], ends[sid[e - 1]]
                allowed = [(x, y) for (x, y) in ((lo, min(b, s0)), (max(lo, e0), b)) if y > x]
        A = torch.stack([n["addr"] for n in notes]) if notes else None
        for n in notes:
            n["ents"] = set(names_re.findall(n["text"])) | {o for o in BABI_OBJECTS if o in n["text"].lower()}
            n["caps"], n["things"] = auto_ents(n["text"])
        dfc = {}
        for n in notes:
            for w in n["caps"]:
                dfc[w] = dfc.get(w, 0) + 1
        common = {w for w, c in dfc.items() if c > T["df_max"] * max(1, len(notes))}
        for n in notes:
            n["caps"] -= common

        def route(qids, Rk):
            if A is None:
                return []
            hk.mode = "query"
            seg(model, qids, cache, dev)
            buf = hk.take()
            hk.mode = None
            u = F.normalize(torch.stack([buf[li] for li in layers], 1), dim=-1)
            sim = torch.einsum("tlhd,nlhd->tnlh", u, A).amax(0)
            votes = torch.bincount(sim.argmax(0).flatten(), minlength=len(notes))
            order = sorted(range(len(notes)), key=lambda i: (-int(votes[i]), i))
            return [i for i in order[:Rk] if votes[i] > 0]

        def ids_of(idx):
            ids = []
            for i in sorted(set(idx), key=lambda i: notes[i]["s"]):
                ids += body[notes[i]["s"]:notes[i]["e"]] + nl
            return ids

        def clean_read(idx):
            ids = ids_of(idx) or tok("Nothing.", add_special_tokens=False)["input_ids"]
            _, c = seg(model, pre + ids, None, dev)
            _, t = answer(model, q, c, dev, mx)
            return tok.decode(t), any(r0["target"].lower() in notes[i]["text"].lower() for i in idx)

        if "base" in conds:
            _, t = answer(model, q, cache, dev, mx)
            out = tok.decode(t)
            row["base"], row["base_out"] = ok(out), out
        top4 = route(q, 4)
        if "nb_R4" in conds:
            ids = ids_of(top4)
            c = seg(model, ids, cache, dev)[1] if ids else cache
            _, t = answer(model, q, c, dev, mx)
            out = tok.decode(t)
            row["nb_R4"], row["nb_R4_out"] = ok(out), out
        if "nbclean_R4" in conds:
            out, has = clean_read(top4)
            row["nbclean_R4"], row["nbclean_R4_out"], row["nbclean_R4_has"] = ok(out), out, has
        if "graph" in conds:                                        # Round 7 graph (bAbI word lists)
            start = set(top4) | {i for i, n in enumerate(notes) if obj and obj in n["ents"]}
            people = set()
            for i in start:
                if obj in notes[i]["ents"] or not obj:
                    people |= {e for e in notes[i]["ents"] if e in NAMES}
            keep = {i for i in start if obj in notes[i]["ents"]}
            keep = set(sorted(keep, key=lambda i: notes[i]["s"])[-6:]) | set(top4)
            for p_ in people:
                mine = sorted([i for i, n in enumerate(notes) if p_ in n["ents"]], key=lambda i: notes[i]["s"])
                keep |= set(mine[-T["per_person"]:])
            keep = sorted(keep, key=lambda i: notes[i]["s"])[-T["graph_cap"]:]
            out, has = clean_read(keep)
            row["graph"], row["graph_out"], row["graph_has"] = ok(out), out, has
        qcaps, qth = auto_ents(qs)
        qthings = {obj} if obj else qth
        hit = lambda n: bool(n["things"] & qthings) or bool(n["caps"] & qcaps)
        objn = sorted([i for i, n in enumerate(notes) if hit(n)], key=lambda i: notes[i]["s"])
        agents = set(qcaps)
        for i in set(objn) | set(top4):
            if hit(notes[i]) or not qthings:
                agents |= notes[i]["caps"]
        keep2 = set(objn[-6:]) | set(top4)
        for p_ in agents:
            mine = sorted([i for i, n in enumerate(notes) if p_ in n["caps"]], key=lambda i: notes[i]["s"])
            keep2 |= set(mine[-T["per_person"]:])
        keep2 = sorted(keep2, key=lambda i: notes[i]["s"])[-T["graph_cap"]:]
        if "graph_auto" in conds:
            out, has = clean_read(keep2)
            row["graph_auto"], row["graph_auto_out"], row["graph_auto_has"] = ok(out), out, has
        if "bm25_prf" in conds:
            docs = [bm25_terms(n["text"]) for n in notes]
            qt = bm25_terms(qs)
            order = bm25_rank(qt, docs)
            order2 = bm25_rank(qt + [w for i in order[:3] for w in docs[i]], docs)
            out, has = clean_read(order2[:max(1, len(keep2))])
            row["bm25_prf"], row["bm25_prf_out"], row["bm25_prf_has"] = ok(out), out, has
        if "oprm8k" in conds:
            cand = []
            for a in range(0, len(body), T["oprm_chunk"]):
                seq = pre + body[a:a + T["oprm_chunk"]]
                blk = T.get("prefill_block", 2048) if is_mamba(model) else len(seq)   # 8K in one pass OOMs a T4 (Mamba torch SSD)
                c = None
                for s0 in range(0, len(seq), blk):
                    _, c = fwd(model, seq[s0:s0 + blk], c, dev)
                e, t = answer(model, q, c, dev, mx)
                cand.append((e, tok.decode(t)))
            best = min(range(len(cand)), key=lambda k: cand[k][0])
            row["oprm8k"], row["oprm8k_out"] = ok(cand[best][1]), cand[best][1]
        row["n_notes"], row["wall_s"] = len(notes), time.perf_counter() - tp
        del cache
        torch.cuda.empty_cache()
        rows.append(row)
        log.write(json.dumps({"event": "fla_row", **row}) + "\n"); log.flush()
        print(f"    [{T['task']} {T['config']} {len(rows)}] #{j} want {r0['target']!r} ({row['wall_s']:.0f}s) notes={len(notes)} "
              + " ".join(f"{c}={row[c]}" for c in conds if c in row), flush=True)
    for h in hk.hs:
        h.remove()
    MambaHook.cur = None
    if rows:
        acc = {c: sum(r[c] for r in rows) / len(rows) for c in conds}
        vs = {c: mcnemar([r["graph_auto"] for r in rows], [r[c] for r in rows]) for c in conds
              if c != "graph_auto" and "graph_auto" in conds}
        print(f"[fla] {T['task']} {T['config']} n={len(rows)} ({time.perf_counter() - t0:.0f}s): "
              + "  ".join(f"{c}:{a:.2f}" for c, a in acc.items()), flush=True)
        print("  graph_auto vs: " + "; ".join(f"{c} +{w}/-{lo} p={p:.4f}" for c, (w, lo, p) in vs.items()), flush=True)
        log.write(json.dumps({"event": "fla", "job": job, "acc": acc, "vs_graph_auto": vs, "n": len(rows)}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--jobs", required=True, help='JSON list of {"task", "config", "samples", ...}')
    ap.add_argument("--worker", type=int, default=None)
    args = ap.parse_args()
    jobs = json.loads(args.jobs)
    ng = torch.cuda.device_count()
    split = model_type(args.model) in MAMBA                         # one worker over all GPUs
    if args.worker is None and ng > 1 and len(jobs) > 1 and not split:          # one worker per GPU, jobs split round-robin
        procs = []
        for g in range(ng):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}
            procs.append(subprocess.Popen([sys.executable, "-u", __file__, "--model", args.model, "--jobs",
                                           json.dumps(jobs[g::ng]), "--worker", str(g)], env=env))
        rcs = [p.wait() for p in procs]
        print(f"[main] workers exit codes {rcs}", flush=True)
        print("[main] done. failed stages: " + ("none" if not any(rcs) else "worker"), flush=True)
        sys.exit(int(any(rcs)))
    dev = "cuda:0"
    t0 = time.perf_counter()
    model, tok = load(args.model, dev)
    print(f"[load] {args.model} on {torch.cuda.get_device_name(0)} x{ng} ({len(blocks(model))} layers, "
          f"{time.perf_counter() - t0:.0f}s)", flush=True)
    os.makedirs("pager_rwkv7_out", exist_ok=True)
    failed = []
    with open(f"pager_rwkv7_out/notes_fla_w{args.worker or 0}.jsonl", "a") as log:
        for job in jobs:
            try:
                run_job(model, tok, job, dev, log)
            except Exception:
                import traceback
                traceback.print_exc()
                failed.append(f"{job.get('task')}-{job.get('config')}")
    print(f"[main] done. failed stages: {', '.join(failed) or 'none'}", flush=True)
    sys.exit(int(bool(failed)))


if __name__ == "__main__":
    main()
