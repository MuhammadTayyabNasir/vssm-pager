"""vSSM-Pager core: a Gated DeltaNet backbone plus the paging / fusion engine.

Gated DeltaNet recurrence (per head, state S in R^{Dv x Dk}):
    S_t = a_t S_{t-1} + b_t (v_t - a_t S_{t-1} k_t) k_t^T
    o_t = S_t q_t
with a_t = exp(log_alpha_t) in (0, 1] the scalar per-head forget gate and
b_t in (0, 1) the delta-rule write strength. q and k are L2-normalized.

Paged inference processes a sequence in read blocks of R tokens. Before each
block the router picks the top-k anchors (snapshots S_i taken before the block)
and every token in the block gets
    y_t = S_t q_t + gamma * sum_i g_{t,i} * RMSmatch(S_i q_t)
where g_{t,i} is a softmax over the token's router scores for the selected
anchors and RMSmatch rescales each retrieved readout to the RMS of the live
readout. gamma = sigmoid(fusion_logit) per layer: fixed (training-free) or
learned with `train_gates` while everything else stays frozen.

Routing never touches payloads: each anchor keeps a small key sketch on the GPU
(the m keys written most strongly in its segment); payloads S_i live in the
tiered store (memory_manager.py) and are fetched only once selected.

Backends: the batched (no-pager) scan uses flash-linear-attention's Triton
kernel if it imports AND matches the reference on a test problem; otherwise a
pure-PyTorch recurrent scan, which runs anywhere, including T4 (sm75) and CPU.

Paged inference has two paths. Fast (default): one fla kernel call per read
block, carrying the state between blocks, so snapshots are block-granular and
the surprise signal is approximated against the block-start state. Exact
(PagerConfig.exact=True): a per-token Python loop with every state and the exact
delta-rule error; roughly 100x slower, kept as the reference.
"""
import math
from dataclasses import dataclass, replace
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from memory_manager import TieredStore
from triggers import BlockSignals, make_trigger


# --------------------------------------------------------------------------
# Scan backends
# --------------------------------------------------------------------------
def gated_delta_scan(q, k, v, log_alpha, beta, return_state=False):
    """Reference recurrent scan in FP32.

    q, k: (B, T, H, Dk) (q already scaled); v: (B, T, H, Dv); log_alpha, beta: (B, T, H).
    Returns o: (B, T, H, Dv), plus the final state (B, H, Dv, Dk) if return_state.
    """
    B, T, H, Dk = k.shape
    Dv = v.shape[-1]
    with torch.autocast(q.device.type, enabled=False):
        q, k, v, beta = q.float(), k.float(), v.float(), beta.float()
        a = log_alpha.float().exp()
        S = q.new_zeros(B, H, Dv, Dk)
        outs = []
        for t in range(T):
            S = S * a[:, t, :, None, None]
            kt = k[:, t]
            err = v[:, t] - torch.einsum("bhvk,bhk->bhv", S, kt)
            S = S + torch.einsum("bhv,bhk->bhvk", beta[:, t, :, None] * err, kt)
            outs.append(torch.einsum("bhvk,bhk->bhv", S, q[:, t]))
        o = torch.stack(outs, 1)
        return (o, S) if return_state else o


def _fla_block_fn(chunk_gated_delta_rule):
    """One read block of one sequence through the fla kernel, carrying the state.

    q (scaled), k: (n, H, Dk); v: (n, H, Dv); log_alpha, beta: (n, H); S0: (H, Dv, Dk).
    Returns o (n, H, Dv) and the block-end state (H, Dv, Dk). fla keeps states as
    (K, V), the transpose of this module's (V, K) layout.
    """
    def run(q, k, v, log_alpha, beta, S0):
        o, s = chunk_gated_delta_rule(q[None].half(), k[None].half(), v[None].half(), log_alpha[None].float(),
                                      beta[None].half(), scale=1.0,
                                      initial_state=S0.transpose(-1, -2)[None].float().contiguous(),
                                      output_final_state=True)
        return o[0].float(), s[0].float().transpose(-1, -2)
    return run


# fn: batched whole-sequence scan; block: per-block scan with state carry (fast paged path), or None
_SCAN = {"fn": gated_delta_scan, "name": "torch", "block": None}


def set_backend(backend="auto", device="cuda"):
    """Pick the batched scan. Returns a one-line status string for the log.

    With fla, also validates carrying the state across blocks (needed by the fast
    paged path); if that check fails, paged inference stays on the exact loop.
    """
    _SCAN.update(fn=gated_delta_scan, name="torch", block=None)
    if backend == "torch" or torch.device(device).type != "cuda":
        return "torch (reference recurrent scan)"
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except Exception as e:
        msg = f"torch (fla import failed: {type(e).__name__})"
        if backend == "fla":
            raise RuntimeError(msg)
        return msg
    try:
        g = torch.Generator(device="cpu").manual_seed(0)
        B, T, H, D = 2, 64, 2, 32
        q = F.normalize(torch.randn(B, T, H, D, generator=g), dim=-1).to(device)
        k = F.normalize(torch.randn(B, T, H, D, generator=g), dim=-1).to(device)
        v = torch.randn(B, T, H, D, generator=g).to(device)
        la = (-torch.rand(B, T, H, generator=g) * 0.2).to(device)
        beta = torch.rand(B, T, H, generator=g).to(device)
        ref = gated_delta_scan(q, k, v, la, beta)
        out = chunk_gated_delta_rule(q.half(), k.half(), v.half(), la.float(), beta.half(), scale=1.0)
        out = out[0] if isinstance(out, tuple) else out
        err = (out.float() - ref).abs().max().item()
        if not math.isfinite(err) or err > 5e-2:
            raise RuntimeError(f"mismatch vs reference (max abs err {err:.3g})")

        def fla_scan(q, k, v, log_alpha, beta):
            o = chunk_gated_delta_rule(q.half(), k.half(), v.half(), log_alpha.float(),
                                       beta.half(), scale=1.0)
            return (o[0] if isinstance(o, tuple) else o).float()

        _SCAN.update(fn=fla_scan, name="fla")
        msg = f"fla chunk_gated_delta_rule (max err vs reference {err:.1e})"
        try:
            block = _fla_block_fn(chunk_gated_delta_rule)
            ref_o, ref_S = gated_delta_scan(q[:1], k[:1], v[:1], la[:1], beta[:1], return_state=True)
            S = torch.zeros(H, D, D, device=device)
            outs = []
            for b0 in range(0, T, 16):  # uneven carry: 4 blocks of 16
                o, S = block(q[0, b0:b0 + 16], k[0, b0:b0 + 16], v[0, b0:b0 + 16], la[0, b0:b0 + 16],
                             beta[0, b0:b0 + 16], S)
                outs.append(o)
            err_o = (torch.cat(outs) - ref_o[0]).abs().max().item()
            err_s = (S - ref_S[0]).abs().max().item()
            if not (err_o < 5e-2 and err_s < 5e-2):
                raise RuntimeError(f"block state carry mismatch (out {err_o:.3g}, state {err_s:.3g})")
            _SCAN["block"] = block
            msg += f"; block carry ok (out {err_o:.1e}, state {err_s:.1e})"
        except Exception as e:
            msg += f"; block carry disabled ({e}) -> paged path uses the exact loop"
        return msg
    except Exception as e:
        msg = f"torch (fla rejected: {e})"
        if backend == "fla":
            raise RuntimeError(msg)
        return msg


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 2
    head_dim: int = 64
    conv_size: int = 4
    mlp_mult: int = 4
    fusion_gamma: float = 0.5  # initial gate value sigmoid(fusion_logit)
    # "slow": a_t ~ 0.98-0.995 at init, training learns where to forget. Small models trained
    # briefly with the Mamba-2 init ("mamba2", a_t down to ~0.2) plateau on MQAR (57% vs 100%
    # recall on a 4-pair smoke test, same 750 steps).
    decay_init: str = "slow"


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class GatedDeltaNet(nn.Module):
    """Gated DeltaNet token mixer (short conv, L2-normed q/k, Mamba-2-style decay)."""

    def __init__(self, cfg):
        super().__init__()
        d, H, D = cfg.d_model, cfg.n_heads, cfg.head_dim
        self.H, self.D = H, D
        self.qkv = nn.Linear(d, 3 * H * D, bias=False)
        self.conv = nn.Conv1d(3 * H * D, 3 * H * D, cfg.conv_size, groups=3 * H * D,
                              padding=cfg.conv_size - 1)
        self.a_proj = nn.Linear(d, H)
        self.b_proj = nn.Linear(d, H)
        self.g_proj = nn.Linear(d, H * D, bias=False)
        self.o_proj = nn.Linear(H * D, d, bias=False)
        self.o_norm = RMSNorm(D)
        if cfg.decay_init == "mamba2":
            A = torch.empty(H).uniform_(1, 16)
            lo, hi = 1e-3, 0.1
        elif cfg.decay_init == "slow":
            A = torch.ones(H)
            lo, hi = 5e-3, 2e-2
        else:
            raise ValueError(f"unknown decay_init {cfg.decay_init!r}")
        self.A_log = nn.Parameter(torch.log(A))
        dt = torch.exp(torch.rand(H) * (math.log(hi) - math.log(lo)) + math.log(lo))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        g0 = min(max(cfg.fusion_gamma, 1e-4), 1 - 1e-4)
        self.fusion_logit = nn.Parameter(torch.tensor(math.log(g0 / (1 - g0))))

    def features(self, x):
        B, T, _ = x.shape
        H, D = self.H, self.D
        qkv = self.conv(self.qkv(x).transpose(1, 2))[..., :T]
        qkv = F.silu(qkv).transpose(1, 2).reshape(B, T, 3, H, D)
        q, k, v = qkv.unbind(2)
        q = F.normalize(q.float(), dim=-1)
        k = F.normalize(k.float(), dim=-1)
        log_alpha = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias)
        beta = torch.sigmoid(self.b_proj(x).float())
        return q, k, v.float(), log_alpha, beta

    def forward(self, x, pager_layer=None):
        B, T, _ = x.shape
        q, k, v, la, beta = self.features(x)
        if pager_layer is None:
            o = _SCAN["fn"](q * self.D ** -0.5, k, v, la, beta)
        else:
            o = pager_layer.run(self, q, k, v, la, beta)
        o = self.o_norm(o) * F.silu(self.g_proj(x).float()).view(B, T, self.H, self.D)
        return self.o_proj(o.reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h = cfg.d_model, cfg.mlp_mult * cfg.d_model
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.mix = GatedDeltaNet(cfg)
        self.w12 = nn.Linear(d, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x, pager_layer=None):
        x = x + self.mix(self.n1(x), pager_layer).float()
        a, b = self.w12(self.n2(x)).chunk(2, -1)
        return x + self.w3(F.silu(a) * b).float()


class GDNLM(nn.Module):
    """Small Gated DeltaNet language model with tied embeddings."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None and m.bias.shape[0] != 0:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, pager=None):
        x = self.emb(idx).float()
        for i, blk in enumerate(self.blocks):
            x = blk(x, None if pager is None else pager.layers[i])
        return F.linear(self.norm(x), self.emb.weight)

    def fusion_gammas(self):
        return [torch.sigmoid(b.mix.fusion_logit).item() for b in self.blocks]


# --------------------------------------------------------------------------
# Pager
# --------------------------------------------------------------------------
@dataclass
class PagerConfig:
    policy: str = "fixed"            # none | fixed | drift | surprise | forget
    level: float = 256.0             # see triggers.py; larger -> fewer snapshots
    fusion: bool = True
    gamma: Optional[float] = None    # fixed fusion weight; None -> use each layer's learned gate
    top_k: int = 4
    read_block: int = 64
    router: str = "maxsim"           # maxsim (m strongest-written keys) | mean (one mean key)
    router_keys: int = 8
    temperature: float = 0.1
    forget_agg: str = "min"
    hot_capacity: int = 32           # anchors, all layers together, FP16 on GPU
    warm_capacity: Optional[int] = 128
    cold_dir: Optional[str] = None
    bits: int = 8
    group: int = 64
    count_only: bool = False         # calibration mode: run triggers, store nothing, no fusion
    # False: fast path (one fla kernel call per read block; snapshots only at block boundaries,
    # surprise approximated against the block-start state). True: exact per-token Python loop.
    # The fast path needs the fla backend on CUDA and silently uses the exact loop otherwise.
    exact: bool = False


class Pager:
    """Per-sequence paging state for every layer plus one shared tiered store."""

    def __init__(self, cfg, n_layers, device, levels=None):
        if cfg.count_only:
            cfg = replace(cfg, fusion=False)
        self.cfg = cfg
        self.device = torch.device(device)
        self.store = None
        if cfg.policy != "none" and not cfg.count_only:
            self.store = TieredStore(cfg.hot_capacity, cfg.warm_capacity, cfg.cold_dir,
                                     cfg.bits, cfg.group, device)
        levels = list(levels) if levels is not None else [cfg.level] * n_layers
        self.layers = [LayerPager(self, i, levels[i]) for i in range(n_layers)]
        self._next_id = 0
        self.path = None  # "fast" or "exact", set by the first forward

    def new_id(self):
        self._next_id += 1
        return self._next_id

    def reset(self):
        if self.store is not None:
            self.store.clear()
        for lp in self.layers:
            lp.reset()

    def report(self):
        rep = {"anchors_per_layer": [lp.n_snapshots for lp in self.layers],
               "anchors": sum(lp.n_snapshots for lp in self.layers),
               "key_bytes": sum(lp.key_bytes() for lp in self.layers),
               "retrievals": sum(lp.retrievals for lp in self.layers),
               "fast_path": self.path == "fast"}
        if self.store is not None:
            rep.update(self.store.report())
        rep["total_mb"] = (rep.get("resident_bytes", 0) + rep["key_bytes"]) / 2 ** 20
        return rep

    def close(self):
        if self.store is not None:
            self.store.close()


class LayerPager:
    def __init__(self, pager, index, level):
        self.p, self.index, self.level = pager, index, float(level)
        self.trigger = make_trigger(pager.cfg.policy, level, pager.cfg.forget_agg)
        self.reset()

    def reset(self):
        self.n_snapshots = 0
        self.retrievals = 0
        self.positions: List[int] = []
        self.ids: List[int] = []
        self._keys, self._masks = [], []
        self._stack = None
        self.seg_k = self.seg_w = None
        self.seg_start = 0
        self.prev_state = None
        if self.trigger is not None:
            self.trigger.reset()

    def key_bytes(self):
        return sum(k.numel() * k.element_size() + m.numel() for k, m in zip(self._keys, self._masks))

    # ---- main loop ---------------------------------------------------------
    def run(self, layer, q, k, v, la, beta):
        cfg = self.p.cfg
        B, T, H, Dk = q.shape
        if B != 1:
            raise ValueError("paged inference runs one sequence at a time (batch size 1)")
        scale = Dk ** -0.5
        store_on = self.p.store is not None
        block_fn = None if cfg.exact or not q.is_cuda else _SCAN["block"]
        self.p.path = "exact" if block_fn is None else "fast"
        with torch.autocast(q.device.type, enabled=False):
            q, k, v, la, beta = q[0], k[0], v[0], la[0], beta[0]
            a = la.exp()
            Dv = v.shape[-1]
            S = q.new_zeros(H, Dv, Dk)
            gamma = (torch.tensor(cfg.gamma, device=q.device) if cfg.gamma is not None
                     else torch.sigmoid(layer.fusion_logit.float()))
            blocks = []
            for b0 in range(0, T, cfg.read_block):
                b1 = min(T, b0 + cfg.read_block)
                # 1. route + fetch: only anchors snapshotted before this block are eligible
                fused = None
                if cfg.fusion and store_on and self.ids:
                    fused = self._retrieve(q[b0:b1], scale)
                # 2. scan the block
                if block_fn is not None:
                    # fast path: one fused kernel call per block; only the block-end state exists, and the
                    # per-token surprise is approximated against the block-start state (one batched matmul)
                    e = v[b0:b1] - torch.einsum("hvk,nhk->nhv", S, k[b0:b1])
                    y, S = block_fn(q[b0:b1] * scale, k[b0:b1], v[b0:b1], la[b0:b1], beta[b0:b1], S)
                    states = {b1 - b0 - 1: S}
                else:
                    # exact path: per-token loop, every state and the exact delta-rule error
                    ys, states, errs = [], [], []
                    for t in range(b0, b1):
                        S = S * a[t][:, None, None]
                        et = v[t] - torch.einsum("hvk,hk->hv", S, k[t])
                        S = S + torch.einsum("hv,hk->hvk", beta[t][:, None] * et, k[t])
                        ys.append(torch.einsum("hvk,hk->hv", S, q[t]) * scale)
                        states.append(S)
                        errs.append(et)
                    y = torch.stack(ys)                               # (n, H, Dv)
                    e = torch.stack(errs)
                # 3. fusion with RMS-matched retrieved readouts
                if fused is not None:
                    r, g = fused                                      # (n,H,k,Dv), (n,H,k)
                    rms_y = y.pow(2).mean(-1, keepdim=True).add(1e-12).sqrt()
                    rms_r = r.pow(2).mean(-1, keepdim=True).add(1e-12).sqrt()
                    r = r * (rms_y.unsqueeze(2) / rms_r)
                    y = y + gamma * (g.unsqueeze(-1) * r).sum(2)
                blocks.append(y)
                # 4. triggers -> snapshots (they become eligible from the next block on)
                if self.trigger is not None:
                    e = e.detach()
                    surprise = e.norm(dim=-1) / (v[b0:b1].detach().norm(dim=-1) + 1e-6)
                    if not self.trigger.needs_states:
                        st_sig = None
                    elif block_fn is not None:
                        st_sig = S.detach().unsqueeze(0)              # block-end state only
                    else:
                        st_sig = torch.stack(states).detach()
                    sig = BlockSignals(b0, la[b0:b1].detach(), surprise, st_sig, block_only=block_fn is not None)
                    picks = self.trigger.decide(sig)
                    if store_on:
                        self._append_segment(k[b0:b1].detach(), beta[b0:b1].detach() * e.norm(dim=-1))
                    for j in picks:
                        st = states[j] if j >= 0 else self.prev_state
                        if st is not None:
                            self._snapshot(b0 + j, st)
                self.prev_state = S.detach()
            return torch.cat(blocks).unsqueeze(0)

    # ---- snapshots ---------------------------------------------------------
    def _append_segment(self, kb, wb):
        if self.seg_k is None:
            self.seg_k, self.seg_w = kb, wb
        else:
            self.seg_k = torch.cat((self.seg_k, kb))
            self.seg_w = torch.cat((self.seg_w, wb))

    def _snapshot(self, pos, state):
        self.n_snapshots += 1
        self.positions.append(pos)
        if self.p.store is None:
            return
        n_take = pos - self.seg_start + 1
        if n_take <= 0 or self.seg_k is None:
            return
        ks, ws = self.seg_k[:n_take], self.seg_w[:n_take]
        self.seg_k, self.seg_w = self.seg_k[n_take:], self.seg_w[n_take:]
        self.seg_start = pos + 1
        key, mask = self._make_key(ks, ws)
        aid = self.p.new_id()
        self.p.store.put(aid, state.detach())
        self.ids.append(aid)
        self._keys.append(key.half())
        self._masks.append(mask)
        self._stack = None

    def _make_key(self, ks, ws):
        """Router sketch for one segment: (H, m, D) unit keys and a (H, m) validity mask."""
        cfg = self.p.cfg
        n, H, D = ks.shape
        if cfg.router == "mean":
            return F.normalize(ks.mean(0), dim=-1).unsqueeze(1), torch.ones(H, 1, dtype=torch.bool,
                                                                             device=ks.device)
        m = cfg.router_keys
        m_eff = min(m, n)
        idx = ws.topk(m_eff, dim=0).indices                               # (m_eff, H)
        key = torch.gather(ks, 0, idx.unsqueeze(-1).expand(-1, -1, D)).transpose(0, 1)
        mask = torch.ones(H, m, dtype=torch.bool, device=ks.device)
        if m_eff < m:
            key = torch.cat((key, key.new_zeros(H, m - m_eff, D)), 1)
            mask[:, m_eff:] = False
        return key, mask

    def _retrieve(self, qb, scale):
        cfg = self.p.cfg
        if self._stack is None:
            self._stack = (torch.stack(self._keys).float(), torch.stack(self._masks))
        K, M = self._stack                                                # (N,H,m,D), (N,H,m)
        sims = torch.einsum("rhd,nhmd->rhnm", qb, K)
        sims = sims.masked_fill(~M.permute(1, 0, 2).unsqueeze(0), -1e4)
        s = sims.amax(-1)                                                 # (r, H, N)
        block_score = s.mean((0, 1))
        alive = torch.tensor([self.p.store.has(a) for a in self.ids], device=s.device)
        if not bool(alive.any()):
            return None
        block_score = block_score.masked_fill(~alive, float("-inf"))
        kk = min(cfg.top_k, int(alive.sum()))
        order = block_score.topk(min(2 * kk, int(alive.sum()))).indices.tolist()
        top = order[:kk]
        pay = torch.stack([self.p.store.get(self.ids[i]) for i in top]).float()  # (k,H,Dv,Dk)
        self.p.store.prefetch([self.ids[i] for i in order[kk:]])
        self.retrievals += 1
        g = torch.softmax(s[:, :, top] / cfg.temperature, dim=-1)        # (r, H, k)
        r = torch.einsum("khvd,rhd->rhkv", pay, qb) * scale
        return r, g


# --------------------------------------------------------------------------
# Budget calibration and gate training
# --------------------------------------------------------------------------
@torch.no_grad()
def count_snapshots(model, pager_cfg, levels, seqs, device):
    """Mean snapshots per layer per sequence with the given per-layer levels."""
    pager = Pager(replace(pager_cfg, count_only=True), len(model.blocks), device, levels)
    totals = [0.0] * len(model.blocks)
    for x in seqs:
        pager.reset()
        with _autocast(device):
            model(x.to(device), pager)
        for i, lp in enumerate(pager.layers):
            totals[i] += lp.n_snapshots
    return [t / len(seqs) for t in totals]


@torch.no_grad()
def calibrate_levels(model, pager_cfg, seqs, target, device, iters=20, lo=1e-9, hi=1e5):
    """Per-layer levels giving ~`target` snapshots per layer per sequence.

    Fixed interval is set directly; adaptive policies use a log-space bisection.
    Calibration runs without fusion, so a layer's count does not depend on the
    other layers' levels and all layers are bisected together. The range reaches
    down to 1e-9 because trained layers can learn a_t ~ 1 (almost no decay), and
    then even a tiny forget threshold yields few snapshots; such a layer may stay
    under budget, which the memory column of the results records.
    """
    L = len(model.blocks)
    if pager_cfg.policy == "fixed":
        T = seqs[0].shape[1]
        return [max(1.0, float(T // max(1, target)))] * L
    llo, lhi = [math.log(lo)] * L, [math.log(hi)] * L
    for _ in range(iters):
        mids = [math.exp((a + b) / 2) for a, b in zip(llo, lhi)]
        counts = count_snapshots(model, pager_cfg, mids, seqs, device)
        for i in range(L):
            if counts[i] > target:
                llo[i] = math.log(mids[i])   # too many snapshots -> raise the level
            else:
                lhi[i] = math.log(mids[i])
    return [math.exp((a + b) / 2) for a, b in zip(llo, lhi)]


def train_gates(model, pager_cfg, levels, batch_fn, steps, device, lr=0.05, logger=None, tag="gates"):
    """Fit only the per-layer fusion gates; every other weight stays frozen."""
    gates = [b.mix.fusion_logit for b in model.blocks]
    saved = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    for g in gates:
        g.requires_grad_(True)
    opt = torch.optim.Adam(gates, lr=lr)
    pager = Pager(replace(pager_cfg, gamma=None), len(model.blocks), device, levels)
    model.train()
    try:
        for step in range(steps):
            x, y, m = batch_fn(step)
            pager.reset()
            with _autocast(device):
                logits = model(x, pager)
            loss = F.cross_entropy(logits.float()[m], y[m])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if logger is not None and (step % 10 == 0 or step == steps - 1):
                logger.log("gate_train", tag=tag, step=step, loss=loss.item(), gammas=model.fusion_gammas())
    finally:
        pager.close()
        model.eval()
        for n, p in model.named_parameters():
            p.requires_grad_(saved[n])
    return model.fusion_gammas()


def _autocast(device):
    dev = torch.device(device)
    return torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda")
