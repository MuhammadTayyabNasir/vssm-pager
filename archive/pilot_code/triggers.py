"""Snapshot trigger policies: when should a layer save its state as an anchor?

All triggers see one read block at a time (per-token signals reach the CPU once
per block) and return indices of states to snapshot: i in [0, n) means the
state after token t0+i, and -1 means the state after the previous block's last
token (the forget trigger uses it to save *before* a threshold crossing).

In block mode (`sig.block_only`, the fast paged path) only block-boundary
states exist, so triggers may return only n-1 (this block's end) or -1 (the
previous block's end), and the surprise signal is approximate (measured against
the block-start state).

`level` has one meaning per policy, but always "larger level -> fewer
snapshots", so one bisection (`calibrate_levels` in vssm_pager_core) matches
every policy to the same memory budget:

  fixed    : snapshot interval in tokens
  drift    : threshold on mean-over-heads ||S_t - S_ref||_F / ||S_ref||_F
  surprise : threshold on accumulated mean-over-heads ||v - a S k|| / ||v||
  forget   : -log(tau), threshold on accumulated log forget-gate decay
  hybrid   : (forget level, surprise level); fires when either would
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass
class BlockSignals:
    t0: int                                # global index of the block's first token
    log_alpha: torch.Tensor                # (n, H) log forget gate, <= 0
    surprise: torch.Tensor                 # (n, H) normalized delta-rule error
    states: Optional[torch.Tensor] = None  # (n, H, Dv, Dk), or (1, ...) = block end in block mode
    block_only: bool = False               # fast path: only block-boundary snapshots are possible


class Trigger:
    needs_states = False

    def __init__(self, level):
        self.level = float(level)
        self.reset()

    def reset(self):
        pass

    def decide(self, sig):
        raise NotImplementedError


class FixedInterval(Trigger):
    """Baseline: snapshot every `level` tokens (DART-like fixed chunk spacing)."""

    def decide(self, sig):
        n = sig.log_alpha.shape[0]
        iv = max(1, int(round(self.level)))
        picks = [i for i in range(n) if (sig.t0 + i + 1) % iv == 0]
        if sig.block_only:  # at most one snapshot per block, at its end
            return [n - 1] if picks else []
        return picks


def _rel_drift(S, ref):
    num = (S - ref).flatten(2).norm(dim=-1)            # (m, H)
    den = ref.flatten(1).norm(dim=-1).clamp_min(1e-6)  # (H,)
    return (num / den).mean(-1)                        # (m,)


class L2Drift(Trigger):
    """Snapshot when the state has moved far (relative L2) from the last snapshot.

    The sequence's first state is the initial reference (not a snapshot). This
    is the original vSSM-Pager rule, kept as a baseline: norms also change
    through plain decay, so it fires in bursts early in a sequence.
    """

    needs_states = True

    def reset(self):
        self.ref = None

    def decide(self, sig):
        S = sig.states
        if sig.block_only:  # S is (1, ...): the block-end state
            if self.ref is None:
                self.ref = S[0]
                return []
            if float(_rel_drift(S, self.ref)[0]) > self.level:
                self.ref = S[0]
                return [sig.log_alpha.shape[0] - 1]
            return []
        n = S.shape[0]
        picks = []
        i = 0
        if self.ref is None:
            self.ref, i = S[0], 1
        while i < n:
            hit = (_rel_drift(S[i:], self.ref) > self.level).nonzero()
            if hit.numel() == 0:
                break
            j = i + int(hit[0])
            picks.append(j)
            self.ref = S[j]
            i = j + 1
        return picks

    def decide_dist(self, dist):
        """Block mode for a whole fresh sequence at once (the batched paged path).

        dist[i, j] = drift of block-end state j from block-end state i. Same rule as block-mode
        `decide`; returns (blocks to snapshot at their end, index of the final reference).
        """
        picks, ref = [], None
        for j in range(dist.shape[0]):
            if ref is None:
                ref = j
            elif dist[ref, j] > self.level:
                picks.append(j)
                ref = j
        return picks, ref


class Surprise(Trigger):
    """Snapshot after enough new information was written.

    Accumulates the per-token delta-rule error ||v - a S k|| / ||v|| (mean over
    heads) and fires when the running sum passes `level`. Unlike the forget
    trigger, this also sees overwrites the decay gate cannot.
    """

    def reset(self):
        self.acc = 0.0

    def decide(self, sig):
        if sig.block_only:
            self.acc += float(sig.surprise.mean(-1).sum())
            if self.acc > self.level:
                self.acc = 0.0
                return [sig.log_alpha.shape[0] - 1]
            return []
        picks = []
        for i, x in enumerate(sig.surprise.mean(-1).tolist()):
            self.acc += x
            if self.acc > self.level:
                picks.append(i)
                self.acc = 0.0
        return picks


class ForgetGate(Trigger):
    """Save before you forget.

    c_h = sum of log a_j over the current segment (per head; the segment's first
    token's own gate does not count, it only decays older content). When the
    next step would push the aggregate below log(tau) = -level, the state
    *before* that step is snapshotted and the step starts a new segment.

    Lemma (agg="min"): for every token s and every head, some snapshot p >= s
    (or the live state) holds s with decay weight prod_{j=s+1..p} a_j >= tau.
    Proof: s lies in a segment starting at u <= s; the snapshot p closing it
    satisfies sum_{j=u+1..p} log a_j >= log tau, and dropping the (non-positive)
    terms j <= s only increases the sum. Delta-rule overwrites are not covered;
    that is what the surprise trigger is for. agg="mean" relaxes the guarantee to
    the head-average and snapshots less often.

    Block mode (snapshots only at block ends): c sums whole blocks from the last
    snapshot boundary u. If adding block b crosses log(tau), the end of block b-1
    is snapshotted and c restarts at block b's sum. Every token is then held with
    weight >= min(tau, delta), delta = smallest single-block decay: a segment that
    passed the check keeps sum >= log tau; a segment reset by a crossing block
    holds only that block, whose own sum is >= log delta.
    """

    def __init__(self, level, agg="min"):
        if agg not in ("min", "mean"):
            raise ValueError(f"agg must be 'min' or 'mean', got {agg!r}")
        self.agg = agg
        super().__init__(level)

    def reset(self):
        self.c = None
        self.open = False

    def decide(self, sig):
        la = sig.log_alpha.double().cpu().numpy()
        thr = -self.level
        if sig.block_only:
            blk = la.sum(0)
            if not self.open:  # first block: no earlier boundary to save
                self.open, self.c = True, blk
                return []
            c_new = self.c + blk
            agg = c_new.min() if self.agg == "min" else c_new.mean()
            if agg < thr:
                self.c = blk
                return [-1]          # previous block's end: the last boundary before the crossing
            self.c = c_new
            return []
        picks = []
        for i in range(la.shape[0]):
            if not self.open:  # very first token of the sequence opens a segment
                self.open, self.c = True, np.zeros(la.shape[1])
                continue
            c_new = self.c + la[i]
            agg = c_new.min() if self.agg == "min" else c_new.mean()
            if agg < thr:
                picks.append(i - 1)          # state before this step; -1 = previous block's last
                self.c = np.zeros(la.shape[1])
            else:
                self.c = c_new
        return picks


class Hybrid(Trigger):
    """Forget OR surprise: snapshot when either forgetting mechanism has removed enough.

    The forget gate sees decay; the delta-rule error sees overwrites, which dominate in
    layers that learned a ~ 1. `level` is a pair (forget level, surprise level);
    `calibrate_levels` gives the forget gate half of each layer's snapshot budget and the
    surprise trigger the rest, so the union stays budget-matched against single triggers.
    """

    def __init__(self, level, agg="min"):
        lf, ls = level
        self.forget, self.surprise = ForgetGate(lf, agg), Surprise(ls)
        self.level = (float(lf), float(ls))

    def reset(self):
        self.forget.reset()
        self.surprise.reset()

    def decide(self, sig):
        return sorted(set(self.forget.decide(sig)) | set(self.surprise.decide(sig)))


def make_trigger(policy, level, forget_agg="min"):
    if policy in (None, "none"):
        return None
    if policy == "hybrid":
        return Hybrid(level, forget_agg)
    if policy == "fixed":
        return FixedInterval(level)
    if policy == "drift":
        return L2Drift(level)
    if policy == "surprise":
        return Surprise(level)
    if policy == "forget":
        return ForgetGate(level, forget_agg)
    raise ValueError(f"unknown snapshot policy {policy!r}")
