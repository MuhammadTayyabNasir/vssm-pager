"""Three-tier payload store for vSSM-Pager state anchors.

  hot  : GPU, FP16, LRU, `hot_capacity` anchors
  warm : CPU, group-wise absmax INT8/INT4 (pinned when CUDA is present), LRU
  cold : local disk, same quantized bytes, one file per anchor; loads can be
         prefetched on a background thread

Only payloads (the dense state snapshots S_i) live here. Routing keys stay on
the GPU inside the pager, so deciding what to fetch never touches this store.
Every byte that crosses PCIe or hits the disk is counted in `stats`.

Put the cold tier on the VM's local disk (e.g. /content/vssm_cold), not on the
mounted Drive: Drive is a network filesystem and would dominate the latency.
"""
import os
import shutil
import tempfile
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F


def quantize(x, bits=8, group=64):
    """Group-wise symmetric absmax quantization of any float tensor.

    bits=8 -> int8 codes, bits=4 -> two codes packed per uint8, bits=16 -> plain
    FP16 (no quantization; the ablation baseline). Scales are FP16, one per group.
    """
    if bits == 16:
        return {"bits": 16, "data": x.detach().half(), "shape": tuple(x.shape)}
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4, 8 or 16, got {bits}")
    if bits == 4 and group % 2:
        raise ValueError("INT4 packing needs an even group size")
    flat = x.detach().float().reshape(-1)
    numel = flat.numel()
    pad = (-numel) % group
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, group)
    qmax = 127 if bits == 8 else 7
    scale = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    q = torch.round(g / scale).clamp_(-qmax, qmax).to(torch.int8).view(-1)
    if bits == 4:
        u = (q + 8).to(torch.uint8)
        q = u[0::2] | (u[1::2] << 4)
    return {"bits": bits, "group": group, "numel": numel, "shape": tuple(x.shape),
            "data": q, "scale": scale.view(-1).half()}


def dequantize(pkg, device, dtype=torch.float16):
    """Inverse of `quantize`, done on `device` (so only packed bytes cross PCIe)."""
    if pkg["bits"] == 16:
        return pkg["data"].to(device, dtype, non_blocking=True)
    data = pkg["data"].to(device, non_blocking=True)
    if pkg["bits"] == 4:
        lo = (data & 0x0F).to(torch.int16) - 8
        hi = (data >> 4).to(torch.int16) - 8
        q = torch.stack((lo, hi), dim=1).view(-1)
    else:
        q = data
    scale = pkg["scale"].to(device, non_blocking=True).float()
    x = q.float().view(-1, pkg["group"]) * scale.view(-1, 1)
    return x.view(-1)[: pkg["numel"]].view(pkg["shape"]).to(dtype)


def packed_bytes(pkg):
    n = pkg["data"].numel() * pkg["data"].element_size()
    if "scale" in pkg:
        n += pkg["scale"].numel() * pkg["scale"].element_size()
    return n


def _to_cpu(pkg, pin):
    out = dict(pkg)
    for k in ("data", "scale"):
        if k in out:
            t = out[k].cpu()
            out[k] = t.pin_memory() if pin else t
    return out


def _load(path, pin=False):
    try:
        pkg = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 1.13 has no weights_only
        pkg = torch.load(path, map_location="cpu")
    return _to_cpu(pkg, pin) if pin else pkg


class TieredStore:
    """LRU hot (GPU) -> warm (CPU, quantized) -> cold (disk) store keyed by int anchor id."""

    def __init__(self, hot_capacity=32, warm_capacity=128, cold_dir=None, bits=8, group=64,
                 device="cuda", prefetch_workers=2):
        self.hot_capacity = max(0, int(hot_capacity))
        self.warm_capacity = None if warm_capacity is None else max(0, int(warm_capacity))
        self.bits, self.group = bits, group
        self.device = torch.device(device)
        self.pin = self.device.type == "cuda"
        self.cold_dir = None
        if cold_dir is not None:
            os.makedirs(cold_dir, exist_ok=True)
            self.cold_dir = tempfile.mkdtemp(prefix="anchors_", dir=cold_dir)
        self._pool = ThreadPoolExecutor(prefetch_workers) if self.cold_dir else None
        self.hot, self.warm, self.cold = OrderedDict(), OrderedDict(), {}
        self._pending = {}
        self.stats = defaultdict(int)

    # ---- public API -------------------------------------------------------
    def put(self, aid, x):
        self.hot[aid] = x.detach().to(self.device, torch.float16)
        self.hot.move_to_end(aid)
        self.stats["puts"] += 1
        self._evict()

    def has(self, aid):
        return aid in self.hot or aid in self.warm or aid in self.cold

    def get(self, aid):
        """Return the payload as an FP16 tensor on `device`, promoting it to hot."""
        if aid in self.hot:
            self.hot.move_to_end(aid)
            self.stats["hot_hits"] += 1
            return self.hot[aid]
        if aid in self.warm:
            pkg = self.warm.pop(aid)
            self.stats["warm_hits"] += 1
        elif aid in self.cold:
            pkg = self._load_cold(aid)
            self.stats["cold_hits"] += 1
        else:
            raise KeyError(f"anchor {aid} was dropped (warm tier full and no cold tier)")
        if self.device.type == "cuda":
            self.stats["h2d_bytes"] += packed_bytes(pkg)
        x = dequantize(pkg, self.device)
        self.hot[aid] = x  # later demotion re-quantizes this (idempotent up to rounding)
        self._evict()
        return x

    def prefetch(self, aids):
        """Start background disk reads for cold anchors the router expects to need."""
        if self._pool is None:
            return
        for aid in aids:
            if aid in self.cold and aid not in self._pending:
                self._pending[aid] = self._pool.submit(_load, self.cold[aid], self.pin)
                self.stats["prefetches"] += 1

    def report(self):
        hot_b = sum(x.numel() * x.element_size() for x in self.hot.values())
        warm_b = sum(packed_bytes(p) for p in self.warm.values())
        cold_b = sum(os.path.getsize(p) for p in self.cold.values() if os.path.exists(p))
        r = dict(self.stats)
        r.update(hot_anchors=len(self.hot), warm_anchors=len(self.warm), cold_anchors=len(self.cold),
                 hot_bytes=hot_b, warm_bytes=warm_b, cold_bytes=cold_b,
                 resident_bytes=hot_b + warm_b + cold_b)
        return r

    def clear(self):
        for fut in self._pending.values():
            try:
                fut.result()
            except Exception:
                pass
        self._pending.clear()
        for path in self.cold.values():
            try:
                os.remove(path)
            except OSError:
                pass
        self.hot.clear()
        self.warm.clear()
        self.cold.clear()
        self.stats = defaultdict(int)

    def close(self):
        self.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        if self.cold_dir is not None:
            shutil.rmtree(self.cold_dir, ignore_errors=True)

    # ---- internals --------------------------------------------------------
    def _evict(self):
        while len(self.hot) > self.hot_capacity:
            aid, x = self.hot.popitem(last=False)
            pkg = _to_cpu(quantize(x, self.bits, self.group), self.pin)
            if self.device.type == "cuda":
                self.stats["d2h_bytes"] += packed_bytes(pkg)
            self.stats["hot_to_warm"] += 1
            self.warm[aid] = pkg
        while self.warm_capacity is not None and len(self.warm) > self.warm_capacity:
            aid, pkg = self.warm.popitem(last=False)
            if self.cold_dir is None:
                self.stats["dropped"] += 1
                continue
            path = os.path.join(self.cold_dir, f"{aid}.pt")
            torch.save(pkg, path)
            self.stats["disk_write_bytes"] += os.path.getsize(path)
            self.stats["warm_to_cold"] += 1
            self.cold[aid] = path

    def _load_cold(self, aid):
        fut = self._pending.pop(aid, None)
        path = self.cold.pop(aid)
        pkg = fut.result() if fut is not None else _load(path, self.pin)
        self.stats["disk_read_bytes"] += os.path.getsize(path)
        os.remove(path)
        return pkg
