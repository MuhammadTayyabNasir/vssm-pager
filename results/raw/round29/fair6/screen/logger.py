"""Crash-safe experiment logging for Colab.

Every record is one JSON line appended with flush + os.fsync, so a Colab
disconnect loses at most the record being written. Runs are identified by a
stable hash of their config, so a restarted session can skip finished work.

Colab's local disk is wiped when the runtime recycles: always log to the
mounted Google Drive folder returned by `output_dir()`.
"""
import hashlib
import json
import math
import os
from datetime import datetime, timezone

DRIVE_ROOT = "/content/drive"
DEFAULT_SUBDIR = "MyDrive/vssm_pager"


def output_dir(use_drive=True, subdir=DEFAULT_SUBDIR, fallback="./vssm_pager_out"):
    """Mount Google Drive (in Colab) and return the persistent output folder.

    Falls back to a local folder outside Colab, when use_drive is False, or if
    the mount fails, and says so loudly because those results are not durable.
    """
    out = fallback
    if use_drive and os.path.ismount(DRIVE_ROOT):
        out = os.path.join(DRIVE_ROOT, subdir)  # already mounted by the notebook
    elif use_drive:
        try:
            from google.colab import drive  # type: ignore

            if not os.path.ismount(DRIVE_ROOT):
                drive.mount(DRIVE_ROOT)
            out = os.path.join(DRIVE_ROOT, subdir)
        except ImportError:
            print(f"[logger] Not running in Colab; logging to {os.path.abspath(out)}")
        except Exception as e:  # auth refused, timeout, ...
            print(f"[logger] Drive mount failed ({e!r}); logging to {os.path.abspath(out)}. "
                  "These results will NOT survive a runtime reset.")
    else:
        print(f"[logger] Drive disabled; logging to {os.path.abspath(out)} (not durable on Colab)")
    os.makedirs(out, exist_ok=True)
    return out


def run_key(config):
    """Stable 16-hex-char id for a run configuration (dict order does not matter)."""
    blob = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _jsonable(o):
    """json.dumps fallback for tensors, numpy values and other odd types."""
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    try:
        import torch

        if torch.is_tensor(o):
            return o.detach().cpu().tolist()
    except ImportError:
        pass
    return str(o)


def _clean(o):
    """Replace NaN/inf (invalid JSON) with None, recursively."""
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def read_jsonl(path):
    """Yield every parseable record; skips a torn line left by a crash."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


class JSONLLogger:
    """Append-only JSONL metrics log with fsync after every record."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._repair_tail()
        self._done = {r.get("run_key") for r in read_jsonl(path) if r.get("event") == "run_done"}

    def _repair_tail(self):
        # A crash mid-write can leave a line without its newline; the next append
        # would then be glued onto it and both records would be lost.
        if not os.path.exists(self.path) or os.path.getsize(self.path) == 0:
            return
        with open(self.path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            last = f.read(1)
        if last != b"\n":
            with open(self.path, "a", encoding="utf-8") as f:
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())

    def log(self, event, **fields):
        rec = {"event": event, "time": datetime.now(timezone.utc).isoformat(), **fields}
        line = json.dumps(_clean(json.loads(json.dumps(rec, default=_jsonable))))
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        return rec

    def is_done(self, key):
        return key in self._done

    def mark_done(self, key, **fields):
        self.log("run_done", run_key=key, **fields)
        self._done.add(key)

    def records(self, event=None):
        return [r for r in read_jsonl(self.path) if event is None or r.get("event") == event]
