"""Atomic checkpoint save/load with hash verification."""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from pathlib import Path

import numpy as np
import torch

from . import __version__


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_save(obj: dict, path: str | Path) -> str:
    """Write atomically: tmp file -> fsync -> hash -> replace -> sidecar hash."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    sha = _sha256(tmp)
    os.replace(tmp, path)
    # fsync directory so the rename survives a crash
    try:
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass
    path.with_name(path.name + ".sha256").write_text(sha + "\n", encoding="utf-8")
    return sha


def verify_sha(path: str | Path) -> bool:
    path = Path(path)
    side = path.with_name(path.name + ".sha256")
    if not side.is_file():
        return False
    return side.read_text(encoding="utf-8").strip() == _sha256(path)


def load_checkpoint(path: str | Path, verify: bool = True) -> dict:
    path = Path(path)
    if verify and path.with_name(path.name + ".sha256").is_file() and not verify_sha(path):
        raise ValueError(f"checkpoint hash mismatch: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"not a Neuralis checkpoint: {path}")
    return ckpt


def env_info() -> dict:
    return {
        "neuralis": __version__,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
    }


def rng_state() -> dict:
    import random

    np_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy_global": np_state,
        "torch": torch.get_rng_state(),
    }


def restore_rng_state(state: dict) -> None:
    import random

    random.setstate(state["python"])
    np.random.set_state(state["numpy_global"])
    torch.set_rng_state(state["torch"])
