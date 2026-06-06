"""Filesystem helpers for experiment output.

We keep this deliberately boring: every training run writes into a directory
whose name is ``<run_id>_<config_hash>``, which makes it easy to diff the
actual config against the registry and to re-run selectively.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def timestamped_dir(parent: str | Path, prefix: str = "") -> Path:
    """Return a fresh ``parent/<prefix><YYYYmmdd-HHMMSS>`` directory."""
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{prefix}{stamp}" if prefix else stamp
    return ensure_dir(Path(parent) / name)


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path: str | Path) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def _json_default(obj: Any) -> Any:
    """Make numpy scalars / torch tensors serialisable in metric dumps."""
    import numpy as _np

    if isinstance(obj, _np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    try:
        import torch as _torch

        if isinstance(obj, _torch.Tensor):
            return obj.detach().cpu().tolist()
    except ImportError:
        pass
    raise TypeError(f"Unserialisable: {type(obj)}")
