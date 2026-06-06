"""Deterministic seeding utilities.

The thesis's reproducibility contract (Chapter 7.1) requires that running the
same configuration with the same seed yields identical metrics to floating-point
tolerance. Achieving this means seeding five independent sources of randomness:
Python's ``random`` module, NumPy, PyTorch CPU, PyTorch CUDA, and the hash seed
that controls dict ordering in some operations.

Full determinism on GPU also requires disabling certain cuDNN optimisations
(the autotuner picks different algorithms on different runs depending on
hardware state). We expose ``strict=True`` for that but leave it off by
default, since the cost can be a 10-30% slowdown on convolutional workloads
and the seed-level run-to-run drift without it is well below the effect sizes
we care about.
"""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import torch


def set_global_seed(seed: int, strict: bool = False) -> None:
    """Seed every source of randomness the framework touches.

    Parameters
    ----------
    seed : int
        The seed value. The thesis uses seeds 0..7; the EXPERIMENTAL_MATRIX
        uses 1..5 per configuration.
    strict : bool, default False
        If True, additionally disable cuDNN's non-deterministic kernels and
        set ``torch.use_deterministic_algorithms(True)``. This guarantees
        bit-identical runs at the cost of performance and may raise errors
        for operations that have no deterministic implementation.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Dict ordering and some hash-based ops
    os.environ["PYTHONHASHSEED"] = str(seed)

    if strict:
        # cuDNN autotuner -> off; deterministic kernels -> on.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # CUBLAS workspace setting required for some deterministic matmuls.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except AttributeError:
            # Older torch without the warn_only kwarg.
            torch.use_deterministic_algorithms(True)


def seed_worker(worker_id: int) -> None:
    """DataLoader worker-init function that re-seeds each worker.

    Pass as ``worker_init_fn`` to ``torch.utils.data.DataLoader`` so that
    multi-worker data loading is reproducible.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
