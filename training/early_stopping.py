"""Early stopping callback.

The thesis uses a patience of 20 epochs and a min-delta of 1e-4 on
validation MSE (Table 7.2).  When the validation metric has not
improved by at least ``min_delta`` for ``patience`` consecutive epochs,
training halts and the model is restored to the parameters it held at
the last improvement.

Two small design choices are worth calling out.  The first is that we
store the best state on the CPU rather than the GPU, because the
stopping condition can trigger at any point in training and we want to
avoid paying double GPU memory for the whole duration of a run just to
keep a backup copy around.  The second is that the callback is
side-effect-free when called while training has not yet triggered — it
returns ``False`` until the patience counter fires, at which point it
returns ``True`` and the trainer tears down its own loop.
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn


class EarlyStopping:
    """Early-stop on a monitored scalar, restoring best weights on halt.

    Parameters
    ----------
    patience : int
        Number of epochs without improvement before triggering.
    min_delta : float
        Minimum improvement to reset the patience counter.
    mode : {"min", "max"}
        "min" treats lower values as better (for MSE, RMSE);
        "max" treats higher values as better (for CI, Pearson).
    """

    def __init__(
        self,
        patience: int = 20,
        min_delta: float = 1e-4,
        mode: str = "min",
    ):
        assert mode in {"min", "max"}
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best: Optional[float] = None
        self.best_epoch: int = 0
        self.counter: int = 0
        self._best_state: Optional[dict] = None

    def _is_better(self, current: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "min":
            return current < self.best - self.min_delta
        return current > self.best + self.min_delta

    def step(
        self,
        current: float,
        model: nn.Module,
        epoch: int,
    ) -> bool:
        """Update state, return True if training should stop."""
        if self._is_better(current):
            self.best = float(current)
            self.best_epoch = epoch
            self.counter = 0
            # Snapshot on CPU to avoid doubling GPU memory usage.
            self._best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            return False

        self.counter += 1
        return self.counter >= self.patience

    def restore(self, model: nn.Module) -> None:
        """Load the snapshot of the best-ever state dict back onto ``model``."""
        if self._best_state is None:
            return
        model.load_state_dict(self._best_state)
