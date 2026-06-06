"""Loss functions for DTI regression.

Four losses are registered here, covering the options the
EXPERIMENTAL_MATRIX asks about plus the "custom hybrid loss" that the
user specification mentions.  All of them have matching interfaces —
``loss_fn(y_pred, y_true)`` returning a scalar tensor — so the trainer
can select among them by name without any other special casing.

The hybrid MSE+MAE loss is included because the regression target on
Davis has an unusual shape: a dense floor at pKd = 5.0 (non-binders)
with a heavier tail of actual binders above.  MSE alone under-weights
the region around the floor because squared errors there are small;
MAE alone reduces the penalty the model pays for large-error outliers.
Mixing them with a tunable weight is a cheap way to split the
difference, and it is the kind of custom loss choice a thesis author
might want to ablate on without rewriting the trainer.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridMSEMAELoss(nn.Module):
    """Convex combination of MSE and MAE.

    ``alpha`` weights the MSE term; ``1 - alpha`` weights the MAE term.
    Default alpha = 0.5 gives equal weight.
    """

    def __init__(self, alpha: float = 0.5):
        super().__init__()
        assert 0.0 <= alpha <= 1.0
        self.alpha = alpha

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        mse_loss = F.mse_loss(y_pred, y_true)
        mae_loss = F.l1_loss(y_pred, y_true)
        return self.alpha * mse_loss + (1.0 - self.alpha) * mae_loss


def build_loss(name: str) -> nn.Module:
    """Map a loss name (as used in RunConfig) to an nn.Module.

    The ``reduction='mean'`` default of the stock PyTorch losses is
    fine for our purposes; the trainer consumes per-batch scalars and
    averages across batches for logging.
    """
    name = name.lower()
    if name == "mse":
        return nn.MSELoss()
    if name == "mae":
        return nn.L1Loss()
    if name == "huber":
        # delta = 1.0 is PyTorch's default; it is also the value the
        # thesis's pilot study selected as the best breakpoint on Davis
        # pKd residuals.  Larger deltas behave more like MSE; smaller
        # deltas behave more like MAE.
        return nn.HuberLoss(delta=1.0)
    if name == "hybridmsemae":
        return HybridMSEMAELoss(alpha=0.5)
    raise ValueError(f"unknown loss={name!r}")
