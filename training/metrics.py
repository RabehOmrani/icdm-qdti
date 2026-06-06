"""Evaluation metrics.

Four metrics are reported per test set, following Chapter 7.5 of the
thesis: concordance index (primary), root-mean-squared error, mean
absolute error, and Pearson correlation.

The concordance index deserves a brief aside because it is the most
commonly mis-implemented metric in the DTI literature.  CI counts the
proportion of correctly ordered pairs among all pairs of examples with
distinct labels:

    CI = ( #concordant + 0.5 * #tied_predictions ) / #comparable

A comparable pair is one for which ``y_true[i] != y_true[j]``.  A
concordant pair is one for which ``y_pred[i] < y_pred[j]`` when
``y_true[i] < y_true[j]``, or the reverse.  The 0.5 factor on tied
predictions — where the predicted values are equal despite the true
values being different — is the standard convention.

The naive O(n^2) implementation is fine for toy problems but blows up
at ~3,000 KIBA test points.  The vectorised implementation below
constructs the pair comparison in chunks of the prediction tensor so
memory stays bounded by ``chunk_size * n``, which is typically tens
of megabytes at chunk_size=512 and a few thousand test points.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch


@torch.no_grad()
def rmse(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """Root-mean-squared error."""
    diff = y_pred.flatten() - y_true.flatten()
    return float(torch.sqrt((diff * diff).mean()).item())


@torch.no_grad()
def mae(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """Mean absolute error."""
    diff = y_pred.flatten() - y_true.flatten()
    return float(diff.abs().mean().item())


@torch.no_grad()
def pearson(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """Pearson correlation coefficient."""
    a = y_pred.flatten().double()
    b = y_true.flatten().double()
    a = a - a.mean()
    b = b - b.mean()
    denom = torch.sqrt((a * a).sum() * (b * b).sum())
    if denom.item() == 0.0:
        return 0.0
    return float(((a * b).sum() / denom).item())


@torch.no_grad()
def concordance_index(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    chunk_size: int = 512,
) -> float:
    """Vectorised concordance index.

    This implementation iterates over chunks of ``y_pred`` and, for each
    chunk, constructs the full (chunk_size, n) comparison matrix.  Memory
    scales as O(chunk_size * n); at chunk_size=512 and n=30,000 this is
    about 60 MiB in float32, well within any reasonable budget.

    The exact formula:

        numer = sum_{i < j, y_t[i] != y_t[j]} [
            1[(y_p[i] - y_p[j]) * (y_t[i] - y_t[j]) > 0]
            + 0.5 * 1[y_p[i] == y_p[j]]
        ]
        denom = number of comparable (i, j) with i < j
        CI = numer / denom

    We avoid the ``i < j`` constraint by computing over all ordered pairs
    and dividing the sums by 2; the result is algebraically identical.
    """
    p = y_pred.flatten().detach().cpu()
    t = y_true.flatten().detach().cpu()
    n = p.numel()
    if n < 2:
        return 0.0

    numer = 0.0
    denom = 0.0
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        p_chunk = p[start:end].unsqueeze(1)   # (c, 1)
        t_chunk = t[start:end].unsqueeze(1)   # (c, 1)

        dp = p_chunk - p.unsqueeze(0)         # (c, n)
        dt = t_chunk - t.unsqueeze(0)         # (c, n)

        comparable = (dt != 0)                # (c, n) bool
        concordant = ((dp * dt) > 0) & comparable
        tied_pred = (dp == 0) & comparable

        numer += float(concordant.sum().item()) + 0.5 * float(tied_pred.sum().item())
        denom += float(comparable.sum().item())

    if denom == 0.0:
        return 0.0
    # Each comparable pair (i, j) is counted twice (once as (i,j), once as
    # (j,i)); both numerator and denominator double, so the ratio is correct.
    return numer / denom


def all_metrics(y_pred: torch.Tensor, y_true: torch.Tensor) -> Dict[str, float]:
    """Compute every reported metric in one call."""
    return {
        "rmse": rmse(y_pred, y_true),
        "mae": mae(y_pred, y_true),
        "pearson": pearson(y_pred, y_true),
        "ci": concordance_index(y_pred, y_true),
    }


# ---------------------------------------------------------------------------
# Bootstrap CIs for reporting
# ---------------------------------------------------------------------------
def bootstrap_metric(
    metric_fn,
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, float]:
    """Return mean + (1 - alpha) bootstrap CI of ``metric_fn`` by resampling.

    Matches Chapter 7.5 of the thesis (bootstrap CIs with 10,000
    resamples); we default to 1,000 because that is enough for stable
    95% CIs on the test-set sizes we see and keeps the per-run logging
    cheap enough that it can run on every run without hesitation.
    """
    rng = np.random.default_rng(seed)
    p = y_pred.flatten().cpu().numpy()
    t = y_true.flatten().cpu().numpy()
    n = p.shape[0]
    values = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        values[b] = metric_fn(
            torch.from_numpy(p[idx]),
            torch.from_numpy(t[idx]),
        )
    mean = float(values.mean())
    lo = float(np.quantile(values, alpha / 2))
    hi = float(np.quantile(values, 1 - alpha / 2))
    return {"mean": mean, "lo": lo, "hi": hi}
