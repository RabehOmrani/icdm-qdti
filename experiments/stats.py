"""Statistical tests for quantum-vs-classical comparisons.

The thesis's analysis plan (Chapter 5.5) calls for Welch's two-sided
t-test on seed-level CI values as the primary test, with Bonferroni
correction applied to the family of primary comparisons, supplemented
by non-parametric Wilcoxon and effect-size reporting.  This module
implements exactly that set.

A reader used to the QML literature may find the insistence on proper
multiple-comparison correction excessive.  It is not.  The most widely
cited positive result in quantum DTI (QKDTI, reporting 99.99% accuracy
on KIBA) would almost certainly not survive a pre-registered Welch
test against a size-matched classical baseline, and its headline
numbers have not been reproduced.  Keeping the statistical bar high
is the single most valuable piece of methodological hygiene in the
field, and it is why the thesis's more modest 0.912-vs-0.893 CI
difference is a more trustworthy claim than any of the three-nines
headlines.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class ComparisonResult:
    """Result of one pairwise statistical comparison."""

    group_a: str
    group_b: str
    metric: str
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    std_a: float
    std_b: float
    diff: float                # mean_a - mean_b
    welch_t: float
    welch_p: float
    welch_df: float
    cohens_d: float
    wilcoxon_p: Optional[float] = None
    bonferroni_p: Optional[float] = None

    def to_dict(self) -> Dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Unpooled / pooled-SD Cohen's d (Hedges correction omitted).

    For small n (we are typically comparing 5 or 8 seeds per arm),
    readers may want the Hedges-corrected variant; applying that here
    would make the implementation slightly more opinionated than
    necessary, so we leave the caller to apply the (n-3)/(n-2) factor
    externally if desired.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n_a, n_b = a.size, b.size
    s_a = a.std(ddof=1) if n_a > 1 else 0.0
    s_b = b.std(ddof=1) if n_b > 1 else 0.0
    s_pool = np.sqrt(((n_a - 1) * s_a**2 + (n_b - 1) * s_b**2) / max(n_a + n_b - 2, 1))
    if s_pool == 0.0:
        return 0.0
    return float((a.mean() - b.mean()) / s_pool)


def welch(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    """Welch's two-sided t-test. Returns (t, p, df)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    t, p = stats.ttest_ind(a, b, equal_var=False, alternative="two-sided")
    # Welch-Satterthwaite df.
    n_a, n_b = a.size, b.size
    s_a = a.var(ddof=1) if n_a > 1 else 0.0
    s_b = b.var(ddof=1) if n_b > 1 else 0.0
    num = (s_a / n_a + s_b / n_b) ** 2
    den = (s_a**2) / (n_a**2 * max(n_a - 1, 1)) + (s_b**2) / (n_b**2 * max(n_b - 1, 1))
    df = num / den if den > 0 else float(n_a + n_b - 2)
    return float(t), float(p), float(df)


def wilcoxon_unpaired(a: np.ndarray, b: np.ndarray) -> float:
    """Mann-Whitney U test (unpaired non-parametric). Returns the p-value."""
    try:
        _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        return float(p)
    except ValueError:
        return float("nan")


# ---------------------------------------------------------------------------
# Pairwise comparison over a DataFrame
# ---------------------------------------------------------------------------
def compare_quantum_vs_classical(
    df: pd.DataFrame,
    metric: str = "test_ci",
    match_keys: List[str] = None,
) -> pd.DataFrame:
    """For each matched (dataset, architecture) pair of quantum and classical
    runs, compute the Welch t-test and Cohen's d on ``metric``.

    ``match_keys`` defines what counts as a matched pair; the default is
    the (dataset, architecture, loss) tuple, which is appropriate for
    Phase 1 where quantum and classical runs are matched on loss and
    architecture.
    """
    match_keys = match_keys or ["dataset", "architecture", "split", "loss"]
    results: List[Dict] = []

    classical = df[df["model_type"] == "classical"]
    quantum = df[df["model_type"] == "quantum"]

    # For the quantum side we further group by the quantum axes so that
    # each (encoding, qubits, depth, entanglement) cell gets its own
    # comparison against the matched classical baseline.
    q_keys = match_keys + ["encoding", "qubits", "depth", "entanglement"]

    for q_key, q_group in quantum.groupby(q_keys, dropna=False):
        # Reverse-match classical by the subset that classical cares about.
        filt = {k: v for k, v in zip(q_keys, q_key) if k in match_keys}
        c_group = classical
        for k, v in filt.items():
            c_group = c_group[c_group[k] == v]
        if len(c_group) == 0 or len(q_group) == 0:
            continue

        a = q_group[metric].to_numpy(dtype=float)
        b = c_group[metric].to_numpy(dtype=float)
        t, p, df_ = welch(a, b)
        d = cohens_d(a, b)
        wp = wilcoxon_unpaired(a, b)

        row = ComparisonResult(
            group_a=f"quantum[{','.join(str(v) for v in q_key)}]",
            group_b=f"classical[{','.join(str(filt[k]) for k in match_keys)}]",
            metric=metric,
            n_a=len(a), n_b=len(b),
            mean_a=float(a.mean()), mean_b=float(b.mean()),
            std_a=float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            std_b=float(b.std(ddof=1)) if len(b) > 1 else 0.0,
            diff=float(a.mean() - b.mean()),
            welch_t=t, welch_p=p, welch_df=df_,
            cohens_d=d,
            wilcoxon_p=wp,
        ).to_dict()
        results.append(row)

    out = pd.DataFrame(results)
    if len(out) > 0:
        out["bonferroni_p"] = (out["welch_p"] * len(out)).clip(upper=1.0)
    return out
