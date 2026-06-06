"""Publication-quality plotting.

The plots fall into five families, matching the EXPERIMENTAL_MATRIX
visualisation mapping: quantum-vs-classical bar charts, scatter plots
of predicted vs. true affinity, a qubit-by-architecture heatmap, line
plots of depth vs. performance, and an entanglement comparison bar
chart.  Two more — per-run training-curve convergence plots and
per-config boxplots — are added because they are standard in the DTI
literature and they cost us nothing given the data we already collect.

Every function writes both a PNG (for quick visual inspection) and a
PDF (for inclusion in the thesis) at 300 DPI, with tight bounding
boxes and the same minimal-but-readable style.  The style is set by
``publication_style`` and held consistent across functions so that
the figures in the thesis look as if they come from the same hand
rather than from seven different Matplotlib defaults.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# Colourblind-safe palette. First two entries are the "classical" and
# "quantum" colours used by every quantum-vs-classical figure.
_PALETTE = ["#4C72B0", "#C44E52", "#55A868", "#8172B2", "#CCB974", "#64B5CD", "#797979"]


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
@contextmanager
def publication_style():
    """Context manager that sets up a consistent, minimal, readable style."""
    rc = {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "-",
        "grid.linewidth": 0.5,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
    with plt.rc_context(rc):
        yield


def _save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png")
    fig.savefig(out_dir / f"{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Convergence curves
# ---------------------------------------------------------------------------
def plot_training_curves(
    curve_dfs: List[pd.DataFrame],
    labels: List[str],
    out_dir: str | Path,
    name: str = "convergence",
    metric: str = "val_ci",
) -> None:
    """Plot one curve per (seed, config) on the same axes.

    ``curve_dfs`` is a list of DataFrames each with a ``training_curve.csv``
    schema (epoch, train_loss, val_rmse, val_mae, val_pearson, val_ci).
    ``labels`` is parallel in length and supplies the legend entries.
    """
    out_dir = Path(out_dir)
    with publication_style():
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for df, lbl, color in zip(curve_dfs, labels, _PALETTE * 5):
            ax.plot(df["epoch"], df[metric], label=lbl, color=color, linewidth=1.3)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title("Training convergence")
        ax.legend(loc="best", frameon=False, ncol=2)
        _save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# 2. Quantum vs classical bar chart (Phase 1)
# ---------------------------------------------------------------------------
def plot_quantum_vs_classical_bars(
    df: pd.DataFrame,
    out_dir: str | Path,
    metric: str = "test_ci",
    name: str = "quantum_vs_classical",
) -> None:
    """Grouped bar chart: one pair of bars per (dataset, architecture) cell.

    Expects a long-form DataFrame from ``collect_runs``.  For the quantum
    side, averages over the quantum-only axes (encoding, qubits, depth,
    entanglement, loss) so the bar height is comparable to the classical
    bar in the same cell.
    """
    df = df.copy()
    out_dir = Path(out_dir)

    # Aggregate per (dataset, architecture, model_type) over everything else.
    agg = df.groupby(["dataset", "architecture", "model_type"], as_index=False).agg(
        mean=(metric, "mean"),
        std=(metric, "std"),
        n=(metric, "count"),
    )

    with publication_style():
        n_arch = agg["architecture"].nunique()
        n_data = agg["dataset"].nunique()
        fig, axes = plt.subplots(
            1, n_data,
            figsize=(5 * n_data, 4),
            sharey=True,
            squeeze=False,
        )
        for j, dataset in enumerate(sorted(agg["dataset"].unique())):
            ax = axes[0][j]
            sub = agg[agg["dataset"] == dataset]
            archs = sorted(sub["architecture"].unique())
            x = np.arange(len(archs))
            width = 0.38
            for k, mtype in enumerate(["classical", "quantum"]):
                tsub = sub[sub["model_type"] == mtype].set_index("architecture").reindex(archs)
                ax.bar(
                    x + (k - 0.5) * width,
                    tsub["mean"].to_numpy(),
                    width=width,
                    yerr=tsub["std"].to_numpy(),
                    capsize=3,
                    color=_PALETTE[k],
                    edgecolor="black",
                    linewidth=0.4,
                    label=mtype,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(archs, rotation=15)
            ax.set_title(dataset.upper())
            if j == 0:
                ax.set_ylabel(metric.replace("_", " ").title())
            ax.legend(frameon=False)
        fig.tight_layout()
        _save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# 3. Predicted vs true scatter
# ---------------------------------------------------------------------------
def plot_scatter_pred_vs_true(
    predictions_csv: str | Path,
    out_dir: str | Path,
    name: str = "scatter_pred_true",
    title: str = "",
) -> None:
    """Scatter plot of one run's predicted vs. true affinities."""
    df = pd.read_csv(predictions_csv)
    out_dir = Path(out_dir)
    with publication_style():
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(df["y_true"], df["y_pred"], s=6, alpha=0.3, color=_PALETTE[0])
        lo = min(df["y_true"].min(), df["y_pred"].min())
        hi = max(df["y_true"].max(), df["y_pred"].max())
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="grey", linewidth=1)
        ax.set_xlabel("True affinity")
        ax.set_ylabel("Predicted affinity")
        if title:
            ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")
        _save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# 4. Boxplot / violin across seeds
# ---------------------------------------------------------------------------
def plot_boxplot_across_seeds(
    df: pd.DataFrame,
    out_dir: str | Path,
    metric: str = "test_ci",
    x: str = "architecture",
    hue: str = "model_type",
    col: str = "dataset",
    name: str = "box_across_seeds",
    style: str = "box",
) -> None:
    """Boxplot or violin of ``metric`` across seeds.

    ``style`` is "box" or "violin"; the rest of the arguments specify
    how to facet the data (x axis, hue, per-column subplots).
    """
    out_dir = Path(out_dir)
    with publication_style():
        g = sns.catplot(
            data=df,
            x=x, y=metric, hue=hue, col=col,
            kind=style,
            palette=_PALETTE[:2],
            height=4, aspect=1.1,
            legend=True,
        )
        g.set_titles("{col_name}")
        g.set_axis_labels(x.title(), metric.replace("_", " ").title())
        for ax in g.axes.flatten():
            for lbl in ax.get_xticklabels():
                lbl.set_rotation(15)
        name_full = f"{name}_{style}"
        g.savefig(out_dir / f"{name_full}.png", dpi=300, bbox_inches="tight")
        g.savefig(out_dir / f"{name_full}.pdf", dpi=300, bbox_inches="tight")
        plt.close(g.figure)


# ---------------------------------------------------------------------------
# 5. Heatmap (Phase 2: qubits vs architecture)
# ---------------------------------------------------------------------------
def plot_qubit_heatmap(
    df: pd.DataFrame,
    out_dir: str | Path,
    metric: str = "test_ci",
    name: str = "heatmap_qubits",
) -> None:
    """Heatmap: qubits (rows) x architecture (columns), cell = mean metric.

    Faceted by dataset.  This is the direct visual analogue of the
    qubit-architecture Pareto front table in the thesis's Appendix B.3,
    extended across all four architectures.
    """
    out_dir = Path(out_dir)
    q = df[df["model_type"] == "quantum"]
    if len(q) == 0:
        return
    datasets = sorted(q["dataset"].unique())

    with publication_style():
        fig, axes = plt.subplots(
            1, len(datasets), figsize=(5 * len(datasets), 4),
            squeeze=False,
        )
        for j, dataset in enumerate(datasets):
            ax = axes[0][j]
            sub = q[q["dataset"] == dataset]
            pivot = sub.groupby(["qubits", "architecture"])[metric].mean().unstack()
            pivot = pivot.sort_index(ascending=True)
            sns.heatmap(
                pivot, annot=True, fmt=".3f",
                cmap="viridis", cbar=(j == len(datasets) - 1),
                ax=ax, linewidths=0.4, linecolor="white",
            )
            ax.set_title(dataset.upper())
            ax.set_xlabel("Architecture")
            ax.set_ylabel("Qubits" if j == 0 else "")
        fig.tight_layout()
        _save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# 6. Depth-vs-performance line plot (Phase 3)
# ---------------------------------------------------------------------------
def plot_depth_line(
    df: pd.DataFrame,
    out_dir: str | Path,
    metric: str = "test_ci",
    name: str = "depth_vs_metric",
) -> None:
    """Line plot: x = depth, y = mean metric, one line per architecture,
    faceted by dataset."""
    out_dir = Path(out_dir)
    q = df[df["model_type"] == "quantum"]
    if len(q) == 0:
        return
    datasets = sorted(q["dataset"].unique())

    with publication_style():
        fig, axes = plt.subplots(
            1, len(datasets), figsize=(5 * len(datasets), 4),
            sharey=True, squeeze=False,
        )
        for j, dataset in enumerate(datasets):
            ax = axes[0][j]
            sub = q[q["dataset"] == dataset]
            for k, arch in enumerate(sorted(sub["architecture"].unique())):
                asub = sub[sub["architecture"] == arch]
                g = asub.groupby("depth")[metric].agg(["mean", "std"]).reset_index()
                ax.errorbar(
                    g["depth"], g["mean"], yerr=g["std"],
                    marker="o", linewidth=1.5, capsize=3,
                    label=arch, color=_PALETTE[k % len(_PALETTE)],
                )
            ax.set_xlabel("Circuit depth (layers)")
            if j == 0:
                ax.set_ylabel(metric.replace("_", " ").title())
            ax.set_title(dataset.upper())
            ax.legend(frameon=False)
        fig.tight_layout()
        _save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# 7. Entanglement comparison bar chart (Phase 4)
# ---------------------------------------------------------------------------
def plot_entanglement_bars(
    df: pd.DataFrame,
    out_dir: str | Path,
    metric: str = "test_ci",
    name: str = "entanglement_bars",
) -> None:
    """Grouped bars: entanglement pattern (linear vs full) per architecture,
    faceted by dataset."""
    out_dir = Path(out_dir)
    q = df[df["model_type"] == "quantum"]
    if len(q) == 0:
        return
    datasets = sorted(q["dataset"].unique())

    with publication_style():
        fig, axes = plt.subplots(
            1, len(datasets), figsize=(5 * len(datasets), 4),
            sharey=True, squeeze=False,
        )
        for j, dataset in enumerate(datasets):
            ax = axes[0][j]
            sub = q[q["dataset"] == dataset]
            archs = sorted(sub["architecture"].unique())
            ents = sorted(sub["entanglement"].unique())
            x = np.arange(len(archs))
            width = 0.8 / len(ents)
            for k, ent in enumerate(ents):
                esub = sub[sub["entanglement"] == ent]
                vals = esub.groupby("architecture")[metric].agg(["mean", "std"])
                vals = vals.reindex(archs)
                ax.bar(
                    x + (k - (len(ents) - 1) / 2) * width,
                    vals["mean"].to_numpy(),
                    width=width,
                    yerr=vals["std"].to_numpy(),
                    capsize=3,
                    color=_PALETTE[k],
                    edgecolor="black",
                    linewidth=0.4,
                    label=ent,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(archs, rotation=15)
            if j == 0:
                ax.set_ylabel(metric.replace("_", " ").title())
            ax.set_title(dataset.upper())
            ax.legend(frameon=False, title="Entanglement")
        fig.tight_layout()
        _save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def plot_all(
    runs_dir: str | Path,
    out_dir: str | Path,
    metric: str = "test_ci",
) -> None:
    """Generate the full figure suite from a completed runs directory."""
    from .. import experiments

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = experiments.collect_runs(runs_dir)
    if len(df) == 0:
        print(f"[plot] no runs found in {runs_dir}")
        return

    experiments.write_summaries(df, out_dir)

    plot_quantum_vs_classical_bars(df, out_dir, metric=metric)
    plot_boxplot_across_seeds(df, out_dir, metric=metric, style="box")
    plot_boxplot_across_seeds(df, out_dir, metric=metric, style="violin")
    plot_qubit_heatmap(df, out_dir, metric=metric)
    plot_depth_line(df, out_dir, metric=metric)
    plot_entanglement_bars(df, out_dir, metric=metric)
