"""Aggregate per-run metrics into summary tables.

Each individual run writes a ``metrics.json`` into its run directory.
This module walks a directory of such runs, pulls those JSONs into a
single DataFrame, and produces the summary tables that downstream
figures and the thesis tables consume.

Two kinds of summary are produced.  The first is the long-form table:
one row per run, with every configuration axis and every metric as a
column.  This is the table a human would load to ask questions like
"how did GAT do on KIBA with eight qubits and angle encoding".  The
second is the wide-form summary: one row per (dataset, architecture,
model_type, encoding, qubits, depth, entanglement, loss) combination,
with mean and std over seeds.  This is the table the bar-chart and
heatmap plots consume directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from ..utils import load_json


GROUP_KEYS = [
    "dataset", "architecture", "model_type", "encoding",
    "qubits", "depth", "entanglement", "loss",
]


def collect_runs(runs_dir: str | Path) -> pd.DataFrame:
    """Walk ``runs_dir`` and load every run's config + metrics into a DataFrame.

    One row per run directory; columns cover the full RunConfig plus
    the final test metrics and a few diagnostics (epochs trained, time
    elapsed, parameter count).
    """
    runs_dir = Path(runs_dir)
    rows: List[Dict] = []
    for sub in sorted(runs_dir.iterdir()):
        if not sub.is_dir():
            continue
        m_path = sub / "metrics.json"
        c_path = sub / "config.yaml"
        if not m_path.exists() or not c_path.exists():
            continue
        try:
            metrics = load_json(m_path)
            import yaml

            with open(c_path) as f:
                cfg = yaml.safe_load(f)
        except Exception:                      # noqa: BLE001
            continue

        row = dict(cfg)
        row["test_rmse"] = metrics["metrics"]["rmse"]
        row["test_mae"] = metrics["metrics"]["mae"]
        row["test_pearson"] = metrics["metrics"]["pearson"]
        row["test_ci"] = metrics["metrics"]["ci"]
        row["ci_boot_lo"] = metrics.get("bootstrap", {}).get("ci", {}).get("lo")
        row["ci_boot_hi"] = metrics.get("bootstrap", {}).get("ci", {}).get("hi")
        row["best_val_mse"] = metrics.get("best_val_mse")
        row["best_epoch"] = metrics.get("best_epoch")
        row["epochs_trained"] = metrics.get("epochs_trained")
        row["elapsed_seconds"] = metrics.get("elapsed_seconds")
        row["param_count"] = metrics.get("param_count")
        row["run_dir"] = str(sub)
        rows.append(row)

    df = pd.DataFrame(rows)
    return df


def summarise(df: pd.DataFrame, group_keys: List[str] = None) -> pd.DataFrame:
    """Produce mean / std / n rows grouped by ``group_keys``.

    Default grouping is the full configuration minus the seed: one row
    per distinct (dataset, architecture, model_type, encoding, qubits,
    depth, entanglement, loss) combination, aggregated over seeds.
    """
    group_keys = group_keys or GROUP_KEYS
    metrics = ["test_ci", "test_rmse", "test_mae", "test_pearson"]

    agg_map = {}
    for m in metrics:
        agg_map[m + "_mean"] = (m, "mean")
        agg_map[m + "_std"] = (m, "std")
        agg_map[m + "_n"] = (m, "count")

    # pandas requires the named-aggregation syntax.
    grouped = df.groupby(group_keys, dropna=False).agg(**agg_map).reset_index()
    return grouped


def write_summaries(df: pd.DataFrame, out_dir: str | Path) -> Dict[str, Path]:
    """Write long-form and wide-form summary CSVs to ``out_dir``.

    Returns a dict mapping summary name to output path.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    long_path = out_dir / "all_runs.csv"
    df.to_csv(long_path, index=False)

    wide_path = out_dir / "summary_by_config.csv"
    summarise(df).to_csv(wide_path, index=False)

    return {"long": long_path, "wide": wide_path}
