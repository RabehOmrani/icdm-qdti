"""Single-run and matrix-run orchestration.

``run_single`` takes a ``RunConfig`` and executes one complete training
run, returning the summary dict that the trainer writes to disk.
``run_matrix`` takes a matrix CSV and executes every row that is not
already complete in the output registry.

The registry is a simple append-only CSV that lives at
``<output_dir>/registry.csv``.  Every successful run writes a row there
keyed by ``config_hash``; before starting a run, ``run_matrix`` checks
the hash against the registry and skips the run if it has already
finished.  This makes the orchestrator safely re-runnable after a crash
or a schedule interruption, which is the practical lesson of any
500-run-plus experimental campaign.

We deliberately do not parallelise across runs inside this module.
Each run is self-contained, and parallelisation across runs is best
done externally — by launching multiple processes on a cluster, or by
using GNU parallel over matrix CSV slices — because that approach
composes cleanly with whatever scheduler the user is already using.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from ..data.dataset import build_cache, build_datasets
from ..data.splits import make_splits
from ..models import build_model, summarise_model
from ..training import Trainer
from ..utils import RunConfig, ensure_dir, set_global_seed
from .matrix import MATRIX_COLUMNS, row_to_config_dict


# ---------------------------------------------------------------------------
# Single-run entry point
# ---------------------------------------------------------------------------
def run_single(
    cfg: RunConfig,
    data_dir: str | Path = "./data_cache",
    dataset_csvs: Optional[Dict[str, str]] = None,
    verbose: bool = True,
) -> Dict:
    """Execute one run end-to-end.

    Parameters
    ----------
    cfg : RunConfig
        Fully specified run configuration.
    data_dir : str
        Directory where cached featurised datasets are stored.
    dataset_csvs : dict, optional
        ``{"davis": "/path/davis_all.csv", "kiba": "/path/kiba_all.csv"}``.
        If not provided, expects ``./davis_all.csv`` and ``./kiba_all.csv``
        in the working directory.
    verbose : bool
        Whether to print progress information.
    """
    cfg.validate()
    set_global_seed(cfg.seed, strict=cfg.strict_determinism)

    # Resolve input paths.
    if dataset_csvs is None:
        dataset_csvs = {"davis": "./davis_all.csv", "kiba": "./kiba_all.csv"}
    csv_path = dataset_csvs.get(cfg.dataset)
    if csv_path is None:
        raise ValueError(f"no CSV path given for dataset={cfg.dataset!r}")

    # Build / load cache.
    cache_path = Path(data_dir) / f"{cfg.dataset}_cache.pt"
    cache = build_cache(
        csv_path=csv_path,
        cache_path=cache_path,
        protein_max_len=cfg.protein_max_len,
        force=False,
        verbose=verbose,
    )

    # Splits.
    split = make_splits(cache, split_type=cfg.split, seed=cfg.seed)
    train_ds, val_ds, test_ds = build_datasets(cache, split)
    if verbose:
        print(
            f"[run] {cfg.run_id} {cfg.dataset}/{cfg.architecture}/{cfg.model_type} "
            f"| train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}"
        )

    # Build model via factory; log parameter breakdown.
    model, breakdown = summarise_model(cfg)
    if verbose:
        print(f"[run] params: {breakdown}")

    # Run directory: runs/<run_id>_<hash12>/
    run_dir = Path(cfg.output_dir) / f"{cfg.run_id}_{cfg.hash()}"
    ensure_dir(run_dir)

    # Trainer.
    trainer = Trainer(
        model=model,
        cfg=cfg,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        run_dir=run_dir,
    )
    summary = trainer.fit()
    summary["param_breakdown"] = breakdown
    summary["run_dir"] = str(run_dir)
    return summary


# ---------------------------------------------------------------------------
# Matrix-run entry point
# ---------------------------------------------------------------------------
def _load_registry(path: Path) -> Dict[str, Dict]:
    if not path.exists():
        return {}
    out: Dict[str, Dict] = {}
    with open(path, "r") as f:
        for row in csv.DictReader(f):
            out[row["config_hash"]] = row
    return out


def _append_registry(path: Path, row: Dict) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(row.keys()))
        if new:
            writer.writeheader()
        writer.writerow(row)


def run_matrix(
    matrix_csv: str | Path,
    data_dir: str | Path = "./data_cache",
    output_dir: str | Path = "./runs",
    dataset_csvs: Optional[Dict[str, str]] = None,
    filter_fn=None,
    base_overrides: Optional[Dict] = None,
    verbose: bool = True,
) -> List[Dict]:
    """Run every row in ``matrix_csv`` that has not already completed.

    Resume safety is provided by a ``registry.csv`` file in
    ``output_dir``.  Each successful run appends a row there; on a
    subsequent run, any config whose hash matches an existing registry
    entry is skipped.

    Parameters
    ----------
    matrix_csv : path
        CSV produced by ``qdti.experiments.matrix.generate``.
    data_dir : path
        Where to cache featurised datasets.
    output_dir : path
        Where to write per-run directories and the registry.
    dataset_csvs : dict, optional
        Mapping dataset-name to CSV path. See ``run_single``.
    filter_fn : callable or None
        Optional filter ``row_dict -> bool``.  Rows for which this returns
        False are skipped (useful for running only one phase, or only
        classical rows).
    base_overrides : dict
        Keyword overrides applied to every RunConfig.  Typical use:
        ``{"max_epochs": 50}`` for a reduced-budget dry run.
    verbose : bool
    """
    output_dir = Path(output_dir)
    ensure_dir(output_dir)
    registry_path = output_dir / "registry.csv"
    done = _load_registry(registry_path)

    rows = pd.read_csv(matrix_csv).to_dict(orient="records")
    summaries: List[Dict] = []

    for row in rows:
        if filter_fn is not None and not filter_fn(row):
            continue

        cfg_dict = row_to_config_dict(row)
        if base_overrides:
            cfg_dict.update(base_overrides)
        cfg_dict.setdefault("output_dir", str(output_dir))
        cfg_dict.setdefault("data_dir", str(data_dir))

        cfg = RunConfig.from_dict(cfg_dict)

        h = cfg.hash()
        if h in done:
            if verbose:
                print(f"[skip] {cfg.run_id} already done ({h})")
            continue

        try:
            summary = run_single(cfg, data_dir=data_dir,
                                 dataset_csvs=dataset_csvs, verbose=verbose)
            _append_registry(registry_path, {
                "run_id": cfg.run_id,
                "config_hash": h,
                "dataset": cfg.dataset,
                "architecture": cfg.architecture,
                "model_type": cfg.model_type,
                "encoding": cfg.encoding,
                "qubits": cfg.qubits,
                "depth": cfg.depth,
                "entanglement": cfg.entanglement,
                "split": cfg.split,
                "loss": cfg.loss,
                "seed": cfg.seed,
                "test_ci": summary["metrics"]["ci"],
                "test_rmse": summary["metrics"]["rmse"],
                "test_pearson": summary["metrics"]["pearson"],
                "epochs_trained": summary["epochs_trained"],
                "elapsed_seconds": summary["elapsed_seconds"],
                "run_dir": summary["run_dir"],
            })
            summaries.append(summary)
        except Exception as e:                   # noqa: BLE001
            # Log the failure but continue with subsequent runs so that
            # one bad config doesn't take down the whole sweep.
            err_path = output_dir / "errors.log"
            with open(err_path, "a") as f:
                f.write(f"{cfg.run_id} {h}: {type(e).__name__}: {e}\n")
            if verbose:
                print(f"[FAIL] {cfg.run_id} {h}: {e}")
            continue

    return summaries
