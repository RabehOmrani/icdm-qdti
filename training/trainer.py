"""Trainer: the per-run training / evaluation loop.

The trainer is intentionally single-purpose: it trains one model on one
split with one loss and writes out four artefacts to the run directory.
Every piece of cross-run orchestration (looping over the matrix, running
seeds in parallel, aggregating results) lives elsewhere in
``qdti.experiments``.  Keeping those concerns separate means the trainer
is simple enough to read top-to-bottom and trust.

The four artefacts written per run are:

    config.yaml         the RunConfig that produced this run;
    training_curve.csv  per-epoch train loss / val metrics;
    predictions.csv     final test-set (y_true, y_pred) pairs;
    metrics.json        final test metrics + bootstrap CIs + runtime info.

Those four files are exactly what the EXPERIMENTAL_MATRIX section 9 and
the thesis's Chapter 7.8 logging protocol specify, so a downstream
aggregation script can operate on any directory of runs without needing
to know anything about the model that produced them.
"""

from __future__ import annotations

import csv
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.dataset import dti_collate
from ..utils import RunConfig, ensure_dir, save_json, save_yaml
from .early_stopping import EarlyStopping
from .losses import build_loss
from .metrics import all_metrics, bootstrap_metric, concordance_index


class Trainer:
    """Train-and-evaluate one ``DTIModel`` for one ``RunConfig``."""

    def __init__(
        self,
        model: nn.Module,
        cfg: RunConfig,
        train_ds,
        val_ds,
        test_ds,
        run_dir: Path,
    ):
        self.cfg = cfg
        self.run_dir = ensure_dir(run_dir)

        # Device selection.
        if cfg.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(cfg.device)
        self.device = device
        self.model = model.to(device)

        # Data loaders.  Quantum circuits are CPU-bound during simulation,
        # so pinning memory and upping num_workers for the train loader is
        # worthwhile on CPU-only runs but can hurt on tiny test sets.
        self.train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            collate_fn=dti_collate,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        self.val_loader = DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            collate_fn=dti_collate,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        self.test_loader = DataLoader(
            test_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            collate_fn=dti_collate,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        # Optimizer / loss.
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=cfg.weight_decay,
        )
        self.loss_fn = build_loss(cfg.loss)

        self.early_stop = EarlyStopping(
            patience=cfg.patience,
            min_delta=cfg.min_delta,
            mode="min",   # monitor validation MSE
        )

        # Metadata bookkeeping — row-oriented for easy pandas read later.
        self.history: List[Dict[str, float]] = []

    # ---------------------------------------------------------------- epochs
    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        losses: List[float] = []
        for drug, prot, y in self.train_loader:
            drug = drug.to(self.device, non_blocking=True)
            prot = prot.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            y_hat = self.model(drug, prot)
            loss = self.loss_fn(y_hat, y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.cfg.grad_clip)
            self.optimizer.step()
            losses.append(float(loss.item()))

        return float(np.mean(losses))

    @torch.no_grad()
    def _evaluate(self, loader) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        self.model.eval()
        preds, targets = [], []
        for drug, prot, y in loader:
            drug = drug.to(self.device, non_blocking=True)
            prot = prot.to(self.device, non_blocking=True)
            y_hat = self.model(drug, prot)
            preds.append(y_hat.detach().cpu())
            targets.append(y.detach().cpu())
        p = torch.cat(preds) if preds else torch.empty(0)
        t = torch.cat(targets) if targets else torch.empty(0)
        return p, t, all_metrics(p, t)

    # ---------------------------------------------------------------- main
    def fit(self) -> Dict:
        """Run the full training + final-evaluation pipeline."""
        start = time.time()
        best_val_mse = float("inf")

        for epoch in range(1, self.cfg.max_epochs + 1):
            train_loss = self._train_epoch(epoch)
            _, _, val_metrics = self._evaluate(self.val_loader)
            val_mse = val_metrics["rmse"] ** 2

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_rmse": val_metrics["rmse"],
                "val_mae": val_metrics["mae"],
                "val_pearson": val_metrics["pearson"],
                "val_ci": val_metrics["ci"],
            }
            self.history.append(row)

            # Early-stopping on val MSE; restoration happens on stop.
            if self.early_stop.step(val_mse, self.model, epoch):
                break

            if val_mse < best_val_mse:
                best_val_mse = val_mse

        # Restore best weights before test-set evaluation.
        self.early_stop.restore(self.model)

        # Final test-set evaluation.
        test_preds, test_targets, test_metrics = self._evaluate(self.test_loader)

        # Bootstrap CIs for the primary metric (CI) and RMSE.
        boot_ci = bootstrap_metric(
            concordance_index, test_preds, test_targets,
            n_resamples=1000, seed=self.cfg.seed,
        )

        elapsed = time.time() - start

        # ---- Persist everything ----------------------------------------
        save_yaml(asdict(self.cfg), self.run_dir / "config.yaml")
        self._write_training_curve()
        self._write_predictions(test_preds, test_targets)

        summary = {
            "run_id": self.cfg.run_id,
            "config_hash": self.cfg.hash(),
            "metrics": test_metrics,
            "bootstrap": {"ci": boot_ci},
            "best_val_mse": best_val_mse,
            "best_epoch": self.early_stop.best_epoch,
            "epochs_trained": len(self.history),
            "elapsed_seconds": elapsed,
            "param_count": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            "device": str(self.device),
        }
        save_json(summary, self.run_dir / "metrics.json")
        return summary

    # ---------------------------------------------------------------- IO helpers
    def _write_training_curve(self) -> None:
        path = self.run_dir / "training_curve.csv"
        fields = ["epoch", "train_loss", "val_rmse", "val_mae", "val_pearson", "val_ci"]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in self.history:
                writer.writerow(row)

    def _write_predictions(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        path = self.run_dir / "predictions.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["y_true", "y_pred"])
            for t, p in zip(targets.flatten().tolist(), preds.flatten().tolist()):
                writer.writerow([t, p])
