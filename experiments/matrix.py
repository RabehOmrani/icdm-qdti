"""Experimental matrix generator (ICDM paper design).

This module emits the run matrix that reproduces the experiments reported
in the paper, rather than the broader thesis sweep. The architecture is
fixed to a GIN drug encoder, a 1D-CNN protein encoder, and an 8-qubit /
4-layer PQC fusion block; the paper does not vary the GNN backbone or the
loss, so neither does this matrix.

Four experiment families are generated, each isolating one comparison:

* ``main`` — the head-to-head of Tables IV and VIII: the {hybrid,
  classical, no-CNOT} models across both datasets, all four split
  protocols, and eight seeds. This is the family the primary Welch tests
  (Table V) are computed over.
* ``qubit_depth`` — the architecture-selection grid of Table III: the
  hybrid model on the Davis random split over n in {2,4,6,8} and
  L in {1..5}, three seeds.
* ``encoding`` — the encoding ablation of Table VI: angle with
  re-uploading (L=4), angle without re-uploading (L=1), and basis
  encoding, on the Davis random split, five seeds.

The main model is angle encoding, 8 qubits, depth 4, linear (CNOT chain)
entanglement; the no-CNOT ablation is the same circuit with
``entanglement="none"``; the classical baseline replaces the PQC with the
size-matched MLP fusion block.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


# ---------------------------------------------------------------------------
# Row schema
# ---------------------------------------------------------------------------
MATRIX_COLUMNS: List[str] = [
    "run_id", "family", "dataset", "architecture", "model_type",
    "encoding", "qubits", "depth", "entanglement",
    "split", "loss", "seed",
]


@dataclass
class MatrixSpec:
    """Axis values for the paper's experiment families."""

    architecture: str = "GIN"
    loss: str = "MSE"

    datasets: Sequence[str] = ("davis", "kiba")
    splits: Sequence[str] = ("random", "cold_drug", "cold_target", "cold_pair")
    main_seeds: Sequence[int] = (1, 2, 3, 4, 5, 6, 7, 8)

    # Main hybrid configuration (paper Table II).
    main_qubits: int = 8
    main_depth: int = 4
    main_encoding: str = "angle"
    main_entanglement: str = "linear"

    # Table III architecture-selection grid (Davis random split, 3 seeds).
    grid_dataset: str = "davis"
    grid_split: str = "random"
    grid_qubits: Sequence[int] = (2, 4, 6, 8)
    grid_depths: Sequence[int] = (1, 2, 3, 4, 5)
    grid_seeds: Sequence[int] = (1, 2, 3)

    # Table VI encoding ablation (Davis random split, 5 seeds).
    ablation_dataset: str = "davis"
    ablation_split: str = "random"
    ablation_seeds: Sequence[int] = (1, 2, 3, 4, 5)


# ---------------------------------------------------------------------------
# Row builders
# ---------------------------------------------------------------------------
def _main_rows(spec: MatrixSpec) -> Iterable[Dict]:
    # Three model variants sharing the GIN+CNN backbone.
    variants = [
        dict(model_type="quantum", encoding=spec.main_encoding,
             qubits=spec.main_qubits, depth=spec.main_depth,
             entanglement=spec.main_entanglement),               # hybrid
        dict(model_type="quantum", encoding=spec.main_encoding,
             qubits=spec.main_qubits, depth=spec.main_depth,
             entanglement="none"),                               # no-CNOT
        dict(model_type="classical", encoding="none",
             qubits=0, depth=0, entanglement="none"),            # classical
    ]
    for dataset in spec.datasets:
        for split in spec.splits:
            for variant in variants:
                for seed in spec.main_seeds:
                    yield dict(
                        family="main", dataset=dataset,
                        architecture=spec.architecture,
                        split=split, loss=spec.loss, seed=seed,
                        **variant,
                    )


def _qubit_depth_rows(spec: MatrixSpec) -> Iterable[Dict]:
    for qubits in spec.grid_qubits:
        for depth in spec.grid_depths:
            for seed in spec.grid_seeds:
                yield dict(
                    family="qubit_depth", dataset=spec.grid_dataset,
                    architecture=spec.architecture, model_type="quantum",
                    encoding=spec.main_encoding, qubits=qubits, depth=depth,
                    entanglement=spec.main_entanglement,
                    split=spec.grid_split, loss=spec.loss, seed=seed,
                )


def _encoding_rows(spec: MatrixSpec) -> Iterable[Dict]:
    # angle + re-uploading (L=4); angle no re-uploading (L=1); basis (L=4).
    schemes = [
        dict(encoding="angle", depth=spec.main_depth),
        dict(encoding="angle", depth=1),
        dict(encoding="basis", depth=spec.main_depth),
    ]
    for scheme in schemes:
        for seed in spec.ablation_seeds:
            yield dict(
                family="encoding", dataset=spec.ablation_dataset,
                architecture=spec.architecture, model_type="quantum",
                qubits=spec.main_qubits, entanglement=spec.main_entanglement,
                split=spec.ablation_split, loss=spec.loss, seed=seed,
                **scheme,
            )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def generate(spec: MatrixSpec | None = None, out_path: str | Path | None = None) -> List[Dict]:
    """Generate the paper's run matrix as a list of row dictionaries.

    If ``out_path`` is given the CSV is also written. ``run_id`` is a
    sequential integer starting at 1, zero-padded to four digits.
    """
    spec = spec or MatrixSpec()
    rows: List[Dict] = []
    for source in (_main_rows, _qubit_depth_rows, _encoding_rows):
        rows.extend(source(spec))

    for i, row in enumerate(rows, start=1):
        row["run_id"] = f"{i:04d}"

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=MATRIX_COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row[k] for k in MATRIX_COLUMNS})

    return rows


def row_to_config_dict(row: Dict, **overrides) -> Dict:
    """Convert a matrix row into a RunConfig-compatible dict."""
    cfg = {
        "run_id": row["run_id"],
        "dataset": row["dataset"],
        "architecture": row["architecture"],
        "model_type": row["model_type"],
        "encoding": row["encoding"],
        "qubits": int(row["qubits"]),
        "depth": int(row["depth"]),
        "entanglement": row["entanglement"],
        "split": row["split"],
        "loss": row["loss"],
        "seed": int(row["seed"]),
    }
    cfg.update(overrides)
    return cfg
