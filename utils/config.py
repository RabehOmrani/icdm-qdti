"""Configuration utilities.

A single experimental run is fully specified by a ``RunConfig`` instance,
which captures every axis of the EXPERIMENTAL_MATRIX plus the handful of
fixed hyperparameters (learning rate, batch size, etc.) drawn from the
thesis's refined grid search (Table 7.2 and Table B.2).

Keeping all of this in one typed dataclass has two practical benefits:
mistakes in experiment scripting surface at config-parse time rather than
twenty epochs into training, and the config hash that the matrix runner
uses for run deduplication is straightforward to compute.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


# ---------------------------------------------------------------------------
# YAML helpers
# ---------------------------------------------------------------------------
def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_yaml(obj: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False, default_flow_style=False)


# ---------------------------------------------------------------------------
# RunConfig
# ---------------------------------------------------------------------------
@dataclass
class RunConfig:
    """Specification of a single experimental run.

    The fields map directly to columns in the run matrix CSV defined by the
    EXPERIMENTAL_MATRIX document, plus the fixed training hyperparameters
    that are shared across every run.
    """

    # --- Matrix-level axes -------------------------------------------------
    run_id: str                              # "001", "002", ...
    dataset: str                             # "davis" | "kiba"
    architecture: str                        # "GCN" | "GAT" | "GraphSAGE" | "GraphTransformer"
    model_type: str                          # "classical" | "quantum"
    encoding: str = "none"                   # "angle" | "amplitude" | "none"
    qubits: int = 0                          # 4 | 8 | 12; 0 for classical
    depth: int = 0                           # 1 | 3 | 5; 0 for classical
    entanglement: str = "none"               # "linear" | "full" | "circular" | "none"
    loss: str = "MSE"                        # "MSE" | "Huber" | "MAE" | "HybridMSEMAE"
    seed: int = 1

    # --- Fixed training hyperparameters (Table 7.2) ------------------------
    split: str = "random"                    # "random" | "cold_drug" | "cold_target" | "cold_pair"
    learning_rate: float = 5e-4
    batch_size: int = 256
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    max_epochs: int = 200
    patience: int = 20
    min_delta: float = 1e-4
    dropout: float = 0.1

    # --- GNN / CNN backbone sizes ------------------------------------------
    gnn_hidden: int = 128
    gnn_layers: int = 3
    gnn_heads: int = 4                       # used by GAT and Graph Transformer
    drug_embed_dim: int = 64
    protein_embed_dim: int = 64
    protein_max_len: int = 1000
    protein_vocab_size: int = 26             # 25 aa + pad
    quantum_init_std: float = 0.01

    # --- Path + housekeeping ----------------------------------------------
    data_dir: str = "./data_cache"
    output_dir: str = "./runs"
    device: str = "auto"                     # "cuda" | "cpu" | "auto"
    num_workers: int = 2
    strict_determinism: bool = False
    quantum_diff_method: str = "backprop"    # "backprop" | "parameter-shift"

    # --- Misc --------------------------------------------------------------
    tags: Dict[str, str] = field(default_factory=dict)

    # ---- Convenience ------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def hash(self) -> str:
        """Stable 12-character hex digest of the config, for run deduplication."""
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:12]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunConfig":
        # Drop unknown keys silently so older YAMLs remain compatible.
        valid = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunConfig":
        return cls.from_dict(load_yaml(path))

    def validate(self) -> None:
        """Sanity-check the config before training starts."""
        if self.model_type not in {"classical", "quantum"}:
            raise ValueError(f"model_type={self.model_type!r}")
        if self.model_type == "quantum":
            # "basis" is the encoding ablation of paper Table VI; "none"
            # entanglement is the no-CNOT ablation of paper Tables IV/V/VIII.
            if self.encoding not in {"angle", "basis", "amplitude"}:
                raise ValueError(f"quantum encoding={self.encoding!r}")
            if self.qubits not in {2, 4, 6, 8}:
                raise ValueError(f"qubits={self.qubits!r} not in {{2,4,6,8}}")
            if self.depth not in {1, 2, 3, 4, 5}:
                raise ValueError(f"depth={self.depth!r} not in {{1..5}}")
            if self.entanglement not in {"linear", "full", "circular", "none"}:
                raise ValueError(f"entanglement={self.entanglement!r}")
        if self.architecture not in {
            "GIN", "GCN", "GAT", "GraphSAGE", "GraphTransformer"
        }:
            raise ValueError(f"architecture={self.architecture!r}")
        if self.dataset not in {"davis", "kiba"}:
            raise ValueError(f"dataset={self.dataset!r}")
        if self.loss not in {"MSE", "MAE", "Huber", "HybridMSEMAE"}:
            raise ValueError(f"loss={self.loss!r}")
