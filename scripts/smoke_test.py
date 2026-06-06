"""End-to-end smoke test.

Trains two models (one classical, one quantum) on a synthesised toy
dataset for a handful of epochs.  Purpose is verification of the full
pipeline — data loading, graph featurisation, model construction,
training loop, metric computation, artefact writing — not measurement
of any scientific quantity.

Run this immediately after installing the package and again after any
non-trivial refactor.  It completes in about a minute on a CPU.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd


def _make_synthetic_csv(path: Path, n: int = 120) -> None:
    """Write a tiny CSV with the expected KIBA/Davis schema.

    Uses a handful of simple SMILES strings and a single short protein
    sequence so that even in the worst case everything ingests in a
    second or two.
    """
    smiles_pool = [
        "CCO", "CCN", "CCC", "c1ccccc1", "CC(=O)O", "O=C(O)Cc1ccccc1",
        "CCOC(=O)C", "CC(C)O", "COC", "CCCC", "CC(=O)N", "OCCO",
    ]
    prot_pool = [
        # A short made-up sequence; the CNN doesn't mind what's in here.
        "MKTIIALSYIFCLVFA",
        "MKVLWAALLVTFLAGCQA",
    ]
    rows = []
    import numpy as np
    rng = np.random.default_rng(0)
    for i in range(n):
        s = smiles_pool[i % len(smiles_pool)]
        p = prot_pool[i % len(prot_pool)]
        # Simple pseudo-affinity with some structure so CI > 0.5 is
        # plausibly achievable even on 120 samples.
        y = 5.0 + (len(s) % 4) * 0.4 + rng.normal(0, 0.2)
        rows.append((s, p, y))
    df = pd.DataFrame(rows, columns=["compound_iso_smiles", "target_sequence", "affinity"])
    df.to_csv(path, index=False)


def main(args=None) -> int:
    # Late imports so that smoke-test can be run before all heavy deps
    # are confirmed to be importable (we want clean error messages).
    from qdti.experiments.runner import run_single
    from qdti.utils.config import RunConfig

    output_root = Path(getattr(args, "output_dir", None) or "./smoke_runs")
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        davis_csv = tmp / "smoke_davis.csv"
        _make_synthetic_csv(davis_csv, n=160)
        dataset_csvs = {"davis": str(davis_csv), "kiba": str(davis_csv)}

        # Shared knobs for a fast run.
        common = dict(
            dataset="davis",
            architecture="GIN",
            split="random",
            max_epochs=3,
            patience=5,
            batch_size=32,
            num_workers=0,
            output_dir=str(output_root),
            data_dir=str(tmp / "cache"),
            device="cpu",
        )

        # Classical run.
        cfg_c = RunConfig.from_dict({
            **common,
            "run_id": "smoke-classical",
            "model_type": "classical",
            "seed": 1,
        })
        print("[smoke] classical run…")
        s_c = run_single(cfg_c, data_dir=common["data_dir"],
                         dataset_csvs=dataset_csvs, verbose=False)
        print(f"  metrics: CI={s_c['metrics']['ci']:.3f}  "
              f"RMSE={s_c['metrics']['rmse']:.3f}")

        # Quantum run (small PQC for speed).
        cfg_q = RunConfig.from_dict({
            **common,
            "run_id": "smoke-quantum",
            "model_type": "quantum",
            "encoding": "angle",
            "qubits": 4,
            "depth": 1,
            "entanglement": "linear",
            "seed": 1,
        })
        print("[smoke] quantum run…")
        s_q = run_single(cfg_q, data_dir=common["data_dir"],
                         dataset_csvs=dataset_csvs, verbose=False)
        print(f"  metrics: CI={s_q['metrics']['ci']:.3f}  "
              f"RMSE={s_q['metrics']['rmse']:.3f}")

    # Confirm the four artefacts exist in each run dir.
    expected = {"config.yaml", "training_curve.csv", "predictions.csv", "metrics.json"}
    ok = True
    for sub in output_root.iterdir():
        if not sub.is_dir():
            continue
        present = set(p.name for p in sub.iterdir())
        missing = expected - present
        if missing:
            print(f"[smoke][FAIL] {sub.name} missing: {sorted(missing)}")
            ok = False
        else:
            print(f"[smoke][OK]   {sub.name} has all four artefacts.")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
