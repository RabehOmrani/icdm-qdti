# qdti — Quantum-Enhanced Drug-Target Interaction Framework

A research-grade, modular PyTorch + PennyLane framework for evaluating
hybrid quantum-classical models on the Davis and KIBA drug-target
affinity benchmarks. The framework implements the architectural and
experimental protocol of the accompanying thesis *Quantum-Enhanced
Representation Learning for Drug-Target Interaction Prediction*
(OMRANI 2025-2026), extended to cover four GNN backbones (GCN, GAT,
GraphSAGE, Graph Transformer) in the 560-run factorial design
specified in `EXPERIMENTAL_MATRIX`.

## Scientific scope

The question the framework is built to answer, under matched parameter
budgets and a pre-specified analysis plan, is whether parameterised
quantum circuits improve drug-target binding affinity prediction over
size-matched classical baselines. The matrix sweeps five axes: two
datasets (Davis, KIBA), four GNN backbones, two encodings (angle,
amplitude), three qubit counts (4, 8, 12), three circuit depths
(1, 3, 5), and two entanglement patterns (linear, full), plus a
classical baseline at every (dataset, architecture) cell. Each
configuration is replicated across five seeds to support per-cell
paired Welch t-tests with Bonferroni correction for the family of
primary comparisons.

A circular entanglement variant is also available through the
`PQCConfig` API even though it is not in the default matrix, because
the thesis's own PQC closes the CNOT chain into a ring.

## Repository layout

```
qdti/
  data/           SMILES -> graph + protein featurizers, caching,
                  stratified / cold-drug / cold-target / cold-pair splits
  models/
    classical/    GCN, GAT, GraphSAGE, Graph Transformer drug encoders;
                  DeepDTA-style 1D CNN protein encoder; classical MLP fusion
    quantum/      PennyLane PQC (angle + amplitude encoding, configurable
                  qubits / depth / entanglement), hybrid fusion block
    base.py       one DTIModel that composes drug encoder + protein
                  encoder + fusion + readout; classical-or-quantum is
                  decided only at the fusion block
    factory.py    builds a DTIModel from a RunConfig
  training/       Trainer, EarlyStopping, loss registry, metrics module
                  (RMSE, MAE, Pearson, and a chunked vectorised
                  concordance index that scales to KIBA-size test sets)
  experiments/    matrix generator, single/batch runner with resume,
                  result aggregation, Welch + Cohen's d + Bonferroni
  visualization/  convergence curves, quantum-vs-classical bars, boxplots
                  / violins, predicted-vs-true scatter, qubit heatmap,
                  depth line, entanglement bars, all at 300 DPI as PNG+PDF
  utils/          deterministic seeding, YAML config loading, RunConfig
                  dataclass, I/O helpers
  configs/        default.yaml with Table 7.2 hyperparameters
  scripts/        smoke_test.py
  main.py         CLI with subcommands
  requirements.txt
```

## Setup

The framework requires Python 3.10 or newer. PyTorch and PyTorch
Geometric must be installed together with matching CUDA versions;
follow the PyG installation guide for your CUDA version rather than
letting pip resolve them independently, because PyG ships as several
C++ wheels that depend on the exact torch build.

A minimal setup that works on CPU or a CUDA 12 machine looks like:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Install torch first so PyG picks the right wheel.
pip install torch        # or the CUDA-specific variant from pytorch.org
pip install torch-geometric

# Everything else.
pip install -r requirements.txt
```

After installation, verify the whole pipeline with the smoke test.
It runs in about a minute on a CPU and confirms that data loading,
graph featurisation, both model variants, the training loop, and
artefact writing all work end to end:

```bash
python -m qdti.main smoke-test
```

## Reproducing the experiments

Place `kiba_all.csv` and `davis_all.csv` somewhere readable. Generate
the matrix CSV, then execute it:

```bash
# 1. Emit the 560-row matrix.
python -m qdti.main generate-matrix --out ./run_matrix.csv

# 2. Run the matrix. This is the expensive step; on a single A100 the
#    full 560-run schedule takes roughly 60-100 GPU-hours depending
#    on which phases you actually execute. You can slice the matrix
#    by phase with --phase.
python -m qdti.main run-matrix \
    --matrix    ./run_matrix.csv \
    --davis     ./davis_all.csv \
    --kiba      ./kiba_all.csv \
    --output-dir ./runs

# 3. Aggregate and generate figures and stats.
python -m qdti.main aggregate --runs-dir ./runs --out-dir ./analysis
python -m qdti.main plot      --runs-dir ./runs --out-dir ./figures
python -m qdti.main stats     --runs-dir ./runs --out-csv ./analysis/stats.csv
```

The runner is resume-safe: interrupting the `run-matrix` step and
restarting it will skip runs whose `config_hash` is already present
in `./runs/registry.csv`. If a run crashes (out of memory, timeout,
etc.) it is logged to `./runs/errors.log` and the matrix continues
with the next row, so one bad configuration cannot take down the
whole sweep.

## Phase-by-phase execution

The four quantum phases of the matrix each isolate one axis. The
default "best" choices that Phases 2-4 assume from Phase 1 are angle
encoding, 8 qubits, depth 3, linear entanglement. If Phase 1 indicates
a different winner, regenerate Phases 2-4 with the correct winner by
constructing a custom `MatrixSpec`:

```python
from qdti.experiments.matrix import MatrixSpec, generate
spec = MatrixSpec(best_encoding="amplitude")   # etc.
generate(spec, out_path="./run_matrix_v2.csv")
```

Run one phase at a time by filtering:

```bash
python -m qdti.main run-matrix --matrix ./run_matrix.csv \
    --phase phase1_core --output-dir ./runs
```

## Per-run artefacts

Each successful run writes four files into a per-run directory named
`<run_id>_<config_hash12>/`:

- `config.yaml` — the RunConfig that produced this run, verbatim.
- `training_curve.csv` — per-epoch train loss and validation metrics.
- `predictions.csv` — `(y_true, y_pred)` on the test set after restoring
  the best-validation weights.
- `metrics.json` — final test metrics, 1000-resample bootstrap 95% CI
  for the concordance index, parameter count, and runtime.

Downstream aggregation, statistics, and figure generation operate on
these files and nothing else, so the exact same pipeline applies to
new architectures you add later.

## Extending the framework

Adding a new GNN backbone means two changes: implement a subclass of
`_DrugEncoderBase` in `models/classical/drug_encoders.py` that overrides
`_build_conv` with the new message-passing operator, and register the
class in `DRUG_ENCODER_REGISTRY`. The factory and trainer pick up the
new architecture automatically.

Adding a new quantum encoding means one change: add a new
`_build_<encoding>_qnode` branch to `models/quantum/circuits.py`,
extend the `if` chain in `build_pqc`, and update the scale factor in
`QuantumFusion.__init__`. The rest of the matrix generator, runner,
and analysis code is unchanged.

## A note on methodological discipline

The framework is deliberately strict about matched-parameter
comparison, paired statistical testing, Bonferroni correction, and
bootstrap confidence intervals because the published quantum-DTI
literature has produced a number of results that do not survive such
scrutiny. The most widely-cited positive result to date reports
99.99% accuracy on KIBA — a figure no classical model reaches within
10 points — and has not been independently reproduced. Keeping the
statistical bar high is how we make sure the smaller, harder-won
numbers this framework is designed to measure are genuinely
trustworthy.
