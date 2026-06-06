# Reconstruction Notes — Fidelity to *Hybrid Quantum-Classical Representation Learning for DTI Prediction*

This document records the audit of the existing codebase against the ICDM
paper and the corrections applied to restore scientific fidelity. The
paper is treated as the source of truth.

## Summary of provenance

The pre-existing code was written against a broader **thesis** experimental
matrix (four GNN backbones, four losses, a 560-row factorial sweep over
qubits ∈ {4,8,12} and depth ∈ {1,3,5}). The ICDM paper reports a narrower,
fixed architecture. Where the two disagreed, the implementation was changed
to match the paper.

## Scientific inconsistencies found and corrected

| # | Paper | Old code | Fix |
|---|-------|----------|-----|
| 1 | Drug encoder is **GIN** (Eq. 4) | GIN absent; only GCN/GAT/GraphSAGE/GraphTransformer | Added `GINDrugEncoder` (GINConv, trainable ε, 2-layer MLP), registered as `"GIN"`; default architecture now GIN |
| 2 | Main model **8 qubits, L=4** (Table II) | `depth ∈ {1,3,5}`, rejected 4 | `depth ∈ {1..5}`; `PQCConfig` default `n_layers=4` |
| 3 | **No-CNOT** ablation (Tables IV/V/VIII) | inexpressible | `entanglement="none"` no-op path; matrix emits the no-CNOT variant |
| 4 | **Basis** encoding ablation (Table VI) | `amplitude` instead | Added `basis` encoding circuit + dispatch + fusion scaling |
| 5 | Entangler in **every** layer (Eq. 10–11) | skipped on final layer | entangler now applied every layer |
| 6 | Grid `n∈{2,4,6,8}`, `L∈{1..5}` (Table III) | `{4,8,12}×{1,3,5}` | `qubits ∈ {2,4,6,8}`; matrix `qubit_depth` family reproduces Table III |
| 7 | `U_enc=R_Y(z)R_Z(z)` (Eq. 6) | applied RY then RZ | encoding order swapped to RZ-then-RY so the unitary equals `R_Y R_Z` |
| 8 | Fixed loss = MSE; fixed architecture | 4 losses, 4 backbones exposed | matrix fixes loss=MSE, architecture=GIN; extra DOF retained in config but unused by the paper matrix |

## Experiment matrix (rewritten to the paper)

`qdti/experiments/matrix.py` now emits three families:

- **main** — {hybrid, classical, no-CNOT} × {davis, kiba} × {random, cold_drug, cold_target, cold_pair} × 8 seeds → reproduces Tables IV, VIII; primary Welch tests (Table V) are computed over the random-split rows.
- **qubit_depth** — hybrid on Davis/random, n∈{2,4,6,8} × L∈{1..5}, 3 seeds → Table III.
- **encoding** — Davis/random, {angle L=4, angle L=1 (no re-uploading), basis L=4}, 5 seeds → Table VI.

The per-split statistical matching key was added to `stats.py` so hybrid /
no-CNOT are each tested against the matched classical baseline **within
each split**, as the paper reports.

## Verified-faithful components (left unchanged)

- 78-D atom featurization and 6-D bond features; RDKit canonicalisation with stereo preserved.
- Protein: 25-symbol vocab + pad, truncate/pad to 1000, DeepDTA-style 1D-CNN, global max-pool, no pretrained PLM.
- Concatenate drug(64)+protein(64) → 128 → project to z∈ℝ⁸ (Eq. 5); angle scaling tanh·π/2 into [-π/2, π/2].
- Concordance index with ½-credit ties (Eq. 3); bootstrap CIs.
- Training: Adam, lr 5e-4, wd 1e-5, batch 256, grad-clip L2 1.0, early stopping patience 20 / min-delta 1e-4, init std 0.01 (Table II).
- Four-split protocol; seed-only splits shared across model variants (precondition for paired tests).
- Matched-parameter classical baseline replacing the PQC with a size-matched MLP.

## Reproduction

```bash
python -m qdti.main generate-matrix --out run_matrix.csv
python -m qdti.main run-matrix --matrix run_matrix.csv \
    --davis qdti/dataset/davis_all.csv --kiba qdti/dataset/kiba_all.csv \
    --family main
python -m qdti.main aggregate --runs-dir runs --out-dir analysis
python -m qdti.main stats --runs-dir runs --out-csv analysis/stats.csv
python -m qdti.main plot --runs-dir runs --out-dir figures
```

`python -m qdti.main smoke-test` runs the full pipeline (GIN classical +
quantum) on a synthetic dataset in ~1 minute on CPU.

## Notes / residual risks

- The `basis` circuit uses a `sign`-threshold state preparation; gradients
  flow only through the variational layers (the encoding is intentionally
  non-differentiable, matching the information-free nature of basis
  encoding). This reproduces the qualitative collapse reported in Table VI.
- `amplitude` encoding is retained as an optional extra; it is not part of
  the paper's reported experiments.
- Quantum runs use PennyLane `default.qubit` with `diff_method="backprop"`;
  the paper's parameter-shift validation (Eq. 14) corresponds to setting
  `quantum_diff_method="parameter-shift"`.
