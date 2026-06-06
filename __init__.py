"""qdti — quantum-enhanced drug-target interaction framework.

This package implements the experimental apparatus described in
`Quantum-Enhanced Representation Learning for Drug-Target Interaction
Prediction` (OMRANI, 2025-2026), extended to cover four GNN backbones
(GCN, GAT, GraphSAGE, Graph Transformer) in a full factorial design
over encoding, qubit count, circuit depth, and entanglement pattern.

The public entry points are:

    qdti.experiments.runner.run_single   -- train+evaluate one configuration
    qdti.experiments.runner.run_matrix   -- execute the full run matrix CSV
    qdti.experiments.matrix.generate     -- emit the 560-row matrix CSV
    qdti.visualization.plots             -- publication-quality figures
"""

__version__ = "0.1.0"
