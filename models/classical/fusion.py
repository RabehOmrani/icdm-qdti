"""Classical fusion block (size-matched MLP).

This module exists to play the same architectural role as the
parameterised quantum circuit in the hybrid model: take a concatenated
drug+protein embedding of width ``in_dim`` and produce a vector of
width ``out_dim`` that the shared readout head will collapse to a
scalar prediction.

Its parameter count is deliberately kept small so that when the quantum
variant replaces it with a PQC of equivalent input/output width, the
overall parameter counts of the two models agree to within one percent
— the matched-parameter requirement of Chapter 6 that keeps the
hybrid-vs-classical comparison causally interpretable.

The default shape — project to the quantum register width, pass
through one hidden layer of thirty-two units, project back to
register width — was arrived at by explicit parameter accounting in
Appendix B.4 of the thesis, where the author lists the block-by-block
breakdown that makes the totals match.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ClassicalFusion(nn.Module):
    """Matched-size MLP used as the classical baseline's fusion stage.

    The block is structurally three layers:

    1. ``pre_proj``: Linear (in_dim -> register_dim) — the "pre-PQC projection"
       of the hybrid model.  Present here too so that the receptive field of
       the downstream readout is the same regardless of which fusion stage
       is installed.
    2. ``mlp``: two small Linear layers with a non-linearity in between.
       This is the block the PQC replaces in the quantum variant.
    3. Output feeds into the shared readout MLP (defined in base.py).
    """

    def __init__(
        self,
        in_dim: int,
        register_dim: int = 8,
        hidden_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.register_dim = register_dim

        # Pre-PQC linear projection (matches the hybrid's pre_pqc layer).
        self.pre_proj = nn.Linear(in_dim, register_dim)

        # Size-matched replacement for the PQC.
        self.mlp = nn.Sequential(
            nn.Linear(register_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, register_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, in_dim) -> (B, register_dim)."""
        # The tanh scaling mirrors the hybrid's input normalisation step,
        # which maps embeddings into the [-pi/2, pi/2] range used by angle
        # encoding.  Holding the scaling consistent across variants keeps
        # the downstream readout's input distribution stable.
        z = torch.tanh(self.pre_proj(z))
        return self.mlp(z)
