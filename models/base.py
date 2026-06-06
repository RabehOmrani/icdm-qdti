"""End-to-end DTI model.

The model is a two-branch network: one branch encodes the drug graph,
the other encodes the protein sequence, and a small fusion block
combines the two embeddings into the input of a shared scalar readout.

There is deliberately only one ``DTIModel`` class.  Whether the model
is classical or quantum is a property of which fusion block the factory
installs — everything else (drug encoder, protein encoder, readout
head) is shared across the two variants.  This keeps the structural
comparison honest: the only thing that can possibly differ between a
classical run and a quantum run is the block that the EXPERIMENTAL_MATRIX
is specifically varying.

The readout is intentionally small (eight inputs, one hidden layer of
thirty-two units, one scalar output).  A more expressive readout would
be able to compensate for a weak fusion block, and that is the exact
confound the matched-parameter protocol is trying to avoid.
"""

from __future__ import annotations

from typing import Union

import torch
import torch.nn as nn

from .classical import ClassicalFusion, ProteinCNN, build_drug_encoder
from .quantum import QuantumFusion, PQCConfig


FusionLike = Union[ClassicalFusion, QuantumFusion]


class DTIModel(nn.Module):
    """Drug-target interaction regression model.

    Parameters
    ----------
    drug_encoder : nn.Module
        Something with the ``DrugEncoderBase`` interface: takes a PyG
        batch and returns ``(B, drug_embed_dim)``.
    protein_encoder : nn.Module
        Something with the ``ProteinCNN`` interface: takes ``(B, L)``
        ints and returns ``(B, protein_embed_dim)``.
    fusion : nn.Module
        Either ``ClassicalFusion`` or ``QuantumFusion``.  Must accept
        ``(B, drug+protein)`` and return ``(B, register_dim)``.
    register_dim : int
        Width of the fusion output.  Equal to the PQC qubit count in
        quantum models and to the PQC's width in classical baselines.
    dropout : float
        Dropout for the readout MLP.
    """

    def __init__(
        self,
        drug_encoder: nn.Module,
        protein_encoder: nn.Module,
        fusion: FusionLike,
        register_dim: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.drug_encoder = drug_encoder
        self.protein_encoder = protein_encoder
        self.fusion = fusion
        self.readout = nn.Sequential(
            nn.Linear(register_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, drug_batch, protein_idx: torch.Tensor) -> torch.Tensor:
        """Return a ``(B,)`` tensor of predicted affinities."""
        h_drug = self.drug_encoder(drug_batch)          # (B, drug_embed)
        h_prot = self.protein_encoder(protein_idx)      # (B, prot_embed)
        z = torch.cat([h_drug, h_prot], dim=-1)         # (B, drug+prot)
        m = self.fusion(z)                              # (B, register_dim)
        return self.readout(m).squeeze(-1)              # (B,)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
