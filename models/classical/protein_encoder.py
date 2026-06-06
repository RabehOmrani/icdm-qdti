"""Protein encoder (DeepDTA-style 1D CNN).

Each protein sequence is a length-1000 integer tensor whose values are
indices into a 26-letter vocabulary (25 amino acids plus a pad token).
The encoder passes that through a learnable embedding table, three 1D
convolutional layers of widening kernel size (4 -> 8 -> 12), a global
max-pool along the sequence axis, and a two-layer MLP that projects to
``out_dim``.

The widening kernels are the hallmark of the DeepDTA architecture and
are empirically hard to beat at this scale without resorting to a
pretrained protein language model — which the thesis deliberately
avoids to keep the parameter-matched comparison clean.  On the merits
of that decision: a pretrained ESM or ProtBERT encoder would almost
certainly raise absolute CI, but it would also introduce hundreds of
millions of parameters worth of external information that neither the
classical nor the quantum variant of this model's small encoder stack
can realistically match, which would confound the comparison we care
about.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProteinCNN(nn.Module):
    """Encode an integer-tokenised protein sequence into a fixed-width vector.

    Parameters
    ----------
    vocab_size : int
        Size of the amino-acid vocabulary including the pad token
        (default 26: 25 letters + pad).
    embed_dim : int
        Width of the per-position embedding (default 128).
    out_dim : int
        Width of the output embedding handed to the fusion block.
    channels : tuple of int
        Channel widths of the three conv layers; the thesis uses
        (32, 64, 96).
    kernels : tuple of int
        Kernel widths of the three conv layers; DeepDTA uses (4, 8, 12).
    dropout : float
        Dropout applied to the final MLP.
    """

    def __init__(
        self,
        vocab_size: int = 26,
        embed_dim: int = 128,
        out_dim: int = 64,
        channels: tuple[int, int, int] = (32, 64, 96),
        kernels: tuple[int, int, int] = (4, 8, 12),
        dropout: float = 0.1,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.conv1 = nn.Conv1d(embed_dim, channels[0], kernel_size=kernels[0])
        self.conv2 = nn.Conv1d(channels[0], channels[1], kernel_size=kernels[1])
        self.conv3 = nn.Conv1d(channels[1], channels[2], kernel_size=kernels[2])

        self.head = nn.Sequential(
            nn.Linear(channels[2], channels[2]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(channels[2], out_dim),
        )

    def forward(self, seq_idx: torch.Tensor) -> torch.Tensor:
        """seq_idx: (B, L) int64 — returns (B, out_dim)."""
        # (B, L) -> (B, L, E) -> (B, E, L) for Conv1d.
        h = self.embed(seq_idx).transpose(1, 2)
        h = F.relu(self.conv1(h), inplace=True)
        h = F.relu(self.conv2(h), inplace=True)
        h = F.relu(self.conv3(h), inplace=True)
        # Global max-pool over the sequence dimension.
        h, _ = h.max(dim=-1)
        return self.head(h)
