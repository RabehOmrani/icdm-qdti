"""Quantum fusion block.

This module plays the same architectural role as ``ClassicalFusion`` but
uses a parameterised quantum circuit in place of the small MLP.  The
interface is deliberately identical — both modules accept a
``(B, in_dim)`` tensor and return a ``(B, register_dim)`` tensor — so
the surrounding model code need not know which one is installed.

The pre-PQC projection and input scaling live here rather than inside
the circuit.  This separation matters for two reasons.  The first is
that the scaling step is encoding-specific: angle encoding needs inputs
in roughly ``[-pi/2, pi/2]`` so that the rotation gates sit in their
most sensitive regime, while amplitude encoding needs a vector of any
finite range that can be normalised to a valid quantum state.  Having
the fusion module own the scaling lets the circuit stay generic. The
second reason is that PennyLane's autograd machinery interacts more
predictably with ordinary PyTorch operations when the non-quantum
pre-processing (``Linear``, ``tanh``, ``*pi/2``) happens before the
TorchLayer call rather than inside it.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .circuits import PQCConfig, build_pqc


class QuantumFusion(nn.Module):
    """Hybrid fusion block: Linear -> scale -> PQC.

    Parameters
    ----------
    in_dim : int
        Width of the concatenated drug+protein embedding feeding the block.
    cfg : PQCConfig
        Full configuration of the PQC — qubit count, depth, encoding,
        entanglement pattern.  The register width (``cfg.n_qubits``) is
        also the output width of this module.
    """

    def __init__(self, in_dim: int, cfg: PQCConfig):
        super().__init__()
        self.cfg = cfg
        # Pre-PQC linear projection. Matches Chapter 6.4.1 of the thesis.
        self.pre_proj = nn.Linear(in_dim, cfg.n_qubits)
        self.pqc = build_pqc(cfg)

        # Scale factors for each encoding scheme:
        #  - angle:   inputs treated as rotation angles; tanh * pi/2 keeps
        #             them inside one period of the rotation gate.
        #  - amplitude: inputs are unnormalised amplitudes; the circuit's
        #             AmplitudeEmbedding handles normalisation, but we
        #             still apply a tanh to keep the magnitudes bounded
        #             so that the normalisation is numerically stable.
        if cfg.encoding == "angle":
            self._scale = math.pi / 2
        elif cfg.encoding in ("amplitude", "basis"):
            # amplitude: AmplitudeEmbedding normalises internally; basis:
            # the circuit only reads sign(z), so the magnitude is irrelevant
            # and a unit tanh range keeps the threshold well-conditioned.
            self._scale = 1.0
        else:
            raise ValueError(f"unknown encoding={cfg.encoding!r}")

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, in_dim) -> (B, n_qubits) expectation values."""
        z = self.pre_proj(z)
        z = torch.tanh(z) * self._scale
        return self.pqc(z)
