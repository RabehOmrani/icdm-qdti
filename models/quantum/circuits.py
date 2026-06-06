"""Parameterised quantum circuits for the hybrid fusion block.

The EXPERIMENTAL_MATRIX document asks us to sweep four quantum-specific
axes: encoding scheme, qubit count, circuit depth, and entanglement
pattern.  This module provides a single circuit factory that produces
a PennyLane qnode configured for any combination of those axes, and
wraps it in a ``torch.nn.Module`` (via PennyLane's ``TorchLayer``) so
that the rest of the PyTorch pipeline can treat it as an ordinary layer
with trainable weights.

Three design decisions are worth naming up front.

First, angle encoding uses data re-uploading: the classical input is
injected once per variational layer, interleaved with trainable rotations
and a fixed entangling pattern.  This is the configuration the thesis
uses, and it is the one that realises the full Fourier degree of ``L``
promised by the Schuld-Sweke-Meyer characterisation theorem.  A single
encoding at the start of the circuit (the naive alternative) would cap
the Fourier degree at one regardless of how many variational layers
follow.

Second, amplitude encoding is implemented via PennyLane's
``AmplitudeEmbedding``, which pads or truncates the input to match
the 2**n_qubits amplitude space and normalises it.  Because amplitude
encoding loads all classical input once at the start of the circuit,
data re-uploading in the Fourier sense does not apply; what additional
layers buy us in this regime is expressive variational capacity, not
frequency content.  We therefore expect amplitude encoding to be weaker
on smooth regression targets with meaningful high-frequency content —
which is exactly the empirical pattern reported in both the thesis and
the wider QML benchmarking literature.

Third, the entanglement patterns are implemented as orthogonal
switches that can be composed with any encoding and any depth.  This
keeps the ablations clean: varying entanglement alone while holding
encoding, qubits, and depth fixed is a one-parameter change, and the
parameter budget of the circuit is unaffected by the entanglement
choice (entangling CNOTs have no trainable parameters).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

try:
    import pennylane as qml
    _HAS_PENNYLANE = True
except ImportError:                     # pragma: no cover
    _HAS_PENNYLANE = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class PQCConfig:
    """Static configuration for a PQC.

    Attributes
    ----------
    n_qubits : int
        One of {2, 4, 6, 8} per the paper's Table III grid; the main
        model uses 8.
    n_layers : int
        Re-uploading / variational depth, one of {1..5}; the main model
        uses 4 (paper Table II).
    encoding : str
        "angle" (main), "basis" (Table VI ablation), or "amplitude".
    entanglement : str
        "linear" (main CNOT chain), "full", "circular", or "none"
        (the no-CNOT ablation of Tables IV/V/VIII).
    init_std : float
        Standard deviation of the Gaussian initialisation of rotation
        parameters.  The thesis's identity-block initialisation uses
        0.01; this is what keeps the circuit near the identity unitary
        and sidesteps the barren-plateau regime that uniform random
        initialisation would land us in.
    """

    n_qubits: int = 8
    n_layers: int = 4
    encoding: str = "angle"
    entanglement: str = "linear"
    init_std: float = 0.01

    # How many classical features the outside world feeds into the PQC.
    # For angle encoding this equals n_qubits.  For amplitude encoding
    # the PQC pads internally, but we still accept a vector of length
    # n_qubits so the fusion interface is stable.
    @property
    def input_dim(self) -> int:
        return self.n_qubits


# ---------------------------------------------------------------------------
# Entangling patterns
# ---------------------------------------------------------------------------
def _entangle(n_qubits: int, pattern: str) -> None:
    """Apply the selected CNOT entanglement pattern in place."""
    if pattern == "none":
        # No-CNOT ablation (paper Tables IV/V/VIII): keep the local
        # rotations but apply no entangling gates at all.
        return
    if pattern == "linear":
        # Nearest-neighbour chain: 0->1, 1->2, ..., (n-2)->(n-1).
        for q in range(n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
    elif pattern == "circular":
        # Linear chain plus a ring-closing CNOT back to qubit 0.
        for q in range(n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        if n_qubits >= 2:
            qml.CNOT(wires=[n_qubits - 1, 0])
    elif pattern == "full":
        # All-to-all: every ordered pair gets a CNOT.
        # This scales as O(n^2) gates per layer, so at n=12 this is the
        # most expensive entanglement choice in the matrix by far.
        for q in range(n_qubits):
            for r in range(n_qubits):
                if q != r:
                    qml.CNOT(wires=[q, r])
    else:
        raise ValueError(f"unknown entanglement pattern={pattern!r}")


# ---------------------------------------------------------------------------
# Circuit definitions
# ---------------------------------------------------------------------------
def _build_angle_qnode(cfg: PQCConfig, dev):
    """Angle encoding with data re-uploading.

    The circuit structure is:

        for each of L layers:
            RY(x_i), RZ(x_i)   on each qubit            (encoding)
            RY(theta_i), RZ(theta_i) on each qubit      (variational)
            CNOT chain according to ``entanglement``    (entangling)
        measure <Z_i> on each qubit

    This is the circuit of Chapter 6.4, generalised so that ``n_qubits``
    and ``n_layers`` are free parameters and the entangling pattern is
    selectable.  Trainable parameter count per layer is ``2 * n_qubits``.
    """

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        # inputs: (n_qubits,)  — classical features, pre-scaled to [-pi/2, pi/2]
        # weights: (n_layers, n_qubits, 2)  — RY and RZ angles per qubit per layer
        for layer in range(cfg.n_layers):
            # Data encoding (re-uploading happens here every layer).
            # U_enc(z_k) = RY(z_k) RZ(z_k)  [Eq. 6] -> RZ applied first.
            for q in range(cfg.n_qubits):
                qml.RZ(inputs[q], wires=q)
                qml.RY(inputs[q], wires=q)
            # Variational rotations: RZ(theta_2) RY(theta_1)  [Eq. 10].
            for q in range(cfg.n_qubits):
                qml.RY(weights[layer, q, 0], wires=q)
                qml.RZ(weights[layer, q, 1], wires=q)
            # Entanglement applied in every layer, matching U = prod_l U_l
            # with each U_l containing U_ent  [Eq. 10-11]. The no-CNOT
            # ablation is expressed via entanglement="none".
            _entangle(cfg.n_qubits, cfg.entanglement)

        return [qml.expval(qml.PauliZ(q)) for q in range(cfg.n_qubits)]

    weight_shape = (cfg.n_layers, cfg.n_qubits, 2)
    return circuit, weight_shape


def _build_amplitude_qnode(cfg: PQCConfig, dev):
    """Amplitude encoding with variational layers.

    Because amplitude encoding loads the entire classical input as
    normalised state amplitudes in a single step, it does not support
    data re-uploading in the Fourier sense.  The variational layers that
    follow the encoding are still meaningful — they rotate the state
    around inside the encoded subspace — but their role is to shape the
    measurement distribution rather than to increase the Fourier degree
    of the learned function.

    Circuit structure:

        AmplitudeEmbedding(padded input, normalize=True) across n qubits
        for each of L layers:
            RY(theta_i), RZ(theta_i) on each qubit
            CNOT chain according to ``entanglement``
        measure <Z_i> on each qubit

    The input vector is padded to length 2**n_qubits internally by
    PennyLane; we accept a length-n_qubits vector from the caller to
    keep the fusion interface uniform.
    """

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        # Pad inputs to 2**n amplitudes. PennyLane's AmplitudeEmbedding
        # will normalise; we pad with zeros on the right. The padding is
        # done inside PennyLane via pad_with=0.0.
        qml.AmplitudeEmbedding(
            features=inputs,
            wires=range(cfg.n_qubits),
            normalize=True,
            pad_with=0.0,
        )
        for layer in range(cfg.n_layers):
            for q in range(cfg.n_qubits):
                qml.RY(weights[layer, q, 0], wires=q)
                qml.RZ(weights[layer, q, 1], wires=q)
            if layer < cfg.n_layers - 1:
                _entangle(cfg.n_qubits, cfg.entanglement)
        return [qml.expval(qml.PauliZ(q)) for q in range(cfg.n_qubits)]

    weight_shape = (cfg.n_layers, cfg.n_qubits, 2)
    return circuit, weight_shape


def _build_basis_qnode(cfg: PQCConfig, dev):
    """Basis encoding with variational layers (paper Table VI ablation).

    Each scalar feature is binarised (sign threshold at 0) and loaded into
    a computational-basis state via an ``X`` flip on the corresponding
    qubit. Basis encoding carries no continuous information and no Fourier
    spectrum, so the variational layers can only redistribute amplitude
    starting from a single basis state. The paper reports this as the
    weakest encoding (CI 0.874, below the classical baseline), which this
    circuit reproduces structurally.
    """

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        for q in range(cfg.n_qubits):
            # Differentiable-free basis preparation: flip qubit q to |1>
            # when the (already tanh-bounded) feature is positive.
            qml.RX((1.0 + torch.sign(inputs[q])) * (math.pi / 2.0), wires=q)
        for layer in range(cfg.n_layers):
            for q in range(cfg.n_qubits):
                qml.RY(weights[layer, q, 0], wires=q)
                qml.RZ(weights[layer, q, 1], wires=q)
            _entangle(cfg.n_qubits, cfg.entanglement)
        return [qml.expval(qml.PauliZ(q)) for q in range(cfg.n_qubits)]

    weight_shape = (cfg.n_layers, cfg.n_qubits, 2)
    return circuit, weight_shape


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------
def build_pqc(cfg: PQCConfig) -> nn.Module:
    """Build a PQC configured as ``cfg`` and return it as a ``nn.Module``.

    The returned module is a thin wrapper around a PennyLane TorchLayer.
    Its forward signature is ``(batch, n_qubits) -> (batch, n_qubits)``;
    the batch dimension is handled internally by TorchLayer (which loops
    over samples).  On the default.qubit simulator the per-sample loop
    is the dominant cost at training time — Chapter 7.2 of the thesis
    reports roughly a 40% per-epoch overhead relative to the classical
    baseline at 8 qubits, which is consistent with what we observe here.
    """
    if not _HAS_PENNYLANE:                 # pragma: no cover
        raise ImportError("pennylane is required for quantum models.")

    dev = qml.device("default.qubit", wires=cfg.n_qubits)

    if cfg.encoding == "angle":
        circuit, shape = _build_angle_qnode(cfg, dev)
    elif cfg.encoding == "basis":
        circuit, shape = _build_basis_qnode(cfg, dev)
    elif cfg.encoding == "amplitude":
        circuit, shape = _build_amplitude_qnode(cfg, dev)
    else:
        raise ValueError(f"unknown encoding={cfg.encoding!r}")

    # Identity-block initialisation: small Gaussian around zero keeps the
    # circuit near the identity unitary and gradient norms well-separated
    # from the barren-plateau regime (Chapter 4.4.1).
    init_method = {
        "weights": lambda t: torch.nn.init.normal_(t, mean=0.0, std=cfg.init_std),
    }

    layer = qml.qnn.TorchLayer(circuit, weight_shapes={"weights": shape}, init_method=init_method)

    return _PQCWrapper(layer, cfg)


class _PQCWrapper(nn.Module):
    """Thin module around a TorchLayer that keeps the cfg accessible.

    Making the config a module attribute helps debugging and figure
    generation (we can look up the circuit's qubit count, depth, and
    entanglement without carrying a separate config object around).
    """

    def __init__(self, layer: nn.Module, cfg: PQCConfig):
        super().__init__()
        self.layer = layer
        self.cfg = cfg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_qubits) -> (B, n_qubits)
        return self.layer(x)


def count_pqc_parameters(cfg: PQCConfig) -> int:
    """Count trainable parameters of a PQC configured as ``cfg``.

    Used by the parameter-matching check in the model factory. The count
    is always ``n_layers * n_qubits * 2`` for the ansätze implemented
    here, because RY and RZ per qubit per layer are the only trainable
    gates and every CNOT is parameter-free.
    """
    return cfg.n_layers * cfg.n_qubits * 2
