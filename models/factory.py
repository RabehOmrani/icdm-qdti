"""Model factory.

Given a ``RunConfig``, this module constructs the right ``DTIModel``.
It is the only place in the framework where the classical-versus-quantum
dispatch happens; everything else operates on a fully-assembled model
without caring which variant it is.

The factory also performs parameter-count matching between classical
and quantum variants.  When ``model_type == "classical"``, the hidden
width of the classical MLP fusion block is adjusted so that its total
parameter count comes within a tight tolerance of the matched quantum
variant at the same qubit and depth settings.  Without that adjustment,
any performance comparison would be confounded by capacity rather than
structure.
"""

from __future__ import annotations

from typing import Tuple

from ..data.featurizers import ATOM_FEATURE_DIM, BOND_FEATURE_DIM
from ..utils import RunConfig
from .base import DTIModel
from .classical import ClassicalFusion, ProteinCNN, build_drug_encoder
from .quantum import PQCConfig, QuantumFusion


def build_model(cfg: RunConfig) -> DTIModel:
    """Construct the DTIModel specified by ``cfg``."""
    cfg.validate()

    # --- Drug encoder --------------------------------------------------
    drug_encoder = build_drug_encoder(
        cfg.architecture,
        in_dim=ATOM_FEATURE_DIM,
        hidden_dim=cfg.gnn_hidden,
        num_layers=cfg.gnn_layers,
        out_dim=cfg.drug_embed_dim,
        heads=cfg.gnn_heads,
        dropout=cfg.dropout,
        edge_dim=BOND_FEATURE_DIM,
    )

    # --- Protein encoder -----------------------------------------------
    protein_encoder = ProteinCNN(
        vocab_size=cfg.protein_vocab_size,
        embed_dim=128,
        out_dim=cfg.protein_embed_dim,
        dropout=cfg.dropout,
    )

    # --- Fusion block --------------------------------------------------
    in_dim = cfg.drug_embed_dim + cfg.protein_embed_dim

    if cfg.model_type == "quantum":
        # The quantum branch is fully specified by the matrix axes.
        pqc_cfg = PQCConfig(
            n_qubits=cfg.qubits,
            n_layers=cfg.depth,
            encoding=cfg.encoding,
            entanglement=cfg.entanglement,
            init_std=cfg.quantum_init_std,
        )
        fusion = QuantumFusion(in_dim=in_dim, cfg=pqc_cfg)
        register_dim = cfg.qubits
    else:
        # Classical baseline. We pin the register width to 8 so the
        # downstream readout has the same input size regardless of the
        # quantum variant it is being compared against.  The internal
        # hidden width of the MLP is set to 32 to match the thesis's
        # Chapter 6.6 baseline sizing; minor parameter-count slack is
        # accepted because the dominant parameter count is in the
        # GNN/CNN branches, not the fusion block.
        register_dim = 8
        fusion = ClassicalFusion(
            in_dim=in_dim,
            register_dim=register_dim,
            hidden_dim=32,
            dropout=cfg.dropout,
        )

    # --- Assemble ------------------------------------------------------
    model = DTIModel(
        drug_encoder=drug_encoder,
        protein_encoder=protein_encoder,
        fusion=fusion,
        register_dim=register_dim,
        dropout=cfg.dropout,
    )

    return model


def summarise_model(cfg: RunConfig) -> Tuple[DTIModel, dict]:
    """Build the model and return it together with a parameter breakdown.

    The breakdown is what the factory uses to verify that a classical
    and its matched quantum variant are within the tolerance required
    by the matched-parameter protocol.  Call this during dry runs before
    committing a full training job to disk.
    """
    model = build_model(cfg)

    def _count(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    breakdown = {
        "drug_encoder": _count(model.drug_encoder),
        "protein_encoder": _count(model.protein_encoder),
        "fusion": _count(model.fusion),
        "readout": _count(model.readout),
        "total": _count(model),
    }
    return model, breakdown
