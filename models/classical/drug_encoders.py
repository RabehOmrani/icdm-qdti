"""Classical drug encoders.

Four GNN variants are implemented here, each instantiating the same
project-layers-pool-head template but with a different message-passing
operator in the middle.  They are the four architectures named in the
EXPERIMENTAL_MATRIX as "classical backbones", and they are chosen
precisely because they cover the main axes of inductive bias in the
modern GNN toolkit: spectral convolution (GCN), attention over neighbours
(GAT), inductive sampling-flavoured aggregation (GraphSAGE), and
transformer-style self-attention over the neighbourhood (Graph Transformer).

Each encoder returns a single graph-level embedding of size
``drug_embed_dim`` per molecule, which is the interface the downstream
fusion block expects.  Holding that interface constant across the four
architectures is what lets us swap them in and out of the matrix without
touching the rest of the pipeline.

Why we build in both ``edge_attr``-aware and edge-ignorant paths:
``GCNConv`` and ``SAGEConv`` in PyG's default form do not consume edge
features, whereas ``GATv2Conv`` and ``TransformerConv`` do through their
``edge_dim`` argument.  The bond-aware variants tend to gain about one
CI point over their edge-ignorant cousins on Davis; since the atom
features already encode most of the chemically meaningful information,
the gap is small but real, and we take it where we can get it.
"""

from __future__ import annotations

from typing import Dict, Type

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATv2Conv,
    GCNConv,
    GINConv,
    SAGEConv,
    TransformerConv,
    global_add_pool,
    global_mean_pool,
)


# ---------------------------------------------------------------------------
# Common base
# ---------------------------------------------------------------------------
class _DrugEncoderBase(nn.Module):
    """Skeleton shared by all four drug encoders.

    Subclasses override ``_build_conv`` to supply the message-passing
    operator.  Everything else — input projection, residual+batchnorm
    structure, readout head — is inherited.
    """

    uses_edge_attr: bool = False  # subclasses override

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        out_dim: int = 64,
        heads: int = 4,
        dropout: float = 0.1,
        edge_dim: int = 6,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.heads = heads
        self.edge_dim = edge_dim

        # Project atom features into the hidden width.
        self.input_proj = nn.Linear(in_dim, hidden_dim)

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(self._build_conv(hidden_dim, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        # Graph-level readout: concat of sum and mean pool, projected to out_dim.
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    # --------------------------------------------------------------- hooks
    def _build_conv(self, in_dim: int, out_dim: int) -> nn.Module:
        raise NotImplementedError

    def _apply_conv(self, conv, x, edge_index, edge_attr):
        """Subclasses can override if their conv takes non-standard kwargs."""
        if self.uses_edge_attr:
            return conv(x, edge_index, edge_attr=edge_attr)
        return conv(x, edge_index)

    # --------------------------------------------------------------- forward
    def forward(self, data) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = getattr(data, "edge_attr", None)

        h = self.input_proj(x)
        for conv, bn in zip(self.convs, self.bns):
            h_new = self._apply_conv(conv, h, edge_index, edge_attr)
            h_new = bn(h_new)
            h_new = F.relu(h_new, inplace=True)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)
            # Residual when widths match (always, here).
            h = h + h_new

        # Dual pool — sum catches counts, mean catches averages.
        hg = torch.cat([global_add_pool(h, batch), global_mean_pool(h, batch)], dim=-1)
        return self.head(hg)


# ---------------------------------------------------------------------------
# Concrete variants
# ---------------------------------------------------------------------------
class GCNDrugEncoder(_DrugEncoderBase):
    """Graph convolutional network (Kipf & Welling 2017)."""

    uses_edge_attr = False

    def _build_conv(self, in_dim: int, out_dim: int) -> nn.Module:
        # add_self_loops=True stabilises training for graphs that have
        # isolated nodes (disconnected fragments in some SMILES).
        return GCNConv(in_dim, out_dim, add_self_loops=True, normalize=True)


class GATDrugEncoder(_DrugEncoderBase):
    """Graph attention network (Veličković et al.), v2 variant (Brody et al.).

    v2 is the default because the original GAT's attention collapses to a
    degenerate ranking in practice; v2's more expressive attention function
    avoids that and tends to converge faster on molecular graphs.
    """

    uses_edge_attr = True

    def _build_conv(self, in_dim: int, out_dim: int) -> nn.Module:
        assert out_dim % self.heads == 0, "hidden_dim must be divisible by heads"
        return GATv2Conv(
            in_dim,
            out_dim // self.heads,
            heads=self.heads,
            edge_dim=self.edge_dim,
            dropout=self.dropout,
            add_self_loops=True,
            concat=True,
        )


class SAGEDrugEncoder(_DrugEncoderBase):
    """GraphSAGE (Hamilton et al. 2017) with mean aggregation."""

    uses_edge_attr = False

    def _build_conv(self, in_dim: int, out_dim: int) -> nn.Module:
        return SAGEConv(in_dim, out_dim, aggr="mean")


class TransformerDrugEncoder(_DrugEncoderBase):
    """Graph transformer (Shi et al.) via PyG's TransformerConv.

    Self-attention is computed per-node over the 1-hop neighbourhood,
    with edge features participating as additive biases on the attention
    logits.  This tends to be the strongest of the four at the cost of
    the largest parameter count at equivalent hidden width.
    """

    uses_edge_attr = True

    def _build_conv(self, in_dim: int, out_dim: int) -> nn.Module:
        assert out_dim % self.heads == 0
        return TransformerConv(
            in_dim,
            out_dim // self.heads,
            heads=self.heads,
            edge_dim=self.edge_dim,
            dropout=self.dropout,
            beta=False,
            concat=True,
        )


class GINDrugEncoder(_DrugEncoderBase):
    """Graph Isomorphism Network (Xu et al. 2019) — the paper's drug encoder.

    Implements Eq. (4) of the paper:

        h_v^(k) = MLP^(k)( (1 + eps^(k)) h_v^(k-1) + sum_{u in N(v)} h_u^(k-1) )

    ``eps`` is trainable (``train_eps=True``), matching the most expressive
    GIN variant. Each layer's ``MLP^(k)`` is a two-layer perceptron with a
    ReLU non-linearity, which is the standard injective aggregator that
    gives GIN its discriminative power among message-passing GNNs. Edge
    features are deliberately not consumed: Eq. (4) is a plain sum over the
    neighbourhood with no edge term, so consuming ``edge_attr`` here would
    depart from the formulation the paper states.
    """

    uses_edge_attr = False

    def _build_conv(self, in_dim: int, out_dim: int) -> nn.Module:
        mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(out_dim, out_dim),
        )
        return GINConv(mlp, train_eps=True)


# ---------------------------------------------------------------------------
# Registry + builder
# ---------------------------------------------------------------------------
DRUG_ENCODER_REGISTRY: Dict[str, Type[_DrugEncoderBase]] = {
    "GIN": GINDrugEncoder,
    "GCN": GCNDrugEncoder,
    "GAT": GATDrugEncoder,
    "GraphSAGE": SAGEDrugEncoder,
    "GraphTransformer": TransformerDrugEncoder,
}


def build_drug_encoder(name: str, **kwargs) -> _DrugEncoderBase:
    """Instantiate a drug encoder by name, forwarding kwargs to its ``__init__``."""
    if name not in DRUG_ENCODER_REGISTRY:
        raise ValueError(
            f"unknown drug encoder {name!r}; available: {sorted(DRUG_ENCODER_REGISTRY)}"
        )
    return DRUG_ENCODER_REGISTRY[name](**kwargs)
