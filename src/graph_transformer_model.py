"""
graph_transformer_model.py

Genuine Graph-Aware Transformer (Transformer-GNN) for Batteryless IoT Sensor Networks.

Architecture Overview:
----------------------
Inspired by the RobustGANTT / DeepGANTT framework (Perez-Ramirez et al., arXiv:2407.08479v1, ACM/IEEE IPSN '23)
and Graph Transformer foundations (Dwivedi & Bresson, 2020; Shi et al., 2021).

Components:
1. Node Feature Projection: Projects continuous IoT sensor & slot state features into d_model.
2. Node-Degree Structural/Positional Encoding (PE): Injective topological symmetry-breaking
   encoding derived from node degree to distinguish multi-hop carrier interference topologies.
3. Multi-Head Graph Self-Attention: Masked topological multi-head attention conditioned on carrier
   link signal strengths (edge weights) with gated residual connections (beta gating).
4. Pre-Layer Normalization: Stabilizes multi-layer gradients across diverse graph densities.
5. Position-wise Feed-Forward Networks (FFN): Non-linear two-layer MLP with GELU activations.
6. Residual Skip Connections: Preserves identity across both attention and FFN sub-layers.
7. Scheduling Classification Head: Maps contextual node embeddings to 3 discrete IoT actions
   [0: OFF (Idle), 1: TAG (Backscattering), 2: CG (RF Carrier Generator)].
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv


class GraphTransformerLayer(nn.Module):
    """
    Single Graph Transformer Block.
    Applies:
    1. Pre-LayerNorm
    2. Multi-Head Topological Graph Self-Attention with Edge Feature Conditioning
    3. Residual Connection + Dropout
    4. Pre-LayerNorm
    5. Feed-Forward Network (FFN) with GELU activation
    6. Residual Connection + Dropout
    """

    def __init__(
        self,
        hidden_channels: int = 128,
        heads: int = 4,
        edge_dim: int = 1,
        dropout: float = 0.15,
        ffn_expansion: int = 2,
    ):
        super().__init__()
        assert (
            hidden_channels % heads == 0
        ), f"hidden_channels ({hidden_channels}) must be divisible by heads ({heads})"

        self.hidden_channels = hidden_channels
        self.heads = heads
        self.out_channels_per_head = hidden_channels // heads

        # Pre-Layer Normalizations
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.norm2 = nn.LayerNorm(hidden_channels)

        # Graph Self-Attention with edge feature support and gating
        self.attn = TransformerConv(
            in_channels=hidden_channels,
            out_channels=self.out_channels_per_head,
            heads=heads,
            concat=True,
            beta=True,  # Gated residual connection between node feature & aggregated neighborhood
            edge_dim=edge_dim,
            dropout=dropout,
            root_weight=True,
        )

        # Feed-Forward Network
        ffn_dim = hidden_channels * ffn_expansion
        self.ffn = nn.Sequential(
            nn.Linear(hidden_channels, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_channels),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass for a single Graph Transformer layer.
        Args:
            x: Node feature tensor [num_nodes, hidden_channels]
            edge_index: Graph connectivity [2, num_edges]
            edge_weight: Link weights / carrier strength [num_edges] or [num_edges, 1]
        """
        # Format edge attribute
        edge_attr = None
        if edge_weight is not None:
            if edge_weight.dim() == 1:
                edge_attr = edge_weight.unsqueeze(-1)
            else:
                edge_attr = edge_weight

        # 1. Pre-LN + Multi-Head Graph Self-Attention
        x_norm1 = self.norm1(x)
        attn_out = self.attn(x_norm1, edge_index, edge_attr=edge_attr)
        x = x + self.dropout(attn_out)

        # 2. Pre-LN + Feed-Forward Network
        x_norm2 = self.norm2(x)
        ffn_out = self.ffn(x_norm2)
        x = x + self.dropout(ffn_out)

        return x


class GraphTransformer(nn.Module):
    """
    Complete Graph Transformer (Transformer-GNN) architecture for IoT scheduling.

    Input features:
      - x: [num_nodes, in_channels=5] (degree, hosted_tags, x_coord, y_coord, slot_fraction)
      - edge_index: [2, num_edges]
      - edge_weight: [num_edges] (RF carrier reception power)

    Output:
      - logits: [num_nodes, num_classes=3] for [0: OFF, 1: TAG, 2: CG]
    """

    def __init__(
        self,
        in_channels: int = 5,
        hidden_channels: int = 128,
        num_layers: int = 4,
        heads: int = 4,
        num_classes: int = 3,
        dropout: float = 0.15,
        edge_dim: int = 1,
        ffn_expansion: int = 2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.heads = heads
        self.num_classes = num_classes
        self.dropout_p = dropout

        # 1. Node Feature Projection
        self.feature_encoder = nn.Linear(in_channels, hidden_channels)

        # 2. Node-Degree Structural Positional Encoding (PE)
        # Degree provides crucial topological symmetry-breaking in symmetric graphs
        self.degree_encoder = nn.Sequential(
            nn.Linear(1, hidden_channels // 2),
            nn.GELU(),
            nn.Linear(hidden_channels // 2, hidden_channels),
        )

        self.init_norm = nn.LayerNorm(hidden_channels)
        self.init_dropout = nn.Dropout(dropout)

        # 3. Stack of Graph Transformer Layers
        self.layers = nn.ModuleList([
            GraphTransformerLayer(
                hidden_channels=hidden_channels,
                heads=heads,
                edge_dim=edge_dim,
                dropout=dropout,
                ffn_expansion=ffn_expansion,
            )
            for _ in range(num_layers)
        ])

        # 4. Final Normalization
        self.final_norm = nn.LayerNorm(hidden_channels)

        # 5. Multi-Class Scheduling Classification Head
        self.head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through the Graph Transformer.
        """
        # Node degree is feature index 0 in the 5-dim representation
        deg_feat = x[:, 0:1]

        # Combine feature projection + degree structural positional encoding
        h_feat = self.feature_encoder(x)
        h_deg = self.degree_encoder(deg_feat)
        h = self.init_norm(h_feat + h_deg)
        h = self.init_dropout(h)

        # Pass through Graph Transformer blocks
        for layer in self.layers:
            h = layer(h, edge_index, edge_weight)

        # Final normalization and classification
        h = self.final_norm(h)
        logits = self.head(h)
        return logits

    def count_parameters(self) -> int:
        """Returns total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

