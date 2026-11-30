"""
gnn_model.py

Graph Neural Network model architectures for IoT Carrier & Tag Scheduling:
1. BaselineGCN: 2-layer GCNConv baseline (compatible with existing checkpoints).
2. ImprovedGCN: 3-layer Residual Graph Convolutional Network with Layer Normalization
   and skip-connections for deep multi-hop carrier interference reasoning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class BaselineGCN(nn.Module):
    """
    2-layer Graph Convolutional Network baseline.
    Input features: [num_nodes, 5] (degree, hosted_tags, x, y, slot_fraction)
    Output: [num_nodes, 3] (logits for 0=OFF, 1=TAG, 2=CG)
    """

    def __init__(self, in_channels: int = 5, hidden_channels: int = 64, num_classes: int = 3, dropout: float = 0.2):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.out = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor = None) -> torch.Tensor:
        x = self.conv1(x, edge_index, edge_weight=edge_weight)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, edge_index, edge_weight=edge_weight)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        logits = self.out(x)
        return logits


class ImprovedGCN(nn.Module):
    """
    Enhanced 3-layer Residual GCN with Layer Normalization.
    Features:
    - Expanded receptive field (3 hops) to resolve carrier interference.
    - Residual skip connections preventing vanishing gradients.
    - LayerNorm stabilizing training dynamics across heterogeneous topologies.
    - Input: [num_nodes, 5], Output: [num_nodes, 3]
    """

    def __init__(
        self,
        in_channels: int = 5,
        hidden_channels: int = 128,
        num_classes: int = 3,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_channels, hidden_channels)
        self.conv1 = GCNConv(hidden_channels, hidden_channels)
        self.norm1 = nn.LayerNorm(hidden_channels)

        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.norm2 = nn.LayerNorm(hidden_channels)

        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.norm3 = nn.LayerNorm(hidden_channels)

        self.out_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, num_classes),
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor = None) -> torch.Tensor:
        # Linear projection to hidden dimensions
        h0 = F.relu(self.in_proj(x))

        # Block 1
        h1 = self.conv1(h0, edge_index, edge_weight=edge_weight)
        h1 = self.norm1(h1)
        h1 = F.relu(h1)
        h1 = F.dropout(h1, p=self.dropout, training=self.training) + h0  # Residual

        # Block 2
        h2 = self.conv2(h1, edge_index, edge_weight=edge_weight)
        h2 = self.norm2(h2)
        h2 = F.relu(h2)
        h2 = F.dropout(h2, p=self.dropout, training=self.training) + h1  # Residual

        # Block 3
        h3 = self.conv3(h2, edge_index, edge_weight=edge_weight)
        h3 = self.norm3(h3)
        h3 = F.relu(h3)
        h3 = F.dropout(h3, p=self.dropout, training=self.training) + h2  # Residual

        logits = self.out_head(h3)
        return logits

