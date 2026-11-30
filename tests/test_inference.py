"""
test_inference.py

Unit tests for GNN models and inference execution.
"""

import sys
from pathlib import Path
import numpy as np
import pytest
import torch

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

for p in [str(SRC_DIR), str(PROJECT_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from gnn_model import BaselineGCN, ImprovedGCN
from inference import run_gnn_inference


def test_baseline_gcn_shapes():
    """Verify BaselineGCN forward pass produces [num_nodes, 3] logits."""
    model = BaselineGCN(in_channels=5, hidden_channels=64, num_classes=3)
    model.eval()

    num_nodes = 8
    x = torch.randn((num_nodes, 5))
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    edge_weight = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32)

    with torch.no_grad():
        out = model(x, edge_index, edge_weight)

    assert out.shape == (num_nodes, 3)
    assert not torch.isnan(out).any()


def test_improved_gcn_shapes():
    """Verify ImprovedGCN forward pass produces [num_nodes, 3] logits with residual connections."""
    model = ImprovedGCN(in_channels=5, hidden_channels=128, num_classes=3)
    model.eval()

    num_nodes = 10
    x = torch.randn((num_nodes, 5))
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
    edge_weight = torch.tensor([2.0, 3.0, 1.5], dtype=torch.float32)

    with torch.no_grad():
        out = model(x, edge_index, edge_weight)

    assert out.shape == (num_nodes, 3)
    assert not torch.isnan(out).any()


def test_end_to_end_inference():
    """Verify run_gnn_inference returns complete metrics and valid outputs."""
    model = ImprovedGCN(in_channels=5, hidden_channels=64, num_classes=3)
    model.eval()

    sample = {
        "graph_id": "test_graph",
        "num_nodes": 4,
        "num_tags": 2,
        "num_slots": 2,
        "node_features": torch.randn((4, 4)),
        "positions": torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        "edge_index": torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long),
        "edge_weight": torch.tensor([50.0, 50.0, 50.0, 50.0]),
        "schedule": torch.tensor([[1, 2, 0, 0], [0, 0, 1, 2]]),
        "tags": [{"id": 0, "host": 0}, {"id": 1, "host": 2}],
        "cg_threshold": 30.0,
    }

    res = run_gnn_inference(model, sample)
    assert "accuracy" in res
    assert "macro_f1" in res
    assert "inference_latency_ms" in res
    assert res["raw_predictions"].shape == (2, 4)
    assert res["repaired_schedule"].shape[1] == 4
    assert res["repaired_validation"]["is_valid"] is True

