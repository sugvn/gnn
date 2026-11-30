"""
test_graph_transformer.py

Comprehensive automated tests for Graph Transformer (Transformer-GNN) IoT Scheduler:
- Model initialization, layer configuration, and parameter counts
- Node degree structural positional encoding
- Multi-head graph self-attention shapes across diverse topologies
- Backpropagation and gradient flow through all transformer layers
- Checkpoint serialization and round-trip loading
- End-to-end inference with normalization and latency tracking
- Integration with SchedulerAdapter and ScheduleValidator
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

# Setup imports
import sys
TEST_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TEST_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from graph_transformer_model import GraphTransformer, GraphTransformerLayer
from graph_transformer_inference import load_graph_transformer, run_graph_transformer_inference
from scheduler_adapter import SchedulerAdapter
from validation import ScheduleValidator


def test_graph_transformer_initialization():
    """Verify initialization of GraphTransformer with varying hyperparameters."""
    model = GraphTransformer(
        in_channels=5,
        hidden_channels=64,
        num_layers=3,
        heads=4,
        num_classes=3,
        dropout=0.1,
    )
    assert len(model.layers) == 3
    assert model.heads == 4
    assert model.hidden_channels == 64
    assert model.count_parameters() > 50000


def test_degree_structural_encoding():
    """Verify that node-degree positional encoding processes degree features properly."""
    model = GraphTransformer(in_channels=5, hidden_channels=64, num_layers=2, heads=2)
    # 5 nodes with different degrees in feature 0
    x = torch.tensor([
        [1.0, 1.0, 0.1, 0.2, 0.0],
        [2.0, 0.0, 0.3, 0.4, 0.0],
        [4.0, 2.0, 0.5, 0.6, 0.0],
        [1.0, 0.0, 0.7, 0.8, 0.0],
        [3.0, 1.0, 0.9, 1.0, 0.0],
    ], dtype=torch.float32)

    deg_feat = x[:, 0:1]
    deg_emb = model.degree_encoder(deg_feat)
    assert deg_emb.shape == (5, 64)
    # Ensure different degrees produce different structural embeddings
    assert not torch.allclose(deg_emb[0], deg_emb[1])
    assert not torch.allclose(deg_emb[1], deg_emb[2])


def test_attention_and_forward_pass_shapes():
    """Verify output shapes on various graph topologies with edge weights."""
    model = GraphTransformer(in_channels=5, hidden_channels=64, num_layers=2, heads=4, num_classes=3)
    model.eval()

    for num_nodes in [4, 8, 12]:
        x = torch.randn(num_nodes, 5)
        # Create ring graph
        src = torch.arange(num_nodes)
        dst = (src + 1) % num_nodes
        edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
        num_edges = edge_index.shape[1]
        edge_weight = torch.rand(num_edges)

        with torch.no_grad():
            logits = model(x, edge_index, edge_weight)

        assert logits.shape == (num_nodes, 3)
        assert not torch.isnan(logits).any()


def test_backpropagation_and_gradient_flow():
    """Verify backpropagation flows gradients to all attention, FFN, and degree encoder layers."""
    model = GraphTransformer(in_channels=5, hidden_channels=32, num_layers=2, heads=2, num_classes=3)
    model.train()

    num_nodes = 6
    x = torch.randn(num_nodes, 5, requires_grad=True)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]], dtype=torch.long)
    edge_weight = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], dtype=torch.float32)
    target = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)

    criterion = nn.CrossEntropyLoss()
    logits = model(x, edge_index, edge_weight)
    loss = criterion(logits, target)
    loss.backward()

    # Check that degree encoder received gradients
    for p in model.degree_encoder.parameters():
        assert p.grad is not None
        assert p.grad.norm().item() >= 0.0

    # Check that all transformer layers received gradients
    for layer in model.layers:
        for p in layer.attn.parameters():
            assert p.grad is not None
        for p in layer.ffn.parameters():
            assert p.grad is not None

    # Check classification head
    for p in model.head.parameters():
        assert p.grad is not None


def test_checkpoint_saving_and_loading():
    """Verify checkpoint serialization and parameter reconstruction."""
    model = GraphTransformer(in_channels=5, hidden_channels=32, num_layers=2, heads=2, num_classes=3)
    norm_mean = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    norm_std = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5])

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        tmp_path = Path(f.name)

    try:
        ckpt = {
            "model_type": "graph_transformer",
            "model_state_dict": model.state_dict(),
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "hidden_channels": 32,
            "num_layers": 2,
            "heads": 2,
        }
        torch.save(ckpt, tmp_path)

        loaded_model, l_mean, l_std, meta = load_graph_transformer(tmp_path)
        assert isinstance(loaded_model, GraphTransformer)
        assert torch.allclose(l_mean, norm_mean)
        assert torch.allclose(l_std, norm_std)
        assert meta["num_layers"] == 2
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_end_to_end_transformer_inference():
    """Verify full inference cycle on a synthetic sample."""
    model = GraphTransformer(in_channels=5, hidden_channels=32, num_layers=2, heads=2, num_classes=3)

    sample = {
        "graph_id": "test_graph_tf",
        "num_nodes": 4,
        "num_slots": 3,
        "num_tags": 2,
        "node_features": torch.tensor([
            [2.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [2.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
        ], dtype=torch.float32),
        "edge_index": torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], dtype=torch.long),
        "edge_weight": torch.tensor([50.0, 50.0, 50.0, 50.0, 50.0, 50.0], dtype=torch.float32),
        "schedule": torch.tensor([
            [1, 0, 2, 0],
            [0, 1, 0, 2],
            [0, 0, 0, 0],
        ], dtype=torch.long),
        "active_nodes": ["A0", "A1", "A2", "A3"],
        "tags": [
            {"id": 0, "host": 0},
            {"id": 1, "host": 1},
        ],
        "cg_threshold": 30.0,
    }

    norm_mean = torch.zeros(5)
    norm_std = torch.ones(5)

    res = run_graph_transformer_inference(model, sample, norm_mean, norm_std)
    assert res["raw_predictions"].shape == (3, 4)
    assert res["repaired_schedule"].shape[1] == 4
    assert res["inference_latency_ms"] > 0.0
    assert "repaired_validation" in res
    assert res["repaired_validation"]["is_valid"] is True
