"""
test_visualization_data.py

Unit tests for Plotly graph figures, timeline charts, and metric displays.
"""

import sys
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
import pytest
import torch

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

for p in [str(SRC_DIR), str(PROJECT_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from graph_visualization import (
    build_confusion_matrix_figure,
    build_loss_curves_figure,
    build_network_graph_figure,
    build_timeline_figure,
)


def test_build_network_graph_figure():
    """Verify Plotly network graph figure creates valid trace data."""
    sample = {
        "graph_id": "test_graph",
        "num_nodes": 4,
        "num_tags": 2,
        "positions": torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        "edge_index": torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long),
        "edge_weight": torch.tensor([40.0, 40.0, 40.0, 40.0]),
        "tags": [{"id": 0, "host": 0}, {"id": 1, "host": 2}],
    }
    repaired_schedule = np.array([[1, 2, 0, 0], [0, 0, 1, 2]])

    fig = build_network_graph_figure(
        sample=sample,
        mode="repaired",
        selected_slot=0,
        repaired_schedule=repaired_schedule,
    )

    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 2  # Edge trace + Node trace


def test_build_timeline_figure():
    """Verify Plotly scheduling timeline heatmap is constructed properly."""
    schedule = np.array([[1, 2, 0], [0, 1, 2]])
    tags = [{"id": 0, "host": 0}, {"id": 1, "host": 1}]

    fig = build_timeline_figure(
        schedule_matrix=schedule,
        num_nodes=3,
        tags=tags,
        title="Test Timeline",
    )

    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert fig.data[0].type == "heatmap"


def test_build_metric_figures():
    """Verify confusion matrix and loss curve plots generate valid figures."""
    cm = np.array([[10, 1, 2], [1, 15, 0], [2, 0, 8]])
    cm_fig = build_confusion_matrix_figure(cm)
    assert isinstance(cm_fig, go.Figure)

    history = {
        "epochs": [
            {"epoch": 1, "train_loss": 0.8, "val_loss": 0.75, "train_acc": 0.6, "val_acc": 0.62},
            {"epoch": 2, "train_loss": 0.7, "val_loss": 0.68, "train_acc": 0.68, "val_acc": 0.71},
        ]
    }
    loss_fig = build_loss_curves_figure(history)
    assert isinstance(loss_fig, go.Figure)
    assert len(loss_fig.data) == 4  # train loss, val loss, train acc, val acc

