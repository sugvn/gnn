"""
graph_visualization.py

Interactive graph visualization engine using Plotly and NetworkX.
Renders dynamic network graphs with real node features, hosted tags, edge weights,
and slot-by-slot scheduling states (OFF, TAG, CG).
Also renders the interactive scheduling timeline.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import networkx as nx
import numpy as np
import plotly.graph_objects as go
import torch


# Color Palette for Scheduling States
ACTION_COLORS = {
    0: "#90A4AE",  # OFF: Neutral Slate Gray
    1: "#1E88E5",  # TAG: Vibrant Cobalt Blue
    2: "#E53935",  # CG: Vivid Coral Crimson
}

ACTION_NAMES = {0: "OFF", 1: "TAG", 2: "CG"}


def build_network_graph_figure(
    sample: Dict[str, Any],
    mode: str = "repaired",
    selected_slot: int = 0,
    raw_predictions: Optional[np.ndarray] = None,
    repaired_schedule: Optional[np.ndarray] = None,
    actual_schedule: Optional[np.ndarray] = None,
) -> go.Figure:
    """
    Constructs an interactive Plotly graph of the IoT network topology.
    Nodes and edges support zoom, pan, hover tooltips, and mode-based state coloring.
    """
    num_nodes = sample["num_nodes"]
    positions = sample["positions"].numpy() if isinstance(sample["positions"], torch.Tensor) else sample["positions"]
    edge_index = sample["edge_index"].numpy() if isinstance(sample["edge_index"], torch.Tensor) else sample["edge_index"]
    edge_weight = sample["edge_weight"].numpy() if isinstance(sample["edge_weight"], torch.Tensor) else sample["edge_weight"]
    tags = sample["tags"]
    gid = sample.get("graph_id", "Graph")

    # Map nodes to hosted tag ids
    node_to_tags: Dict[int, List[int]] = {n: [] for n in range(num_nodes)}
    for t in tags:
        node_to_tags[t["host"]].append(t["id"])

    # Node positions
    pos_x = positions[:, 0]
    pos_y = positions[:, 1]

    # Normalize positions for neat plotting if needed
    if np.ptp(pos_x) > 0:
        pos_x = (pos_x - pos_x.min()) / np.ptp(pos_x) * 2 - 1
    if np.ptp(pos_y) > 0:
        pos_y = (pos_y - pos_y.min()) / np.ptp(pos_y) * 2 - 1

    fig = go.Figure()

    # Determine node states at selected_slot based on mode
    node_actions = [0] * num_nodes
    if mode == "raw_gnn" and raw_predictions is not None:
        slot_idx = min(selected_slot, raw_predictions.shape[0] - 1)
        node_actions = [int(raw_predictions[slot_idx, n]) for n in range(num_nodes)]
    elif mode == "repaired" and repaired_schedule is not None:
        slot_idx = min(selected_slot, repaired_schedule.shape[0] - 1)
        node_actions = [int(repaired_schedule[slot_idx, n]) for n in range(num_nodes)]
    elif mode == "ground_truth" and actual_schedule is not None:
        slot_idx = min(selected_slot, actual_schedule.shape[0] - 1)
        node_actions = [int(actual_schedule[slot_idx, n]) for n in range(num_nodes)]

    # 1. Edge traces
    edge_x, edge_y = [], []
    active_carrier_edge_x, active_carrier_edge_y = [], []

    # Identify which edges have active CG -> TAG support at selected_slot
    interrogators = [n for n in range(num_nodes) if node_actions[n] == 1]
    cgs = [n for n in range(num_nodes) if node_actions[n] == 2]

    num_edges = edge_index.shape[1] if edge_index is not None and edge_index.ndim == 2 else 0
    drawn_edges = set()

    for i in range(num_edges):
        u, v = int(edge_index[0, i]), int(edge_index[1, i])
        pair = (min(u, v), max(u, v))
        if pair in drawn_edges:
            continue
        drawn_edges.add(pair)

        is_carrier_link = (u in interrogators and v in cgs) or (v in interrogators and u in cgs)

        if is_carrier_link:
            active_carrier_edge_x.extend([pos_x[u], pos_x[v], None])
            active_carrier_edge_y.extend([pos_y[u], pos_y[v], None])
        else:
            edge_x.extend([pos_x[u], pos_x[v], None])
            edge_y.extend([pos_y[u], pos_y[v], None])

    # Standard edges trace
    if edge_x:
        fig.add_trace(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line=dict(width=1.5, color="#B0BEC5"),
                hoverinfo="none",
                name="Wireless Link",
                showlegend=True,
            )
        )

    # Active carrier edges trace (bold highlighted)
    if active_carrier_edge_x:
        fig.add_trace(
            go.Scatter(
                x=active_carrier_edge_x,
                y=active_carrier_edge_y,
                mode="lines",
                line=dict(width=3.5, color="#E53935", dash="solid"),
                hoverinfo="none",
                name="Active Carrier Transmission",
                showlegend=True,
            )
        )

    # 2. Node traces grouped by category/state for clear legend
    hover_texts = []
    colors = []
    marker_sizes = []
    marker_symbols = []

    for n in range(num_nodes):
        hosted = node_to_tags[n]
        has_tags = len(hosted) > 0
        tag_str = ", ".join([f"T{t}" for t in hosted]) if has_tags else "None"
        deg = int((edge_index[0] == n).sum()) if edge_index.shape[1] > 0 else 0

        act_code = node_actions[n]
        act_name = ACTION_NAMES.get(act_code, "OFF")

        # Color selection
        if mode == "topology":
            color = "#FB8C00" if has_tags else "#546E7A"
        else:
            color = ACTION_COLORS.get(act_code, "#90A4AE")

        colors.append(color)
        marker_sizes.append(26 if has_tags else 20)
        marker_symbols.append("square" if has_tags else "circle")

        tooltip = (
            f"<b>Node A{n}</b><br>"
            f"Role: <b>{act_name}</b><br>"
            f"Hosted Tags ({len(hosted)}): {tag_str}<br>"
            f"Degree: {deg}<br>"
            f"Pos: ({pos_x[n]:.2f}, {pos_y[n]:.2f})"
        )
        hover_texts.append(tooltip)

    # Add Nodes
    fig.add_trace(
        go.Scatter(
            x=pos_x,
            y=pos_y,
            mode="markers+text",
            text=[f"A{n}" for n in range(num_nodes)],
            textposition="top center",
            textfont=dict(size=12, color="#263238", family="Arial Black"),
            marker=dict(
                size=marker_sizes,
                color=colors,
                line=dict(width=2, color="#212121"),
                symbol=marker_symbols,
                opacity=0.95,
            ),
            hovertext=hover_texts,
            hoverinfo="text",
            name="IoT Nodes",
            showlegend=False,
        )
    )

    # Mode title suffix
    mode_titles = {
        "topology": "Original Network Topology",
        "raw_gnn": f"Raw GNN Predictions (Slot {selected_slot})",
        "repaired": f"Final Validated Schedule (Slot {selected_slot})",
        "ground_truth": f"OR-Tools Ground Truth (Slot {selected_slot})",
    }
    title_text = f"<b>{gid}</b>: {mode_titles.get(mode, 'Network Graph')}"

    fig.update_layout(
        title=dict(text=title_text, font=dict(size=16, color="#1A237E")),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11),
        ),
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="#FAFAFA",
        paper_bgcolor="#FFFFFF",
        height=520,
    )

    return fig


def build_timeline_figure(
    schedule_matrix: np.ndarray,
    num_nodes: int,
    tags: List[Dict[str, int]],
    title: str = "Interrogation Schedule Timeline",
) -> go.Figure:
    """
    Renders an interactive Gantt-style schedule matrix (Slots vs Active Nodes).
    Each cell is color-coded and labeled by scheduled action (OFF, TAG, CG).
    """
    if isinstance(schedule_matrix, torch.Tensor):
        schedule_matrix = schedule_matrix.detach().cpu().numpy()

    num_slots, _ = schedule_matrix.shape

    # Map nodes to tags
    node_to_tags: Dict[int, List[int]] = {n: [] for n in range(num_nodes)}
    for t in tags:
        node_to_tags[t["host"]].append(t["id"])

    # Cell texts and hover texts
    cell_texts = []
    hover_texts = []
    z_values = []

    served_so_far = {n: 0 for n in range(num_nodes)}

    for n in range(num_nodes):
        row_text = []
        row_hover = []
        row_z = []
        for s in range(num_slots):
            act = int(schedule_matrix[s, n])
            act_name = ACTION_NAMES.get(act, "OFF")
            tag_label = ""
            if act == 1 and served_so_far[n] < len(node_to_tags[n]):
                tag_label = f" (T{node_to_tags[n][served_so_far[n]]})"
                served_so_far[n] += 1

            cell_str = f"{act_name}{tag_label}"
            row_text.append(cell_str)
            row_z.append(act)

            hover = (
                f"<b>Node A{n}</b> | <b>Slot {s}</b><br>"
                f"Action: <b>{act_name}</b><br>"
                f"Hosted Tags: {len(node_to_tags[n])}"
            )
            row_hover.append(hover)

        cell_texts.append(row_text)
        hover_texts.append(row_hover)
        z_values.append(row_z)

    # Custom colorscale: 0=OFF (light gray), 1=TAG (blue), 2=CG (red)
    colorscale = [
        [0.0, "#ECEFF1"],
        [0.33, "#ECEFF1"],
        [0.34, "#42A5F5"],
        [0.66, "#42A5F5"],
        [0.67, "#EF5350"],
        [1.0, "#EF5350"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_values,
            x=[f"Slot {s}" for s in range(num_slots)],
            y=[f"Node A{n}" for n in range(num_nodes)],
            text=cell_texts,
            texttemplate="%{text}",
            textfont=dict(size=11, color="#1A237E", family="Arial Black"),
            hovertext=hover_texts,
            hoverinfo="text",
            colorscale=colorscale,
            zmin=0,
            zmax=2,
            showscale=False,
        )
    )

    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(size=15, color="#1A237E")),
        xaxis=dict(title="Interrogation Time Slot", side="top"),
        yaxis=dict(title="IoT Active Nodes", autorange="reversed"),
        margin=dict(l=50, r=20, t=60, b=30),
        height=max(280, num_nodes * 26 + 80),
        plot_bgcolor="#FFFFFF",
    )

    return fig


def build_confusion_matrix_figure(cm: np.ndarray, class_names: List[str] = None) -> go.Figure:
    """Renders Plotly confusion matrix heatmap."""
    if class_names is None:
        class_names = ["OFF", "TAG", "CG"]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[f"Pred {c}" for c in class_names],
            y=[f"True {c}" for c in class_names],
            text=cm,
            texttemplate="<b>%{text}</b>",
            textfont=dict(size=14, color="#FFFFFF"),
            colorscale="Blues",
            showscale=True,
        )
    )

    fig.update_layout(
        title=dict(text="<b>Confusion Matrix</b>", font=dict(size=14, color="#1A237E")),
        xaxis=dict(title="Predicted Class"),
        yaxis=dict(title="Ground Truth Class", autorange="reversed"),
        margin=dict(l=50, r=20, t=40, b=40),
        height=320,
    )
    return fig


def build_loss_curves_figure(history: Dict[str, Any]) -> go.Figure:
    """Renders training and validation loss and accuracy curves."""
    epochs = [e["epoch"] for e in history.get("epochs", [])]
    train_loss = [e["train_loss"] for e in history.get("epochs", [])]
    val_loss = [e["val_loss"] for e in history.get("epochs", [])]
    train_acc = [e.get("train_acc", 0.0) for e in history.get("epochs", [])]
    val_acc = [e.get("val_acc", 0.0) for e in history.get("epochs", [])]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=train_loss, mode="lines", name="Train Loss", line=dict(color="#1976D2", width=2)))
    fig.add_trace(go.Scatter(x=epochs, y=val_loss, mode="lines+markers", name="Val Loss", line=dict(color="#D32F2F", width=2)))
    fig.add_trace(go.Scatter(x=epochs, y=train_acc, mode="lines", name="Train Acc", line=dict(color="#388E3C", width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=epochs, y=val_acc, mode="lines+markers", name="Val Acc", line=dict(color="#F57C00", width=2)))

    fig.update_layout(
        title=dict(text="<b>GNN Training & Validation Learning Curves</b>", font=dict(size=14, color="#1A237E")),
        xaxis=dict(title="Epoch"),
        yaxis=dict(title="Metric Value"),
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", y=1.05, x=0.5, xanchor="center"),
        height=320,
    )
    return fig

