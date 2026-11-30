"""
inference.py

Unified inference pipeline for GNN-Based IoT Scheduling.
Performs slot-by-slot forward pass, measures latency, connects raw neural predictions
to the scheduler adapter and constraint validator, and returns formatted metrics.
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from gnn_model import BaselineGCN, ImprovedGCN
from graph_transformer_model import GraphTransformer
from scheduler_adapter import SchedulerAdapter
from validation import ScheduleValidator


CLASS_NAMES = ["OFF", "TAG", "CG"]


def load_gnn_model(
    checkpoint_path: Union[str, Path],
    model_type: str = "improved",
    device: str = "cpu",
) -> Tuple[torch.nn.Module, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Loads trained GNN model weights and normalization statistics from checkpoint.
    Supports both 'baseline' (BaselineGCN) and 'improved' (ImprovedGCN).
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {checkpoint_path}")

    device = torch.device(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Detect model type if not explicitly set
    if isinstance(state, dict) and "model_type" in state:
        model_type = state["model_type"]

    if model_type in ["transformer", "graph_transformer"]:
        hidden_channels = state.get("hidden_channels", 128) if isinstance(state, dict) else 128
        num_layers = state.get("num_layers", 4) if isinstance(state, dict) else 4
        heads = state.get("heads", 4) if isinstance(state, dict) else 4
        model = GraphTransformer(
            in_channels=5,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            heads=heads,
            num_classes=3,
        )
    elif model_type == "improved":
        model = ImprovedGCN(in_channels=5, hidden_channels=128, num_classes=3)
    else:
        model = BaselineGCN(in_channels=5, hidden_channels=64, num_classes=3)

    if isinstance(state, dict):
        if "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
            norm_mean = state.get("norm_mean", None)
            norm_std = state.get("norm_std", None)
        elif "state_dict" in state:
            model.load_state_dict(state["state_dict"])
            norm_mean = state.get("norm_mean", None)
            norm_std = state.get("norm_std", None)
        else:
            # Plain state_dict
            model.load_state_dict(state)
            norm_mean = None
            norm_std = None
    else:
        model = state
        norm_mean = None
        norm_std = None

    model.to(device)
    model.eval()
    return model, norm_mean, norm_std


def run_gnn_inference(
    model: torch.nn.Module,
    sample: Dict[str, Any],
    norm_mean: Optional[torch.Tensor] = None,
    norm_std: Optional[torch.Tensor] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Executes end-to-end inference on a graph sample.
    Returns raw predictions, repaired schedule, ground truth, validation reports,
    and performance metrics.
    """
    device = torch.device(device)
    model.eval()

    num_nodes = sample["num_nodes"]
    num_slots = sample["num_slots"]
    base_x = sample["node_features"].to(device)  # [num_nodes, 4]
    edge_index = sample["edge_index"].to(device)
    edge_weight = sample["edge_weight"].to(device) if sample["edge_weight"] is not None else None
    actual_schedule = sample["schedule"].numpy() if isinstance(sample["schedule"], torch.Tensor) else sample["schedule"]
    tags = sample["tags"]
    cg_threshold = sample.get("cg_threshold", 0.0)

    # Compute fallback normalization if not provided
    if norm_mean is None or norm_std is None:
        norm_mean = torch.tensor([2.0, 1.0, 0.5, 0.5, 0.5], device=device)
        norm_std = torch.tensor([1.5, 1.2, 0.3, 0.3, 0.3], device=device)
    else:
        norm_mean = norm_mean.to(device)
        norm_std = norm_std.to(device)

    raw_preds_list = []
    logits_list = []

    start_time = time.perf_counter()

    with torch.no_grad():
        for s in range(num_slots):
            slot_fraction = float(s) / max(1.0, float(num_slots - 1))
            fraction_col = torch.full((num_nodes, 1), slot_fraction, dtype=torch.float32, device=device)
            x_with_slot = torch.cat([base_x, fraction_col], dim=-1)  # [num_nodes, 5]
            x_norm = (x_with_slot - norm_mean) / norm_std

            logits = model(x_norm, edge_index, edge_weight=edge_weight)
            preds = logits.argmax(dim=-1).cpu().numpy()

            raw_preds_list.append(preds)
            logits_list.append(logits.cpu().numpy())

    inference_time_ms = (time.perf_counter() - start_time) * 1000.0

    raw_matrix = np.array(raw_preds_list)  # [num_slots, num_nodes]

    # Apply scheduler adapter
    repair_result = SchedulerAdapter.repair_gnn_schedule(
        raw_predictions=raw_matrix,
        num_nodes=num_nodes,
        tags=tags,
        edge_index=sample["edge_index"].numpy() if isinstance(sample["edge_index"], torch.Tensor) else sample["edge_index"],
        edge_weight=sample["edge_weight"].numpy() if isinstance(sample["edge_weight"], torch.Tensor) else sample["edge_weight"],
        cg_threshold=cg_threshold,
    )
    repaired_matrix = repair_result["repaired_schedule"]

    # Validate both raw and repaired schedules
    raw_validation = ScheduleValidator.validate_schedule_matrix(
        schedule_matrix=raw_matrix,
        num_nodes=num_nodes,
        tags=tags,
        edge_index=sample["edge_index"].numpy() if isinstance(sample["edge_index"], torch.Tensor) else sample["edge_index"],
        edge_weight=sample["edge_weight"].numpy() if isinstance(sample["edge_weight"], torch.Tensor) else sample["edge_weight"],
        cg_threshold=cg_threshold,
    )

    repaired_validation = ScheduleValidator.validate_schedule_matrix(
        schedule_matrix=repaired_matrix,
        num_nodes=num_nodes,
        tags=tags,
        edge_index=sample["edge_index"].numpy() if isinstance(sample["edge_index"], torch.Tensor) else sample["edge_index"],
        edge_weight=sample["edge_weight"].numpy() if isinstance(sample["edge_weight"], torch.Tensor) else sample["edge_weight"],
        cg_threshold=cg_threshold,
    )

    # Classification metrics on raw predictions vs actual ground truth
    flat_actual = actual_schedule.flatten()
    flat_raw = raw_matrix.flatten()
    acc = accuracy_score(flat_actual, flat_raw)
    macro_f1 = f1_score(flat_actual, flat_raw, average="macro", zero_division=0)

    # Action counts breakdown
    actual_counts = {
        "OFF": int((actual_schedule == 0).sum()),
        "TAG": int((actual_schedule == 1).sum()),
        "CG": int((actual_schedule == 2).sum()),
    }
    raw_counts = {
        "OFF": int((raw_matrix == 0).sum()),
        "TAG": int((raw_matrix == 1).sum()),
        "CG": int((raw_matrix == 2).sum()),
    }
    repaired_counts = {
        "OFF": int((repaired_matrix == 0).sum()),
        "TAG": int((repaired_matrix == 1).sum()),
        "CG": int((repaired_matrix == 2).sum()),
    }

    return {
        "graph_id": sample["graph_id"],
        "num_nodes": num_nodes,
        "num_tags": len(tags),
        "actual_slots": num_slots,
        "raw_slots": raw_matrix.shape[0],
        "repaired_slots": repaired_matrix.shape[0],
        "inference_latency_ms": round(inference_time_ms, 3),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "actual_schedule": actual_schedule,
        "raw_predictions": raw_matrix,
        "repaired_schedule": repaired_matrix,
        "actual_counts": actual_counts,
        "raw_counts": raw_counts,
        "repaired_counts": repaired_counts,
        "raw_validation": raw_validation,
        "repaired_validation": repaired_validation,
        "repair_metrics": {
            "repairs_count": repair_result["repairs_count"],
            "repairs_log": repair_result["repairs_log"][:20],  # Concise preview
        },
    }

