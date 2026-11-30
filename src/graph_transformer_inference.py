"""
graph_transformer_inference.py

Unified inference pipeline for Graph Transformer IoT Scheduling.
Loads trained Graph Transformer checkpoints, runs slot-by-slot inference,
measures execution latency, interfaces with SchedulerAdapter and ScheduleValidator,
and returns structured predictions, metrics, and constraint validation reports.
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

# Ensure local imports work
import sys
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from graph_transformer_model import GraphTransformer
from scheduler_adapter import SchedulerAdapter
from validation import ScheduleValidator


CLASS_NAMES = ["OFF", "TAG", "CG"]


def load_graph_transformer(
    checkpoint_path: Union[str, Path],
    device: str = "cpu",
) -> Tuple[GraphTransformer, Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """
    Loads trained Graph Transformer checkpoint, returning:
    (model, norm_mean, norm_std, metadata)
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Graph Transformer checkpoint not found at: {checkpoint_path}")

    device = torch.device(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Extract architecture configuration
    hidden_channels = state.get("hidden_channels", 128) if isinstance(state, dict) else 128
    num_layers = state.get("num_layers", 4) if isinstance(state, dict) else 4
    heads = state.get("heads", 4) if isinstance(state, dict) else 4
    in_channels = state.get("in_channels", 5) if isinstance(state, dict) else 5
    num_classes = state.get("num_classes", 3) if isinstance(state, dict) else 3

    model = GraphTransformer(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        heads=heads,
        num_classes=num_classes,
    )

    norm_mean = None
    norm_std = None
    metadata = {}

    if isinstance(state, dict):
        if "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
            norm_mean = state.get("norm_mean", None)
            norm_std = state.get("norm_std", None)
            metadata = {k: v for k, v in state.items() if k not in ["model_state_dict"]}
        elif "state_dict" in state:
            model.load_state_dict(state["state_dict"])
            norm_mean = state.get("norm_mean", None)
            norm_std = state.get("norm_std", None)
            metadata = {k: v for k, v in state.items() if k not in ["state_dict"]}
        else:
            model.load_state_dict(state)
    else:
        model = state

    model.to(device)
    model.eval()
    return model, norm_mean, norm_std, metadata


def run_graph_transformer_inference(
    model: torch.nn.Module,
    sample: Dict[str, Any],
    norm_mean: Optional[torch.Tensor] = None,
    norm_std: Optional[torch.Tensor] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Executes end-to-end Graph Transformer inference on a single graph sample.
    Returns:
    - raw_predictions: [num_slots, num_nodes]
    - probabilities: [num_slots, num_nodes, 3]
    - repaired_schedule: [num_repaired_slots, num_nodes]
    - actual_schedule: [num_slots, num_nodes]
    - raw_validation: ScheduleValidator audit dict
    - repaired_validation: ScheduleValidator audit dict
    - inference_latency_ms: Execution time in milliseconds
    - classification_metrics: Slot-level accuracy and F1-scores
    """
    device = torch.device(device)
    model.eval()

    num_nodes = sample["num_nodes"]
    num_slots = sample["num_slots"]
    base_x = sample["node_features"]  # [num_nodes, 4]
    edge_index = sample["edge_index"].to(device)
    edge_weight = sample.get("edge_weight", None)
    if edge_weight is not None:
        edge_weight = edge_weight.to(device)
    actual_schedule = sample["schedule"].cpu().numpy()  # [num_slots, num_nodes]

    raw_preds = []
    raw_probs = []

    start_time = time.perf_counter()

    with torch.no_grad():
        for s in range(num_slots):
            # Compute slot fraction feature [0, 1]
            slot_fraction = float(s) / max(1.0, float(num_slots - 1))
            fraction_col = torch.full((num_nodes, 1), slot_fraction, dtype=torch.float32)
            x = torch.cat([base_x, fraction_col], dim=-1).to(device)  # [num_nodes, 5]

            # Apply normalization
            if norm_mean is not None and norm_std is not None:
                x = (x - norm_mean.to(device)) / norm_std.to(device)

            logits = model(x, edge_index, edge_weight)
            probs = F.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

            raw_preds.append(preds.cpu().numpy())
            raw_probs.append(probs.cpu().numpy())

    inference_latency_ms = (time.perf_counter() - start_time) * 1000.0

    raw_predictions = np.array(raw_preds, dtype=np.int64)  # [num_slots, num_nodes]
    probabilities = np.array(raw_probs, dtype=np.float32)

    edge_index_np = (
        sample["edge_index"].cpu().numpy()
        if isinstance(sample["edge_index"], torch.Tensor)
        else sample["edge_index"]
    )
    edge_weight_np = (
        sample["edge_weight"].cpu().numpy()
        if sample.get("edge_weight") is not None and isinstance(sample["edge_weight"], torch.Tensor)
        else sample.get("edge_weight", None)
    )
    tags = sample.get("tags", [])
    cg_threshold = sample.get("carrier_threshold", sample.get("cg_threshold", 1))

    # 1. Validate raw GNN schedule
    raw_val_report = ScheduleValidator.validate_schedule_matrix(
        schedule_matrix=raw_predictions,
        num_nodes=num_nodes,
        tags=tags,
        edge_index=edge_index_np,
        edge_weight=edge_weight_np,
        cg_threshold=cg_threshold,
    )

    # 2. Repair through SchedulerAdapter
    adapter_result = SchedulerAdapter.repair_gnn_schedule(
        raw_predictions=raw_predictions,
        num_nodes=num_nodes,
        tags=tags,
        edge_index=edge_index_np,
        edge_weight=edge_weight_np,
        cg_threshold=cg_threshold,
    )
    repaired_schedule = adapter_result["repaired_schedule"]

    # 3. Validate repaired schedule
    repaired_val_report = ScheduleValidator.validate_schedule_matrix(
        schedule_matrix=repaired_schedule,
        num_nodes=num_nodes,
        tags=tags,
        edge_index=edge_index_np,
        edge_weight=edge_weight_np,
        cg_threshold=cg_threshold,
    )

    # 4. Compute slot-level classification metrics
    flat_actual = actual_schedule.flatten()
    flat_raw = raw_predictions.flatten()

    acc = float(accuracy_score(flat_actual, flat_raw))
    macro_f1 = float(f1_score(flat_actual, flat_raw, average="macro", zero_division=0))
    per_class_f1 = f1_score(flat_actual, flat_raw, average=None, labels=[0, 1, 2], zero_division=0)

    return {
        "graph_id": sample["graph_id"],
        "num_nodes": num_nodes,
        "num_slots": num_slots,
        "raw_predictions": raw_predictions,
        "probabilities": probabilities,
        "repaired_schedule": repaired_schedule,
        "actual_schedule": actual_schedule,
        "adapter_audit": adapter_result,
        "raw_validation": raw_val_report,
        "repaired_validation": repaired_val_report,
        "inference_latency_ms": round(inference_latency_ms, 2),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "f1_off": round(float(per_class_f1[0]), 4),
        "f1_tag": round(float(per_class_f1[1]), 4),
        "f1_cg": round(float(per_class_f1[2]), 4),
    }
