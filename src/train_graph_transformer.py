"""
train_graph_transformer.py

Complete training and comparative evaluation pipeline for Graph Transformer IoT Scheduling.
Operates on the expanded 2,500-graph dataset, decomposes graphs into slot-level instances,
applies inverse-frequency class weights, uses AdamW with Cosine Annealing, validates with early stopping,
saves checkpoints and training history, and rigorously compares against Baseline GCN and Improved GCN
on the exact same 375 held-out test graphs.
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

# Setup paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluation import (
    compare_and_export_metrics,
    compare_and_export_three_models,
    evaluate_dataset_split,
)
from gnn_model import BaselineGCN, ImprovedGCN
from graph_transformer_model import GraphTransformer
from inference import load_gnn_model


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_slot_data_list(dataset: List[Dict[str, Any]], graph_indices: List[int]) -> List[Data]:
    """
    Decomposes selected graph instances into PyG Data objects for mini-batching.
    Each Data object contains:
    - x: [num_nodes, 5] (degree, hosted_tags, x, y, slot_fraction)
    - edge_index: [2, num_edges]
    - edge_weight: [num_edges]
    - y: [num_nodes]
    """
    data_list = []
    for gi in graph_indices:
        sample = dataset[gi]
        num_nodes = sample["num_nodes"]
        num_slots = sample["num_slots"]
        base_x = sample["node_features"]  # [num_nodes, 4]
        schedule = sample["schedule"]  # [num_slots, num_nodes]
        edge_index = sample["edge_index"]
        edge_weight = sample.get("edge_weight", None)
        graph_id = sample["graph_id"]

        for s in range(num_slots):
            slot_fraction = float(s) / max(1.0, float(num_slots - 1))
            fraction_col = torch.full((num_nodes, 1), slot_fraction, dtype=torch.float32)
            x_with_slot = torch.cat([base_x, fraction_col], dim=-1)  # [num_nodes, 5]
            y = schedule[s]  # [num_nodes]

            d = Data(
                x=x_with_slot,
                edge_index=edge_index,
                edge_weight=edge_weight,
                y=y,
                graph_id=graph_id,
                slot=s,
                num_nodes=num_nodes,
            )
            data_list.append(d)

    return data_list


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Evaluates loss, accuracy, and macro-F1 over a PyG DataLoader."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.edge_weight)
            loss = criterion(logits, batch.y)
            total_loss += loss.item() * batch.num_graphs

            preds = logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(batch.y.cpu().tolist())

    total_graphs = len(loader.dataset)
    avg_loss = total_loss / max(1, total_graphs)
    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


def train_graph_transformer_model(
    dataset_path: Path,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 0.001,
    hidden_dim: int = 128,
    num_layers: int = 4,
    heads: int = 4,
    patience: int = 10,
    seed: int = 42,
    device: str = "cpu",
) -> Tuple[GraphTransformer, Dict[str, Any], torch.Tensor, torch.Tensor, List[int]]:
    """
    Trains GraphTransformer on the training split with validation early stopping.
    """
    set_seed(seed)
    dev = torch.device(device)
    print("=" * 65)
    print("TRAINING GRAPH TRANSFORMER (TRANSFORMER-GNN)")
    print("=" * 65)
    print(f"Architecture: {num_layers} layers | {heads} heads | {hidden_dim} hidden dim")

    dataset = torch.load(dataset_path, weights_only=False)
    num_graphs = len(dataset)

    # Graph-level split: 70% train (1,750), 15% val (375), 15% test (375)
    random.seed(seed)
    indices = list(range(num_graphs))
    random.shuffle(indices)

    n_train = int(num_graphs * 0.70)
    n_val = int(num_graphs * 0.15)
    train_indices = indices[:n_train]
    val_indices = indices[n_train : n_train + n_val]
    test_indices = indices[n_train + n_val :]

    print(f"Dataset: {dataset_path.name} ({num_graphs} graphs)")
    print(f"Splits: Train={len(train_indices)}, Val={len(val_indices)}, Test={len(test_indices)}")

    train_data = build_slot_data_list(dataset, train_indices)
    val_data = build_slot_data_list(dataset, val_indices)
    test_data = build_slot_data_list(dataset, test_indices)

    print(f"Slot Examples: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")

    # Normalization strictly from training set
    all_train_x = torch.cat([d.x for d in train_data], dim=0)
    norm_mean = all_train_x.mean(dim=0)
    norm_std = all_train_x.std(dim=0)
    norm_std[norm_std < 1e-6] = 1.0

    for d in train_data + val_data + test_data:
        d.x = (d.x - norm_mean) / norm_std

    # Inverse-frequency class weights
    all_train_y = torch.cat([d.y for d in train_data])
    class_counts = torch.bincount(all_train_y, minlength=3).float()
    total_nodes = float(len(all_train_y))
    class_weights = total_nodes / (3.0 * class_counts)
    class_weights = class_weights.to(dev)
    print(f"Class Weights (OFF/TAG/CG): {[round(w.item(), 3) for w in class_weights]}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

    model = GraphTransformer(
        in_channels=5,
        hidden_channels=hidden_dim,
        num_layers=num_layers,
        heads=heads,
        num_classes=3,
        dropout=0.15,
    ).to(dev)

    print(f"Trainable Parameters: {model.count_parameters():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_f1 = 0.0
    best_state_dict = None
    best_epoch = 0
    patience_counter = 0

    history = {
        "model_type": "GraphTransformer",
        "num_layers": num_layers,
        "heads": heads,
        "hidden_dim": hidden_dim,
        "parameters": model.count_parameters(),
        "epochs": [],
        "best_epoch": 0,
        "best_val_macro_f1": 0.0,
        "best_val_accuracy": 0.0,
    }

    start_train_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0

        for batch in train_loader:
            batch = batch.to(dev)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.edge_weight)
            loss = criterion(logits, batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_train_loss += loss.item() * batch.num_graphs

        scheduler.step()
        avg_train_loss = total_train_loss / max(1, len(train_data))

        val_loss, val_acc, val_f1 = evaluate_loader(model, val_loader, criterion, dev)

        history["epochs"].append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "lr": round(optimizer.param_groups[0]["lr"], 6),
        })

        if epoch % 5 == 0 or val_f1 > best_val_f1 or epoch == 1:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | Val F1: {val_f1:.4f}"
            )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            history["best_val_accuracy"] = round(val_acc, 4)
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch} (Best Val F1: {best_val_f1:.4f} at epoch {best_epoch})")
                break

    train_duration = time.time() - start_train_time
    history["train_duration_s"] = round(train_duration, 2)
    history["best_epoch"] = best_epoch
    history["best_val_macro_f1"] = round(best_val_f1, 4)

    print(f"Training completed in {train_duration:.1f}s. Best Epoch: {best_epoch} (Val F1: {best_val_f1:.4f})")

    model.load_state_dict(best_state_dict)
    return model, history, norm_mean, norm_std, test_indices


def main():
    parser = argparse.ArgumentParser(description="Train and Evaluate Graph Transformer IoT Scheduler")
    parser.add_argument("--dataset", type=str, default="data/expanded_dataset.pt", help="Dataset path")
    parser.add_argument("--epochs", type=int, default=30, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden channels")
    parser.add_argument("--layers", type=int, default=4, help="Number of Transformer layers")
    parser.add_argument("--heads", type=int, default=4, help="Attention heads")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate checkpoints")
    args = parser.parse_args()

    dataset_path = PROJECT_ROOT / args.dataset
    if not dataset_path.exists():
        dataset_path = PROJECT_ROOT / "expanded_dataset.pt"
    if not dataset_path.exists():
        dataset_path = PROJECT_ROOT / "core" / "generate_greedy" / "large_dataset.pt"

    dataset = torch.load(dataset_path, weights_only=False)

    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_only:
        ckpt_path = outputs_dir / "best_graph_transformer.pt"
        if not ckpt_path.exists():
            ckpt_path = PROJECT_ROOT / "best_graph_transformer.pt"
        transformer_model, norm_mean, norm_std = load_gnn_model(ckpt_path, model_type="graph_transformer")

        # Reproduce identical test split
        num_graphs = len(dataset)
        random.seed(42)
        indices = list(range(num_graphs))
        random.shuffle(indices)
        n_train = int(num_graphs * 0.70)
        n_val = int(num_graphs * 0.15)
        test_indices = indices[n_train + n_val :]
        print(f"Loaded existing Graph Transformer checkpoint for evaluation ({len(test_indices)} test graphs).")
    else:
        transformer_model, history, norm_mean, norm_std, test_indices = train_graph_transformer_model(
            dataset_path=dataset_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            num_layers=args.layers,
            heads=args.heads,
            patience=args.patience,
        )

        # Save checkpoint
        checkpoint_dict = {
            "model_type": "graph_transformer",
            "model_state_dict": transformer_model.state_dict(),
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "in_channels": 5,
            "hidden_channels": args.hidden_dim,
            "num_layers": args.layers,
            "heads": args.heads,
            "num_classes": 3,
            "history": history,
            "test_indices": test_indices,
        }

        torch.save(checkpoint_dict, outputs_dir / "best_graph_transformer.pt")
        torch.save(checkpoint_dict, PROJECT_ROOT / "best_graph_transformer.pt")
        print(f"Saved Graph Transformer checkpoint to: {outputs_dir / 'best_graph_transformer.pt'}")

        # Save history
        with open(outputs_dir / "graph_transformer_training_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        with open(PROJECT_ROOT / "graph_transformer_training_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    # Load Baseline GCN and Improved GCN for side-by-side comparison
    baseline_path = PROJECT_ROOT / "core" / "generate_greedy" / "best_large_gcn_model.pt"
    improved_path = outputs_dir / "best_improved_gcn_model.pt"
    if not improved_path.exists():
        improved_path = PROJECT_ROOT / "best_improved_gcn_model.pt"

    baseline_model, base_norm_mean, base_norm_std = load_gnn_model(baseline_path, model_type="baseline")
    improved_model, imp_norm_mean, imp_norm_std = load_gnn_model(improved_path, model_type="improved")

    print("\n" + "=" * 65)
    print("3-MODEL FAIR BENCHMARK EVALUATION ON HELD-OUT TEST GRAPHS")
    print("=" * 65)

    print("1/3 Evaluating Baseline GCN (2-layer GCNConv)...")
    base_metrics = evaluate_dataset_split(
        model=baseline_model,
        dataset=dataset,
        eval_indices=test_indices,
        norm_mean=base_norm_mean if base_norm_mean is not None else norm_mean,
        norm_std=base_norm_std if base_norm_std is not None else norm_std,
        model_name="Baseline GCN (2-Layer GCNConv)",
    )

    print("2/3 Evaluating Improved GCN (3-layer ResGCN + LayerNorm)...")
    imp_metrics = evaluate_dataset_split(
        model=improved_model,
        dataset=dataset,
        eval_indices=test_indices,
        norm_mean=imp_norm_mean if imp_norm_mean is not None else norm_mean,
        norm_std=imp_norm_std if imp_norm_std is not None else norm_std,
        model_name="Improved GCN (3-Layer ResGCN + LayerNorm)",
    )

    print("3/3 Evaluating Graph Transformer (4-layer Multi-Head Graph Transformer)...")
    trans_metrics = evaluate_dataset_split(
        model=transformer_model,
        dataset=dataset,
        eval_indices=test_indices,
        norm_mean=norm_mean,
        norm_std=norm_std,
        model_name="Graph Transformer (4-Layer 4-Head Transformer-GNN)",
    )

    # Export 3-model benchmark comparison
    comp_df = compare_and_export_three_models(
        baseline_metrics=base_metrics,
        improved_metrics=imp_metrics,
        transformer_metrics=trans_metrics,
        output_dir=outputs_dir,
    )
    compare_and_export_three_models(
        baseline_metrics=base_metrics,
        improved_metrics=imp_metrics,
        transformer_metrics=trans_metrics,
        output_dir=PROJECT_ROOT,
    )

    print("\n" + "=" * 65)
    print("THREE-MODEL BENCHMARK COMPARISON TABLE")
    print("=" * 65)
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()

