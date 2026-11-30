"""
train_models.py

Training and benchmarking engine for Baseline and Improved GNN Schedulers.
- Uses expanded dataset (2,500 graphs) or large dataset (500 graphs).
- Graph-level 70/15/15 train/val/test split.
- Normalization statistics and balanced class weights computed strictly on training set.
- Trains Improved Residual GCN with LayerNorm, AdamW, Cosine Annealing, and Early Stopping.
- Evaluates both Baseline GCN and Improved GCN on the exact same held-out test split.
- Exports training history, test metrics, and comparison CSV.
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

# Ensure source and core imports work
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluation import compare_and_export_metrics, evaluate_dataset_split
from gnn_model import BaselineGCN, ImprovedGCN
from inference import load_gnn_model


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_slot_examples(dataset: List[Dict[str, Any]], graph_indices: List[int]) -> List[Dict[str, Any]]:
    """Decompose graphs into slot-level examples with 5-dim features."""
    examples = []
    for gi in graph_indices:
        sample = dataset[gi]
        num_nodes = sample["num_nodes"]
        num_slots = sample["num_slots"]
        base_x = sample["node_features"]  # [num_nodes, 4]
        schedule = sample["schedule"]  # [num_slots, num_nodes]
        edge_index = sample["edge_index"]
        edge_weight = sample["edge_weight"]
        graph_id = sample["graph_id"]

        for s in range(num_slots):
            slot_fraction = float(s) / max(1.0, float(num_slots - 1))
            fraction_col = torch.full((num_nodes, 1), slot_fraction, dtype=torch.float32)
            x_with_slot = torch.cat([base_x, fraction_col], dim=-1)  # [num_nodes, 5]
            y = schedule[s]  # [num_nodes]

            examples.append({
                "graph_id": graph_id,
                "graph_idx": gi,
                "slot": s,
                "num_nodes": num_nodes,
                "num_slots": num_slots,
                "x": x_with_slot,
                "edge_index": edge_index,
                "edge_weight": edge_weight,
                "y": y,
            })
    return examples


def evaluate_examples(model: nn.Module, examples: List[Dict[str, Any]], criterion: nn.Module) -> Tuple[float, float, float]:
    """Evaluates loss, accuracy, and macro-F1 on slot examples."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for ex in examples:
            logits = model(ex["x_norm"], ex["edge_index"], ex["edge_weight"])
            loss = criterion(logits, ex["y"])
            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            all_preds.extend(preds.tolist())
            all_targets.extend(ex["y"].tolist())

    avg_loss = total_loss / max(1, len(examples))
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    return avg_loss, acc, macro_f1


def train_improved_model(
    dataset_path: Path,
    epochs: int = 50,
    lr: float = 0.001,
    patience: int = 12,
    seed: int = 42,
) -> Tuple[nn.Module, Dict[str, Any], torch.Tensor, torch.Tensor, List[int]]:
    """Trains ImprovedGCN on training split and returns best model + history."""
    set_seed(seed)
    print("=" * 60)
    print("TRAINING IMPROVED RESIDUAL GCN")
    print("=" * 60)

    dataset = torch.load(dataset_path, weights_only=False)
    num_graphs = len(dataset)

    # Graph-level split: 70% train, 15% val, 15% test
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

    train_examples = build_slot_examples(dataset, train_indices)
    val_examples = build_slot_examples(dataset, val_indices)
    test_examples = build_slot_examples(dataset, test_indices)

    # Compute normalization STRICTLY on training set
    all_train_x = torch.cat([ex["x"] for ex in train_examples], dim=0)
    norm_mean = all_train_x.mean(dim=0)
    norm_std = all_train_x.std(dim=0)
    norm_std[norm_std < 1e-6] = 1.0

    for ex in train_examples + val_examples + test_examples:
        ex["x_norm"] = (ex["x"] - norm_mean) / norm_std

    # Compute balanced class weights strictly on training set
    train_targets = torch.cat([ex["y"] for ex in train_examples])
    class_counts = torch.bincount(train_targets, minlength=3).float()
    total_train_nodes = float(len(train_targets))
    class_weights = total_train_nodes / (3.0 * class_counts)
    print(f"Class Weights (OFF/TAG/CG): {[round(w.item(), 3) for w in class_weights]}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = ImprovedGCN(in_channels=5, hidden_channels=128, num_classes=3, dropout=0.15)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_f1 = 0.0
    best_state_dict = None
    best_epoch = 0
    patience_counter = 0

    history = {
        "model_type": "ImprovedGCN",
        "epochs": [],
        "best_epoch": 0,
        "best_val_macro_f1": 0.0,
    }

    start_train_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        random.shuffle(train_examples)

        for ex in train_examples:
            optimizer.zero_grad()
            logits = model(ex["x_norm"], ex["edge_index"], ex["edge_weight"])
            loss = criterion(logits, ex["y"])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_train_loss = total_loss / max(1, len(train_examples))

        # Validation evaluation
        val_loss, val_acc, val_f1 = evaluate_examples(model, val_examples, criterion)

        history["epochs"].append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "lr": round(optimizer.param_groups[0]["lr"], 6),
        })

        if epoch % 5 == 0 or val_f1 > best_val_f1 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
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

    # Load best weights
    model.load_state_dict(best_state_dict)
    return model, history, norm_mean, norm_std, test_indices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="data/expanded_dataset.pt", help="Dataset path")
    parser.add_argument("--epochs", type=int, default=45, help="Max training epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and run evaluation on saved checkpoints")
    args = parser.parse_args()

    dataset_path = PROJECT_ROOT / args.dataset
    if not dataset_path.exists():
        # Fallback to large_dataset.pt if expanded not yet built
        dataset_path = PROJECT_ROOT / "core" / "generate_greedy" / "large_dataset.pt"

    dataset = torch.load(dataset_path, weights_only=False)

    if args.eval_only:
        ckpt_path = PROJECT_ROOT / "outputs" / "best_improved_gcn_model.pt"
        if not ckpt_path.exists():
            ckpt_path = PROJECT_ROOT / "best_improved_gcn_model.pt"
        improved_model, norm_mean, norm_std = load_gnn_model(ckpt_path, model_type="improved")

        # Load test indices with same seed 42
        num_graphs = len(dataset)
        test_size = int(round(num_graphs * 0.15))
        val_size = int(round(num_graphs * 0.15))
        train_size = num_graphs - val_size - test_size
        rng = np.random.RandomState(42)
        indices = rng.permutation(num_graphs)
        test_indices = indices[train_size + val_size:].tolist()
        print(f"Evaluation mode: Loaded {len(test_indices)} test graphs for evaluation.")
    else:
        # Train Improved GCN
        improved_model, history, norm_mean, norm_std, test_indices = train_improved_model(
            dataset_path=dataset_path,
            epochs=args.epochs,
            lr=args.lr,
        )

        # Save Improved Model Checkpoint
        checkpoint_dict = {
            "model_type": "improved",
            "model_state_dict": improved_model.state_dict(),
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "history": history,
            "test_indices": test_indices,
        }

        out_ckpt_path = PROJECT_ROOT / "outputs" / "best_improved_gcn_model.pt"
        out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint_dict, out_ckpt_path)
        torch.save(checkpoint_dict, PROJECT_ROOT / "best_improved_gcn_model.pt")
        print(f"Saved Improved Model checkpoint to: {out_ckpt_path}")

        # Save training history JSON
        history_path = PROJECT_ROOT / "outputs" / "gnn_training_history.json"
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        with open(PROJECT_ROOT / "gnn_training_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    # Now load the baseline checkpoint for fair comparison
    baseline_path = PROJECT_ROOT / "core" / "generate_greedy" / "best_large_gcn_model.pt"
    if baseline_path.exists():
        baseline_model, base_norm_mean, base_norm_std = load_gnn_model(baseline_path, model_type="baseline")
        print("Loaded original Baseline GCN checkpoint for fair comparison.")
    else:
        baseline_model = BaselineGCN(in_channels=5, hidden_channels=64, num_classes=3)
        base_norm_mean, base_norm_std = norm_mean, norm_std
        print("Baseline checkpoint not found; evaluating initialized baseline.")

    # Evaluate BOTH on identical held-out test split
    print("\n" + "=" * 60)
    print("FAIR COMPARISON EVALUATION ON HELD-OUT TEST GRAPHS")
    print("=" * 60)

    print("Evaluating Baseline GCN...")
    baseline_metrics = evaluate_dataset_split(
        model=baseline_model,
        dataset=dataset,
        eval_indices=test_indices,
        norm_mean=base_norm_mean if base_norm_mean is not None else norm_mean,
        norm_std=base_norm_std if base_norm_std is not None else norm_std,
        model_name="Baseline GCN (2-layer GCNConv)",
    )

    print("Evaluating Improved GCN...")
    improved_metrics = evaluate_dataset_split(
        model=improved_model,
        dataset=dataset,
        eval_indices=test_indices,
        norm_mean=norm_mean,
        norm_std=norm_std,
        model_name="Improved GCN (3-layer ResGCN + LayerNorm)",
    )

    # Export comparison
    comp_df = compare_and_export_metrics(baseline_metrics, improved_metrics, output_dir=PROJECT_ROOT / "outputs")
    compare_and_export_metrics(baseline_metrics, improved_metrics, output_dir=PROJECT_ROOT)

    print("\nMODEL BENCHMARK COMPARISON:")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()

