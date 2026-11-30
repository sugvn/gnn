"""
build_expanded_dataset.py

Combines the existing 500 graphs (large_dataset.pt) and the newly generated 2,000 graphs (additional_graphs.pt)
into a unified expanded dataset (expanded_dataset.pt, 2,500 graphs).
Validates all 2,500 graphs, creates leakage-free graph-level train/val/test splits,
and generates expanded_dataset_summary.json.
"""

import json
from pathlib import Path
import random
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
ORIGINAL_PT = PROJECT_ROOT / "core" / "generate_greedy" / "large_dataset.pt"
ADDITIONAL_PT = PROJECT_ROOT / "data" / "additional_graphs.pt"
OUTPUT_EXPANDED_PT = PROJECT_ROOT / "data" / "expanded_dataset.pt"
OUTPUT_SUMMARY_JSON = PROJECT_ROOT / "outputs" / "expanded_dataset_summary.json"


def merge_and_validate():
    print("Loading original 500 graphs...")
    original = torch.load(ORIGINAL_PT, weights_only=False)
    print(f"Loaded {len(original)} original graphs.")

    print("Loading additional 2,000 graphs...")
    additional = torch.load(ADDITIONAL_PT, weights_only=False)
    print(f"Loaded {len(additional)} additional graphs.")

    combined = original + additional
    total_graphs = len(combined)
    print(f"Total unified graphs: {total_graphs}")

    # Validate every sample
    total_nodes = 0
    total_tags = 0
    total_slots = 0
    action_counts = {0: 0, 1: 0, 2: 0}

    for idx, s in enumerate(combined):
        num_nodes = s["num_nodes"]
        num_tags = s["num_tags"]
        num_slots = s["num_slots"]
        total_nodes += num_nodes
        total_tags += num_tags
        total_slots += num_slots

        sched = s["schedule"]
        tag_actions = (sched == 1).sum().item()
        assert tag_actions == num_tags, f"Invariant broken in sample {idx}: {tag_actions} != {num_tags}"

        for lbl in (0, 1, 2):
            action_counts[lbl] += (sched == lbl).sum().item()

    print("[PASS] All 2,500 graphs successfully validated for schedule invariants!")

    # Save expanded_dataset.pt
    OUTPUT_EXPANDED_PT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(combined, OUTPUT_EXPANDED_PT)
    print(f"Saved {total_graphs} graphs to {OUTPUT_EXPANDED_PT}")

    # Create reproducible graph-level split (70% train, 15% val, 15% test)
    # 2500 graphs -> 1750 train, 375 val, 375 test
    random.seed(42)
    indices = list(range(total_graphs))
    random.shuffle(indices)

    n_train = int(total_graphs * 0.70)
    n_val = int(total_graphs * 0.15)
    n_test = total_graphs - n_train - n_val

    train_indices = indices[:n_train]
    val_indices = indices[n_train : n_train + n_val]
    test_indices = indices[n_train + n_val :]

    summary = {
        "dataset_name": "expanded_dataset.pt",
        "total_graphs": total_graphs,
        "original_graphs_count": len(original),
        "additional_graphs_count": len(additional),
        "total_active_nodes": total_nodes,
        "total_hosted_tags": total_tags,
        "total_schedule_slots": total_slots,
        "action_distribution": {
            "OFF": action_counts[0],
            "TAG": action_counts[1],
            "CG": action_counts[2],
        },
        "splits": {
            "train_graphs_count": len(train_indices),
            "val_graphs_count": len(val_indices),
            "test_graphs_count": len(test_indices),
            "train_pct": 70.0,
            "val_pct": 15.0,
            "test_pct": 15.0,
            "seed": 42,
            "train_sample_ids": [combined[i]["graph_id"] for i in train_indices[:10]],
            "val_sample_ids": [combined[i]["graph_id"] for i in val_indices[:10]],
            "test_sample_ids": [combined[i]["graph_id"] for i in test_indices[:10]],
        },
    }

    OUTPUT_SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(PROJECT_ROOT / "expanded_dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saved expanded dataset summary.")
    print(f"Train: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}")


if __name__ == "__main__":
    merge_and_validate()

