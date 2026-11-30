"""
dataset_pipeline.py

Expanded dataset generation and quality validation pipeline for IoT network scheduling.
Generates valid synthetic topologies, solves optimal reference schedules using Google OR-Tools CP-SAT,
validates graph structure, invariants, and duplicate avoidance, and outputs structured splits.
"""

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Suppress matplotlib tempdir warning
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()

import networkx as nx
import numpy as np
import torch

# Ensure core repository modules can be imported
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CORE_DIR = PROJECT_ROOT / "core" / "generate_greedy"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from schedule import compute_schedule_ortools
from topology import (
    GeometricTopologyGraph,
    GridTopologyGraph,
    RealisticGeometricTopologyGraph,
    TopologyGraph,
    gen_connected_with_retry,
)

TOPOLOGY_TYPES = ["geometric", "lattice", "random", "geometricr"]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_graph_fingerprint(topo: TopologyGraph) -> str:
    """
    Computes a canonical structural fingerprint to detect duplicate graph instances.
    Uses sorted degree sequence, node count, edge count, and tag distribution.
    """
    n_nodes = len(topo.active_nodes)
    n_edges = topo.number_of_edges()
    n_tags = len(topo.tags)
    degrees = sorted([topo.active_degree(nl) for nl in topo.active_nodes])
    tag_counts = sorted([len(topo.get_hosted_tags(nl)) for nl in topo.active_nodes])

    raw_str = f"N{n_nodes}_E{n_edges}_T{n_tags}_D{degrees}_TC{tag_counts}"
    return hashlib.sha256(raw_str.encode("utf-8")).hexdigest()[:16]


def create_systematic_topology(
    topo_type: str,
    n_nodes: int,
    n_tags: int,
    seed: Optional[int] = None,
) -> Tuple[TopologyGraph, int]:
    """
    Generate a diverse, connected TopologyGraph with systematically varied parameters.
    Returns (TopologyGraph, int(cg_thresh)).
    """
    if seed is not None:
        random.seed(seed)

    if topo_type == "geometric":
        radius = random.uniform(0.40, 0.90)
        topo = GeometricTopologyGraph(n_nodes=n_nodes, n_tags=n_tags, radius=radius)
        cg_thresh = random.choice([0, 15, 20, 25, 30, 35])
        for u, v in topo.edges():
            if u in topo.active_nodes and v in topo.active_nodes:
                topo.edges[u, v]["weight"] = int(random.randint(25, 75))

    elif topo_type == "lattice":
        grid_side = random.choice([2, 3, 4])
        topo = GridTopologyGraph(n_nodes=n_nodes, n_tags=n_tags, grid_side=grid_side)
        cg_thresh = random.choice([0, 15, 20, 25, 30, 35])
        for u, v in topo.edges():
            if u in topo.active_nodes and v in topo.active_nodes:
                topo.edges[u, v]["weight"] = int(random.randint(25, 75))

    elif topo_type == "random":
        p = random.uniform(0.40, 0.75)
        G = gen_connected_with_retry(nx.gnp_random_graph, n=n_nodes, p=p, max_attempts=50)
        pos = nx.spring_layout(G)
        for nid, (x, y) in pos.items():
            G.nodes[nid]["pos"] = (float(x), float(y))
        G.graph["topology"] = "random"
        G.graph["p"] = p
        topo = TopologyGraph(incoming_graph_data=G, n_nodes=n_nodes, n_tags=n_tags)
        cg_thresh = random.choice([0, 15, 20, 25, 30, 35])
        for u, v in topo.edges():
            if u in topo.active_nodes and v in topo.active_nodes:
                topo.edges[u, v]["weight"] = int(random.randint(25, 75))

    elif topo_type == "geometricr":
        side = random.choice([70, 90, 110, 130])
        topo = RealisticGeometricTopologyGraph(n_nodes=n_nodes, n_tags=n_tags, side=side)
        cg_thresh = 0  # Realistic path loss in dB

    else:
        raise ValueError(f"Unknown topology type: {topo_type}")

    return topo, int(cg_thresh)


def solve_schedule_safe(topo: TopologyGraph, cg_threshold: int, timeout_ms: int = 2000) -> Tuple[Any, str]:
    """Solve using OR-Tools CP-SAT with fallback on 64-bit integer overflow or timeout."""
    cg_thresh_int = int(round(cg_threshold))
    try:
        sched = compute_schedule_ortools(
            topo,
            cg_threshold=cg_thresh_int,
            timeout=timeout_ms,
            optimize=True,
            workers=0,
            greedy=False,
        )
        mode = "normal"
    except (TypeError, OverflowError):
        sched = compute_schedule_ortools(
            topo,
            cg_threshold=cg_thresh_int,
            timeout=timeout_ms,
            optimize=True,
            workers=0,
            greedy=True,
        )
        mode = "greedy_fallback"

    return sched, mode


def extract_graph_sample(
    graph_id: str,
    topo: TopologyGraph,
    sched: Any,
    topo_type: str,
    cg_threshold: int,
    solver_mode: str,
) -> Dict[str, Any]:
    """Converts TopologyGraph and Schedule object into clean PyTorch tensors."""
    num_nodes = len(topo.active_nodes)
    num_tags = len(topo.tags)
    num_slots = len(sched)

    sorted_node_labels = sorted(topo.active_nodes, key=TopologyGraph.node_id_from_label)

    # Positions
    positions_list = []
    for nl in sorted_node_labels:
        pos = topo.nodes[nl].get("pos", (0.0, 0.0))
        positions_list.append([float(pos[0]), float(pos[1])])
    positions_tensor = torch.tensor(positions_list, dtype=torch.float32)

    # Base node features: [degree, hosted_tags, x, y]
    node_features_list = []
    for idx, nl in enumerate(sorted_node_labels):
        deg = float(topo.active_degree(nl))
        hosted_tags_cnt = float(len(topo.get_hosted_tags(nl)))
        x, y = positions_list[idx][0], positions_list[idx][1]
        node_features_list.append([deg, hosted_tags_cnt, x, y])
    node_features_tensor = torch.tensor(node_features_list, dtype=torch.float32)

    # Connectivity (bidirectional edges between active nodes)
    edges, weights = [], []
    for u_lbl, v_lbl, data in topo.edges(data=True):
        if u_lbl in topo.active_nodes and v_lbl in topo.active_nodes:
            u = TopologyGraph.node_id_from_label(u_lbl)
            v = TopologyGraph.node_id_from_label(v_lbl)
            w = float(data.get("weight", 1.0))
            edges.append((u, v))
            weights.append(w)
            edges.append((v, u))
            weights.append(w)

    if edges:
        sorted_pairs = sorted(zip(edges, weights), key=lambda item: (item[0][0], item[0][1]))
        src = [p[0][0] for p in sorted_pairs]
        dst = [p[0][1] for p in sorted_pairs]
        w_sorted = [p[1] for p in sorted_pairs]
        edge_index_tensor = torch.tensor([src, dst], dtype=torch.long)
        edge_weight_tensor = torch.tensor(w_sorted, dtype=torch.float32)
    else:
        edge_index_tensor = torch.empty((2, 0), dtype=torch.long)
        edge_weight_tensor = torch.empty((0,), dtype=torch.float32)

    # Tags metadata
    tags_list = []
    for t_label in sorted(topo.tags, key=TopologyGraph.tag_id_from_label):
        tag_id = TopologyGraph.tag_id_from_label(t_label)
        host_label = topo.nodes[t_label]["host"]
        host_id = TopologyGraph.node_id_from_label(host_label)
        tags_list.append({"id": tag_id, "host": host_id})

    # Schedule tensor: [num_slots, num_nodes]
    sched_matrix = []
    action_counts = {"OFF": 0, "TAG": 0, "CG": 0}
    for s in range(num_slots):
        slot_actions = []
        for nl in sorted_node_labels:
            act = sched[nl][s]
            if act == "OFF":
                slot_actions.append(0)
                action_counts["OFF"] += 1
            elif act == "CG":
                slot_actions.append(2)
                action_counts["CG"] += 1
            else:
                # Node interrogates a tag
                slot_actions.append(1)
                action_counts["TAG"] += 1
        sched_matrix.append(slot_actions)

    schedule_tensor = torch.tensor(sched_matrix, dtype=torch.long)

    return {
        "graph_id": graph_id,
        "num_nodes": num_nodes,
        "num_tags": num_tags,
        "num_slots": num_slots,
        "node_features": node_features_tensor,
        "edge_index": edge_index_tensor,
        "edge_weight": edge_weight_tensor,
        "positions": positions_tensor,
        "tags": tags_list,
        "schedule": schedule_tensor,
        "action_counts": action_counts,
        "topology_type": topo_type,
        "cg_threshold": int(cg_threshold),
        "solver_mode": solver_mode,
    }


def validate_sample(sample: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """Strictly validates sample structure and scheduling invariants."""
    gid = sample["graph_id"]
    n_nodes = sample["num_nodes"]
    n_tags = sample["num_tags"]
    n_slots = sample["num_slots"]

    if sample["node_features"].shape != (n_nodes, 4):
        return False, f"node_features shape mismatch: expected ({n_nodes}, 4)"
    if sample["schedule"].shape != (n_slots, n_nodes):
        return False, f"schedule shape mismatch: expected ({n_slots}, {n_nodes})"
    if torch.isnan(sample["node_features"]).any():
        return False, "node_features contains NaN"
    if (sample["edge_index"] < 0).any() or (sample["edge_index"] >= n_nodes).any():
        return False, "edge_index out of bounds"

    tag_actions = (sample["schedule"] == 1).sum().item()
    if tag_actions != n_tags:
        return False, f"Schedule invariant violated: TAG actions ({tag_actions}) != hosted tags ({n_tags})"

    return True, None


def generate_dataset(
    target_count: int = 2000,
    seed: int = 100,
    start_id: int = 1000,
    verbose_every: int = 50,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    """
    Generates target_count valid graphs, recording failures and avoiding duplicates.
    """
    set_seed(seed)
    successful_samples: List[Dict[str, Any]] = []
    failure_records: List[Dict[str, Any]] = []
    seen_fingerprints: Set[str] = set()

    start_time = time.time()
    attempt = 0

    print(f"Starting dataset generation: Target={target_count} graphs, Seed={seed}", flush=True)

    while len(successful_samples) < target_count:
        attempt += 1
        current_id_int = start_id + len(successful_samples)
        graph_id = f"synth_{current_id_int:04d}"

        # Systematically vary node and tag parameters in supported CP-SAT range
        topo_type = TOPOLOGY_TYPES[attempt % len(TOPOLOGY_TYPES)]
        n_nodes = random.randint(4, 14)
        max_t = min(14, max(2, int(n_nodes * 1.5)))
        n_tags = random.randint(2, max_t)

        try:
            topo, cg_thresh = create_systematic_topology(topo_type, n_nodes, n_tags)
        except Exception as e:
            failure_records.append({
                "attempt": attempt,
                "graph_id": graph_id,
                "stage": "topology_generation",
                "error": str(e),
                "params": {"topo_type": topo_type, "n_nodes": n_nodes, "n_tags": n_tags}
            })
            continue

        # Check duplicate fingerprint
        fp = compute_graph_fingerprint(topo)
        if fp in seen_fingerprints:
            failure_records.append({
                "attempt": attempt,
                "graph_id": graph_id,
                "stage": "duplicate_rejection",
                "error": "Duplicate graph fingerprint",
                "params": {"topo_type": topo_type, "fingerprint": fp}
            })
            continue

        # Solve schedule
        try:
            sched, solver_mode = solve_schedule_safe(topo, cg_thresh, timeout_ms=2000)
            if sched is None or len(sched) == 0:
                failure_records.append({
                    "attempt": attempt,
                    "graph_id": graph_id,
                    "stage": "solver_unsatisfiable",
                    "error": "Reference scheduler returned None/Empty schedule",
                    "params": {"topo_type": topo_type, "cg_thresh": cg_thresh}
                })
                continue
        except Exception as e:
            failure_records.append({
                "attempt": attempt,
                "graph_id": graph_id,
                "stage": "solver_exception",
                "error": str(e),
                "params": {"topo_type": topo_type, "cg_thresh": cg_thresh}
            })
            continue

        # Extract sample
        sample = extract_graph_sample(graph_id, topo, sched, topo_type, cg_thresh, solver_mode)

        # Validate invariants
        valid, err_msg = validate_sample(sample)
        if not valid:
            failure_records.append({
                "attempt": attempt,
                "graph_id": graph_id,
                "stage": "invariant_validation",
                "error": err_msg,
                "params": {"topo_type": topo_type, "n_nodes": n_nodes, "n_tags": n_tags}
            })
            continue

        # Successfully accepted
        seen_fingerprints.add(fp)
        successful_samples.append(sample)

        if len(successful_samples) % verbose_every == 0 or len(successful_samples) == target_count:
            elapsed = time.time() - start_time
            rate = len(successful_samples) / max(0.1, elapsed)
            print(f"[{len(successful_samples)}/{target_count}] accepted ({elapsed:.1f}s, {rate:.1f} graphs/s, {len(failure_records)} failures)", flush=True)

    elapsed_total = time.time() - start_time

    # Summary statistics
    total_nodes = sum(s["num_nodes"] for s in successful_samples)
    total_tags = sum(s["num_tags"] for s in successful_samples)
    total_slots = sum(s["num_slots"] for s in successful_samples)

    action_counts = {"OFF": 0, "TAG": 0, "CG": 0}
    for s in successful_samples:
        for k in action_counts:
            action_counts[k] += s["action_counts"][k]

    topo_counts = Counter(s["topology_type"] for s in successful_samples)

    summary = {
        "target_count": target_count,
        "total_successful": len(successful_samples),
        "total_attempts": attempt,
        "total_failures": len(failure_records),
        "failure_reasons": dict(Counter(f["stage"] for f in failure_records)),
        "total_nodes": total_nodes,
        "total_tags": total_tags,
        "total_slots": total_slots,
        "action_distribution": action_counts,
        "topology_distribution": dict(topo_counts),
        "elapsed_seconds": round(elapsed_total, 2),
        "generation_rate_graphs_per_sec": round(len(successful_samples) / max(0.1, elapsed_total), 2),
    }

    return successful_samples, summary, failure_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic IoT network scheduling dataset.")
    parser.add_argument("--count", type=int, default=50, help="Number of graphs to generate (default: 50)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output", type=str, default="data/additional_graphs.pt", help="Output .pt file path")
    args = parser.parse_args()

    samples, summary, failures = generate_dataset(target_count=args.count, seed=args.seed)
    out_path = PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, out_path)
    print(f"Saved {len(samples)} graphs to {out_path}", flush=True)

    # Save summary and failures
    summary_path = PROJECT_ROOT / "outputs" / "expanded_dataset_summary.json"
    failures_path = PROJECT_ROOT / "outputs" / "expanded_dataset_failures.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(failures_path, "w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2)

    # Also save to root if required by deliverables
    with open(PROJECT_ROOT / "expanded_dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(PROJECT_ROOT / "expanded_dataset_failures.json", "w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2)

    print("Saved summary and failure reports.", flush=True)
