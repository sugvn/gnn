"""
test_dataset_pipeline.py

Unit tests for dataset generation, quality checks, and invariants.
"""

import sys
from pathlib import Path
import pytest
import torch

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
CORE_DIR = PROJECT_ROOT / "core" / "generate_greedy"

for p in [str(SRC_DIR), str(CORE_DIR), str(PROJECT_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_pipeline import (
    compute_graph_fingerprint,
    create_systematic_topology,
    extract_graph_sample,
    solve_schedule_safe,
    validate_sample,
)


def test_topology_creation_all_types():
    """Verify all supported topology types generate valid connected graphs."""
    for ttype in ["geometric", "lattice", "random", "geometricr"]:
        topo, cg_thresh = create_systematic_topology(ttype, n_nodes=8, n_tags=4, seed=42)
        assert len(topo.active_nodes) == 8
        assert len(topo.tags) == 4
        assert isinstance(cg_thresh, int)


def test_graph_fingerprint_uniqueness():
    """Verify distinct graphs produce distinct fingerprints."""
    topo1, _ = create_systematic_topology("geometric", n_nodes=6, n_tags=3, seed=1)
    topo2, _ = create_systematic_topology("geometric", n_nodes=10, n_tags=5, seed=2)
    fp1 = compute_graph_fingerprint(topo1)
    fp2 = compute_graph_fingerprint(topo2)
    assert fp1 != fp2
    assert len(fp1) == 16


def test_reference_solver_and_invariant():
    """Verify OR-Tools reference solver generates valid schedule satisfying TAG invariant."""
    topo, cg_thresh = create_systematic_topology("lattice", n_nodes=6, n_tags=3, seed=42)
    sched, mode = solve_schedule_safe(topo, cg_thresh, timeout_ms=2000)
    assert sched is not None
    assert len(sched) >= 1

    sample = extract_graph_sample("test_gid", topo, sched, "lattice", cg_thresh, mode)
    valid, err = validate_sample(sample)
    assert valid, f"Validation failed: {err}"
    assert sample["node_features"].shape == (sample["num_nodes"], 4)
    assert sample["schedule"].shape == (sample["num_slots"], sample["num_nodes"])

    # Invariant: TAG action count == num_tags
    tag_actions = (sample["schedule"] == 1).sum().item()
    assert tag_actions == sample["num_tags"]

