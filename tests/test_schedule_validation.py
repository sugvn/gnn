"""
test_schedule_validation.py

Unit tests for independent constraint validation and adapter schedule repair.
"""

import sys
from pathlib import Path
import numpy as np
import pytest

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

for p in [str(SRC_DIR), str(PROJECT_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from scheduler_adapter import SchedulerAdapter
from validation import ScheduleValidator


def test_validator_detects_non_host_tag():
    """Verify validator flags node executing TAG when it hosts 0 tags."""
    # 3 nodes: Node 0 hosts tag 0, Node 1 & 2 host 0 tags
    tags = [{"id": 0, "host": 0}]
    edge_index = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])

    # Invalid schedule: Node 1 interrogates at slot 0
    invalid_sched = np.array([[0, 1, 0]])

    val = ScheduleValidator.validate_schedule_matrix(
        schedule_matrix=invalid_sched,
        num_nodes=3,
        tags=tags,
        edge_index=edge_index,
    )

    assert val["is_valid"] is False
    assert any(v["type"] == "NON_HOST_TAG" for v in val["violations"])


def test_validator_detects_missing_carrier_generator():
    """Verify validator flags TAG interrogator having no active CG neighbor."""
    tags = [{"id": 0, "host": 0}]
    edge_index = np.array([[0, 1], [1, 0]])

    # Node 0 is TAG, but Node 1 is OFF (no CG)
    sched_no_cg = np.array([[1, 0]])

    val = ScheduleValidator.validate_schedule_matrix(
        schedule_matrix=sched_no_cg,
        num_nodes=2,
        tags=tags,
        edge_index=edge_index,
        cg_threshold=20.0,
    )

    assert val["is_valid"] is False
    assert any(v["type"] == "NO_CARRIER_GENERATOR" for v in val["violations"])


def test_scheduler_adapter_repairs_unsupported_tag():
    """Verify SchedulerAdapter automatically assigns CG neighbor to satisfy carrier rule."""
    tags = [{"id": 0, "host": 0}]
    edge_index = np.array([[0, 1], [1, 0]])
    edge_weight = np.array([50.0, 50.0])

    # Raw GNN predicted TAG on node 0, but OFF on node 1
    raw = np.array([[1, 0]])

    repair_res = SchedulerAdapter.repair_gnn_schedule(
        raw_predictions=raw,
        num_nodes=2,
        tags=tags,
        edge_index=edge_index,
        edge_weight=edge_weight,
        cg_threshold=20.0,
    )

    repaired = repair_res["repaired_schedule"]
    assert repaired[0, 0] == 1  # Node 0 is TAG
    assert repaired[0, 1] == 2  # Node 1 was repaired to CG!

    # Validate that repaired schedule passes validation with 0 violations
    val = ScheduleValidator.validate_schedule_matrix(
        schedule_matrix=repaired,
        num_nodes=2,
        tags=tags,
        edge_index=edge_index,
        edge_weight=edge_weight,
        cg_threshold=20.0,
    )
    assert val["is_valid"] is True
    assert val["violations_count"] == 0

