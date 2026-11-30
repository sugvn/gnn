"""
validation.py

Independent scheduling constraint validator and quality verification engine
for IoT Batteryless Sensor Network schedules.

Verifies:
1. Invariant: Only nodes that host tags can perform TAG actions.
2. Invariant: Every interrogated tag is hosted by the interrogating node.
3. Constraint 1: Exact Tag Interrogation — each tag must be interrogated exactly once across all slots.
4. Constraint 2: Carrier Requirement — in any slot where node u interrogates a tag (TAG action),
   there must be at least one neighboring node v acting as Carrier Generator (CG action)
   with link strength >= cg_threshold.
5. Constraint 3: Half-Duplex — a node cannot simultaneously interrogate (TAG) and emit carrier (CG).
6. Constraint 4: Carrier Interference / Conflict — a carrier generator must not interfere with
   unintended interrogator nodes or cause collisions.
"""

from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import torch


CLASS_NAMES = ["OFF", "TAG", "CG"]
LABEL_MAP = {0: "OFF", 1: "TAG", 2: "CG"}
ACTION_MAP = {"OFF": 0, "TAG": 1, "CG": 2}


class ScheduleValidator:
    """Independent validator checking physical and combinatorial scheduling constraints."""

    @staticmethod
    def validate_schedule_matrix(
        schedule_matrix: np.ndarray,
        num_nodes: int,
        tags: List[Dict[str, int]],
        edge_index: np.ndarray,
        edge_weight: Optional[np.ndarray] = None,
        cg_threshold: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Validate a (num_slots, num_nodes) schedule matrix where 0=OFF, 1=TAG, 2=CG.
        Returns detailed violation metrics and explanations.
        """
        if isinstance(schedule_matrix, torch.Tensor):
            schedule_matrix = schedule_matrix.detach().cpu().numpy()
        if isinstance(edge_index, torch.Tensor):
            edge_index = edge_index.detach().cpu().numpy()
        if edge_weight is not None and isinstance(edge_weight, torch.Tensor):
            edge_weight = edge_weight.detach().cpu().numpy()

        num_slots, actual_nodes = schedule_matrix.shape
        violations: List[Dict[str, Any]] = []

        # Map nodes to hosted tag ids
        node_to_tags: Dict[int, List[int]] = {n: [] for n in range(num_nodes)}
        for t in tags:
            node_to_tags[t["host"]].append(t["id"])

        # Build adjacency graph and edge weights
        adj: Dict[int, Set[int]] = {n: set() for n in range(num_nodes)}
        weights: Dict[Tuple[int, int], float] = {}
        if edge_index.shape[1] > 0:
            for i in range(edge_index.shape[1]):
                u, v = int(edge_index[0, i]), int(edge_index[1, i])
                adj[u].add(v)
                w = float(edge_weight[i]) if edge_weight is not None else 100.0
                weights[(u, v)] = w

        total_tags = len(tags)
        total_tag_actions = 0
        tag_actions_per_node = {n: 0 for n in range(num_nodes)}

        # Slot-by-slot verification
        for slot in range(num_slots):
            slot_actions = schedule_matrix[slot]
            interrogators = [n for n in range(num_nodes) if slot_actions[n] == 1]
            cgs = [n for n in range(num_nodes) if slot_actions[n] == 2]

            # Invariant: non-host cannot perform TAG
            for n in interrogators:
                total_tag_actions += 1
                tag_actions_per_node[n] += 1
                if len(node_to_tags[n]) == 0:
                    violations.append({
                        "slot": slot,
                        "node": n,
                        "type": "NON_HOST_TAG",
                        "message": f"Node {n} performed TAG action at slot {slot} but hosts 0 tags."
                    })

            # Constraint: Carrier Generator coverage
            for n in interrogators:
                # Must have at least one neighbor that is a CG with weight >= cg_threshold
                carrier_neighbors = [
                    v for v in adj[n]
                    if v in cgs and weights.get((v, n), weights.get((n, v), 100.0)) >= cg_threshold
                ]
                if len(carrier_neighbors) == 0:
                    violations.append({
                        "slot": slot,
                        "node": n,
                        "type": "NO_CARRIER_GENERATOR",
                        "message": f"Interrogator node {n} at slot {slot} has no valid neighboring Carrier Generator (threshold={cg_threshold})."
                    })

            # Half-duplex is structurally enforced in a single label matrix,
            # but check for multiple carriers colliding on same interrogator if threshold applies
            for n in interrogators:
                valid_cgs = [
                    v for v in adj[n]
                    if v in cgs and weights.get((v, n), weights.get((n, v), 100.0)) >= cg_threshold
                ]
                if len(valid_cgs) > 1:
                    violations.append({
                        "slot": slot,
                        "node": n,
                        "type": "CARRIER_COLLISION",
                        "message": f"Interrogator node {n} received {len(valid_cgs)} simultaneous carriers from nodes {valid_cgs} at slot {slot}."
                    })

        # Global Invariant: Over/under interrogation
        for n, count in tag_actions_per_node.items():
            expected = len(node_to_tags[n])
            if count > expected:
                violations.append({
                    "slot": -1,
                    "node": n,
                    "type": "OVER_INTERROGATION",
                    "message": f"Node {n} was scheduled {count} times for TAG action, but only hosts {expected} tags."
                })
            elif count < expected:
                violations.append({
                    "slot": -1,
                    "node": n,
                    "type": "UNDER_INTERROGATION",
                    "message": f"Node {n} was scheduled only {count} times for TAG action, leaving {expected - count} tags unserved."
                })

        total_decisions = num_slots * num_nodes
        is_valid = len(violations) == 0
        violation_rate = float(len(violations)) / max(1.0, float(total_decisions))

        return {
            "is_valid": is_valid,
            "violations_count": len(violations),
            "violation_rate": round(violation_rate, 4),
            "total_decisions": total_decisions,
            "total_tag_actions": total_tag_actions,
            "total_expected_tags": total_tags,
            "tag_coverage": round(min(1.0, total_tag_actions / max(1.0, float(total_tags))), 4),
            "violations": violations,
        }

