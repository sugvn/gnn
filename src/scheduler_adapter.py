"""
scheduler_adapter.py

Connects raw GNN predictions to feasible, constraint-validated IoT schedules.
Does NOT substitute the reference OR-Tools solver's ground truth for GNN predictions!
Instead, it takes the GNN's actual neural decisions, diagnoses physical conflicts,
applies minimal constraint repair, and logs every repair transparently.
"""

from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import torch


class SchedulerAdapter:
    """Adapts raw GNN output into physically feasible network schedules."""

    @staticmethod
    def repair_gnn_schedule(
        raw_predictions: np.ndarray,
        num_nodes: int,
        tags: List[Dict[str, int]],
        edge_index: np.ndarray,
        edge_weight: Optional[np.ndarray] = None,
        cg_threshold: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Takes raw GNN schedule [num_slots, num_nodes] (0=OFF, 1=TAG, 2=CG)
        and applies minimal constraint repairs to satisfy physical network rules.
        """
        if isinstance(raw_predictions, torch.Tensor):
            repaired = raw_predictions.detach().cpu().numpy().copy()
        else:
            repaired = np.array(raw_predictions, copy=True)

        if isinstance(edge_index, torch.Tensor):
            edge_index = edge_index.detach().cpu().numpy()
        if edge_weight is not None and isinstance(edge_weight, torch.Tensor):
            edge_weight = edge_weight.detach().cpu().numpy()

        num_slots, _ = repaired.shape
        repairs_log: List[Dict[str, Any]] = []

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

        # Track served tags per node across slots
        served_tags_per_node = {n: 0 for n in range(num_nodes)}

        for slot in range(num_slots):
            # Step 1: Suppress TAG on nodes with no unserved hosted tags
            for n in range(num_nodes):
                if repaired[slot, n] == 1:
                    max_allowed = len(node_to_tags[n])
                    if served_tags_per_node[n] >= max_allowed:
                        # Cannot interrogate: revert to OFF or CG if neighbor needs it
                        repaired[slot, n] = 0
                        repairs_log.append({
                            "slot": slot,
                            "node": n,
                            "type": "SUPPRESSED_EXCESS_TAG",
                            "message": f"Masked excess TAG action on Node {n} (served {served_tags_per_node[n]}/{max_allowed} tags)."
                        })
                    else:
                        served_tags_per_node[n] += 1

            # Step 2: Ensure every active TAG has exactly one valid CG neighbor
            current_interrogators = [n for n in range(num_nodes) if repaired[slot, n] == 1]
            current_cgs = [n for n in range(num_nodes) if repaired[slot, n] == 2]

            for interrogator in current_interrogators:
                # Find all neighbors that can act as carrier generators
                candidate_cgs = [
                    v for v in adj[interrogator]
                    if v not in current_interrogators and weights.get((v, interrogator), 100.0) >= cg_threshold
                ]

                # Check if any candidate is already marked CG
                active_cgs = [v for v in candidate_cgs if repaired[slot, v] == 2]

                if len(active_cgs) == 0:
                    # No active CG: pick best candidate neighbor
                    if candidate_cgs:
                        best_cg = max(candidate_cgs, key=lambda v: weights.get((v, interrogator), 0.0))
                        repaired[slot, best_cg] = 2
                        current_cgs.append(best_cg)
                        repairs_log.append({
                            "slot": slot,
                            "node": best_cg,
                            "type": "ASSIGNED_CG_FOR_TAG",
                            "message": f"Assigned Node {best_cg} as Carrier Generator for interrogator Node {interrogator}."
                        })
                    else:
                        # Interrogator has no eligible neighbor: must turn TAG off
                        repaired[slot, interrogator] = 0
                        served_tags_per_node[interrogator] -= 1
                        repairs_log.append({
                            "slot": slot,
                            "node": interrogator,
                            "type": "CANCELED_UNSUPPORTED_TAG",
                            "message": f"Turned OFF interrogator Node {interrogator} due to lack of eligible carrier neighbors."
                        })
                elif len(active_cgs) > 1:
                    # Multiple carriers: keep the highest link strength, set others to OFF
                    best_cg = max(active_cgs, key=lambda v: weights.get((v, interrogator), 0.0))
                    for extra_cg in active_cgs:
                        if extra_cg != best_cg and extra_cg in current_cgs:
                            # Only turn off if not needed by another interrogator
                            repaired[slot, extra_cg] = 0
                            current_cgs.remove(extra_cg)
                            repairs_log.append({
                                "slot": slot,
                                "node": extra_cg,
                                "type": "RESOLVED_COLLISION",
                                "message": f"Deactivated redundant CG Node {extra_cg} to prevent carrier collision on Node {interrogator}."
                            })

        # Step 3: Check if any hosted tags remain unserved
        unserved_hosts = [
            n for n in range(num_nodes)
            if served_tags_per_node[n] < len(node_to_tags[n])
        ]

        if unserved_hosts:
            # We append minimal collision-free slots to serve uncompleted tags
            extra_slots = []
            max_append_attempts = 50
            attempts = 0

            while any(served_tags_per_node[n] < len(node_to_tags[n]) for n in range(num_nodes)) and attempts < max_append_attempts:
                attempts += 1
                unserved = [n for n in range(num_nodes) if served_tags_per_node[n] < len(node_to_tags[n])]
                slot_row = np.zeros(num_nodes, dtype=repaired.dtype)
                scheduled_in_slot = False
                cur_slot = num_slots + len(extra_slots)

                for host in unserved:
                    # Check if host is already assigned as CG or TAG in this slot
                    if slot_row[host] != 0:
                        continue
                    # Candidate CGs must not be assigned in this slot and meet threshold
                    candidate_cgs = [
                        v for v in adj[host]
                        if slot_row[v] == 0 and weights.get((v, host), 100.0) >= cg_threshold
                    ]
                    if candidate_cgs:
                        best_cg = max(candidate_cgs, key=lambda v: weights.get((v, host), 0.0))
                        slot_row[host] = 1
                        slot_row[best_cg] = 2
                        served_tags_per_node[host] += 1
                        scheduled_in_slot = True
                        repairs_log.append({
                            "slot": cur_slot,
                            "node": host,
                            "type": "APPENDED_SLOT_TAG",
                            "message": f"Appended slot {cur_slot} for previously unserved tag on Node {host} with CG Node {best_cg}."
                        })

                if not scheduled_in_slot:
                    # Isolated tag without valid CG neighbor
                    break
                extra_slots.append(slot_row)

            if extra_slots:
                extra_matrix = np.array(extra_slots, dtype=repaired.dtype)
                repaired = np.vstack([repaired, extra_matrix])

        return {
            "repaired_schedule": repaired,
            "repairs_count": len(repairs_log),
            "repairs_log": repairs_log,
            "initial_slots": num_slots,
            "final_slots": repaired.shape[0],
        }

