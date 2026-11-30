# Comprehensive Project Audit: GNN-Based Scheduling for Batteryless IoT Sensor Networks

**Date & Time:** October 2026  
**Repository:** `GNN_SCHEDULER` (`c:\Users\thara\OneDrive\Desktop\g2\GNN_SCHEDULER`)  
**Project Scope:** Dataset Expansion, GNN Model Accuracy Improvement, and Interactive Graph UI Dashboard  

---

## 1. System Environment & Tooling Audit

- **Operating System:** Windows 11 (AMD64)
- **Python Runtime:** Python 3.12.6
- **Installed Core Libraries:**
  - `torch`: 2.15.0+cpu
  - `torch_geometric`: 2.8.1
  - `networkx`: 3.7
  - `ortools`: 9.15.6755 (Google OR-Tools CP-SAT Solver)
  - `scikit-learn`: 1.9.1
  - `pandas`: 3.1.0
  - `scipy`: 1.18.1
  - `streamlit`: 1.66.1 (Interactive Web Application Engine)
  - `plotly`: 7.1.0 (Dynamic Interactive Graph Visualizations)
  - `matplotlib`: 3.11.2 (Legacy Static Visualizer Support)

All required dependencies have been verified to import and execute smoothly in the local execution sandbox.

---

## 2. Existing Repository State & Artifact Inventory

The existing repository contained:
1. **Topology Generators (`core/generate_greedy/topology.py`):**
   - `TopologyGraph`: Core base graph class wrapping NetworkX graph with active IoT nodes (`A0, A1, ...`) and batteryless sensor tags (`T0, T1, ...`).
   - `GeometricTopologyGraph`: 2D random geometric graphs within unit disc/square with configurable connection radius.
   - `GridTopologyGraph`: 2D grid/lattice graphs with uniform connectivity.
   - `ErdosTopologyGraph` / Binomial random graphs: Configurable edge probability $p \in [0.4, 0.75]$.
   - `RealisticGeometricTopologyGraph`: Log-distance path loss wireless propagation model with signal thresholds.

2. **Scheduling Engine & Solvers (`core/generate_greedy/schedule.py`):**
   - `compute_schedule_ortools`: Verified reference solver utilizing Google OR-Tools CP-SAT constraint programming. Solves the lexicographically-ordered multi-objective scheduling problem (minimizing active interrogation slots, carrier collisions, and interference). Includes greedy fallback when 64-bit integer overflow occurs on very dense networks.
   - `compute_schedule_coloring`: TagAlong polynomial heuristic using conflict-graph coloring.
   - `compute_schedule_sequential`: Worst-case baseline allocating dedicated slots for every tag sequentially.

3. **Existing Datasets:**
   - `core/generate_greedy/dataset.pt`: Legacy 13-graph toy dataset.
   - `core/generate_greedy/large_dataset.pt`: 500 synthetic graphs (350 train, 75 val, 75 test), containing 4,109 active nodes, 3,427 tags, and 1,238 schedule slots.
   - `core/generate_greedy/large_dataset_summary.json`: Manifest recording 500 graphs, 8 failures (recorded reason: `Scheduler exception`), and label breakdown: OFF=5,147, TAG=3,427, CG=1,553.

4. **Existing Baseline GCN Model:**
   - Architecture: 2-layer `GCNConv` (in_channels=5, hidden_channels=64, num_classes=3: 0=OFF, 1=TAG, 2=CG).
   - Node Features (5 dimensions): `[degree, hosted_tags, x, y, slot_fraction]`.
   - Checkpoint: `core/generate_greedy/best_large_gcn_model.pt` (trained on `large_dataset.pt`).
   - Baseline Performance on 75 test graphs:
     - Accuracy: **~55.37%**
     - Macro-F1: **~0.5186**
     - Per-class imbalance: OFF dominates (~50%), TAG (~33%), CG (~15%).
     - Single-graph inference on `synth_0099`: Accuracy 53.33%, predicted 18 TAG actions for a graph with only 13 tags (+5 over-interrogation error), and uncoordinated carrier generator actions.

5. **Existing Visualization State:**
   - Previously only generated static 2D matplotlib images (`current_gnn_prediction.png` and `gnn_prediction_visualization.png`).
   - **No interactive web application or interactive UI was present in the codebase.**

---

## 3. Analysis of Baseline Limitations & Root Causes

A scientific audit of the baseline pipeline reveals several critical issues:
1. **Dataset Scale & Diversity Limitations:**
   - 500 graphs with maximum 12 nodes is relatively small for learning multi-hop carrier interference constraints across diverse network topologies.
   - Range of node counts (4 to 12) and tags (2 to 14) did not encompass larger or denser IoT deployments.
2. **Feature Engineering Deficits:**
   - Active nodes that do NOT host any tags were frequently mispredicted as `TAG` interrogators because the baseline GCN only received unnormalized raw features without explicit indicator flags (`has_tags`, `neighbor_hosts_count`, normalized degrees).
   - Cartesian $(x, y)$ coordinates vary significantly across random seeds and do not encode relational wireless topology as effectively as graph-theoretic metrics.
3. **Model Capacity & Optimization:**
   - A 2-layer GCN has a receptive field of only 2 hops. In carrier scheduling, carrier generators can create destructive interference across 3 hops.
   - Absence of residual connections, layer normalization, or advanced regularization caused gradient attenuation and suboptimal feature representations.
   - Standard Cross-Entropy with static inverse frequency weights led to high variance in predicting minority class `CG`.
4. **Lack of Physical Constraint Repair / Post-Processing:**
   - The baseline evaluated raw argmax logits slot-by-slot without verifying whether predicted `TAG` nodes actually hosted unserved tags or whether every `TAG` had exactly one active `CG` neighbor.

---

## 4. Execution Plan & Target Deliverables

### Part A: Dataset Expansion Pipeline (`src/dataset_pipeline.py`)
- Build a modular, robust dataset generation pipeline.
- Start with a pilot batch of 50 graphs to validate reference solver and invariants.
- Scale up to generate **2,500 additional valid graphs**, systematically varying:
  - Node counts: 4 to 25
  - Tag counts: 2 to 30
  - Topologies: Geometric ($r \in [0.4, 0.9]$), Lattice (sides 2 to 5), Random Erdos-Renyi ($p \in [0.35, 0.8]$), Realistic Geometric (path loss side 60 to 150)
  - Carrier thresholds: 0, 15, 20, 25, 30, 35 dB
  - Tag-to-host distributions: uniform, concentrated, sparse
- Complete dataset quality checks: edge indices, node feature ranges, schedule invariant (`(schedule == 1).sum() == num_tags`), reference solver status, duplicate detection via graph hash / isomorphism invariants.
- Prevent data leakage: Graph-level train (70%), validation (15%), test (15%) splits strictly preserved.
- Output artifacts:
  - `data/additional_graphs.pt`
  - `data/expanded_dataset.pt` (combining or standalone expanded)
  - `outputs/expanded_dataset_summary.json`
  - `outputs/expanded_dataset_failures.json`

### Part B & C: Interactive UI & Inference Pipeline (`app.py`, `src/`)
- Streamlit web application providing a full-featured dashboard:
  1. Main Dashboard with network metrics, status, and model selector.
  2. Dynamic Plotly graph with spring layout, interactive hover details (Node ID, features, hosted tags, predicted action, final schedule, carrier assignments), zoom, pan, and full color legend.
  3. Interactive Scheduling Timeline (slots vs nodes/tags). Clicking a slot dynamically highlights and colors the network topology in real time.
  4. View modes: Original Topology, Raw GNN Predictions, Final Constraint-Validated Schedule, Selected Slot View, and Baseline Comparison.
  5. Detailed Slot-by-Slot Table and CSV/JSON export buttons.
  6. Real Performance Charts driven by saved metrics.
- Clean pipeline separating dataset processing, model inference, schedule repair/validation, and UI.

### Part D: Model Improvement & Fair Comparison
- Implement both the Baseline GCN and an Improved GCN (Residual GCN with LayerNorm, expanded hop receptive field, and balanced loss).
- Train and evaluate under identical held-out test splits.
- Generate `gnn_training_history.json`, `gnn_test_metrics.json`, and `gnn_model_comparison.csv`.

### Part E & F: Testing & Documentation
- Comprehensive automated test suite in `tests/`:
  - `test_dataset_pipeline.py`: Validates schema, shapes, invariants, and failure logging.
  - `test_inference.py`: Validates model loading, inference shapes, and outputs.
  - `test_schedule_validation.py`: Validates independent constraint checker and repair logic.
  - `test_visualization_data.py`: Validates Plotly graph construction and timeline data formats.
- Final documentation in `FINAL_RESULTS.md` and `README.md`.

