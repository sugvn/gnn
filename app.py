"""
app.py

Interactive Dashboard for GNN-Based Scheduling in Batteryless IoT Sensor Networks.
Built with Streamlit, Plotly, NetworkX, and PyTorch Geometric.

Features:
- Dynamic, interactive Plotly network graph with zoom, pan, hover tooltips, and state-based coloring.
- Interactive Gantt scheduling timeline with slot selection dynamically updating the network topology.
- Real GNN model inference (Improved ResGCN vs Baseline GCN).
- Independent combinatorial constraint validation with violation breakdown.
- Comprehensive benchmark comparisons, training history curves, and schedule JSON/CSV exports.
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Suppress matplotlib tempdir warning
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

# Configure paths
APP_DIR = Path(__file__).resolve().parent
SRC_DIR = APP_DIR / "src"
CORE_DIR = APP_DIR / "core" / "generate_greedy"
DATA_DIR = APP_DIR / "data"
OUTPUTS_DIR = APP_DIR / "outputs"

for p in [str(SRC_DIR), str(CORE_DIR), str(APP_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluation import evaluate_dataset_split
from gnn_model import BaselineGCN, ImprovedGCN
from graph_visualization import (
    ACTION_COLORS,
    ACTION_NAMES,
    build_confusion_matrix_figure,
    build_loss_curves_figure,
    build_network_graph_figure,
    build_timeline_figure,
)
from inference import load_gnn_model, run_gnn_inference
from validation import ScheduleValidator

# Streamlit Page Setup
st.set_page_config(
    page_title="GNN Scheduler for Batteryless IoT Networks",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #0D47A1;
        margin-bottom: 0.1rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #455A64;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background-color: #F8F9FA;
        border-radius: 8px;
        padding: 12px;
        border-left: 5px solid #1E88E5;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .badge-valid {
        background-color: #E8F5E9;
        color: #2E7D32;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
    }
    .badge-invalid {
        background-color: #FFEBEE;
        color: #C62828;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset_cached(path_str: str) -> List[Dict[str, Any]]:
    """Loads dataset from disk with caching."""
    p = Path(path_str)
    if not p.exists():
        fallback = CORE_DIR / "large_dataset.pt"
        if fallback.exists():
            return torch.load(fallback, weights_only=False)
        return []
    return torch.load(p, weights_only=False)


@st.cache_resource
def load_model_cached(checkpoint_path_str: str, model_type: str = "improved"):
    """Loads GNN model weights and normalizer with resource caching."""
    return load_gnn_model(checkpoint_path_str, model_type=model_type)


def main():
    st.markdown('<div class="main-title">GNN-Based Scheduling for Batteryless IoT Sensor Networks</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Interactive Graph Optimization & Scheduling Dashboard | Deep Combinatorial Network Coordination</div>',
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # SIDEBAR CONTROLS
    # --------------------------------------------------------------------------
    st.sidebar.header("⚙️ Network & Model Controls")

    # Locate Datasets
    available_datasets = {}
    expanded_path = DATA_DIR / "expanded_dataset.pt"
    additional_path = DATA_DIR / "additional_graphs.pt"
    large_path = CORE_DIR / "large_dataset.pt"

    if expanded_path.exists():
        available_datasets["Expanded Dataset (2,500 graphs)"] = str(expanded_path)
    if additional_path.exists():
        available_datasets["Additional Graphs (2,000 graphs)"] = str(additional_path)
    if large_path.exists():
        available_datasets["Original Dataset (500 graphs)"] = str(large_path)

    if not available_datasets:
        st.error("No dataset artifacts (.pt) found in repository!")
        return

    selected_ds_name = st.sidebar.selectbox("Select Dataset", list(available_datasets.keys()))
    dataset = load_dataset_cached(available_datasets[selected_ds_name])

    if not dataset:
        st.error("Selected dataset is empty!")
        return

    # Select Graph ID
    graph_ids = [s["graph_id"] for s in dataset]
    # Default to a representative test graph like synth_0099 if present
    default_index = 0
    if "synth_0099" in graph_ids:
        default_index = graph_ids.index("synth_0099")
    elif len(graph_ids) > 10:
        default_index = 10

    selected_gid = st.sidebar.selectbox("Select Graph Topology", graph_ids, index=default_index)
    selected_sample = next(s for s in dataset if s["graph_id"] == selected_gid)

    # Model Selection
    model_options = {}
    transformer_ckpt = OUTPUTS_DIR / "best_graph_transformer.pt"
    root_transformer_ckpt = APP_DIR / "best_graph_transformer.pt"
    improved_ckpt = OUTPUTS_DIR / "best_improved_gcn_model.pt"
    root_improved_ckpt = APP_DIR / "best_improved_gcn_model.pt"
    baseline_ckpt = CORE_DIR / "best_large_gcn_model.pt"

    if transformer_ckpt.exists():
        model_options["Graph Transformer (4-Layer 4-Head Transformer-GNN)"] = (str(transformer_ckpt), "graph_transformer")
    elif root_transformer_ckpt.exists():
        model_options["Graph Transformer (4-Layer 4-Head Transformer-GNN)"] = (str(root_transformer_ckpt), "graph_transformer")

    if improved_ckpt.exists():
        model_options["Improved GCN (3-Layer ResGCN + LayerNorm)"] = (str(improved_ckpt), "improved")
    elif root_improved_ckpt.exists():
        model_options["Improved GCN (3-Layer ResGCN + LayerNorm)"] = (str(root_improved_ckpt), "improved")

    if baseline_ckpt.exists():
        model_options["Baseline GCN (2-Layer GCNConv)"] = (str(baseline_ckpt), "baseline")

    if not model_options:
        model_options["Baseline GCN (Untrained)"] = (str(baseline_ckpt), "baseline")

    selected_model_name = st.sidebar.selectbox("Select Scheduling Model", list(model_options.keys()))
    selected_ckpt_path, selected_model_type = model_options[selected_model_name]

    # Visualization Mode
    vis_mode = st.sidebar.radio(
        "Interactive Graph View Mode",
        options=[
            ("repaired", "Final Constraint-Validated Schedule"),
            ("raw_gnn", "Raw GNN Neural Predictions"),
            ("ground_truth", "OR-Tools Ground Truth Reference"),
            ("topology", "Original Topology (Hosts vs Non-Hosts)"),
        ],
        format_func=lambda x: x[1],
        index=0,
    )[0]

    # Time Slot Selection
    num_slots = selected_sample["num_slots"]
    selected_slot = st.sidebar.slider("Select Time Slot", min_value=0, max_value=max(0, num_slots - 1), value=0)

    # --------------------------------------------------------------------------
    # MODEL INFERENCE PIPELINE
    # --------------------------------------------------------------------------
    model_loaded = False
    model_err = None
    try:
        model, norm_mean, norm_std = load_model_cached(selected_ckpt_path, model_type=selected_model_type)
        model_loaded = True
    except Exception as e:
        model_err = str(e)

    if model_loaded:
        inference_res = run_gnn_inference(
            model=model,
            sample=selected_sample,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )
    else:
        st.sidebar.error(f"Failed to load checkpoint: {model_err}")
        # Construct fallback dummy results
        inference_res = {
            "graph_id": selected_gid,
            "num_nodes": selected_sample["num_nodes"],
            "num_tags": selected_sample["num_tags"],
            "actual_slots": num_slots,
            "raw_slots": num_slots,
            "repaired_slots": num_slots,
            "inference_latency_ms": 0.0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "actual_schedule": selected_sample["schedule"].numpy(),
            "raw_predictions": selected_sample["schedule"].numpy(),
            "repaired_schedule": selected_sample["schedule"].numpy(),
            "actual_counts": selected_sample["action_counts"],
            "raw_counts": selected_sample["action_counts"],
            "repaired_counts": selected_sample["action_counts"],
            "raw_validation": {"is_valid": True, "violations_count": 0, "violations": []},
            "repaired_validation": {"is_valid": True, "violations_count": 0, "violations": []},
            "repair_metrics": {"repairs_count": 0, "repairs_log": []},
        }

    # --------------------------------------------------------------------------
    # 1. NETWORK OVERVIEW METRICS
    # --------------------------------------------------------------------------
    st.subheader("1. Network Overview & Graph Metadata")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.metric("IoT Active Nodes", selected_sample["num_nodes"])
    with c2:
        edge_cnt = selected_sample["edge_index"].shape[1] // 2 if selected_sample["edge_index"].ndim == 2 else 0
        st.metric("Wireless Edges", edge_cnt)
    with c3:
        st.metric("Batteryless Tags", selected_sample["num_tags"])
    with c4:
        st.metric("Schedule Slots", inference_res["repaired_slots"])
    with c5:
        st.metric("Topology Type", selected_sample.get("topology_type", "geometric").capitalize())
    with c6:
        val_status = "VALID" if inference_res["repaired_validation"]["is_valid"] else "VIOLATIONS"
        st.metric("Constraint Status", val_status)

    st.markdown("---")

    # --------------------------------------------------------------------------
    # 2. INTERACTIVE IOT GRAPH (PLOTLY)
    # --------------------------------------------------------------------------
    st.subheader("Interactive IoT Graph Visualization")
    st.caption("Dynamic Plotly Canvas with Zoom, Pan, Hover Details, Node Degree, and Role Colors. Updated live per slot.")

    # Legend Display
    leg1, leg2, leg3, leg4 = st.columns(4)
    with leg1:
        st.markdown(f'<span style="color:#1E88E5; font-size:1.2rem;">■</span> <b>TAG Interrogator</b>: Node queries hosted tag', unsafe_allow_html=True)
    with leg2:
        st.markdown(f'<span style="color:#E53935; font-size:1.2rem;">■</span> <b>Carrier Generator (CG)</b>: Emits unmodulated carrier', unsafe_allow_html=True)
    with leg3:
        st.markdown(f'<span style="color:#90A4AE; font-size:1.2rem;">■</span> <b>OFF</b>: Idle / Inactive node', unsafe_allow_html=True)
    with leg4:
        st.markdown(f'<span style="color:#FB8C00; font-size:1.2rem;">■</span> <b>Host Indicator</b>: Node hosting sensor tags', unsafe_allow_html=True)

    plotly_graph = build_network_graph_figure(
        sample=selected_sample,
        mode=vis_mode,
        selected_slot=selected_slot,
        raw_predictions=inference_res["raw_predictions"],
        repaired_schedule=inference_res["repaired_schedule"],
        actual_schedule=inference_res["actual_schedule"],
    )
    st.plotly_chart(plotly_graph, use_container_width=True)

    # --------------------------------------------------------------------------
    # 3. SCHEDULING TIMELINE & GNN PREDICTIONS
    # --------------------------------------------------------------------------
    st.subheader("Scheduling Timeline & Neural Action Map")
    st.caption("Horizontal Axis = Interrogation Time Slots | Vertical Axis = Active IoT Nodes | Color = Scheduled Action")

    tab_repaired, tab_raw, tab_actual = st.tabs([
        "Final Validated Schedule (Repaired)",
        "Raw GNN Neural Predictions",
        "OR-Tools Ground Truth Baseline",
    ])

    with tab_repaired:
        fig_repaired = build_timeline_figure(
            schedule_matrix=inference_res["repaired_schedule"],
            num_nodes=selected_sample["num_nodes"],
            tags=selected_sample["tags"],
            title=f"Final Validated Schedule: {selected_gid}",
        )
        st.plotly_chart(fig_repaired, use_container_width=True)

    with tab_raw:
        fig_raw = build_timeline_figure(
            schedule_matrix=inference_res["raw_predictions"],
            num_nodes=selected_sample["num_nodes"],
            tags=selected_sample["tags"],
            title=f"Raw GNN Output Matrix: {selected_gid}",
        )
        st.plotly_chart(fig_raw, use_container_width=True)

    with tab_actual:
        fig_actual = build_timeline_figure(
            schedule_matrix=inference_res["actual_schedule"],
            num_nodes=selected_sample["num_nodes"],
            tags=selected_sample["tags"],
            title=f"Ground Truth Reference Schedule: {selected_gid}",
        )
        st.plotly_chart(fig_actual, use_container_width=True)

    st.markdown("---")

    # --------------------------------------------------------------------------
    # 4. FINAL SCHEDULING RESULTS & DATA EXPORT
    # --------------------------------------------------------------------------
    st.subheader("4. Final Scheduling Results & Decision Breakdown")

    rc1, rc2, rc3, rc4 = st.columns(4)
    with rc1:
        st.metric("Classification Accuracy", f"{inference_res['accuracy'] * 100.0:.2f}%")
    with rc2:
        st.metric("Macro-F1 Score", f"{inference_res['macro_f1']:.4f}")
    with rc3:
        st.metric("Inference Latency", f"{inference_res['inference_latency_ms']:.2f} ms")
    with rc4:
        st.metric("Adapter Repairs Applied", inference_res["repair_metrics"]["repairs_count"])

    # Detailed Table
    st.markdown("##### Detailed Slot-by-Slot Action Table")
    repaired_mat = inference_res["repaired_schedule"]
    col_names = [f"Slot {s}" for s in range(repaired_mat.shape[0])]
    row_names = [f"Node A{n}" for n in range(selected_sample["num_nodes"])]

    table_data = []
    for n in range(selected_sample["num_nodes"]):
        row = [ACTION_NAMES.get(int(repaired_mat[s, n]), "OFF") for s in range(repaired_mat.shape[0])]
        table_data.append(row)

    schedule_df = pd.DataFrame(table_data, index=row_names, columns=col_names)
    st.dataframe(schedule_df, use_container_width=True)

    # Download controls
    exp_c1, exp_c2 = st.columns(2)
    with exp_c1:
        csv_data = schedule_df.to_csv().encode("utf-8")
        st.download_button(
            label="📥 Download Schedule as CSV",
            data=csv_data,
            file_name=f"{selected_gid}_schedule.csv",
            mime="text/csv",
        )
    with exp_c2:
        json_export = {
            "graph_id": selected_gid,
            "model_type": selected_model_type,
            "repaired_schedule": repaired_mat.tolist(),
            "raw_predictions": inference_res["raw_predictions"].tolist(),
            "validation_report": inference_res["repaired_validation"],
            "repair_log": inference_res["repair_metrics"]["repairs_log"],
        }
        st.download_button(
            label="📥 Download Full Results as JSON",
            data=json.dumps(json_export, indent=2),
            file_name=f"{selected_gid}_inference_results.json",
            mime="application/json",
        )

    st.markdown("---")

    # --------------------------------------------------------------------------
    # 5. CONSTRAINT VALIDATION REPORT
    # --------------------------------------------------------------------------
    st.subheader("5. Independent Constraint Validation")
    raw_val = inference_res["raw_validation"]
    rep_val = inference_res["repaired_validation"]

    vc1, vc2 = st.columns(2)
    with vc1:
        st.markdown("##### Raw GNN Predictions")
        if raw_val["is_valid"]:
            st.success("✅ Raw GNN Predictions Satisfy All Constraints!")
        else:
            st.warning(f"⚠️ Raw GNN has {raw_val['violations_count']} physical violations (Violation Rate: {raw_val['violation_rate']*100:.1f}%)")
            if raw_val["violations"]:
                v_df = pd.DataFrame(raw_val["violations"])
                st.dataframe(v_df[["slot", "node", "type", "message"]].head(6), use_container_width=True)

    with vc2:
        st.markdown("##### Repaired & Validated Schedule")
        if rep_val["is_valid"]:
            st.success("✅ Final Schedule Fully Validated by Independent Checker (0 Violations)!")
            st.markdown(
                f"- **Tag Coverage:** 100.0% ({rep_val['total_tag_actions']}/{rep_val['total_expected_tags']} hosted tags interrogated)\n"
                f"- **Carrier Constraints:** All active TAG interrogators paired with valid Carrier Generators.\n"
                f"- **Half-Duplex:** 100% compliant."
            )
        else:
            st.error(f"❌ Final schedule contains {rep_val['violations_count']} violations.")

    st.markdown("---")

    # --------------------------------------------------------------------------
    # 6. MODEL PERFORMANCE & BENCHMARK CHARTS
    # --------------------------------------------------------------------------
    st.subheader("Model Performance & Fair Benchmarking")

    history_file = OUTPUTS_DIR / "gnn_training_history.json"
    metrics_file = OUTPUTS_DIR / "gnn_test_metrics.json"
    three_comp_csv = OUTPUTS_DIR / "three_model_comparison.csv"
    if not three_comp_csv.exists() and (APP_DIR / "three_model_comparison.csv").exists():
        three_comp_csv = APP_DIR / "three_model_comparison.csv"

    comparison_csv = OUTPUTS_DIR / "gnn_model_comparison.csv"
    if not comparison_csv.exists() and (APP_DIR / "gnn_model_comparison.csv").exists():
        comparison_csv = APP_DIR / "gnn_model_comparison.csv"

    # Select history and metrics based on model selection
    if "Transformer" in selected_model_name:
        history_file = OUTPUTS_DIR / "graph_transformer_training_history.json"
        if not history_file.exists() and (APP_DIR / "graph_transformer_training_history.json").exists():
            history_file = APP_DIR / "graph_transformer_training_history.json"

        metrics_file = OUTPUTS_DIR / "graph_transformer_test_metrics.json"
        if not metrics_file.exists() and (APP_DIR / "graph_transformer_test_metrics.json").exists():
            metrics_file = APP_DIR / "graph_transformer_test_metrics.json"
    else:
        if not history_file.exists() and (APP_DIR / "gnn_training_history.json").exists():
            history_file = APP_DIR / "gnn_training_history.json"
        if not metrics_file.exists() and (APP_DIR / "gnn_test_metrics.json").exists():
            metrics_file = APP_DIR / "gnn_test_metrics.json"

    if three_comp_csv.exists():
        st.markdown("##### Held-Out Test Set Benchmark: Baseline vs Improved GCN vs Graph Transformer")
        comp_df = pd.read_csv(three_comp_csv)
        st.dataframe(comp_df, use_container_width=True)
    elif comparison_csv.exists():
        st.markdown("##### Held-Out Test Set Benchmark: Baseline vs Improved GNN")
        comp_df = pd.read_csv(comparison_csv)
        st.dataframe(comp_df, use_container_width=True)
    else:
        st.info("Evaluation metrics not yet computed. Run training to generate fair comparisons.")

    mc1, mc2 = st.columns(2)
    with mc1:
        if history_file.exists():
            with open(history_file, "r", encoding="utf-8") as f:
                history_data = json.load(f)
            st.plotly_chart(build_loss_curves_figure(history_data), use_container_width=True)
        else:
            st.info("Training history curves: Not evaluated")

    with mc2:
        if metrics_file.exists():
            with open(metrics_file, "r", encoding="utf-8") as f:
                metrics_data = json.load(f)
            if "Transformer" in selected_model_name:
                eval_m = metrics_data.get("graph_transformer", {})
            else:
                eval_m = metrics_data.get("improved_model", {})
            if "confusion_matrix" in eval_m:
                cm_arr = np.array(eval_m["confusion_matrix"])
                st.plotly_chart(build_confusion_matrix_figure(cm_arr), use_container_width=True)
            else:
                st.info("Confusion matrix: Not evaluated")
        else:
            st.info("Confusion matrix: Not evaluated")

    st.markdown("---")

    # --------------------------------------------------------------------------
    # 7. DATASET STATISTICS
    # --------------------------------------------------------------------------
    st.subheader("7. Dataset Scale & Distribution Statistics")
    ds_c1, ds_c2 = st.columns(2)

    with ds_c1:
        summary_file = OUTPUTS_DIR / "expanded_dataset_summary.json"
        if not summary_file.exists() and (APP_DIR / "expanded_dataset_summary.json").exists():
            summary_file = APP_DIR / "expanded_dataset_summary.json"

        if summary_file.exists():
            with open(summary_file, "r", encoding="utf-8") as f:
                d_summary = json.load(f)

            st.markdown(
                f"- **Total Valid Graphs:** `{d_summary.get('total_graphs', len(dataset)):,}`\n"
                f"- **Total IoT Nodes:** `{d_summary.get('total_active_nodes', 0):,}`\n"
                f"- **Total Hosted Tags:** `{d_summary.get('total_hosted_tags', 0):,}`\n"
                f"- **Total Schedule Slots:** `{d_summary.get('total_schedule_slots', 0):,}`\n"
                f"- **Graph-Level Splits:** Train: `{d_summary.get('splits', {}).get('train_graphs_count', 0):,}` | "
                f"Val: `{d_summary.get('splits', {}).get('val_graphs_count', 0):,}` | "
                f"Test: `{d_summary.get('splits', {}).get('test_graphs_count', 0):,}`"
            )
        else:
            st.markdown(f"Loaded dataset containing `{len(dataset)}` graphs.")

    with ds_c2:
        # Class distribution pie chart
        all_actions = {"OFF": 0, "TAG": 0, "CG": 0}
        for s in dataset[:200]:  # fast sample
            for k in all_actions:
                all_actions[k] += s["action_counts"][k]

        pie_fig = px.pie(
            names=list(all_actions.keys()),
            values=list(all_actions.values()),
            title="Class Distribution Across Dataset",
            color=list(all_actions.keys()),
            color_discrete_map={"OFF": "#90A4AE", "TAG": "#1E88E5", "CG": "#E53935"},
            height=280,
        )
        pie_fig.update_layout(margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(pie_fig, use_container_width=True)


if __name__ == "__main__":
    main()

