"""Track B — 0-Code Multi-Topology Sweep & Honest Engineering Effort Audit.

Proves the "构图快" (fast topology authoring & sweeping) dimension:
  1. Starting from ONE unified generic 3-block (420D) -> 2-head task contract,
     programmatically generates and compiles 7 radically different ``.graph.json``
     architectures (Linear, ResMLP, Stateful GRU, Streaming CausalTCN,
     BidirCNN+CrossAttn, Looped Reasoner R=4, Sparse Micro-MoE 8E/K2), timing
     validate -> compile + AVX2 budget solve -> build -> ONNX export ->
     ``DecisionRunner`` strict parity verification (0 lines of custom ``nn.Module``).
  2. Executes BOTH a real, minimal-but-complete standalone hand-written PyTorch
     pipeline (``ref_handwritten_pytorch.py``) and its declarative ``expert-shell``
     counterpart (``ref_expertshell_declarative.py``), then programmatically audits
     exact LOC, ``nn.Module`` count, manual tensor shape/slicing surface, and
     per-section boilerplate via Python's ``ast`` and ``tokenize`` modules.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import tokenize
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from _common import (  # noqa: E402
    ARTIFACTS_DIR,
    GRAPHS_DIR,
    SRC_DIR,
    collect_system_metadata,
    ensure_dirs,
    make_realistic_sample,
    write_json,
)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ==============================================================================
# Unified Generic Multimodal Task Contract (420D -> action[4] + control[2])
# ==============================================================================


def _shared_sensor_nodes() -> list[dict[str, Any]]:
    return [
        {
            "id": "s_spatial",
            "type": "state_block",
            "title": "2D Spatial Grid (3x8x16)",
            "x": 40.0,
            "y": 60.0,
            "params": {
                "block_name": "spatial_map",
                "dim": 384,
                "description": "3-channel 8x16 2D spatial sensor grid (occupancy, velocity, target)",
            },
        },
        {
            "id": "s_telemetry",
            "type": "state_block",
            "title": "Temporal Telemetry (24D)",
            "x": 40.0,
            "y": 280.0,
            "params": {
                "block_name": "temporal_telemetry",
                "dim": 24,
                "description": "Continuous agent kinematics, pose, and sensor telemetry",
            },
        },
        {
            "id": "s_context",
            "type": "state_block",
            "title": "Context & Regime (12D)",
            "x": 40.0,
            "y": 500.0,
            "params": {
                "block_name": "context_scalars",
                "dim": 12,
                "description": "Task scalars (8D) + 4-mode operating regime one-hot (last 4D)",
            },
        },
    ]


def _shared_runtime_nodes(x_head: float, *, probabilistic: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    action_params: dict[str, Any] = {
        "head_name": "action",
        "dim": 4,
        "class_names": "idle,advance,evade,interact",
        "loss": "auto",
        "loss_weight": 1.0,
    }
    control_params: dict[str, Any] = {
        "head_name": "control",
        "dim": 2,
        "range_lo": -1.0,
        "range_hi": 1.0,
        "bound_mode": "sigmoid",
        "loss_weight": 1.0,
    }
    if probabilistic:
        action_params.update(
            {
                "uncertainty_mode": "evidential",
                "density_gate": True,
                "abstain_vacuity_max": 0.65,
            }
        )
        control_params.update(
            {
                "bound_mode": "soft_clamp",
                "distribution": "mdn_student_t",
                "mdn_components": 4,
                "mdn_sigma_min": 0.002,
                "mdn_decode": "mean",
            }
        )

    nodes = [
        {
            "id": "head_action",
            "type": "head_categorical",
            "title": "Evidential Action Head (4)" if probabilistic else "Action Policy Head (4)",
            "x": x_head,
            "y": 140.0,
            "params": action_params,
        },
        {
            "id": "head_control",
            "type": "head_continuous",
            "title": "Student-t MDN Control (2D)" if probabilistic else "Continuous Control (2D)",
            "x": x_head,
            "y": 380.0,
            "params": control_params,
        },
        {
            "id": "selector_1",
            "type": "action_selector",
            "title": "Action Selector",
            "x": x_head + 320.0,
            "y": 180.0,
            "params": {"policy_head": "action", "temperature": 0.0, "use_legal_mask": True},
        },
        {
            "id": "sink_1",
            "type": "action_sink",
            "title": "Agent Controller Sink",
            "x": x_head + 640.0,
            "y": 180.0,
            "params": {"sink_kind": "callback", "target_label": "Unified Controller"},
        },
        {
            "id": "dataset_1",
            "type": "dataset_source",
            "title": "Unified Task Dataset",
            "x": x_head,
            "y": 600.0,
            "params": {"data_path": "", "use_synthetic": True, "synthetic_samples": 360},
        },
        {
            "id": "trainer_1",
            "type": "trainer",
            "title": "Trainer & ONNX Exporter",
            "x": x_head + 320.0,
            "y": 500.0,
            "params": {
                "epochs": 25,
                "batch_size": 64,
                "lr": 0.002,
                "optimizer": "adamw",
                "scheduler": "cosine",
                "patience": 8,
                "seed": 42,
                "out_dir": "",
            },
        },
    ]
    edges = [
        {"id": "e_act_sel", "source": "head_action", "source_port": "head", "target": "selector_1", "target_port": "heads"},
        {"id": "e_ctrl_sel", "source": "head_control", "source_port": "head", "target": "selector_1", "target_port": "heads"},
        {"id": "e_sel_sink", "source": "selector_1", "source_port": "action", "target": "sink_1", "target_port": "action"},
        {"id": "e_act_tr", "source": "head_action", "source_port": "head", "target": "trainer_1", "target_port": "heads"},
        {"id": "e_ctrl_tr", "source": "head_control", "source_port": "head", "target": "trainer_1", "target_port": "heads"},
        {"id": "e_ds_tr", "source": "dataset_1", "source_port": "dataset", "target": "trainer_1", "target_port": "dataset"},
    ]
    return nodes, edges


def _build_flat_sweep_graph(
    *,
    name: str,
    description: str,
    backbone_params: dict[str, Any],
    temporal_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    nodes = _shared_sensor_nodes()
    edges: list[dict[str, Any]] = [
        {"id": "e_sp_pack", "source": "s_spatial", "source_port": "block", "target": "packer_1", "target_port": "blocks"},
        {"id": "e_te_pack", "source": "s_telemetry", "source_port": "block", "target": "packer_1", "target_port": "blocks"},
        {"id": "e_cx_pack", "source": "s_context", "source_port": "block", "target": "packer_1", "target_port": "blocks"},
    ]
    nodes.append(
        {
            "id": "packer_1",
            "type": "block_packer",
            "title": "Block Packer (420D)",
            "x": 360.0,
            "y": 260.0,
            "params": {"order_override": "spatial_map,temporal_telemetry,context_scalars"},
        }
    )
    nodes.append(
        {
            "id": "preprocess_1",
            "type": "preprocess",
            "title": "Baked Z-Score",
            "x": 660.0,
            "y": 260.0,
            "params": {"kind": "zscore", "clip": 8.0, "mask_indices": ""},
        }
    )
    edges.append({"id": "e_pack_prep", "source": "packer_1", "source_port": "features", "target": "preprocess_1", "target_port": "features"})

    cur_src = "preprocess_1"
    next_x = 960.0
    if temporal_params is not None:
        nodes.append(
            {
                "id": "temporal_1",
                "type": "temporal",
                "title": f"Temporal ({temporal_params['mode']})",
                "x": next_x,
                "y": 260.0,
                "params": temporal_params,
            }
        )
        edges.append({"id": "e_prep_temp", "source": cur_src, "source_port": "features", "target": "temporal_1", "target_port": "features"})
        cur_src = "temporal_1"
        next_x += 300.0

    nodes.append(
        {
            "id": "backbone_1",
            "type": "backbone",
            "title": f"Backbone ({backbone_params['arch']})",
            "x": next_x,
            "y": 260.0,
            "params": backbone_params,
        }
    )
    edges.append({"id": "e_feat_back", "source": cur_src, "source_port": "features", "target": "backbone_1", "target_port": "features"})

    rt_nodes, rt_edges = _shared_runtime_nodes(next_x + 320.0, probabilistic=False)
    nodes.extend(rt_nodes)
    edges.extend(rt_edges)
    edges.extend(
        [
            {"id": "e_back_act", "source": "backbone_1", "source_port": "trunk", "target": "head_action", "target_port": "trunk"},
            {"id": "e_back_ctrl", "source": "backbone_1", "source_port": "trunk", "target": "head_control", "target_port": "trunk"},
        ]
    )
    return {"schema_version": 1, "name": name, "description": description, "nodes": nodes, "edges": edges}


def _build_v3_sweep_graph(
    *,
    name: str,
    description: str,
    extra_stage_node: dict[str, Any] | None = None,
) -> dict[str, Any]:
    nodes = _shared_sensor_nodes()
    nodes.extend(
        [
            {
                "id": "exp_spatial_cnn",
                "type": "bidir_cnn",
                "title": "Bidir Multi-Scale CNN (3x8x16)",
                "x": 420.0,
                "y": 60.0,
                "params": {
                    "expert_name": "spatial_cnn",
                    "in_channels": 3,
                    "grid_h": 8,
                    "grid_w": 16,
                    "num_stages": 3,
                    "base_channels": 16,
                    "bidirectional": True,
                    "spatial_attention": True,
                    "token_dim": 48,
                    "target_params": 0,
                    "dropout": 0.1,
                },
            },
            {
                "id": "exp_telemetry",
                "type": "backbone",
                "title": "Telemetry SwiGLU Leaf (48D)",
                "x": 420.0,
                "y": 280.0,
                "params": {
                    "arch": "swiglu_res",
                    "target_params": 0,
                    "num_layers": 2,
                    "hidden_dim": 48,
                    "token_dim": 48,
                    "activation": "gelu",
                    "norm": "layernorm",
                    "dropout": 0.1,
                    "l2": 0.001,
                    "aux_head": "none",
                },
            },
            {
                "id": "exp_context",
                "type": "backbone",
                "title": "Context ResMLP Leaf (32D)",
                "x": 420.0,
                "y": 500.0,
                "params": {
                    "arch": "resmlp",
                    "target_params": 0,
                    "num_layers": 1,
                    "hidden_dim": 32,
                    "token_dim": 32,
                    "activation": "gelu",
                    "norm": "layernorm",
                    "dropout": 0.1,
                    "l2": 0.001,
                    "aux_head": "none",
                },
            },
            {
                "id": "conv_1",
                "type": "attention_converge",
                "title": "Cross-Expert Attention Convergence",
                "x": 860.0,
                "y": 260.0,
                "params": {
                    "stage_name": "cross_modal_converge",
                    "num_layers": 1,
                    "num_heads": 4,
                    "token_dim": 48,
                    "out_dim": 64,
                    "ffn_mult": 2.0,
                    "routing_mode": "attention_gate",
                    "modality_dropout": 0.15,
                    "dropout": 0.1,
                },
            },
        ]
    )
    edges: list[dict[str, Any]] = [
        {"id": "e_sp_cnn", "source": "s_spatial", "source_port": "block", "target": "exp_spatial_cnn", "target_port": "image_grid"},
        {"id": "e_te_leaf", "source": "s_telemetry", "source_port": "block", "target": "exp_telemetry", "target_port": "block"},
        {"id": "e_cx_leaf", "source": "s_context", "source_port": "block", "target": "exp_context", "target_port": "block"},
        {"id": "e_cnn_conv", "source": "exp_spatial_cnn", "source_port": "token", "target": "conv_1", "target_port": "tokens"},
        {"id": "e_te_conv", "source": "exp_telemetry", "source_port": "token", "target": "conv_1", "target_port": "tokens"},
        {"id": "e_cx_conv", "source": "exp_context", "source_port": "token", "target": "conv_1", "target_port": "tokens"},
    ]

    trunk_src = "conv_1"
    head_x = 1280.0
    if extra_stage_node is not None:
        nodes.append(extra_stage_node)
        stage_id = str(extra_stage_node["id"])
        edges.append({"id": f"e_conv_{stage_id}", "source": "conv_1", "source_port": "trunk", "target": stage_id, "target_port": "trunk"})
        trunk_src = stage_id
        head_x = 1660.0

    rt_nodes, rt_edges = _shared_runtime_nodes(head_x, probabilistic=True)
    nodes.extend(rt_nodes)
    edges.extend(rt_edges)
    edges.extend(
        [
            {"id": "e_trunk_act", "source": trunk_src, "source_port": "trunk", "target": "head_action", "target_port": "trunk"},
            {"id": "e_trunk_ctrl", "source": trunk_src, "source_port": "trunk", "target": "head_control", "target_port": "trunk"},
        ]
    )
    return {"schema_version": 1, "name": name, "description": description, "nodes": nodes, "edges": edges}


def generate_all_sweep_graphs() -> list[dict[str, Any]]:
    """Create & save all 7 same-task sweep ``.graph.json`` files under ``graphs/``."""
    ensure_dirs()
    defs: list[tuple[str, str, dict[str, Any]]] = [
        (
            "sweep_01_linear",
            "1. Linear Baseline",
            _build_flat_sweep_graph(
                name="sweep_01_linear",
                description="Same-task Sweep #1: Direct linear baseline on unified 420D 3-block multimodal contract.",
                backbone_params={
                    "arch": "linear",
                    "target_params": 0,
                    "num_layers": 0,
                    "activation": "gelu",
                    "norm": "none",
                    "dropout": 0.0,
                    "l2": 0.0001,
                },
            ),
        ),
        (
            "sweep_02_resmlp",
            "2. Pre-LN ResMLP (AVX2 Budget)",
            _build_flat_sweep_graph(
                name="sweep_02_resmlp",
                description="Same-task Sweep #2: Pre-LN ResMLP with automatic AVX2 width-aligned 80K parameter budget solver.",
                backbone_params={
                    "arch": "resmlp",
                    "target_params": 80000,
                    "num_layers": 2,
                    "activation": "gelu",
                    "norm": "layernorm",
                    "dropout": 0.05,
                    "l2": 0.0001,
                },
            ),
        ),
        (
            "sweep_03_gru",
            "3. Stateful GRU (h_in/h_out)",
            _build_flat_sweep_graph(
                name="sweep_03_gru",
                description="Same-task Sweep #3: Stateful GRU recurrent memory with explicit ONNX h_in -> h_out state ports.",
                temporal_params={"mode": "gru", "stack_frames": 4, "gru_hidden_dim": 64, "gru_layers": 1},
                backbone_params={
                    "arch": "resmlp",
                    "target_params": 100000,
                    "num_layers": 2,
                    "activation": "gelu",
                    "norm": "layernorm",
                    "dropout": 0.05,
                    "l2": 0.0001,
                },
            ),
        ),
        (
            "sweep_04_causal_tcn",
            "4. Streaming CausalTCN (cache)",
            _build_flat_sweep_graph(
                name="sweep_04_causal_tcn",
                description="Same-task Sweep #4: Dilated streaming CausalTCN with explicit ONNX cache_in -> cache_out ring cache.",
                temporal_params={
                    "mode": "causal_tcn",
                    "stack_frames": 4,
                    "gru_hidden_dim": 64,
                    "gru_layers": 1,
                    "tcn_channels": 48,
                    "tcn_layers": 3,
                    "tcn_kernel_size": 3,
                },
                backbone_params={
                    "arch": "resmlp",
                    "target_params": 100000,
                    "num_layers": 2,
                    "activation": "gelu",
                    "norm": "layernorm",
                    "dropout": 0.05,
                    "l2": 0.0001,
                },
            ),
        ),
        (
            "sweep_05_bidir_cnn_xattn",
            "5. BidirCNN + CrossAttn + Evid/MDN",
            _build_v3_sweep_graph(
                name="sweep_05_bidir_cnn_xattn",
                description=(
                    "Same-task Sweep #5: Bidirectional Multi-Scale 2D CNN + Tabular Leaves + "
                    "Cross-Expert Attention + Density-Aware Evidential + Student-t MDN."
                ),
            ),
        ),
        (
            "sweep_06_looped_reasoner_r4",
            "6. Looped Reasoner (R=4, PonderNet)",
            _build_v3_sweep_graph(
                name="sweep_06_looped_reasoner_r4",
                description=(
                    "Same-task Sweep #6: Weight-tied R=4 Looped Latent Reasoner with gated input injection "
                    "and PonderNet differentiable adaptive halting."
                ),
                extra_stage_node={
                    "id": "looped_core",
                    "type": "backbone",
                    "title": "Looped Latent Reasoner (96D x4R)",
                    "x": 1260.0,
                    "y": 260.0,
                    "params": {
                        "arch": "swiglu_res",
                        "target_params": 0,
                        "num_layers": 1,
                        "hidden_dim": 96,
                        "token_dim": 64,
                        "ffn_mult": 2.5,
                        "activation": "gelu",
                        "norm": "layernorm",
                        "dropout": 0.1,
                        "l2": 0.001,
                        "loop_steps": 4,
                        "adaptive_halting": True,
                        "ponder_prior": 0.25,
                        "ponder_kl_weight": 0.02,
                        "input_injection": True,
                        "moe_experts": 0,
                    },
                },
            ),
        ),
        (
            "sweep_07_sparse_micro_moe",
            "7. Sparse Micro-MoE (8E/K2, R=2)",
            _build_v3_sweep_graph(
                name="sweep_07_sparse_micro_moe",
                description=(
                    "Same-task Sweep #7: Domain-routed Sparse Micro-MoE (1 Shared + 8 Routed Experts, "
                    "Top-K=2, 4 Regimes, R=2 Looped) with static ONNX TopK+Gather+BMM dispatch."
                ),
                extra_stage_node={
                    "id": "moe_core",
                    "type": "backbone",
                    "title": "Sparse Micro-MoE (8E/K2 x2R)",
                    "x": 1260.0,
                    "y": 260.0,
                    "params": {
                        "arch": "swiglu_res",
                        "target_params": 0,
                        "num_layers": 1,
                        "hidden_dim": 96,
                        "token_dim": 64,
                        "ffn_mult": 2.0,
                        "activation": "gelu",
                        "norm": "layernorm",
                        "dropout": 0.1,
                        "l2": 0.001,
                        "loop_steps": 2,
                        "adaptive_halting": True,
                        "ponder_prior": 0.35,
                        "ponder_kl_weight": 0.01,
                        "input_injection": True,
                        "moe_experts": 8,
                        "moe_top_k": 2,
                        "moe_routing_mode": "domain_routed",
                        "moe_num_domains": 4,
                        "moe_domain_block": "context_scalars",
                        "moe_domain_slice_offset": -4,
                        "moe_expert_ffn_mult": 2.0,
                        "moe_aux_weight": 0.01,
                    },
                },
            ),
        ),
    ]

    entries: list[dict[str, Any]] = []
    for gid, label, graph_dict in defs:
        path = GRAPHS_DIR / f"{gid}.graph.json"
        write_json(path, graph_dict)
        entries.append({"id": gid, "label": label, "path": path, "graph": graph_dict})
    return entries


# ==============================================================================
# Track B.1 — 7-Topology Instant Sweep Execution & Timing
# ==============================================================================


def run_topology_sweep(*, seed: int = 42, verbose: bool = True) -> dict[str, Any]:
    import numpy as np
    import torch
    from expertshell.artifact import save_artifact
    from expertshell.data_contract import fit_preprocess_stats
    from expertshell.graph.compiler import compile_graph
    from expertshell.graph.validator import validate_graph
    from expertshell.model import build_model
    from expertshell.runtime import DecisionRunner

    entries = generate_all_sweep_graphs()
    out_root = ARTIFACTS_DIR / "sweep"
    out_root.mkdir(parents=True, exist_ok=True)

    # Shared calibration batch on the unified 420D 3-block input contract
    rng = np.random.default_rng(seed)
    x_shared = rng.normal(0.0, 0.5, size=(32, 420)).astype(np.float32)
    x_shared[:, :384] = np.clip(x_shared[:, :384], -1.0, 1.0)
    # Valid 4-regime one-hot in last 4 dims of context_scalars [416:420]
    x_shared[:, 416:420] = 0.0
    for i in range(len(x_shared)):
        x_shared[i, 416 + (i % 4)] = 1.0

    rows: list[dict[str, Any]] = []
    t_sweep_start = time.perf_counter()

    for idx, entry in enumerate(entries, start=1):
        gid = entry["id"]
        graph_dict = entry["graph"]
        art_dir = out_root / gid

        # 1. Validate Graph
        t0 = time.perf_counter()
        val = validate_graph(graph_dict)
        t_val_ms = (time.perf_counter() - t0) * 1000.0
        if not val["valid"]:
            raise RuntimeError(f"Sweep graph {gid} failed validation: {val['errors']}")

        # 2. Compile + AVX2 Budget Solve + Baked Z-Score Calibration
        t0 = time.perf_counter()
        compiled = compile_graph(graph_dict)
        spec = compiled.spec
        if not spec.preprocess_rules:
            spec.preprocess_rules = [{"mode": "zscore"}]
        spec = fit_preprocess_stats(x_shared, spec)
        t_compile_ms = (time.perf_counter() - t0) * 1000.0

        # 3. Instantiate Model
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        model = build_model(spec)
        model.eval()
        if hasattr(model, "head_modules") and hasattr(model, "encode_trunk"):
            with torch.inference_mode():
                trunk_cal, _ = model.encode_trunk(torch.from_numpy(x_shared))
                x_dist_cal = model.compute_input_norm_dist(torch.from_numpy(x_shared))
                for hname, hmod in model.head_modules.items():
                    if getattr(model, "head_modes", {}).get(hname) == "evidential":
                        hmod.fit_latent_density(trunk_cal, x_dist_cal)
        t_build_ms = (time.perf_counter() - t0) * 1000.0

        # 4. Export ONNX Artifact
        t0 = time.perf_counter()
        res = save_artifact(model, art_dir, sample_x=x_shared[:4], verify_onnx=False)
        if res["onnx"] != "ok":
            raise RuntimeError(f"Sweep graph {gid} ONNX export failed: {res['onnx']}")
        t_export_ms = (time.perf_counter() - t0) * 1000.0

        # 5. Strict DecisionRunner Parity Check (including 5-step stateful rollout + named-block act())
        t0 = time.perf_counter()
        runner = DecisionRunner(art_dir, cpu_threads=2)
        is_v3 = not hasattr(model, "apply_predict_activations")
        max_diff = 0.0
        if spec.is_stateful:
            h_pt = model.init_hidden(1)
            runner.reset()
            for step_i in range(5):
                x_t = x_shared[step_i]
                with torch.inference_mode():
                    raw, h_pt = model(torch.from_numpy(x_t[None, :]), h_in=h_pt, return_state=True)
                    pt_act = model.apply_predict_activations(raw)
                ox_out = runner.step(x_t)
                for hname in spec.head_names:
                    max_diff = max(max_diff, float(np.max(np.abs(pt_act[hname].numpy()[0] - ox_out[hname]))))
                assert runner._gru_h is not None and h_pt is not None
                max_diff = max(max_diff, float(np.max(np.abs(h_pt.numpy() - runner._gru_h))))
        else:
            for row_i in range(4):
                x_i = x_shared[row_i]
                with torch.inference_mode():
                    pt_out = model(torch.from_numpy(x_i[None, :])) if is_v3 else model.apply_predict_activations(model(torch.from_numpy(x_i[None, :])))
                ox_out = runner.step(x_i)
                for hname in spec.head_names:
                    max_diff = max(max_diff, float(np.max(np.abs(pt_out[hname].numpy()[0] - ox_out[hname]))))

        # Verify named-block structured decoding works identically across all 7 topologies!
        runner.reset()
        dec = runner.act(
            {
                "spatial_map": x_shared[0, :384],
                "temporal_telemetry": x_shared[0, 384:408],
                "context_scalars": x_shared[0, 408:420],
            }
        )
        assert "action" in dec["heads"] and "control" in dec["heads"]
        t_parity_ms = (time.perf_counter() - t0) * 1000.0

        if max_diff > 1e-4:
            raise AssertionError(f"Sweep graph {gid} parity failed: max_abs_diff={max_diff:.6g}")

        total_params = int(model.count_parameters())
        active_params = (
            int(model.count_active_parameters()) if hasattr(model, "count_active_parameters") else total_params
        )
        onnx_kb = round((art_dir / "model.onnx").stat().st_size / 1024.0, 2)
        solved_width = int(spec.hidden[0]) if spec.hidden else 0
        avx2_aligned = bool(solved_width == 0 or (solved_width % 8 == 0))
        total_ms = t_val_ms + t_compile_ms + t_build_ms + t_export_ms + t_parity_ms

        row = {
            "id": gid,
            "label": entry["label"],
            "graph_file": entry["path"].name,
            "nodes": len(graph_dict["nodes"]),
            "edges": len(graph_dict["edges"]),
            "temporal_mode": str(spec.temporal_mode),
            "total_params": total_params,
            "active_params": active_params,
            "solved_hidden_width": solved_width,
            "avx2_width_aligned": avx2_aligned,
            "onnx_size_kb": onnx_kb,
            "validate_ms": round(t_val_ms, 2),
            "compile_solve_ms": round(t_compile_ms, 2),
            "build_ms": round(t_build_ms, 2),
            "export_ms": round(t_export_ms, 2),
            "parity_ms": round(t_parity_ms, 2),
            "total_ms": round(total_ms, 2),
            "max_abs_diff": float(f"{max_diff:.3e}"),
            "parity_ok": True,
            "custom_nn_module_loc": 0,
        }
        rows.append(row)
        if verbose:
            print(
                f"[Track B Sweep {idx}/{len(entries)}] {entry['label']:36s} | "
                f"params={total_params:9,d} (act={active_params:9,d}) | "
                f"total={total_ms:6.1f}ms | parity={max_diff:.2e} | 0 custom nn.Module",
                flush=True,
            )

    sweep_wall_ms = round((time.perf_counter() - t_sweep_start) * 1000.0, 2)
    return {
        "unified_task_contract": {
            "input_blocks": [
                {"name": "spatial_map", "dim": 384, "shape": "3x8x16"},
                {"name": "temporal_telemetry", "dim": 24},
                {"name": "context_scalars", "dim": 12},
            ],
            "total_input_dim": 420,
            "heads": ["action (4-class)", "control (2D continuous [-1, 1])"],
        },
        "topologies_count": len(rows),
        "all_valid": True,
        "all_parity_ok": all(r["parity_ok"] for r in rows),
        "worst_max_abs_diff": float(f"{max(r['max_abs_diff'] for r in rows):.3e}"),
        "total_sweep_wall_ms": sweep_wall_ms,
        "total_custom_nn_module_loc": 0,
        "topologies": rows,
    }


# ==============================================================================
# Track B.2 — Honest AST & Tokenizer Audit of Hand-Written vs Declarative
# ==============================================================================

_SHAPE_METHODS = {
    "view",
    "reshape",
    "transpose",
    "permute",
    "cat",
    "stack",
    "chunk",
    "split",
    "unsqueeze",
    "squeeze",
    "expand",
    "contiguous",
    "interpolate",
    "repeat",
    "concatenate",
}


def audit_python_file(path: Path) -> dict[str, Any]:
    """Programmatically count physical lines, non-comment code LOC, nn.Module classes, and shape ops."""
    src = path.read_text(encoding="utf-8")
    phys_lines = src.splitlines()
    total_physical_lines = len(phys_lines)

    # Count pure code lines (excluding blank lines, pure comment lines, and module/class/func docstrings)
    code_line_nos: set[int] = set()
    docstring_lines: set[int] = set()
    tree = ast.parse(src, filename=str(path))

    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ds = node.body[0]
                for ln in range(ds.lineno, (ds.end_lineno or ds.lineno) + 1):
                    docstring_lines.add(ln)

    skip_tok_types = {
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.COMMENT,
        tokenize.ENDMARKER,
        tokenize.ENCODING,
    }
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type not in skip_tok_types:
            for ln in range(tok.start[0], tok.end[0] + 1):
                if ln not in docstring_lines:
                    code_line_nos.add(ln)

    # AST failure-surface & structural audit
    nn_module_classes: list[str] = []
    other_classes: list[str] = []
    func_defs = 0
    shape_call_ops = 0
    slice_subscripts = 0
    manual_buffers = 0
    onnx_export_calls = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            base_names = []
            for b in node.bases:
                if isinstance(b, ast.Attribute):
                    base_names.append(b.attr)
                elif isinstance(b, ast.Name):
                    base_names.append(b.id)
            if "Module" in base_names:
                nn_module_classes.append(node.name)
            else:
                other_classes.append(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_defs += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in _SHAPE_METHODS:
                    shape_call_ops += 1
                elif node.func.attr == "register_buffer":
                    manual_buffers += 1
                elif node.func.attr == "export":
                    onnx_export_calls += 1
        elif isinstance(node, ast.Slice):
            slice_subscripts += 1

    # Section-by-section code LOC breakdown (for `# SECTION: <name>` markers)
    sections: list[dict[str, Any]] = []
    cur_sec: str | None = None
    sec_lines: dict[str, list[int]] = {}
    for ln_no, line in enumerate(phys_lines, start=1):
        stripped = line.strip()
        if stripped.startswith("# SECTION:"):
            cur_sec = stripped[len("# SECTION:") :].strip()
            sec_lines.setdefault(cur_sec, [])
        elif cur_sec is not None and ln_no in code_line_nos:
            sec_lines[cur_sec].append(ln_no)
    for sec_name, lns in sec_lines.items():
        sections.append({"section": sec_name, "code_loc": len(lns)})

    return {
        "file": path.name,
        "physical_lines": total_physical_lines,
        "code_loc": len(code_line_nos),
        "nn_module_classes": len(nn_module_classes),
        "nn_module_names": nn_module_classes,
        "other_classes": len(other_classes),
        "functions_and_methods": func_defs,
        "manual_shape_ops": shape_call_ops,
        "manual_slice_ops": slice_subscripts,
        "manual_buffers": manual_buffers,
        "onnx_export_calls": onnx_export_calls,
        "sections": sections,
    }


def _run_reference_script(script_path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Reference script {script_path.name} failed (rc={proc.returncode}):\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    data = json.loads(proc.stdout.strip())
    if not data.get("parity_ok"):
        raise AssertionError(f"Reference script {script_path.name} parity failed: {data}")
    return data


def run_engineering_audit(*, verbose: bool = True) -> dict[str, Any]:
    """Execute and AST-audit ``ref_handwritten_pytorch.py`` vs ``ref_expertshell_declarative.py``."""
    handwritten_py = _THIS_DIR / "ref_handwritten_pytorch.py"
    declarative_py = _THIS_DIR / "ref_expertshell_declarative.py"
    graph_json = GRAPHS_DIR / "sweep_05_bidir_cnn_xattn.graph.json"
    if not graph_json.is_file():
        generate_all_sweep_graphs()

    hw_run = _run_reference_script(handwritten_py)
    es_run = _run_reference_script(declarative_py)

    hw_audit = audit_python_file(handwritten_py)
    es_audit = audit_python_file(declarative_py)
    graph_lines = len(graph_json.read_text(encoding="utf-8").splitlines())
    graph_obj = json.loads(graph_json.read_text(encoding="utf-8"))

    loc_reduction = round(hw_audit["code_loc"] / max(1, es_audit["code_loc"]), 2)
    shape_ops_handwritten = hw_audit["manual_shape_ops"] + hw_audit["manual_slice_ops"]
    shape_ops_expertshell = es_audit["manual_shape_ops"] + es_audit["manual_slice_ops"]

    if verbose:
        print(
            f"[Track B Audit] Handwritten PyTorch: {hw_audit['code_loc']} code LOC "
            f"({hw_audit['physical_lines']} phys), {hw_audit['nn_module_classes']} nn.Module classes, "
            f"{shape_ops_handwritten} manual shape/slice ops | parity={hw_run['max_abs_diff']:.2e}",
            flush=True,
        )
        print(
            f"[Track B Audit] expert-shell Declarative: {es_audit['code_loc']} code LOC "
            f"({es_audit['physical_lines']} phys) + {len(graph_obj['nodes'])}-node JSON ({graph_lines} lines), "
            f"{es_audit['nn_module_classes']} nn.Module classes | parity={es_run['max_abs_diff']:.2e} | "
            f"{loc_reduction:.1f}x Python LOC reduction",
            flush=True,
        )

    return {
        "handwritten_pytorch": {
            "audit": hw_audit,
            "execution": hw_run,
            "total_manual_shape_and_slice_ops": shape_ops_handwritten,
        },
        "expertshell_declarative": {
            "audit": es_audit,
            "execution": es_run,
            "graph_file": graph_json.name,
            "graph_nodes": len(graph_obj["nodes"]),
            "graph_edges": len(graph_obj["edges"]),
            "graph_json_lines": graph_lines,
            "total_manual_shape_and_slice_ops": shape_ops_expertshell,
        },
        "comparison": {
            "python_code_loc_ratio": loc_reduction,
            "python_code_loc_saved": hw_audit["code_loc"] - es_audit["code_loc"],
            "python_code_loc_reduction_pct": round(
                100.0 * (1.0 - es_audit["code_loc"] / max(1, hw_audit["code_loc"])), 1
            ),
            "nn_modules_eliminated": hw_audit["nn_module_classes"] - es_audit["nn_module_classes"],
            "shape_slice_ops_eliminated": shape_ops_handwritten - shape_ops_expertshell,
            "manual_buffers_eliminated": hw_audit["manual_buffers"] - es_audit["manual_buffers"],
            "topology_switch_python_changes_handwritten": "Rewrite model + ONNX wrapper + state/decoder (~60-100% of script)",
            "topology_switch_python_changes_expertshell": "0 lines (swap .graph.json or edit node params)",
        },
    }


def run_build_benchmark(*, seed: int = 42, verbose: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    sweep = run_topology_sweep(seed=seed, verbose=verbose)
    audit = run_engineering_audit(verbose=verbose)
    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sweep": sweep,
        "engineering_audit": audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track B: 0-Code Multi-Topology Sweep & Engineering Effort Audit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    report = {
        "system": collect_system_metadata(),
        "track_b": run_build_benchmark(seed=args.seed, verbose=True),
    }
    if args.out is not None:
        write_json(args.out, report)
        print(f"Saved Track B JSON -> {args.out}")


if __name__ == "__main__":
    main()
