"""Bidirectional Graph IR <-> ModelSpec compiler, synthetic data generator, and live pipeline runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..data_contract import StandardDataset, validate_dataset
from ..runtime import DecisionRunner, pack_vision_decision_input
from ..sizing import build_data_contract, count_parameters
from ..spec import HeadSpec, ModelSpec, TrainSpec
from .schema import GraphEdge, GraphNode, GraphSpec, resolve_node_params
from .validator import (
    HEAD_NODE_TYPES,
    extract_graph_blueprint,
    resolve_blueprint_to_modelspec,
    resolve_sensor_port_block,
    validate_graph,
)


@dataclass
class CompiledGraph:
    """Result of compiling a validated ``GraphSpec`` into runnable ``expert-shell`` objects."""

    graph: GraphSpec
    spec: ModelSpec
    train_spec: TrainSpec
    data_contract: dict[str, Any]
    validation: dict[str, Any]
    action_config: dict[str, Any]
    dataset_config: dict[str, Any]
    out_dir: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.graph.name,
            "spec": self.spec.to_dict(),
            "train_spec": self.train_spec.to_dict(),
            "data_contract": self.data_contract,
            "validation": self.validation,
            "action_config": self.action_config,
            "dataset_config": self.dataset_config,
            "out_dir": self.out_dir,
        }


def compile_graph(graph: GraphSpec | dict[str, Any]) -> CompiledGraph:
    """Validate and compile a ``GraphSpec`` into ``ModelSpec``, ``TrainSpec``, and runtime configs.

    Raises ``ValueError`` with human-readable diagnostics if validation fails.
    """
    g = graph if isinstance(graph, GraphSpec) else GraphSpec.from_dict(graph)
    validation = validate_graph(g)
    if not validation["valid"]:
        lines = [
            f"[{e.get('code', 'error')}] {e.get('message', '')}"
            + (f" (node={e['node_id']})" if e.get("node_id") else "")
            for e in validation["errors"]
        ]
        raise ValueError("Graph validation failed:\n  - " + "\n  - ".join(lines))

    topo_order: list[str] = validation["topo_order"]
    dummy_errors: list[dict[str, Any]] = []
    dummy_warnings: list[dict[str, Any]] = []
    blueprint, _ = extract_graph_blueprint(g, topo_order, dummy_errors, dummy_warnings)
    spec = resolve_blueprint_to_modelspec(blueprint)

    node_map = g.node_map()

    # Build TrainSpec from trainer node (or defaults)
    trainer_node = next((node_map[nid] for nid in topo_order if node_map[nid].type == "trainer"), None)
    out_dir = ""
    if trainer_node is not None:
        tp = resolve_node_params(trainer_node)
        train_spec = TrainSpec(
            epochs=int(tp["epochs"]),
            batch_size=int(tp["batch_size"]),
            lr=float(tp["lr"]),
            weight_decay=float(spec.l2),
            patience=int(tp["patience"]),
            seed=int(tp["seed"]),
            optimizer=str(tp["optimizer"]),  # type: ignore[arg-type]
            scheduler=str(tp["scheduler"]),  # type: ignore[arg-type]
        )
        out_dir = str(tp.get("out_dir", "") or "")
    else:
        train_spec = TrainSpec(
            epochs=30,
            batch_size=64,
            lr=0.003,
            weight_decay=float(spec.l2),
            patience=10,
            seed=42,
            optimizer="adamw",
            scheduler="cosine",
        )

    # Build dataset_config from dataset_source node (or defaults)
    ds_node = next((node_map[nid] for nid in topo_order if node_map[nid].type == "dataset_source"), None)
    if ds_node is not None:
        dp = resolve_node_params(ds_node)
        dataset_config: dict[str, Any] = {
            "data_path": str(dp.get("data_path", "") or ""),
            "use_synthetic": bool(dp.get("use_synthetic", True)),
            "synthetic_samples": int(dp.get("synthetic_samples", 360)),
        }
    else:
        dataset_config = {
            "data_path": "",
            "use_synthetic": True,
            "synthetic_samples": 360,
        }

    # Build action_config from action_selector + action_sink nodes
    sel_node = next((node_map[nid] for nid in topo_order if node_map[nid].type == "action_selector"), None)
    sink_node = next((node_map[nid] for nid in topo_order if node_map[nid].type == "action_sink"), None)

    default_policy_head = next(
        (hname for hname, hs in spec.resolved_heads.items() if hs.kind == "categorical"),
        spec.head_names[0],
    )
    if sel_node is not None:
        sp = resolve_node_params(sel_node)
        policy_head = str(sp.get("policy_head", "") or default_policy_head)
        if policy_head not in spec.resolved_heads:
            policy_head = default_policy_head
        action_config: dict[str, Any] = {
            "policy_head": policy_head,
            "temperature": float(sp.get("temperature", 0.0)),
            "use_legal_mask": bool(sp.get("use_legal_mask", True)),
        }
    else:
        action_config = {
            "policy_head": default_policy_head,
            "temperature": 0.0,
            "use_legal_mask": True,
        }

    if sink_node is not None:
        skp = resolve_node_params(sink_node)
        action_config["sink_kind"] = str(skp.get("sink_kind", "game_key"))
        action_config["target_label"] = str(skp.get("target_label", "Game Controller"))
    else:
        action_config["sink_kind"] = "callback"
        action_config["target_label"] = "Decision Output"

    data_contract = build_data_contract(spec)

    return CompiledGraph(
        graph=g,
        spec=spec,
        train_spec=train_spec,
        data_contract=data_contract,
        validation=validation,
        action_config=action_config,
        dataset_config=dataset_config,
        out_dir=out_dir,
    )


def spec_to_graph(spec: ModelSpec | dict[str, Any], *, name: str | None = None) -> GraphSpec:
    """Convert any v1 or v2 ``ModelSpec`` into a cleanly laid-out ``GraphSpec``."""
    ms = spec if isinstance(spec, ModelSpec) else ModelSpec.from_dict(spec)
    graph_name = name or ms.name or "imported_decision_model"

    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []

    # ------------------------------------------------------------------
    # Column 0: Sensors (x=60)
    # ------------------------------------------------------------------
    blocks = ms.resolved_blocks
    visual_port_names = {"visual_emb", "spatial_grid", "salience", "roi_box"}
    visual_blocks = [b for b in blocks if b.name in visual_port_names]

    sensor_y = 60.0
    sensor_step_y = 200.0
    block_origin: dict[str, tuple[str, str]] = {}  # block_name -> (node_id, output_port)

    if visual_blocks:
        vis_params: dict[str, Any] = {
            "visual_emb_dim": 0,
            "spatial_grid_dim": 0,
            "include_salience": False,
            "include_roi_box": False,
            "model_path": "",
        }
        for vb in visual_blocks:
            if vb.name == "visual_emb":
                vis_params["visual_emb_dim"] = vb.dim
            elif vb.name == "spatial_grid":
                vis_params["spatial_grid_dim"] = vb.dim
            elif vb.name == "salience":
                vis_params["include_salience"] = True
            elif vb.name == "roi_box":
                vis_params["include_roi_box"] = True
            block_origin[vb.name] = ("visual_1", vb.name)
        nodes.append(
            GraphNode(
                id="visual_1",
                type="visual_model",
                title="Visual Model",
                x=60.0,
                y=sensor_y,
                params=vis_params,
            )
        )
        sensor_y += sensor_step_y

    text_idx = 0
    state_idx = 0
    for blk in blocks:
        if blk.name in visual_port_names:
            continue
        if blk.name in {"text_emb", "e5_emb"} or (blk.dim == 384 and "text" in (blk.description or "").lower()):
            text_idx += 1
            nid = f"text_{text_idx}"
            nodes.append(
                GraphNode(
                    id=nid,
                    type="text_encoder",
                    title=f"Text Encoder ({blk.name})",
                    x=60.0,
                    y=sensor_y,
                    params={
                        "dim": blk.dim,
                        "block_name": blk.name,
                        "encoder_name": "e5-small",
                    },
                )
            )
            block_origin[blk.name] = (nid, "text_emb")
            sensor_y += sensor_step_y
        else:
            state_idx += 1
            nid = f"state_{state_idx}"
            nodes.append(
                GraphNode(
                    id=nid,
                    type="state_block",
                    title=f"State: {blk.name}",
                    x=60.0,
                    y=sensor_y,
                    params={
                        "block_name": blk.name,
                        "dim": blk.dim,
                        "description": blk.description or f"Numeric block ({blk.name})",
                    },
                )
            )
            block_origin[blk.name] = (nid, "block")
            sensor_y += sensor_step_y

    mid_y = max(120.0, (60.0 + (sensor_y - sensor_step_y)) * 0.5)

    # ------------------------------------------------------------------
    # Column 1: Block Packer (x=380)
    # ------------------------------------------------------------------
    block_order = [b.name for b in blocks]
    nodes.append(
        GraphNode(
            id="packer_1",
            type="block_packer",
            title="Block Packer",
            x=380.0,
            y=mid_y,
            params={"order_override": ",".join(block_order) if len(block_order) > 1 else ""},
        )
    )
    for bname in block_order:
        src_nid, src_port = block_origin[bname]
        edges.append(
            GraphEdge(
                id=f"e_{src_nid}_{src_port}_packer",
                source=src_nid,
                source_port=src_port,
                target="packer_1",
                target_port="blocks",
            )
        )

    # ------------------------------------------------------------------
    # Column 2: Preprocess (x=680)
    # ------------------------------------------------------------------
    prep_kind = "identity"
    prep_clip = 8.0
    if ms.metadata and isinstance(ms.metadata.get("graph_preprocess"), dict):
        gp = ms.metadata["graph_preprocess"]
        prep_kind = str(gp.get("kind", "zscore"))
        prep_clip = float(gp.get("clip", 8.0))
    elif ms.preprocess_rules:
        modes = [str(r.get("mode", "zscore")) for r in ms.preprocess_rules]
        if "block_scale" in modes:
            prep_kind = "block_scale"
        elif "zscore" in modes:
            prep_kind = "zscore"
        else:
            prep_kind = "identity"
    elif ms.input_mean is not None or ms.input_scale is not None:
        prep_kind = "zscore"

    mask_str = ""
    if ms.input_mask is not None:
        zero_idxs = [i for i, m in enumerate(ms.input_mask) if float(m) == 0.0]
        if ms.temporal_mode == "frame_stack":
            # Extract per-frame indices if uniformly masked across frames
            fdim = ms.frame_dim
            zero_idxs = sorted({i % fdim for i in zero_idxs})
        mask_str = ",".join(str(i) for i in zero_idxs)

    nodes.append(
        GraphNode(
            id="preprocess_1",
            type="preprocess",
            title="Preprocess",
            x=680.0,
            y=mid_y,
            params={
                "kind": prep_kind,
                "clip": prep_clip,
                "mask_indices": mask_str,
            },
        )
    )
    edges.append(
        GraphEdge(
            id="e_packer_preprocess",
            source="packer_1",
            source_port="features",
            target="preprocess_1",
            target_port="features",
        )
    )

    cur_feat_node = "preprocess_1"
    next_x = 980.0

    # ------------------------------------------------------------------
    # Optional Column 2.5: Temporal (x=980)
    # ------------------------------------------------------------------
    ts = ms.temporal_spec
    if ts.mode != "none":
        nodes.append(
            GraphNode(
                id="temporal_1",
                type="temporal",
                title=f"Temporal ({ts.mode})",
                x=next_x,
                y=mid_y,
                params={
                    "mode": ts.mode,
                    "stack_frames": ts.stack_frames if ts.mode == "frame_stack" else 4,
                    "gru_hidden_dim": ts.gru_hidden_dim if ts.mode == "gru" else 64,
                    "gru_layers": ts.gru_layers if ts.mode == "gru" else 1,
                },
            )
        )
        edges.append(
            GraphEdge(
                id="e_preprocess_temporal",
                source="preprocess_1",
                source_port="features",
                target="temporal_1",
                target_port="features",
            )
        )
        cur_feat_node = "temporal_1"
        next_x += 300.0

    # ------------------------------------------------------------------
    # Column 3: Decision Backbone
    # ------------------------------------------------------------------
    est_params = ms.target_params
    if est_params is None:
        if ms.arch == "linear":
            est_params = 0
        else:
            est_params = ms.param_count if ms.param_count is not None else count_parameters(ms)
    n_layers = (
        int(ms.num_layers)
        if ms.num_layers is not None
        else (0 if ms.arch == "linear" else max(1, len(ms.hidden)))
    )
    act = ms.hidden_activation if ms.hidden_activation in {"gelu", "relu", "silu", "tanh"} else "gelu"

    nodes.append(
        GraphNode(
            id="backbone_1",
            type="backbone",
            title=f"Backbone ({ms.arch})",
            x=next_x,
            y=mid_y,
            params={
                "arch": ms.arch,
                "target_params": int(est_params),
                "num_layers": n_layers,
                "activation": act,
                "norm": ms.norm,
                "dropout": float(ms.dropout),
                "l2": float(ms.l2),
            },
        )
    )
    edges.append(
        GraphEdge(
            id=f"e_{cur_feat_node}_backbone",
            source=cur_feat_node,
            source_port="features",
            target="backbone_1",
            target_port="features",
        )
    )

    # Wire FiLM conditioning block if film_cond_slice matches one of the blocks
    if ms.film_cond_slice is not None:
        fs0, fs1 = int(ms.film_cond_slice[0]), int(ms.film_cond_slice[1])
        fdim = ms.frame_dim
        rel_s0 = fs0 % fdim if ms.temporal_mode == "frame_stack" else fs0
        rel_s1 = rel_s0 + (fs1 - fs0)
        offset = 0
        for blk in blocks:
            if offset == rel_s0 and offset + blk.dim == rel_s1:
                src_nid, src_port = block_origin[blk.name]
                edges.append(
                    GraphEdge(
                        id=f"e_{src_nid}_{src_port}_film",
                        source=src_nid,
                        source_port=src_port,
                        target="backbone_1",
                        target_port="film_cond",
                    )
                )
                break
            offset += blk.dim

    # ------------------------------------------------------------------
    # Column 4: Output Heads
    # ------------------------------------------------------------------
    head_x = next_x + 320.0
    head_y = 60.0
    head_step_y = 200.0
    head_node_ids: list[str] = []
    resolved_heads = ms.resolved_heads

    for idx, (hname, hspec) in enumerate(resolved_heads.items(), start=1):
        hid = f"head_{idx}"
        head_node_ids.append(hid)
        htype = f"head_{hspec.kind}"
        hparams: dict[str, Any] = {
            "head_name": hname,
            "loss_weight": float(hspec.loss_weight),
        }
        if hspec.kind == "binary":
            thr = 0.5
            if isinstance(hspec.threshold, (int, float)):
                thr = float(hspec.threshold)
            elif isinstance(ms.threshold, dict) and hname in ms.threshold:
                thr = float(ms.threshold[hname])
            elif isinstance(ms.threshold, (int, float)):
                thr = float(ms.threshold)
            hparams["threshold"] = thr
        elif hspec.kind == "multi_binary":
            hparams["dim"] = hspec.dim
        elif hspec.kind == "categorical":
            hparams["dim"] = hspec.dim
            hparams["class_names"] = ",".join(hspec.class_names) if hspec.class_names else ""
            hparams["loss"] = hspec.loss if hspec.loss in {"auto", "ce", "kl_distill"} else "auto"
        elif hspec.kind == "continuous":
            hparams["dim"] = hspec.dim
            lo = float(hspec.ranges[0][0]) if hspec.ranges else -1.0
            hi = float(hspec.ranges[0][1]) if hspec.ranges else 1.0
            hparams["range_lo"] = lo
            hparams["range_hi"] = hi
            hparams["bound_mode"] = hspec.bound_mode if hspec.bound_mode in {"sigmoid", "soft_clamp"} else "sigmoid"
        elif hspec.kind == "regression":
            hparams["dim"] = hspec.dim
            hparams["loss"] = hspec.loss if hspec.loss in {"auto", "huber", "mse", "smooth_l1"} else "huber"
        elif hspec.kind == "trajectory":
            hparams["dim"] = hspec.dim
            hparams["horizon"] = hspec.horizon
            lo = float(hspec.ranges[0][0]) if hspec.ranges else -1.0
            hi = float(hspec.ranges[0][1]) if hspec.ranges else 1.0
            hparams["range_lo"] = lo
            hparams["range_hi"] = hi

        nodes.append(
            GraphNode(
                id=hid,
                type=htype,
                title=f"Head: {hname}",
                x=head_x,
                y=head_y,
                params=hparams,
            )
        )
        edges.append(
            GraphEdge(
                id=f"e_backbone_{hid}",
                source="backbone_1",
                source_port="trunk",
                target=hid,
                target_port="trunk",
            )
        )
        head_y += head_step_y

    # ------------------------------------------------------------------
    # Column 5 & 6: Runtime (Dataset, Trainer, Action Selector, Action Sink)
    # ------------------------------------------------------------------
    runtime_x = head_x + 320.0
    sink_x = runtime_x + 300.0

    primary_head = next(
        (hname for hname, hs in resolved_heads.items() if hs.kind == "categorical"),
        next(iter(resolved_heads.keys())),
    )
    has_categorical = any(hs.kind == "categorical" for hs in resolved_heads.values())
    has_trajectory = any(hs.kind == "trajectory" for hs in resolved_heads.values())
    only_binary = len(resolved_heads) == 1 and next(iter(resolved_heads.values())).kind == "binary"

    sink_kind = "live2d" if has_trajectory else ("llm_gate" if only_binary else "game_key")
    sink_label = (
        "Live2D Motion Rig"
        if has_trajectory
        else ("LLM Activation Gate" if only_binary else "Game Controller")
    )

    nodes.append(
        GraphNode(
            id="selector_1",
            type="action_selector",
            title="Action Selector",
            x=runtime_x,
            y=60.0,
            params={
                "policy_head": primary_head,
                "temperature": 0.0,
                "use_legal_mask": has_categorical,
            },
        )
    )
    nodes.append(
        GraphNode(
            id="sink_1",
            type="action_sink",
            title="Action Sink",
            x=sink_x,
            y=60.0,
            params={
                "sink_kind": sink_kind,
                "target_label": sink_label,
            },
        )
    )

    trainer_y = max(300.0, head_y - 60.0)
    nodes.append(
        GraphNode(
            id="dataset_1",
            type="dataset_source",
            title="Dataset Source",
            x=head_x,
            y=trainer_y + 60.0,
            params={
                "data_path": "",
                "use_synthetic": True,
                "synthetic_samples": 360,
            },
        )
    )
    nodes.append(
        GraphNode(
            id="trainer_1",
            type="trainer",
            title="Trainer & ONNX Exporter",
            x=runtime_x,
            y=trainer_y,
            params={
                "epochs": 30,
                "batch_size": 64,
                "lr": 0.003,
                "optimizer": "adamw",
                "scheduler": "cosine",
                "patience": 10,
                "seed": 42,
                "out_dir": "",
            },
        )
    )

    for hid in head_node_ids:
        edges.append(
            GraphEdge(
                id=f"e_{hid}_selector",
                source=hid,
                source_port="head",
                target="selector_1",
                target_port="heads",
            )
        )
        edges.append(
            GraphEdge(
                id=f"e_{hid}_trainer",
                source=hid,
                source_port="head",
                target="trainer_1",
                target_port="heads",
            )
        )
    edges.append(
        GraphEdge(
            id="e_dataset_trainer",
            source="dataset_1",
            source_port="dataset",
            target="trainer_1",
            target_port="dataset",
        )
    )
    edges.append(
        GraphEdge(
            id="e_selector_sink",
            source="selector_1",
            source_port="action",
            target="sink_1",
            target_port="action",
        )
    )

    return GraphSpec(
        schema_version=1,
        name=graph_name,
        description=f"Generated from ModelSpec ({ms.arch}, {ms.temporal_mode}, input_dim={ms.input_dim})",
        nodes=nodes,
        edges=edges,
    )


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax_np(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(np.clip(shifted, -40.0, 40.0))
    return ex / np.maximum(1e-12, np.sum(ex, axis=-1, keepdims=True))


def generate_synthetic_dataset_for_graph(
    compiled: CompiledGraph,
    n_samples: int = 360,
    seed: int = 42,
) -> StandardDataset:
    """Generate a valid, learnable synthetic ``StandardDataset`` for any compiled graph.

    Handles stateless 2D, ``frame_stack`` 2D, and ``gru`` 3D ``[N, T, D]`` inputs as well
    as every head type (binary, multi_binary, categorical hard / kl_distill soft probs,
    continuous within declared ranges, regression, and trajectory ``[N, H, D]``).
    """
    spec = compiled.spec
    rng = np.random.default_rng(int(seed))
    n = max(20, int(n_samples))
    heads = spec.resolved_heads
    ts = spec.temporal_spec

    # Build active feature mask so synthetic teacher ignores zero-masked input dims
    if spec.input_mask is not None:
        active_mask = np.asarray(spec.input_mask, dtype=np.float32)
        if float(active_mask.sum()) <= 0.0:
            active_mask = np.ones((spec.input_dim,), dtype=np.float32)
    else:
        active_mask = np.ones((spec.input_dim,), dtype=np.float32)

    # 1. Generate X according to temporal mode
    if ts.mode == "gru":
        # Pick sequence length T != K for any categorical head to avoid 2D/3D shape ambiguity in metrics
        cat_dims = {hs.dim for hs in heads.values() if hs.kind == "categorical"}
        seq_len = 6
        while seq_len in cat_dims:
            seq_len += 1
        d = spec.input_dim
        base = rng.normal(0.0, 0.8, size=(n, 1, d)).astype(np.float32)
        vel = rng.normal(0.0, 0.35, size=(n, 1, d)).astype(np.float32)
        t_grid = np.linspace(-1.0, 1.0, seq_len, dtype=np.float32).reshape(1, seq_len, 1)
        noise = rng.normal(0.0, 0.12, size=(n, seq_len, d)).astype(np.float32)
        X = np.clip(base + t_grid * vel + noise, -4.0, 4.0).astype(np.float32)
        # Teacher features: running exponential average + current frame (learnable by GRU!)
        feat = np.zeros_like(X)
        ema = np.zeros((n, d), dtype=np.float32)
        for t in range(seq_len):
            ema = 0.55 * ema + 0.45 * (X[:, t, :] * active_mask)
            feat[:, t, :] = ema
    elif ts.mode == "frame_stack":
        sf = ts.stack_frames
        fdim = spec.frame_dim
        base = rng.normal(0.0, 0.8, size=(n, 1, fdim)).astype(np.float32)
        vel = rng.normal(0.0, 0.4, size=(n, 1, fdim)).astype(np.float32)
        t_grid = np.linspace(-1.0, 1.0, sf, dtype=np.float32).reshape(1, sf, 1)
        noise = rng.normal(0.0, 0.10, size=(n, sf, fdim)).astype(np.float32)
        frames = np.clip(base + t_grid * vel + noise, -4.0, 4.0).astype(np.float32)
        X = frames.reshape(n, sf * fdim).astype(np.float32)
        feat = X * active_mask[None, :]
    else:
        X = np.clip(rng.normal(0.0, 1.0, size=(n, spec.input_dim)), -4.0, 4.0).astype(np.float32)
        feat = X * active_mask[None, :]

    f_last = feat.shape[-1]
    scale_w = 1.8 / np.sqrt(max(1.0, float(np.sum(active_mask > 0.5))))

    # 2. Optional legal action_mask for categorical heads (when all categorical heads share the same dim)
    cat_heads = [(hname, hs) for hname, hs in heads.items() if hs.kind == "categorical"]
    action_mask: np.ndarray | None = None
    if cat_heads and len({hs.dim for _, hs in cat_heads}) == 1:
        k_act = cat_heads[0][1].dim
        lead_shape = X.shape[:-1]
        raw_m = (rng.random(size=(*lead_shape, k_act)) < 0.82).astype(np.float32)
        # Ensure at least 2 actions are always legal at every sample/step
        flat_m = raw_m.reshape(-1, k_act)
        for row_i in range(flat_m.shape[0]):
            if float(flat_m[row_i].sum()) < 2.0:
                pick = rng.choice(k_act, size=min(2, k_act), replace=False)
                flat_m[row_i, pick] = 1.0
        action_mask = flat_m.reshape(*lead_shape, k_act).astype(np.float32)

    # 3. Synthesize learnable targets per head
    targets: dict[str, np.ndarray] = {}
    for hname, hs in heads.items():
        if hs.kind == "binary":
            w = rng.normal(0.0, scale_w, size=(f_last,)).astype(np.float32)
            raw_z = np.tensordot(feat, w, axes=([-1], [0]))
            med = float(np.median(raw_z))
            y_bin = (raw_z > med).astype(np.float32)[..., None]
            targets[hname] = y_bin
        elif hs.kind == "multi_binary":
            W = rng.normal(0.0, scale_w, size=(f_last, hs.dim)).astype(np.float32)
            raw_z = np.tensordot(feat, W, axes=([-1], [0]))
            med = np.median(raw_z, axis=tuple(range(raw_z.ndim - 1)), keepdims=True)
            targets[hname] = (raw_z > med).astype(np.float32)
        elif hs.kind == "categorical":
            W = rng.normal(0.0, scale_w * 1.4, size=(f_last, hs.dim)).astype(np.float32)
            logits = np.tensordot(feat, W, axes=([-1], [0])).astype(np.float32)
            # Zero-center class logits for balanced classes
            logits = logits - np.mean(logits, axis=tuple(range(logits.ndim - 1)), keepdims=True)
            if action_mask is not None:
                logits = np.where(action_mask > 0.5, logits, -1e9)
            if hs.loss == "kl_distill" and not spec.is_stateful:
                targets[hname] = _softmax_np(logits * 2.2).astype(np.float32)
            else:
                targets[hname] = np.argmax(logits, axis=-1).astype(np.int64)
        elif hs.kind == "continuous":
            W = rng.normal(0.0, scale_w, size=(f_last, hs.dim)).astype(np.float32)
            u = _sigmoid_np(np.tensordot(feat, W, axes=([-1], [0]))).astype(np.float32)
            assert hs.ranges is not None
            bounds = np.asarray(hs.ranges, dtype=np.float32)
            lo = bounds[:, 0]
            hi = bounds[:, 1]
            # Keep strictly inside [lo, hi] with tiny safety margin
            y_cont = lo + (hi - lo) * np.clip(u, 0.02, 0.98)
            targets[hname] = y_cont.astype(np.float32)
        elif hs.kind == "regression":
            W = rng.normal(0.0, scale_w, size=(f_last, hs.dim)).astype(np.float32)
            y_reg = (np.tanh(np.tensordot(feat, W, axes=([-1], [0]))) * 2.0).astype(np.float32)
            targets[hname] = y_reg
        elif hs.kind == "trajectory":
            W0 = rng.normal(0.0, scale_w, size=(f_last, hs.dim)).astype(np.float32)
            W1 = rng.normal(0.0, scale_w * 0.5, size=(f_last, hs.dim)).astype(np.float32)
            p0 = np.tensordot(feat, W0, axes=([-1], [0]))  # [..., D]
            v0 = np.tensordot(feat, W1, axes=([-1], [0]))  # [..., D]
            h_steps = np.linspace(0.0, 1.0, hs.horizon, dtype=np.float32)
            # Shape: [..., H, D]
            raw_traj = p0[..., None, :] + v0[..., None, :] * h_steps.reshape(
                *([1] * (p0.ndim - 1)), hs.horizon, 1
            )
            if hs.ranges is not None:
                bounds = np.asarray(hs.ranges, dtype=np.float32)
                lo = bounds[:, 0]
                hi = bounds[:, 1]
                u = _sigmoid_np(raw_traj)
                y_traj = lo + (hi - lo) * np.clip(u, 0.03, 0.97)
            else:
                y_traj = np.tanh(raw_traj)
            targets[hname] = y_traj.astype(np.float32)

    # 4. Build leak-free train / val / gold splits
    n_gold = max(2, int(round(n * 0.10)))
    n_val = max(2, int(round(n * 0.15)))
    n_train = max(4, n - n_val - n_gold)
    # Adjust if n was very small
    while n_train + n_val + n_gold > n:
        if n_gold > 2:
            n_gold -= 1
        elif n_val > 2:
            n_val -= 1
        else:
            n_train -= 1

    splits = np.array(["train"] * n_train + ["val"] * n_val + ["gold"] * (n - n_train - n_val))
    rng.shuffle(splits)
    group_ids = np.array([f"syn_g_{i}" for i in range(n)])

    y_payload: np.ndarray | dict[str, np.ndarray] = (
        targets if spec.is_multi_head else targets[spec.head_names[0]]
    )

    ds = StandardDataset(
        X=X,
        y=y_payload,
        split=splits,
        group_id=group_ids,
        action_mask=action_mask,
        meta={
            "source": "synthetic_graph_generator",
            "graph_name": compiled.graph.name,
            "seed": int(seed),
            "n_samples": n,
        },
    )
    validate_dataset(ds, spec)
    return ds


def _json_safe(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, (np.floating, np.integer)):
        return val.item()
    if isinstance(val, dict):
        return {k: _json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_safe(v) for v in val]
    return val


class GraphPipelineRunner:
    """Live CPU ONNX pipeline runner bridging a ``GraphSpec`` and trained artifact directory."""

    def __init__(
        self,
        graph: GraphSpec | CompiledGraph | dict[str, Any],
        artifact_dir: str | Path,
        *,
        cpu_threads: int = 2,
    ) -> None:
        self.compiled = graph if isinstance(graph, CompiledGraph) else compile_graph(graph)
        self.graph = self.compiled.graph
        self.action_config = dict(self.compiled.action_config)
        self.runner = DecisionRunner(artifact_dir, cpu_threads=cpu_threads)
        self._rng = np.random.default_rng(0)
        self._step_count = 0

    def reset(self) -> None:
        """Reset temporal state (frame_stack buffer or GRU hidden state)."""
        self.runner.reset()
        self._step_count = 0

    def _build_blocks_from_inputs(
        self,
        inputs: Mapping[str, Any] | Sequence[float] | np.ndarray | None,
    ) -> tuple[dict[str, np.ndarray] | np.ndarray, dict[str, np.ndarray]]:
        """Normalize caller inputs (or synthesize probe inputs) via ``pack_vision_decision_input``."""
        blocks_spec = self.runner.spec.resolved_blocks
        visual_keys = {"visual_emb", "image_emb", "spatial_embs", "salience", "scene_conf", "roi_box"}

        if inputs is None:
            vision_out: dict[str, Any] = {}
            board_val: np.ndarray | None = None
            text_val: np.ndarray | None = None
            scalars_val: np.ndarray | None = None
            extra: dict[str, np.ndarray] = {}
            for blk in blocks_spec:
                vec = self._rng.normal(0.0, 0.5, size=(blk.dim,)).astype(np.float32)
                if blk.name == "visual_emb":
                    vision_out["visual_emb"] = vec
                elif blk.name == "spatial_grid":
                    vision_out["spatial_embs"] = vec
                elif blk.name == "salience":
                    vision_out["salience"] = float(np.clip(0.5 + 0.2 * vec[0], 0.0, 1.0))
                elif blk.name == "roi_box":
                    vision_out["roi_box"] = np.clip(np.abs(vec), 0.0, 1.0).astype(np.float32)
                elif blk.name == "text_emb":
                    text_val = vec / max(1e-6, float(np.linalg.norm(vec)))
                elif blk.name == "board":
                    board_val = vec
                elif blk.name == "scalars":
                    scalars_val = vec
                else:
                    extra[blk.name] = vec
            packed = pack_vision_decision_input(
                vision_out or None,
                state_scalars=scalars_val,
                board=board_val,
                text_emb=text_val,
                extra_blocks=extra or None,
            )
            return packed, packed

        if isinstance(inputs, Mapping):
            # Support structured pack_vision_decision_input kwargs OR flat named block dict
            if "vision_out" in inputs or "extra_blocks" in inputs or "state_scalars" in inputs:
                packed = pack_vision_decision_input(
                    inputs.get("vision_out"),
                    state_scalars=inputs.get("state_scalars"),
                    board=inputs.get("board"),
                    text_emb=inputs.get("text_emb"),
                    extra_blocks=inputs.get("extra_blocks"),
                )
                return packed, packed

            vision_sub = {k: v for k, v in inputs.items() if k in visual_keys}
            extra_sub = {k: v for k, v in inputs.items() if k not in visual_keys}
            packed = pack_vision_decision_input(
                vision_sub or None,
                extra_blocks=extra_sub or None,
            )
            return packed, packed

        # Flat vector fallback
        arr = np.asarray(inputs, dtype=np.float32).reshape(-1)
        block_map: dict[str, np.ndarray] = {}
        if arr.shape[0] == self.runner.spec.frame_dim:
            off = 0
            for blk in blocks_spec:
                block_map[blk.name] = arr[off : off + blk.dim]
                off += blk.dim
        return arr, block_map

    def step(
        self,
        inputs: Mapping[str, Any] | Sequence[float] | np.ndarray | None = None,
        *,
        legal_mask: Sequence[float | bool] | np.ndarray | Mapping[str, Any] | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Run one live decision step and return heads, action, probs, latency, and per-node probes."""
        obs, block_map = self._build_blocks_from_inputs(inputs)
        if isinstance(obs, Mapping):
            flat_vec = self.runner.assemble_blocks(obs)
        else:
            flat_vec = np.asarray(obs, dtype=np.float32).reshape(-1)
        vec_norm = float(np.linalg.norm(flat_vec))

        eff_temp = (
            float(temperature)
            if temperature is not None
            else float(self.action_config.get("temperature", 0.0))
        )
        use_lm = bool(self.action_config.get("use_legal_mask", True))
        eff_mask = legal_mask if (legal_mask is not None and use_lm) else None

        act_res = self.runner.act(obs, legal_mask=eff_mask, temperature=eff_temp)
        self._step_count += 1

        decoded_heads = _json_safe(act_res["heads"])
        latency_ms = float(act_res["infer_ms"])

        # Resolve primary action & probs summary
        policy_head = str(self.action_config.get("policy_head", ""))
        if policy_head not in decoded_heads:
            policy_head = next(iter(decoded_heads.keys()))

        primary_out = decoded_heads[policy_head]
        primary_hspec = self.runner.spec.resolved_heads[policy_head]
        probs: list[float] = []
        selected_action: dict[str, Any] = {
            "head": policy_head,
            "kind": primary_hspec.kind,
            "sink_kind": self.action_config.get("sink_kind", "callback"),
            "target_label": self.action_config.get("target_label", "Decision Output"),
        }
        if primary_hspec.kind == "categorical":
            selected_action["action"] = primary_out["action"]
            selected_action["label"] = primary_out["label"]
            probs = [float(x) for x in primary_out["probs"]]
        elif primary_hspec.kind == "binary":
            selected_action["active"] = primary_out["active"]
            selected_action["prob"] = primary_out["prob"]
            selected_action["threshold"] = primary_out["threshold"]
            probs = [float(primary_out["prob"])]
        elif primary_hspec.kind == "multi_binary":
            selected_action["active"] = primary_out["active"]
            probs = [float(x) for x in primary_out["probs"]]
        elif primary_hspec.kind in {"continuous", "regression"}:
            selected_action["values"] = primary_out["values"]
        elif primary_hspec.kind == "trajectory":
            selected_action["shape"] = primary_out["shape"]

        # Build per-node live telemetry probes for Studio canvas overlays & Agent diagnostics
        node_probes: dict[str, Any] = {}
        for node in self.graph.nodes:
            p = resolve_node_params(node)
            t = node.type
            if t == "visual_model":
                vis_info: dict[str, Any] = {}
                for pname in ("visual_emb", "spatial_grid", "salience", "roi_box"):
                    if pname in block_map:
                        arr = block_map[pname]
                        vis_info[pname] = {
                            "dim": int(arr.shape[0]),
                            "norm": round(float(np.linalg.norm(arr)), 4),
                        }
                node_probes[node.id] = vis_info
            elif t in {"text_encoder", "state_block"}:
                pname = "text_emb" if t == "text_encoder" else "block"
                bname, bdim, _ = resolve_sensor_port_block(node, pname)
                arr = block_map.get(bname)
                node_probes[node.id] = {
                    "block": bname,
                    "dim": bdim,
                    "norm": round(float(np.linalg.norm(arr)), 4) if arr is not None else 0.0,
                }
            elif t == "block_packer":
                node_probes[node.id] = {
                    "frame_dim": self.runner.spec.frame_dim,
                    "input_vector_norm": round(vec_norm, 6),
                    "blocks": [b.name for b in self.runner.spec.resolved_blocks],
                }
            elif t == "preprocess":
                node_probes[node.id] = {
                    "kind": p["kind"],
                    "has_baked_norm": self.runner.spec.input_mean is not None,
                    "has_mask": self.runner.spec.input_mask is not None,
                }
            elif t == "temporal":
                t_probe: dict[str, Any] = {
                    "mode": self.runner.spec.temporal_mode,
                    "step": self._step_count,
                }
                if self.runner._frame_buf is not None:
                    t_probe["buffer_len"] = len(self.runner._frame_buf)
                if self.runner._gru_h is not None:
                    t_probe["gru_h_norm"] = round(float(np.linalg.norm(self.runner._gru_h)), 4)
                node_probes[node.id] = t_probe
            elif t in {"backbone", "raw_spec_override"}:
                node_probes[node.id] = {
                    "arch": self.runner.spec.arch,
                    "param_count": self.runner.spec.param_count,
                    "latency_ms": latency_ms,
                }
            elif t in HEAD_NODE_TYPES:
                hname = str(p["head_name"]).strip()
                if hname in decoded_heads:
                    node_probes[node.id] = decoded_heads[hname]
            elif t in {"action_selector", "action_sink"}:
                node_probes[node.id] = selected_action

        return {
            "heads": decoded_heads,
            "action": selected_action,
            "probs": probs,
            "latency_ms": latency_ms,
            "input_vector_norm": round(vec_norm, 6),
            "temporal_mode": self.runner.spec.temporal_mode,
            "node_probes": node_probes,
        }
