"""Static Graph IR validator, topological sorter, and port/dimension shape inference.

Checks structural integrity (node types, duplicate IDs, dangling edges, cycles via
Kahn topological sort, port type mismatches, missing required inputs, parameter
bounds) and infers concrete port shapes and compiled model summary metrics.
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any

from ..sizing import count_parameters, resolve_spec_for_budget
from ..spec import (
    VALID_ACTIVATIONS,
    VALID_ARCHS,
    VALID_BOUND_MODES,
    VALID_NORMS,
    VALID_TEMPORAL_MODES,
    ModelSpec,
)
from .schema import NODE_CATALOG, GraphEdge, GraphNode, GraphSpec, resolve_node_params

HEAD_NODE_TYPES = {
    "head_binary",
    "head_multi_binary",
    "head_categorical",
    "head_continuous",
    "head_regression",
    "head_trajectory",
}

SENSOR_NODE_TYPES = {"visual_model", "text_encoder", "state_block"}


def _err(
    code: str,
    message: str,
    *,
    node_id: str | None = None,
    edge_id: str | None = None,
    port: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"code": code, "message": message}
    if node_id is not None:
        out["node_id"] = node_id
    if edge_id is not None:
        out["edge_id"] = edge_id
    if port is not None:
        out["port"] = port
    return out


def _warn(
    code: str,
    message: str,
    *,
    node_id: str | None = None,
    edge_id: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"code": code, "message": message}
    if node_id is not None:
        out["node_id"] = node_id
    if edge_id is not None:
        out["edge_id"] = edge_id
    return out


def format_param_count(n: int | None) -> str:
    if n is None:
        return "?"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def parse_csv_str(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    return [part.strip() for part in str(raw).split(",") if part.strip()]


def parse_csv_ints(raw: Any) -> list[int]:
    parts = parse_csv_str(raw)
    return [int(p) for p in parts]


def resolve_sensor_port_block(node: GraphNode, port_name: str) -> tuple[str, int, str]:
    """Return ``(block_name, dim, description)`` for a sensor node output port."""
    p = resolve_node_params(node)
    if node.type == "visual_model":
        if port_name == "visual_emb":
            return ("visual_emb", int(p["visual_emb_dim"]), "Visual model embedding")
        if port_name == "spatial_grid":
            return ("spatial_grid", int(p["spatial_grid_dim"]), "Visual spatial grid embedding")
        if port_name == "salience":
            return ("salience", 1, "Visual salience scalar")
        if port_name == "roi_box":
            return ("roi_box", 4, "Visual ROI bounding box [x0, y0, x1, y1]")
        raise ValueError(f"Unknown visual_model output port: {port_name!r}")
    if node.type == "text_encoder":
        bname = str(p["block_name"]).strip() or "text_emb"
        enc = str(p.get("encoder_name", "e5-small")).strip()
        return (bname, int(p["dim"]), f"Frozen text embedding ({enc})")
    if node.type == "state_block":
        bname = str(p["block_name"]).strip() or "scalars"
        desc = str(p.get("description", "")).strip()
        return (bname, int(p["dim"]), desc)
    raise ValueError(f"Node {node.id!r} ({node.type}) is not a sensor block producer")


def head_node_to_spec_dict(node: GraphNode) -> tuple[str, dict[str, Any]]:
    """Convert a ``head_*`` graph node into ``(head_name, HeadSpec-compatible dict)``."""
    p = resolve_node_params(node)
    hname = str(p["head_name"]).strip()
    lw = float(p.get("loss_weight", 1.0))

    if node.type == "head_binary":
        return (
            hname,
            {
                "kind": "binary",
                "dim": 1,
                "loss_weight": lw,
                "threshold": float(p.get("threshold", 0.5)),
            },
        )
    if node.type == "head_multi_binary":
        return (
            hname,
            {
                "kind": "multi_binary",
                "dim": int(p["dim"]),
                "loss_weight": lw,
            },
        )
    if node.type == "head_categorical":
        dim = int(p["dim"])
        cnames = parse_csv_str(p.get("class_names", ""))
        cfg: dict[str, Any] = {
            "kind": "categorical",
            "dim": dim,
            "loss": str(p.get("loss", "auto")),
            "loss_weight": lw,
        }
        if cnames and len(cnames) == dim:
            cfg["class_names"] = cnames
        return (hname, cfg)
    if node.type == "head_continuous":
        dim = int(p["dim"])
        lo = float(p["range_lo"])
        hi = float(p["range_hi"])
        return (
            hname,
            {
                "kind": "continuous",
                "dim": dim,
                "ranges": [[lo, hi] for _ in range(dim)],
                "bound_mode": str(p.get("bound_mode", "sigmoid")),
                "loss_weight": lw,
            },
        )
    if node.type == "head_regression":
        return (
            hname,
            {
                "kind": "regression",
                "dim": int(p["dim"]),
                "loss": str(p.get("loss", "huber")),
                "loss_weight": lw,
            },
        )
    if node.type == "head_trajectory":
        dim = int(p["dim"])
        horizon = int(p["horizon"])
        lo = float(p["range_lo"])
        hi = float(p["range_hi"])
        return (
            hname,
            {
                "kind": "trajectory",
                "dim": dim,
                "horizon": horizon,
                "ranges": [[lo, hi] for _ in range(dim)],
                "bound_mode": "soft_clamp",
                "loss_weight": lw,
            },
        )
    raise ValueError(f"Unsupported head node type: {node.type!r}")


def deep_merge_dict(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def _port_lookup(node_type: str, direction: str) -> dict[str, dict[str, Any]]:
    cat = NODE_CATALOG.get(node_type)
    if cat is None:
        return {}
    return {p["name"]: p for p in cat[direction]}


def _validate_node_params(node: GraphNode, errors: list[dict[str, Any]], warnings: list[dict[str, Any]]) -> None:
    p = resolve_node_params(node)
    t = node.type

    try:
        if t == "visual_model":
            if int(p["visual_emb_dim"]) < 0:
                errors.append(_err("invalid_param", "visual_emb_dim must be >= 0", node_id=node.id))
            if int(p["spatial_grid_dim"]) < 0:
                errors.append(_err("invalid_param", "spatial_grid_dim must be >= 0", node_id=node.id))
        elif t == "text_encoder":
            if int(p["dim"]) <= 0:
                errors.append(_err("invalid_param", "text_encoder.dim must be > 0", node_id=node.id))
            if not str(p["block_name"]).strip():
                errors.append(_err("invalid_param", "text_encoder.block_name must be non-empty", node_id=node.id))
        elif t == "state_block":
            if int(p["dim"]) <= 0:
                errors.append(_err("invalid_param", "state_block.dim must be > 0", node_id=node.id))
            if not str(p["block_name"]).strip():
                errors.append(_err("invalid_param", "state_block.block_name must be non-empty", node_id=node.id))
        elif t == "preprocess":
            if str(p["kind"]) not in {"zscore", "identity", "block_scale"}:
                errors.append(_err("invalid_param", f"Unsupported preprocess kind: {p['kind']!r}", node_id=node.id))
            if float(p["clip"]) < 0.0:
                errors.append(_err("invalid_param", "preprocess.clip must be >= 0", node_id=node.id))
            if str(p.get("mask_indices", "")).strip():
                idxs = parse_csv_ints(p["mask_indices"])
                if any(i < 0 for i in idxs):
                    errors.append(_err("invalid_param", "preprocess.mask_indices must be non-negative integers", node_id=node.id))
        elif t == "temporal":
            mode = str(p["mode"])
            if mode not in (VALID_TEMPORAL_MODES | {"causal_tcn"}):
                errors.append(_err("invalid_param", f"Unsupported temporal mode: {mode!r}", node_id=node.id))
            if mode == "frame_stack" and int(p["stack_frames"]) < 2:
                errors.append(_err("invalid_param", "frame_stack requires stack_frames >= 2", node_id=node.id))
            if mode == "gru":
                if int(p["gru_hidden_dim"]) <= 0:
                    errors.append(_err("invalid_param", "gru requires gru_hidden_dim > 0", node_id=node.id))
                if int(p["gru_layers"]) < 1:
                    errors.append(_err("invalid_param", "gru requires gru_layers >= 1", node_id=node.id))
            if mode == "causal_tcn":
                if int(p.get("tcn_channels", 32)) < 4:
                    errors.append(_err("invalid_param", "causal_tcn requires tcn_channels >= 4", node_id=node.id))
                if int(p.get("tcn_layers", 3)) < 1:
                    errors.append(_err("invalid_param", "causal_tcn requires tcn_layers >= 1", node_id=node.id))
                if int(p.get("tcn_kernel_size", 3)) < 2:
                    errors.append(_err("invalid_param", "causal_tcn requires tcn_kernel_size >= 2", node_id=node.id))
        elif t == "backbone":
            if str(p["arch"]) not in VALID_ARCHS:
                errors.append(_err("invalid_param", f"Unsupported backbone arch: {p['arch']!r}", node_id=node.id))
            if int(p["target_params"]) < 0:
                errors.append(_err("invalid_param", "backbone.target_params must be >= 0", node_id=node.id))
            if int(p["num_layers"]) < 0:
                errors.append(_err("invalid_param", "backbone.num_layers must be >= 0", node_id=node.id))
            if int(p.get("hidden_dim", 0)) < 0:
                errors.append(_err("invalid_param", "backbone.hidden_dim must be >= 0", node_id=node.id))
            if int(p.get("token_dim", 0)) < 0:
                errors.append(_err("invalid_param", "backbone.token_dim must be >= 0", node_id=node.id))
            if str(p["activation"]) not in VALID_ACTIVATIONS:
                errors.append(_err("invalid_param", f"Unsupported activation: {p['activation']!r}", node_id=node.id))
            if str(p["norm"]) not in VALID_NORMS:
                errors.append(_err("invalid_param", f"Unsupported norm: {p['norm']!r}", node_id=node.id))
            drop = float(p["dropout"])
            if not (0.0 <= drop < 1.0):
                errors.append(_err("invalid_param", "backbone.dropout must be in [0, 1)", node_id=node.id))
            if float(p["l2"]) < 0.0:
                errors.append(_err("invalid_param", "backbone.l2 must be >= 0", node_id=node.id))
            if int(p.get("loop_steps", 1)) < 1:
                errors.append(_err("invalid_param", "backbone.loop_steps must be >= 1", node_id=node.id))
            pp = float(p.get("ponder_prior", 0.25))
            if not (0.01 < pp < 0.99):
                errors.append(_err("invalid_param", "backbone.ponder_prior must be in (0.01, 0.99)", node_id=node.id))
            if float(p.get("ponder_kl_weight", 0.02)) < 0.0:
                errors.append(_err("invalid_param", "backbone.ponder_kl_weight must be >= 0", node_id=node.id))
            if float(p.get("ffn_mult", 2.0)) <= 0.0:
                errors.append(_err("invalid_param", "backbone.ffn_mult must be > 0", node_id=node.id))
            n_moe = int(p.get("moe_experts", 0))
            if n_moe < 0 or n_moe == 1:
                errors.append(_err("invalid_param", "backbone.moe_experts must be 0 (dense) or >= 2 (MoE)", node_id=node.id))
            if n_moe >= 2:
                if int(p.get("moe_top_k", 2)) < 1:
                    errors.append(_err("invalid_param", "backbone.moe_top_k must be >= 1", node_id=node.id))
                if str(p.get("moe_routing_mode", "domain_routed")) not in {"domain_routed", "hybrid_guided", "soft_topk"}:
                    errors.append(
                        _err(
                            "invalid_param",
                            f"Unsupported backbone.moe_routing_mode: {p.get('moe_routing_mode')!r}",
                            node_id=node.id,
                        )
                    )
                if int(p.get("moe_num_domains", 4)) < 1:
                    errors.append(_err("invalid_param", "backbone.moe_num_domains must be >= 1", node_id=node.id))
                if float(p.get("moe_aux_weight", 0.01)) < 0.0:
                    errors.append(_err("invalid_param", "backbone.moe_aux_weight must be >= 0", node_id=node.id))
        elif t == "bidir_cnn":
            if int(p["in_channels"]) < 1:
                errors.append(_err("invalid_param", "bidir_cnn.in_channels must be >= 1", node_id=node.id))
            if int(p["grid_h"]) < 8 or int(p["grid_w"]) < 8:
                errors.append(_err("invalid_param", "bidir_cnn grid_h and grid_w must be >= 8", node_id=node.id))
            if not (2 <= int(p["num_stages"]) <= 6):
                errors.append(_err("invalid_param", "bidir_cnn.num_stages must be in [2, 6]", node_id=node.id))
            if int(p["base_channels"]) < 8:
                errors.append(_err("invalid_param", "bidir_cnn.base_channels must be >= 8", node_id=node.id))
            if int(p["token_dim"]) < 8:
                errors.append(_err("invalid_param", "bidir_cnn.token_dim must be >= 8", node_id=node.id))
        elif t == "attention_converge":
            if int(p["num_layers"]) < 1:
                errors.append(_err("invalid_param", "attention_converge.num_layers must be >= 1", node_id=node.id))
            td = int(p["token_dim"])
            nh = int(p["num_heads"])
            if td < 8 or nh < 1 or (td % nh != 0):
                errors.append(
                    _err(
                        "invalid_param",
                        f"attention_converge.token_dim ({td}) must be divisible by num_heads ({nh})",
                        node_id=node.id,
                    )
                )
            if int(p["out_dim"]) < 8:
                errors.append(_err("invalid_param", "attention_converge.out_dim must be >= 8", node_id=node.id))
            rmode = str(p["routing_mode"])
            if rmode not in {
                "attention_gate",
                "softmax_weighted",
                "cls_token",
                "domain_sparse_router",
                "hybrid_sparse_router",
            }:
                errors.append(_err("invalid_param", f"Unsupported routing_mode: {p['routing_mode']!r}", node_id=node.id))
            if rmode in {"domain_sparse_router", "hybrid_sparse_router"}:
                if int(p.get("num_domains", 5)) < 1:
                    errors.append(_err("invalid_param", "attention_converge.num_domains must be >= 1", node_id=node.id))
                int(p.get("domain_slice_offset", -5))
            if int(p.get("loop_steps", 1)) < 1:
                errors.append(_err("invalid_param", "attention_converge.loop_steps must be >= 1", node_id=node.id))
            pp = float(p.get("ponder_prior", 0.25))
            if not (0.01 < pp < 0.99):
                errors.append(_err("invalid_param", "attention_converge.ponder_prior must be in (0.01, 0.99)", node_id=node.id))
            if float(p.get("ponder_kl_weight", 0.02)) < 0.0:
                errors.append(_err("invalid_param", "attention_converge.ponder_kl_weight must be >= 0", node_id=node.id))
        elif t == "raw_spec_override":
            raw_j = str(p.get("override_json", "{}") or "{}").strip()
            try:
                parsed = json.loads(raw_j) if raw_j else {}
                if not isinstance(parsed, dict):
                    errors.append(_err("invalid_param", "raw_spec_override.override_json must decode to a JSON object", node_id=node.id))
            except json.JSONDecodeError as exc:
                errors.append(_err("invalid_param", f"raw_spec_override.override_json is invalid JSON: {exc}", node_id=node.id))
            sp = str(p.get("spec_path", "") or "").strip()
            if sp and not Path(sp).is_file():
                errors.append(_err("missing_spec_path", f"raw_spec_override.spec_path not found: {sp}", node_id=node.id))
        elif t in HEAD_NODE_TYPES:
            hname = str(p.get("head_name", "")).strip()
            if not hname:
                errors.append(_err("invalid_param", f"{t}.head_name must be non-empty", node_id=node.id))
            if float(p.get("loss_weight", 1.0)) <= 0.0:
                errors.append(_err("invalid_param", f"{t}.loss_weight must be > 0", node_id=node.id))
            if t == "head_binary":
                thr = float(p.get("threshold", 0.5))
                if not (0.0 <= thr <= 1.0):
                    errors.append(_err("invalid_param", "head_binary.threshold must be in [0, 1]", node_id=node.id))
            elif t == "head_multi_binary":
                if int(p["dim"]) < 2:
                    errors.append(_err("invalid_param", "head_multi_binary.dim must be >= 2", node_id=node.id))
            elif t == "head_categorical":
                dim = int(p["dim"])
                if dim < 2:
                    errors.append(_err("invalid_param", "head_categorical.dim must be >= 2", node_id=node.id))
                if str(p.get("loss", "auto")) not in {"auto", "ce", "kl_distill"}:
                    errors.append(_err("invalid_param", f"Unsupported categorical loss: {p['loss']!r}", node_id=node.id))
                cnames = parse_csv_str(p.get("class_names", ""))
                if cnames and len(cnames) != dim:
                    warnings.append(
                        _warn(
                            "class_names_count_mismatch",
                            f"head_categorical({hname}) has {len(cnames)} class_names for dim={dim}",
                            node_id=node.id,
                        )
                    )
            elif t == "head_continuous":
                if int(p["dim"]) <= 0:
                    errors.append(_err("invalid_param", "head_continuous.dim must be > 0", node_id=node.id))
                if not (float(p["range_hi"]) > float(p["range_lo"])):
                    errors.append(_err("invalid_param", "head_continuous requires range_hi > range_lo", node_id=node.id))
                if str(p.get("bound_mode", "sigmoid")) not in VALID_BOUND_MODES:
                    errors.append(_err("invalid_param", f"Unsupported bound_mode: {p['bound_mode']!r}", node_id=node.id))
            elif t == "head_regression":
                if int(p["dim"]) <= 0:
                    errors.append(_err("invalid_param", "head_regression.dim must be > 0", node_id=node.id))
                if str(p.get("loss", "huber")) not in {"auto", "huber", "mse", "smooth_l1", "mae"}:
                    errors.append(_err("invalid_param", f"Unsupported regression loss: {p['loss']!r}", node_id=node.id))
            elif t == "head_trajectory":
                if int(p["dim"]) <= 0 or int(p["horizon"]) <= 0:
                    errors.append(_err("invalid_param", "head_trajectory requires dim > 0 and horizon > 0", node_id=node.id))
                if not (float(p["range_hi"]) > float(p["range_lo"])):
                    errors.append(_err("invalid_param", "head_trajectory requires range_hi > range_lo", node_id=node.id))
        elif t == "dataset_source":
            if bool(p.get("use_synthetic", True)) and int(p.get("synthetic_samples", 360)) < 10:
                errors.append(_err("invalid_param", "dataset_source.synthetic_samples must be >= 10", node_id=node.id))
            if not bool(p.get("use_synthetic", True)) and not str(p.get("data_path", "")).strip():
                warnings.append(
                    _warn("empty_data_path", "dataset_source has use_synthetic=False and empty data_path", node_id=node.id)
                )
        elif t == "trainer":
            if int(p["epochs"]) < 1:
                errors.append(_err("invalid_param", "trainer.epochs must be >= 1", node_id=node.id))
            if int(p["batch_size"]) < 1:
                errors.append(_err("invalid_param", "trainer.batch_size must be >= 1", node_id=node.id))
            if float(p["lr"]) <= 0.0:
                errors.append(_err("invalid_param", "trainer.lr must be > 0", node_id=node.id))
            if str(p["optimizer"]) not in {"adamw", "adam"}:
                errors.append(_err("invalid_param", f"Unsupported optimizer: {p['optimizer']!r}", node_id=node.id))
            if str(p["scheduler"]) not in {"cosine", "none"}:
                errors.append(_err("invalid_param", f"Unsupported scheduler: {p['scheduler']!r}", node_id=node.id))
            if int(p["patience"]) < 1:
                errors.append(_err("invalid_param", "trainer.patience must be >= 1", node_id=node.id))
        elif t == "action_selector":
            if float(p["temperature"]) < 0.0:
                errors.append(_err("invalid_param", "action_selector.temperature must be >= 0", node_id=node.id))
        elif t == "action_sink":
            if str(p["sink_kind"]) not in {"game_key", "live2d", "llm_gate", "callback"}:
                errors.append(_err("invalid_param", f"Unsupported sink_kind: {p['sink_kind']!r}", node_id=node.id))
    except (ValueError, TypeError) as exc:
        errors.append(_err("invalid_param", f"Invalid parameter on {node.id!r} ({t}): {exc}", node_id=node.id))


def _estimate_bidir_cnn_params(p: dict[str, Any]) -> int:
    """Analytical parameter estimate for a Bidirectional Multi-Scale 2D CNN expert."""
    c_in = int(p["in_channels"])
    c_base = int(p["base_channels"])
    stages = int(p["num_stages"])
    bidir = bool(p.get("bidirectional", True))
    sp_attn = bool(p.get("spatial_attention", True))
    tok_dim = int(p["token_dim"])
    if int(p.get("target_params", 0)) > 0:
        return int(p["target_params"])

    total = 0
    prev_c = c_in
    stage_cs: list[int] = []
    for s in range(stages):
        c_out = min(256, c_base * (2 ** min(s, 2)))
        # Two 3x3 depthwise-separable or standard convs + group/batch norm
        total += (prev_c * c_out * 9 + c_out) + (c_out * c_out * 9 + c_out) + 2 * c_out
        if sp_attn:
            total += c_out * max(8, c_out // 4) * 2 + 2 * 9
        stage_cs.append(c_out)
        prev_c = c_out
    if bidir:
        # Top-down lateral 1x1 + refinement 3x3 per stage
        for s in range(stages - 1, 0, -1):
            c_hi = stage_cs[s]
            c_lo = stage_cs[s - 1]
            total += (c_hi * c_lo + c_lo) + (c_lo * c_lo * 9 + c_lo) + 2 * c_lo
    # Multi-scale pooled fusion -> token_dim
    fused_c = sum(stage_cs) if bidir else stage_cs[-1]
    total += fused_c * tok_dim + tok_dim + 2 * tok_dim
    return int(total)


def _estimate_leaf_backbone_params(in_dim: int, p: dict[str, Any]) -> tuple[int, int, int]:
    """Return ``(param_count, width, token_dim)`` for a leaf expert backbone node."""
    arch = str(p.get("arch", "resmlp"))
    nl = max(1, int(p.get("num_layers", 2))) if arch != "linear" else 0
    hdim = int(p.get("hidden_dim", 0))
    tp = int(p.get("target_params", 0))
    td = int(p.get("token_dim", 0))

    if arch == "linear":
        out_w = td if td > 0 else max(16, in_dim)
        return int(in_dim * out_w + out_w), out_w, out_w

    if hdim > 0:
        w = hdim
    elif tp > 0:
        # Quick analytical width approximation matching resmlp/mlp budget
        best_w, best_err = 32, 10**12
        for cand in range(16, 513, 8):
            est = _approx_block_params(in_dim, cand, nl, arch)
            if abs(est - tp) < best_err:
                best_err = abs(est - tp)
                best_w = cand
        w = best_w
    else:
        w = 48

    tok = td if td > 0 else w
    params = _approx_block_params(in_dim, w, nl, arch)
    if tok != w:
        params += w * tok + tok
    return int(params), int(w), int(tok)


def _approx_block_params(in_dim: int, w: int, nl: int, arch: str) -> int:
    if arch == "mlp":
        p = in_dim * w + w + 2 * w
        for _ in range(max(0, nl - 1)):
            p += w * w + w + 2 * w
        return p
    if arch == "swiglu_res":
        ff = 2 * w
        return (in_dim * w + w) + nl * (2 * w + w * 2 * ff + 2 * ff + ff * w + w) + 2 * w
    # resmlp default
    ff = 2 * w
    return (in_dim * w + w) + nl * (2 * w + w * ff + ff + ff * w + w) + 2 * w


def _estimate_converge_params(in_dims: list[int], p: dict[str, Any], has_cond: bool) -> int:
    """Analytical parameter estimate for Cross-Expert Attention Convergence node."""
    td = int(p["token_dim"])
    nl = int(p["num_layers"])
    ff = max(8, int(round(td * float(p.get("ffn_mult", 2.0)))))
    out_dim = int(p["out_dim"])
    total = 0
    # Input projection for any mismatched upstream token dim + learned expert type embeddings
    for d in in_dims:
        if d != td:
            total += d * td + td
        total += td  # expert positional/identity embedding
    if has_cond:
        total += td * 2 * td + 2 * td
    # Pre-LN MHA (4 * d^2 + 4d) + FFN (2 * d * ff + d + ff) + 2 LayerNorms (4d)
    total += nl * (4 * td * td + 4 * td + 2 * td * ff + td + ff + 4 * td)
    # Dynamic gating router + output projection
    total += (td * 1 + 1) + (td * out_dim + out_dim + 2 * out_dim)
    # Optional Looped step embedding / input-injection gate / PonderNet halt head (shared core NOT multiplied!)
    r_steps = int(p.get("loop_steps", 1))
    if r_steps > 1:
        total += r_steps * td
        if bool(p.get("input_injection", True)):
            total += (2 * td * td + td)
        if bool(p.get("adaptive_halting", False)):
            total += (td + 1)
    return int(total)


def _estimate_looped_reasoner_params(in_dims: list[int], p: dict[str, Any], has_cond: bool) -> int:
    """Analytical parameter estimate for a weight-tied LoopedLatentReasoner node."""
    in_sum = max(1, sum(in_dims))
    hd = int(p["hidden_dim"])
    od = int(p["out_dim"])
    cl = max(1, int(p["core_layers"]))
    r_max = max(1, int(p["max_loop_steps"]))
    ff = max(16, int(round(hd * float(p.get("ffn_mult", 2.5)))))
    btype = str(p.get("block_type", "swiglu_res"))

    total = in_sum * hd + hd + 2 * hd  # prelude
    if has_cond:
        total += hd * 2 * hd + 2 * hd  # approx cond_film
    if btype == "swiglu_res":
        total += cl * (2 * hd + hd * 2 * ff + 2 * ff + ff * hd + hd)
    else:
        total += cl * (2 * hd + hd * ff + ff + ff * hd + hd)
    if r_max > 1:
        total += r_max * hd + (hd * 2 * hd + 2 * hd)  # step_emb + step_adaln
        inj = str(p.get("input_injection", "gated"))
        if inj == "gated":
            total += 2 * hd * hd + hd
        elif inj == "add":
            total += 1
        if bool(p.get("adaptive_halting", True)):
            total += 2 * hd + hd + 1
    total += 2 * hd + (hd * od + od if hd != od else 0) + 2 * od  # post_norm + coda
    return int(total)


def _estimate_looped_moe_reasoner_params(
    in_dims: list[int], p: dict[str, Any], has_cond: bool
) -> tuple[int, int]:
    """Return ``(total_params, active_params)`` for a weight-tied LoopedMoEReasoner node."""
    in_sum = max(1, sum(in_dims))
    hd = int(p["hidden_dim"])
    od = int(p["out_dim"])
    cl = max(1, int(p["core_layers"]))
    r_max = max(1, int(p["max_loop_steps"]))
    sh_ff = max(16, int(round(hd * float(p.get("shared_ffn_mult", 2.0)))))
    ex_ff = max(16, int(round(hd * float(p.get("expert_ffn_mult", 2.0)))))
    n_exp = max(2, int(p.get("num_experts", 8)))
    n_dom = max(1, int(p.get("num_domains", 4)))
    rmode = str(p.get("routing_mode", "domain_routed"))
    epd = max(1, n_exp // n_dom)
    eff_k = max(1, min(int(p.get("top_k", 2)), epd if rmode == "domain_routed" else n_exp))

    shared_base = in_sum * hd + hd + 2 * hd  # prelude
    if has_cond:
        shared_base += hd * 2 * hd + 2 * hd
    # Per-layer shared SwiGLU + MoE norm + router + residual scale
    per_layer_always = (
        (2 * hd + hd * 2 * sh_ff + 2 * sh_ff + sh_ff * hd + hd)
        + (2 * hd + hd * n_exp + n_exp + hd)
        + (1 if rmode == "hybrid_guided" else 0)
    )
    per_expert_layer = 3 * hd * ex_ff  # bias-free w_gate_up [D, 2F] + w_down [F, D]
    shared_base += cl * per_layer_always
    if r_max > 1:
        shared_base += r_max * hd + (hd * 2 * hd + 2 * hd)
        inj = str(p.get("input_injection", "gated"))
        if inj == "gated":
            shared_base += 2 * hd * hd + hd
        elif inj == "add":
            shared_base += 1
        if bool(p.get("adaptive_halting", True)):
            shared_base += 2 * hd + hd + 1
    shared_base += 2 * hd + (hd * od + od if hd != od else 0) + 2 * od
    total = int(shared_base + cl * n_exp * per_expert_layer)
    active = int(shared_base + cl * eff_k * per_expert_layer)
    return total, active


def _trace_macro_moe_domain_ownership(
    leaf_records: list[dict[str, Any]],
    converge_records: list[dict[str, Any]],
    router_rec: dict[str, Any],
) -> dict[str, int]:
    """Trace backward from each specialist branch of a ``domain_sparse_router`` stage.

    Returns ``{node_id: domain_idx}`` for leaf and converge nodes exclusively owned by
    domain ``domain_idx`` (0..num_domains-1), excluding shared/generalist/conditioning nodes.
    """
    router_id = str(router_rec["id"])
    has_shared = bool(router_rec.get("has_shared_branch", True))
    num_domains = int(router_rec.get("num_domains", 5))
    src_ids = [str(s) for s in router_rec.get("sources") or []]
    spec_offset = 1 if has_shared else 0
    if len(src_ids) < spec_offset + num_domains:
        return {}
    spec_roots = src_ids[spec_offset : spec_offset + num_domains]
    shared_roots: list[str] = []
    if has_shared and src_ids:
        shared_roots.append(src_ids[0])
    if router_rec.get("cond_source"):
        shared_roots.append(str(router_rec["cond_source"]))

    parents: dict[str, list[str]] = {}
    for lf in leaf_records:
        parents[str(lf["id"])] = []
    for cv in converge_records:
        cid = str(cv["id"])
        plist = [str(s) for s in cv.get("sources") or []]
        if cv.get("cond_source"):
            plist.append(str(cv["cond_source"]))
        parents[cid] = plist

    def _ancestors(roots: list[str]) -> set[str]:
        visited: set[str] = set()
        stack = [r for r in roots if r in parents]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for par in parents.get(cur, ()):
                if par not in visited and par in parents:
                    stack.append(par)
        return visited

    reach: list[set[str]] = [_ancestors([sr]) for sr in spec_roots]
    shared_reach = _ancestors(shared_roots)

    owner: dict[str, int] = {}
    for nid in parents:
        if nid == router_id or nid in shared_reach:
            continue
        matching = [d for d in range(num_domains) if nid in reach[d]]
        if len(matching) == 1:
            owner[nid] = matching[0]

    consumers: dict[str, list[str]] = {nid: [] for nid in parents}
    for cv in converge_records:
        cid = str(cv["id"])
        for par in parents.get(cid, ()):
            if par in consumers:
                consumers[par].append(cid)

    spec_root_to_dom = {sr: d for d, sr in enumerate(spec_roots)}
    changed = True
    while changed:
        changed = False
        for nid in list(owner.keys()):
            d = owner[nid]
            for cons in consumers.get(nid, ()):
                if cons == router_id and spec_root_to_dom.get(nid) == d and nid not in shared_roots:
                    continue
                if owner.get(cons) != d:
                    del owner[nid]
                    changed = True
                    break
    return owner


def extract_graph_blueprint(
    graph: GraphSpec,
    topo_order: list[str],
    errors: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Infer port shapes along ``topo_order`` and assemble a raw ``ModelSpec`` draft dict."""
    node_map = graph.node_map()
    port_shapes: dict[str, str] = {}

    # Pre-index incoming edges per node
    incoming_map: dict[str, list[GraphEdge]] = {nid: [] for nid in node_map}
    for e in graph.edges:
        if e.source in node_map and e.target in node_map:
            incoming_map[e.target].append(e)

    # Detect v3 hierarchical DAG: bidir_cnn, attention_converge, MoE backbone, or chained backbone (trunk/tokens input)
    is_v3_hierarchical = any(
        node_map[nid].type in {"bidir_cnn", "attention_converge"}
        or (
            node_map[nid].type == "backbone"
            and (
                int(resolve_node_params(node_map[nid]).get("moe_experts", 0)) >= 2
                or any(e.target_port in {"trunk", "tokens", "cond_token"} for e in incoming_map[nid])
            )
        )
        for nid in topo_order
    )

    # Runtime trace state during shape propagation
    block_by_node_port: dict[tuple[str, str], dict[str, Any]] = {}
    feat_state_by_node: dict[str, dict[str, Any]] = {}
    token_state_by_node: dict[str, dict[str, Any]] = {}
    head_specs: dict[str, dict[str, Any]] = {}
    head_nodes_seen: list[GraphNode] = []
    backbone_node: GraphNode | None = None
    backbone_nodes_all: list[GraphNode] = []
    converge_nodes_all: list[GraphNode] = []
    cnn_nodes_all: list[GraphNode] = []
    override_nodes: list[GraphNode] = []
    trainer_node: GraphNode | None = None
    selector_node: GraphNode | None = None
    v3_leaf_records: list[dict[str, Any]] = []
    v3_converge_records: list[dict[str, Any]] = []
    v3_collected_blocks: list[dict[str, Any]] = []
    v3_seen_blocks: set[str] = set()
    v3_param_total: int = 0
    v3_inactive_param_total: int = 0

    def _register_v3_block(blk: dict[str, Any]) -> None:
        if blk["name"] not in v3_seen_blocks:
            v3_seen_blocks.add(blk["name"])
            v3_collected_blocks.append(dict(blk))

    for nid in topo_order:
        node = node_map[nid]
        p = resolve_node_params(node)
        t = node.type

        if t == "visual_model":
            vdim = int(p["visual_emb_dim"])
            sdim = int(p["spatial_grid_dim"])
            port_shapes[f"{nid}.visual_emb"] = f"float32[{vdim}]" if vdim > 0 else "disabled[0]"
            port_shapes[f"{nid}.spatial_grid"] = f"float32[{sdim}]" if sdim > 0 else "disabled[0]"
            port_shapes[f"{nid}.salience"] = "float32[1]"
            port_shapes[f"{nid}.roi_box"] = "float32[4]"
            for pname in ("visual_emb", "spatial_grid", "salience", "roi_box"):
                bname, bdim, bdesc = resolve_sensor_port_block(node, pname)
                block_by_node_port[(nid, pname)] = {"name": bname, "dim": bdim, "description": bdesc}
        elif t == "text_encoder":
            bname, bdim, bdesc = resolve_sensor_port_block(node, "text_emb")
            port_shapes[f"{nid}.text_emb"] = f"float32[{bdim}]"
            block_by_node_port[(nid, "text_emb")] = {"name": bname, "dim": bdim, "description": bdesc}
        elif t == "state_block":
            bname, bdim, bdesc = resolve_sensor_port_block(node, "block")
            port_shapes[f"{nid}.block"] = f"float32[{bdim}]"
            block_by_node_port[(nid, "block")] = {"name": bname, "dim": bdim, "description": bdesc}
        elif t == "block_packer":
            inc = [e for e in incoming_map[nid] if e.target_port == "blocks"]
            blocks: list[dict[str, Any]] = []
            seen_names: set[str] = set()
            for e in inc:
                blk = block_by_node_port.get((e.source, e.source_port))
                if blk is None:
                    continue
                if blk["dim"] <= 0:
                    errors.append(
                        _err(
                            "invalid_dim",
                            f"Connected port {e.source}.{e.source_port} has non-positive dim={blk['dim']}",
                            node_id=e.source,
                            edge_id=e.id,
                            port=e.source_port,
                        )
                    )
                    continue
                if blk["name"] in seen_names:
                    errors.append(
                        _err(
                            "duplicate_block_name",
                            f"Duplicate input block name {blk['name']!r} entering block_packer {nid!r}",
                            node_id=nid,
                            edge_id=e.id,
                        )
                    )
                    continue
                seen_names.add(blk["name"])
                blocks.append(dict(blk))

            order_ov = parse_csv_str(p.get("order_override", ""))
            if order_ov:
                by_name = {b["name"]: b for b in blocks}
                reordered: list[dict[str, Any]] = []
                for req_name in order_ov:
                    if req_name in by_name:
                        reordered.append(by_name.pop(req_name))
                    else:
                        warnings.append(
                            _warn(
                                "unknown_order_override_block",
                                f"order_override references unconnected block {req_name!r}",
                                node_id=nid,
                            )
                        )
                reordered.extend(by_name.values())
                blocks = reordered

            fdim = sum(int(b["dim"]) for b in blocks)
            port_shapes[f"{nid}.blocks"] = f"blocks({fdim}D)"
            port_shapes[f"{nid}.features"] = f"float32[{fdim}]"
            feat_state_by_node[nid] = {
                "blocks": blocks,
                "frame_dim": fdim,
                "input_dim": fdim,
                "temporal": {"mode": "none"},
                "preprocess": None,
                "mask_indices": [],
                "mask_pre_stack": False,
            }
        elif t == "preprocess":
            inc = [e for e in incoming_map[nid] if e.target_port == "features"]
            up = feat_state_by_node.get(inc[0].source) if inc else None
            if up is not None:
                st = {
                    **up,
                    "blocks": [dict(b) for b in up["blocks"]],
                    "temporal": dict(up["temporal"]),
                    "preprocess": {"kind": str(p["kind"]), "clip": float(p["clip"])},
                }
                mask_idxs = parse_csv_ints(p.get("mask_indices", "")) if str(p.get("mask_indices", "")).strip() else []
                cur_dim = int(st["input_dim"])
                for idx in mask_idxs:
                    if idx < 0 or idx >= cur_dim:
                        errors.append(
                            _err(
                                "invalid_param",
                                f"preprocess.mask_indices contains out-of-range index {idx} for dim={cur_dim}",
                                node_id=nid,
                            )
                        )
                st["mask_indices"] = mask_idxs
                st["mask_pre_stack"] = st["temporal"].get("mode") != "frame_stack"
                feat_state_by_node[nid] = st
                shape_str = port_shapes.get(f"{inc[0].source}.{inc[0].source_port}", f"float32[{cur_dim}]")
                port_shapes[f"{nid}.features"] = shape_str
        elif t == "temporal":
            inc = [e for e in incoming_map[nid] if e.target_port == "features"]
            up = feat_state_by_node.get(inc[0].source) if inc else None
            if up is not None:
                fdim = int(up["frame_dim"])
                mode = str(p["mode"])
                st = {
                    **up,
                    "blocks": [dict(b) for b in up["blocks"]],
                }
                if mode == "frame_stack":
                    sf = int(p["stack_frames"])
                    sdim = fdim * sf
                    st["input_dim"] = sdim
                    st["temporal"] = {"mode": "frame_stack", "stack_frames": sf, "frame_dim": fdim}
                    port_shapes[f"{nid}.features"] = f"float32[{sdim}] (stack x{sf})"
                elif mode == "gru":
                    gh = int(p["gru_hidden_dim"])
                    gl = int(p["gru_layers"])
                    st["input_dim"] = fdim
                    st["temporal"] = {"mode": "gru", "gru_hidden_dim": gh, "gru_layers": gl}
                    port_shapes[f"{nid}.features"] = f"float32[T, {fdim}] (gru h={gh})"
                elif mode == "causal_tcn":
                    tc = int(p.get("tcn_channels", 32))
                    tl = int(p.get("tcn_layers", 3))
                    tk = int(p.get("tcn_kernel_size", 3))
                    st["input_dim"] = fdim
                    st["temporal"] = {
                        "mode": "causal_tcn",
                        "tcn_channels": tc,
                        "tcn_layers": tl,
                        "tcn_kernel_size": tk,
                    }
                    port_shapes[f"{nid}.features"] = f"float32[T, {fdim}] (tcn c={tc} L={tl})"
                else:
                    st["input_dim"] = fdim
                    st["temporal"] = {"mode": "none"}
                    port_shapes[f"{nid}.features"] = f"float32[{fdim}]"
                feat_state_by_node[nid] = st
        elif t == "bidir_cnn":
            cnn_nodes_all.append(node)
            inc_img = [e for e in incoming_map[nid] if e.target_port == "image_grid"]
            in_ch = int(p["in_channels"])
            gh = int(p["grid_h"])
            gw = int(p["grid_w"])
            tok_dim = int(p["token_dim"])
            cname = str(p.get("expert_name") or nid)
            img_block_name: str | None = None
            if inc_img:
                blk = block_by_node_port.get((inc_img[0].source, inc_img[0].source_port))
                if blk is not None:
                    port_shapes[f"{nid}.image_grid"] = f"grid[{in_ch}x{gh}x{gw}]"
                    _register_v3_block(blk)
                    img_block_name = str(blk["name"])
            else:
                img_block_name = f"{cname}_grid"
                _register_v3_block(
                    {
                        "name": img_block_name,
                        "dim": in_ch * gh * gw,
                        "description": f"2D raster [{in_ch}x{gh}x{gw}] for {cname}",
                    }
                )
            cnn_params = _estimate_bidir_cnn_params(p)
            v3_param_total += cnn_params
            tag = "BiDir" if p.get("bidirectional", True) else "UniDir"
            port_shapes[f"{nid}.token"] = f"token[{tok_dim}] ({tag} {p['num_stages']}S, {format_param_count(cnn_params)})"
            port_shapes[f"{nid}.visual_emb"] = f"float32[{tok_dim}]"
            block_by_node_port[(nid, "visual_emb")] = {
                "name": cname,
                "dim": tok_dim,
                "description": f"BidirCNN visual token ({in_ch}x{gh}x{gw})",
            }
            token_state_by_node[nid] = {"dim": tok_dim, "params": cnn_params, "name": cname}
            v3_leaf_records.append(
                {
                    "id": nid,
                    "kind": "bidir_cnn",
                    "name": cname,
                    "input_block": img_block_name,
                    "in_channels": in_ch,
                    "grid_h": gh,
                    "grid_w": gw,
                    "num_stages": int(p["num_stages"]),
                    "base_channels": int(p["base_channels"]),
                    "bidirectional": bool(p.get("bidirectional", True)),
                    "spatial_attention": bool(p.get("spatial_attention", True)),
                    "token_dim": tok_dim,
                    "est_params": cnn_params,
                }
            )
        elif t == "backbone":
            backbone_nodes_all.append(node)
            inc_f = [e for e in incoming_map[nid] if e.target_port == "features"]
            inc_b = [e for e in incoming_map[nid] if e.target_port == "block"]
            inc_stage = [e for e in incoming_map[nid] if e.target_port in {"tokens", "trunk"}]
            inc_cond = [e for e in incoming_map[nid] if e.target_port == "cond_token"]
            if not inc_f and not inc_b and not inc_stage:
                errors.append(
                    _err(
                        "missing_required_input",
                        f"Node {nid!r} (backbone) requires 'features', 'block', 'tokens', or 'trunk' input",
                        node_id=nid,
                        port="features",
                    )
                )

            if not is_v3_hierarchical:
                if backbone_node is not None:
                    errors.append(
                        _err(
                            "multiple_backbones",
                            f"Multiple backbone nodes found ({backbone_node.id!r} and {nid!r}); only one is supported",
                            node_id=nid,
                        )
                    )
                backbone_node = node
                up = feat_state_by_node.get(inc_f[0].source) if inc_f else None
                if up is None and inc_b:
                    nb_blocks: list[dict[str, Any]] = []
                    seen_nb: set[str] = set()
                    for e_b in inc_b:
                        blk = block_by_node_port.get((e_b.source, e_b.source_port))
                        if blk is not None and blk["name"] not in seen_nb:
                            seen_nb.add(blk["name"])
                            nb_blocks.append(dict(blk))
                    if nb_blocks:
                        tot_nb_dim = sum(int(b["dim"]) for b in nb_blocks)
                        up = {
                            "blocks": nb_blocks,
                            "frame_dim": tot_nb_dim,
                            "input_dim": tot_nb_dim,
                            "temporal": {"mode": "none"},
                            "preprocess": None,
                            "mask_indices": [],
                            "mask_pre_stack": False,
                        }
                if up is not None:
                    feat_state_by_node[nid] = up
                    src_e = inc_f[0] if inc_f else inc_b[0]
                    port_shapes[f"{nid}.{src_e.target_port}"] = port_shapes.get(
                        f"{src_e.source}.{src_e.source_port}", f"float32[{up['input_dim']}]"
                    )
                inc_c = [e for e in incoming_map[nid] if e.target_port == "film_cond"]
                if inc_c:
                    cblk = block_by_node_port.get((inc_c[0].source, inc_c[0].source_port))
                    if cblk is not None:
                        port_shapes[f"{nid}.film_cond"] = f"float32[{cblk['dim']}]"
            elif inc_stage or int(p.get("moe_experts", 0)) >= 2:
                # Unified Stage/Trunk Backbone (reuses original backbone node for Dense, Looped, AND Sparse MoE!)
                converge_nodes_all.append(node)
                in_dims: list[int] = []
                src_ids: list[str] = []
                if inc_stage:
                    for e in inc_stage:
                        tst = token_state_by_node.get(e.source)
                        if tst is not None:
                            in_dims.append(int(tst["dim"]))
                            src_ids.append(e.source)
                else:
                    # Standalone features/block -> MoE backbone: create zero-param identity leaf passthrough
                    in_dim_raw = 0
                    src_blocks: list[dict[str, Any]] = []
                    if inc_f and inc_f[0].source in feat_state_by_node:
                        up = feat_state_by_node[inc_f[0].source]
                        in_dim_raw = int(up["input_dim"])
                        src_blocks = list(up["blocks"])
                        port_shapes[f"{nid}.features"] = port_shapes.get(
                            f"{inc_f[0].source}.{inc_f[0].source_port}", f"float32[{in_dim_raw}]"
                        )
                    elif inc_b:
                        seen_b_m: set[str] = set()
                        for e_b in inc_b:
                            blk = block_by_node_port.get((e_b.source, e_b.source_port))
                            if blk is not None and blk["name"] not in seen_b_m:
                                seen_b_m.add(blk["name"])
                                src_blocks.append(dict(blk))
                        in_dim_raw = sum(int(b["dim"]) for b in src_blocks)
                        if src_blocks:
                            port_shapes[f"{nid}.block"] = (
                                f"float32[{in_dim_raw}] ({len(src_blocks)} blks)"
                                if len(src_blocks) > 1
                                else f"float32[{in_dim_raw}]"
                            )
                    for b in src_blocks:
                        _register_v3_block(b)
                    in_leaf_id = f"{nid}__in"
                    v3_leaf_records.append(
                        {
                            "id": in_leaf_id,
                            "kind": "leaf_identity",
                            "name": f"{nid}_input",
                            "input_blocks": [b["name"] for b in src_blocks],
                            "input_dim": max(1, in_dim_raw),
                            "token_dim": max(1, in_dim_raw),
                            "est_params": 0,
                        }
                    )
                    in_dims = [max(1, in_dim_raw)]
                    src_ids = [in_leaf_id]

                cond_id = inc_cond[0].source if inc_cond else None
                hd = int(p["hidden_dim"]) if int(p.get("hidden_dim", 0)) > 0 else max(32, sum(in_dims))
                out_dim = int(p["token_dim"]) if int(p.get("token_dim", 0)) > 0 else hd
                cl = max(1, int(p.get("num_layers", 2)))
                r_max = max(1, int(p.get("loop_steps", 1)))
                n_exp = int(p.get("moe_experts", 0))
                raw_inj = p.get("input_injection", True)
                inj_str = raw_inj if isinstance(raw_inj, str) else ("gated" if bool(raw_inj) else "none")
                btype = "swiglu_res" if str(p.get("arch", "swiglu_res")) == "swiglu_res" else "resmlp"

                if any(e.target_port == "tokens" for e in inc_stage):
                    port_shapes[f"{nid}.tokens"] = f"{len(in_dims)} tokens"
                if any(e.target_port == "trunk" for e in inc_stage):
                    port_shapes[f"{nid}.trunk_in"] = f"trunk[{sum(in_dims)}]"

                if n_exp >= 2:
                    moe_p_est = {
                        "hidden_dim": hd,
                        "out_dim": out_dim,
                        "core_layers": cl,
                        "max_loop_steps": r_max,
                        "shared_ffn_mult": float(p.get("ffn_mult", 2.0)),
                        "expert_ffn_mult": float(p.get("moe_expert_ffn_mult", 2.0)),
                        "num_experts": n_exp,
                        "top_k": int(p.get("moe_top_k", 2)),
                        "routing_mode": str(p.get("moe_routing_mode", "domain_routed")),
                        "num_domains": int(p.get("moe_num_domains", 4)),
                        "adaptive_halting": bool(p.get("adaptive_halting", False)),
                        "input_injection": inj_str,
                    }
                    moe_tot, moe_act = _estimate_looped_moe_reasoner_params(in_dims, moe_p_est, has_cond=bool(cond_id))
                    v3_param_total += moe_tot
                    v3_inactive_param_total += max(0, moe_tot - moe_act)
                    tk = int(p.get("moe_top_k", 2))
                    r_tag = f" ×{r_max}R" if r_max > 1 else ""
                    port_shapes[f"{nid}.token"] = (
                        f"token[{out_dim}] (MoE {n_exp}E/K{tk}{r_tag}, "
                        f"{format_param_count(moe_tot)}/{format_param_count(moe_act)}act)"
                    )
                    port_shapes[f"{nid}.trunk"] = (
                        f"trunk(MoE {format_param_count(v3_param_total)}/"
                        f"{format_param_count(v3_param_total - v3_inactive_param_total)}act{r_tag})"
                    )
                    token_state_by_node[nid] = {"dim": out_dim, "params": moe_tot, "name": node.title or nid}
                    v3_converge_records.append(
                        {
                            "id": nid,
                            "kind": "looped_moe_reasoner",
                            "stage_name": node.title or nid,
                            "sources": src_ids,
                            "cond_source": cond_id,
                            "hidden_dim": hd,
                            "out_dim": out_dim,
                            "core_layers": cl,
                            "max_loop_steps": r_max,
                            "shared_ffn_mult": float(p.get("ffn_mult", 2.0)),
                            "expert_ffn_mult": float(p.get("moe_expert_ffn_mult", 2.0)),
                            "num_experts": n_exp,
                            "top_k": tk,
                            "routing_mode": str(p.get("moe_routing_mode", "domain_routed")),
                            "num_domains": int(p.get("moe_num_domains", 4)),
                            "domain_block": str(p.get("moe_domain_block", "cross_asset_ctx")),
                            "domain_slice_offset": int(p.get("moe_domain_slice_offset", -4)),
                            "domain_prior_bias": float(p.get("moe_domain_prior_bias", 2.0)),
                            "moe_aux_weight": float(p.get("moe_aux_weight", 0.01)),
                            "adaptive_halting": bool(p.get("adaptive_halting", False)),
                            "ponder_prior": float(p.get("ponder_prior", 0.25)),
                            "ponder_kl_weight": float(p.get("ponder_kl_weight", 0.002)),
                            "input_injection": inj_str,
                            "dropout": float(p.get("dropout", 0.25)),
                            "est_params": moe_tot,
                            "est_active_params": moe_act,
                        }
                    )
                else:
                    lr_p_est = {
                        "hidden_dim": hd,
                        "out_dim": out_dim,
                        "core_layers": cl,
                        "max_loop_steps": r_max,
                        "ffn_mult": float(p.get("ffn_mult", 2.0)),
                        "block_type": btype,
                        "adaptive_halting": bool(p.get("adaptive_halting", False)),
                        "input_injection": inj_str,
                    }
                    lr_params = _estimate_looped_reasoner_params(in_dims, lr_p_est, has_cond=bool(cond_id))
                    v3_param_total += lr_params
                    r_tag = f" ×{r_max}R" if r_max > 1 else ""
                    adp_tag = " Adp" if (r_max > 1 and bool(p.get("adaptive_halting", False))) else ""
                    port_shapes[f"{nid}.token"] = f"token[{out_dim}] ({btype} {hd}D{r_tag}{adp_tag}, {format_param_count(lr_params)})"
                    port_shapes[f"{nid}.trunk"] = f"trunk(Looped {hd}D{r_tag}, {format_param_count(v3_param_total)})" if r_max > 1 else f"trunk({btype} {hd}D, {format_param_count(v3_param_total)})"
                    token_state_by_node[nid] = {"dim": out_dim, "params": lr_params, "name": node.title or nid}
                    v3_converge_records.append(
                        {
                            "id": nid,
                            "kind": "looped_reasoner",
                            "stage_name": node.title or nid,
                            "sources": src_ids,
                            "cond_source": cond_id,
                            "hidden_dim": hd,
                            "out_dim": out_dim,
                            "core_layers": cl,
                            "max_loop_steps": r_max,
                            "ffn_mult": float(p.get("ffn_mult", 2.0)),
                            "block_type": btype,
                            "adaptive_halting": bool(p.get("adaptive_halting", False)),
                            "ponder_prior": float(p.get("ponder_prior", 0.25)),
                            "ponder_kl_weight": float(p.get("ponder_kl_weight", 0.02)),
                            "input_injection": inj_str,
                            "dropout": float(p.get("dropout", 0.15)),
                            "est_params": lr_params,
                        }
                    )
            else:
                # Hierarchical v3 leaf expert mode (reusing backbone node!)
                in_dim = 0
                src_blocks = []
                if inc_f and inc_f[0].source in feat_state_by_node:
                    up = feat_state_by_node[inc_f[0].source]
                    in_dim = int(up["input_dim"])
                    src_blocks = list(up["blocks"])
                    port_shapes[f"{nid}.features"] = port_shapes.get(
                        f"{inc_f[0].source}.{inc_f[0].source_port}", f"float32[{in_dim}]"
                    )
                elif inc_b:
                    seen_b_l: set[str] = set()
                    for e_b in inc_b:
                        blk = block_by_node_port.get((e_b.source, e_b.source_port))
                        if blk is not None and blk["name"] not in seen_b_l:
                            seen_b_l.add(blk["name"])
                            src_blocks.append(dict(blk))
                    in_dim = sum(int(b["dim"]) for b in src_blocks)
                    if src_blocks:
                        port_shapes[f"{nid}.block"] = (
                            f"float32[{in_dim}] ({len(src_blocks)} blks)"
                            if len(src_blocks) > 1
                            else f"float32[{in_dim}]"
                        )
                for b in src_blocks:
                    _register_v3_block(b)

                est_p, eff_w, tok_dim = _estimate_leaf_backbone_params(max(1, in_dim), p)
                l_steps = int(p.get("loop_steps", 1))
                if l_steps > 1 and str(p["arch"]) not in {"linear", "mlp"}:
                    est_p += l_steps * eff_w + (2 * eff_w * eff_w + eff_w if bool(p.get("input_injection", True)) else 0)
                v3_param_total += est_p
                l_badge = f"×{l_steps}R" if l_steps > 1 else ""
                port_shapes[f"{nid}.token"] = f"token[{tok_dim}] ({p['arch']} w={eff_w}{l_badge}, {format_param_count(est_p)})"
                port_shapes[f"{nid}.trunk"] = f"trunk({p['arch']}{l_badge}, {format_param_count(est_p)})"
                token_state_by_node[nid] = {"dim": tok_dim, "params": est_p, "name": node.title or nid}
                v3_leaf_records.append(
                    {
                        "id": nid,
                        "kind": "leaf_backbone",
                        "name": node.title or nid,
                        "input_blocks": [b["name"] for b in src_blocks],
                        "input_dim": in_dim,
                        "arch": str(p["arch"]),
                        "num_layers": int(p["num_layers"]),
                        "hidden_dim": eff_w,
                        "token_dim": tok_dim,
                        "dropout": float(p.get("dropout", 0.1)),
                        "aux_head": str(p.get("aux_head", "none")),
                        "loop_steps": l_steps,
                        "adaptive_halting": bool(p.get("adaptive_halting", False)),
                        "ponder_prior": float(p.get("ponder_prior", 0.25)),
                        "ponder_kl_weight": float(p.get("ponder_kl_weight", 0.02)),
                        "input_injection": bool(p.get("input_injection", True)),
                        "est_params": est_p,
                    }
                )
        elif t == "attention_converge":
            converge_nodes_all.append(node)
            inc_toks = [e for e in incoming_map[nid] if e.target_port == "tokens"]
            inc_cond = [e for e in incoming_map[nid] if e.target_port == "cond_token"]
            inc_dom = [e for e in incoming_map[nid] if e.target_port == "domain_cond"]
            in_dims: list[int] = []
            src_ids: list[str] = []
            for e in inc_toks:
                tst = token_state_by_node.get(e.source)
                if tst is not None:
                    in_dims.append(int(tst["dim"]))
                    src_ids.append(e.source)
            cond_id = inc_cond[0].source if inc_cond else None
            rmode = str(p["routing_mode"])
            has_shared = bool(p.get("has_shared_branch", True))
            num_domains = int(p.get("num_domains", 5))
            domain_block = str(p.get("domain_block", "domain_routing_5d") or "").strip()
            domain_slice_offset = int(p.get("domain_slice_offset", -num_domains))

            if inc_dom:
                dblk = block_by_node_port.get((inc_dom[0].source, inc_dom[0].source_port))
                if dblk is not None:
                    _register_v3_block(dblk)
                    port_shapes[f"{nid}.domain_cond"] = f"float32[{dblk['dim']}]"
                    if not domain_block:
                        domain_block = str(dblk["name"])
            if rmode in {"domain_sparse_router", "hybrid_sparse_router"}:
                if domain_block and domain_block not in v3_seen_blocks:
                    for blk_cand in block_by_node_port.values():
                        if blk_cand["name"] == domain_block:
                            _register_v3_block(blk_cand)
                            break
                expected_branches = (1 + num_domains) if has_shared else num_domains
                if len(src_ids) != expected_branches:
                    errors.append(
                        _err(
                            "invalid_param",
                            f"attention_converge({nid}) with routing_mode={rmode!r} expects "
                            f"{expected_branches} token sources (has_shared_branch={has_shared}, "
                            f"num_domains={num_domains}), got {len(src_ids)}",
                            node_id=nid,
                            port="tokens",
                        )
                    )

            est_in_dims = in_dims
            if rmode == "domain_sparse_router" and in_dims:
                if has_shared and len(in_dims) >= 2:
                    est_in_dims = [in_dims[0], in_dims[1]]
                else:
                    est_in_dims = [in_dims[0]]
            c_params = _estimate_converge_params(est_in_dims, p, has_cond=bool(cond_id))
            v3_param_total += c_params
            out_dim = int(p["out_dim"])
            r_steps = int(p.get("loop_steps", 1))
            r_tag = f" ×{r_steps}R" if r_steps > 1 else ""
            port_shapes[f"{nid}.tokens"] = f"{len(in_dims)} tokens"
            if rmode == "domain_sparse_router":
                route_tag = f"1+{num_domains}D sparse" if has_shared else f"{num_domains}D sparse"
                port_shapes[f"{nid}.token"] = f"token[{out_dim}] ({route_tag}{r_tag}, {format_param_count(c_params)})"
            else:
                port_shapes[f"{nid}.token"] = f"token[{out_dim}] ({len(in_dims)}→1{r_tag}, {format_param_count(c_params)})"
            port_shapes[f"{nid}.trunk"] = f"trunk(attn_v3[{out_dim}]{r_tag}, {format_param_count(v3_param_total)})"
            token_state_by_node[nid] = {"dim": out_dim, "params": c_params, "name": str(p.get("stage_name") or nid)}
            v3_converge_records.append(
                {
                    "id": nid,
                    "kind": "attention_converge",
                    "stage_name": str(p.get("stage_name") or nid),
                    "sources": src_ids,
                    "cond_source": cond_id,
                    "num_layers": int(p["num_layers"]),
                    "num_heads": int(p["num_heads"]),
                    "token_dim": int(p["token_dim"]),
                    "out_dim": out_dim,
                    "ffn_mult": float(p.get("ffn_mult", 2.0)),
                    "routing_mode": rmode,
                    "has_shared_branch": has_shared,
                    "num_domains": num_domains,
                    "domain_block": domain_block,
                    "domain_slice_offset": domain_slice_offset,
                    "modality_dropout": float(p["modality_dropout"]),
                    "dropout": float(p.get("dropout", 0.1)),
                    "loop_steps": r_steps,
                    "adaptive_halting": bool(p.get("adaptive_halting", False)),
                    "ponder_prior": float(p.get("ponder_prior", 0.25)),
                    "ponder_kl_weight": float(p.get("ponder_kl_weight", 0.02)),
                    "input_injection": bool(p.get("input_injection", True)),
                    "est_params": c_params,
                }
            )
        elif t == "raw_spec_override":
            override_nodes.append(node)
            inc_f = [e for e in incoming_map[nid] if e.target_port == "features"]
            if inc_f and inc_f[0].source in feat_state_by_node:
                feat_state_by_node[nid] = feat_state_by_node[inc_f[0].source]
                port_shapes[f"{nid}.features"] = port_shapes.get(
                    f"{inc_f[0].source}.{inc_f[0].source_port}",
                    f"float32[{feat_state_by_node[nid]['input_dim']}]",
                )
        elif t in HEAD_NODE_TYPES:
            head_nodes_seen.append(node)
            hname, hcfg = head_node_to_spec_dict(node)
            if hname in head_specs:
                errors.append(
                    _err(
                        "duplicate_head_name",
                        f"Duplicate output head name {hname!r} on node {nid!r}",
                        node_id=nid,
                    )
                )
            else:
                head_specs[hname] = hcfg
            kind = hcfg["kind"]
            if kind == "trajectory":
                port_shapes[f"{nid}.head"] = f"trajectory[{hcfg['horizon']}x{hcfg['dim']}] ({hname})"
            else:
                port_shapes[f"{nid}.head"] = f"{kind}[{hcfg['dim']}] ({hname})"
        elif t == "dataset_source":
            if bool(p.get("use_synthetic", True)):
                port_shapes[f"{nid}.dataset"] = f"synthetic[{int(p.get('synthetic_samples', 360))}]"
            else:
                dp = str(p.get("data_path", "")).strip()
                port_shapes[f"{nid}.dataset"] = f"file({Path(dp).name})" if dp else "file(unset)"
        elif t == "trainer":
            trainer_node = node
            port_shapes[f"{nid}.artifact"] = f"onnx+pt ({int(p['epochs'])}ep)"
        elif t == "action_selector":
            selector_node = node
            port_shapes[f"{nid}.action"] = f"action({p['policy_head']})"

    # Structural check: need a backbone, attention_converge, or raw_spec_override
    if backbone_node is None and not converge_nodes_all and not override_nodes:
        errors.append(
            _err(
                "missing_backbone",
                "Graph must contain a 'backbone', 'attention_converge', or 'raw_spec_override' node",
            )
        )

    # Resolve upstream feature state from backbone or override node (classic v2) OR v3 hierarchical DAG
    model_node = backbone_node or (override_nodes[0] if override_nodes else None)
    feat_state: dict[str, Any] | None = feat_state_by_node.get(model_node.id) if model_node else None
    if is_v3_hierarchical and feat_state is None and v3_collected_blocks:
        total_v3_in = sum(int(b["dim"]) for b in v3_collected_blocks)
        feat_state = {
            "blocks": v3_collected_blocks,
            "frame_dim": total_v3_in,
            "input_dim": total_v3_in,
            "temporal": {"mode": "none"},
            "preprocess": None,
            "mask_indices": [],
            "mask_pre_stack": False,
        }

    # Check if raw_spec_override provides full spec (allowing standalone Agent override!)
    override_payload: dict[str, Any] = {}
    for ov_node in override_nodes:
        ov_p = resolve_node_params(ov_node)
        sp = str(ov_p.get("spec_path", "") or "").strip()
        if sp and Path(sp).is_file():
            try:
                file_obj = json.loads(Path(sp).read_text(encoding="utf-8"))
                if isinstance(file_obj, dict):
                    override_payload = deep_merge_dict(override_payload, file_obj)
            except Exception as exc:
                errors.append(_err("invalid_spec_file", f"Failed reading spec_path {sp!r}: {exc}", node_id=ov_node.id))
        raw_j = str(ov_p.get("override_json", "{}") or "{}").strip()
        if raw_j:
            try:
                inline_obj = json.loads(raw_j)
                if isinstance(inline_obj, dict):
                    override_payload = deep_merge_dict(override_payload, inline_obj)
            except json.JSONDecodeError:
                pass  # Already reported in _validate_node_params

    if not head_specs and "heads" not in override_payload and "head" not in override_payload:
        errors.append(_err("missing_head", "Graph must contain at least one output head node (head_*)"))

    if feat_state is None and "input_dim" not in override_payload:
        errors.append(
            _err(
                "missing_features",
                "Model backbone has no resolved input features (wire sensor -> block_packer -> backbone)",
                node_id=model_node.id if model_node else None,
            )
        )

    # Check action_selector policy_head warning if named head doesn't exist
    if selector_node is not None and head_specs:
        sel_p = resolve_node_params(selector_node)
        ph = str(sel_p.get("policy_head", "")).strip()
        if ph and ph not in head_specs:
            warnings.append(
                _warn(
                    "policy_head_not_found",
                    f"action_selector.policy_head={ph!r} not in graph heads {list(head_specs.keys())}",
                    node_id=selector_node.id,
                )
            )

    # Assemble draft ModelSpec dict
    has_v3_head_feats = any(
        (
            resolve_node_params(hn).get("uncertainty_mode", "softmax") != "softmax"
            or resolve_node_params(hn).get("distribution", "point") != "point"
        )
        for hn in head_nodes_seen
    )
    use_v3_schema = bool(is_v3_hierarchical or has_v3_head_feats)
    spec_dict: dict[str, Any] = {
        "schema_version": 3 if use_v3_schema else 2,
        "name": graph.name or "untitled_pipeline",
    }

    if feat_state is not None:
        blocks = feat_state["blocks"]
        frame_dim = int(feat_state["frame_dim"])
        input_dim = int(feat_state["input_dim"])
        temporal_cfg = dict(feat_state["temporal"])

        spec_dict["input_dim"] = input_dim
        if blocks:
            spec_dict["input_blocks"] = blocks
        spec_dict["temporal"] = temporal_cfg

        # Preprocess rules & input_mask
        prep = feat_state.get("preprocess")
        if prep is not None:
            kind = prep["kind"]
            clip = float(prep["clip"])
            if kind == "block_scale" and blocks:
                rules: list[dict[str, Any]] = []
                n_frames = int(temporal_cfg.get("stack_frames", 1)) if temporal_cfg.get("mode") == "frame_stack" else 1
                for f_idx in range(n_frames):
                    offset = f_idx * frame_dim
                    for b in blocks:
                        bdim = int(b["dim"])
                        rules.append({"mode": "block_scale", "slice": [offset, offset + bdim]})
                        offset += bdim
                spec_dict["preprocess_rules"] = rules
            else:
                spec_dict["preprocess_rules"] = [{"mode": kind}]
            spec_dict.setdefault("metadata", {})["graph_preprocess"] = {"kind": kind, "clip": clip}

        mask_idxs: list[int] = feat_state.get("mask_indices") or []
        if mask_idxs and input_dim > 0:
            mask = [1.0] * input_dim
            if temporal_cfg.get("mode") == "frame_stack" and feat_state.get("mask_pre_stack"):
                sf = int(temporal_cfg["stack_frames"])
                for idx in mask_idxs:
                    if 0 <= idx < frame_dim:
                        for f_idx in range(sf):
                            mask[f_idx * frame_dim + idx] = 0.0
            else:
                for idx in mask_idxs:
                    if 0 <= idx < input_dim:
                        mask[idx] = 0.0
            spec_dict["input_mask"] = mask

    if backbone_node is not None:
        bp = resolve_node_params(backbone_node)
        spec_dict["arch"] = str(bp["arch"])
        tp = int(bp["target_params"])
        if tp > 0 and spec_dict["arch"] != "linear":
            spec_dict["target_params"] = tp
        nl = int(bp["num_layers"])
        if spec_dict["arch"] != "linear":
            spec_dict["num_layers"] = nl
        spec_dict["hidden_activation"] = str(bp["activation"])
        spec_dict["norm"] = str(bp["norm"])
        spec_dict["dropout"] = float(bp["dropout"])
        spec_dict["l2"] = float(bp["l2"])

        # Resolve optional FiLM conditioning slice
        inc_c = [e for e in incoming_map[backbone_node.id] if e.target_port == "film_cond"]
        if inc_c and feat_state is not None:
            cblk = block_by_node_port.get((inc_c[0].source, inc_c[0].source_port))
            if cblk is not None:
                cname = cblk["name"]
                offset = 0
                found_slice: list[int] | None = None
                for b in feat_state["blocks"]:
                    bdim = int(b["dim"])
                    if b["name"] == cname:
                        if feat_state["temporal"].get("mode") == "frame_stack":
                            sf = int(feat_state["temporal"]["stack_frames"])
                            base_off = (sf - 1) * int(feat_state["frame_dim"])
                            found_slice = [base_off + offset, base_off + offset + bdim]
                        else:
                            found_slice = [offset, offset + bdim]
                        break
                    offset += bdim
                if found_slice is not None:
                    spec_dict["film_cond_slice"] = found_slice
                else:
                    errors.append(
                        _err(
                            "film_cond_not_in_blocks",
                            f"FiLM conditioning block {cname!r} must also be wired into block_packer",
                            node_id=backbone_node.id,
                            edge_id=inc_c[0].id,
                            port="film_cond",
                        )
                    )

    if head_specs:
        spec_dict["heads"] = head_specs
        # Persist explicit binary thresholds cleanly
        bin_thresholds = {
            hname: float(hcfg["threshold"])
            for hname, hcfg in head_specs.items()
            if hcfg.get("kind") == "binary" and hcfg.get("threshold") is not None
        }
        if len(head_specs) == 1 and len(bin_thresholds) == 1:
            spec_dict["threshold"] = next(iter(bin_thresholds.values()))
        elif bin_thresholds:
            spec_dict["threshold"] = bin_thresholds

    # Apply Agent raw_spec_override escape hatch!
    if override_payload:
        explicit_width_override = (
            ("hidden" in override_payload or "hidden_dim" in override_payload)
            and "target_params" not in override_payload
        )
        if explicit_width_override:
            spec_dict.pop("target_params", None)
        if "heads" in override_payload and isinstance(override_payload["heads"], dict):
            # Replace heads cleanly if override declares heads
            spec_dict["heads"] = override_payload["heads"]
            ov_rest = {k: v for k, v in override_payload.items() if k != "heads"}
            spec_dict = deep_merge_dict(spec_dict, ov_rest)
        elif "head" in override_payload and "heads" not in override_payload:
            spec_dict.pop("heads", None)
            spec_dict = deep_merge_dict(spec_dict, override_payload)
        else:
            spec_dict = deep_merge_dict(spec_dict, override_payload)

    if is_v3_hierarchical and converge_nodes_all:
        top_conv = converge_nodes_all[-1]
        top_stage = v3_converge_records[-1]
        top_dim = int(top_stage["out_dim"])
        # Estimate head parameter counts on top of hierarchical convergence trunk
        head_params = 0
        v3_heads_meta: dict[str, Any] = {}
        for hn in head_nodes_seen:
            hp = resolve_node_params(hn)
            hname = str(hp["head_name"])
            if hn.type == "head_categorical":
                dim = int(hp["dim"])
                head_params += top_dim * dim + dim
                if hp.get("uncertainty_mode") == "evidential":
                    if hp.get("density_gate", True):
                        head_params += 2 * top_dim + 1  # latent centroid & scale + beta
                    v3_heads_meta[hname] = {
                        "uncertainty_mode": "evidential",
                        "density_gate": bool(hp.get("density_gate", True)),
                        "abstain_vacuity_max": float(hp.get("abstain_vacuity_max", 0.65)),
                    }
            elif hn.type == "head_continuous":
                dim = int(hp["dim"])
                dist = str(hp.get("distribution", "point"))
                if dist.startswith("mdn_"):
                    comp = int(hp.get("mdn_components", 4))
                    mult = 4 if dist == "mdn_student_t" else 3
                    head_params += top_dim * (dim * comp * mult) + (dim * comp * mult)
                    v3_heads_meta[hname] = {
                        "distribution": dist,
                        "mdn_components": comp,
                        "mdn_sigma_min": float(hp.get("mdn_sigma_min", 0.002)),
                        "mdn_decode": str(hp.get("mdn_decode", "mean")),
                    }
                else:
                    head_params += top_dim * dim + dim
            else:
                dim = int(hp.get("dim", 1)) * int(hp.get("horizon", 1))
                head_params += top_dim * dim + dim

        # Account for Macro-MoE upstream subgraph sparse dispatch in est_active_params
        macro_inactive_extra = 0
        macro_moe_summaries: list[dict[str, Any]] = []
        rec_by_id: dict[str, dict[str, Any]] = {
            str(r["id"]): r for r in (v3_leaf_records + v3_converge_records)
        }
        for st_rec in v3_converge_records:
            if (
                st_rec.get("kind") == "attention_converge"
                and st_rec.get("routing_mode") == "domain_sparse_router"
            ):
                n_dom_r = int(st_rec.get("num_domains", 5))
                owner_map = _trace_macro_moe_domain_ownership(v3_leaf_records, v3_converge_records, st_rec)
                if owner_map:
                    dom_tot = [0] * n_dom_r
                    dom_act = [0] * n_dom_r
                    dom_inact = [0] * n_dom_r
                    for own_nid, d_idx in owner_map.items():
                        rec = rec_by_id.get(own_nid)
                        if rec is not None and 0 <= d_idx < n_dom_r:
                            rt = int(rec.get("est_params", 0))
                            ra = int(rec.get("est_active_params", rt))
                            dom_tot[d_idx] += rt
                            dom_act[d_idx] += ra
                            dom_inact[d_idx] += max(0, rt - ra)
                    max_dom_act = max(dom_act) if dom_act else 0
                    sum_dom_tot = sum(dom_tot)
                    sum_dom_inact = sum(dom_inact)
                    macro_inactive_extra += max(0, (sum_dom_tot - max_dom_act) - sum_dom_inact)
                    macro_moe_summaries.append(
                        {
                            "router_id": str(st_rec["id"]),
                            "num_domains": n_dom_r,
                            "has_shared_branch": bool(st_rec.get("has_shared_branch", True)),
                            "domain_est_params": dom_tot,
                            "max_domain_est_params": max(dom_tot) if dom_tot else 0,
                            "avg_domain_est_params": int(round(sum_dom_tot / max(1, n_dom_r))),
                        }
                    )

        total_dag_params = int(v3_param_total + head_params)
        active_dag_params = int(max(1, total_dag_params - (v3_inactive_param_total + macro_inactive_extra)))
        spec_dict["arch"] = "resmlp"
        spec_dict["num_layers"] = len(v3_converge_records)
        spec_dict["hidden_dim"] = top_dim
        spec_dict["hidden"] = [top_dim] * len(v3_converge_records)
        spec_dict["param_count"] = total_dag_params

        stage_b_meta: dict[str, Any] = {}
        if selector_node is not None:
            sp = resolve_node_params(selector_node)
            ego_e = [e for e in incoming_map[selector_node.id] if e.target_port == "ego_state"]
            mac_e = [e for e in incoming_map[selector_node.id] if e.target_port == "slow_macro"]
            stage_b_meta = {
                "market_rule": str(sp.get("market_rule", "generic")),
                "fee_bps": float(sp.get("fee_bps", 5.0)),
                "min_rebalance_delta": float(sp.get("min_rebalance_delta", 0.05)),
                "abstain_to_flat": bool(sp.get("abstain_to_flat", True)),
                "ego_state_block": block_by_node_port[(ego_e[0].source, ego_e[0].source_port)]["name"] if ego_e else None,
                "slow_macro_block": block_by_node_port[(mac_e[0].source, mac_e[0].source_port)]["name"] if mac_e else None,
            }

        v3_topo_payload: dict[str, Any] = {
            "kind": "hierarchical_multi_expert",
            "leaf_experts": v3_leaf_records,
            "convergence_stages": v3_converge_records,
            "probabilistic_heads": v3_heads_meta,
            "stage_b_execution": stage_b_meta,
            "est_total_params": total_dag_params,
            "est_active_params": active_dag_params,
        }
        if macro_moe_summaries:
            v3_topo_payload["macro_moe_summary"] = (
                macro_moe_summaries[0] if len(macro_moe_summaries) == 1 else macro_moe_summaries
            )
        spec_dict.setdefault("metadata", {})["v3_topology"] = v3_topo_payload

        top_kind = str(top_stage.get("kind", "attention_converge"))
        if (
            top_kind == "attention_converge"
            and str(top_stage.get("routing_mode", "")) in {"domain_sparse_router", "hybrid_sparse_router"}
        ) or macro_moe_summaries:
            port_shapes[f"{top_conv.id}.trunk"] = (
                f"trunk(MacroMoE {format_param_count(total_dag_params)}/"
                f"{format_param_count(active_dag_params)}act)"
            )
        elif top_kind == "looped_moe_reasoner":
            r_top = int(top_stage.get("max_loop_steps", 1))
            r_tag = f" ×{r_top}R" if r_top > 1 else ""
            port_shapes[f"{top_conv.id}.trunk"] = (
                f"trunk(MoE {format_param_count(total_dag_params)}/"
                f"{format_param_count(active_dag_params)}act{r_tag})"
            )
        elif top_kind == "looped_reasoner":
            r_top = int(top_stage.get("max_loop_steps", 1))
            hd_top = int(top_stage.get("hidden_dim", top_dim))
            r_tag = f" ×{r_top}R" if r_top > 1 else ""
            port_shapes[f"{top_conv.id}.trunk"] = (
                f"trunk(Looped {hd_top}D{r_tag}, {format_param_count(total_dag_params)})"
                if r_top > 1
                else f"trunk(backbone {hd_top}D, {format_param_count(total_dag_params)})"
            )
        else:
            port_shapes[f"{top_conv.id}.trunk"] = f"trunk(v3_dag, {format_param_count(total_dag_params)})"

    # Stamp trainer metadata into blueprint return bundle
    blueprint = {
        "spec_dict": spec_dict,
        "backbone_node_id": backbone_node.id if backbone_node else (converge_nodes_all[-1].id if converge_nodes_all else None),
        "override_node_ids": [n.id for n in override_nodes],
        "trainer_node_id": trainer_node.id if trainer_node else None,
        "selector_node_id": selector_node.id if selector_node else None,
        "is_v3_hierarchical": is_v3_hierarchical,
    }
    return blueprint, port_shapes


def resolve_blueprint_to_modelspec(blueprint: dict[str, Any]) -> ModelSpec:
    """Instantiate and parameter-budget-solve ``ModelSpec`` from an extracted blueprint."""
    spec_dict = dict(blueprint["spec_dict"])
    if blueprint.get("is_v3_hierarchical"):
        v3_est = int((spec_dict.get("metadata") or {}).get("v3_topology", {}).get("est_total_params", 0))
        base = ModelSpec.from_dict(spec_dict)
        base.param_count = v3_est if v3_est > 0 else count_parameters(base)
        return base

    target_params = spec_dict.get("target_params")
    arch = spec_dict.get("arch", "auto")
    num_layers = spec_dict.get("num_layers")

    # Ensure valid initial widths before budget solving if hidden/hidden_dim omitted
    if arch == "mlp" and not spec_dict.get("hidden") and not spec_dict.get("hidden_dim"):
        nl = int(num_layers) if num_layers is not None else 2
        spec_dict["hidden"] = [32] * max(1, nl)

    base = ModelSpec.from_dict(spec_dict)
    if target_params is not None and int(target_params) > 0 and base.arch != "linear":
        solved = resolve_spec_for_budget(
            base,
            target_params=int(target_params),
            num_layers=int(num_layers) if num_layers is not None else None,
            arch=arch,  # type: ignore[arg-type]
        )
        return solved

    base.param_count = count_parameters(base)
    return base


def validate_graph(graph: GraphSpec | dict[str, Any]) -> dict[str, Any]:
    """Validate a ``GraphSpec`` (or raw dict) and infer port shapes + model summary."""
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    try:
        g = graph if isinstance(graph, GraphSpec) else GraphSpec.from_dict(graph)
    except Exception as exc:
        return {
            "valid": False,
            "errors": [_err("malformed_graph", f"Failed to parse GraphSpec: {exc}")],
            "warnings": [],
            "topo_order": [],
            "port_shapes": {},
            "summary": {},
        }

    # 1. Node ID uniqueness & unknown types & param checks
    valid_nodes: dict[str, GraphNode] = {}
    for node in g.nodes:
        if not node.id or not node.id.strip():
            errors.append(_err("invalid_node_id", "Node id must be non-empty"))
            continue
        if node.id in valid_nodes:
            errors.append(_err("duplicate_node_id", f"Duplicate node id: {node.id!r}", node_id=node.id))
            continue
        if node.type not in NODE_CATALOG:
            errors.append(
                _err(
                    "unknown_node_type",
                    f"Unknown node type {node.type!r} on node {node.id!r}",
                    node_id=node.id,
                )
            )
            continue
        valid_nodes[node.id] = node
        _validate_node_params(node, errors, warnings)

    # 2. Edge endpoint, port existence, port type compatibility, multi-input checks
    valid_edges: list[GraphEdge] = []
    topo_edges: list[GraphEdge] = []
    seen_edge_ids: set[str] = set()
    incoming_by_port: dict[tuple[str, str], list[GraphEdge]] = {}

    for edge in g.edges:
        if edge.id in seen_edge_ids:
            warnings.append(_warn("duplicate_edge_id", f"Duplicate edge id: {edge.id!r}", edge_id=edge.id))
        seen_edge_ids.add(edge.id)

        if edge.source not in valid_nodes:
            errors.append(
                _err(
                    "dangling_edge",
                    f"Edge {edge.id!r} references missing/invalid source node {edge.source!r}",
                    edge_id=edge.id,
                )
            )
            continue
        if edge.target not in valid_nodes:
            errors.append(
                _err(
                    "dangling_edge",
                    f"Edge {edge.id!r} references missing/invalid target node {edge.target!r}",
                    edge_id=edge.id,
                )
            )
            continue
        if edge.source == edge.target:
            errors.append(
                _err(
                    "cycle_detected",
                    f"Self-loop edge {edge.id!r} on node {edge.source!r}",
                    node_id=edge.source,
                    edge_id=edge.id,
                )
            )
            continue

        # Any edge between two valid distinct nodes participates in cycle detection
        topo_edges.append(edge)

        src_node = valid_nodes[edge.source]
        dst_node = valid_nodes[edge.target]
        src_ports = _port_lookup(src_node.type, "outputs")
        dst_ports = _port_lookup(dst_node.type, "inputs")

        if edge.source_port not in src_ports:
            errors.append(
                _err(
                    "unknown_port",
                    f"Unknown output port {edge.source_port!r} on node {src_node.id!r} ({src_node.type})",
                    node_id=src_node.id,
                    edge_id=edge.id,
                    port=edge.source_port,
                )
            )
            continue
        if edge.target_port not in dst_ports:
            errors.append(
                _err(
                    "unknown_port",
                    f"Unknown input port {edge.target_port!r} on node {dst_node.id!r} ({dst_node.type})",
                    node_id=dst_node.id,
                    edge_id=edge.id,
                    port=edge.target_port,
                )
            )
            continue

        src_type = src_ports[edge.source_port]["type"]
        dst_port_def = dst_ports[edge.target_port]
        dst_type = dst_port_def["type"]
        if src_type != dst_type:
            errors.append(
                _err(
                    "port_type_mismatch",
                    f"Port type mismatch on {edge.id!r}: {src_node.id}.{edge.source_port} ({src_type}) -> "
                    f"{dst_node.id}.{edge.target_port} ({dst_type})",
                    node_id=dst_node.id,
                    edge_id=edge.id,
                    port=edge.target_port,
                )
            )
            continue

        key = (edge.target, edge.target_port)
        incoming_by_port.setdefault(key, []).append(edge)
        if not dst_port_def.get("multi", False) and len(incoming_by_port[key]) > 1:
            errors.append(
                _err(
                    "multiple_inputs_not_allowed",
                    f"Input port {dst_node.id}.{edge.target_port} does not accept multiple connections",
                    node_id=dst_node.id,
                    edge_id=edge.id,
                    port=edge.target_port,
                )
            )
            continue

        valid_edges.append(edge)

    # 3. Missing required inputs
    for nid, node in valid_nodes.items():
        for inp in NODE_CATALOG[node.type]["inputs"]:
            if not inp.get("optional", False):
                if not incoming_by_port.get((nid, inp["name"])):
                    errors.append(
                        _err(
                            "missing_required_input",
                            f"Node {nid!r} ({node.type}) missing required input port {inp['name']!r}",
                            node_id=nid,
                            port=inp["name"],
                        )
                    )

    # 4. Kahn topological sort (cycle detection)
    in_degree: dict[str, int] = {nid: 0 for nid in valid_nodes}
    adj: dict[str, list[str]] = {nid: [] for nid in valid_nodes}
    for edge in topo_edges:
        adj[edge.source].append(edge.target)
        in_degree[edge.target] += 1

    # Deterministic order: sort roots by canvas (x, y, id)
    roots = sorted(
        (nid for nid, deg in in_degree.items() if deg == 0),
        key=lambda nid: (valid_nodes[nid].x, valid_nodes[nid].y, nid),
    )
    queue: deque[str] = deque(roots)
    topo_order: list[str] = []

    while queue:
        cur = queue.popleft()
        topo_order.append(cur)
        ready_next: list[str] = []
        for nxt in adj[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                ready_next.append(nxt)
        if ready_next:
            ready_next.sort(key=lambda nid: (valid_nodes[nid].x, valid_nodes[nid].y, nid))
            queue.extend(ready_next)

    if len(topo_order) < len(valid_nodes):
        cyclic_ids = sorted(nid for nid in valid_nodes if nid not in set(topo_order))
        errors.append(
            _err(
                "cycle_detected",
                f"Graph contains a cycle involving nodes: {', '.join(cyclic_ids)}",
                node_id=cyclic_ids[0],
            )
        )

    # 5. Shape inference & summary resolution
    port_shapes: dict[str, str] = {}
    summary: dict[str, Any] = {}

    if len(topo_order) == len(valid_nodes) and valid_nodes:
        # Build clean subgraph view for extraction
        clean_graph = GraphSpec(
            schema_version=g.schema_version,
            name=g.name,
            description=g.description,
            nodes=[valid_nodes[nid] for nid in topo_order],
            edges=valid_edges,
            metadata=g.metadata,
        )
        blueprint, port_shapes = extract_graph_blueprint(clean_graph, topo_order, errors, warnings)

        if not errors:
            try:
                solved_spec = resolve_blueprint_to_modelspec(blueprint)
                trunk_shape = f"trunk({solved_spec.arch}, {format_param_count(solved_spec.param_count)})"
                if blueprint["backbone_node_id"] and not blueprint.get("is_v3_hierarchical"):
                    port_shapes[f"{blueprint['backbone_node_id']}.trunk"] = trunk_shape
                for ov_id in blueprint["override_node_ids"]:
                    port_shapes[f"{ov_id}.trunk"] = trunk_shape

                summary = {
                    "input_dim": solved_spec.input_dim,
                    "frame_dim": solved_spec.frame_dim,
                    "temporal_mode": solved_spec.temporal_mode,
                    "arch": solved_spec.arch,
                    "param_count": solved_spec.param_count,
                    "hidden": list(solved_spec.hidden),
                    "heads": {name: hs.to_dict() for name, hs in solved_spec.resolved_heads.items()},
                    "input_blocks": [b.to_dict() for b in solved_spec.resolved_blocks],
                }
            except Exception as exc:
                errors.append(_err("spec_resolution_failed", f"Failed to resolve ModelSpec: {exc}"))

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "topo_order": topo_order,
        "port_shapes": port_shapes,
        "summary": summary,
    }
