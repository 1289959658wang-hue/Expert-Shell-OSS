"""Parameter-budget solver, sizing presets, and blueprint exporter.

Lets users configure a decision model either by explicit layer widths OR by
specifying a target parameter count + layer depth + architecture family, then
export a clean self-describing blueprint (``spec.json`` + ``data_contract.json``
+ optional skeleton ONNX) ready for standardized training.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .model import ExpertNet, build_model
from .spec import ArchKind, ModelSpec

SIZE_PRESETS: dict[str, dict[str, Any]] = {
    "nano": {"target_params": 8_000, "num_layers": 1, "arch": "mlp"},
    "tiny": {"target_params": 32_000, "num_layers": 2, "arch": "mlp"},
    "small": {"target_params": 120_000, "num_layers": 2, "arch": "resmlp"},
    "medium": {"target_params": 500_000, "num_layers": 3, "arch": "resmlp"},
    "large": {"target_params": 2_500_000, "num_layers": 2, "arch": "swiglu_res"},
}


def count_parameters(spec_or_model: ModelSpec | ExpertNet) -> int:
    """Return exact trainable parameter count for a ModelSpec or instantiated ExpertNet."""
    if isinstance(spec_or_model, ExpertNet):
        return spec_or_model.count_parameters()
    return build_model(spec_or_model).count_parameters()


def _spec_with_width(base: ModelSpec, width: int, num_layers: int, ffn_mult: float) -> ModelSpec:
    d = base.to_dict()
    arch = d.get("arch", "mlp")
    if arch == "linear":
        d["hidden"] = []
        d.pop("hidden_dim", None)
        d.pop("num_layers", None)
        d.pop("ffn_dim", None)
    elif arch == "mlp":
        d["hidden"] = [width] * num_layers
        d["hidden_dim"] = width
        d["num_layers"] = num_layers
    else:
        ffn = max(8, int(round((width * ffn_mult) / 8.0)) * 8)
        d["hidden"] = [width] * num_layers
        d["hidden_dim"] = width
        d["num_layers"] = num_layers
        d["ffn_dim"] = ffn
    return ModelSpec.from_dict(d)


def resolve_spec_for_budget(
    spec: ModelSpec,
    *,
    target_params: int | None = None,
    num_layers: int | None = None,
    arch: ArchKind | None = None,
    ffn_mult: float = 2.0,
    width_align: int = 8,
    min_width: int = 8,
    max_width: int = 4096,
) -> ModelSpec:
    """Solve hidden width so exact trainable parameters land closest to ``target_params``.

    Widths are aligned to ``width_align`` (default 8) for SIMD/AVX2 CPU cache efficiency.
    """
    raw = spec.to_dict()
    if arch is not None:
        raw["arch"] = arch
    if num_layers is not None:
        raw["num_layers"] = int(num_layers)
    if target_params is not None:
        raw["target_params"] = int(target_params)

    resolved_arch = raw.get("arch", "auto")
    budget = raw.get("target_params")

    if budget is None or resolved_arch == "linear":
        out = ModelSpec.from_dict(raw)
        out.param_count = count_parameters(out)
        return out

    if resolved_arch == "auto":
        raw["arch"] = "resmlp" if int(budget) >= 80_000 else "mlp"
    layers = int(raw.get("num_layers") or (len(raw.get("hidden", [])) if raw.get("hidden") else 2))
    layers = max(1, layers)
    raw["num_layers"] = layers
    # Seed valid initial hidden so ModelSpec construction passes before binary search
    raw["hidden"] = [min_width] * layers
    raw["hidden_dim"] = min_width
    base = ModelSpec.from_dict(raw)

    # Search grid of aligned widths via binary search
    lo_step = max(1, min_width // width_align)
    hi_step = max(lo_step, max_width // width_align)
    budget_i = int(budget)

    cache: dict[int, tuple[int, ModelSpec]] = {}

    def eval_step(step: int) -> tuple[int, ModelSpec]:
        if step not in cache:
            w = step * width_align
            cand = _spec_with_width(base, w, layers, ffn_mult)
            cache[step] = (count_parameters(cand), cand)
        return cache[step]

    lo, hi = lo_step, hi_step
    while lo < hi:
        mid = (lo + hi) // 2
        p_mid, _ = eval_step(mid)
        if p_mid < budget_i:
            lo = mid + 1
        else:
            hi = mid

    # Compare lo and lo - 1 to pick closest match
    best_step = lo
    best_params, best_spec = eval_step(lo)
    if lo > lo_step:
        prev_params, prev_spec = eval_step(lo - 1)
        if abs(prev_params - budget_i) < abs(best_params - budget_i):
            best_step = lo - 1
            best_params, best_spec = prev_params, prev_spec

    best_spec = copy.deepcopy(best_spec)
    best_spec.target_params = budget_i
    best_spec.param_count = best_params
    return best_spec


def build_data_contract(spec: ModelSpec) -> dict[str, Any]:
    """Generate a machine-readable training dataset contract matching ``spec``."""
    blocks = [b.to_dict() for b in spec.resolved_blocks]
    heads = {name: hs.to_dict() for name, hs in spec.resolved_heads.items()}

    if spec.is_stateful:
        x_shape_desc = f"[N, T, {spec.input_dim}] (sequence) or [N, {spec.input_dim}] (single-step)"
    else:
        x_shape_desc = f"[N, {spec.input_dim}]"

    targets: dict[str, Any] = {}
    for hname, hs in spec.resolved_heads.items():
        if hs.kind == "binary":
            targets[hname] = {"dtype": "float32", "shape": "[N, 1]", "values": "0 or 1 (or soft prob in [0,1])"}
        elif hs.kind == "multi_binary":
            targets[hname] = {"dtype": "float32", "shape": f"[N, {hs.dim}]", "values": "multi-hot 0/1 or soft probs"}
        elif hs.kind == "categorical":
            targets[hname] = {
                "dtype": "int64 or float32",
                "shape": f"[N] (class index 0..{hs.dim - 1}) or [N, {hs.dim}] (soft policy/distillation probs)",
                "class_names": hs.class_names,
            }
        elif hs.kind == "continuous":
            targets[hname] = {"dtype": "float32", "shape": f"[N, {hs.dim}]", "ranges": hs.ranges}
        elif hs.kind == "regression":
            targets[hname] = {"dtype": "float32", "shape": f"[N, {hs.dim}]", "values": "unbounded float32"}
        elif hs.kind == "trajectory":
            targets[hname] = {
                "dtype": "float32",
                "shape": f"[N, {hs.horizon}, {hs.dim}]",
                "ranges": hs.ranges,
            }

    return {
        "schema_version": 2,
        "model_name": spec.name or "unnamed_decision_model",
        "formats_supported": ["npz", "jsonl"],
        "input": {
            "input_dim": spec.input_dim,
            "frame_dim": spec.frame_dim,
            "temporal": spec.temporal_spec.to_dict(),
            "shape": x_shape_desc,
            "dtype": "float32",
            "blocks": blocks,
            "npz_keys": ["X"] + [f"X_{b['name']}" for b in blocks] if len(blocks) > 1 else ["X"],
        },
        "targets": {
            "multi_head": spec.is_multi_head,
            "heads": heads,
            "npz_keys": [f"y_{name}" for name in heads] if spec.is_multi_head else ["y"],
            "schemas": targets,
        },
        "optional_fields": {
            "split": "string array: 'train' | 'val' | 'gold' | 'test'",
            "group_id": "string/int array for leak-free GroupKFold / split verification",
            "sample_weight": "float32 [N] positive per-sample weights",
            "action_mask": "float32 [N, K] 0/1 legal action mask for categorical policy heads",
        },
    }


def export_blueprint(
    spec: ModelSpec,
    out_dir: str | Path,
    *,
    export_skeleton_onnx: bool = False,
    export_init_pt: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Write a complete reusable blueprint directory from a configured ``ModelSpec``."""
    import torch

    from .artifact import export_onnx

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    model = build_model(spec)
    params = model.count_parameters()
    spec_copy = copy.deepcopy(spec)
    spec_copy.param_count = params

    spec_path = out / "spec.json"
    spec_path.write_text(json.dumps(spec_copy.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    contract = build_data_contract(spec_copy)
    contract_path = out / "data_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8")

    result: dict[str, Any] = {
        "blueprint_dir": str(out),
        "spec_path": str(spec_path),
        "data_contract_path": str(contract_path),
        "param_count": params,
        "arch": spec_copy.arch,
        "input_dim": spec_copy.input_dim,
        "heads": list(spec_copy.resolved_heads.keys()),
        "temporal": spec_copy.temporal_mode,
    }

    if export_init_pt:
        pt_path = out / "init_model.pt"
        torch.save(model.state_dict(), pt_path)
        result["init_pt_path"] = str(pt_path)

    if export_skeleton_onnx:
        onnx_path = out / "skeleton.onnx"
        export_onnx(model, onnx_path)
        result["skeleton_onnx_path"] = str(onnx_path)

    return result
