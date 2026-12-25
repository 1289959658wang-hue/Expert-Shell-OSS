"""Declarative ``expert-shell`` counterpart to ``ref_handwritten_pytorch.py``.

Builds, calibrates baked Z-Score & Evidential density buffers, exports ONNX
opset 17, verifies numerical parity, and executes zero-PyTorch ``DecisionRunner``
with Evidential + Student-t MDN decoding using ZERO custom ``nn.Module`` code.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from expertshell import (  # noqa: E402
    DecisionRunner,
    build_model,
    compile_graph,
    fit_preprocess_stats,
    load_graph,
    save_artifact,
)


def run_declarative_pipeline(graph_path: Path, out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    compiled = compile_graph(load_graph(graph_path))
    spec = compiled.spec
    rng = np.random.default_rng(42)
    x_cal = rng.normal(0.0, 0.5, size=(32, spec.input_dim)).astype(np.float32)
    spec.preprocess_rules = [{"mode": "zscore"}]
    spec = fit_preprocess_stats(x_cal, spec)

    torch.manual_seed(42)
    model = build_model(spec).eval()
    with torch.inference_mode():
        trunk_cal, _ = model.encode_trunk(torch.from_numpy(x_cal))
        model.head_modules["action"].fit_latent_density(trunk_cal, model.compute_input_norm_dist(torch.from_numpy(x_cal)))

    res = save_artifact(model, out_dir, sample_x=x_cal[:4], verify_onnx=True)
    runner = DecisionRunner(out_dir, cpu_threads=2)
    decision = runner.act(
        {"spatial_map": x_cal[0, :384], "temporal_telemetry": x_cal[0, 384:408], "context_scalars": x_cal[0, 408:420]}
    )
    return {
        "param_count": res["param_count"],
        "onnx_size_kb": round(Path(res["onnx_path"]).stat().st_size / 1024.0, 2),
        "max_abs_diff": res["onnx_audit"]["onnx_max_diff"],
        "parity_ok": bool(res["onnx_audit"]["onnx_max_diff"] <= 1e-4),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "sample_action": decision["heads"]["action"]["label"],
        "sample_control": decision["heads"]["control"]["values"],
    }


if __name__ == "__main__":
    g_path = Path(__file__).resolve().parent / "graphs" / "sweep_05_bidir_cnn_xattn.graph.json"
    a_dir = _REPO_ROOT / "artifacts" / "showcases" / "speed_benchmark" / "ref_declarative"
    print(json.dumps(run_declarative_pipeline(g_path, a_dir), indent=2))
