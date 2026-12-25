"""Artifact writing, ONNX export, numerical parity verification, and CPU benchmarking.

An artifact directory is completely self-describing (``spec.json``, ``model.onnx``,
``model.pt``, ``metrics.json``, ``dataset.json``, ``README.md``) and remains 100%
compatible with v1, v2, and v3 zero-PyTorch ``DecisionRunner`` loaders.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any
import warnings

import numpy as np
import torch

from .model import ExpertNet
from .spec import ModelSpec


def weight_hash(model: ExpertNet) -> str:
    """Stable sha256 over parameter names and bytes."""
    digest = hashlib.sha256()
    state = model.state_dict()
    for key in sorted(state):
        digest.update(key.encode("utf-8"))
        digest.update(state[key].detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class _ExportWrapper(torch.nn.Module):
    """ONNX export wrapper emitting activated predictions (and ``h_out`` for GRU/CausalTCN models)."""

    def __init__(self, net: Any) -> None:
        super().__init__()
        self.net = net
        self.head_names = net.spec.head_names
        self.is_multi = net.spec.is_multi_head
        self.is_stateful = net.spec.is_stateful
        self.is_v3_dag = not hasattr(net, "apply_predict_activations")

    def forward(self, *args: torch.Tensor) -> Any:
        if self.is_v3_dag:
            x = args[0]
            out_map = self.net(x)
            if self.is_multi:
                return tuple(out_map[n] for n in self.head_names)
            return out_map[self.head_names[0]]

        if self.is_stateful:
            x, h_in = args[0], args[1]
            raw_out, h_out = self.net(x, h_in=h_in, return_state=True)
            act_out = self.net.apply_predict_activations(raw_out)
            if self.is_multi:
                return tuple(act_out[n] for n in self.head_names) + (h_out,)
            return act_out, h_out

        x = args[0]
        raw_out = self.net(x)
        act_out = self.net.apply_predict_activations(raw_out)
        if self.is_multi:
            return tuple(act_out[n] for n in self.head_names)
        return act_out


# Keep legacy internal symbol alias
_ProbabilityModel = _ExportWrapper


def _state_dummy_and_axes(spec: ModelSpec, batch_size: int = 1) -> tuple[torch.Tensor, str, str, dict[int, str]]:
    ts = spec.temporal_spec
    if ts.mode == "causal_tcn":
        hist = max(1, ts.tcn_total_history)
        return (
            torch.zeros(batch_size, ts.tcn_channels, hist, dtype=torch.float32),
            "cache_in",
            "cache_out",
            {0: "batch"},
        )
    return (
        torch.zeros(ts.gru_layers, batch_size, ts.gru_hidden_dim, dtype=torch.float32),
        "h_in",
        "h_out",
        {1: "batch"},
    )


def export_onnx(model: Any, path: Path, opset: int = 17) -> None:
    """Export single-head, multi-head, stateful GRU/CausalTCN, or v3 Hierarchical DAG to CPU-ready ONNX."""
    # Automatically merge any active LoRA adapters before export for 0% inference latency overhead
    from .v3_modules import merge_lora_weights

    merge_lora_weights(model)
    model.eval()
    model.cpu()
    wrapper = _ExportWrapper(model).eval()
    spec = model.spec

    in_name = spec.onnx_input_name or "input"
    out_names = spec.effective_output_names()
    dummy_x = torch.zeros(1, spec.input_dim, dtype=torch.float32)

    if spec.is_stateful:
        dummy_s, s_in, s_out, s_axis = _state_dummy_and_axes(spec, batch_size=1)
        dummy_inputs: Any = (dummy_x, dummy_s)
        input_names = [in_name, s_in]
        output_names = out_names + [s_out]
        dynamic_axes: dict[str, dict[int, str]] = {
            in_name: {0: "batch"},
            s_in: dict(s_axis),
            s_out: dict(s_axis),
        }
        for oname in out_names:
            dynamic_axes[oname] = {0: "batch"}
    else:
        dummy_inputs = dummy_x
        input_names = [in_name]
        output_names = out_names
        dynamic_axes = {in_name: {0: "batch"}}
        for oname in out_names:
            dynamic_axes[oname] = {0: "batch"}

    kwargs = dict(
        input_names=input_names,
        output_names=output_names,
        opset_version=opset,
        dynamic_axes=dynamic_axes,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            torch.onnx.export(wrapper, dummy_inputs, str(path), dynamo=False, **kwargs)
        except TypeError:
            torch.onnx.export(wrapper, dummy_inputs, str(path), **kwargs)


def verify_onnx_parity_and_benchmark(
    model: ExpertNet,
    onnx_path: str | Path,
    *,
    sample_x: np.ndarray | None = None,
    n_samples: int = 32,
    cpu_threads: int = 2,
    n_warmup: int = 15,
    n_bench: int = 100,
    max_tol: float = 1e-3,
) -> dict[str, Any]:
    """Verify PyTorch <-> ONNX numerical parity and benchmark batch=1 CPU latency."""
    import onnxruntime as ort

    spec = model.spec
    model.eval()
    model.cpu()
    if sample_x is None:
        rng = np.random.default_rng(0)
        x_np = rng.normal(0.0, 0.5, size=(n_samples, spec.input_dim)).astype(np.float32)
    else:
        arr = np.asarray(sample_x, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[:, 0, :]
        x_np = arr[:n_samples].copy()

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(cpu_threads)
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    in_name = sess.get_inputs()[0].name
    is_v3_dag = not hasattr(model, "predict_proba")
    if spec.is_stateful:
        dummy_s_t, s_in, _, _ = _state_dummy_and_axes(spec, batch_size=len(x_np))
        s_np = dummy_s_t.numpy()
        with torch.no_grad():
            pt_out, pt_s = model.predict_proba(
                torch.as_tensor(x_np), h_in=torch.as_tensor(s_np), return_state=True
            )
        ox_outs = sess.run(None, {in_name: x_np, s_in: s_np})
        pt_list = (
            [pt_out[n].numpy() for n in spec.head_names] + [pt_s.numpy()]
            if spec.is_multi_head
            else [pt_out.numpy(), pt_s.numpy()]
        )
        max_diff = float(max(np.max(np.abs(a - b)) for a, b in zip(pt_list, ox_outs)))

        x1 = x_np[:1]
        s1_t, _, _, _ = _state_dummy_and_axes(spec, batch_size=1)
        s1 = s1_t.numpy()
        for _ in range(n_warmup):
            sess.run(None, {in_name: x1, s_in: s1})
        lat_ms = []
        for _ in range(n_bench):
            t0 = time.perf_counter()
            sess.run(None, {in_name: x1, s_in: s1})
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
    else:
        with torch.no_grad():
            pt_out = model(torch.as_tensor(x_np)) if is_v3_dag else model.predict_proba(torch.as_tensor(x_np))
        ox_outs = sess.run(None, {in_name: x_np})
        if isinstance(pt_out, dict):
            pt_list = [pt_out[n].numpy() for n in spec.head_names]
        else:
            pt_list = [pt_out.numpy()]
        max_diff = float(max(np.max(np.abs(a - b)) for a, b in zip(pt_list, ox_outs)))

        x1 = x_np[:1]
        for _ in range(n_warmup):
            sess.run(None, {in_name: x1})
        lat_ms = []
        for _ in range(n_bench):
            t0 = time.perf_counter()
            sess.run(None, {in_name: x1})
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "onnx_max_diff": round(max_diff, 8),
        "parity_ok": bool(max_diff <= max_tol),
        "onnx_size_bytes": int(Path(onnx_path).stat().st_size),
        "cpu_latency_ms": {
            "threads": int(cpu_threads),
            "p50": round(float(np.percentile(lat_ms, 50)), 4),
            "p95": round(float(np.percentile(lat_ms, 95)), 4),
            "mean": round(float(np.mean(lat_ms)), 4),
        },
    }


def save_artifact(
    model: ExpertNet,
    out_dir: str | Path,
    metrics: dict | None = None,
    dataset: dict | None = None,
    notes: str = "",
    *,
    onnx_filename: str = "model.onnx",
    sample_x: np.ndarray | None = None,
    verify_onnx: bool = True,
    copy_auxiliary_from: str | Path | None = None,
) -> dict[str, Any]:
    """Save self-describing model artifact directory (v1 + v2 compatible)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    spec = model.spec
    spec.param_count = model.count_parameters()

    torch.save(model.state_dict(), out / "model.pt")
    (out / "spec.json").write_text(
        json.dumps(spec.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Copy auxiliary sidecar assets if declared (e.g. lightweight text encoder sidecars)
    if copy_auxiliary_from is not None and spec.auxiliary_assets:
        src_root = Path(copy_auxiliary_from)
        for rel in spec.auxiliary_assets:
            src_f = src_root / rel
            if src_f.is_file():
                dst_f = out / rel
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                if src_f.resolve() != dst_f.resolve():
                    shutil.copy2(src_f, dst_f)

    onnx_path = out / onnx_filename
    onnx_status = "ok"
    onnx_audit: dict[str, Any] | None = None
    try:
        export_onnx(model, onnx_path)
        if verify_onnx:
            onnx_audit = verify_onnx_parity_and_benchmark(model, onnx_path, sample_x=sample_x)
            if not onnx_audit["parity_ok"]:
                onnx_status = f"parity_failed: max_diff={onnx_audit['onnx_max_diff']}"
    except Exception as exc:  # pragma: no cover - exporter quirks
        onnx_status = f"failed: {exc}"

    merged_metrics = dict(metrics) if metrics is not None else {}
    if onnx_audit is not None:
        merged_metrics.setdefault("onnx_audit", onnx_audit)
        merged_metrics.setdefault("onnx_max_diff", onnx_audit["onnx_max_diff"])
    if merged_metrics:
        (out / "metrics.json").write_text(
            json.dumps(merged_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    if dataset is not None:
        (out / "dataset.json").write_text(
            json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    w_hash = weight_hash(model)
    lines = [
        "# Expert artifact",
        "",
        f"- schema_version: {spec.schema_version}",
        f"- name: {spec.name or out.name}",
        f"- arch: {spec.arch}",
        f"- input_dim: {spec.input_dim}",
        f"- hidden: {spec.hidden}",
        f"- hidden_activation: {spec.hidden_activation}",
        f"- temporal: {spec.temporal_mode}",
        f"- heads: {', '.join(f'{n}:{h.kind}({h.dim})' for n, h in spec.resolved_heads.items())}",
        f"- param_count: {spec.param_count:,}",
        f"- weight_sha256: `{w_hash}`",
        f"- onnx: {onnx_status} (`{onnx_filename}`)",
    ]
    if onnx_audit is not None:
        lat = onnx_audit["cpu_latency_ms"]
        lines.append(
            f"- onnx_parity_max_diff: `{onnx_audit['onnx_max_diff']}` | "
            f"cpu_p50 ({lat['threads']}t): `{lat['p50']} ms`"
        )
    lines.append("")
    if notes:
        lines += [notes, ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")

    return {
        "path": str(out),
        "onnx_path": str(onnx_path),
        "param_count": spec.param_count,
        "weight_sha256": w_hash,
        "onnx": onnx_status,
        "onnx_audit": onnx_audit,
    }


def load_artifact(path: str | Path) -> tuple[Any, ModelSpec, dict[str, Any]]:
    """Load PyTorch model (v1/v2 ExpertNet or v3 HierarchicalMultiExpertNet), spec, and metadata."""
    from .model import build_model

    root = Path(path)
    spec = ModelSpec.from_dict(json.loads((root / "spec.json").read_text(encoding="utf-8")))
    model = build_model(spec)
    state = torch.load(root / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    meta: dict[str, Any] = {}
    for name in ("metrics", "dataset"):
        file = root / f"{name}.json"
        if file.exists():
            meta[name] = json.loads(file.read_text(encoding="utf-8"))
    return model, spec, meta
