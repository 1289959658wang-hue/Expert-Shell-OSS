"""Shared utilities for the ``expert-shell`` speed & topology-build benchmark suite.

IMPORTANT: This module intentionally avoids importing ``torch`` or ``onnxruntime``
at module import time so isolated benchmark worker subprocesses can accurately
measure cold-start import latency and zero-PyTorch RSS memory footprints.
"""

from __future__ import annotations

import ctypes
import datetime as _dt
import json
import os
from pathlib import Path
import platform
import sys
import types
from typing import Any

SHOWCASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SHOWCASE_DIR.parent.parent
SRC_DIR = REPO_ROOT / "src"
EXAMPLES_GRAPHS_DIR = REPO_ROOT / "examples" / "graphs"
GRAPHS_DIR = SHOWCASE_DIR / "graphs"
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "showcases" / "speed_benchmark"


def ensure_dirs() -> None:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def get_process_memory_mb() -> dict[str, float]:
    """Return current and peak Working Set RSS memory (MB) using stdlib only.

    Uses Windows ``psapi.GetProcessMemoryInfo`` via ``ctypes`` (zero ``psutil``
    dependency), with a POSIX ``resource.getrusage`` fallback.
    """
    if sys.platform == "win32":
        import ctypes.wintypes as wt

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wt.DWORD),
                ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wt.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wt.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wt.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wt.BOOL

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        if not ok:
            raise OSError(f"GetProcessMemoryInfo failed (winerr={ctypes.get_last_error()})")
        mib = 1024.0 * 1024.0
        return {
            "rss_mb": round(pmc.WorkingSetSize / mib, 2),
            "peak_rss_mb": round(pmc.PeakWorkingSetSize / mib, 2),
            "pagefile_mb": round(pmc.PagefileUsage / mib, 2),
            "peak_pagefile_mb": round(pmc.PeakPagefileUsage / mib, 2),
        }

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF)
    # macOS reports bytes, Linux reports KiB
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    peak_mb = round(usage.ru_maxrss / divisor, 2)
    return {
        "rss_mb": peak_mb,
        "peak_rss_mb": peak_mb,
        "pagefile_mb": 0.0,
        "peak_pagefile_mb": 0.0,
    }


def import_zero_torch_decision_runner() -> Any:
    """Import ``expertshell.runtime.DecisionRunner`` WITHOUT importing ``torch``.

    ``src/expertshell/runtime.py`` and ``src/expertshell/spec.py`` depend strictly
    on ``numpy``, ``onnxruntime``, and Python stdlib. However, top-level
    ``src/expertshell/__init__.py`` eagerly imports training/PyTorch modules.
    Registering a lightweight namespace package stub for ``expertshell`` allows
    loading the exact unmodified ``runtime.py`` + ``spec.py`` in a pure zero-PyTorch
    deployment process.
    """
    pkg_dir = SRC_DIR / "expertshell"
    if "expertshell" not in sys.modules:
        stub = types.ModuleType("expertshell")
        stub.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
        stub.__package__ = "expertshell"
        sys.modules["expertshell"] = stub
    from expertshell.runtime import DecisionRunner

    if "torch" in sys.modules:
        raise RuntimeError(
            "Zero-PyTorch invariant violated: 'torch' was imported while loading DecisionRunner!"
        )
    return DecisionRunner


def make_realistic_sample(spec: Any, *, batch_size: int = 1, seed: int = 42) -> Any:
    """Create deterministic, domain-valid float32 sample inputs matching ``spec``."""
    import numpy as np

    rng = np.random.default_rng(int(seed))
    x = rng.normal(0.0, 0.5, size=(int(batch_size), int(spec.input_dim))).astype(np.float32)

    topo = (spec.metadata or {}).get("v3_topology") or {}
    moe_dom_blocks: dict[str, tuple[int, int]] = {}
    for st in topo.get("convergence_stages") or []:
        if st.get("kind") == "looped_moe_reasoner":
            blk = str(st.get("domain_block") or "").strip()
            if blk:
                moe_dom_blocks[blk] = (
                    int(st.get("domain_slice_offset", -int(st.get("num_domains", 4)))),
                    int(st.get("num_domains", 4)),
                )
        elif st.get("routing_mode") in {"domain_sparse_router", "hybrid_sparse_router"}:
            blk = str(st.get("domain_block") or "").strip()
            if blk:
                moe_dom_blocks[blk] = (
                    int(st.get("domain_slice_offset", -int(st.get("num_domains", 5)))),
                    int(st.get("num_domains", 5)),
                )

    n_frames = (
        int(spec.temporal_spec.stack_frames)
        if spec.temporal_mode == "frame_stack"
        else 1
    )
    frame_dim = int(spec.frame_dim)

    for f_idx in range(n_frames):
        off = f_idx * frame_dim
        for blk in spec.resolved_blocks:
            b0, b1 = off, off + int(blk.dim)
            if blk.name in moe_dom_blocks:
                slice_off, n_dom = moe_dom_blocks[blk.name]
                d0 = (b1 + slice_off) if slice_off < 0 else (b0 + slice_off)
                d1 = d0 + n_dom
                if b0 <= d0 and d1 <= b1:
                    x[:, d0:d1] = 0.0
                    for row_i in range(batch_size):
                        dom_pick = (1 + row_i) % n_dom
                        x[row_i, d0 + dom_pick] = 1.0
            elif "grid" in blk.name or "map" in blk.name:
                x[:, b0:b1] = np.clip(x[:, b0:b1], -1.0, 1.0)
            off = b1
    return x


def get_cpu_name() -> str:
    """Return human-readable CPU model string (Windows registry or platform fallback)."""
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            if isinstance(name, str) and name.strip():
                return name.strip()
        except Exception:
            pass
    return platform.processor() or platform.machine() or "unknown"


def collect_system_metadata() -> dict[str, Any]:
    """Collect hardware & software environment metadata (imports torch/ort/numpy)."""
    import numpy as np
    import onnxruntime as ort
    import torch

    return {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": get_cpu_name(),
        "logical_cores": int(os.cpu_count() or 1),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
    }


def build_bench_causal_tcn_graph() -> dict[str, Any]:
    """Build clean reusable ~120K streaming CausalTCN multi-head benchmark graph."""
    return {
        "schema_version": 1,
        "name": "bench_causal_tcn",
        "description": (
            "Streaming dilated CausalTCN real-time control benchmark (~120K params): "
            "64D multi-block sensor stream -> baked Z-Score -> ResMLP + 4-layer dilated "
            "CausalTCN (explicit ONNX cache_in/cache_out) -> categorical policy + continuous control + value."
        ),
        "nodes": [
            {
                "id": "visual_1",
                "type": "visual_model",
                "title": "Visual Stream (32D)",
                "x": 60.0,
                "y": 60.0,
                "params": {
                    "visual_emb_dim": 32,
                    "spatial_grid_dim": 0,
                    "include_salience": False,
                    "include_roi_box": False,
                    "model_path": "",
                },
            },
            {
                "id": "telemetry_1",
                "type": "state_block",
                "title": "Kinematics Telemetry (16D)",
                "x": 60.0,
                "y": 260.0,
                "params": {
                    "block_name": "telemetry_state",
                    "dim": 16,
                    "description": "Real-time velocity, orientation, and actuator feedback",
                },
            },
            {
                "id": "context_1",
                "type": "state_block",
                "title": "Context Scalars (16D)",
                "x": 60.0,
                "y": 460.0,
                "params": {
                    "block_name": "context_scalars",
                    "dim": 16,
                    "description": "Environment targets, hazard distances, and timing counters",
                },
            },
            {
                "id": "packer_1",
                "type": "block_packer",
                "title": "Block Packer (64D)",
                "x": 380.0,
                "y": 260.0,
                "params": {"order_override": "visual_emb,telemetry_state,context_scalars"},
            },
            {
                "id": "preprocess_1",
                "type": "preprocess",
                "title": "Baked Z-Score",
                "x": 680.0,
                "y": 260.0,
                "params": {"kind": "zscore", "clip": 8.0, "mask_indices": ""},
            },
            {
                "id": "temporal_1",
                "type": "temporal",
                "title": "Streaming CausalTCN (C=64, L=4, K=3)",
                "x": 980.0,
                "y": 260.0,
                "params": {
                    "mode": "causal_tcn",
                    "stack_frames": 4,
                    "gru_hidden_dim": 64,
                    "gru_layers": 1,
                    "tcn_channels": 64,
                    "tcn_layers": 4,
                    "tcn_kernel_size": 3,
                },
            },
            {
                "id": "backbone_1",
                "type": "backbone",
                "title": "ResMLP + CausalTCN (~120K)",
                "x": 1280.0,
                "y": 260.0,
                "params": {
                    "arch": "resmlp",
                    "target_params": 120000,
                    "num_layers": 2,
                    "activation": "gelu",
                    "norm": "layernorm",
                    "dropout": 0.05,
                    "l2": 0.0001,
                },
            },
            {
                "id": "head_policy",
                "type": "head_categorical",
                "title": "Discrete Mode Policy (6)",
                "x": 1600.0,
                "y": 80.0,
                "params": {
                    "head_name": "policy",
                    "dim": 6,
                    "class_names": "idle,cruise,evade,approach,engage,recover",
                    "loss": "ce",
                    "loss_weight": 1.0,
                },
            },
            {
                "id": "head_control",
                "type": "head_continuous",
                "title": "Continuous Actuator Control (2D)",
                "x": 1600.0,
                "y": 280.0,
                "params": {
                    "head_name": "control",
                    "dim": 2,
                    "range_lo": -1.0,
                    "range_hi": 1.0,
                    "bound_mode": "sigmoid",
                    "loss_weight": 1.0,
                },
            },
            {
                "id": "head_value",
                "type": "head_regression",
                "title": "State Value (1D)",
                "x": 1600.0,
                "y": 480.0,
                "params": {
                    "head_name": "value",
                    "dim": 1,
                    "loss": "huber",
                    "loss_weight": 0.3,
                },
            },
            {
                "id": "selector_1",
                "type": "action_selector",
                "title": "Action Selector",
                "x": 1920.0,
                "y": 160.0,
                "params": {
                    "policy_head": "policy",
                    "temperature": 0.0,
                    "use_legal_mask": True,
                },
            },
            {
                "id": "sink_1",
                "type": "action_sink",
                "title": "Realtime Controller Sink",
                "x": 2240.0,
                "y": 160.0,
                "params": {"sink_kind": "callback", "target_label": "Streaming Controller"},
            },
            {
                "id": "dataset_1",
                "type": "dataset_source",
                "title": "Synthetic Stream Dataset",
                "x": 1600.0,
                "y": 680.0,
                "params": {"data_path": "", "use_synthetic": True, "synthetic_samples": 360},
            },
            {
                "id": "trainer_1",
                "type": "trainer",
                "title": "Trainer & ONNX Exporter",
                "x": 1920.0,
                "y": 480.0,
                "params": {
                    "epochs": 30,
                    "batch_size": 64,
                    "lr": 0.003,
                    "optimizer": "adamw",
                    "scheduler": "cosine",
                    "patience": 10,
                    "seed": 42,
                    "out_dir": "",
                },
            },
        ],
        "edges": [
            {"id": "e_vis_pack", "source": "visual_1", "source_port": "visual_emb", "target": "packer_1", "target_port": "blocks"},
            {"id": "e_tel_pack", "source": "telemetry_1", "source_port": "block", "target": "packer_1", "target_port": "blocks"},
            {"id": "e_ctx_pack", "source": "context_1", "source_port": "block", "target": "packer_1", "target_port": "blocks"},
            {"id": "e_pack_prep", "source": "packer_1", "source_port": "features", "target": "preprocess_1", "target_port": "features"},
            {"id": "e_prep_temp", "source": "preprocess_1", "source_port": "features", "target": "temporal_1", "target_port": "features"},
            {"id": "e_temp_back", "source": "temporal_1", "source_port": "features", "target": "backbone_1", "target_port": "features"},
            {"id": "e_back_pol", "source": "backbone_1", "source_port": "trunk", "target": "head_policy", "target_port": "trunk"},
            {"id": "e_back_ctrl", "source": "backbone_1", "source_port": "trunk", "target": "head_control", "target_port": "trunk"},
            {"id": "e_back_val", "source": "backbone_1", "source_port": "trunk", "target": "head_value", "target_port": "trunk"},
            {"id": "e_pol_sel", "source": "head_policy", "source_port": "head", "target": "selector_1", "target_port": "heads"},
            {"id": "e_ctrl_sel", "source": "head_control", "source_port": "head", "target": "selector_1", "target_port": "heads"},
            {"id": "e_val_sel", "source": "head_value", "source_port": "head", "target": "selector_1", "target_port": "heads"},
            {"id": "e_sel_sink", "source": "selector_1", "source_port": "action", "target": "sink_1", "target_port": "action"},
            {"id": "e_pol_tr", "source": "head_policy", "source_port": "head", "target": "trainer_1", "target_port": "heads"},
            {"id": "e_ctrl_tr", "source": "head_control", "source_port": "head", "target": "trainer_1", "target_port": "heads"},
            {"id": "e_val_tr", "source": "head_value", "source_port": "head", "target": "trainer_1", "target_port": "heads"},
            {"id": "e_ds_tr", "source": "dataset_1", "source_port": "dataset", "target": "trainer_1", "target_port": "dataset"},
        ],
    }


def write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
