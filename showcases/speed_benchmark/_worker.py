"""Isolated child subprocess worker for Track A runtime benchmarking.

Runs ONE (model, engine, threads) measurement inside a clean Python process so
``import torch`` never contaminates ``expert-shell DecisionRunner`` cold-start
latency or Working Set RSS memory measurements.

Protocol on stdout:
  1. Immediately after the 1st cold inference finishes, prints ``READY`` + flush
     so the parent process can stamp wall-clock Time-to-First-Inference (TTFI).
  2. After warmup + timed iterations (unless ``--cold-only``), prints
     ``RESULT:<json>`` + flush and exits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

# Ensure sibling _common.py is importable without importing expertshell yet
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from _common import (  # noqa: E402
    SRC_DIR,
    get_process_memory_mb,
    import_zero_torch_decision_runner,
    make_realistic_sample,
)


def _run_pytorch(args: argparse.Namespace, t_child_start: float) -> dict[str, Any]:
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

    import numpy as np
    import torch
    from expertshell.artifact import load_artifact

    t_imported = time.perf_counter()

    torch.set_num_threads(int(args.threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    model, spec, _ = load_artifact(args.artifact_dir)
    model.eval()
    is_v3 = not hasattr(model, "apply_predict_activations")

    x_np = make_realistic_sample(spec, batch_size=1, seed=args.seed)
    x_t = torch.from_numpy(x_np.copy())
    h = model.init_hidden(1) if spec.is_stateful else None
    t_loaded = time.perf_counter()

    def _step(cur_h: Any) -> Any:
        if spec.is_stateful:
            raw, nxt_h = model(x_t, h_in=cur_h, return_state=True)
            _ = model.apply_predict_activations(raw)
            return nxt_h
        if is_v3:
            _ = model(x_t)
            return None
        _ = model.apply_predict_activations(model(x_t))
        return None

    with torch.inference_mode():
        h = _step(h)
    t_first_done = time.perf_counter()

    cold_mem = get_process_memory_mb()
    print("READY", flush=True)

    lat_ms: list[float] = []
    if not args.cold_only:
        h = model.init_hidden(1) if spec.is_stateful else None
        with torch.inference_mode():
            for _ in range(int(args.warmup)):
                h = _step(h)
            for _ in range(int(args.iters)):
                t0 = time.perf_counter()
                h = _step(h)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)

    final_mem = get_process_memory_mb()
    return _pack_result(
        engine="pytorch",
        threads=int(args.threads),
        torch_loaded=("torch" in sys.modules),
        t_child_start=t_child_start,
        t_imported=t_imported,
        t_loaded=t_loaded,
        t_first_done=t_first_done,
        cold_mem=cold_mem,
        final_mem=final_mem,
        lat_ms=lat_ms,
        np_mod=np,
    )


def _run_ort(args: argparse.Namespace, t_child_start: float) -> dict[str, Any]:
    import numpy as np

    DecisionRunner = import_zero_torch_decision_runner()
    t_imported = time.perf_counter()

    runner = DecisionRunner(args.artifact_dir, cpu_threads=int(args.threads))
    spec = runner.spec
    x1 = make_realistic_sample(spec, batch_size=1, seed=args.seed)[0]
    t_loaded = time.perf_counter()

    _ = runner.step(x1)
    t_first_done = time.perf_counter()

    if "torch" in sys.modules:
        raise RuntimeError("Zero-PyTorch check failed: 'torch' was loaded during ORT execution!")

    cold_mem = get_process_memory_mb()
    print("READY", flush=True)

    lat_ms: list[float] = []
    if not args.cold_only:
        runner.reset()
        for _ in range(int(args.warmup)):
            runner.step(x1)
        for _ in range(int(args.iters)):
            t0 = time.perf_counter()
            runner.step(x1)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

    final_mem = get_process_memory_mb()
    if "torch" in sys.modules:
        raise RuntimeError("Zero-PyTorch check failed after benchmark loop!")

    return _pack_result(
        engine="ort",
        threads=int(args.threads),
        torch_loaded=("torch" in sys.modules),
        t_child_start=t_child_start,
        t_imported=t_imported,
        t_loaded=t_loaded,
        t_first_done=t_first_done,
        cold_mem=cold_mem,
        final_mem=final_mem,
        lat_ms=lat_ms,
        np_mod=np,
    )


def _pack_result(
    *,
    engine: str,
    threads: int,
    torch_loaded: bool,
    t_child_start: float,
    t_imported: float,
    t_loaded: float,
    t_first_done: float,
    cold_mem: dict[str, float],
    final_mem: dict[str, float],
    lat_ms: list[float],
    np_mod: Any,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "engine": engine,
        "threads": threads,
        "torch_loaded": bool(torch_loaded),
        "cold_breakdown_ms": {
            "import_ms": round((t_imported - t_child_start) * 1000.0, 3),
            "load_ms": round((t_loaded - t_imported) * 1000.0, 3),
            "first_infer_ms": round((t_first_done - t_loaded) * 1000.0, 3),
            "in_process_ttfi_ms": round((t_first_done - t_child_start) * 1000.0, 3),
        },
        "cold_mem_mb": cold_mem,
        "final_mem_mb": final_mem,
    }
    if lat_ms:
        arr = np_mod.asarray(lat_ms, dtype=np_mod.float64)
        p50 = float(np_mod.percentile(arr, 50))
        out["latency_ms"] = {
            "n_iters": len(lat_ms),
            "p50": round(p50, 4),
            "p95": round(float(np_mod.percentile(arr, 95)), 4),
            "p99": round(float(np_mod.percentile(arr, 99)), 4),
            "mean": round(float(np_mod.mean(arr)), 4),
            "min": round(float(np_mod.min(arr)), 4),
            "throughput_sps": round(1000.0 / max(p50, 1e-9), 1),
        }
    return out


def main() -> None:
    t_child_start = time.perf_counter()
    parser = argparse.ArgumentParser(description="Isolated runtime benchmark worker")
    parser.add_argument("--engine", choices=["pytorch", "ort"], required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cold-only", action="store_true")
    args = parser.parse_args()

    if args.engine == "pytorch":
        payload = _run_pytorch(args, t_child_start)
    else:
        payload = _run_ort(args, t_child_start)
    print("RESULT:" + json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
