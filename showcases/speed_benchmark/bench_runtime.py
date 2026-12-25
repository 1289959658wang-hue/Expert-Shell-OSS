"""Track A — PyTorch CPU Eager vs ``expert-shell`` Zero-PyTorch ONNX Runtime Benchmark.

Benchmarks 8 diverse architectures spanning ~26K -> 75.5M parameters compiled
directly from declarative ``.graph.json`` files (zero hand-coded model classes).
Every (model, engine, threads) measurement runs inside a fresh isolated child
subprocess (``_worker.py``) so ``import torch`` never contaminates
``DecisionRunner`` cold-start latency or peak Working Set RSS memory.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from _common import (  # noqa: E402
    ARTIFACTS_DIR,
    EXAMPLES_GRAPHS_DIR,
    GRAPHS_DIR,
    SRC_DIR,
    build_bench_causal_tcn_graph,
    collect_system_metadata,
    ensure_dirs,
    make_realistic_sample,
    write_json,
)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@dataclass(frozen=True)
class BenchModelSpec:
    model_id: str
    label: str
    arch_family: str
    graph_path: Path
    tier: str  # "small" | "medium" | "large"


def get_runtime_benchmark_catalog() -> list[BenchModelSpec]:
    """Ensure ``bench_causal_tcn.graph.json`` exists and return all 8 Track A targets."""
    ensure_dirs()
    tcn_path = GRAPHS_DIR / "bench_causal_tcn.graph.json"
    write_json(tcn_path, build_bench_causal_tcn_graph())

    return [
        BenchModelSpec(
            model_id="binary_gating",
            label="Binary Gating MLP",
            arch_family="MLP (2L + LayerNorm)",
            graph_path=EXAMPLES_GRAPHS_DIR / "binary_gating_studio.graph.json",
            tier="small",
        ),
        BenchModelSpec(
            model_id="tank_battle_fs4",
            label="Tank Battle FrameStack",
            arch_family="ResMLP + FrameStack(4)",
            graph_path=EXAMPLES_GRAPHS_DIR / "tank_battle_fs4_studio.graph.json",
            tier="small",
        ),
        BenchModelSpec(
            model_id="tank_battle_gru",
            label="Tank Battle Stateful GRU",
            arch_family="ResMLP + Stateful GRU",
            graph_path=EXAMPLES_GRAPHS_DIR / "tank_battle_gru_studio.graph.json",
            tier="small",
        ),
        BenchModelSpec(
            model_id="bench_causal_tcn",
            label="Streaming CausalTCN",
            arch_family="ResMLP + Dilated CausalTCN",
            graph_path=tcn_path,
            tier="small",
        ),
        BenchModelSpec(
            model_id="bench_swiglu_traj_2m",
            label="SwiGLU-Res Trajectory 2L",
            arch_family="SwiGLU-Res + 8x15 Trajectory",
            graph_path=GRAPHS_DIR / "bench_swiglu_traj_2m.graph.json",
            tier="medium",
        ),
        BenchModelSpec(
            model_id="v3_looped_12m",
            label="v3 Looped Reasoner",
            arch_family="BidirCNN + CrossAttn + Looped(6R)",
            graph_path=EXAMPLES_GRAPHS_DIR / "v3_looped_reasoner_12m.graph.json",
            tier="large",
        ),
        BenchModelSpec(
            model_id="v3_micro_moe_38m",
            label="v3 Micro FFN-MoE",
            arch_family="Looped(6R) + Sparse MoE (8E/K2)",
            graph_path=EXAMPLES_GRAPHS_DIR / "v3_sparse_micro_moe_38m.graph.json",
            tier="large",
        ),
        BenchModelSpec(
            model_id="v3_macro_moe_75m",
            label="v3 5+1 Macro-MoE",
            arch_family="5+1 Subgraph Sparse Macro-MoE",
            graph_path=EXAMPLES_GRAPHS_DIR / "v3_macro_moe_5plus1_75m.graph.json",
            tier="large",
        ),
    ]


def _verify_strict_parity(
    model: Any,
    spec: Any,
    artifact_dir: Path,
    *,
    seed: int = 42,
    max_tol: float = 1e-4,
) -> dict[str, Any]:
    """Verify strict PyTorch vs ``DecisionRunner`` numerical parity (including multi-step stateful rollout)."""
    import numpy as np
    import torch
    from expertshell.runtime import DecisionRunner

    model.eval()
    is_v3 = not hasattr(model, "apply_predict_activations")
    runner = DecisionRunner(artifact_dir, cpu_threads=2)

    if spec.is_stateful:
        n_steps = 5
        x_seq = make_realistic_sample(spec, batch_size=n_steps, seed=seed)
        h_pt = model.init_hidden(1)
        runner.reset()
        max_diff = 0.0
        for t in range(n_steps):
            x_t = x_seq[t]
            with torch.inference_mode():
                raw, h_pt = model(torch.from_numpy(x_t[None, :]), h_in=h_pt, return_state=True)
                pt_act = model.apply_predict_activations(raw)
            ox_out = runner.step(x_t)
            if isinstance(pt_act, dict):
                for hname in spec.head_names:
                    d = float(np.max(np.abs(pt_act[hname].numpy()[0] - ox_out[hname])))
                    max_diff = max(max_diff, d)
            else:
                d = float(np.max(np.abs(pt_act.numpy()[0] - ox_out[spec.head_names[0]])))
                max_diff = max(max_diff, d)
            assert runner._gru_h is not None and h_pt is not None
            state_diff = float(np.max(np.abs(h_pt.numpy() - runner._gru_h)))
            max_diff = max(max_diff, state_diff)
        checked_desc = f"{n_steps}-step stateful rollout + hidden/cache tensor"
    else:
        n_samples = 4
        x_batch = make_realistic_sample(spec, batch_size=n_samples, seed=seed)
        max_diff = 0.0
        for i in range(n_samples):
            x_i = x_batch[i]
            with torch.inference_mode():
                if is_v3:
                    pt_out = model(torch.from_numpy(x_i[None, :]))
                else:
                    pt_out = model.apply_predict_activations(model(torch.from_numpy(x_i[None, :])))
            ox_out = runner.step(x_i)
            if isinstance(pt_out, dict):
                for hname in spec.head_names:
                    d = float(np.max(np.abs(pt_out[hname].numpy()[0] - ox_out[hname])))
                    max_diff = max(max_diff, d)
            else:
                d = float(np.max(np.abs(pt_out.numpy()[0] - ox_out[spec.head_names[0]])))
                max_diff = max(max_diff, d)
        checked_desc = f"{n_samples} samples across heads"

    parity_ok = bool(max_diff <= max_tol)
    if not parity_ok:
        raise AssertionError(
            f"Parity check failed for {artifact_dir.name}: max_abs_diff={max_diff:.6g} > {max_tol}"
        )
    return {
        "max_abs_diff": float(f"{max_diff:.3e}"),
        "parity_ok": parity_ok,
        "tolerance": max_tol,
        "checked": checked_desc,
    }


def _export_benchmark_artifact(
    entry: BenchModelSpec,
    out_root: Path,
    *,
    seed: int = 42,
    skip_export: bool = False,
) -> dict[str, Any]:
    """Compile `.graph.json`, instantiate model, save `.pt` + `.onnx`, and verify parity."""
    import torch
    from expertshell.artifact import load_artifact, save_artifact
    from expertshell.data_contract import fit_preprocess_stats
    from expertshell.graph.compiler import compile_graph

    raw_graph = json.loads(entry.graph_path.read_text(encoding="utf-8"))
    n_nodes = len(raw_graph.get("nodes", []))
    n_edges = len(raw_graph.get("edges", []))

    art_dir = out_root / entry.model_id
    t0 = time.perf_counter()

    if skip_export and (art_dir / "model.onnx").is_file() and (art_dir / "model.pt").is_file():
        model, spec, _ = load_artifact(art_dir)
        build_export_s = 0.0
    else:
        compiled = compile_graph(raw_graph)
        spec = compiled.spec
        # Bake realistic Z-score normalization stats when the graph declares preprocess_rules
        if spec.preprocess_rules:
            x_cal = make_realistic_sample(spec, batch_size=32, seed=seed)
            spec = fit_preprocess_stats(x_cal, spec)
        torch.manual_seed(seed)
        from expertshell.model import build_model

        model = build_model(spec)
        model.eval()
        # Fit Evidential density buffers on calibration trunk if present so ONNX exercises full OOD gate
        if hasattr(model, "head_modules") and hasattr(model, "encode_trunk"):
            x_cal = make_realistic_sample(spec, batch_size=32, seed=seed)
            with torch.inference_mode():
                trunk_cal, _ = model.encode_trunk(torch.from_numpy(x_cal))
                x_dist_cal = model.compute_input_norm_dist(torch.from_numpy(x_cal))
                for hname, hmod in model.head_modules.items():
                    if getattr(model, "head_modes", {}).get(hname) == "evidential":
                        hmod.fit_latent_density(trunk_cal, x_dist_cal)
        sample_x = make_realistic_sample(spec, batch_size=4, seed=seed)
        res = save_artifact(model, art_dir, sample_x=sample_x, verify_onnx=False)
        if res["onnx"] != "ok":
            raise RuntimeError(f"ONNX export failed for {entry.model_id}: {res['onnx']}")
        build_export_s = time.perf_counter() - t0

    parity = _verify_strict_parity(model, spec, art_dir, seed=seed, max_tol=1e-4)
    total_params = int(model.count_parameters())
    active_params = (
        int(model.count_active_parameters())
        if hasattr(model, "count_active_parameters")
        else total_params
    )
    onnx_bytes = int((art_dir / "model.onnx").stat().st_size)
    pt_bytes = int((art_dir / "model.pt").stat().st_size)
    is_macro_moe = bool(getattr(model, "_macro_router_info", None))

    return {
        "model_id": entry.model_id,
        "label": entry.label,
        "arch_family": entry.arch_family,
        "graph_file": entry.graph_path.name,
        "tier": entry.tier,
        "artifact_dir": str(art_dir),
        "graph_nodes": n_nodes,
        "graph_edges": n_edges,
        "input_dim": int(spec.input_dim),
        "temporal_mode": str(spec.temporal_mode),
        "is_stateful": bool(spec.is_stateful),
        "is_v3_dag": bool(not hasattr(model, "apply_predict_activations")),
        "is_macro_moe": is_macro_moe,
        "total_params": total_params,
        "active_params": active_params,
        "onnx_size_mb": round(onnx_bytes / (1024.0 * 1024.0), 3),
        "pt_size_mb": round(pt_bytes / (1024.0 * 1024.0), 3),
        "build_export_s": round(build_export_s, 3),
        "parity": parity,
    }


def _run_isolated_worker(
    *,
    engine: str,
    artifact_dir: Path,
    threads: int,
    warmup: int,
    iters: int,
    seed: int = 42,
    cold_only: bool = False,
) -> dict[str, Any]:
    """Spawn a clean isolated Python child process and measure wall-clock TTFI + latency + RSS."""
    worker_script = _THIS_DIR / "_worker.py"
    cmd = [
        sys.executable,
        "-u",
        str(worker_script),
        "--engine",
        engine,
        "--artifact-dir",
        str(artifact_dir),
        "--threads",
        str(threads),
        "--warmup",
        str(warmup),
        "--iters",
        str(iters),
        "--seed",
        str(seed),
    ]
    if cold_only:
        cmd.append("--cold-only")

    t_spawn = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    assert proc.stdout is not None and proc.stderr is not None

    ttfi_wall_ms: float | None = None
    result_payload: dict[str, Any] | None = None
    other_lines: list[str] = []

    for raw_line in proc.stdout:
        line = raw_line.strip()
        if line == "READY" and ttfi_wall_ms is None:
            ttfi_wall_ms = (time.perf_counter() - t_spawn) * 1000.0
        elif line.startswith("RESULT:"):
            result_payload = json.loads(line[len("RESULT:") :])
        elif line:
            other_lines.append(line)

    stderr_txt = proc.stderr.read()
    rc = proc.wait()
    if rc != 0 or result_payload is None or ttfi_wall_ms is None:
        raise RuntimeError(
            f"Worker failed (engine={engine}, threads={threads}, model={artifact_dir.name}, rc={rc}):\n"
            f"stdout={other_lines}\nstderr={stderr_txt}"
        )

    result_payload["cold_ttfi_wall_ms"] = round(ttfi_wall_ms, 2)
    return result_payload


def _iters_for_tier(tier: str, mode: str) -> tuple[int, int]:
    if mode == "full":
        if tier == "small":
            return (30, 500)
        if tier == "medium":
            return (20, 300)
        return (10, 60)
    # quick mode
    if tier == "small":
        return (10, 80)
    if tier == "medium":
        return (8, 50)
    return (3, 15)


def run_runtime_benchmark(
    *,
    mode: str = "quick",
    threads_list: tuple[int, ...] = (1, 2),
    skip_export: bool = False,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run full Track A benchmark across all 8 architectures."""
    import numpy as np

    ensure_dirs()
    out_root = ARTIFACTS_DIR / "runtime"
    out_root.mkdir(parents=True, exist_ok=True)
    catalog = get_runtime_benchmark_catalog()
    cold_extra_trials = 2 if mode == "full" else 0  # +1 from threads=1 run -> 3 median trials in --full

    results: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for idx, entry in enumerate(catalog, start=1):
        if verbose:
            print(f"[Track A {idx}/{len(catalog)}] Preparing {entry.model_id} ({entry.graph_path.name}) ...", flush=True)
        meta = _export_benchmark_artifact(entry, out_root, seed=seed, skip_export=skip_export)
        art_dir = Path(meta["artifact_dir"])
        warmup, iters = _iters_for_tier(entry.tier, mode)

        by_threads: dict[str, Any] = {}
        cold_samples: dict[str, list[float]] = {"pytorch": [], "ort": []}
        peak_rss_samples: dict[str, list[float]] = {"pytorch": [], "ort": []}

        for t_cnt in threads_list:
            pt_res = _run_isolated_worker(
                engine="pytorch",
                artifact_dir=art_dir,
                threads=t_cnt,
                warmup=warmup,
                iters=iters,
                seed=seed,
            )
            ort_res = _run_isolated_worker(
                engine="ort",
                artifact_dir=art_dir,
                threads=t_cnt,
                warmup=warmup,
                iters=iters,
                seed=seed,
            )
            assert ort_res["torch_loaded"] is False, "ORT worker must never import torch!"

            pt_p50 = pt_res["latency_ms"]["p50"]
            ort_p50 = ort_res["latency_ms"]["p50"]
            speedup_p50 = round(pt_p50 / max(ort_p50, 1e-9), 2)
            active_ratio = meta["total_params"] / max(1, meta["active_params"])
            per_active_speedup = (
                round(speedup_p50 * active_ratio, 2) if meta["is_macro_moe"] else speedup_p50
            )

            by_threads[f"t{t_cnt}"] = {
                "threads": t_cnt,
                "pytorch": pt_res,
                "ort": ort_res,
                "speedup_p50": speedup_p50,
                "per_active_param_speedup": per_active_speedup,
                "cold_speedup": round(
                    pt_res["cold_ttfi_wall_ms"] / max(ort_res["cold_ttfi_wall_ms"], 1e-9), 2
                ),
                "rss_ratio": round(
                    pt_res["final_mem_mb"]["peak_rss_mb"]
                    / max(ort_res["final_mem_mb"]["peak_rss_mb"], 1e-9),
                    2,
                ),
                "rss_saved_mb": round(
                    pt_res["final_mem_mb"]["peak_rss_mb"]
                    - ort_res["final_mem_mb"]["peak_rss_mb"],
                    2,
                ),
            }
            if t_cnt == threads_list[0]:
                cold_samples["pytorch"].append(pt_res["cold_ttfi_wall_ms"])
                cold_samples["ort"].append(ort_res["cold_ttfi_wall_ms"])
            peak_rss_samples["pytorch"].append(pt_res["final_mem_mb"]["peak_rss_mb"])
            peak_rss_samples["ort"].append(ort_res["final_mem_mb"]["peak_rss_mb"])

        # Extra isolated cold-start trials in --full mode for rock-solid median TTFI
        for _ in range(cold_extra_trials):
            for eng in ("pytorch", "ort"):
                c_res = _run_isolated_worker(
                    engine=eng,
                    artifact_dir=art_dir,
                    threads=threads_list[0],
                    warmup=0,
                    iters=0,
                    seed=seed,
                    cold_only=True,
                )
                cold_samples[eng].append(c_res["cold_ttfi_wall_ms"])

        pt_cold_med = round(float(np.median(cold_samples["pytorch"])), 2)
        ort_cold_med = round(float(np.median(cold_samples["ort"])), 2)
        pt_rss_max = round(max(peak_rss_samples["pytorch"]), 2)
        ort_rss_max = round(max(peak_rss_samples["ort"]), 2)

        row = {
            **meta,
            "by_threads": by_threads,
            "cold_summary": {
                "trials": len(cold_samples["pytorch"]),
                "pytorch_ttfi_ms": pt_cold_med,
                "ort_ttfi_ms": ort_cold_med,
                "cold_speedup": round(pt_cold_med / max(ort_cold_med, 1e-9), 2),
                "pytorch_peak_rss_mb": pt_rss_max,
                "ort_peak_rss_mb": ort_rss_max,
                "rss_ratio": round(pt_rss_max / max(ort_rss_max, 1e-9), 2),
                "rss_saved_mb": round(pt_rss_max - ort_rss_max, 2),
            },
        }
        results.append(row)

        if verbose:
            t1 = by_threads.get("t1")
            t2 = by_threads.get("t2")
            t1_s = f"1T={t1['pytorch']['latency_ms']['p50']:.3f}->{t1['ort']['latency_ms']['p50']:.3f}ms ({t1['speedup_p50']:.2f}x)" if t1 else ""
            t2_s = f"2T={t2['pytorch']['latency_ms']['p50']:.3f}->{t2['ort']['latency_ms']['p50']:.3f}ms ({t2['speedup_p50']:.2f}x)" if t2 else ""
            print(
                f"    params={meta['total_params']:,} (act={meta['active_params']:,}) | "
                f"parity={meta['parity']['max_abs_diff']:.2e} | {t1_s} | {t2_s} | "
                f"cold={pt_cold_med:.0f}->{ort_cold_med:.0f}ms ({row['cold_summary']['cold_speedup']:.2f}x) | "
                f"RSS={pt_rss_max:.0f}->{ort_rss_max:.0f}MB",
                flush=True,
            )

    # Aggregate summary highlights
    t1_speedups = [r["by_threads"]["t1"]["speedup_p50"] for r in results if "t1" in r["by_threads"]]
    t2_speedups = [r["by_threads"]["t2"]["speedup_p50"] for r in results if "t2" in r["by_threads"]]
    non_macro_t2 = [
        r["by_threads"]["t2"]["speedup_p50"]
        for r in results
        if ("t2" in r["by_threads"] and not r["is_macro_moe"])
    ]
    cold_speedups = [r["cold_summary"]["cold_speedup"] for r in results]
    rss_ratios = [r["cold_summary"]["rss_ratio"] for r in results]
    max_parity = max(r["parity"]["max_abs_diff"] for r in results)

    return {
        "mode": mode,
        "threads_tested": list(threads_list),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "models_count": len(results),
        "all_parity_ok": all(r["parity"]["parity_ok"] for r in results),
        "worst_max_abs_diff": float(f"{max_parity:.3e}"),
        "summary": {
            "max_speedup_t1": max(t1_speedups) if t1_speedups else 0.0,
            "max_speedup_t2": max(t2_speedups) if t2_speedups else 0.0,
            "geomean_speedup_t2_standard_and_micro_moe": round(
                float(np.exp(np.mean(np.log(non_macro_t2)))) if non_macro_t2 else 0.0, 2
            ),
            "median_cold_speedup": round(float(np.median(cold_speedups)), 2),
            "max_cold_speedup": max(cold_speedups),
            "median_rss_ratio": round(float(np.median(rss_ratios)), 2),
            "max_rss_ratio": max(rss_ratios),
        },
        "models": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A: PyTorch Eager vs expert-shell ONNX Runtime Benchmark")
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true", help="Fast verification run")
    g.add_argument("--full", action="store_true", help="Publication-grade full run")
    parser.add_argument("--skip-export", action="store_true", help="Reuse existing exported artifacts")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    mode = "full" if args.full else "quick"
    report = {
        "system": collect_system_metadata(),
        "track_a": run_runtime_benchmark(mode=mode, skip_export=args.skip_export, verbose=True),
    }
    if args.out is not None:
        write_json(args.out, report)
        print(f"Saved Track A JSON -> {args.out}")


if __name__ == "__main__":
    main()
