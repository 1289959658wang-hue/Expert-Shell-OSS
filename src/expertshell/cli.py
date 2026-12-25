"""Command-line interface for the unified ``expert-shell`` v2 Decision Engine.

Subcommands:
  - ``design``: customize architecture / layers / parameter budget / I/O dims -> export blueprint
  - ``validate-data``: validate a standard `.npz` / `.jsonl` dataset against a blueprint `spec.json`
  - ``train``: train a decision model from a blueprint + standard dataset and export ONNX artifact
  - ``inspect``: inspect any v1 or v2 artifact (spec, params, ONNX graph, latency)
  - ``benchmark``: profile single-step CPU ONNX latency across thread counts
  - ``graph``: headless Graph IR operations (``validate``, ``compile``, ``from-spec``)
  - ``studio``: launch the Google Material 3 ComfyUI-style visual Studio + Agent live-sync server
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from .artifact import save_artifact, verify_onnx_parity_and_benchmark
from .data_contract import load_standard_dataset, validate_dataset
from .graph import compile_graph, load_graph, save_graph, spec_to_graph, validate_graph
from .runtime import DecisionRunner
from .sizing import SIZE_PRESETS, count_parameters, export_blueprint, resolve_spec_for_budget
from .spec import ModelSpec, TrainSpec
from .studio import run_studio_server
from .train import train_from_dataset


def _load_json_or_yaml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml  # type: ignore[import-not-found]

        return dict(yaml.safe_load(text) or {})
    return dict(json.loads(text))


def _parse_blocks(raw: str) -> list[dict[str, Any]]:
    """Parse ``visual_emb:32,board:16,scalars:8`` into ``input_blocks``."""
    blocks = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Expected name:dim in --input-blocks, got {item!r}")
        name, dim_s = item.split(":", 1)
        blocks.append({"name": name.strip(), "dim": int(dim_s.strip())})
    return blocks


def _parse_heads(raw: str) -> dict[str, dict[str, Any]]:
    """Parse ``move:categorical:5,fire:binary:1,value:regression:1`` into ``heads``."""
    heads: dict[str, dict[str, Any]] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(":")]
        if len(parts) < 2:
            raise ValueError(f"Expected name:kind[:dim] in --heads, got {item!r}")
        hname, kind = parts[0], parts[1]
        dim = int(parts[2]) if len(parts) >= 3 else 1
        heads[hname] = {"kind": kind, "dim": dim}
    return heads


def cmd_design(args: argparse.Namespace) -> int:
    if args.config:
        cfg = _load_json_or_yaml(Path(args.config))
        spec = ModelSpec.from_dict(cfg)
        if spec.target_params is not None:
            spec = resolve_spec_for_budget(
                spec,
                target_params=spec.target_params,
                num_layers=spec.num_layers,
                arch=spec.arch,
            )
    else:
        blocks = _parse_blocks(args.input_blocks) if args.input_blocks else None
        temporal: dict[str, Any] | None = None
        if args.temporal == "frame_stack":
            frame_dim = sum(b["dim"] for b in blocks) if blocks else int(args.input_dim)
            in_dim = frame_dim * int(args.stack_frames)
            temporal = {
                "mode": "frame_stack",
                "stack_frames": int(args.stack_frames),
                "frame_dim": frame_dim,
            }
        elif args.temporal == "gru":
            in_dim = sum(b["dim"] for b in blocks) if blocks else int(args.input_dim)
            temporal = {
                "mode": "gru",
                "gru_hidden_dim": int(args.gru_hidden),
                "gru_layers": int(args.gru_layers),
            }
        else:
            in_dim = sum(b["dim"] for b in blocks) if blocks else int(args.input_dim)

        heads = _parse_heads(args.heads) if args.heads else None
        ranges = json.loads(args.ranges) if args.ranges else None
        hidden = [int(x) for x in args.hidden.split(",") if x.strip()] if args.hidden else []

        arch = args.arch
        target_params = args.target_params
        num_layers = args.num_layers
        if args.preset:
            p = SIZE_PRESETS[args.preset]
            target_params = target_params or p["target_params"]
            num_layers = num_layers or p["num_layers"]
            if arch == "auto":
                arch = p["arch"]

        spec_dict: dict[str, Any] = {
            "name": args.name or Path(args.out).name,
            "input_dim": in_dim,
            "arch": arch,
            "hidden": hidden,
            "hidden_activation": args.activation,
            "dropout": args.dropout,
            "l2": args.l2,
            "input_blocks": blocks,
            "temporal": temporal,
        }
        if num_layers is not None:
            spec_dict["num_layers"] = int(num_layers)
        if args.hidden_dim is not None:
            spec_dict["hidden_dim"] = int(args.hidden_dim)
        if heads is not None:
            spec_dict["heads"] = heads
        else:
            spec_dict["head"] = args.head
            spec_dict["k"] = int(args.output_dim)
            if ranges is not None:
                spec_dict["ranges"] = ranges
            if args.head == "trajectory":
                spec_dict["horizon"] = int(args.horizon)

        spec = ModelSpec.from_dict(spec_dict)
        if target_params is not None:
            spec = resolve_spec_for_budget(
                spec,
                target_params=int(target_params),
                num_layers=num_layers,
                arch=spec.arch,
            )

    res = export_blueprint(
        spec,
        args.out,
        export_skeleton_onnx=args.export_onnx,
        export_init_pt=args.export_pt,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_validate_data(args: argparse.Namespace) -> int:
    spec = ModelSpec.from_dict(_load_json_or_yaml(Path(args.spec)))
    ds = load_standard_dataset(args.data, spec=spec)
    report = validate_dataset(ds, spec)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    spec = ModelSpec.from_dict(_load_json_or_yaml(Path(args.spec)))
    if args.target_params is not None:
        spec = resolve_spec_for_budget(
            spec,
            target_params=int(args.target_params),
            num_layers=args.num_layers,
        )
    ds = load_standard_dataset(args.data, spec=spec)

    if args.train_config:
        tspec = TrainSpec.from_dict(_load_json_or_yaml(Path(args.train_config)))
    else:
        policy = json.loads(args.threshold_policy) if args.threshold_policy else None
        tspec = TrainSpec(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            seed=args.seed,
            optimizer=args.optimizer,
            scheduler=args.scheduler,
            grad_clip=args.grad_clip,
            ema_decay=args.ema_decay,
            threshold_policy=policy,
        )

    t0 = time.perf_counter()
    model, fitted_spec, metrics = train_from_dataset(spec, ds, tspec, verbose=args.verbose)
    metrics["train_elapsed_s"] = round(time.perf_counter() - t0, 3)

    ds_meta = {
        "source_file": str(Path(args.data).name),
        "n_samples": ds.n_samples,
        "x_shape": list(ds.X.shape),
        "meta": ds.meta,
    }
    saved = save_artifact(
        model,
        args.out,
        metrics=metrics,
        dataset=ds_meta,
        sample_x=ds.X[:64],
        verify_onnx=True,
    )
    print(json.dumps({"saved": saved, "metrics": metrics}, indent=2, ensure_ascii=False))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    root = Path(args.artifact)
    spec = ModelSpec.from_dict(json.loads((root / "spec.json").read_text(encoding="utf-8")))
    params = spec.param_count or count_parameters(spec)
    onnx_path = root / args.onnx_name
    info: dict[str, Any] = {
        "artifact_dir": str(root),
        "schema_version": spec.schema_version,
        "name": spec.name or root.name,
        "arch": spec.arch,
        "input_dim": spec.input_dim,
        "frame_dim": spec.frame_dim,
        "input_blocks": [b.to_dict() for b in spec.resolved_blocks],
        "hidden": spec.hidden,
        "temporal": spec.temporal_spec.to_dict(),
        "heads": {k: v.to_dict() for k, v in spec.resolved_heads.items()},
        "param_count": params,
        "has_input_mask": spec.input_mask is not None,
        "onnx_exists": onnx_path.is_file(),
    }
    if onnx_path.is_file():
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        info["onnx_size_bytes"] = onnx_path.stat().st_size
        info["onnx_inputs"] = [(i.name, i.shape) for i in sess.get_inputs()]
        info["onnx_outputs"] = [(o.name, o.shape) for o in sess.get_outputs()]
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    runner = DecisionRunner(args.artifact, onnx_filename=args.onnx_name, cpu_threads=args.threads)
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 0.5, size=(runner.spec.frame_dim,)).astype(np.float32)
    runner.reset()
    for _ in range(args.warmup):
        runner.step(x)
    lat = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        runner.step(x)
        lat.append((time.perf_counter() - t0) * 1000.0)
    out = {
        "artifact": str(args.artifact),
        "threads": args.threads,
        "runs": args.runs,
        "p50_ms": round(float(np.percentile(lat, 50)), 4),
        "p95_ms": round(float(np.percentile(lat, 95)), 4),
        "p99_ms": round(float(np.percentile(lat, 99)), 4),
        "mean_ms": round(float(np.mean(lat)), 4),
        "max_hz": round(1000.0 / max(1e-4, float(np.percentile(lat, 50))), 1),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def cmd_graph_validate(args: argparse.Namespace) -> int:
    graph = load_graph(args.graph)
    report = validate_graph(graph)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("valid") else 2


def cmd_graph_compile(args: argparse.Namespace) -> int:
    graph = load_graph(args.graph)
    compiled = compile_graph(graph)
    if args.out:
        res = export_blueprint(
            compiled.spec,
            args.out,
            export_skeleton_onnx=args.export_onnx,
            export_init_pt=args.export_pt,
            seed=args.seed,
        )
        out_path = Path(args.out)
        save_graph(graph, out_path / "graph.json")
        (out_path / "train_spec.json").write_text(
            json.dumps(compiled.train_spec.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        res["graph_path"] = str(out_path / "graph.json")
        res["train_spec_path"] = str(out_path / "train_spec.json")
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(compiled.to_dict(), indent=2, ensure_ascii=False))
    return 0


def cmd_graph_from_spec(args: argparse.Namespace) -> int:
    spec_dict = _load_json_or_yaml(Path(args.spec))
    graph = spec_to_graph(spec_dict, name=args.name or None)
    if args.out:
        save_graph(graph, args.out)
        print(
            json.dumps(
                {
                    "ok": True,
                    "out": str(Path(args.out).resolve()),
                    "nodes": len(graph.nodes),
                    "edges": len(graph.edges),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        print(json.dumps(graph.to_dict(), indent=2, ensure_ascii=False))
    return 0


def cmd_studio(args: argparse.Namespace) -> int:
    return run_studio_server(
        host=args.host,
        port=args.port,
        graph_path=args.graph,
        workspace_dir=args.workspace,
        open_browser=args.open,
        quiet=args.quiet,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="expertshell", description="Unified CPU Decision Model Engine (v2)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # design
    d = sub.add_parser("design", help="Create & export a parameterized model blueprint")
    d.add_argument("--config", type=str, default=None, help="JSON/YAML ModelSpec config file")
    d.add_argument("--name", type=str, default="")
    d.add_argument("--input-dim", type=int, default=32)
    d.add_argument("--input-blocks", type=str, default=None, help="e.g. visual_emb:32,board:16,scalars:8")
    d.add_argument("--head", type=str, default="binary")
    d.add_argument("--output-dim", type=int, default=1)
    d.add_argument("--horizon", type=int, default=1)
    d.add_argument("--heads", type=str, default=None, help="e.g. move:categorical:5,fire:binary:1,value:regression:1")
    d.add_argument("--ranges", type=str, default=None, help="JSON ranges for continuous/trajectory head")
    d.add_argument("--arch", type=str, default="auto", choices=["auto", "linear", "mlp", "resmlp", "swiglu_res"])
    d.add_argument("--preset", type=str, default=None, choices=sorted(SIZE_PRESETS.keys()))
    d.add_argument("--hidden", type=str, default=None, help="Explicit widths e.g. 128,64")
    d.add_argument("--num-layers", type=int, default=None)
    d.add_argument("--hidden-dim", type=int, default=None)
    d.add_argument("--target-params", type=int, default=None, help="Auto-size width to target parameter count")
    d.add_argument("--activation", type=str, default="gelu")
    d.add_argument("--dropout", type=float, default=0.0)
    d.add_argument("--l2", type=float, default=0.0)
    d.add_argument("--temporal", type=str, default="none", choices=["none", "frame_stack", "gru"])
    d.add_argument("--stack-frames", type=int, default=4)
    d.add_argument("--gru-hidden", type=int, default=128)
    d.add_argument("--gru-layers", type=int, default=1)
    d.add_argument("--export-onnx", action="store_true")
    d.add_argument("--export-pt", action="store_true")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", type=str, required=True)
    d.set_defaults(func=cmd_design)

    # validate-data
    v = sub.add_parser("validate-data", help="Validate standard .npz/.jsonl dataset against spec.json")
    v.add_argument("--spec", type=str, required=True)
    v.add_argument("--data", type=str, required=True)
    v.set_defaults(func=cmd_validate_data)

    # train
    t = sub.add_parser("train", help="Train model from blueprint + standard dataset and export ONNX")
    t.add_argument("--spec", type=str, required=True)
    t.add_argument("--data", type=str, required=True)
    t.add_argument("--out", type=str, required=True)
    t.add_argument("--train-config", type=str, default=None)
    t.add_argument("--target-params", type=int, default=None)
    t.add_argument("--num-layers", type=int, default=None)
    t.add_argument("--epochs", type=int, default=120)
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--weight-decay", type=float, default=1e-4)
    t.add_argument("--patience", type=int, default=15)
    t.add_argument("--optimizer", type=str, default="adamw", choices=["adam", "adamw"])
    t.add_argument("--scheduler", type=str, default="cosine", choices=["none", "cosine"])
    t.add_argument("--grad-clip", type=float, default=2.0)
    t.add_argument("--ema-decay", type=float, default=0.0)
    t.add_argument("--threshold-policy", type=str, default=None)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--verbose", action="store_true")
    t.set_defaults(func=cmd_train)

    # inspect
    i = sub.add_parser("inspect", help="Inspect a v1 or v2 artifact directory")
    i.add_argument("artifact", type=str)
    i.add_argument("--onnx-name", type=str, default="model.onnx")
    i.set_defaults(func=cmd_inspect)

    # benchmark
    b = sub.add_parser("benchmark", help="Profile single-step CPU ONNX latency")
    b.add_argument("artifact", type=str)
    b.add_argument("--onnx-name", type=str, default="model.onnx")
    b.add_argument("--threads", type=int, default=2)
    b.add_argument("--warmup", type=int, default=30)
    b.add_argument("--runs", type=int, default=300)
    b.set_defaults(func=cmd_benchmark)

    # graph (headless Graph IR CLI for Agents & scripts)
    g = sub.add_parser("graph", help="Headless Graph IR operations (validate, compile, from-spec)")
    gsub = g.add_subparsers(dest="graph_cmd", required=True)

    gv = gsub.add_parser("validate", help="Validate a graph.json and infer port shapes / param count")
    gv.add_argument("--graph", type=str, required=True)
    gv.set_defaults(func=cmd_graph_validate)

    gc = gsub.add_parser("compile", help="Compile a graph.json into ModelSpec / blueprint directory")
    gc.add_argument("--graph", type=str, required=True)
    gc.add_argument("--out", type=str, default=None, help="Optional output blueprint directory")
    gc.add_argument("--export-onnx", action="store_true")
    gc.add_argument("--export-pt", action="store_true")
    gc.add_argument("--seed", type=int, default=0)
    gc.set_defaults(func=cmd_graph_compile)

    gf = gsub.add_parser("from-spec", help="Convert any v1/v2 spec.json into a studio graph.json")
    gf.add_argument("--spec", type=str, required=True)
    gf.add_argument("--out", type=str, default=None)
    gf.add_argument("--name", type=str, default="")
    gf.set_defaults(func=cmd_graph_from_spec)

    # studio (ComfyUI-style visual node-graph server)
    s = sub.add_parser("studio", help="Launch Expert Studio visual node-graph + Agent hot-sync server")
    s.add_argument("--host", type=str, default="127.0.0.1")
    s.add_argument("--port", type=int, default=7860)
    s.add_argument("--graph", type=str, default=None, help="Path to active graph.json")
    s.add_argument("--workspace", type=str, default=None, help="Workspace root directory")
    s.add_argument("--open", action="store_true", help="Open browser automatically")
    s.add_argument("--quiet", action="store_true", help="Suppress per-request HTTP logs")
    s.set_defaults(func=cmd_studio)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
