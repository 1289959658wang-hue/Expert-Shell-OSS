"""Zero-extra-dependency HTTP + SSE Backend Server for ``expert-shell`` v2 Studio.

Powers both the ComfyUI-style visual node-graph Web GUI and real-time
Agent-to-GUI hot-sync using ONLY Python stdlib + ``expertshell``:

- Atomic graph persistence (``PUT /api/graph``) with self-save SHA-256 tracking
  so GUI saves never echo back as external changes.
- Background file-watcher daemon polling the active ``*.graph.json`` every 0.35s
  and broadcasting SSE ``event: graph_external_change`` whenever an Agent edits
  the graph directly on disk.
- Background training job manager (``POST /api/train``) with real-time per-epoch
  ``train_progress`` SSE curves, genuine v2 ONNX artifact export, parity audit,
  and CPU latency benchmarking.
- Instant live probing (``POST /api/probe``) backed by cached
  ``GraphPipelineRunner`` instances (preserving ``frame_stack`` / ``GRU`` state
  across steps) with automatic lazy skeleton-ONNX export for untrained graphs.
"""

from __future__ import annotations

import copy
import gc
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import queue
import re
import shutil
import tempfile
import threading
import time
import traceback
from typing import Any, Callable
from urllib.parse import unquote, urlparse
import uuid
import webbrowser

import numpy as np
import torch

from ..artifact import save_artifact
from ..data_contract import (
    StandardDataset,
    fit_preprocess_stats,
    load_standard_dataset,
    validate_dataset,
)
from ..graph import (
    CompiledGraph,
    GraphPipelineRunner,
    GraphSpec,
    compile_graph,
    generate_synthetic_dataset_for_graph,
    get_node_catalog,
    load_graph,
    save_graph,
    spec_to_graph,
    validate_graph,
)
from ..metrics import calibrate_threshold, evaluate_head_predictions
from ..model import ExpertNet
from ..pretrain import train_hierarchical_v3
from ..runtime import DecisionRunner
from ..sizing import count_parameters, export_blueprint
from ..spec import ModelSpec, TrainSpec
from ..train import (
    _compute_batch_loss,
    _normalize_targets_dict,
    _predict_dataset_numpy,
    build_seeded,
    train_from_dataset,
)

# ---------------------------------------------------------------------------
# Constants & JSON helpers
# ---------------------------------------------------------------------------

STUDIO_VERSION = "2.0.0"
DEFAULT_POLL_INTERVAL = 0.35
SSE_KEEPALIVE_SECONDS = 15.0
MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB

_REPO_ROOT = Path(__file__).resolve().parents[3]
_STATIC_DIR = Path(__file__).resolve().parent / "static"

_MIME_OVERRIDES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".txt": "text/plain; charset=utf-8",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(_to_jsonable(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _sanitize_name(name: str, fallback: str = "model") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip()).strip("._-")
    return cleaned or fallback


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy/PyTorch/Path/Spec objects into strict RFC 8259 JSON values."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _to_jsonable(obj.to_dict())
    if isinstance(obj, torch.Tensor):
        return _to_jsonable(obj.detach().cpu().numpy().tolist())
    return str(obj)


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(_to_jsonable(payload), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes to ``path`` using a same-directory temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        # Windows antivirus / concurrent watcher reads can briefly lock target files.
        last_exc: Exception | None = None
        for attempt in range(6):
            try:
                os.replace(tmp_path, path)
                last_exc = None
                break
            except PermissionError as exc:
                last_exc = exc
                time.sleep(0.015 * (attempt + 1))
        if last_exc is not None:
            raise last_exc
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _minimal_fallback_graph() -> dict[str, Any]:
    """Generate a guaranteed-valid minimal starter graph when example templates are absent."""
    starter_spec = {
        "schema_version": 2,
        "name": "starter_binary_gate",
        "arch": "mlp",
        "input_dim": 8,
        "hidden": [32, 16],
        "hidden_activation": "gelu",
        "head": "binary",
        "k": 1,
        "dropout": 0.0,
    }
    try:
        gs = spec_to_graph(starter_spec, name="starter_binary_gate")
        return gs.to_dict() if hasattr(gs, "to_dict") else dict(gs)
    except Exception:
        return {
            "schema_version": 2,
            "name": "starter_binary_gate",
            "nodes": [],
            "edges": [],
        }


# ---------------------------------------------------------------------------
# Streaming training wrapper (100% faithful to expertshell.train.train_from_dataset)
# ---------------------------------------------------------------------------


def _train_from_dataset_streaming(
    spec: ModelSpec,
    dataset: StandardDataset,
    tspec: TrainSpec,
    *,
    on_epoch: Callable[[dict[str, Any], float, int], None] | None = None,
) -> tuple[ExpertNet, ModelSpec, dict[str, Any], list[dict[str, Any]]]:
    """Run ``train_from_dataset`` semantics with real-time per-epoch callbacks.

    Mirrors ``expertshell.train.train_from_dataset`` + ``_fit_on_splits`` step for
    step so exported weights, preprocessing stats, calibrated thresholds, and
    metrics are 100% identical to CLI training while streaming live loss curves
    over SSE.
    """
    val_report = validate_dataset(dataset, spec)

    has_explicit_val = dataset.split is not None and bool(np.any(dataset.split == "val"))
    has_gold = dataset.split is not None and bool(np.any(dataset.split == "gold"))

    if dataset.split is not None:
        tr_ds = dataset.get_split("train")
        gd_ds = dataset.get_split("gold") if has_gold else None
        if has_explicit_val:
            va_ds = dataset.get_split("val")
        else:
            rng = np.random.default_rng(tspec.seed)
            perm = rng.permutation(tr_ds.n_samples)
            n_val = max(1, int(round(tr_ds.n_samples * tspec.val_fraction)))
            va_ds = tr_ds.subset(perm[:n_val])
            tr_ds = tr_ds.subset(perm[n_val:])
    else:
        rng = np.random.default_rng(tspec.seed)
        perm = rng.permutation(dataset.n_samples)
        n_val = max(1, int(round(dataset.n_samples * tspec.val_fraction)))
        va_ds = dataset.subset(perm[:n_val])
        tr_ds = dataset.subset(perm[n_val:])
        gd_ds = None

    fitted_spec = fit_preprocess_stats(tr_ds.X, spec)
    model = build_seeded(fitted_spec, tspec.seed)
    fitted_spec.param_count = model.count_parameters()

    y_tr_np = _normalize_targets_dict(tr_ds, fitted_spec)
    y_va_np = _normalize_targets_dict(va_ds, fitted_spec)

    dev = torch.device(tspec.device)
    model.to(dev)
    xt = torch.as_tensor(tr_ds.X, dtype=torch.float32).to(dev)
    xv = torch.as_tensor(va_ds.X, dtype=torch.float32).to(dev)
    yt = {k: torch.as_tensor(v).to(dev) for k, v in y_tr_np.items()}
    yv = {k: torch.as_tensor(v).to(dev) for k, v in y_va_np.items()}
    wt = (
        torch.as_tensor(tr_ds.sample_weight, dtype=torch.float32).to(dev)
        if tr_ds.sample_weight is not None
        else None
    )
    wv = (
        torch.as_tensor(va_ds.sample_weight, dtype=torch.float32).to(dev)
        if va_ds.sample_weight is not None
        else None
    )
    mt = (
        torch.as_tensor(tr_ds.action_mask, dtype=torch.float32).to(dev)
        if tr_ds.action_mask is not None
        else None
    )
    mv = (
        torch.as_tensor(va_ds.action_mask, dtype=torch.float32).to(dev)
        if va_ds.action_mask is not None
        else None
    )

    torch.manual_seed(tspec.seed)
    generator = torch.Generator().manual_seed(tspec.seed)

    wd = tspec.weight_decay if tspec.weight_decay > 0 else float(model.spec.l2)
    if tspec.optimizer == "adamw":
        optimiser: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(), lr=tspec.lr, weight_decay=wd
        )
    else:
        optimiser = torch.optim.Adam(model.parameters(), lr=tspec.lr, weight_decay=wd)

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=max(1, tspec.epochs), eta_min=tspec.min_lr
        )
        if tspec.scheduler == "cosine"
        else None
    )

    ema_model = copy.deepcopy(model) if tspec.ema_decay > 0.0 else None
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history: list[dict[str, Any]] = []

    n_tr = len(xt)
    min_ep = min(max(1, int(tspec.min_epochs)), max(1, int(tspec.epochs)))
    for epoch in range(1, tspec.epochs + 1):
        model.train()
        perm_t = torch.randperm(n_tr, generator=generator)
        total_loss = 0.0
        for start in range(0, n_tr, tspec.batch_size):
            b_idx = perm_t[start : start + tspec.batch_size]
            b_dev = b_idx.to(dev)
            optimiser.zero_grad(set_to_none=True)
            loss, _ = _compute_batch_loss(
                model,
                xt[b_dev],
                {k: v[b_dev] for k, v in yt.items()},
                w_batch=wt[b_dev] if wt is not None else None,
                mask_batch=mt[b_dev] if mt is not None else None,
            )
            loss.backward()
            if tspec.grad_clip is not None and tspec.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=float(tspec.grad_clip)
                )
            optimiser.step()
            if ema_model is not None:
                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(tspec.ema_decay).add_(p_cur, alpha=1.0 - tspec.ema_decay)
            total_loss += float(loss.detach().item()) * len(b_idx)

        if scheduler is not None:
            scheduler.step()

        eval_net = ema_model if ema_model is not None else model
        eval_net.eval()
        with torch.no_grad():
            val_loss_t, val_parts = _compute_batch_loss(
                eval_net, xv, yv, w_batch=wv, mask_batch=mv
            )
            val_loss = float(val_loss_t.item())

        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(total_loss / max(1, n_tr), 6),
            "val_loss": round(val_loss, 6),
        }
        if len(val_parts) > 1:
            row["val_heads"] = {k: round(float(v), 6) for k, v in val_parts.items()}
        history.append(row)

        if epoch >= min_ep:
            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(eval_net.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
        elif best_epoch == 0:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(eval_net.state_dict())

        if on_epoch is not None:
            on_epoch(row, best_val, best_epoch)

        if epoch >= min_ep and bad_epochs >= tspec.patience:
            break

    model.load_state_dict(best_state)
    model.cpu()
    model.eval()

    va_preds = _predict_dataset_numpy(model, va_ds.X)
    val_metrics: dict[str, Any] = {}
    calibrated_thresholds: dict[str, float] = {}

    for hname, hspec in fitted_spec.resolved_heads.items():
        thr: float | list[float] | None = hspec.threshold
        if hspec.kind == "binary":
            pol = tspec.threshold_policy
            if isinstance(pol, dict) and hname in pol and isinstance(pol[hname], dict):
                pol = pol[hname]
            thr = calibrate_threshold(y_va_np[hname], va_preds[hname], pol)
            calibrated_thresholds[hname] = float(thr)
        val_metrics[hname] = evaluate_head_predictions(
            hspec,
            y_va_np[hname],
            va_preds[hname],
            threshold=thr,
            action_mask=va_ds.action_mask,
        )

    metrics: dict[str, Any] = {
        "schema_version": 2,
        "param_count": fitted_spec.param_count,
        "arch": fitted_spec.arch,
        "validation_contract": val_report,
        "train_rows": tr_ds.n_samples,
        "val_rows": va_ds.n_samples,
        "best_epoch": best_epoch,
        "best_val_loss": round(float(best_val), 6),
        "val_metrics": val_metrics
        if fitted_spec.is_multi_head
        else val_metrics[fitted_spec.head_names[0]],
        "history": history,
    }
    if calibrated_thresholds:
        if not fitted_spec.is_multi_head:
            t_val = next(iter(calibrated_thresholds.values()))
            fitted_spec.threshold = round(float(t_val), 6)
            metrics["threshold"] = round(float(t_val), 6)
        else:
            fitted_spec.threshold = {k: round(float(v), 6) for k, v in calibrated_thresholds.items()}
            metrics["thresholds"] = dict(fitted_spec.threshold)

    if gd_ds is not None and gd_ds.n_samples > 0:
        gd_preds = _predict_dataset_numpy(model, gd_ds.X)
        y_gd_np = _normalize_targets_dict(gd_ds, fitted_spec)
        gold_metrics: dict[str, Any] = {}
        for hname, hspec in fitted_spec.resolved_heads.items():
            thr = calibrated_thresholds.get(hname, hspec.threshold)
            gold_metrics[hname] = evaluate_head_predictions(
                hspec,
                y_gd_np[hname],
                gd_preds[hname],
                threshold=thr,
                action_mask=gd_ds.action_mask,
            )
        metrics["gold_rows"] = gd_ds.n_samples
        metrics["gold_metrics"] = (
            gold_metrics if fitted_spec.is_multi_head else gold_metrics[fitted_spec.head_names[0]]
        )

    model.spec = fitted_spec
    return model, fitted_spec, metrics, history


# ---------------------------------------------------------------------------
# SSE Event Hub
# ---------------------------------------------------------------------------


class SSEHub:
    """Thread-safe fan-out broadcaster for Server-Sent Events (SSE)."""

    def __init__(self, max_queue_size: int = 256) -> None:
        self._lock = threading.Lock()
        self._subscribers: set[queue.Queue[tuple[str, str] | None]] = set()
        self._max_queue_size = max_queue_size

    def subscribe(self) -> queue.Queue[tuple[str, str] | None]:
        q: queue.Queue[tuple[str, str] | None] = queue.Queue(maxsize=self._max_queue_size)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue[tuple[str, str] | None]) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def client_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def publish(self, event: str, data: dict[str, Any]) -> int:
        encoded = json.dumps(_to_jsonable(data), ensure_ascii=False, allow_nan=False)
        item = (str(event), encoded)
        with self._lock:
            subs = list(self._subscribers)
        delivered = 0
        for q in subs:
            try:
                q.put_nowait(item)
                delivered += 1
            except queue.Full:
                # Drop oldest message so slow clients never block the broadcaster
                try:
                    q.get_nowait()
                    q.put_nowait(item)
                    delivered += 1
                except (queue.Empty, queue.Full):
                    pass
        return delivered

    def close_all(self) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(None)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(None)
                except (queue.Empty, queue.Full):
                    pass


# ---------------------------------------------------------------------------
# Cached Runner Wrapper
# ---------------------------------------------------------------------------


class _CachedRunnerEntry:
    def __init__(self, runner: GraphPipelineRunner, artifact_dir: Path, mode: str) -> None:
        self.runner = runner
        self.artifact_dir = artifact_dir
        self.mode = mode
        self.step_count = 0
        self.lock = threading.RLock()


# ---------------------------------------------------------------------------
# StudioState
# ---------------------------------------------------------------------------


class StudioState:
    """Centralized thread-safe state for Studio persistence, file-watching, training, and probing."""

    def __init__(
        self,
        *,
        workspace_dir: str | Path | None = None,
        graph_path: str | Path | None = None,
        static_dir: str | Path | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        quiet: bool = False,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve() if workspace_dir else Path.cwd().resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

        if graph_path is not None:
            gp = Path(graph_path)
            self.graph_path = gp.resolve() if gp.is_absolute() else (self.workspace_dir / gp).resolve()
        else:
            self.graph_path = (self.workspace_dir / "studio.graph.json").resolve()

        self.static_dir = Path(static_dir).resolve() if static_dir else _STATIC_DIR.resolve()
        self.poll_interval = max(0.05, float(poll_interval))
        self.quiet = bool(quiet)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._watcher_thread: threading.Thread | None = None
        self.sse = SSEHub()

        self.last_self_sha256: str = ""
        self.last_known_sha256: str = ""
        self.last_mtime_ns: int = 0

        self._jobs: dict[str, dict[str, Any]] = {}
        self._job_order: list[str] = []
        self._latest_completed_job_by_sha: dict[str, str] = {}

        self._runners: dict[tuple[str, str], _CachedRunnerEntry] = {}
        self._skeleton_dirs: dict[str, Path] = {}
        self._temp_root = Path(tempfile.mkdtemp(prefix="expertshell_studio_"))

        self._ensure_graph_initialized()

    # -- Lifecycle ----------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            if self._watcher_thread is not None and self._watcher_thread.is_alive():
                return
            self._stop_event.clear()
            self._watcher_thread = threading.Thread(
                target=self._watch_graph_loop,
                name="expertshell-studio-watcher",
                daemon=True,
            )
            self._watcher_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.sse.close_all()
        watcher = self._watcher_thread
        if watcher is not None and watcher.is_alive() and watcher is not threading.current_thread():
            watcher.join(timeout=2.0)
        with self._lock:
            self._runners.clear()
            self._skeleton_dirs.clear()
        gc.collect()
        if self._temp_root.exists():
            shutil.rmtree(self._temp_root, ignore_errors=True)

    @property
    def watcher_alive(self) -> bool:
        return self._watcher_thread is not None and self._watcher_thread.is_alive()

    # -- Search roots & initialization --------------------------------------

    def _example_roots(self) -> list[Path]:
        roots: list[Path] = []
        seen: set[Path] = set()
        for candidate in (self.workspace_dir, _REPO_ROOT):
            res = candidate.resolve()
            if res not in seen and res.exists():
                seen.add(res)
                roots.append(res)
        return roots

    def _find_default_template_graph(self) -> dict[str, Any]:
        for root in self._example_roots():
            ex_graph = root / "examples" / "graphs" / "game_2048_studio.graph.json"
            if ex_graph.is_file():
                try:
                    raw = json.loads(ex_graph.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        return raw
                except Exception:
                    pass

        for root in self._example_roots():
            ex_bp = root / "examples" / "blueprints" / "game_2048_policy_value.json"
            if ex_bp.is_file():
                try:
                    spec_raw = json.loads(ex_bp.read_text(encoding="utf-8"))
                    gs = spec_to_graph(spec_raw, name=spec_raw.get("name", "game_2048_policy_value"))
                    return gs.to_dict() if hasattr(gs, "to_dict") else dict(gs)
                except Exception:
                    pass

        return _minimal_fallback_graph()

    def _ensure_graph_initialized(self) -> None:
        with self._lock:
            if not self.graph_path.is_file():
                initial_graph = self._find_default_template_graph()
                raw_bytes = (
                    json.dumps(_to_jsonable(initial_graph), indent=2, ensure_ascii=False) + "\n"
                ).encode("utf-8")
                _atomic_write_bytes(self.graph_path, raw_bytes)
            raw_bytes = self.graph_path.read_bytes()
            sha = _sha256_bytes(raw_bytes)
            self.last_self_sha256 = sha
            self.last_known_sha256 = sha
            try:
                self.last_mtime_ns = self.graph_path.stat().st_mtime_ns
            except OSError:
                self.last_mtime_ns = 0

    # -- Graph validation & compilation -------------------------------------

    def inspect_graph(self, graph_dict: dict[str, Any]) -> dict[str, Any]:
        """Validate and attempt to compile a graph dict without raising on user graph errors."""
        validation = _to_jsonable(validate_graph(graph_dict))
        compiled_dict: dict[str, Any] | None = None
        compile_error: str | None = None
        summary = dict(validation.get("summary") or {})

        if validation.get("valid", False):
            try:
                compiled = compile_graph(graph_dict)
                compiled_dict = _to_jsonable(compiled.to_dict())
                if compiled.spec.param_count is None:
                    try:
                        pcount = count_parameters(compiled.spec)
                        if isinstance(compiled_dict, dict) and isinstance(compiled_dict.get("spec"), dict):
                            compiled_dict["spec"]["param_count"] = pcount
                        summary.setdefault("param_count", pcount)
                    except Exception:
                        pass
                else:
                    summary.setdefault("param_count", compiled.spec.param_count)
            except Exception as exc:
                compile_error = str(exc)

        return {
            "validation": validation,
            "compiled": compiled_dict,
            "compile_error": compile_error,
            "summary": summary,
        }

    def read_active_graph(self) -> dict[str, Any]:
        with self._lock:
            if not self.graph_path.is_file():
                self._ensure_graph_initialized()
            raw_bytes = self.graph_path.read_bytes()
            sha = _sha256_bytes(raw_bytes)
            stat = self.graph_path.stat()
            graph_dict = json.loads(raw_bytes.decode("utf-8"))
        inspected = self.inspect_graph(graph_dict)
        return {
            "ok": True,
            "path": str(self.graph_path),
            "sha256": sha,
            "mtime": round(stat.st_mtime, 6),
            "graph": graph_dict,
            "validation": inspected["validation"],
            "compiled": inspected["compiled"],
            "compile_error": inspected["compile_error"],
            "summary": inspected["summary"],
        }

    def save_active_graph(self, graph_dict: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(graph_dict, dict):
            raise ValueError("Graph payload must be a JSON object")
        raw_bytes = (
            json.dumps(_to_jsonable(graph_dict), indent=2, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        new_sha = _sha256_bytes(raw_bytes)

        with self._lock:
            # Record self-save sha BEFORE writing so watcher never echoes it as external change
            self.last_self_sha256 = new_sha
            self.last_known_sha256 = new_sha
            _atomic_write_bytes(self.graph_path, raw_bytes)
            stat = self.graph_path.stat()
            self.last_mtime_ns = stat.st_mtime_ns

        inspected = self.inspect_graph(graph_dict)
        return {
            "ok": True,
            "saved": True,
            "path": str(self.graph_path),
            "sha256": new_sha,
            "mtime": round(stat.st_mtime, 6),
            "graph": graph_dict,
            "validation": inspected["validation"],
            "compiled": inspected["compiled"],
            "compile_error": inspected["compile_error"],
            "summary": inspected["summary"],
        }

    # -- Background File Watcher (Agent-to-GUI Hot-Sync) --------------------

    def _watch_graph_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval):
            try:
                if not self.graph_path.is_file():
                    continue
                stat = self.graph_path.stat()
                raw_bytes = self.graph_path.read_bytes()
                sha = _sha256_bytes(raw_bytes)

                with self._lock:
                    if sha == self.last_known_sha256 or sha == self.last_self_sha256:
                        continue

                # Parse outside lock; skip transiently partial writes until next tick
                try:
                    graph_dict = json.loads(raw_bytes.decode("utf-8"))
                    if not isinstance(graph_dict, dict):
                        continue
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue

                inspected = self.inspect_graph(graph_dict)
                with self._lock:
                    # Double-check a concurrent GUI save didn't overwrite in between
                    if sha == self.last_self_sha256 or sha == self.last_known_sha256:
                        continue
                    self.last_known_sha256 = sha
                    self.last_mtime_ns = stat.st_mtime_ns

                self.sse.publish(
                    "graph_external_change",
                    {
                        "ok": True,
                        "path": str(self.graph_path),
                        "sha256": sha,
                        "mtime": round(stat.st_mtime, 6),
                        "graph": graph_dict,
                        "validation": inspected["validation"],
                        "compiled": inspected["compiled"],
                        "compile_error": inspected["compile_error"],
                        "summary": inspected["summary"],
                        "timestamp": time.time(),
                    },
                )
            except OSError:
                continue
            except Exception:
                continue

    # -- Templates scanner --------------------------------------------------

    def list_templates(self) -> dict[str, Any]:
        graphs: list[dict[str, Any]] = []
        blueprints: list[dict[str, Any]] = []
        seen_paths: set[Path] = set()

        for root in self._example_roots():
            graph_dir = root / "examples" / "graphs"
            if graph_dir.is_dir():
                for fp in sorted(graph_dir.glob("*.graph.json")):
                    res = fp.resolve()
                    if res in seen_paths:
                        continue
                    seen_paths.add(res)
                    try:
                        data = json.loads(fp.read_text(encoding="utf-8"))
                        if not isinstance(data, dict):
                            continue
                        tpl_id = fp.name[: -len(".graph.json")]
                        graphs.append(
                            {
                                "id": tpl_id,
                                "name": str(data.get("name") or tpl_id),
                                "description": str(data.get("description") or ""),
                                "kind": "graph",
                                "path": str(res),
                                "node_count": len(data.get("nodes") or []),
                                "edge_count": len(data.get("edges") or []),
                                "graph": data,
                            }
                        )
                    except Exception:
                        continue

            bp_dir = root / "examples" / "blueprints"
            if bp_dir.is_dir():
                for fp in sorted(bp_dir.glob("*.json")):
                    res = fp.resolve()
                    if res in seen_paths:
                        continue
                    seen_paths.add(res)
                    try:
                        spec_raw = json.loads(fp.read_text(encoding="utf-8"))
                        if not isinstance(spec_raw, dict):
                            continue
                        tpl_id = fp.stem
                        name = str(spec_raw.get("name") or tpl_id)
                        graph_dict: dict[str, Any] | None = None
                        try:
                            gs = spec_to_graph(spec_raw, name=name)
                            graph_dict = gs.to_dict() if hasattr(gs, "to_dict") else dict(gs)
                        except Exception:
                            graph_dict = None
                        blueprints.append(
                            {
                                "id": tpl_id,
                                "name": name,
                                "description": str(
                                    spec_raw.get("description")
                                    or f"{spec_raw.get('arch', 'auto')} blueprint (input_dim={spec_raw.get('input_dim', '?')})"
                                ),
                                "kind": "blueprint",
                                "path": str(res),
                                "spec": spec_raw,
                                "graph": graph_dict,
                            }
                        )
                    except Exception:
                        continue

        return {
            "ok": True,
            "templates": graphs + blueprints,
            "graphs": graphs,
            "blueprints": blueprints,
        }

    # -- Blueprint export ---------------------------------------------------

    def export_graph_blueprint(self, payload: dict[str, Any]) -> dict[str, Any]:
        graph_dict = payload.get("graph")
        if graph_dict is None:
            graph_dict = self.read_active_graph()["graph"]
        if not isinstance(graph_dict, dict):
            raise ValueError("graph must be a JSON object")

        compiled = compile_graph(graph_dict)
        out_dir_raw = payload.get("out_dir")
        if out_dir_raw:
            out_dir = Path(str(out_dir_raw))
            if not out_dir.is_absolute():
                out_dir = (self.workspace_dir / out_dir).resolve()
        else:
            safe_name = _sanitize_name(
                str(graph_dict.get("name") or compiled.spec.name or "studio_blueprint"),
                fallback="studio_blueprint",
            )
            out_dir = (self.workspace_dir / "artifacts" / "blueprints" / safe_name).resolve()

        export_skel = bool(payload.get("export_skeleton_onnx", True))
        export_pt = bool(payload.get("export_init_pt", False))
        seed = int(payload.get("seed", 0))

        bp = export_blueprint(
            compiled.spec,
            out_dir,
            export_skeleton_onnx=export_skel,
            export_init_pt=export_pt,
            seed=seed,
        )
        saved_graph_path = out_dir / "graph.json"
        _atomic_write_bytes(
            saved_graph_path,
            (json.dumps(_to_jsonable(graph_dict), indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        )
        return {
            "ok": True,
            "blueprint": _to_jsonable(bp),
            "graph_path": str(saved_graph_path),
            "compiled": _to_jsonable(compiled.to_dict()),
        }

    # -- Background Training Job Manager ------------------------------------

    def _resolve_workspace_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute():
            return p.resolve()
        cand = (self.workspace_dir / p).resolve()
        if cand.exists():
            return cand
        repo_cand = (_REPO_ROOT / p).resolve()
        if repo_cand.exists():
            return repo_cand
        return cand

    def start_training_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        graph_dict = payload.get("graph")
        if graph_dict is None:
            graph_dict = self.read_active_graph()["graph"]
        if not isinstance(graph_dict, dict):
            raise ValueError("graph must be a JSON object")

        validation = _to_jsonable(validate_graph(graph_dict))
        if not validation.get("valid", False):
            err_list = validation.get("errors") or ["Graph validation failed"]
            raise ValueError("; ".join(str(e) for e in err_list))

        compiled = compile_graph(graph_dict)
        graph_sha = _sha256_json(graph_dict)

        job_id = f"job_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        out_dir_raw = payload.get("out_dir")
        if out_dir_raw:
            out_dir = Path(str(out_dir_raw))
            if not out_dir.is_absolute():
                out_dir = (self.workspace_dir / out_dir).resolve()
        else:
            safe_name = _sanitize_name(
                str(graph_dict.get("name") or compiled.spec.name or "model"),
                fallback="model",
            )
            out_dir = (self.workspace_dir / "artifacts" / "studio_runs" / f"{safe_name}_{job_id}").resolve()

        # Resolve training hyperparameters (payload overrides graph train_spec)
        tspec_dict = compiled.train_spec.to_dict()
        if payload.get("epochs") is not None:
            tspec_dict["epochs"] = max(1, int(payload["epochs"]))
        if payload.get("batch_size") is not None:
            tspec_dict["batch_size"] = max(1, int(payload["batch_size"]))
        if payload.get("lr") is not None:
            tspec_dict["lr"] = float(payload["lr"])
        if payload.get("patience") is not None:
            tspec_dict["patience"] = max(1, int(payload["patience"]))
        if payload.get("seed") is not None:
            tspec_dict["seed"] = int(payload["seed"])
        tspec = TrainSpec.from_dict(tspec_dict)

        # Resolve dataset source
        ds_cfg = compiled.dataset_config if isinstance(compiled.dataset_config, dict) else {}
        explicit_data_path = payload.get("data_path")
        cfg_data_path = ds_cfg.get("path") or ds_cfg.get("data_path")
        data_path_str = str(explicit_data_path).strip() if explicit_data_path is not None else ""
        if not data_path_str and cfg_data_path:
            data_path_str = str(cfg_data_path).strip()

        if "use_synthetic" in payload and payload["use_synthetic"] is not None:
            use_synthetic = bool(payload["use_synthetic"])
        else:
            use_synthetic = not bool(data_path_str)

        synthetic_samples = int(
            payload.get("synthetic_samples")
            or ds_cfg.get("synthetic_samples")
            or ds_cfg.get("n_samples")
            or 360
        )
        synthetic_samples = max(24, synthetic_samples)

        now = time.time()
        job_record: dict[str, Any] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "progress": 0.0,
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "elapsed_s": None,
            "graph_name": str(graph_dict.get("name") or compiled.spec.name or "studio_model"),
            "graph_sha256": graph_sha,
            "graph": copy.deepcopy(graph_dict),
            "artifact_dir": str(out_dir),
            "onnx_path": str(out_dir / "model.onnx"),
            "use_synthetic": use_synthetic,
            "data_path": data_path_str or None,
            "synthetic_samples": synthetic_samples if use_synthetic else None,
            "epochs": tspec.epochs,
            "current_epoch": 0,
            "train_loss": None,
            "val_loss": None,
            "best_val_loss": None,
            "best_epoch": 0,
            "history": [],
            "metrics": None,
            "benchmark": None,
            "saved": None,
            "param_count": compiled.spec.param_count,
            "error": None,
        }

        with self._lock:
            self._jobs[job_id] = job_record
            self._job_order.insert(0, job_id)

        worker = threading.Thread(
            target=self._run_training_job,
            args=(job_id, copy.deepcopy(graph_dict), compiled, tspec, out_dir, use_synthetic, data_path_str, synthetic_samples),
            name=f"expertshell-train-{job_id}",
            daemon=True,
        )
        worker.start()

        return {
            "ok": True,
            "job_id": job_id,
            "status": "queued",
            "job": self._public_job(job_record),
        }

    def _public_job(self, job: dict[str, Any], *, include_graph: bool = False) -> dict[str, Any]:
        out = {k: v for k, v in job.items() if k != "graph" or include_graph}
        return _to_jsonable(out)

    def list_jobs(self) -> dict[str, Any]:
        with self._lock:
            jobs = [self._public_job(self._jobs[jid]) for jid in self._job_order if jid in self._jobs]
        return {"ok": True, "jobs": jobs}

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return self._public_job(job, include_graph=True)

    def _update_job(self, job_id: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            job = self._jobs[job_id]
            job.update(fields)
            return dict(job)

    def _benchmark_artifact(self, artifact_dir: Path, *, cpu_threads: int = 2) -> dict[str, Any]:
        runner = DecisionRunner(artifact_dir, cpu_threads=cpu_threads)
        rng = np.random.default_rng(0)
        x = rng.normal(0.0, 0.5, size=(runner.spec.frame_dim,)).astype(np.float32)
        runner.reset()
        for _ in range(10):
            runner.step(x)
        lat_ms: list[float] = []
        for _ in range(50):
            t0 = time.perf_counter()
            runner.step(x)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        p50 = float(np.percentile(lat_ms, 50))
        p95 = float(np.percentile(lat_ms, 95))
        mean = float(np.mean(lat_ms))
        return {
            "threads": int(cpu_threads),
            "runs": len(lat_ms),
            "p50_ms": round(p50, 4),
            "p95_ms": round(p95, 4),
            "mean_ms": round(mean, 4),
            "max_hz": round(1000.0 / max(1e-4, p50), 1),
        }

    def _run_training_job(
        self,
        job_id: str,
        graph_dict: dict[str, Any],
        compiled: CompiledGraph,
        tspec: TrainSpec,
        out_dir: Path,
        use_synthetic: bool,
        data_path_str: str,
        synthetic_samples: int,
    ) -> None:
        t0 = time.perf_counter()
        self._update_job(job_id, status="running", stage="compiling", started_at=time.time(), progress=0.02)
        self.sse.publish(
            "train_started",
            {
                "job_id": job_id,
                "status": "running",
                "stage": "compiling",
                "epochs": tspec.epochs,
                "artifact_dir": str(out_dir),
                "timestamp": time.time(),
            },
        )
        try:
            spec = copy.deepcopy(compiled.spec)

            # Stage: dataset loading / synthetic generation & validation
            self._update_job(job_id, stage="validating_data", progress=0.06)
            self.sse.publish(
                "train_progress",
                {
                    "job_id": job_id,
                    "status": "running",
                    "stage": "validating_data",
                    "progress": 0.06,
                    "epoch": 0,
                    "epochs": tspec.epochs,
                },
            )

            if not use_synthetic and data_path_str:
                resolved_data = self._resolve_workspace_path(data_path_str)
                ds = load_standard_dataset(resolved_data, spec=spec)
                ds_source = str(resolved_data)
            else:
                ds = generate_synthetic_dataset_for_graph(
                    compiled, n_samples=synthetic_samples, seed=tspec.seed
                )
                ds_source = f"synthetic:{synthetic_samples}"

            # Stage: training with per-epoch SSE progress
            self._update_job(job_id, stage="training", progress=0.10)

            def _on_epoch(row: dict[str, Any], best_val: float, best_epoch: int) -> None:
                ep = int(row["epoch"])
                frac = 0.10 + 0.72 * (ep / max(1, tspec.epochs))
                with self._lock:
                    job = self._jobs[job_id]
                    job["current_epoch"] = ep
                    job["train_loss"] = row["train_loss"]
                    job["val_loss"] = row["val_loss"]
                    job["best_val_loss"] = round(float(best_val), 6)
                    job["best_epoch"] = best_epoch
                    job["progress"] = round(min(0.84, frac), 4)
                    job["history"].append(row)
                self.sse.publish(
                    "train_progress",
                    {
                        "job_id": job_id,
                        "status": "running",
                        "stage": "training",
                        "epoch": ep,
                        "epochs": tspec.epochs,
                        "progress": round(min(0.84, frac), 4),
                        "train_loss": row["train_loss"],
                        "val_loss": row["val_loss"],
                        "best_val_loss": round(float(best_val), 6),
                        "best_epoch": best_epoch,
                    },
                )

            is_v3_topo = isinstance((spec.metadata or {}).get("v3_topology"), dict)
            if is_v3_topo:
                def _on_v3_progress(evt: dict[str, Any]) -> None:
                    if evt.get("event") == "epoch":
                        ep_r = {
                            "epoch": int(evt["epoch"]),
                            "train_loss": float(evt["train_loss"]),
                            "val_loss": float(evt["val_loss"]),
                        }
                        _on_epoch(ep_r, float(evt["val_loss"]), int(evt["epoch"]))

                model, fitted_spec, metrics = train_hierarchical_v3(
                    spec,
                    ds,
                    tspec,
                    verbose=False,
                    progress_callback=_on_v3_progress,
                )
                history = list(metrics.get("history") or [])
            else:
                try:
                    model, fitted_spec, metrics, history = _train_from_dataset_streaming(
                        spec, ds, tspec, on_epoch=_on_epoch
                    )
                except Exception:
                    # Defensive fallback directly to canonical train_from_dataset
                    model, fitted_spec, metrics = train_from_dataset(spec, ds, tspec, verbose=False)
                    history = list(metrics.get("history") or [])

            train_elapsed = round(time.perf_counter() - t0, 3)
            metrics["train_elapsed_s"] = train_elapsed

            # Stage: export genuine v2 ONNX artifact
            self._update_job(job_id, stage="exporting_onnx", progress=0.86, param_count=fitted_spec.param_count)
            self.sse.publish(
                "train_progress",
                {
                    "job_id": job_id,
                    "status": "running",
                    "stage": "exporting_onnx",
                    "epoch": tspec.epochs,
                    "epochs": tspec.epochs,
                    "progress": 0.86,
                },
            )

            ds_meta = {
                "source_file": ds_source,
                "n_samples": ds.n_samples,
                "x_shape": list(ds.X.shape),
                "meta": _to_jsonable(ds.meta),
            }
            saved = save_artifact(
                model,
                out_dir,
                metrics=_to_jsonable(metrics),
                dataset=ds_meta,
                sample_x=ds.X[:64],
                verify_onnx=True,
            )
            _atomic_write_bytes(
                out_dir / "graph.json",
                (json.dumps(_to_jsonable(graph_dict), indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
            )

            # Stage: benchmark exported ONNX & warm GraphPipelineRunner cache
            self._update_job(job_id, stage="benchmarking", progress=0.93)
            self.sse.publish(
                "train_progress",
                {
                    "job_id": job_id,
                    "status": "running",
                    "stage": "benchmarking",
                    "epoch": tspec.epochs,
                    "epochs": tspec.epochs,
                    "progress": 0.93,
                },
            )

            benchmark = self._benchmark_artifact(out_dir, cpu_threads=2)
            graph_sha = _sha256_json(graph_dict)
            try:
                pipeline_runner = GraphPipelineRunner(graph_dict, out_dir, cpu_threads=2)
                cache_key = (str(out_dir.resolve()), graph_sha)
                with self._lock:
                    self._runners[cache_key] = _CachedRunnerEntry(pipeline_runner, out_dir, mode="trained")
            except Exception:
                pass

            total_elapsed = round(time.perf_counter() - t0, 3)
            with self._lock:
                self._latest_completed_job_by_sha[graph_sha] = job_id
                job = self._jobs[job_id]
                job.update(
                    {
                        "status": "completed",
                        "stage": "done",
                        "progress": 1.0,
                        "finished_at": time.time(),
                        "elapsed_s": total_elapsed,
                        "param_count": fitted_spec.param_count,
                        "metrics": _to_jsonable(metrics),
                        "benchmark": _to_jsonable(benchmark),
                        "saved": _to_jsonable(saved),
                        "history": _to_jsonable(history),
                    }
                )
                done_snapshot = self._public_job(job)

            self.sse.publish(
                "train_complete",
                {
                    "job_id": job_id,
                    "status": "completed",
                    "stage": "done",
                    "progress": 1.0,
                    "artifact_dir": str(out_dir),
                    "onnx_path": str(out_dir / "model.onnx"),
                    "param_count": fitted_spec.param_count,
                    "metrics": _to_jsonable(metrics),
                    "benchmark": _to_jsonable(benchmark),
                    "saved": _to_jsonable(saved),
                    "history": _to_jsonable(history),
                    "elapsed_s": total_elapsed,
                    "job": done_snapshot,
                },
            )
        except Exception as exc:
            err_msg = str(exc)
            tb_str = traceback.format_exc()
            self._update_job(
                job_id,
                status="failed",
                stage="failed",
                finished_at=time.time(),
                elapsed_s=round(time.perf_counter() - t0, 3),
                error=err_msg,
                traceback=tb_str,
            )
            self.sse.publish(
                "train_failed",
                {
                    "job_id": job_id,
                    "status": "failed",
                    "stage": "failed",
                    "error": err_msg,
                    "timestamp": time.time(),
                },
            )

    # -- Live Probe ---------------------------------------------------------

    def _get_or_create_skeleton_dir(self, graph_sha: str, compiled: CompiledGraph) -> Path:
        with self._lock:
            existing = self._skeleton_dirs.get(graph_sha)
            if existing is not None and (existing / "model.onnx").is_file():
                return existing

        skel_dir = self._temp_root / f"skel_{graph_sha[:16]}"
        skel_dir.mkdir(parents=True, exist_ok=True)
        export_blueprint(compiled.spec, skel_dir, export_skeleton_onnx=True, seed=0)
        skel_onnx = skel_dir / "skeleton.onnx"
        model_onnx = skel_dir / "model.onnx"
        if skel_onnx.is_file() and not model_onnx.is_file():
            shutil.copy2(skel_onnx, model_onnx)

        with self._lock:
            self._skeleton_dirs[graph_sha] = skel_dir
        return skel_dir

    def _resolve_probe_runner(
        self,
        graph_dict: dict[str, Any],
        *,
        artifact_dir: str | None = None,
        job_id: str | None = None,
    ) -> tuple[_CachedRunnerEntry, str | None]:
        graph_sha = _sha256_json(graph_dict)
        resolved_dir: Path | None = None
        mode = "skeleton"
        resolved_job_id: str | None = job_id

        if artifact_dir:
            cand = self._resolve_workspace_path(artifact_dir)
            if (cand / "model.onnx").is_file() or (cand / "skeleton.onnx").is_file():
                resolved_dir = cand
                mode = "trained" if (cand / "model.onnx").is_file() else "skeleton"
            else:
                raise FileNotFoundError(f"Artifact directory does not contain model.onnx: {cand}")
        elif job_id:
            with self._lock:
                job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"Unknown job_id: {job_id}")
            if job.get("status") != "completed":
                raise ValueError(f"Job {job_id} is not completed yet (status={job.get('status')})")
            cand = Path(str(job["artifact_dir"]))
            if not (cand / "model.onnx").is_file():
                raise FileNotFoundError(f"Trained ONNX missing for job {job_id}: {cand}")
            resolved_dir = cand
            mode = "trained"
        else:
            # Automatically pick latest trained artifact for this exact graph if available
            with self._lock:
                latest_jid = self._latest_completed_job_by_sha.get(graph_sha)
                latest_job = self._jobs.get(latest_jid) if latest_jid else None
            if latest_job is not None:
                cand = Path(str(latest_job["artifact_dir"]))
                if (cand / "model.onnx").is_file():
                    resolved_dir = cand
                    mode = "trained"
                    resolved_job_id = latest_jid

        if resolved_dir is None:
            compiled = compile_graph(graph_dict)
            resolved_dir = self._get_or_create_skeleton_dir(graph_sha, compiled)
            mode = "skeleton"

        cache_key = (str(resolved_dir.resolve()), graph_sha)
        with self._lock:
            entry = self._runners.get(cache_key)
        if entry is None:
            runner = GraphPipelineRunner(graph_dict, resolved_dir, cpu_threads=2)
            entry = _CachedRunnerEntry(runner, resolved_dir, mode=mode)
            with self._lock:
                self._runners[cache_key] = entry
        return entry, resolved_job_id

    def probe_graph(self, payload: dict[str, Any]) -> dict[str, Any]:
        job_id = payload.get("job_id")
        artifact_dir = payload.get("artifact_dir")
        graph_dict = payload.get("graph")

        if graph_dict is None and job_id:
            with self._lock:
                job = self._jobs.get(str(job_id))
            if job is not None and isinstance(job.get("graph"), dict):
                graph_dict = copy.deepcopy(job["graph"])

        if graph_dict is None:
            graph_dict = self.read_active_graph()["graph"]
        if not isinstance(graph_dict, dict):
            raise ValueError("graph must be a JSON object")

        entry, resolved_job_id = self._resolve_probe_runner(
            graph_dict,
            artifact_dir=str(artifact_dir) if artifact_dir else None,
            job_id=str(job_id) if job_id else None,
        )

        inputs = payload.get("inputs")
        legal_mask = payload.get("legal_mask")
        temperature = payload.get("temperature")
        if temperature is not None:
            temperature = float(temperature)
        do_reset = bool(payload.get("reset", False))
        do_step = bool(payload.get("step", True))

        with entry.lock:
            if do_reset:
                entry.runner.reset()
                entry.step_count = 0

            step_out: dict[str, Any] = {}
            elapsed_ms = 0.0
            if do_step:
                t0 = time.perf_counter()
                raw_out = entry.runner.step(
                    inputs=inputs,
                    legal_mask=legal_mask,
                    temperature=temperature,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
                entry.step_count += 1
                step_out = _to_jsonable(raw_out) if isinstance(raw_out, dict) else {"value": _to_jsonable(raw_out)}

            step_count = entry.step_count

        resp: dict[str, Any] = {
            "ok": True,
            "mode": entry.mode,
            "artifact_dir": str(entry.artifact_dir),
            "job_id": resolved_job_id,
            "reset": do_reset,
            "step_count": step_count,
            "latency_ms": step_out.get("infer_ms", step_out.get("latency_ms", elapsed_ms)),
            "result": step_out,
        }
        # Lift non-conflicting step_out keys for ergonomic GUI / client consumption
        for k, v in step_out.items():
            if k not in resp:
                resp[k] = v
        return resp

    # -- Health snapshot ----------------------------------------------------

    def health_snapshot(self) -> dict[str, Any]:
        with self._lock:
            active_jobs = sum(
                1 for j in self._jobs.values() if j.get("status") in {"queued", "running"}
            )
            total_jobs = len(self._jobs)
            sha = self.last_known_sha256
        return {
            "ok": True,
            "service": "expert-shell-studio",
            "version": STUDIO_VERSION,
            "graph_path": str(self.graph_path),
            "workspace_dir": str(self.workspace_dir),
            "static_dir": str(self.static_dir),
            "sha256": sha,
            "watcher_alive": self.watcher_alive,
            "sse_clients": self.sse.client_count(),
            "active_jobs": active_jobs,
            "total_jobs": total_jobs,
            "timestamp": time.time(),
        }


# ---------------------------------------------------------------------------
# HTTP Server & Request Handler
# ---------------------------------------------------------------------------


class StudioHTTPServer(ThreadingHTTPServer):
    """Multi-threaded stdlib HTTP server carrying a shared ``StudioState``."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        state: StudioState,
    ) -> None:
        self.studio_state = state
        super().__init__(server_address, handler_cls)

    def server_close(self) -> None:
        try:
            self.studio_state.stop()
        finally:
            super().server_close()


class StudioRequestHandler(BaseHTTPRequestHandler):
    """HTTP + SSE request handler for ``expert-shell`` v2 Studio."""

    protocol_version = "HTTP/1.1"

    @property
    def state(self) -> StudioState:
        return self.server.studio_state  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if not self.state.quiet:
            super().log_message(format, *args)

    # -- Low-level HTTP helpers ---------------------------------------------

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Requested-With")

    def _send_json(self, status: int, payload: Any) -> None:
        body = _json_bytes(payload)
        self.send_response(int(status))
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str, **extra: Any) -> None:
        payload: dict[str, Any] = {"ok": False, "error": str(message)}
        if extra:
            payload.update(extra)
        self._send_json(status, payload)

    def _read_json_body(self, *, allow_empty: bool = False) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None or raw_len.strip() == "":
            if allow_empty:
                return {}
            raise ValueError("Missing request body")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > MAX_REQUEST_BODY_BYTES:
            raise ValueError(f"Request body too large (max {MAX_REQUEST_BODY_BYTES} bytes)")
        if length == 0:
            return {} if allow_empty else {}
        raw = self.rfile.read(length)
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    # -- Static file serving with strict path traversal protection ----------

    def _serve_static(self, raw_path: str) -> None:
        static_root = self.state.static_dir.resolve()
        rel = unquote(raw_path).lstrip("/")
        if not rel:
            rel = "index.html"

        # Block null bytes, backslashes, or parent traversals explicitly
        if "\x00" in rel or "\\" in rel:
            self._send_error_json(HTTPStatus.FORBIDDEN, "Forbidden path")
            return
        parts = [p for p in rel.split("/") if p]
        if any(p in {".", ".."} for p in parts):
            self._send_error_json(HTTPStatus.FORBIDDEN, "Path traversal blocked")
            return

        candidate = (static_root / Path(*parts)).resolve()
        try:
            candidate.relative_to(static_root)
        except ValueError:
            self._send_error_json(HTTPStatus.FORBIDDEN, "Path traversal blocked")
            return

        if candidate.is_dir():
            candidate = (candidate / "index.html").resolve()
            try:
                candidate.relative_to(static_root)
            except ValueError:
                self._send_error_json(HTTPStatus.FORBIDDEN, "Path traversal blocked")
                return

        if not candidate.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Static asset not found: /{rel}")
            return

        data = candidate.read_bytes()
        ctype = _MIME_OVERRIDES.get(candidate.suffix.lower())
        if ctype is None:
            guessed, _ = mimetypes.guess_type(str(candidate))
            ctype = guessed or "application/octet-stream"

        self.send_response(HTTPStatus.OK)
        self._send_cors_headers()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    # -- SSE stream handler -------------------------------------------------

    def _handle_sse(self) -> None:
        q = self.state.sse.subscribe()
        try:
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-transform")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            hello = json.dumps(
                _to_jsonable(
                    {
                        "ok": True,
                        "graph_path": str(self.state.graph_path),
                        "sha256": self.state.last_known_sha256,
                        "timestamp": time.time(),
                    }
                ),
                ensure_ascii=False,
            )
            self.wfile.write(f"event: connected\ndata: {hello}\n\n".encode("utf-8"))
            self.wfile.flush()

            while not self.state._stop_event.is_set():
                try:
                    item = q.get(timeout=SSE_KEEPALIVE_SECONDS)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    continue
                if item is None:
                    break
                ev_name, ev_json = item
                frame = f"event: {ev_name}\ndata: {ev_json}\n\n".encode("utf-8")
                self.wfile.write(frame)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            self.state.sse.unsubscribe(q)
            self.close_connection = True

    # -- HTTP verb dispatchers ----------------------------------------------

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            if path == "/api/events":
                self._handle_sse()
                return
            if path == "/api/health":
                self._send_json(HTTPStatus.OK, self.state.health_snapshot())
                return
            if path == "/api/catalog":
                cat = _to_jsonable(get_node_catalog())
                resp = {
                    "ok": True,
                    "categories": cat.get("categories", []) if isinstance(cat, dict) else [],
                    "nodes": cat.get("nodes", []) if isinstance(cat, dict) else [],
                    "catalog": cat,
                }
                self._send_json(HTTPStatus.OK, resp)
                return
            if path == "/api/templates":
                self._send_json(HTTPStatus.OK, self.state.list_templates())
                return
            if path == "/api/graph":
                self._send_json(HTTPStatus.OK, self.state.read_active_graph())
                return
            if path == "/api/jobs":
                self._send_json(HTTPStatus.OK, self.state.list_jobs())
                return
            if path.startswith("/api/jobs/"):
                job_id = unquote(path[len("/api/jobs/") :]).strip("/")
                if not job_id or "/" in job_id:
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Invalid job id: {job_id!r}")
                    return
                job = self.state.get_job(job_id)
                if job is None:
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Job not found: {job_id}")
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "job": job})
                return
            if path.startswith("/api/"):
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown API endpoint: GET {path}")
                return

            self._serve_static(path)
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_PUT(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/graph":
                body = self._read_json_body(allow_empty=False)
                graph_dict = body["graph"] if "graph" in body and isinstance(body["graph"], dict) else body
                result = self.state.save_active_graph(graph_dict)
                self._send_json(HTTPStatus.OK, result)
                return
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown API endpoint: PUT {path}")
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/graph/validate":
                body = self._read_json_body(allow_empty=True)
                if not body:
                    graph_dict = self.state.read_active_graph()["graph"]
                elif "graph" in body and isinstance(body["graph"], dict):
                    graph_dict = body["graph"]
                else:
                    graph_dict = body
                inspected = self.state.inspect_graph(graph_dict)
                val = inspected["validation"]
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "valid": bool(val.get("valid", False)),
                        "validation": val,
                        "errors": val.get("errors", []),
                        "warnings": val.get("warnings", []),
                        "topo_order": val.get("topo_order", []),
                        "port_shapes": val.get("port_shapes", {}),
                        "summary": inspected["summary"],
                        "compiled": inspected["compiled"],
                        "compile_error": inspected["compile_error"],
                    },
                )
                return

            if path == "/api/graph/from-spec":
                body = self._read_json_body(allow_empty=False)
                spec_dict: dict[str, Any]
                if "spec" in body and isinstance(body["spec"], dict):
                    spec_dict = body["spec"]
                elif "path" in body and body["path"]:
                    sp = self.state._resolve_workspace_path(str(body["path"]))
                    spec_dict = json.loads(sp.read_text(encoding="utf-8"))
                else:
                    spec_dict = {k: v for k, v in body.items() if k not in {"save"}}

                name = str(body.get("name") or spec_dict.get("name") or "imported_spec")
                gs = spec_to_graph(spec_dict, name=name)
                graph_dict = gs.to_dict() if hasattr(gs, "to_dict") else dict(gs)

                saved_flag = bool(body.get("save", False))
                if saved_flag:
                    saved_res = self.state.save_active_graph(graph_dict)
                    self._send_json(HTTPStatus.OK, saved_res)
                    return

                inspected = self.state.inspect_graph(graph_dict)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "saved": False,
                        "graph": graph_dict,
                        "validation": inspected["validation"],
                        "compiled": inspected["compiled"],
                        "compile_error": inspected["compile_error"],
                        "summary": inspected["summary"],
                    },
                )
                return

            if path == "/api/graph/export-blueprint":
                body = self._read_json_body(allow_empty=True)
                res = self.state.export_graph_blueprint(body)
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/train":
                body = self._read_json_body(allow_empty=True)
                res = self.state.start_training_job(body)
                self._send_json(HTTPStatus.ACCEPTED, res)
                return

            if path == "/api/probe":
                body = self._read_json_body(allow_empty=True)
                res = self.state.probe_graph(body)
                self._send_json(HTTPStatus.OK, res)
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown API endpoint: POST {path}")
        except (ValueError, KeyError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except FileNotFoundError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------


def create_studio_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    graph_path: str | Path | None = None,
    workspace_dir: str | Path | None = None,
    *,
    static_dir: str | Path | None = None,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    quiet: bool = False,
) -> tuple[StudioHTTPServer, StudioState]:
    """Create and start the Studio HTTP+SSE server and background graph watcher."""
    state = StudioState(
        workspace_dir=workspace_dir,
        graph_path=graph_path,
        static_dir=static_dir,
        poll_interval=poll_interval,
        quiet=quiet,
    )
    state.start()
    try:
        server = StudioHTTPServer((host, int(port)), StudioRequestHandler, state=state)
    except Exception:
        state.stop()
        raise
    return server, state


def run_studio_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    graph_path: str | Path | None = None,
    workspace_dir: str | Path | None = None,
    *,
    open_browser: bool = False,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    quiet: bool = False,
) -> int:
    """Run the Studio HTTP+SSE server until interrupted."""
    server, state = create_studio_server(
        host=host,
        port=port,
        graph_path=graph_path,
        workspace_dir=workspace_dir,
        poll_interval=poll_interval,
        quiet=quiet,
    )
    bound_host, bound_port = server.server_address[:2]
    display_host = "127.0.0.1" if bound_host in {"0.0.0.0", ""} else bound_host
    url = f"http://{display_host}:{bound_port}"
    print(f"expert-shell Studio v{STUDIO_VERSION} listening on {url}")
    print(f"  graph:     {state.graph_path}")
    print(f"  workspace: {state.workspace_dir}")
    print("  Press Ctrl+C to stop.")

    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
