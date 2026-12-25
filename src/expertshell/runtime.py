"""Zero-PyTorch CPU ONNX Decision Runtime (`DecisionRunner`).

Depends ONLY on ``numpy``, ``onnxruntime``, and Python stdlib so it can be
dropped directly into real-time games, robotics controllers, desktop agents,
or real-time game AI loops (2048, 2D Tank Battle, rhythm games, etc.).
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Sequence

import numpy as np
try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore[assignment]

from .spec import HeadSpec, ModelSpec


def select_categorical_action(
    probs: Sequence[float] | np.ndarray,
    *,
    legal_mask: Sequence[float | bool] | np.ndarray | None = None,
    temperature: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[int, np.ndarray]:
    """Select an action index from categorical probabilities with optional legal-action masking."""
    p = np.asarray(probs, dtype=np.float64).reshape(-1).copy()
    if legal_mask is not None:
        m = np.asarray(legal_mask, dtype=np.float64).reshape(-1)
        if m.shape[0] != p.shape[0]:
            raise ValueError(f"legal_mask len {m.shape[0]} != action count {p.shape[0]}")
        m_bin = (m > 0.5).astype(np.float64)
        if float(m_bin.sum()) <= 0.0:
            raise ValueError("legal_mask has no legal actions (all zeros)")
        p = p * m_bin
        total = float(p.sum())
        if total <= 1e-12:
            p = m_bin / float(m_bin.sum())
        else:
            p = p / total
    else:
        total = float(p.sum())
        if total > 1e-12:
            p = p / total

    if temperature <= 1e-6:
        return int(np.argmax(p)), p.astype(np.float32)

    # Temperature sampling over non-zero legal probabilities
    log_p = np.where(p > 1e-12, np.log(np.maximum(p, 1e-12)) / float(temperature), -1e9)
    log_p -= np.max(log_p)
    exp_p = np.where(p > 1e-12, np.exp(log_p), 0.0)
    exp_p /= max(1e-12, float(exp_p.sum()))
    gen = rng if rng is not None else np.random.default_rng()
    idx = int(gen.choice(len(exp_p), p=exp_p))
    return idx, exp_p.astype(np.float32)


def pack_vision_decision_input(
    vision_out: Mapping[str, Any] | None = None,
    *,
    state_scalars: Sequence[float] | np.ndarray | None = None,
    board: Sequence[float] | np.ndarray | None = None,
    text_emb: Sequence[float] | np.ndarray | None = None,
    extra_blocks: Mapping[str, Sequence[float] | np.ndarray | float] | None = None,
    spatial_pool_hw: tuple[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """Bridge ``Visual Convolutional Model`` / ``DesktopVisionRunner`` outputs into named input blocks.

    Makes connecting a visual perception sensor to a game-AI or desktop ``DecisionRunner`` a 1-liner.
    """
    blocks: dict[str, np.ndarray] = {}
    if vision_out is not None:
        if "visual_emb" in vision_out and vision_out["visual_emb"] is not None:
            blocks["visual_emb"] = np.asarray(vision_out["visual_emb"], dtype=np.float32).reshape(-1)
        if "image_emb" in vision_out and vision_out["image_emb"] is not None:
            blocks["image_emb"] = np.asarray(vision_out["image_emb"], dtype=np.float32).reshape(-1)
        if "spatial_embs" in vision_out and vision_out["spatial_embs"] is not None:
            sp = np.asarray(vision_out["spatial_embs"], dtype=np.float32)
            if sp.ndim == 4:
                sp = sp[0]
            if spatial_pool_hw is not None and sp.ndim == 3:
                c, h, w = sp.shape
                ph, pw = spatial_pool_hw
                bh, bw = max(1, h // ph), max(1, w // pw)
                pooled = sp[:, : ph * bh, : pw * bw].reshape(c, ph, bh, pw, bw).mean(axis=(2, 4))
                blocks["spatial_grid"] = pooled.reshape(-1).astype(np.float32)
            else:
                blocks["spatial_grid"] = sp.reshape(-1).astype(np.float32)
        if "salience" in vision_out:
            blocks["salience"] = np.asarray([float(vision_out["salience"])], dtype=np.float32)
        if "scene_conf" in vision_out:
            blocks["scene_conf"] = np.asarray([float(vision_out["scene_conf"])], dtype=np.float32)
        if "roi_box" in vision_out and vision_out["roi_box"] is not None:
            blocks["roi_box"] = np.asarray(vision_out["roi_box"], dtype=np.float32).reshape(-1)

    if text_emb is not None:
        blocks["text_emb"] = np.asarray(text_emb, dtype=np.float32).reshape(-1)
    if board is not None:
        blocks["board"] = np.asarray(board, dtype=np.float32).reshape(-1)
    if state_scalars is not None:
        blocks["scalars"] = np.asarray(state_scalars, dtype=np.float32).reshape(-1)
    if extra_blocks:
        for k, v in extra_blocks.items():
            blocks[str(k)] = np.asarray(v, dtype=np.float32).reshape(-1)
    return blocks


def decode_evidential_numpy(
    packed: np.ndarray,
    num_classes: int,
    *,
    vacuity_max: float = 0.65,
) -> dict[str, Any]:
    """Zero-PyTorch decoder for Density-Aware Evidential classification output ``[probs(K), vacuity, ev_sum]``."""
    arr = np.asarray(packed, dtype=np.float64).reshape(-1)
    k = int(num_classes)
    probs = np.clip(arr[:k], 1e-8, 1.0)
    probs = probs / float(np.sum(probs))
    vacuity = float(np.clip(arr[k], 0.0, 1.0)) if len(arr) > k else 0.0
    ev_sum = float(max(0.0, arr[k + 1])) if len(arr) > k + 1 else 0.0
    aleatoric = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
    abstain = bool(vacuity > float(vacuity_max))
    return {
        "probs": probs.astype(np.float32),
        "vacuity": round(vacuity, 5),
        "aleatoric": round(aleatoric, 5),
        "evidence_sum": round(ev_sum, 4),
        "abstain": abstain,
        "abstain_reason": "epistemic_ood" if abstain else None,
    }


def decode_mdn_numpy_runtime(
    packed: np.ndarray,
    *,
    num_components: int,
    is_student_t: bool = True,
    decode_mode: str = "mean",
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Zero-PyTorch decoder for Heavy-Tail Gaussian/Student-t MDN outputs."""
    arr = np.asarray(packed, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    m = int(num_components)
    pi = np.clip(arr[:, 0:m], 1e-8, 1.0)
    pi = pi / np.sum(pi, axis=-1, keepdims=True)
    mu = arr[:, m : 2 * m]
    sigma = np.maximum(arr[:, 2 * m : 3 * m], 1e-6)
    df = arr[:, 3 * m : 4 * m] if is_student_t and arr.shape[-1] >= 4 * m else None

    mean = np.sum(pi * mu, axis=-1)
    dom_idx = np.argmax(pi, axis=-1, keepdims=True)
    mode = np.take_along_axis(mu, dom_idx, axis=-1).squeeze(-1)
    comp_var = (sigma * sigma) * (df / np.maximum(df - 2.0, 0.2)) if df is not None else (sigma * sigma)
    aleatoric_var = np.sum(pi * comp_var, axis=-1)
    epistemic_var = np.sum(pi * ((mu - mean[:, None]) ** 2), axis=-1)
    total_std = np.sqrt(np.maximum(aleatoric_var + epistemic_var, 1e-12))

    if decode_mode == "sample":
        gen = rng if rng is not None else np.random.default_rng()
        vals = []
        for i in range(len(pi)):
            k = int(gen.choice(m, p=pi[i]))
            if df is not None:
                vals.append(float(mu[i, k] + sigma[i, k] * gen.standard_t(df[i, k])))
            else:
                vals.append(float(mu[i, k] + sigma[i, k] * gen.standard_normal()))
        point = np.asarray(vals, dtype=np.float64)
    elif decode_mode == "mode":
        point = mode
    else:
        point = mean

    return {
        "values": [round(float(x), 6) for x in point.tolist()],
        "mean": [round(float(x), 6) for x in mean.tolist()],
        "mode": [round(float(x), 6) for x in mode.tolist()],
        "total_std": [round(float(x), 6) for x in total_std.tolist()],
        "aleatoric_std": [round(float(x), 6) for x in np.sqrt(np.maximum(aleatoric_var, 1e-12)).tolist()],
        "epistemic_std": [round(float(x), 6) for x in np.sqrt(np.maximum(epistemic_var, 1e-12)).tolist()],
        "ci90_lo": [round(float(x), 6) for x in (mean - 1.645 * total_std).tolist()],
        "ci90_hi": [round(float(x), 6) for x in (mean + 1.645 * total_std).tolist()],
    }



class DecisionRunner:
    """Thread-safe zero-PyTorch CPU ONNX runner for any v1 or v2 ``expert-shell`` artifact.

    Supports:
      - Flat vector or declarative named ``input_blocks`` validation & assembly
      - Stateless single-frame, automatic ``frame_stack`` ring buffer, and stateful ``GRU`` hidden state
      - Single-head and multi-head outputs
      - Game AI ``act(...)`` helper with legal action masking & temperature sampling
    """

    def __init__(
        self,
        artifact_dir: str | Path,
        *,
        onnx_filename: str = "model.onnx",
        cpu_threads: int = 2,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        spec_path = self.artifact_dir / "spec.json"
        if not spec_path.is_file():
            raise FileNotFoundError(f"spec.json not found in {self.artifact_dir}")
        self.spec = ModelSpec.from_dict(json.loads(spec_path.read_text(encoding="utf-8")))

        onnx_path = self.artifact_dir / onnx_filename
        if not onnx_path.is_file():
            raise FileNotFoundError(f"{onnx_filename} not found in {self.artifact_dir}")

        # Resolve calibrated thresholds from spec.json or metrics.json
        self.thresholds: dict[str, float] = {}
        self.threshold: float = 0.5
        if isinstance(self.spec.threshold, dict):
            self.thresholds = {k: float(v) for k, v in self.spec.threshold.items()}
            if self.thresholds:
                self.threshold = next(iter(self.thresholds.values()))
        elif isinstance(self.spec.threshold, (int, float)):
            self.threshold = float(self.spec.threshold)
            self.thresholds[self.spec.head_names[0]] = self.threshold

        metrics_path = self.artifact_dir / "metrics.json"
        if metrics_path.is_file() and not self.thresholds:
            try:
                m = json.loads(metrics_path.read_text(encoding="utf-8"))
                if isinstance(m.get("thresholds"), dict):
                    self.thresholds = {k: float(v) for k, v in m["thresholds"].items()}
                for key in ("threshold", "selected_threshold", "t_star"):
                    if key in m and isinstance(m[key], (int, float)):
                        self.threshold = float(m[key])
                        self.thresholds.setdefault(self.spec.head_names[0], self.threshold)
                        break
            except Exception:
                pass

        if ort is None:
            raise ImportError("onnxruntime is required to run DecisionRunner")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(cpu_threads)
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._in_names = [i.name for i in self._session.get_inputs()]
        self._out_names = [o.name for o in self._session.get_outputs()]
        self._lock = threading.RLock()

        # Temporal runtime state (frame_stack ring buffer OR GRU hidden tensor)
        ts = self.spec.temporal_spec
        self._frame_buf: deque[np.ndarray] | None = (
            deque(maxlen=ts.stack_frames) if ts.mode == "frame_stack" else None
        )
        self._gru_h: np.ndarray | None = None
        self.reset()

    def reset(self) -> None:
        """Reset episode/session temporal state (frame stack buffer, GRU hidden, or CausalTCN cache)."""
        with self._lock:
            ts = self.spec.temporal_spec
            if self._frame_buf is not None:
                self._frame_buf.clear()
            if ts.mode == "gru":
                self._gru_h = np.zeros((ts.gru_layers, 1, ts.gru_hidden_dim), dtype=np.float32)
            elif ts.mode == "causal_tcn":
                self._gru_h = np.zeros((1, ts.tcn_channels, max(1, ts.tcn_total_history)), dtype=np.float32)

    def assemble_blocks(self, blocks: Mapping[str, Sequence[float] | np.ndarray | float]) -> np.ndarray:
        """Validate & concatenate named feature blocks in exact ``spec.input_blocks`` order."""
        parts: list[np.ndarray] = []
        for blk in self.spec.resolved_blocks:
            if blk.name not in blocks:
                raise KeyError(
                    f"Missing input block {blk.name!r} for model {self.spec.name or self.artifact_dir.name!r}. "
                    f"Required blocks: {[b.name for b in self.spec.resolved_blocks]}"
                )
            arr = np.asarray(blocks[blk.name], dtype=np.float32).reshape(-1)
            if arr.shape[0] != blk.dim:
                raise ValueError(
                    f"Input block {blk.name!r} got dim={arr.shape[0]}, expected dim={blk.dim}"
                )
            parts.append(arr)
        return np.concatenate(parts, axis=0)

    def _prepare_step_vector(self, vec: np.ndarray) -> np.ndarray:
        ts = self.spec.temporal_spec
        if ts.mode == "frame_stack":
            assert self._frame_buf is not None
            if vec.shape[0] == self.spec.input_dim:
                # Caller already passed pre-stacked vector
                return vec
            if vec.shape[0] != self.spec.frame_dim:
                raise ValueError(
                    f"Expected single frame dim={self.spec.frame_dim} or stacked dim={self.spec.input_dim}, got {vec.shape[0]}"
                )
            if len(self._frame_buf) == 0:
                # Cold episode start: seed ring buffer with first frame so no artificial zero-jump occurs
                for _ in range(ts.stack_frames):
                    self._frame_buf.append(vec.copy())
            else:
                self._frame_buf.append(vec.copy())
            return np.concatenate(list(self._frame_buf), axis=0)

        if vec.shape[0] != self.spec.input_dim:
            raise ValueError(
                f"Model {self.spec.name or self.artifact_dir.name!r} expects input_dim={self.spec.input_dim}, got {vec.shape[0]}"
            )
        return vec

    def _run_raw(self, arr_2d: np.ndarray) -> dict[str, np.ndarray]:
        feed: dict[str, np.ndarray] = {self._in_names[0]: arr_2d}
        if self.spec.is_stateful:
            ts = self.spec.temporal_spec
            if ts.mode == "causal_tcn":
                if self._gru_h is None or self._gru_h.shape[0] != arr_2d.shape[0]:
                    self._gru_h = np.zeros(
                        (arr_2d.shape[0], ts.tcn_channels, max(1, ts.tcn_total_history)), dtype=np.float32
                    )
            else:
                if self._gru_h is None or self._gru_h.shape[1] != arr_2d.shape[0]:
                    self._gru_h = np.zeros(
                        (ts.gru_layers, arr_2d.shape[0], ts.gru_hidden_dim), dtype=np.float32
                    )
            feed[self._in_names[1]] = self._gru_h

        raw_outs = self._session.run(self._out_names, feed)
        if self.spec.is_stateful:
            self._gru_h = raw_outs[-1]
            head_outs = raw_outs[:-1]
        else:
            head_outs = raw_outs

        hnames = self.spec.head_names
        return {name: np.asarray(val, dtype=np.float32) for name, val in zip(hnames, head_outs)}

    def predict_batch(self, X: np.ndarray) -> np.ndarray | dict[str, np.ndarray]:
        """Run stateless batch inference ``[B, input_dim]``."""
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[-1] != self.spec.input_dim:
            raise ValueError(f"Expected input_dim={self.spec.input_dim}, got {arr.shape[-1]}")
        with self._lock:
            out_map = self._run_raw(arr)
        if self.spec.is_multi_head:
            return out_map
        return out_map[self.spec.head_names[0]]

    def step(
        self,
        obs: Sequence[float] | np.ndarray | Mapping[str, Sequence[float] | np.ndarray | float],
    ) -> dict[str, np.ndarray]:
        """Advance one real-time tick (handles named blocks, frame stacking, and GRU state)."""
        with self._lock:
            vec = (
                self.assemble_blocks(obs)
                if isinstance(obs, Mapping)
                else np.asarray(obs, dtype=np.float32).reshape(-1)
            )
            step_vec = self._prepare_step_vector(vec)
            out_map = self._run_raw(step_vec[None, :])
            return {k: v[0] for k, v in out_map.items()}

    def predict(self, features: Sequence[float] | np.ndarray) -> list[float]:
        """Drop-in flat float list API for v1/v2 ``predict`` consumers."""
        out_map = self.step(features)
        only = out_map[self.spec.head_names[0]]
        return [float(x) for x in only.reshape(-1).tolist()]

    def predict_binary(self, features: Sequence[float] | np.ndarray) -> tuple[bool, float]:
        """Drop-in binary gate API for v1/v2 ``predict_binary`` consumers."""
        vals = self.predict(features)
        prob = vals[0] if vals else 0.0
        return (prob >= self.threshold), prob

    def act(
        self,
        obs: Sequence[float] | np.ndarray | Mapping[str, Sequence[float] | np.ndarray | float],
        *,
        legal_mask: Sequence[float | bool] | np.ndarray | Mapping[str, Any] | None = None,
        temperature: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        """High-level real-time Game AI / Decision step returning structured decoded actions & latency."""
        t0 = time.perf_counter()
        raw = self.step(obs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        heads = self.spec.resolved_heads
        v3_prob_meta = ((self.spec.metadata or {}).get("v3_topology") or {}).get("probabilistic_heads") or {}
        decoded: dict[str, Any] = {}
        for name, hspec in heads.items():
            val = raw[name]
            pm = v3_prob_meta.get(name) or {}
            if hspec.kind == "binary":
                p = float(val.reshape(-1)[0])
                thr = self.thresholds.get(name, self.threshold)
                decoded[name] = {"active": bool(p >= thr), "prob": p, "threshold": thr}
            elif hspec.kind == "multi_binary":
                probs = val.reshape(-1)
                thr = hspec.threshold if hspec.threshold is not None else 0.5
                thr_arr = (
                    np.full_like(probs, float(thr))
                    if isinstance(thr, (int, float))
                    else np.asarray(thr, dtype=np.float32)
                )
                active = (probs >= thr_arr).tolist()
                decoded[name] = {
                    "active": active,
                    "probs": probs.tolist(),
                    "names": hspec.output_names or hspec.class_names,
                }
            elif hspec.kind == "categorical":
                lm = legal_mask.get(name) if isinstance(legal_mask, Mapping) else legal_mask
                if pm.get("uncertainty_mode") == "evidential" and val.reshape(-1).shape[0] >= hspec.dim + 2:
                    ev = decode_evidential_numpy(
                        val,
                        hspec.dim,
                        vacuity_max=float(pm.get("abstain_vacuity_max", 0.65)),
                    )
                    act_id, masked_probs = select_categorical_action(
                        ev["probs"], legal_mask=lm, temperature=temperature, rng=rng
                    )
                    label = (
                        hspec.class_names[act_id]
                        if (hspec.class_names and 0 <= act_id < len(hspec.class_names))
                        else str(act_id)
                    )
                    decoded[name] = {
                        "action": act_id,
                        "label": label,
                        "probs": masked_probs.tolist(),
                        "vacuity": ev["vacuity"],
                        "aleatoric": ev["aleatoric"],
                        "evidence_sum": ev["evidence_sum"],
                        "abstain": ev["abstain"],
                        "abstain_reason": ev["abstain_reason"],
                    }
                else:
                    act_id, masked_probs = select_categorical_action(
                        val, legal_mask=lm, temperature=temperature, rng=rng
                    )
                    label = (
                        hspec.class_names[act_id]
                        if (hspec.class_names and 0 <= act_id < len(hspec.class_names))
                        else str(act_id)
                    )
                    decoded[name] = {
                        "action": act_id,
                        "label": label,
                        "probs": masked_probs.tolist(),
                    }
            elif hspec.kind in {"continuous", "regression"}:
                dist = str(pm.get("distribution", "point"))
                if dist.startswith("mdn_"):
                    mdn_dec = decode_mdn_numpy_runtime(
                        val,
                        num_components=int(pm.get("mdn_components", 4)),
                        is_student_t=(dist == "mdn_student_t"),
                        decode_mode=str(pm.get("mdn_decode", "mean")),
                        rng=rng,
                    )
                    mdn_dec["names"] = hspec.output_names
                    mdn_dec["distribution"] = dist
                    decoded[name] = mdn_dec
                else:
                    decoded[name] = {
                        "values": val.reshape(-1).tolist(),
                        "names": hspec.output_names,
                    }
            elif hspec.kind == "trajectory":
                decoded[name] = {
                    "trajectory": val,
                    "shape": list(val.shape),
                }

        return {
            "heads": decoded,
            "raw": raw,
            "infer_ms": round(elapsed_ms, 4),
        }
