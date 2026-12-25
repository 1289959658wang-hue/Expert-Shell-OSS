"""Standardized training dataset contract (.npz / .jsonl), validation, and preprocess fitting.

Every decision model trained through ``expert-shell`` v2 consumes the exact same
``StandardDataset`` structure, eliminating per-model ad-hoc JSONL loaders and
ensuring zero train/val/gold group leakage.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np

from .spec import ModelSpec


@dataclass
class StandardDataset:
    """In-memory representation of a standardized decision dataset."""

    X: np.ndarray
    y: np.ndarray | dict[str, np.ndarray]
    split: np.ndarray | None = None
    group_id: np.ndarray | None = None
    sample_weight: np.ndarray | None = None
    action_mask: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    def subset(self, mask_or_indices: np.ndarray) -> "StandardDataset":
        y_sub: np.ndarray | dict[str, np.ndarray]
        if isinstance(self.y, dict):
            y_sub = {k: v[mask_or_indices] for k, v in self.y.items()}
        else:
            y_sub = self.y[mask_or_indices]
        return StandardDataset(
            X=self.X[mask_or_indices],
            y=y_sub,
            split=self.split[mask_or_indices] if self.split is not None else None,
            group_id=self.group_id[mask_or_indices] if self.group_id is not None else None,
            sample_weight=self.sample_weight[mask_or_indices] if self.sample_weight is not None else None,
            action_mask=self.action_mask[mask_or_indices] if self.action_mask is not None else None,
            meta=dict(self.meta),
        )

    def get_split(self, name: str) -> "StandardDataset":
        if self.split is None:
            raise ValueError("Dataset does not contain split labels")
        mask = np.asarray(self.split == name)
        return self.subset(mask)


def save_standard_dataset(
    path: str | Path,
    dataset: StandardDataset,
    *,
    compressed: bool = True,
) -> Path:
    """Save a ``StandardDataset`` to ``.npz`` (recommended) or ``.jsonl``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()

    if suffix == ".npz":
        payload: dict[str, Any] = {"X": np.asarray(dataset.X, dtype=np.float32)}
        if isinstance(dataset.y, dict):
            head_names = list(dataset.y.keys())
            payload["__multi_head_names__"] = np.asarray(head_names, dtype=object)
            for k, arr in dataset.y.items():
                payload[f"y_{k}"] = np.asarray(arr)
        else:
            payload["y"] = np.asarray(dataset.y)
        if dataset.split is not None:
            payload["split"] = np.asarray(dataset.split, dtype=str)
        if dataset.group_id is not None:
            payload["group_id"] = np.asarray(dataset.group_id, dtype=str)
        if dataset.sample_weight is not None:
            payload["sample_weight"] = np.asarray(dataset.sample_weight, dtype=np.float32)
        if dataset.action_mask is not None:
            payload["action_mask"] = np.asarray(dataset.action_mask, dtype=np.float32)
        if dataset.meta:
            payload["meta_json"] = np.asarray(json.dumps(dataset.meta, ensure_ascii=False))

        # Avoid pickle requirement for object arrays: use unicode strings for head names
        if "__multi_head_names__" in payload:
            payload["__multi_head_names__"] = np.asarray(list(dataset.y.keys()), dtype=str)  # type: ignore[union-attr]

        if compressed:
            np.savez_compressed(out, **payload)
        else:
            np.savez(out, **payload)
        return out

    if suffix == ".jsonl":
        with out.open("w", encoding="utf-8", newline="\n") as f:
            for i in range(dataset.n_samples):
                row: dict[str, Any] = {"x": dataset.X[i].tolist()}
                if isinstance(dataset.y, dict):
                    row["targets"] = {k: v[i].tolist() for k, v in dataset.y.items()}
                else:
                    val = dataset.y[i]
                    row["y"] = val.tolist() if isinstance(val, np.ndarray) else val.item()
                if dataset.split is not None:
                    row["split"] = str(dataset.split[i])
                if dataset.group_id is not None:
                    row["group_id"] = str(dataset.group_id[i])
                if dataset.sample_weight is not None:
                    row["sample_weight"] = float(dataset.sample_weight[i])
                if dataset.action_mask is not None:
                    row["action_mask"] = dataset.action_mask[i].tolist()
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return out

    raise ValueError(f"Unsupported standard dataset extension: {suffix!r} (expected .npz or .jsonl)")


def _assemble_x_from_blocks(raw_map: Any, spec: ModelSpec) -> np.ndarray:
    blocks = spec.resolved_blocks
    parts = []
    for blk in blocks:
        key = f"X_{blk.name}"
        if key not in raw_map:
            raise KeyError(f"Missing block key {key!r} (required by spec.input_blocks)")
        arr = np.asarray(raw_map[key], dtype=np.float32)
        if arr.shape[-1] != blk.dim:
            raise ValueError(f"Block {key!r} has last dim {arr.shape[-1]}, expected {blk.dim}")
        parts.append(arr)
    return np.concatenate(parts, axis=-1)


def load_standard_dataset(path: str | Path, spec: ModelSpec | None = None) -> StandardDataset:
    """Load a standardized ``.npz`` or ``.jsonl`` dataset."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {p}")
    suffix = p.suffix.lower()

    if suffix == ".npz":
        with np.load(p, allow_pickle=False) as raw:
            files = set(raw.files)
            if "X" in files:
                X = np.asarray(raw["X"], dtype=np.float32)
            elif spec is not None and spec.input_blocks:
                X = _assemble_x_from_blocks(raw, spec)
            else:
                raise KeyError(f"{p} missing 'X' array")

            y: np.ndarray | dict[str, np.ndarray]
            if "__multi_head_names__" in files:
                hnames = [str(n) for n in raw["__multi_head_names__"].tolist()]
                y = {name: np.asarray(raw[f"y_{name}"]) for name in hnames}
            elif spec is not None and spec.is_multi_head:
                y = {name: np.asarray(raw[f"y_{name}"]) for name in spec.head_names}
            elif "y" in files:
                y = np.asarray(raw["y"])
            else:
                y_keys = sorted(k for k in files if k.startswith("y_"))
                if not y_keys:
                    raise KeyError(f"{p} missing 'y' or 'y_<head>' target arrays")
                if len(y_keys) == 1 and (spec is None or not spec.is_multi_head):
                    y = np.asarray(raw[y_keys[0]])
                else:
                    y = {k[2:]: np.asarray(raw[k]) for k in y_keys}

            split = np.asarray(raw["split"], dtype=str) if "split" in files else None
            group_id = np.asarray(raw["group_id"], dtype=str) if "group_id" in files else None
            sample_weight = (
                np.asarray(raw["sample_weight"], dtype=np.float32)
                if "sample_weight" in files
                else None
            )
            action_mask = (
                np.asarray(raw["action_mask"], dtype=np.float32)
                if "action_mask" in files
                else None
            )
            meta: dict[str, Any] = {}
            if "meta_json" in files:
                meta = json.loads(str(raw["meta_json"].item()))
            return StandardDataset(
                X=X,
                y=y,
                split=split,
                group_id=group_id,
                sample_weight=sample_weight,
                action_mask=action_mask,
                meta=meta,
            )

    if suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not rows:
            raise ValueError(f"Empty JSONL dataset: {p}")

        xs: list[Any] = []
        for r in rows:
            if "x" in r:
                xs.append(r["x"])
            elif spec is not None and spec.input_blocks:
                parts = []
                for blk in spec.resolved_blocks:
                    val = r[blk.name]
                    if isinstance(val, (int, float)):
                        parts.append([float(val)])
                    else:
                        parts.append([float(v) for v in val])
                xs.append([v for part in parts for v in part])
            else:
                raise KeyError("JSONL row missing 'x' field (or pass spec with input_blocks)")
        X = np.asarray(xs, dtype=np.float32)

        y_out: np.ndarray | dict[str, np.ndarray]
        if "targets" in rows[0] and isinstance(rows[0]["targets"], dict):
            hnames = list(rows[0]["targets"].keys())
            y_out = {name: np.asarray([r["targets"][name] for r in rows]) for name in hnames}
        elif spec is not None and spec.is_multi_head:
            y_out = {name: np.asarray([r[f"y_{name}"] for r in rows]) for name in spec.head_names}
        else:
            key = "y" if "y" in rows[0] else ("label" if "label" in rows[0] else "target")
            y_out = np.asarray([r[key] for r in rows])

        split = np.asarray([str(r["split"]) for r in rows], dtype=str) if "split" in rows[0] else None
        group_id = (
            np.asarray([str(r["group_id"]) for r in rows], dtype=str)
            if "group_id" in rows[0]
            else None
        )
        w_key = "sample_weight" if "sample_weight" in rows[0] else ("weight" if "weight" in rows[0] else None)
        sample_weight = (
            np.asarray([float(r[w_key]) for r in rows], dtype=np.float32) if w_key else None
        )
        action_mask = (
            np.asarray([r["action_mask"] for r in rows], dtype=np.float32)
            if "action_mask" in rows[0]
            else None
        )
        return StandardDataset(
            X=X,
            y=y_out,
            split=split,
            group_id=group_id,
            sample_weight=sample_weight,
            action_mask=action_mask,
        )

    raise ValueError(f"Unsupported dataset format: {suffix!r}")


def validate_dataset(dataset: StandardDataset, spec: ModelSpec) -> dict[str, Any]:
    """Validate dataset shapes, finiteness, label domains, and group split isolation."""
    errors: list[str] = []
    n = dataset.n_samples
    if n == 0:
        errors.append("Dataset has 0 samples")

    if spec.is_stateful:
        if dataset.X.ndim not in (2, 3):
            errors.append(f"GRU dataset X must be 2D or 3D, got shape {dataset.X.shape}")
    else:
        if dataset.X.ndim != 2:
            errors.append(f"Stateless dataset X must be 2D [N, input_dim], got shape {dataset.X.shape}")

    if dataset.X.shape[-1] != spec.input_dim:
        errors.append(f"X last dim {dataset.X.shape[-1]} != spec.input_dim {spec.input_dim}")

    if not np.all(np.isfinite(dataset.X)):
        bad = int(np.sum(~np.isfinite(dataset.X)))
        errors.append(f"X contains {bad} NaN/Inf values")

    heads = spec.resolved_heads
    if spec.is_multi_head:
        if not isinstance(dataset.y, dict):
            errors.append("Multi-head spec requires dict y={head_name: array}")
            y_map: dict[str, np.ndarray] = {}
        else:
            y_map = dataset.y
    else:
        only_name = spec.head_names[0]
        if isinstance(dataset.y, dict):
            y_map = dataset.y
        else:
            y_map = {only_name: dataset.y}

    for hname, hs in heads.items():
        if hname not in y_map:
            errors.append(f"Missing target array for head {hname!r}")
            continue
        arr = np.asarray(y_map[hname])
        if arr.shape[0] != n:
            errors.append(f"Target {hname!r} row count {arr.shape[0]} != X row count {n}")
        if not np.all(np.isfinite(arr)):
            errors.append(f"Target {hname!r} contains NaN/Inf")

        if hs.kind == "binary":
            if arr.ndim not in (1, 2) or (arr.ndim == 2 and arr.shape[-1] != 1):
                if not (spec.is_stateful and dataset.X.ndim == 3 and arr.shape[:2] == dataset.X.shape[:2]):
                    errors.append(f"Binary target {hname!r} unexpected shape {arr.shape}")
            if float(np.min(arr)) < 0.0 - 1e-6 or float(np.max(arr)) > 1.0 + 1e-6:
                errors.append(f"Binary target {hname!r} outside [0, 1]")
        elif hs.kind == "multi_binary":
            if arr.shape[-1] != hs.dim:
                errors.append(f"multi_binary target {hname!r} last dim {arr.shape[-1]} != {hs.dim}")
        elif hs.kind == "categorical":
            if arr.ndim == 1 or (spec.is_stateful and dataset.X.ndim == 3 and arr.ndim == 2):
                if float(np.min(arr)) < 0 or float(np.max(arr)) >= hs.dim:
                    errors.append(
                        f"categorical class indices for {hname!r} out of [0, {hs.dim - 1}]"
                    )
            elif arr.shape[-1] != hs.dim:
                errors.append(
                    f"categorical soft target {hname!r} last dim {arr.shape[-1]} != {hs.dim}"
                )
        elif hs.kind in {"continuous", "regression"}:
            if hs.dim == 1 and arr.ndim == 1:
                pass
            elif arr.shape[-1] != hs.dim:
                errors.append(f"{hs.kind} target {hname!r} last dim {arr.shape[-1]} != {hs.dim}")
        elif hs.kind == "trajectory":
            if arr.shape[-2:] != (hs.horizon, hs.dim):
                errors.append(
                    f"trajectory target {hname!r} trailing shape {arr.shape[-2:]} != {(hs.horizon, hs.dim)}"
                )

    if dataset.sample_weight is not None:
        if len(dataset.sample_weight) != n:
            errors.append("sample_weight length mismatch")
        elif float(np.min(dataset.sample_weight)) < 0.0 or not np.all(np.isfinite(dataset.sample_weight)):
            errors.append("sample_weight must be finite and >= 0")

    split_counts: dict[str, int] = {}
    group_overlap: dict[str, int] = {}
    if dataset.split is not None:
        if len(dataset.split) != n:
            errors.append("split length mismatch")
        else:
            vals, cnts = np.unique(dataset.split, return_counts=True)
            split_counts = {str(v): int(c) for v, c in zip(vals, cnts)}
            if dataset.group_id is not None:
                if len(dataset.group_id) != n:
                    errors.append("group_id length mismatch")
                else:
                    split_groups = {
                        s: set(dataset.group_id[dataset.split == s].tolist()) for s in split_counts
                    }
                    s_list = sorted(split_groups.keys())
                    for i in range(len(s_list)):
                        for j in range(i + 1, len(s_list)):
                            a, b = s_list[i], s_list[j]
                            ov = len(split_groups[a] & split_groups[b])
                            group_overlap[f"{a}_vs_{b}"] = ov
                            if ov > 0:
                                errors.append(f"Group leakage detected: {a} & {b} share {ov} groups")

    report = {
        "valid": len(errors) == 0,
        "n_samples": n,
        "x_shape": list(dataset.X.shape),
        "splits": split_counts,
        "group_overlap": group_overlap,
        "errors": errors,
    }
    if errors:
        raise ValueError("Dataset contract validation failed:\n  - " + "\n  - ".join(errors))
    return report


def _block_index_map(spec: ModelSpec) -> dict[str, list[int]]:
    mapping: dict[str, list[int]] = {}
    offset = 0
    for blk in spec.resolved_blocks:
        mapping[blk.name] = list(range(offset, offset + blk.dim))
        offset += blk.dim
    return mapping


def fit_preprocess_stats(X_train: np.ndarray, spec: ModelSpec) -> ModelSpec:
    """Fit baked input normalization stats strictly on ``X_train`` according to ``spec.preprocess_rules``.

    Supported rule modes:
      - ``identity``: keep mean=0.0, scale=1.0
      - ``zscore``: per-column mean & std (with ``min_scale``, optional ``zero_mean=False``,
        optional conditional row filter ``fit_when={"index": idx, "gt": val}`` or ``"lt"``)
      - ``block_scale``: uniform scalar ``scale = max(min_scale, mult * block_std)`` with ``mean=0.0``
        (preserves cosine geometry of L2-normalized text/visual embeddings!)
    """
    if not spec.preprocess_rules:
        return copy.deepcopy(spec)

    x2d = np.asarray(X_train, dtype=np.float64)
    if x2d.ndim == 3:
        x2d = x2d.reshape(-1, x2d.shape[-1])
    d = x2d.shape[1]
    if d != spec.input_dim:
        raise ValueError(f"X_train dim {d} != spec.input_dim {spec.input_dim}")

    # Apply declared clip + log1p before computing stats (mirrors ExpertNet._preprocess_x exactly!)
    work = x2d.copy()
    if spec.clip_bounds:
        for k_str, (lo, hi) in spec.clip_bounds.items():
            idx = int(k_str)
            work[:, idx] = np.clip(work[:, idx], float(lo), float(hi))
    if spec.log1p_indices:
        for idx in spec.log1p_indices:
            work[:, int(idx)] = np.log1p(np.maximum(work[:, int(idx)], 0.0))

    mean = np.zeros((d,), dtype=np.float64)
    scale = np.ones((d,), dtype=np.float64)
    block_map = _block_index_map(spec)

    for rule in spec.preprocess_rules:
        mode = str(rule.get("mode", "zscore"))
        if "indices" in rule:
            indices = [int(i) for i in rule["indices"]]
        elif "slice" in rule:
            s0, s1 = int(rule["slice"][0]), int(rule["slice"][1])
            indices = list(range(s0, s1))
        elif "block" in rule:
            bname = str(rule["block"])
            indices = list(block_map[bname])
        else:
            indices = list(range(d))

        if mode == "identity":
            for idx in indices:
                mean[idx] = 0.0
                scale[idx] = 1.0
            continue

        row_mask = np.ones((work.shape[0],), dtype=bool)
        if "fit_when" in rule and rule["fit_when"]:
            fw = rule["fit_when"]
            fidx = int(fw["index"])
            col_raw = x2d[:, fidx]
            if "gt" in fw:
                row_mask &= col_raw > float(fw["gt"])
            if "ge" in fw:
                row_mask &= col_raw >= float(fw["ge"])
            if "lt" in fw:
                row_mask &= col_raw < float(fw["lt"])
            if "le" in fw:
                row_mask &= col_raw <= float(fw["le"])

        min_rows = int(rule.get("min_rows", 1))
        if int(row_mask.sum()) < min_rows:
            continue

        sub = work[row_mask]
        min_scale = float(rule.get("min_scale", 1e-6))
        min_std_trigger = float(rule.get("min_std_trigger", 0.0))

        if mode == "block_scale":
            mult = float(rule.get("scale_mult", 1.0))
            bstd = max(min_scale, float(np.std(sub[:, indices])))
            val = round(mult * bstd, 6)
            for idx in indices:
                mean[idx] = 0.0
                scale[idx] = val
        elif mode == "zscore":
            center = bool(rule.get("center", True))
            for idx in indices:
                col = sub[:, idx]
                c_std = float(np.std(col))
                if c_std < min_std_trigger:
                    continue
                mean[idx] = float(np.mean(col)) if center else 0.0
                scale[idx] = max(min_scale, c_std) if c_std >= 1e-6 else 1.0
        else:
            raise ValueError(f"Unsupported preprocess rule mode: {mode!r}")

    # Guarantee zero-masked or zero-clamped dims stay neutral (mean=0, scale=1)
    if spec.input_mask is not None:
        for idx, m in enumerate(spec.input_mask):
            if m == 0.0:
                mean[idx] = 0.0
                scale[idx] = 1.0
    if spec.clip_bounds is not None:
        for k_str, (lo, hi) in spec.clip_bounds.items():
            if float(lo) == 0.0 and float(hi) == 0.0:
                idx = int(k_str)
                mean[idx] = 0.0
                scale[idx] = 1.0

    updated = copy.deepcopy(spec)
    updated.input_mean = [round(float(m), 6) for m in mean]
    updated.input_scale = [round(float(s), 6) for s in scale]
    return updated
