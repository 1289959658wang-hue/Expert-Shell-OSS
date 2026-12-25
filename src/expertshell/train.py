"""Unified training engine for v1 and v2 decision models.

Preserves 100% compatibility with v1 ``train_model(model, x, y, tspec)`` while
adding ``train_from_dataset(spec, dataset, tspec)`` for standardized `.npz/.jsonl`
training across all heads, multi-head tasks, GRU sequences, sample weights,
action masking, auto preprocessing fitting, and threshold calibration.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data_contract import StandardDataset, fit_preprocess_stats, validate_dataset
from .metrics import calibrate_threshold, evaluate_head_predictions
from .model import ExpertNet
from .spec import HeadSpec, ModelSpec, TrainSpec


def build_seeded(spec: ModelSpec, seed: int) -> ExpertNet:
    """Create a model whose initial weights are reproducible."""
    torch.manual_seed(seed)
    return ExpertNet(spec)


def _loss_for(spec: ModelSpec) -> nn.Module:
    if spec.head in {"continuous", "regression", "trajectory"}:
        return nn.HuberLoss(delta=1.0)
    if spec.head == "categorical":
        return nn.CrossEntropyLoss()
    return nn.BCEWithLogitsLoss()


def _as_float_tensor(value) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.float()
    return torch.as_tensor(value, dtype=torch.float32)


def _head_loss_per_sample(
    hspec: HeadSpec,
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    action_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-sample scalar loss tensor of shape ``[B]``."""
    loss_name = hspec.loss
    if hspec.kind in {"binary", "multi_binary"}:
        tgt = target.float()
        if tgt.ndim == pred.ndim - 1:
            tgt = tgt.unsqueeze(-1)
        elem = F.binary_cross_entropy_with_logits(pred, tgt, reduction="none")
        return elem.reshape(elem.shape[0], -1).mean(dim=-1)

    if hspec.kind == "categorical":
        logits = pred
        if action_mask is not None:
            m = action_mask.to(dtype=logits.dtype, device=logits.device)
            logits = logits.masked_fill(m < 0.5, -1e9)
        if target.ndim == logits.ndim and target.shape[-1] == logits.shape[-1]:
            # Soft policy / distillation target (MCTS / teacher probs)
            log_p = F.log_softmax(logits, dim=-1)
            elem = -(target.float() * log_p).sum(dim=-1)
            return elem.reshape(elem.shape[0], -1).mean(dim=-1)
        # Hard integer class index
        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_tgt = target.long().reshape(-1)
        elem = F.cross_entropy(flat_logits, flat_tgt, reduction="none")
        return elem.reshape(logits.shape[0], -1).mean(dim=-1)

    # continuous / regression / trajectory
    tgt = target.float()
    if tgt.ndim == pred.ndim - 1 and pred.shape[-1] == 1:
        tgt = tgt.unsqueeze(-1)
    if loss_name == "bounded_bce_huber" and hspec.ranges is not None:
        bounds = torch.tensor(hspec.ranges, dtype=pred.dtype, device=pred.device)
        lo = bounds[:, 0]
        span = torch.clamp(bounds[:, 1] - bounds[:, 0], min=1e-6)
        p01 = ((pred - lo) / span).clamp(1e-5, 1.0 - 1e-5)
        t01 = ((tgt - lo) / span).clamp(0.0, 1.0)
        # Centered continuous BCE cancels sigmoid p*(1-p) saturation near physical bounds
        bce_c = F.binary_cross_entropy(p01, t01, reduction="none") - F.binary_cross_entropy(
            t01.clamp(1e-5, 1.0 - 1e-5), t01, reduction="none"
        )
        elem = 0.70 * bce_c + 0.30 * F.smooth_l1_loss(p01, t01, beta=0.05, reduction="none")
    elif loss_name == "range_smooth_l1" and hspec.ranges is not None:
        bounds = torch.tensor(hspec.ranges, dtype=pred.dtype, device=pred.device)
        lo = bounds[:, 0]
        span = torch.clamp(bounds[:, 1] - bounds[:, 0], min=1e-6)
        pred_n = (pred - lo) / span
        tgt_n = (tgt - lo) / span
        elem = F.smooth_l1_loss(pred_n, tgt_n, beta=0.08, reduction="none")
    elif loss_name == "mse":
        elem = F.mse_loss(pred, tgt, reduction="none")
    elif loss_name == "mae":
        elem = F.l1_loss(pred, tgt, reduction="none")
    elif loss_name == "smooth_l1":
        elem = F.smooth_l1_loss(pred, tgt, beta=0.5, reduction="none")
    else:
        elem = F.huber_loss(pred, tgt, delta=1.0, reduction="none")

    if hspec.dim_weights is not None:
        dw = torch.tensor(hspec.dim_weights, dtype=elem.dtype, device=elem.device)
        dw = dw / torch.clamp(dw.mean(), min=1e-8)
        elem = elem * dw
    return elem.reshape(elem.shape[0], -1).mean(dim=-1)


def _compute_batch_loss(
    model: ExpertNet,
    x_batch: torch.Tensor,
    y_batch: dict[str, torch.Tensor],
    *,
    w_batch: torch.Tensor | None = None,
    mask_batch: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    out = model(x_batch)
    heads = model.spec.resolved_heads
    if not isinstance(out, dict):
        only_name = model.spec.head_names[0]
        out_map = {only_name: out}
    else:
        out_map = out

    total_per_sample = torch.zeros((x_batch.shape[0],), dtype=torch.float32, device=x_batch.device)
    parts: dict[str, float] = {}
    for name, hspec in heads.items():
        am = mask_batch if hspec.kind == "categorical" else None
        per_s = _head_loss_per_sample(hspec, out_map[name], y_batch[name], action_mask=am)
        if w_batch is not None:
            head_scalar = (per_s * w_batch).sum() / torch.clamp(w_batch.sum(), min=1e-8)
        else:
            head_scalar = per_s.mean()
        parts[name] = float(head_scalar.detach().item())
        total_per_sample = total_per_sample + float(hspec.loss_weight) * per_s

    if w_batch is not None:
        total = (total_per_sample * w_batch).sum() / torch.clamp(w_batch.sum(), min=1e-8)
    else:
        total = total_per_sample.mean()
    return total, parts


def train_model(
    model: ExpertNet,
    x,
    y,
    tspec: TrainSpec,
    verbose: bool = False,
) -> dict[str, Any]:
    """Train in place and return diagnostics (v1 backward-compatible API)."""
    x = _as_float_tensor(x)
    if model.spec.head == "categorical" and not isinstance(y, dict):
        y_t = torch.as_tensor(y)
    else:
        y_t = _as_float_tensor(y)
        if y_t.ndim == 1 and model.spec.head != "categorical":
            y_t = y_t.unsqueeze(1)
    if len(x) != len(y_t):
        raise ValueError("x and y must have the same number of rows")

    torch.manual_seed(tspec.seed)
    generator = torch.Generator().manual_seed(tspec.seed)

    n = len(x)
    order = torch.randperm(n, generator=generator)
    n_val = max(1, int(round(n * tspec.val_fraction)))
    val_idx = order[:n_val]
    train_idx = order[n_val:]

    only_name = model.spec.head_names[0]
    return _fit_on_splits(
        model,
        x[train_idx],
        {only_name: y_t[train_idx]},
        x[val_idx],
        {only_name: y_t[val_idx]},
        tspec,
        verbose=verbose,
    )


def _fit_on_splits(
    model: ExpertNet,
    x_train: torch.Tensor,
    y_train: dict[str, torch.Tensor],
    x_val: torch.Tensor,
    y_val: dict[str, torch.Tensor],
    tspec: TrainSpec,
    *,
    w_train: torch.Tensor | None = None,
    w_val: torch.Tensor | None = None,
    m_train: torch.Tensor | None = None,
    m_val: torch.Tensor | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    dev = torch.device(tspec.device)
    model.to(dev)
    xt = x_train.to(dev)
    xv = x_val.to(dev)
    yt = {k: v.to(dev) for k, v in y_train.items()}
    yv = {k: v.to(dev) for k, v in y_val.items()}
    wt = w_train.to(dev) if w_train is not None else None
    wv = w_val.to(dev) if w_val is not None else None
    mt = m_train.to(dev) if m_train is not None else None
    mv = m_val.to(dev) if m_val is not None else None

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
    for epoch in range(1, tspec.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=generator)
        total_loss = 0.0
        for start in range(0, n_tr, tspec.batch_size):
            b_idx = perm[start : start + tspec.batch_size]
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(tspec.grad_clip))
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

        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, n_tr),
            "val_loss": val_loss,
        }
        if len(val_parts) > 1:
            row["val_heads"] = val_parts
        history.append(row)

        if verbose and (epoch == 1 or epoch % 20 == 0 or epoch == tspec.epochs):
            print(f"  epoch {epoch:3d}  train={row['train_loss']:.5f}  val={val_loss:.5f}")

        if epoch >= tspec.min_epochs:
            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(eval_net.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= tspec.patience:
                    break
        elif best_epoch == 0:
            best_state = copy.deepcopy(eval_net.state_dict())

    model.load_state_dict(best_state)
    model.cpu()
    model.eval()
    return {"best_val_loss": best_val, "best_epoch": best_epoch, "history": history}


def _normalize_targets_dict(dataset: StandardDataset, spec: ModelSpec) -> dict[str, np.ndarray]:
    if isinstance(dataset.y, dict):
        return {k: np.asarray(v) for k, v in dataset.y.items()}
    return {spec.head_names[0]: np.asarray(dataset.y)}


def _predict_dataset_numpy(model: ExpertNet, X: np.ndarray, batch_size: int = 2048) -> dict[str, np.ndarray]:
    model.eval()
    n = len(X)
    chunks: dict[str, list[np.ndarray]] = {name: [] for name in model.spec.head_names}
    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = torch.as_tensor(X[start : start + batch_size], dtype=torch.float32)
            out = model.predict_proba(xb)
            if isinstance(out, dict):
                for name, t in out.items():
                    chunks[name].append(t.cpu().numpy())
            else:
                chunks[model.spec.head_names[0]].append(out.cpu().numpy())
    return {name: np.concatenate(parts, axis=0) for name, parts in chunks.items()}


def train_from_dataset(
    spec: ModelSpec,
    dataset: StandardDataset,
    tspec: TrainSpec,
    *,
    verbose: bool = False,
) -> tuple[ExpertNet, ModelSpec, dict[str, Any]]:
    """Standardized end-to-end training from ``ModelSpec`` + ``StandardDataset``.

    1. Validates dataset contract & leak-free splits.
    2. Splits into train / val / optional sealed gold.
    3. Fits ``preprocess_rules`` strictly on train split (never touching val/gold).
    4. Trains ``ExpertNet`` with Adam/AdamW, sample weights, action masking, and early stopping.
    5. Calibrates binary thresholds (if configured) strictly on val split, then evaluates val & gold.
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

    # Fit preprocess statistics strictly on train split
    fitted_spec = fit_preprocess_stats(tr_ds.X, spec)
    model = build_seeded(fitted_spec, tspec.seed)
    fitted_spec.param_count = model.count_parameters()

    y_tr_np = _normalize_targets_dict(tr_ds, fitted_spec)
    y_va_np = _normalize_targets_dict(va_ds, fitted_spec)

    hist = _fit_on_splits(
        model,
        torch.as_tensor(tr_ds.X, dtype=torch.float32),
        {k: torch.as_tensor(v) for k, v in y_tr_np.items()},
        torch.as_tensor(va_ds.X, dtype=torch.float32),
        {k: torch.as_tensor(v) for k, v in y_va_np.items()},
        tspec,
        w_train=torch.as_tensor(tr_ds.sample_weight, dtype=torch.float32)
        if tr_ds.sample_weight is not None
        else None,
        w_val=torch.as_tensor(va_ds.sample_weight, dtype=torch.float32)
        if va_ds.sample_weight is not None
        else None,
        m_train=torch.as_tensor(tr_ds.action_mask, dtype=torch.float32)
        if tr_ds.action_mask is not None
        else None,
        m_val=torch.as_tensor(va_ds.action_mask, dtype=torch.float32)
        if va_ds.action_mask is not None
        else None,
        verbose=verbose,
    )

    # Predict on val and calibrate thresholds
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

    # Persist threshold into spec + top-level metrics for drop-in v1/v2 binary gate compatibility
    metrics: dict[str, Any] = {
        "schema_version": 2,
        "param_count": fitted_spec.param_count,
        "arch": fitted_spec.arch,
        "validation_contract": val_report,
        "train_rows": tr_ds.n_samples,
        "val_rows": va_ds.n_samples,
        "best_epoch": hist["best_epoch"],
        "best_val_loss": round(float(hist["best_val_loss"]), 6),
        "val_metrics": val_metrics if fitted_spec.is_multi_head else val_metrics[fitted_spec.head_names[0]],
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
    return model, fitted_spec, metrics
