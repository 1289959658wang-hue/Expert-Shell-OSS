"""Evaluation metrics and pluggable threshold calibration for decision experts."""

from __future__ import annotations

from typing import Any

import numpy as np
try:
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
except ImportError:
    average_precision_score = None  # type: ignore[assignment]
    brier_score_loss = None  # type: ignore[assignment]
    roc_auc_score = None  # type: ignore[assignment]

from .spec import HeadSpec


def binary_report(y_true, proba, threshold: float = 0.5) -> dict[str, Any]:
    y_true = np.asarray(y_true).ravel().astype(int)
    proba = np.asarray(proba, dtype=np.float64).ravel()
    pred = (proba >= threshold).astype(int)

    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))

    n_pos = tp + fn
    n_neg = tn + fp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / n_pos if n_pos else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    has_both = len(set(y_true.tolist())) > 1
    p_clip = np.clip(proba, 1e-6, 1.0 - 1e-6)
    bce = float(-np.mean(y_true * np.log(p_clip) + (1 - y_true) * np.log(1.0 - p_clip)))

    return {
        "n": int(len(y_true)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "threshold": float(threshold),
        "accuracy": (tp + tn) / max(1, len(y_true)),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "leak_rate": fp / n_neg if n_neg else 0.0,
        "kill_rate": fn / n_pos if n_pos else 0.0,
        "auc": float(roc_auc_score(y_true, proba)) if (has_both and roc_auc_score is not None) else float("nan"),
        "pr_auc": float(average_precision_score(y_true, proba)) if (has_both and average_precision_score is not None) else float("nan"),
        "brier": float(brier_score_loss(y_true, p_clip)) if (len(y_true) and brier_score_loss is not None) else (float(np.mean((p_clip - y_true) ** 2)) if len(y_true) else float("nan")),
        "bce": bce,
    }


def choose_threshold(y_true, proba, max_leak: float) -> float:
    """Smallest threshold whose leak rate (FPR) is within ``max_leak``."""
    y_true = np.asarray(y_true).ravel().astype(int)
    proba = np.asarray(proba).ravel()
    n_neg = int(np.sum(y_true == 0))
    if n_neg == 0:
        raise ValueError("no negative samples; leak rate is undefined")

    for t in np.unique(proba):
        leak = np.sum((proba >= t) & (y_true == 0)) / n_neg
        if leak <= max_leak:
            return float(t)
    return float(np.max(proba) + 1e-9)


def choose_threshold_for_max_kill(y_true, proba, max_kill: float) -> float:
    """Largest threshold whose kill rate (FNR) is within ``max_kill``."""
    y_true = np.asarray(y_true).ravel().astype(int)
    proba = np.asarray(proba).ravel()
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        raise ValueError("no positive samples; kill rate is undefined")

    for t in np.unique(proba)[::-1]:
        kill = np.sum((proba < t) & (y_true == 1)) / n_pos
        if kill <= max_kill:
            return float(t)
    return float(max(0.0, np.min(proba) - 1e-9))


def choose_threshold_fbeta(
    y_true,
    proba,
    *,
    beta: float = 1.0,
    min_precision: float | None = None,
    min_tp: int = 1,
    grid_lo: float = 0.05,
    grid_hi: float = 0.95,
    grid_step: float = 0.025,
) -> float:
    """Grid-search threshold maximizing ``F_beta``, with optional ``min_precision`` constraint."""
    y = np.asarray(y_true).ravel().astype(int)
    p = np.asarray(proba, dtype=np.float64).ravel()
    beta_sq = float(beta) ** 2
    n_steps = max(1, int(round((grid_hi - grid_lo) / grid_step)) + 1)
    grid = [round(grid_lo + i * grid_step, 6) for i in range(n_steps)]

    qualifying: list[tuple[float, float]] = []
    fallback: list[tuple[float, float]] = []
    for thr in grid:
        pred = (p >= thr).astype(int)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        if tp + fp <= 0:
            continue
        prec = tp / (tp + fp)
        rec = tp / max(1, tp + fn)
        fbeta = ((1.0 + beta_sq) * prec * rec) / max(1e-12, beta_sq * prec + rec)
        fallback.append((fbeta, thr))
        if min_precision is None or (prec >= min_precision and tp >= min_tp):
            qualifying.append((fbeta, thr))

    pool = qualifying if qualifying else fallback
    if not pool:
        return 0.5
    return float(max(pool, key=lambda item: item[0])[1])


def calibrate_threshold(y_true, proba, policy: dict[str, Any] | None) -> float:
    """Apply declarative threshold policy for binary classification heads."""
    if not policy:
        return 0.5
    kind = str(policy.get("kind", "fixed"))
    if kind == "fixed":
        return float(policy.get("threshold", 0.5))
    if kind in {"max_fpr", "max_leak"}:
        return choose_threshold(y_true, proba, max_leak=float(policy.get("max_fpr", policy.get("max_leak", 0.01))))
    if kind in {"max_fnr", "max_kill"}:
        return choose_threshold_for_max_kill(
            y_true, proba, max_kill=float(policy.get("max_fnr", policy.get("max_kill", 0.05)))
        )
    if kind == "max_fbeta":
        return choose_threshold_fbeta(
            y_true,
            proba,
            beta=float(policy.get("beta", 1.0)),
            min_precision=float(policy["min_precision"]) if policy.get("min_precision") is not None else None,
            min_tp=int(policy.get("min_tp", 1)),
            grid_lo=float(policy.get("grid_lo", 0.05)),
            grid_hi=float(policy.get("grid_hi", 0.95)),
            grid_step=float(policy.get("grid_step", 0.025)),
        )
    raise ValueError(f"Unsupported threshold policy kind: {kind!r}")


def regression_report(y_true, pred) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - y_true
    return {
        "n": int(len(y_true)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "max_abs_error": float(np.max(np.abs(err))),
    }


def categorical_report(
    y_true,
    probs,
    *,
    action_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true)
    if p.ndim > 2:
        p = p.reshape(-1, p.shape[-1])
        if y.ndim == p.ndim:
            y = y.reshape(-1, y.shape[-1])
        else:
            y = y.reshape(-1)
        if action_mask is not None:
            action_mask = np.asarray(action_mask, dtype=np.float64).reshape(-1, p.shape[-1])

    if action_mask is not None:
        m = np.asarray(action_mask, dtype=np.float64)
        p_eval = p * m
        s = p_eval.sum(axis=-1, keepdims=True)
        p_eval = np.where(s > 1e-12, p_eval / np.maximum(s, 1e-12), p)
    else:
        p_eval = p

    pred_cls = np.argmax(p_eval, axis=-1)
    if y.ndim == 2 and y.shape[-1] == p_eval.shape[-1]:
        true_cls = np.argmax(y, axis=-1)
        p_clip = np.clip(p_eval, 1e-7, 1.0)
        ce = float(-np.mean(np.sum(y * np.log(p_clip), axis=-1)))
    else:
        true_cls = y.astype(int).ravel()
        p_clip = np.clip(p_eval[np.arange(len(true_cls)), true_cls], 1e-7, 1.0)
        ce = float(-np.mean(np.log(p_clip)))

    acc = float(np.mean(pred_cls == true_cls))
    return {
        "n": int(len(true_cls)),
        "num_classes": int(p_eval.shape[-1]),
        "top1_accuracy": acc,
        "cross_entropy": ce,
    }


def multi_binary_report(y_true, probs, thresholds: float | list[float] = 0.5) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    if y.ndim > 2:
        y = y.reshape(-1, y.shape[-1])
        p = p.reshape(-1, p.shape[-1])
    k = p.shape[-1]
    thr_list = [float(thresholds)] * k if isinstance(thresholds, (int, float)) else [float(t) for t in thresholds]
    per_dim = [binary_report(y[:, i], p[:, i], threshold=thr_list[i]) for i in range(k)]
    exact_match = float(np.mean(np.all((p >= np.asarray(thr_list)) == y, axis=-1)))
    return {
        "n": int(len(y)),
        "k": int(k),
        "exact_match_accuracy": exact_match,
        "mean_accuracy": float(np.mean([d["accuracy"] for d in per_dim])),
        "mean_f1": float(np.mean([d["f1"] for d in per_dim])),
        "per_dim": per_dim,
    }


def evaluate_head_predictions(
    hspec: HeadSpec,
    y_true: np.ndarray,
    pred: np.ndarray,
    *,
    threshold: float | list[float] | None = None,
    action_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    if hspec.kind == "binary":
        thr = float(threshold) if isinstance(threshold, (int, float)) else 0.5
        return binary_report(y_true, pred, threshold=thr)
    if hspec.kind == "multi_binary":
        thr = threshold if threshold is not None else 0.5
        return multi_binary_report(y_true, pred, thresholds=thr)
    if hspec.kind == "categorical":
        return categorical_report(y_true, pred, action_mask=action_mask)
    return regression_report(y_true, pred)
