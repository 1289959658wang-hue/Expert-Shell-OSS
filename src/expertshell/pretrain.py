"""Unified v3.0 Pretraining, Mergeable LoRA Fine-Tuning, Knowledge Distillation, and Hierarchical Trainer.

Implements ``CONTRACT.md`` & ``docs/RESEARCH.md`` v3.0 Module 3:
  - ``PretrainSpec``: Unified declarative protocol for Masked Block Self-Supervised Pretraining
    (VIME marginal-distribution corruption -> dual Mask Detection + Feature Reconstruction),
    LoRA parameter-efficient fine-tuning (merged cleanly before ONNX export for 0% latency overhead),
    and Feature + Response Knowledge Distillation.
  - ``train_hierarchical_v3``: End-to-end CPU-deterministic trainer for ``HierarchicalMultiExpertNet``
    with scale-normalized continuous losses (eliminating multi-head gradient starvation), R-EDL
    annealed KL, heavy-tail Student-t/Gaussian MDN NLL + warmup, auxiliary leaf supervision,
    strict train-only latent OOD density fitting, and val-only abstention calibration.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data_contract import StandardDataset, fit_preprocess_stats, validate_dataset
from .spec import ModelSpec, TrainSpec
from .v3_modules import (
    DensityAwareEvidentialHead,
    HeavyTailMDNHead,
    HierarchicalMultiExpertNet,
    evidential_dirichlet_loss,
    inject_lora,
    mdn_nll_loss,
    merge_lora_weights,
)


@dataclass
class PretrainSpec:
    """Declarative pretraining, LoRA fine-tuning, and knowledge distillation protocol (v3.0)."""

    mode: str = "masked_block_vime"  # "masked_block_vime" | "multi_task_trunk" (reserved v3.x)
    epochs: int = 20
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-3
    mask_prob: float = 0.25
    block_mask_prob: float = 0.20
    mask_loss_weight: float = 0.5
    recon_loss_weight: float = 1.0
    seed: int = 42
    # Mergeable LoRA fine-tuning config (applied during downstream adaptation, merged before ONNX)
    use_lora: bool = False
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    # Teacher -> Student distillation config
    distill_alpha: float = 0.0
    distill_temp: float = 2.0
    feature_distill_weight: float = 0.2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PretrainSpec":
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in allowed})


def _extract_repr_and_dim(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Unified trunk representation hook for both ``HierarchicalMultiExpertNet`` and ``ExpertNet``."""
    if isinstance(model, HierarchicalMultiExpertNet):
        trunk, _ = model.encode_trunk(x)
        return trunk, model.trunk_dim
    # Standard ExpertNet
    xn = model._preprocess_x(x)  # type: ignore[attr-defined]
    h_feat, _ = model._encode_backbone(xn)  # type: ignore[attr-defined]
    return h_feat, int(model.backbone_out_dim)  # type: ignore[attr-defined]


def _select_numeric_recon_indices(spec: ModelSpec) -> np.ndarray:
    """Select non-2D-raster numerical columns for VIME mask/reconstruction pretraining."""
    topo = (spec.metadata or {}).get("v3_topology") or {}
    cnn_blocks: set[str] = set()
    for leaf in topo.get("leaf_experts") or []:
        if leaf.get("kind") == "bidir_cnn":
            target_d = int(leaf["in_channels"]) * int(leaf["grid_h"]) * int(leaf["grid_w"])
            for b in spec.resolved_blocks:
                if b.name == f"{leaf['name']}_grid" or b.dim == target_d:
                    cnn_blocks.add(b.name)
    idxs: list[int] = []
    off = 0
    for b in spec.resolved_blocks:
        if b.name not in cnn_blocks:
            idxs.extend(range(off, off + b.dim))
        off += b.dim
    return np.asarray(idxs if idxs else list(range(spec.input_dim)), dtype=np.int64)


def pretrain_masked_blocks(
    model: nn.Module,
    X_train: np.ndarray,
    pspec: PretrainSpec,
    *,
    device: str = "cpu",
    verbose: bool = False,
) -> dict[str, Any]:
    """Self-supervised VIME-style Masked Block pretraining strictly on ``X_train`` (CPU or CUDA)."""
    torch.manual_seed(pspec.seed)
    gen = torch.Generator().manual_seed(pspec.seed)
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model.to(dev)

    x_t = torch.as_tensor(X_train, dtype=torch.float32)
    if x_t.ndim == 3:
        x_t = x_t[:, -1, :]
    n, d_in = x_t.shape
    on_gpu = dev.type == "cuda" and (x_t.numel() * 4 <= 1_200_000_000)
    if on_gpu:
        x_t = x_t.to(dev)
    spec: ModelSpec = model.spec  # type: ignore[attr-defined]

    recon_idx_np = _select_numeric_recon_indices(spec)
    recon_idx = torch.as_tensor(recon_idx_np, dtype=torch.long, device=dev)
    d_rec = len(recon_idx_np)

    # Probe trunk dimension cleanly
    model.eval()
    with torch.no_grad():
        _, trunk_dim = _extract_repr_and_dim(model, x_t[:2] if on_gpu else x_t[:2].to(dev))

    mask_head = nn.Linear(trunk_dim, d_rec).to(dev)
    recon_head = nn.Linear(trunk_dim, d_rec).to(dev)

    # Compute target normalization stats strictly on X_train numeric columns for balanced recon loss
    x_num = x_t[:, recon_idx] if on_gpu else x_t[:, torch.as_tensor(recon_idx_np, dtype=torch.long)]
    num_mean = x_num.mean(dim=0, keepdim=True).to(dev)
    num_std = torch.clamp(x_num.std(dim=0, keepdim=True), min=1e-4).to(dev)

    # Precompute semantic block slices inside x_t for block-level corruption
    block_slices: list[tuple[int, int]] = []
    off = 0
    for b in spec.resolved_blocks:
        block_slices.append((off, off + b.dim))
        off += b.dim

    params = list(model.parameters()) + list(mask_head.parameters()) + list(recon_head.parameters())
    opt = torch.optim.AdamW(params, lr=pspec.lr, weight_decay=pspec.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, pspec.epochs), eta_min=pspec.lr * 0.05)

    history: list[dict[str, float]] = []
    for epoch in range(1, pspec.epochs + 1):
        model.train()
        mask_head.train()
        recon_head.train()
        perm = torch.randperm(n, generator=gen)
        if on_gpu:
            perm = perm.to(dev)
        ep_loss = 0.0
        ep_mask = 0.0
        ep_recon = 0.0

        for start in range(0, n, pspec.batch_size):
            b_idx = perm[start : start + pspec.batch_size]
            xb_raw = x_t[b_idx]
            bsz = xb_raw.shape[0]
            if bsz < 2:
                continue

            xb = xb_raw if on_gpu else xb_raw.to(dev, non_blocking=True)
            shuf = torch.randperm(bsz, device=dev) if on_gpu else torch.randperm(bsz, generator=gen).to(dev)
            x_marg = xb[shuf]

            # Combine element-level mask + whole semantic block mask directly on target device
            corrupt_mask = (
                (torch.rand((bsz, d_in), device=dev) < pspec.mask_prob)
                if on_gpu
                else (torch.rand((bsz, d_in), generator=gen) < pspec.mask_prob).to(dev)
            )
            if len(block_slices) > 1 and pspec.block_mask_prob > 0.0:
                for s0, s1 in block_slices:
                    b_drop = (
                        (torch.rand((bsz, 1), device=dev) < pspec.block_mask_prob)
                        if on_gpu
                        else (torch.rand((bsz, 1), generator=gen) < pspec.block_mask_prob).to(dev)
                    )
                    corrupt_mask[:, s0:s1] |= b_drop

            x_corrupt = torch.where(corrupt_mask, x_marg, xb)
            m_target = corrupt_mask[:, recon_idx].float()
            r_target = (xb[:, recon_idx] - num_mean) / num_std

            opt.zero_grad(set_to_none=True)
            trunk, _ = _extract_repr_and_dim(model, x_corrupt)
            m_logits = mask_head(trunk)
            r_pred = recon_head(trunk)

            l_mask = F.binary_cross_entropy_with_logits(m_logits, m_target)
            r_elem = F.smooth_l1_loss(r_pred, r_target, beta=0.5, reduction="none")
            r_w = 0.25 + 1.75 * m_target
            l_recon = (r_elem * r_w).mean()

            loss = pspec.mask_loss_weight * l_mask + pspec.recon_loss_weight * l_recon
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            opt.step()

            ep_loss += float(loss.detach().item()) * bsz
            ep_mask += float(l_mask.detach().item()) * bsz
            ep_recon += float(l_recon.detach().item()) * bsz

        sched.step()
        row = {
            "epoch": float(epoch),
            "loss": round(ep_loss / max(1, n), 5),
            "mask_bce": round(ep_mask / max(1, n), 5),
            "recon_loss": round(ep_recon / max(1, n), 5),
        }
        history.append(row)
        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == pspec.epochs):
            print(f"  [pretrain] ep {epoch:3d} loss={row['loss']:.5f} mask={row['mask_bce']:.5f} recon={row['recon_loss']:.5f}")

    model.eval()
    return {
        "mode": pspec.mode,
        "epochs": pspec.epochs,
        "final_loss": history[-1]["loss"] if history else 0.0,
        "history": history,
    }


def _fit_v3_preprocess_stats(X_train: np.ndarray, spec: ModelSpec) -> ModelSpec:
    """Fit z-score normalization strictly on numeric (non-2D-raster) blocks of ``X_train``."""
    updated = copy.deepcopy(spec)
    num_idx = _select_numeric_recon_indices(updated)
    x2d = np.asarray(X_train, dtype=np.float64)
    if x2d.ndim == 3:
        x2d = x2d.reshape(-1, x2d.shape[-1])
    d = x2d.shape[1]
    mean = np.zeros((d,), dtype=np.float64)
    scale = np.ones((d,), dtype=np.float64)
    for idx in num_idx:
        col = x2d[:, int(idx)]
        std = float(np.std(col))
        mean[int(idx)] = float(np.mean(col))
        scale[int(idx)] = max(1e-4, std) if std >= 1e-6 else 1.0
    updated.input_mean = [round(float(m), 6) for m in mean]
    updated.input_scale = [round(float(s), 6) for s in scale]
    return updated


def _compute_cs_rank_ic_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    day_ids: torch.Tensor,
) -> torch.Tensor:
    """Differentiable within-day Cross-Sectional Pearson IC loss ``mean_d(1 - IC_d)`` (zero Python loops)."""
    # Map arbitrary day IDs in this mini-batch to compact 0..D-1 indices
    uniq_days, inv = torch.unique(day_ids, return_inverse=True)
    n_days = int(uniq_days.shape[0])
    if n_days == 0:
        return torch.zeros((), dtype=scores.dtype, device=scores.device)
    s = scores.reshape(-1).float()
    y = targets.reshape(-1).float()
    cnt = torch.zeros((n_days,), dtype=torch.float32, device=s.device)
    cnt.scatter_add_(0, inv, torch.ones_like(s))
    safe_cnt = torch.clamp(cnt, min=1.0)

    sum_s = torch.zeros((n_days,), dtype=torch.float32, device=s.device)
    sum_y = torch.zeros((n_days,), dtype=torch.float32, device=s.device)
    sum_s.scatter_add_(0, inv, s)
    sum_y.scatter_add_(0, inv, y)
    ds = s - (sum_s / safe_cnt)[inv]
    dy = y - (sum_y / safe_cnt)[inv]

    cov = torch.zeros((n_days,), dtype=torch.float32, device=s.device)
    vs = torch.zeros((n_days,), dtype=torch.float32, device=s.device)
    vy = torch.zeros((n_days,), dtype=torch.float32, device=s.device)
    cov.scatter_add_(0, inv, ds * dy)
    vs.scatter_add_(0, inv, ds * ds)
    vy.scatter_add_(0, inv, dy * dy)

    valid = (cnt >= 4.0) & (vy > 1e-8)
    if not bool(valid.any()):
        return torch.zeros((), dtype=scores.dtype, device=scores.device)
    ic = cov / torch.sqrt(torch.clamp(vs, min=1e-8) * torch.clamp(vy, min=1e-8))
    return (1.0 - ic[valid]).mean()


def _compute_v3_batch_loss(
    model: HierarchicalMultiExpertNet,
    x_batch: torch.Tensor,
    y_batch: dict[str, torch.Tensor],
    *,
    epoch: int,
    total_epochs: int,
    mdn_warmup_epochs: int = 3,
    teacher_model: nn.Module | None = None,
    distill_alpha: float = 0.0,
    distill_temp: float = 2.0,
    feat_proj: nn.Module | None = None,
    feat_distill_weight: float = 0.0,
    return_parts: bool = False,
    sample_weight: torch.Tensor | None = None,
    head_bounds_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    head_weight_overrides: dict[str, float] | None = None,
    mh_head: nn.Module | None = None,
    mh_target: torch.Tensor | None = None,
    mh_weight: float = 0.0,
    batch_day_ids: torch.Tensor | None = None,
    cs_rank_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    outs, trunk, aux_outs = model.forward_train(x_batch)
    anneal = min(1.0, float(epoch) / max(1.0, float(total_epochs) * 0.4))
    total_per_sample = torch.zeros((x_batch.shape[0],), dtype=torch.float32, device=x_batch.device)
    parts: dict[str, float] = {}

    for hname, hspec in model.spec.resolved_heads.items():
        mode = model.head_modes[hname]
        tgt = y_batch[hname]
        hw = (
            float(head_weight_overrides[hname])
            if (head_weight_overrides is not None and hname in head_weight_overrides)
            else float(hspec.loss_weight)
        )
        if mode == "evidential":
            ev_dict = outs[hname]
            per_s = evidential_dirichlet_loss(
                ev_dict["alpha"],
                tgt,
                kl_weight=float(model.head_modules[hname].kl_weight),  # type: ignore[attr-defined]
                annealing_factor=anneal,
            )
        elif mode.startswith("mdn_"):
            mdn_params = outs[hname]
            hmod = model.head_modules[hname]
            assert isinstance(hmod, HeavyTailMDNHead)
            if epoch <= mdn_warmup_epochs:
                # Warmup stage stabilizes component means before unleashing full variance optimization
                exp_mean = (mdn_params["pi"] * mdn_params["mu"]).sum(dim=-1)
                t_f = tgt.float()
                if t_f.ndim == exp_mean.ndim - 1:
                    t_f = t_f.unsqueeze(-1)
                span = 0.25 if hspec.ranges is None else max(1e-4, float(hspec.ranges[0][1] - hspec.ranges[0][0]))
                per_s = F.smooth_l1_loss(exp_mean / span, t_f / span, beta=0.05, reduction="none").reshape(x_batch.shape[0], -1).mean(dim=-1)
            else:
                # Scale-balanced MDN NLL (shifted slightly so loss stays nicely O(1) alongside classification)
                raw_nll = mdn_nll_loss(
                    mdn_params,
                    tgt,
                    entropy_reg=hmod.entropy_reg,
                    mean_huber_weight=0.5,
                )
                per_s = raw_nll * 0.25
        else:
            # Scale-normalized continuous loss (fixes v2.1 multi-head gradient starvation on small-scale targets!)
            pred = outs[hname]
            if hspec.kind == "continuous" and hspec.ranges is not None:
                if head_bounds_cache is not None and hname in head_bounds_cache:
                    lo, span = head_bounds_cache[hname]
                else:
                    bounds = torch.tensor(hspec.ranges, dtype=pred.dtype, device=pred.device)
                    lo = bounds[:, 0]
                    span = torch.clamp(bounds[:, 1] - bounds[:, 0], min=1e-6)
                t_f = tgt.float()
                if t_f.ndim == pred.ndim - 1 and pred.shape[-1] == 1:
                    t_f = t_f.unsqueeze(-1)
                p_n = (pred - lo) / span
                t_n = (t_f - lo) / span
                per_s = F.smooth_l1_loss(p_n, t_n, beta=0.08, reduction="none").reshape(x_batch.shape[0], -1).mean(dim=-1) * 4.0
            elif hspec.kind == "categorical":
                per_s = F.cross_entropy(pred, tgt.long().reshape(-1), reduction="none")
            elif hspec.kind in {"binary", "multi_binary"}:
                t_f = tgt.float()
                if t_f.ndim == pred.ndim - 1:
                    t_f = t_f.unsqueeze(-1)
                per_s = F.binary_cross_entropy_with_logits(pred, t_f, reduction="none").reshape(x_batch.shape[0], -1).mean(dim=-1)
            else:
                t_f = tgt.float()
                per_s = F.huber_loss(pred, t_f, delta=1.0, reduction="none").reshape(x_batch.shape[0], -1).mean(dim=-1)

        if not return_parts:
            total_per_sample = total_per_sample + hw * per_s
        else:
            parts[hname] = float(per_s.mean().detach().item())
            total_per_sample = total_per_sample + hw * per_s

    # Auxiliary leaf supervision (prevents lazy-expert collapse on low-SNR financial data!)
    if aux_outs:
        aux_total = torch.zeros_like(total_per_sample)
        for lid, aux_pred in aux_outs.items():
            # Route volatility leaf aux -> risk_vol if available, else fwd_return
            if "vol" in lid and "risk_vol" in y_batch:
                t_aux = y_batch["risk_vol"].float() / 0.15
                p_aux = torch.sigmoid(aux_pred)
            elif "fwd_return" in y_batch:
                t_aux = y_batch["fwd_return"].float() / 0.25
                p_aux = torch.tanh(aux_pred)
            else:
                first_k = next(iter(y_batch))
                t_aux = y_batch[first_k].float().reshape(x_batch.shape[0], -1)[:, :1]
                p_aux = aux_pred
            if t_aux.ndim == 1:
                t_aux = t_aux.unsqueeze(-1)
            aux_l = F.smooth_l1_loss(p_aux, t_aux, beta=0.1, reduction="none").mean(dim=-1)
            aux_total = aux_total + 0.15 * aux_l
        total_per_sample = total_per_sample + aux_total
        if return_parts:
            parts["aux_leaves"] = float(aux_total.mean().detach().item())

    # PonderNet adaptive halting KL regularization across any looped v3.1 modules
    ponder_kl = model.collect_ponder_kl()
    if ponder_kl is not None:
        total_per_sample = total_per_sample + ponder_kl
        if return_parts:
            parts["ponder_kl"] = float(ponder_kl.mean().detach().item())

    # Optional multi-horizon (1d/3d/5d/10d) auxiliary world-model target supervision on trunk
    if mh_head is not None and mh_target is not None and mh_weight > 0.0:
        mh_pred = mh_head(trunk)
        h_dim = mh_target.shape[-1]
        # Horizon volatility scales (~1d=0.04, 3d=0.07, 5d=0.10, 10d=0.14)
        scales = torch.tensor([0.04, 0.07, 0.10, 0.14][:h_dim], dtype=mh_pred.dtype, device=mh_pred.device)
        if len(scales) < h_dim:
            scales = torch.cat([scales, torch.full((h_dim - len(scales),), 0.15, dtype=mh_pred.dtype, device=mh_pred.device)])
        mh_l = F.smooth_l1_loss(mh_pred / scales, mh_target.float() / scales, beta=0.5, reduction="none").mean(dim=-1)
        total_per_sample = total_per_sample + float(mh_weight) * mh_l
        if return_parts:
            parts["multi_horizon"] = float(mh_l.mean().detach().item())

    # Optional Teacher -> Student Feature + Response Distillation
    if teacher_model is not None and distill_alpha > 0.0:
        teacher_model.eval()
        with torch.no_grad():
            t_trunk, _ = _extract_repr_and_dim(teacher_model, x_batch)
            t_out = teacher_model(x_batch)
        kd_loss = torch.zeros_like(total_per_sample)
        for hname in model.spec.head_names:
            if hname in t_out and model.head_modes[hname] == "evidential":
                k_dim = model.spec.resolved_heads[hname].dim
                t_probs = t_out[hname][:, :k_dim].clamp(1e-5, 1.0)
                t_probs = t_probs / t_probs.sum(dim=-1, keepdim=True)
                s_probs = outs[hname]["probs"].clamp(1e-5, 1.0)
                kd_loss = kd_loss + (t_probs * (torch.log(t_probs) - torch.log(s_probs))).sum(dim=-1)
        if feat_proj is not None and feat_distill_weight > 0.0:
            kd_loss = kd_loss + feat_distill_weight * F.mse_loss(feat_proj(trunk), t_trunk, reduction="none").mean(dim=-1)
        total_per_sample = (1.0 - distill_alpha) * total_per_sample + distill_alpha * kd_loss
        if return_parts:
            parts["distill"] = float(kd_loss.mean().detach().item())

    if sample_weight is not None:
        w = sample_weight.reshape(-1).to(dtype=total_per_sample.dtype, device=total_per_sample.device)
        w = w / torch.clamp(w.mean(), min=1e-6)
        scalar_loss = (total_per_sample * w).mean()
    else:
        scalar_loss = total_per_sample.mean()

    # Sparse MoE load-balancing auxiliary loss (scalar)
    moe_aux = model.collect_moe_aux_loss()
    if moe_aux is not None:
        scalar_loss = scalar_loss + moe_aux
        if return_parts:
            parts["moe_aux"] = float(moe_aux.detach().item())

    # Optional Differentiable Cross-Sectional Rank / IC Loss (boosts Daily CS-IC directly on Stage 1 trunk!)
    if batch_day_ids is not None and cs_rank_weight > 0.0 and "fwd_return" in y_batch:
        cs_terms: list[torch.Tensor] = []
        y_ret = y_batch["fwd_return"].reshape(-1)
        if "action" in outs:
            if model.head_modes.get("action") == "evidential":
                pr = outs["action"]["probs"]
            else:
                pr = torch.softmax(outs["action"], dim=-1)
            if pr.shape[-1] >= 3:
                cs_terms.append(_compute_cs_rank_ic_loss(pr[:, 2] - pr[:, 0], y_ret, batch_day_ids))
        if "fwd_return" in outs and model.head_modes.get("fwd_return", "").startswith("mdn_"):
            mdn_p = outs["fwd_return"]
            mdn_mu = (mdn_p["pi"] * mdn_p["mu"]).sum(dim=-1).reshape(-1)
            cs_terms.append(_compute_cs_rank_ic_loss(mdn_mu, y_ret, batch_day_ids))
        if cs_terms:
            cs_l = sum(cs_terms) / float(len(cs_terms))
            scalar_loss = scalar_loss + float(cs_rank_weight) * cs_l
            if return_parts:
                parts["cs_rank"] = float(cs_l.detach().item())

    return scalar_loss, parts


def train_hierarchical_v3(
    spec: ModelSpec,
    dataset: StandardDataset,
    tspec: TrainSpec,
    *,
    pretrain_spec: PretrainSpec | None = None,
    pretrained_state: dict[str, torch.Tensor] | None = None,
    teacher_model: nn.Module | None = None,
    verbose: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    run_label: str = "v3",
    warmup_epochs: int = 0,
    train_sample_weights: np.ndarray | None = None,
    grad_accum_steps: int = 1,
    head_weight_overrides: dict[str, float] | None = None,
    multi_horizon_targets: np.ndarray | None = None,
    multi_horizon_weight: float = 0.0,
    train_day_ids: np.ndarray | None = None,
    cs_rank_weight: float = 0.0,
    train_domain_ids: np.ndarray | None = None,
    stratify_domains: bool = False,
    within_domain_cs_rank: bool = False,
    lr_schedule: str = "cosine",
    wsd_stable_frac: float = 0.30,
    mdn_warmup_epochs: int | None = None,
) -> tuple[HierarchicalMultiExpertNet, ModelSpec, dict[str, Any]]:
    """Train a v3 ``HierarchicalMultiExpertNet`` end-to-end with optional SSL pretrain, LoRA merge & distillation."""
    has_val = dataset.split is not None and bool(np.any(dataset.split == "val"))
    if dataset.split is not None:
        tr_ds = dataset.get_split("train")
        va_ds = dataset.get_split("val") if has_val else None
    else:
        tr_ds = dataset
        va_ds = None

    if va_ds is None:
        rng = np.random.default_rng(tspec.seed)
        perm = rng.permutation(tr_ds.n_samples)
        n_val = max(1, int(round(tr_ds.n_samples * tspec.val_fraction)))
        va_ds = tr_ds.subset(perm[:n_val])
        tr_ds = tr_ds.subset(perm[n_val:])

    fitted_spec = _fit_v3_preprocess_stats(tr_ds.X, spec)
    dev = torch.device(tspec.device)
    use_bf16_cnn = False
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        # Note: keep cudnn.benchmark=False so variable trailing/val batch sizes never trigger 30s+ autotune stalls!
        torch.backends.cudnn.benchmark = False
        use_bf16_cnn = bool(torch.cuda.is_bf16_supported())
    torch.manual_seed(tspec.seed)
    model = HierarchicalMultiExpertNet(fitted_spec).to(dev)
    model._selective_bf16_cnn = False

    pretrain_report: dict[str, Any] | None = None
    if pretrained_state is not None:
        model.load_state_dict(pretrained_state, strict=False)
    elif pretrain_spec is not None and pretrain_spec.epochs > 0:
        pretrain_report = pretrain_masked_blocks(model, tr_ds.X, pretrain_spec, device=tspec.device, verbose=verbose)

    lora_count = 0
    if pretrain_spec is not None and pretrain_spec.use_lora:
        lora_count = inject_lora(
            model,
            rank=pretrain_spec.lora_rank,
            alpha=pretrain_spec.lora_alpha,
            dropout=pretrain_spec.lora_dropout,
            skip_prefixes=("head_modules", "aux_heads"),
        )
        model.to(dev)
        # Keep output heads + convergence gates trainable alongside LoRA adapters
        for p in model.head_modules.parameters():
            p.requires_grad = True
        for p in model.aux_heads.parameters():
            p.requires_grad = True

    feat_proj: nn.Module | None = None
    if teacher_model is not None and pretrain_spec is not None and pretrain_spec.feature_distill_weight > 0.0:
        teacher_model.to(dev)
        with torch.no_grad():
            _, t_dim = _extract_repr_and_dim(teacher_model, torch.as_tensor(tr_ds.X[:2], dtype=torch.float32, device=dev))
        feat_proj = (nn.Linear(model.trunk_dim, t_dim) if model.trunk_dim != t_dim else nn.Identity()).to(dev)

    # Optional multi-horizon auxiliary trunk head (training-only; keeps exported ONNX 100% standard!)
    mh_head: nn.Module | None = None
    mht: torch.Tensor | None = None
    if multi_horizon_targets is not None and multi_horizon_weight > 0.0:
        mh_arr = np.asarray(multi_horizon_targets, dtype=np.float32)
        if mh_arr.ndim == 1:
            mh_arr = mh_arr[:, None]
        if len(mh_arr) != tr_ds.n_samples:
            raise ValueError(f"multi_horizon_targets len {len(mh_arr)} != train rows {tr_ds.n_samples}")
        mh_head = nn.Linear(model.trunk_dim, int(mh_arr.shape[1])).to(dev)
        mht = torch.as_tensor(mh_arr, dtype=torch.float32)

    dom_arr: np.ndarray | None = None
    if train_domain_ids is not None:
        dom_arr = np.asarray(train_domain_ids, dtype=np.int64).reshape(-1)
        if len(dom_arr) != tr_ds.n_samples:
            raise ValueError(f"train_domain_ids len {len(dom_arr)} != train rows {tr_ds.n_samples}")

    day_t: torch.Tensor | None = None
    day_groups: list[np.ndarray] | None = None
    d_arr: np.ndarray | None = None
    if train_day_ids is not None:
        d_arr = np.asarray(train_day_ids, dtype=np.int64).reshape(-1)
        if len(d_arr) != tr_ds.n_samples:
            raise ValueError(f"train_day_ids len {len(d_arr)} != train rows {tr_ds.n_samples}")
        if cs_rank_weight > 0.0:
            if within_domain_cs_rank and dom_arr is not None:
                dom_stride = max(16, int(dom_arr.max()) + 1) if len(dom_arr) > 0 else 16
                cs_group_arr = d_arr * dom_stride + dom_arr
                day_t = torch.as_tensor(cs_group_arr, dtype=torch.long)
            else:
                day_t = torch.as_tensor(d_arr, dtype=torch.long)
            # Pre-group row indices by calendar day so mini-batches contain intact cross-sections!
            d_order = np.argsort(d_arr, kind="stable")
            _, splits_d = np.unique(d_arr[d_order], return_index=True)
            day_groups = np.split(d_order, splits_d[1:])

    # Domain-Stratified Day-Grouped mini-batch builder (guarantees every domain receives balanced gradients every step!)
    stratified_dom_buckets: list[tuple[int, list[np.ndarray] | None, np.ndarray]] | None = None
    if stratify_domains and dom_arr is not None:
        uniq_doms = np.unique(dom_arr)
        if len(uniq_doms) >= 2:
            stratified_dom_buckets = []
            for d_val in uniq_doms:
                d_idx_all = np.flatnonzero(dom_arr == d_val)
                if d_arr is not None:
                    sub_days = d_arr[d_idx_all]
                    sub_order = np.argsort(sub_days, kind="stable")
                    sorted_idx = d_idx_all[sub_order]
                    _, sub_splits = np.unique(sub_days[sub_order], return_index=True)
                    sub_groups = np.split(sorted_idx, sub_splits[1:])
                    stratified_dom_buckets.append((int(d_val), sub_groups, d_idx_all))
                else:
                    stratified_dom_buckets.append((int(d_val), None, d_idx_all))

    # Pure-BF16 CNN with exact FP32 master weights for AdamW: eliminates 42+ autocast FP32<->BF16 casts
    # inside GroupNorm/SiLU/CBAM, slashes activation VRAM ~3x, and keeps full 32-bit optimizer precision!
    cnn_leaf_ids = [str(lf["id"]) for lf in model.leaf_order if lf["kind"] == "bidir_cnn"]
    cnn_bf16_params: list[nn.Parameter] = []
    cnn_fp32_masters: list[nn.Parameter] = []
    if use_bf16_cnn and cnn_leaf_ids and lora_count == 0:
        model._selective_bf16_cnn = True
        for lid in cnn_leaf_ids:
            model.leaf_modules[lid].to(dtype=torch.bfloat16)
        cnn_param_ids: set[int] = set()
        for lid in cnn_leaf_ids:
            for p in model.leaf_modules[lid].parameters():
                if p.requires_grad:
                    cnn_param_ids.add(id(p))
                    cnn_bf16_params.append(p)
                    cnn_fp32_masters.append(nn.Parameter(p.detach().float().clone()))
        trainable_params = cnn_fp32_masters + [
            p for p in model.parameters() if p.requires_grad and id(p) not in cnn_param_ids
        ]
    else:
        use_bf16_cnn = False
        trainable_params = [p for p in model.parameters() if p.requires_grad]
    if feat_proj is not None:
        trainable_params += list(feat_proj.parameters())
    if mh_head is not None:
        trainable_params += list(mh_head.parameters())

    wd = tspec.weight_decay if tspec.weight_decay > 0 else float(fitted_spec.l2)
    opt_extra: dict[str, Any] = {}
    if dev.type == "cuda":
        opt_extra["fused"] = True
    try:
        opt = (
            torch.optim.AdamW(trainable_params, lr=tspec.lr, weight_decay=wd, **opt_extra)
            if tspec.optimizer == "adamw"
            else torch.optim.Adam(trainable_params, lr=tspec.lr, weight_decay=wd, **opt_extra)
        )
    except Exception:
        opt = (
            torch.optim.AdamW(trainable_params, lr=tspec.lr, weight_decay=wd)
            if tspec.optimizer == "adamw"
            else torch.optim.Adam(trainable_params, lr=tspec.lr, weight_decay=wd)
        )
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, tspec.epochs), eta_min=tspec.min_lr)
        if tspec.scheduler == "cosine"
        else None
    )

    # Pre-cache continuous head range bounds once on device (eliminates per-batch H2D allocations)
    head_bounds_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for hname, hspec in fitted_spec.resolved_heads.items():
        if hspec.kind == "continuous" and hspec.ranges is not None and model.head_modes.get(hname) == "standard":
            b_t = torch.tensor(hspec.ranges, dtype=torch.float32, device=dev)
            head_bounds_cache[hname] = (b_t[:, 0], torch.clamp(b_t[:, 1] - b_t[:, 0], min=1e-6))

    # Keep datasets GPU-resident whenever they fit comfortably (FP32 <= 900MB, or FP16 <= 1.2GB);
    # automatically fall back to pinned CPU mini-batch streaming for huge datasets!
    xt = torch.as_tensor(tr_ds.X, dtype=torch.float32)
    xv = torch.as_tensor(va_ds.X, dtype=torch.float32)
    yt_raw = tr_ds.y if isinstance(tr_ds.y, dict) else {fitted_spec.head_names[0]: tr_ds.y}
    yv_raw = va_ds.y if isinstance(va_ds.y, dict) else {fitted_spec.head_names[0]: va_ds.y}
    yt = {k: torch.as_tensor(v) for k, v in yt_raw.items()}
    yv = {k: torch.as_tensor(v) for k, v in yv_raw.items()}
    wt: torch.Tensor | None = None
    if train_sample_weights is not None:
        wt_arr = np.asarray(train_sample_weights, dtype=np.float32).reshape(-1)
        if len(wt_arr) != len(xt):
            raise ValueError(f"train_sample_weights len {len(wt_arr)} != train rows {len(xt)}")
        wt = torch.as_tensor(wt_arr, dtype=torch.float32)
    total_x_bytes_fp32 = (xt.numel() + xv.numel()) * 4
    gpu_resident = dev.type == "cuda" and (total_x_bytes_fp32 <= 900_000_000)
    gpu_resident_fp16 = False
    if (not gpu_resident) and dev.type == "cuda" and ((xt.numel() + xv.numel()) * 2 <= 1_200_000_000):
        gpu_resident = True
        gpu_resident_fp16 = True
    if gpu_resident:
        x_store_dtype = torch.float16 if gpu_resident_fp16 else torch.float32
        xt = xt.to(device=dev, dtype=x_store_dtype)
        xv = xv.to(device=dev, dtype=x_store_dtype)
        yt = {k: v.to(dev) for k, v in yt.items()}
        yv = {k: v.to(dev) for k, v in yv.items()}
        if wt is not None:
            wt = wt.to(dev)
        if mht is not None:
            mht = mht.to(dev)
        if day_t is not None:
            day_t = day_t.to(dev)
    elif dev.type == "cuda":
        xt = xt.pin_memory()
        xv = xv.pin_memory()

    gen = torch.Generator().manual_seed(tspec.seed)
    ema_model = copy.deepcopy(model).to(dev) if tspec.ema_decay > 0.0 else None
    if ema_model is not None:
        ema_model._selective_bf16_cnn = use_bf16_cnn
    # Keep EMA updates in exact FP32 for BF16 CNN params so small (1 - ema_decay) steps never underflow BF16 ULP!
    ema_cnn_bf16_params: list[nn.Parameter] = []
    ema_cnn_fp32_masters: list[nn.Parameter] = []
    ema_fp32_params: list[nn.Parameter] = []
    cur_fp32_params: list[nn.Parameter] = []
    if ema_model is not None:
        if cnn_bf16_params:
            ema_cnn_ids: set[int] = set()
            for lid in cnn_leaf_ids:
                for p in ema_model.leaf_modules[lid].parameters():
                    ema_cnn_ids.add(id(p))
                    ema_cnn_bf16_params.append(p)
                    ema_cnn_fp32_masters.append(nn.Parameter(p.detach().float().clone(), requires_grad=False))
            cur_non_cnn = [p for p in model.parameters() if id(p) not in cnn_param_ids]
            ema_non_cnn = [p for p in ema_model.parameters() if id(p) not in ema_cnn_ids]
            ema_fp32_params = ema_cnn_fp32_masters + ema_non_cnn
            cur_fp32_params = cnn_fp32_masters + cur_non_cnn
        else:
            ema_fp32_params = list(ema_model.parameters())
            cur_fp32_params = list(model.parameters())
    best_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history: list[dict[str, Any]] = []
    n_tr = len(xt)

    mdn_warmup = (
        int(mdn_warmup_epochs)
        if (mdn_warmup_epochs is not None and int(mdn_warmup_epochs) >= 0)
        else min(3, max(0, tspec.epochs // 6))
    )
    d_alpha = pretrain_spec.distill_alpha if pretrain_spec is not None else 0.0
    d_temp = pretrain_spec.distill_temp if pretrain_spec is not None else 2.0
    d_feat = pretrain_spec.feature_distill_weight if pretrain_spec is not None else 0.0
    accum = max(1, int(grad_accum_steps))
    steps_per_epoch = max(1, (n_tr + tspec.batch_size - 1) // tspec.batch_size)
    total_steps = steps_per_epoch * tspec.epochs
    warmup_steps = max(0, int(warmup_epochs) * steps_per_epoch)
    stable_steps = (
        int(round(max(0.0, min(0.75, float(wsd_stable_frac))) * max(1, total_steps - warmup_steps)))
        if str(lr_schedule) == "wsd"
        else 0
    )
    decay_start_step = warmup_steps + stable_steps
    min_lr_eff = float(tspec.min_lr) if tspec.min_lr > 0 else float(tspec.lr) * 0.05
    use_step_cosine = (warmup_steps > 0 and tspec.scheduler == "cosine") or (str(lr_schedule) == "wsd")
    if use_step_cosine:
        sched = None
    global_step = 0
    t_train_start = time.perf_counter()

    for epoch in range(1, tspec.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        batch_index_list: list[torch.Tensor] | None = None
        if stratified_dom_buckets is not None:
            # Build Domain-Stratified Day-Grouped mini-batches: every step draws ~batch_size // D from EACH domain!
            n_dom_u = len(stratified_dom_buckets)
            bs_eff = max(n_dom_u, int(tspec.batch_size))
            base_q = bs_eff // n_dom_u
            rem_q = bs_eff % n_dom_u
            quotas = [base_q + (1 if i < rem_q else 0) for i in range(n_dom_u)]
            dom_streams: list[np.ndarray] = []
            for i_dom, (_, sub_groups, d_idx_all) in enumerate(stratified_dom_buckets):
                need = steps_per_epoch * quotas[i_dom]
                chunks_s: list[np.ndarray] = []
                got = 0
                while got < need:
                    if sub_groups is not None:
                        gp = torch.randperm(len(sub_groups), generator=gen).tolist()
                        part = np.concatenate([sub_groups[g_i] for g_i in gp], axis=0)
                    else:
                        rp = torch.randperm(len(d_idx_all), generator=gen).numpy()
                        part = d_idx_all[rp]
                    chunks_s.append(part)
                    got += len(part)
                dom_streams.append(np.concatenate(chunks_s, axis=0)[:need])
            batch_index_list = []
            for bi in range(steps_per_epoch):
                b_parts = [
                    dom_streams[i_dom][bi * quotas[i_dom] : (bi + 1) * quotas[i_dom]]
                    for i_dom in range(n_dom_u)
                ]
                b_np = np.concatenate(b_parts, axis=0)
                batch_index_list.append(torch.as_tensor(b_np, dtype=torch.long, device=dev if gpu_resident else None))
            perm = None
        elif day_groups is not None:
            # Shuffle whole calendar days so every mini-batch preserves full cross-sections for CS-Rank IC!
            day_perm = torch.randperm(len(day_groups), generator=gen).tolist()
            perm_np = np.concatenate([day_groups[di] for di in day_perm], axis=0)
            perm = torch.as_tensor(perm_np, dtype=torch.long, device=dev if gpu_resident else None)
        else:
            perm = torch.randperm(n_tr, generator=gen)
            if gpu_resident:
                perm = perm.to(dev)
        tr_loss_gpu = torch.zeros((), dtype=torch.float32, device=dev)
        tr_seen = 0
        opt.zero_grad(set_to_none=True)
        for p_b in cnn_bf16_params:
            p_b.grad = None
        epoch_iter = (
            enumerate(batch_index_list, start=1)
            if batch_index_list is not None
            else (
                (step_i, perm[start : start + tspec.batch_size])
                for step_i, start in enumerate(range(0, n_tr, tspec.batch_size), start=1)
            )
        )
        lr_now = float(tspec.lr)
        for step_in_ep, b_idx in epoch_iter:
            if use_step_cosine:
                if warmup_steps > 0 and global_step < warmup_steps:
                    lr_now = float(tspec.lr) * (0.1 + 0.9 * (global_step + 1) / float(warmup_steps))
                elif str(lr_schedule) == "wsd" and global_step < decay_start_step:
                    lr_now = float(tspec.lr)
                else:
                    prog = (global_step - decay_start_step) / float(max(1, total_steps - decay_start_step))
                    lr_now = min_lr_eff + 0.5 * (float(tspec.lr) - min_lr_eff) * (1.0 + float(np.cos(np.pi * min(1.0, prog))))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
            if gpu_resident:
                xb_dev = xt[b_idx].float() if gpu_resident_fp16 else xt[b_idx]
                yb_dev = {k: v[b_idx] for k, v in yt.items()}
                wb_dev = wt[b_idx] if wt is not None else None
                mhb_dev = mht[b_idx] if mht is not None else None
                db_dev = day_t[b_idx] if day_t is not None else None
            else:
                xb_dev = xt[b_idx].to(dev, non_blocking=True)
                yb_dev = {k: v[b_idx].to(dev, non_blocking=True) for k, v in yt.items()}
                wb_dev = wt[b_idx].to(dev, non_blocking=True) if wt is not None else None
                mhb_dev = mht[b_idx].to(dev, non_blocking=True) if mht is not None else None
                db_dev = day_t[b_idx].to(dev, non_blocking=True) if day_t is not None else None
            loss, _ = _compute_v3_batch_loss(
                model,
                xb_dev,
                yb_dev,
                epoch=epoch,
                total_epochs=tspec.epochs,
                mdn_warmup_epochs=mdn_warmup,
                teacher_model=teacher_model,
                distill_alpha=d_alpha,
                distill_temp=d_temp,
                feat_proj=feat_proj,
                feat_distill_weight=d_feat,
                sample_weight=wb_dev,
                head_bounds_cache=head_bounds_cache,
                head_weight_overrides=head_weight_overrides,
                mh_head=mh_head,
                mh_target=mhb_dev,
                mh_weight=multi_horizon_weight,
                batch_day_ids=db_dev,
                cs_rank_weight=cs_rank_weight,
            )
            (loss / float(accum)).backward()
            if (step_in_ep % accum == 0) or (step_in_ep == steps_per_epoch):
                if cnn_bf16_params:
                    for p_m, p_b in zip(cnn_fp32_masters, cnn_bf16_params):
                        p_m.grad = p_b.grad.float() if p_b.grad is not None else None
                        p_b.grad = None
                clip = tspec.grad_clip if (tspec.grad_clip is not None and tspec.grad_clip > 0) else 1.0
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(clip))
                opt.step()
                opt.zero_grad(set_to_none=True)
                if cnn_bf16_params:
                    with torch.no_grad():
                        torch._foreach_copy_(cnn_bf16_params, cnn_fp32_masters)
                if ema_model is not None:
                    with torch.no_grad():
                        if hasattr(torch, "_foreach_mul_") and len(ema_fp32_params) > 0:
                            torch._foreach_mul_(ema_fp32_params, tspec.ema_decay)
                            torch._foreach_add_(ema_fp32_params, cur_fp32_params, alpha=1.0 - tspec.ema_decay)
                        else:
                            for p_ema, p_cur in zip(ema_fp32_params, cur_fp32_params):
                                p_ema.mul_(tspec.ema_decay).add_(p_cur, alpha=1.0 - tspec.ema_decay)
            tr_loss_gpu = tr_loss_gpu + loss.detach() * float(len(b_idx))
            tr_seen += int(len(b_idx))
            global_step += 1
            if progress_callback is not None and (step_in_ep == steps_per_epoch or step_in_ep % max(1, steps_per_epoch // 2) == 0):
                loss_val = float(loss.detach().item())
                elapsed = time.perf_counter() - t_train_start
                eta = elapsed * max(0, total_steps - global_step) / max(1, global_step)
                progress_callback(
                    {
                        "event": "step",
                        "run_label": run_label,
                        "epoch": epoch,
                        "total_epochs": tspec.epochs,
                        "step": global_step,
                        "total_steps": total_steps,
                        "step_in_epoch": step_in_ep,
                        "steps_per_epoch": steps_per_epoch,
                        "pct": round(100.0 * global_step / max(1, total_steps), 1),
                        "batch_loss": round(loss_val, 5),
                        "elapsed_sec": round(elapsed, 1),
                        "eta_sec": round(eta, 1),
                    }
                )
        tr_sum = float(tr_loss_gpu.item())

        if sched is not None:
            sched.step()

        eval_net = ema_model if ema_model is not None else model
        if ema_model is not None and ema_cnn_bf16_params:
            with torch.no_grad():
                torch._foreach_copy_(ema_cnn_bf16_params, ema_cnn_fp32_masters)
        eval_net.eval()
        with torch.no_grad():
            val_loss_gpu = torch.zeros((), dtype=torch.float32, device=dev)
            vbs = max(1024, tspec.batch_size)
            for v_start in range(0, len(xv), vbs):
                v_sl = slice(v_start, v_start + vbs)
                if gpu_resident:
                    xv_b = xv[v_sl].float() if gpu_resident_fp16 else xv[v_sl]
                else:
                    xv_b = xv[v_sl].to(dev, non_blocking=True)
                yv_b = (
                    {k: v[v_sl] for k, v in yv.items()}
                    if gpu_resident
                    else {k: v[v_sl].to(dev, non_blocking=True) for k, v in yv.items()}
                )
                vl, _ = _compute_v3_batch_loss(
                    eval_net,
                    xv_b,
                    yv_b,
                    epoch=max(epoch, mdn_warmup + 1),
                    total_epochs=tspec.epochs,
                    mdn_warmup_epochs=mdn_warmup,
                    head_bounds_cache=head_bounds_cache,
                )
                val_loss_gpu = val_loss_gpu + vl.detach() * float(len(xv_b))
            val_loss = float(val_loss_gpu.item()) / max(1, len(xv))

        ep_sec = time.perf_counter() - t_ep
        elapsed_tot = time.perf_counter() - t_train_start
        eta_tot = elapsed_tot * max(0, tspec.epochs - epoch) / max(1, epoch)
        ep_row = {
            "epoch": epoch,
            "total_epochs": tspec.epochs,
            "step": global_step,
            "total_steps": total_steps,
            "train_loss": round(tr_sum / max(1, tr_seen), 5),
            "val_loss": round(val_loss, 5),
            "epoch_sec": round(ep_sec, 1),
            "eta_sec": round(eta_tot, 1),
        }
        history.append(ep_row)
        if progress_callback is not None:
            progress_callback({"event": "epoch", "run_label": run_label, **ep_row})
        if verbose:
            print(
                f"  [{run_label}] ep {epoch:2d}/{tspec.epochs} step {global_step:4d}/{total_steps} "
                f"({100.0 * global_step / max(1, total_steps):5.1f}%) | "
                f"train={ep_row['train_loss']:.5f} val={ep_row['val_loss']:.5f} | "
                f"{ep_sec:.1f}s/ep ETA {eta_tot:.0f}s",
                flush=True,
            )

        def _snapshot_eval_fp32() -> dict[str, torch.Tensor]:
            sd = {k: v.detach().float().cpu().clone() for k, v in eval_net.state_dict().items()}
            if ema_model is not None and ema_cnn_bf16_params:
                # Overlay exact FP32 CNN EMA masters instead of rounded BF16 copies!
                idx_m = 0
                for lid in cnn_leaf_ids:
                    for pname, _ in ema_model.leaf_modules[lid].named_parameters():
                        sd[f"leaf_modules.{lid}.{pname}"] = ema_cnn_fp32_masters[idx_m].detach().cpu().clone()
                        idx_m += 1
            elif ema_model is None and cnn_bf16_params:
                idx_m = 0
                for lid in cnn_leaf_ids:
                    for pname, _ in model.leaf_modules[lid].named_parameters():
                        sd[f"leaf_modules.{lid}.{pname}"] = cnn_fp32_masters[idx_m].detach().cpu().clone()
                        idx_m += 1
            return sd

        if epoch >= max(tspec.min_epochs, mdn_warmup + 1):
            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_epoch = epoch
                best_state = _snapshot_eval_fp32()
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= tspec.patience:
                    break
        elif best_epoch == 0:
            best_state = _snapshot_eval_fp32()

    # Restore pure FP32 weights & inference mode for exact ONNX parity & CPU runtime!
    model.float()
    model._selective_bf16_cnn = False
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    # Merge LoRA adapters back into standard nn.Linear for 0% ONNX inference overhead!
    merged_lora = merge_lora_weights(model) if lora_count > 0 else 0
    model.eval()

    # Fit latent OOD density reference strictly on TRAIN representations (never touching val/gold!)
    has_evid = any(m == "evidential" for m in model.head_modes.values())
    if has_evid:
        with torch.no_grad():
            h_chunks: list[torch.Tensor] = []
            d_chunks: list[torch.Tensor] = []
            for start in range(0, len(xt), 1024):
                if gpu_resident:
                    xb = xt[start : start + 1024].float() if gpu_resident_fp16 else xt[start : start + 1024]
                else:
                    xb = xt[start : start + 1024].to(dev, non_blocking=True)
                tr_h, _ = model.encode_trunk(xb)
                h_chunks.append(tr_h.cpu())
                d_chunks.append(model.compute_input_norm_dist(xb).cpu())
            all_h_tr = torch.cat(h_chunks, dim=0)
            all_d_tr = torch.cat(d_chunks, dim=0)
            model.cpu()
            for hname, mode in model.head_modes.items():
                if mode == "evidential":
                    hmod = model.head_modules[hname]
                    assert isinstance(hmod, DensityAwareEvidentialHead)
                    hmod.fit_latent_density(all_h_tr, x_norm_dist_train=all_d_tr)
    else:
        model.cpu()
    if gpu_resident:
        del xt, xv, yt, yv
        if ema_model is not None:
            del ema_model
        torch.cuda.empty_cache()

    fitted_spec.param_count = model.count_parameters()
    model.spec = fitted_spec
    metrics: dict[str, Any] = {
        "schema_version": 3,
        "param_count": fitted_spec.param_count,
        "active_param_count": model.count_active_parameters(),
        "best_epoch": best_epoch,
        "best_val_loss": round(float(best_val), 6),
        "train_rows": int(tr_ds.n_samples),
        "val_rows": int(va_ds.n_samples),
        "lora_injected": lora_count,
        "lora_merged": merged_lora,
        "pretrain": pretrain_report,
        "routing_weights": model.get_routing_weights(),
        "loop_telemetry": model.get_loop_telemetry(),
        "moe_telemetry": model.get_moe_telemetry(),
        "macro_moe_telemetry": model.get_macro_moe_telemetry(),
        "history": history,
    }
    return model, fitted_spec, metrics
