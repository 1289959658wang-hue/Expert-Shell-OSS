"""Core v3.0 neural primitives for ``expert-shell`` (schema_version = 3).

All modules use ONLY standard PyTorch ops that export cleanly to ONNX opset 17
(``dynamo=False``) and run with zero PyTorch dependencies inside ``DecisionRunner``:

  1. ``LoRALinear`` + ``inject_lora`` / ``merge_lora_weights`` (0% inference overhead)
  2. ``CausalTCN`` (parallel dilated causal Conv1d training + explicit ``cache_in -> cache_out`` ONNX streaming)
  3. ``BidirMultiScaleCNN`` (positive Bottom-Up local->global + reverse Top-Down global->local
     attention-modulated multi-scale pyramid, configurable ``num_stages`` 2..6)
  4. ``CrossExpertAttentionConverge`` (Pre-LN Multi-Head Attention over expert tokens + dynamic
     gating weights + Modality Dropout + optional macro/FiLM conditioning)
  5. ``DensityAwareEvidentialHead`` (R-EDL + baked latent Mahalanobis/RBF OOD gate)
  6. ``HeavyTailMDNHead`` (Gaussian & heavy-tail Student-t MDN, Log-Sum-Exp NLL, variance floor,
     entropy regularization, plus pure-NumPy ``decode_mdn_numpy``)
  7. ``HierarchicalMultiExpertNet`` (executes ANY arbitrary v3 convergence DAG compiled from
     Expert Studio ``graph.json``, including both 3-way Domain Trees and Binary 2-to-1 Trees)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import PreLNResBlock, PreLNSwiGLUBlock, _activation


# ======================================================================
# 1. Zero-Overhead Mergeable LoRA (Hu et al., ICLR 2022)
# ======================================================================


class LoRALinear(nn.Module):
    """Low-Rank Adapter wrapping a frozen ``nn.Linear``; merges cleanly to zero inference overhead."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.lora_a = nn.Parameter(torch.empty((self.rank, base.in_features), dtype=base.weight.dtype))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, self.rank), dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b) * self.scaling
        return out + delta

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta_w = (self.lora_b @ self.lora_a) * self.scaling
        merged.weight.copy_(self.base.weight + delta_w)
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def inject_lora(
    module: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    min_dim: int = 16,
    skip_prefixes: tuple[str, ...] = ("heads", "single_head", "head"),
) -> int:
    """Replace eligible backbone ``nn.Linear`` layers with ``LoRALinear`` in place.

    Returns the number of injected LoRA adapters.
    """
    injected = 0
    for name, child in list(module.named_children()):
        if any(name.startswith(pref) for pref in skip_prefixes):
            continue
        if isinstance(child, nn.Linear):
            if min(child.in_features, child.out_features) >= min_dim:
                setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
                injected += 1
        elif not isinstance(child, LoRALinear):
            injected += inject_lora(
                child,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                min_dim=min_dim,
                skip_prefixes=skip_prefixes,
            )
    return injected


def merge_lora_weights(module: nn.Module) -> int:
    """Merge all ``LoRALinear`` layers back into standard ``nn.Linear`` (0% ONNX overhead)."""
    merged = 0
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            setattr(module, name, child.to_merged_linear())
            merged += 1
        else:
            merged += merge_lora_weights(child)
    return merged


# ======================================================================
# 2. Streaming Stateful Causal TCN (Dilated Causal Conv1d)
# ======================================================================


class CausalTCNBlock(nn.Module):
    """Single residual dilated causal Conv1d block supporting both sequence & streaming-cache modes."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.history_size = (self.kernel_size - 1) * self.dilation

        self.norm = nn.LayerNorm(self.channels)
        self.conv1 = nn.Conv1d(
            self.channels, self.channels, kernel_size=self.kernel_size, dilation=self.dilation
        )
        self.conv2 = nn.Conv1d(self.channels, self.channels, kernel_size=1)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward_seq(self, x_bct: torch.Tensor) -> torch.Tensor:
        """Parallel causal training on ``[B, C, T]`` with strict left-only padding."""
        h = self.norm(x_bct.transpose(1, 2)).transpose(1, 2)
        if self.history_size > 0:
            h_pad = F.pad(h, (self.history_size, 0))
        else:
            h_pad = h
        out = self.conv2(self.drop(F.silu(self.conv1(h_pad))))
        return x_bct + self.drop(out)

    def forward_step(self, x_bc1: torch.Tensor, cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """O(1) single-step streaming forward: ``x_bc1: [B, C, 1]``, ``cache: [B, C, history_size]``."""
        h = self.norm(x_bc1.transpose(1, 2)).transpose(1, 2)
        if self.history_size > 0:
            buf = torch.cat([cache, h], dim=2)  # [B, C, history_size + 1]
            new_cache = buf[:, :, 1:]
        else:
            buf = h
            new_cache = cache
        out = self.conv2(self.drop(F.silu(self.conv1(buf))))
        return x_bc1 + self.drop(out), new_cache


class CausalTCN(nn.Module):
    """Multi-layer dilated Causal TCN with unified flat streaming cache ``[B, C, total_history]``."""

    def __init__(
        self,
        in_dim: int,
        channels: int = 32,
        num_layers: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.channels = int(channels)
        self.num_layers = int(num_layers)
        self.kernel_size = int(kernel_size)

        self.in_proj = nn.Linear(self.in_dim, self.channels)
        self.blocks = nn.ModuleList(
            [
                CausalTCNBlock(
                    self.channels,
                    kernel_size=self.kernel_size,
                    dilation=2**i,
                    dropout=dropout,
                )
                for i in range(self.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.channels)
        self.history_slices: list[tuple[int, int]] = []
        off = 0
        for blk in self.blocks:
            self.history_slices.append((off, off + blk.history_size))
            off += blk.history_size
        self.total_history = off
        self.receptive_field = 1 + off

    def init_cache(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
        dev = device or next(self.parameters()).device
        return torch.zeros((batch_size, self.channels, max(1, self.total_history)), dtype=torch.float32, device=dev)

    def forward(
        self,
        x: torch.Tensor,
        cache_in: torch.Tensor | None = None,
        *,
        return_state: bool = False,
    ) -> Any:
        """Accepts ``[B, T, D]`` (sequence training) or ``[B, D]`` (single-step streaming)."""
        if x.ndim == 3 and cache_in is None and not return_state:
            h = self.in_proj(x).transpose(1, 2)  # [B, C, T]
            for blk in self.blocks:
                h = blk.forward_seq(h)
            return self.final_norm(h.transpose(1, 2))

        if x.ndim == 2:
            x_step = self.in_proj(x).unsqueeze(2)  # [B, C, 1]
            c_in = cache_in if cache_in is not None else self.init_cache(x.shape[0], device=x.device)
            new_caches: list[torch.Tensor] = []
            h = x_step
            for blk, (s0, s1) in zip(self.blocks, self.history_slices):
                h, nc = blk.forward_step(h, c_in[:, :, s0:s1])
                new_caches.append(nc)
            c_out = torch.cat(new_caches, dim=2) if new_caches else c_in
            out = self.final_norm(h.squeeze(2))
            if return_state or cache_in is not None:
                return out, c_out
            return out

        # 3D sequence with explicit state rollout (rare, mainly for parity tests)
        b, t_len, _ = x.shape
        c_cur = cache_in if cache_in is not None else self.init_cache(b, device=x.device)
        outs: list[torch.Tensor] = []
        for t in range(t_len):
            o_t, c_cur = self.forward(x[:, t, :], cache_in=c_cur, return_state=True)
            outs.append(o_t.unsqueeze(1))
        seq_out = torch.cat(outs, dim=1)
        return (seq_out, c_cur) if (return_state or cache_in is not None) else seq_out


# ======================================================================
# 3. Bidirectional Multi-Scale Attention 2D CNN (Local <-> Global)
# ======================================================================


class _SpatialChannelAttn(nn.Module):
    """Lightweight CBAM-style channel + spatial attention (100% standard ONNX ops)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        mid = max(8, channels // 4)
        self.ch_mlp = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(),
            nn.Linear(mid, channels),
        )
        self.sp_conv = nn.Conv2d(2, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel attention
        avg_c = x.mean(dim=(2, 3))
        max_c = x.amax(dim=(2, 3))
        ch_w = torch.sigmoid(self.ch_mlp(avg_c) + self.ch_mlp(max_c)).unsqueeze(-1).unsqueeze(-1)
        x = x * ch_w
        # Spatial attention
        avg_s = x.mean(dim=1, keepdim=True)
        max_s = x.amax(dim=1, keepdim=True)
        sp_w = torch.sigmoid(self.sp_conv(torch.cat([avg_s, max_s], dim=1)))
        return x * sp_w


class _ConvStage(nn.Module):
    """Residual 2D convolutional stage with optional downsampling & spatial attention."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        stride: int = 1,
        spatial_attention: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        gn_groups = min(8, out_ch)
        while out_ch % gn_groups != 0 and gn_groups > 1:
            gn_groups -= 1
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(gn_groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(gn_groups, out_ch)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )
        self.attn = _SpatialChannelAttn(out_ch) if spatial_attention else nn.Identity()
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        h = F.silu(h + self.skip(x))
        return self.attn(h)


class BidirMultiScaleCNN(nn.Module):
    """Universal Bidirectional Multi-Scale 2D CNN Visual Expert.

    - Positive path (Bottom-Up): fine local details -> multi-stage strided pyramid -> global structure
    - Reverse path (Top-Down, when ``bidirectional=True``): global context upsamples stage-by-stage,
      modulating local feature maps via learned Top-Down Spatial Attention Gates so the macro trend
      guides fine local attention!
    - Supports arbitrary ``num_stages`` in ``[2..6]`` and arbitrary ``base_channels`` for Scaling Law sweeps.
    """

    def __init__(
        self,
        in_channels: int = 5,
        grid_h: int = 32,
        grid_w: int = 48,
        *,
        num_stages: int = 4,
        base_channels: int = 20,
        bidirectional: bool = True,
        spatial_attention: bool = True,
        token_dim: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.num_stages = int(num_stages)
        self.base_channels = int(base_channels)
        self.bidirectional = bool(bidirectional)
        self.token_dim = int(token_dim)

        # Build positive bottom-up stages (local -> global)
        self.bu_stages = nn.ModuleList()
        self.stage_channels: list[int] = []
        prev_c = self.in_channels
        cur_h, cur_w = self.grid_h, self.grid_w
        for s in range(self.num_stages):
            c_out = min(256, self.base_channels * (2 ** min(s, 2)))
            stride = 1 if s == 0 else (2 if min(cur_h, cur_w) >= 4 else 1)
            self.bu_stages.append(
                _ConvStage(
                    prev_c,
                    c_out,
                    stride=stride,
                    spatial_attention=spatial_attention,
                    dropout=dropout * 0.5,
                )
            )
            self.stage_channels.append(c_out)
            prev_c = c_out
            if stride == 2:
                cur_h = (cur_h + 1) // 2
                cur_w = (cur_w + 1) // 2

        # Build reverse top-down attention modulation stages (global -> local)
        self.td_laterals = nn.ModuleList()
        self.td_gates = nn.ModuleList()
        self.td_refines = nn.ModuleList()
        if self.bidirectional:
            for s in range(self.num_stages - 1, 0, -1):
                c_hi = self.stage_channels[s]
                c_lo = self.stage_channels[s - 1]
                self.td_laterals.append(nn.Conv2d(c_hi, c_lo, kernel_size=1))
                self.td_gates.append(nn.Conv2d(c_hi, c_lo, kernel_size=1))
                self.td_refines.append(
                    _ConvStage(
                        c_lo,
                        c_lo,
                        stride=1,
                        spatial_attention=spatial_attention,
                        dropout=dropout * 0.5,
                    )
                )

        # Multi-scale global avg + max pooling across ALL stages (captures both local & global taps!)
        fused_c = 2 * sum(self.stage_channels) if self.bidirectional else 2 * self.stage_channels[-1]
        self.out_proj = nn.Sequential(
            nn.Linear(fused_c, self.token_dim),
            nn.LayerNorm(self.token_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Accepts ``[B, C, H, W]`` or flat ``[B, C*H*W]``; returns unified token ``[B, token_dim]``."""
        if x.ndim == 2:
            x_img = x.view(x.shape[0], self.in_channels, self.grid_h, self.grid_w)
        else:
            x_img = x

        # Positive path: local -> global
        bu_feats: list[torch.Tensor] = []
        h = x_img
        for stage in self.bu_stages:
            h = stage(h)
            bu_feats.append(h)

        if self.bidirectional:
            # Reverse path: global -> local attention-guided zoom-in
            td_feats: list[torch.Tensor | None] = [None] * self.num_stages
            td_feats[-1] = bu_feats[-1]
            cur = bu_feats[-1]
            for rev_i, s in enumerate(range(self.num_stages - 2, -1, -1)):
                target_f = bu_feats[s]
                up = F.interpolate(cur, size=(target_f.shape[2], target_f.shape[3]), mode="bilinear", align_corners=False)
                gate = torch.sigmoid(self.td_gates[rev_i](up))
                lat = self.td_laterals[rev_i](up)
                fused = target_f * (0.5 + gate) + lat
                cur = self.td_refines[rev_i](fused)
                td_feats[s] = cur

            pooled = []
            for feat in td_feats:
                assert feat is not None
                pooled.append(feat.mean(dim=(2, 3)))
                pooled.append(feat.amax(dim=(2, 3)))
            vec = torch.cat(pooled, dim=-1)
        else:
            top = bu_feats[-1]
            vec = torch.cat([top.mean(dim=(2, 3)), top.amax(dim=(2, 3))], dim=-1)

        return self.out_proj(vec)


# ======================================================================
# 4. Cross-Expert Attention & Dynamic Weight Convergence Layer
# ======================================================================


class _PreLNExpertAttnLayer(nn.Module):
    """Explicit QKV Pre-LN Multi-Head Self-Attention + FFN (100% ONNX opset 17 clean)."""

    def __init__(self, d_model: int, num_heads: int, ffn_mult: float = 2.0, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.attn_proj = nn.Linear(self.d_model, self.d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        d_ff = max(8, int(round(self.d_model * ffn_mult)))
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, self.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, M, D]
        b, m, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, m, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, M, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.drop(torch.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, m, d)
        x = x + self.drop(self.attn_proj(ctx))

        ff = self.ff2(self.drop(F.gelu(self.ff1(self.norm2(x)))))
        return x + self.drop(ff)


def _make_truncated_geometric_prior(max_steps: int, prior_p: float) -> torch.Tensor:
    """Normalized truncated geometric prior q_r proportional to (1 - p)^r * p over r=0..R-1."""
    r = int(max(1, max_steps))
    p = float(min(0.99, max(0.01, prior_p)))
    raw = torch.tensor([((1.0 - p) ** i) * p for i in range(r)], dtype=torch.float32)
    return raw / torch.clamp(raw.sum(), min=1e-8)


def _ponder_halting_combine(
    step_states: list[torch.Tensor],
    halt_logits: list[torch.Tensor],
    q_prior: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable PonderNet soft adaptive halting (100% static ONNX opset 17 compatible).

    Returns ``(combined_state, halt_probs [B, R], expected_steps [B], kl_per_sample [B])``.
    """
    r_max = len(step_states)
    if r_max == 1:
        b = step_states[0].shape[0]
        dev = step_states[0].device
        dt = step_states[0].dtype
        ones = torch.ones((b, 1), dtype=dt, device=dev)
        zeros = torch.zeros((b,), dtype=dt, device=dev)
        return step_states[0], ones, ones.squeeze(-1), zeros

    surv = torch.ones_like(halt_logits[0])
    probs_list: list[torch.Tensor] = []
    for i in range(r_max):
        if i < r_max - 1:
            lam = torch.clamp(torch.sigmoid(halt_logits[i]), 1e-4, 1.0 - 1e-4)
            p_i = surv * lam
            surv = surv * (1.0 - lam)
        else:
            p_i = surv
        probs_list.append(p_i)

    halt_probs = torch.cat(probs_list, dim=-1)  # [B, R]
    stacked = torch.stack(step_states, dim=1)  # [B, R, ...]
    w_shape = [halt_probs.shape[0], r_max] + [1] * (stacked.ndim - 2)
    combined = (stacked * halt_probs.view(*w_shape)).sum(dim=1)

    step_idx = torch.arange(1, r_max + 1, dtype=halt_probs.dtype, device=halt_probs.device)
    expected_steps = (halt_probs * step_idx.unsqueeze(0)).sum(dim=-1)

    p_safe = torch.clamp(halt_probs, min=1e-6)
    q_safe = torch.clamp(q_prior.to(dtype=halt_probs.dtype, device=halt_probs.device), min=1e-6).unsqueeze(0)
    kl = (p_safe * (torch.log(p_safe) - torch.log(q_safe))).sum(dim=-1)
    return combined, halt_probs, expected_steps, kl


class LoopedLatentReasoner(nn.Module):
    """Reusable Weight-Tied Adaptive R-Step Looped Latent Reasoner (Studio node: ``looped_reasoner``).

    Decouples effective reasoning depth (up to ``max_loop_steps``) from unique parameter count so
    capacity can be allocated to wider shared layers (``hidden_dim`` / ``ffn_mult``) without
    depth-vs-width imbalance or over-parameterization collapse.

    Stability pillars (Recurrent Depth / DEQ / PonderNet):
      1. Prelude -> Shared Wide Core (``core_layers`` of Pre-LN SwiGLU/ResMLP) -> Coda
      2. Input-Injection Anchor (``gated`` / ``add`` / ``none``) preventing signal washout
      3. Zero-init Per-Step AdaLN conditioning so the shared block distinguishes step r=1..R
      4. Differentiable PonderNet soft adaptive halting (100% static ONNX opset 17 compatible!)
    """

    def __init__(
        self,
        in_dims: list[int],
        *,
        hidden_dim: int = 128,
        out_dim: int = 128,
        core_layers: int = 1,
        max_loop_steps: int = 6,
        ffn_mult: float = 2.5,
        block_type: str = "swiglu_res",
        adaptive_halting: bool = True,
        ponder_prior: float = 0.25,
        ponder_kl_weight: float = 0.02,
        input_injection: str = "gated",
        dropout: float = 0.15,
        cond_dim: int = 0,
    ) -> None:
        super().__init__()
        self.in_dims = [int(d) for d in in_dims]
        self.total_in_dim = int(sum(self.in_dims))
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.core_layers = max(1, int(core_layers))
        self.max_loop_steps = max(1, int(max_loop_steps))
        self.block_type = str(block_type)
        self.adaptive_halting = bool(adaptive_halting) and self.max_loop_steps > 1
        self.ponder_prior = float(min(0.95, max(0.05, ponder_prior)))
        self.ponder_kl_weight = float(max(0.0, ponder_kl_weight))
        self.input_injection = str(input_injection)
        self.has_cond = int(cond_dim) > 0

        # Prelude: fuse upstream token(s)/trunk into wide working latent space x0
        self.prelude = nn.Sequential(
            nn.Linear(self.total_in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.cond_film = nn.Linear(int(cond_dim), 2 * self.hidden_dim) if self.has_cond else None
        if self.cond_film is not None:
            nn.init.zeros_(self.cond_film.weight)
            nn.init.zeros_(self.cond_film.bias)

        # Shared Wide Core (reused across all R loop steps!)
        ffn_dim = max(16, int(round(self.hidden_dim * float(ffn_mult))))
        self.core_blocks = nn.ModuleList(
            [
                PreLNSwiGLUBlock(self.hidden_dim, ffn_dim, dropout=dropout)
                if self.block_type == "swiglu_res"
                else PreLNResBlock(self.hidden_dim, ffn_dim, activation="gelu", dropout=dropout)
                for _ in range(self.core_layers)
            ]
        )

        # Per-step conditioning (zero-init AdaLN so step modulation starts cleanly at identity)
        if self.max_loop_steps > 1:
            self.step_emb = nn.Parameter(torch.randn(self.max_loop_steps, self.hidden_dim) * 0.02)
            self.step_adaln = nn.Linear(self.hidden_dim, 2 * self.hidden_dim)
            nn.init.zeros_(self.step_adaln.weight)
            nn.init.zeros_(self.step_adaln.bias)
            if self.input_injection == "gated":
                self.inj_gate: nn.Module | None = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
                nn.init.constant_(self.inj_gate.bias, -1.0)
                self.inj_scale: nn.Parameter | None = None
            elif self.input_injection == "add":
                self.inj_gate = None
                self.inj_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
            else:
                self.inj_gate = None
                self.inj_scale = None
        else:
            self.step_emb = None
            self.step_adaln = None
            self.inj_gate = None
            self.inj_scale = None

        # PonderNet soft adaptive halting head
        if self.adaptive_halting:
            self.halt_norm: nn.Module | None = nn.LayerNorm(self.hidden_dim)
            self.halt_head: nn.Linear | None = nn.Linear(self.hidden_dim, 1)
            nn.init.zeros_(self.halt_head.weight)
            init_bias = math.log(self.ponder_prior / (1.0 - self.ponder_prior))
            nn.init.constant_(self.halt_head.bias, init_bias)
            self.register_buffer(
                "ponder_q_prior",
                _make_truncated_geometric_prior(self.max_loop_steps, self.ponder_prior),
            )
        else:
            self.halt_norm = None
            self.halt_head = None

        # Coda projection -> output token/trunk
        self.post_norm = nn.LayerNorm(self.hidden_dim)
        self.coda = nn.Sequential(
            nn.Linear(self.hidden_dim, self.out_dim) if self.hidden_dim != self.out_dim else nn.Identity(),
            nn.LayerNorm(self.out_dim),
            nn.GELU(),
        )

        # Runtime telemetry (populated on every forward pass)
        self.last_ponder_kl: torch.Tensor | None = None
        self.last_expected_steps: torch.Tensor | None = None
        self.last_halt_probs: torch.Tensor | None = None

    def forward(
        self,
        tokens: list[torch.Tensor] | torch.Tensor,
        cond_token: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(tokens, torch.Tensor):
            x_in = tokens
        else:
            x_in = tokens[0] if len(tokens) == 1 else torch.cat(tokens, dim=-1)

        x0 = self.prelude(x_in)
        if self.has_cond and self.cond_film is not None and cond_token is not None:
            gamma, beta = torch.chunk(self.cond_film(cond_token), 2, dim=-1)
            x0 = x0 * (1.0 + 0.5 * torch.tanh(gamma)) + beta

        z = x0
        step_states: list[torch.Tensor] = []
        halt_logits: list[torch.Tensor] = []

        for r in range(self.max_loop_steps):
            if r > 0:
                if self.inj_gate is not None:
                    g = torch.sigmoid(self.inj_gate(torch.cat([z, x0], dim=-1)))
                    z = z + g * x0
                elif self.inj_scale is not None:
                    z = z + self.inj_scale * x0

            if self.step_emb is not None and self.step_adaln is not None:
                se = self.step_emb[r]
                sg, sb = torch.chunk(self.step_adaln(se), 2, dim=-1)
                z = z * (1.0 + 0.5 * torch.tanh(sg).unsqueeze(0)) + sb.unsqueeze(0)

            for blk in self.core_blocks:
                z = blk(z)

            if self.adaptive_halting and self.halt_norm is not None and self.halt_head is not None:
                step_states.append(z)
                halt_logits.append(self.halt_head(self.halt_norm(z)))

        if self.adaptive_halting:
            z_out, halt_probs, exp_steps, kl = _ponder_halting_combine(
                step_states, halt_logits, self.ponder_q_prior
            )
            self.last_ponder_kl = kl if self.training else None
            self.last_expected_steps = exp_steps.detach()
            self.last_halt_probs = halt_probs.detach()
        else:
            z_out = z
            self.last_ponder_kl = None
            self.last_expected_steps = torch.full(
                (z.shape[0],), float(self.max_loop_steps), dtype=z.dtype, device=z.device
            )
            self.last_halt_probs = None

        return self.coda(self.post_norm(z_out))


class _SparseMoESwiGLUBlock(nn.Module):
    """DeepSeekMoE-style 1 Shared + E Routed Sparse SwiGLU block with hard/hybrid/soft domain routing.

    Supports three routing regimes:
      - ``domain_routed``: hard domain isolation partitioning ``E`` experts equally across
        ``num_domains`` market mechanisms (mathematically ZERO cross-domain gradient leakage!).
      - ``hybrid_guided``: adds a learnable domain-prior logit bonus to own-domain experts while
        allowing cross-domain borrowing during global contagion regimes.
      - ``soft_topk``: pure learned DeepSeekMoE Top-K routing across all ``E`` experts.

    Execution automatically picks:
      - Static ONNX opset-17 ``TopK + Gather + BMM`` path during ONNX export or small batches
        (``B <= 8`` during eval) for true ``K/E`` sparse CPU latency.
      - Zero-copy Token-Grouped cuBLAS GEMM dispatch during training / large-batch eval so
        activation VRAM scales strictly with ``K`` (never ``B * K * D * 2F``!).
    """

    def __init__(
        self,
        dim: int,
        *,
        shared_ffn_dim: int,
        expert_ffn_dim: int,
        num_experts: int = 8,
        top_k: int = 2,
        routing_mode: str = "domain_routed",
        num_domains: int = 4,
        domain_prior_bias: float = 2.0,
        dropout: float = 0.15,
        residual_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.shared_ffn_dim = int(shared_ffn_dim)
        self.expert_ffn_dim = int(expert_ffn_dim)
        self.num_experts = max(2, int(num_experts))
        self.routing_mode = str(routing_mode)
        self.num_domains = max(1, int(num_domains))
        self.experts_per_domain = max(1, self.num_experts // self.num_domains)
        if self.routing_mode == "domain_routed":
            self.eff_top_k = max(1, min(int(top_k), self.experts_per_domain))
        else:
            self.eff_top_k = max(1, min(int(top_k), self.num_experts))

        # 1. Shared Generalist Expert (always active: captures universal market physics)
        self.shared = PreLNSwiGLUBlock(self.dim, self.shared_ffn_dim, dropout=dropout)

        # 2. Sparse Routed Specialist Experts (stacked 3D tensors for clean Gather/BMM & zero-copy GEMM)
        self.moe_norm = nn.LayerNorm(self.dim)
        self.router = nn.Linear(self.dim, self.num_experts)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.router.bias)

        self.w_gate_up = nn.Parameter(torch.empty(self.num_experts, self.dim, 2 * self.expert_ffn_dim))
        self.w_down = nn.Parameter(torch.empty(self.num_experts, self.expert_ffn_dim, self.dim))
        nn.init.kaiming_uniform_(self.w_gate_up, a=math.sqrt(5))
        nn.init.normal_(self.w_down, mean=0.0, std=0.02 / math.sqrt(max(1.0, float(self.eff_top_k))))

        self.moe_drop = nn.Dropout(dropout)
        self.moe_scale = nn.Parameter(torch.full((self.dim,), float(residual_scale), dtype=torch.float32))
        if self.routing_mode == "hybrid_guided":
            self.domain_prior_scale: nn.Parameter | None = nn.Parameter(
                torch.tensor(float(domain_prior_bias), dtype=torch.float32)
            )
        else:
            self.domain_prior_scale = None

    def _build_domain_expert_mask(
        self, domain_oh: torch.Tensor | None, b: int, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        """Expand raw ``domain_oh [B, num_domains]`` -> binary mask ``[B, num_experts]`` (ONNX opset-17 safe)."""
        if domain_oh is None:
            return torch.ones((b, self.num_experts), dtype=dtype, device=device)
        if (not torch.onnx.is_in_onnx_export()) and domain_oh.shape[-1] != self.num_domains:
            return torch.ones((b, self.num_experts), dtype=dtype, device=device)
        if self.num_experts % self.num_domains != 0:
            return torch.ones((b, self.num_experts), dtype=dtype, device=device)
        dom_pos = torch.clamp(domain_oh.to(dtype=dtype), min=0.0)
        dom_sum = dom_pos.sum(dim=-1, keepdim=True)
        has_dom = (dom_sum > 0.5).to(dtype=dtype)
        dom_clean = has_dom * (dom_pos / torch.clamp(dom_sum, min=1e-6)) + (1.0 - has_dom)
        dom_bin = (dom_clean > 0.1).to(dtype=dtype)
        epd = self.num_experts // self.num_domains
        return dom_bin.unsqueeze(-1).expand(b, self.num_domains, epd).reshape(b, self.num_experts)

    def forward(
        self,
        h: torch.Tensor,
        domain_oh: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(h_out, aux_lb_loss_scalar, expert_usage_probs [B, E])``."""
        h = self.shared(h)
        b, d = h.shape
        hn = self.moe_norm(h)
        raw_logits = self.router(hn)  # [B, E]

        if self.routing_mode == "domain_routed":
            dom_mask = self._build_domain_expert_mask(domain_oh, b, hn.dtype, hn.device)
            masked_logits = raw_logits + (1.0 - dom_mask) * (-1e4)
            probs_full = torch.softmax(masked_logits, dim=-1)
            topk_vals, topk_idx = torch.topk(masked_logits, k=self.eff_top_k, dim=-1)
            if self.eff_top_k == 1:
                if self.experts_per_domain == 1:
                    topk_w = torch.ones_like(topk_vals)
                else:
                    # Switch-style straight routing weight so router receives clean own-domain gradients
                    topk_w = torch.gather(probs_full, 1, topk_idx)
            else:
                topk_w = torch.softmax(topk_vals, dim=-1)
        elif self.routing_mode == "hybrid_guided":
            dom_mask = self._build_domain_expert_mask(domain_oh, b, hn.dtype, hn.device)
            bias_s = self.domain_prior_scale if self.domain_prior_scale is not None else 2.0
            guided_logits = raw_logits + bias_s * dom_mask
            probs_full = torch.softmax(guided_logits, dim=-1)
            topk_vals, topk_idx = torch.topk(guided_logits, k=self.eff_top_k, dim=-1)
            topk_w = torch.softmax(topk_vals, dim=-1) if self.eff_top_k > 1 else torch.gather(probs_full, 1, topk_idx)
        else:
            # Pure DeepSeekMoE soft Top-K across all E experts
            probs_full = torch.softmax(raw_logits, dim=-1)
            topk_vals, topk_idx = torch.topk(raw_logits, k=self.eff_top_k, dim=-1)
            topk_w = torch.softmax(topk_vals, dim=-1) if self.eff_top_k > 1 else torch.gather(probs_full, 1, topk_idx)

        # Switch / DeepSeekMoE Load-Balancing Auxiliary Loss (within-domain for domain_routed, global otherwise)
        if self.training:
            # Hard dispatch fraction f_i via one-hot mean over batch & top-k slots
            oh = F.one_hot(topk_idx, num_classes=self.num_experts).to(dtype=hn.dtype).mean(dim=1)  # [B, E]
            if self.routing_mode == "domain_routed" and domain_oh is not None and self.num_experts % self.num_domains == 0:
                # Balance sub-experts WITHIN each active domain without ever forcing cross-domain activation!
                epd = self.num_experts // self.num_domains
                dom_mask = self._build_domain_expert_mask(domain_oh, b, hn.dtype, hn.device)
                active_cnt = torch.clamp(dom_mask.sum(dim=0), min=1.0)
                f_dom = (oh * dom_mask).sum(dim=0) / active_cnt
                p_dom = (probs_full * dom_mask).sum(dim=0) / active_cnt
                # Average per-domain balance term over domains present in batch
                has_any = (dom_mask.sum(dim=0) > 0.5).to(dtype=hn.dtype)
                n_active_doms = torch.clamp(has_any.sum() / float(epd), min=1.0)
                aux_loss = float(epd) * ((f_dom * p_dom) * has_any).sum() / n_active_doms
            else:
                f_i = oh.mean(dim=0)
                p_i = probs_full.mean(dim=0)
                aux_loss = float(self.num_experts) * (f_i * p_i).sum()
        else:
            aux_loss = torch.zeros((), dtype=hn.dtype, device=hn.device)

        # Dispatch Path A: Static ONNX opset-17 Gather + BMM (true K/E sparse CPU inference for B=1..8!)
        use_static_gather = torch.onnx.is_in_onnx_export() or ((not self.training) and b <= 8)
        if use_static_gather:
            k = self.eff_top_k
            flat_idx = topk_idx.reshape(-1)  # [B*K]
            w_gu = self.w_gate_up.index_select(0, flat_idx)  # [B*K, D, 2F] -> ONNX Gather
            w_dn = self.w_down.index_select(0, flat_idx)     # [B*K, F, D]  -> ONNX Gather
            x_rep = hn.unsqueeze(1).expand(b, k, d).reshape(b * k, 1, d)
            gu = torch.bmm(x_rep, w_gu)                      # [B*K, 1, 2F] -> ONNX MatMul
            g, u = torch.chunk(gu, 2, dim=-1)
            mid = self.moe_drop(F.silu(g) * u)
            out = torch.bmm(mid, w_dn).reshape(b, k, d)
            y_moe = (out * topk_w.unsqueeze(-1)).sum(dim=1)
        else:
            # Dispatch Path B: Zero-copy Token-Grouped Sparse GEMM (constant K/E VRAM & FLOPs, exact 0.0 grad on unused experts!)
            k = self.eff_top_k
            flat_e = topk_idx.reshape(-1)
            flat_b = torch.arange(b, device=hn.device).unsqueeze(1).expand(b, k).reshape(-1)
            flat_w = topk_w.reshape(-1, 1)
            order = torch.argsort(flat_e)
            sorted_e = flat_e[order]
            sorted_b = flat_b[order]
            sorted_w = flat_w[order]
            counts = torch.bincount(sorted_e, minlength=self.num_experts).tolist()
            x_sorted = hn[sorted_b]
            out_sorted = torch.empty_like(x_sorted)
            offset = 0
            for e_idx, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                xe = x_sorted[offset : offset + cnt]
                gu = xe @ self.w_gate_up[e_idx]
                g, u = torch.chunk(gu, 2, dim=-1)
                mid = self.moe_drop(F.silu(g) * u)
                out_sorted[offset : offset + cnt] = mid @ self.w_down[e_idx]
                offset += cnt
            y_moe = torch.zeros_like(hn)
            y_moe.index_add_(0, sorted_b, out_sorted * sorted_w)

        # Build sparse usage vector [B, E] for telemetry (exact dispatched weights, detached)
        if torch.onnx.is_in_onnx_export():
            usage = probs_full
        else:
            usage = torch.zeros((b, self.num_experts), dtype=hn.dtype, device=hn.device)
            usage.scatter_add_(1, topk_idx, topk_w.detach())

        return h + self.moe_scale * y_moe, aux_loss, usage


class LoopedMoEReasoner(nn.Module):
    """Reusable Weight-Tied R-Step Looped + Sparse MoE Reasoner (Studio node: ``looped_moe_reasoner``).

    Unifies two orthogonal efficiency axes:
      1. **Looped Depth Efficiency**: shares ``core_layers`` across ``R`` recurrent reasoning steps
         with gated Input-Injection Anchor, Zero-Init Step AdaLN, and optional PonderNet halting.
      2. **Sparse Mechanism Specialization (MoE)**: pairs 1 always-active Shared Expert with
         ``num_experts`` sparse routed SwiGLU experts (``domain_routed`` hard isolation,
         ``hybrid_guided`` soft domain prior, or ``soft_topk`` DeepSeekMoE) so distinct market
         mechanisms activate dedicated parameters without cross-domain gradient interference!
    """

    def __init__(
        self,
        in_dims: list[int],
        *,
        hidden_dim: int = 512,
        out_dim: int = 384,
        core_layers: int = 2,
        max_loop_steps: int = 6,
        shared_ffn_mult: float = 2.0,
        expert_ffn_mult: float = 2.0,
        num_experts: int = 8,
        top_k: int = 2,
        routing_mode: str = "domain_routed",
        num_domains: int = 4,
        domain_prior_bias: float = 2.0,
        moe_aux_weight: float = 0.01,
        adaptive_halting: bool = True,
        ponder_prior: float = 0.25,
        ponder_kl_weight: float = 0.002,
        input_injection: str = "gated",
        dropout: float = 0.25,
        cond_dim: int = 0,
    ) -> None:
        super().__init__()
        self.in_dims = [int(d) for d in in_dims]
        self.total_in_dim = int(sum(self.in_dims))
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.core_layers = max(1, int(core_layers))
        self.max_loop_steps = max(1, int(max_loop_steps))
        self.num_experts = max(2, int(num_experts))
        self.top_k = max(1, int(top_k))
        self.routing_mode = str(routing_mode)
        self.num_domains = max(1, int(num_domains))
        self.moe_aux_weight = float(max(0.0, moe_aux_weight))
        self.adaptive_halting = bool(adaptive_halting) and self.max_loop_steps > 1
        self.ponder_prior = float(min(0.95, max(0.05, ponder_prior)))
        self.ponder_kl_weight = float(max(0.0, ponder_kl_weight))
        self.input_injection = str(input_injection)
        self.has_cond = int(cond_dim) > 0

        self.prelude = nn.Sequential(
            nn.Linear(self.total_in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.cond_film = nn.Linear(int(cond_dim), 2 * self.hidden_dim) if self.has_cond else None
        if self.cond_film is not None:
            nn.init.zeros_(self.cond_film.weight)
            nn.init.zeros_(self.cond_film.bias)

        sh_ff = max(16, int(round(self.hidden_dim * float(shared_ffn_mult))))
        ex_ff = max(16, int(round(self.hidden_dim * float(expert_ffn_mult))))
        res_scale = 0.5 / math.sqrt(float(max(1, self.max_loop_steps)))
        self.core_blocks = nn.ModuleList(
            [
                _SparseMoESwiGLUBlock(
                    self.hidden_dim,
                    shared_ffn_dim=sh_ff,
                    expert_ffn_dim=ex_ff,
                    num_experts=self.num_experts,
                    top_k=self.top_k,
                    routing_mode=self.routing_mode,
                    num_domains=self.num_domains,
                    domain_prior_bias=domain_prior_bias,
                    dropout=dropout,
                    residual_scale=res_scale,
                )
                for _ in range(self.core_layers)
            ]
        )

        if self.max_loop_steps > 1:
            self.step_emb = nn.Parameter(torch.randn(self.max_loop_steps, self.hidden_dim) * 0.02)
            self.step_adaln = nn.Linear(self.hidden_dim, 2 * self.hidden_dim)
            nn.init.zeros_(self.step_adaln.weight)
            nn.init.zeros_(self.step_adaln.bias)
            if self.input_injection == "gated":
                self.inj_gate: nn.Module | None = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
                nn.init.constant_(self.inj_gate.bias, -1.0)
                self.inj_scale: nn.Parameter | None = None
            elif self.input_injection == "add":
                self.inj_gate = None
                self.inj_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
            else:
                self.inj_gate = None
                self.inj_scale = None
        else:
            self.step_emb = None
            self.step_adaln = None
            self.inj_gate = None
            self.inj_scale = None

        if self.adaptive_halting:
            self.halt_norm: nn.Module | None = nn.LayerNorm(self.hidden_dim)
            self.halt_head: nn.Linear | None = nn.Linear(self.hidden_dim, 1)
            nn.init.zeros_(self.halt_head.weight)
            init_bias = math.log(self.ponder_prior / (1.0 - self.ponder_prior))
            nn.init.constant_(self.halt_head.bias, init_bias)
            self.register_buffer(
                "ponder_q_prior",
                _make_truncated_geometric_prior(self.max_loop_steps, self.ponder_prior),
            )
        else:
            self.halt_norm = None
            self.halt_head = None

        self.post_norm = nn.LayerNorm(self.hidden_dim)
        self.coda = nn.Sequential(
            nn.Linear(self.hidden_dim, self.out_dim) if self.hidden_dim != self.out_dim else nn.Identity(),
            nn.LayerNorm(self.out_dim),
            nn.GELU(),
        )

        self.last_ponder_kl: torch.Tensor | None = None
        self.last_expected_steps: torch.Tensor | None = None
        self.last_halt_probs: torch.Tensor | None = None
        self.last_moe_aux_loss: torch.Tensor | None = None
        self.last_expert_usage: torch.Tensor | None = None  # [B, E] mean over steps & core_layers

    def count_active_parameters(self) -> int:
        total = int(sum(p.numel() for p in self.parameters()))
        inactive = 0
        for blk in self.core_blocks:
            assert isinstance(blk, _SparseMoESwiGLUBlock)
            per_exp = blk.w_gate_up.numel() // blk.num_experts + blk.w_down.numel() // blk.num_experts
            inactive += (blk.num_experts - blk.eff_top_k) * per_exp
        return int(total - inactive)

    def forward(
        self,
        tokens: list[torch.Tensor] | torch.Tensor,
        cond_token: torch.Tensor | None = None,
        domain_oh: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(tokens, torch.Tensor):
            x_in = tokens
        else:
            x_in = tokens[0] if len(tokens) == 1 else torch.cat(tokens, dim=-1)

        x0 = self.prelude(x_in)
        if self.has_cond and self.cond_film is not None and cond_token is not None:
            gamma, beta = torch.chunk(self.cond_film(cond_token), 2, dim=-1)
            x0 = x0 * (1.0 + 0.5 * torch.tanh(gamma)) + beta

        z = x0
        step_states: list[torch.Tensor] = []
        halt_logits: list[torch.Tensor] = []
        aux_accum: torch.Tensor | None = None
        usage_accum: torch.Tensor | None = None
        n_calls = 0

        for r in range(self.max_loop_steps):
            if r > 0:
                if self.inj_gate is not None:
                    g = torch.sigmoid(self.inj_gate(torch.cat([z, x0], dim=-1)))
                    z = z + g * x0
                elif self.inj_scale is not None:
                    z = z + self.inj_scale * x0

            if self.step_emb is not None and self.step_adaln is not None:
                se = self.step_emb[r]
                sg, sb = torch.chunk(self.step_adaln(se), 2, dim=-1)
                z = z * (1.0 + 0.5 * torch.tanh(sg).unsqueeze(0)) + sb.unsqueeze(0)

            for blk in self.core_blocks:
                z, aux_l, usage_b = blk(z, domain_oh=domain_oh)
                aux_accum = aux_l if aux_accum is None else (aux_accum + aux_l)
                if not torch.onnx.is_in_onnx_export():
                    usage_accum = usage_b if usage_accum is None else (usage_accum + usage_b)
                n_calls += 1

            if self.adaptive_halting and self.halt_norm is not None and self.halt_head is not None:
                step_states.append(z)
                halt_logits.append(self.halt_head(self.halt_norm(z)))

        self.last_moe_aux_loss = (aux_accum / float(max(1, n_calls))) if (self.training and aux_accum is not None) else None
        if (not torch.onnx.is_in_onnx_export()) and usage_accum is not None:
            self.last_expert_usage = (usage_accum / float(max(1, n_calls))).detach()
        else:
            self.last_expert_usage = None

        if self.adaptive_halting:
            z_out, halt_probs, exp_steps, kl = _ponder_halting_combine(
                step_states, halt_logits, self.ponder_q_prior
            )
            self.last_ponder_kl = kl if self.training else None
            self.last_expected_steps = exp_steps.detach()
            self.last_halt_probs = halt_probs.detach()
        else:
            z_out = z
            self.last_ponder_kl = None
            self.last_expected_steps = torch.full(
                (z.shape[0],), float(self.max_loop_steps), dtype=z.dtype, device=z.device
            )
            self.last_halt_probs = None

        return self.coda(self.post_norm(z_out))


class CrossExpertAttentionConverge(nn.Module):
    """Converge M upstream expert tokens via Cross-Expert Attention + Dynamic Routing Weights.

    Supports both 3-way semantic domain convergence and strict 2-to-1 binary tree convergence,
    plus optional Weight-Tied Adaptive R-Step Looping (``loop_steps > 1`` + ``adaptive_halting``).
    When ``loop_steps == 1`` (default), structure and state_dict are 100% identical to v3.0.
    """

    def __init__(
        self,
        in_dims: list[int],
        *,
        token_dim: int = 32,
        out_dim: int = 48,
        num_layers: int = 1,
        num_heads: int = 4,
        ffn_mult: float = 2.0,
        routing_mode: str = "attention_gate",
        modality_dropout: float = 0.15,
        dropout: float = 0.1,
        cond_dim: int = 0,
        loop_steps: int = 1,
        adaptive_halting: bool = False,
        ponder_prior: float = 0.25,
        ponder_kl_weight: float = 0.02,
        input_injection: bool = True,
        has_shared_branch: bool = True,
        num_domains: int = 5,
        domain_prior_bias: float = 2.0,
    ) -> None:
        super().__init__()
        self.n_experts = len(in_dims)
        self.token_dim = int(token_dim)
        self.out_dim = int(out_dim)
        self.routing_mode = str(routing_mode)
        self.modality_dropout = float(modality_dropout)
        self.has_cond = int(cond_dim) > 0
        self.has_shared_branch = bool(has_shared_branch)
        self.num_domains = max(1, int(num_domains))
        self.loop_steps = max(1, int(loop_steps))
        self.adaptive_halting = bool(adaptive_halting) and self.loop_steps > 1
        self.ponder_prior = float(min(0.95, max(0.05, ponder_prior)))
        self.ponder_kl_weight = float(max(0.0, ponder_kl_weight))
        self.input_injection = bool(input_injection)

        self.in_projs = nn.ModuleList(
            [nn.Linear(d, self.token_dim) if d != self.token_dim else nn.Identity() for d in in_dims]
        )
        self.expert_pos = nn.Parameter(torch.randn(1, self.n_experts, self.token_dim) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.token_dim))
        self.cls_token = (
            nn.Parameter(torch.randn(1, 1, self.token_dim) * 0.02)
            if self.routing_mode == "cls_token"
            else None
        )
        self.domain_prior_scale = (
            nn.Parameter(torch.tensor(float(domain_prior_bias), dtype=torch.float32))
            if self.routing_mode == "hybrid_sparse_router"
            else None
        )
        self.cond_film = nn.Linear(int(cond_dim), 2 * self.token_dim) if self.has_cond else None
        if self.cond_film is not None:
            nn.init.zeros_(self.cond_film.weight)
            nn.init.zeros_(self.cond_film.bias)

        self.layers = nn.ModuleList(
            [
                _PreLNExpertAttnLayer(self.token_dim, num_heads=num_heads, ffn_mult=ffn_mult, dropout=dropout)
                for _ in range(int(num_layers))
            ]
        )
        self.post_norm = nn.LayerNorm(self.token_dim)
        self.gate_scorer = nn.Sequential(
            nn.Linear(self.token_dim, max(8, self.token_dim // 2)),
            nn.SiLU(),
            nn.Linear(max(8, self.token_dim // 2), 1),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(self.token_dim, self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.GELU(),
        )
        self.last_routing_weights: torch.Tensor | None = None
        self.last_ponder_kl: torch.Tensor | None = None
        self.last_expected_steps: torch.Tensor | None = None
        self.last_halt_probs: torch.Tensor | None = None

        # Only register looped modules when loop_steps > 1 so existing v3.0 checkpoints load strictly!
        if self.loop_steps > 1:
            self.loop_step_emb = nn.Parameter(torch.randn(self.loop_steps, self.token_dim) * 0.02)
            if self.input_injection:
                self.loop_inj_gate: nn.Linear | None = nn.Linear(2 * self.token_dim, self.token_dim)
                nn.init.constant_(self.loop_inj_gate.bias, -1.0)
            else:
                self.loop_inj_gate = None
            if self.adaptive_halting:
                self.loop_halt_head: nn.Linear | None = nn.Linear(self.token_dim, 1)
                nn.init.zeros_(self.loop_halt_head.weight)
                init_bias = math.log(self.ponder_prior / (1.0 - self.ponder_prior))
                nn.init.constant_(self.loop_halt_head.bias, init_bias)
                self.register_buffer(
                    "ponder_q_prior",
                    _make_truncated_geometric_prior(self.loop_steps, self.ponder_prior),
                )
            else:
                self.loop_halt_head = None
        else:
            self.loop_step_emb = None
            self.loop_inj_gate = None
            self.loop_halt_head = None

    def _pool_sequence(
        self,
        seq_norm: torch.Tensor,
        domain_oh: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.cls_token is not None:
            return seq_norm[:, 0, :], None
        w_logits = self.gate_scorer(seq_norm).squeeze(-1)  # [B, M]
        if (
            self.routing_mode == "hybrid_sparse_router"
            and domain_oh is not None
            and self.domain_prior_scale is not None
        ):
            dom_pos = torch.clamp(domain_oh.to(dtype=w_logits.dtype), min=0.0)
            dom_sum = dom_pos.sum(dim=-1, keepdim=True)
            has_dom = (dom_sum > 0.5).to(dtype=w_logits.dtype)
            dom_norm = has_dom * (dom_pos / torch.clamp(dom_sum, min=1e-6))
            if self.has_shared_branch:
                zeros_sh = torch.zeros((w_logits.shape[0], 1), dtype=w_logits.dtype, device=w_logits.device)
                prior_mask = torch.cat([zeros_sh, dom_norm], dim=-1)
            else:
                prior_mask = dom_norm
            if torch.onnx.is_in_onnx_export() or prior_mask.shape[-1] == w_logits.shape[-1]:
                w_logits = w_logits + self.domain_prior_scale * prior_mask
        weights = torch.softmax(w_logits, dim=-1)          # [B, M]
        pooled = torch.sum(seq_norm * weights.unsqueeze(-1), dim=1)
        return pooled, weights

    def forward(
        self,
        tokens: list[torch.Tensor],
        cond_token: torch.Tensor | None = None,
        domain_oh: torch.Tensor | None = None,
    ) -> torch.Tensor:
        proj_list = [proj(t).unsqueeze(1) for proj, t in zip(self.in_projs, tokens)]
        x = torch.cat(proj_list, dim=1) + self.expert_pos  # [B, M, D]

        # Modality / Expert Dropout during training (branchless zero-sync guard: >= 1 expert stays active per row)
        if self.training and self.modality_dropout > 0.0 and self.n_experts >= 2:
            b, m, _ = x.shape
            drop_mask = torch.rand((b, m, 1), device=x.device) < self.modality_dropout
            all_dropped = drop_mask.all(dim=1, keepdim=True)
            keep_idx = torch.randint(0, m, (b, 1, 1), device=x.device)
            keep_one = torch.zeros_like(drop_mask).scatter_(1, keep_idx, True)
            drop_mask = drop_mask & ~(all_dropped & keep_one)
            x = torch.where(drop_mask, self.mask_token.expand(b, m, -1), x)

        if self.has_cond and self.cond_film is not None and cond_token is not None:
            gamma, beta = torch.chunk(self.cond_film(cond_token), 2, dim=-1)
            x = x * (1.0 + 0.5 * torch.tanh(gamma).unsqueeze(1)) + beta.unsqueeze(1)

        if self.cls_token is not None:
            cls = self.cls_token.expand(x.shape[0], 1, -1)
            seq = torch.cat([cls, x], dim=1)
        else:
            seq = x

        if self.loop_steps == 1:
            for layer in self.layers:
                seq = layer(seq)
            seq_norm = self.post_norm(seq)
            pooled, weights = self._pool_sequence(seq_norm, domain_oh=domain_oh)
            self.last_routing_weights = weights.detach() if weights is not None else None
            self.last_ponder_kl = None
            self.last_expected_steps = None
            self.last_halt_probs = None
            return self.out_proj(pooled)

        # Weight-Tied R-Step Looped Cross-Expert Attention
        seq0 = seq
        pooled_steps: list[torch.Tensor] = []
        halt_logits: list[torch.Tensor] = []
        last_w: torch.Tensor | None = None

        for r in range(self.loop_steps):
            if r > 0 and self.loop_inj_gate is not None:
                g = torch.sigmoid(self.loop_inj_gate(torch.cat([seq, seq0], dim=-1)))
                seq = seq + g * seq0
            if self.loop_step_emb is not None:
                seq = seq + self.loop_step_emb[r].view(1, 1, -1)
            for layer in self.layers:
                seq = layer(seq)
            seq_norm = self.post_norm(seq)
            p_r, w_r = self._pool_sequence(seq_norm, domain_oh=domain_oh)
            last_w = w_r
            if self.adaptive_halting and self.loop_halt_head is not None:
                pooled_steps.append(p_r)
                halt_logits.append(self.loop_halt_head(p_r))
            elif r == self.loop_steps - 1:
                pooled = p_r

        self.last_routing_weights = last_w.detach() if last_w is not None else None
        if self.adaptive_halting:
            pooled, halt_probs, exp_steps, kl = _ponder_halting_combine(
                pooled_steps, halt_logits, self.ponder_q_prior
            )
            self.last_ponder_kl = kl if self.training else None
            self.last_expected_steps = exp_steps.detach()
            self.last_halt_probs = halt_probs.detach()
        else:
            self.last_ponder_kl = None
            self.last_expected_steps = torch.full(
                (seq.shape[0],), float(self.loop_steps), dtype=seq.dtype, device=seq.device
            )
            self.last_halt_probs = None

        return self.out_proj(pooled)


# ======================================================================
# 5. Density-Aware Evidential / Dirichlet Classification & OOD Head
# ======================================================================


class DensityAwareEvidentialHead(nn.Module):
    """Single-pass Evidential/Dirichlet head with baked latent RBF/Mahalanobis OOD density gate.

    Prevents classic EDL linear-extrapolation OOD overconfidence (NeurIPS 2024 critique) by
    gating evidence via ``e_k = g(h) * softplus(z_k)`` where ``g(h) -> 0`` exponentially outside
    the training latent manifold, mathematically forcing ``vacuity = K / S -> 1.0`` on far OOD!
    """

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        *,
        density_gate: bool = True,
        density_beta: float = 0.50,
        kl_weight: float = 0.20,
        abstain_vacuity_max: float = 0.65,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.density_gate = bool(density_gate)
        self.kl_weight = float(kl_weight)
        self.abstain_vacuity_max = float(abstain_vacuity_max)

        self.proj = nn.Linear(self.in_dim, self.num_classes)
        nn.init.xavier_normal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

        # Baked latent density buffers (fitted strictly on train split after training)
        self.register_buffer("latent_mean", torch.zeros((self.in_dim,), dtype=torch.float32))
        self.register_buffer("latent_inv_var", torch.ones((self.in_dim,), dtype=torch.float32))
        self.register_buffer("dist_baseline", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("dist_scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("in_dist_baseline", torch.tensor(2.0, dtype=torch.float32))
        self.register_buffer("in_dist_scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("density_beta", torch.tensor(float(density_beta), dtype=torch.float32))
        self.register_buffer("density_fitted", torch.tensor(0.0, dtype=torch.float32))

    @torch.no_grad()
    def fit_latent_density(
        self,
        h_train: torch.Tensor,
        x_norm_dist_train: torch.Tensor | None = None,
        *,
        percentile_ref: float = 80.0,
    ) -> None:
        """Fit scale-invariant regularized Mahalanobis + input-manifold density strictly on train split."""
        h2d = h_train.detach().float().reshape(-1, self.in_dim)
        mean = h2d.mean(dim=0)
        var = h2d.var(dim=0, unbiased=False)
        var_floor = torch.clamp(var.mean() * 0.10, min=1e-4)
        inv_var = 1.0 / (var + var_floor)
        d2 = (((h2d - mean) ** 2) * inv_var).mean(dim=-1).cpu().numpy()
        baseline = float(np.percentile(d2, percentile_ref))
        d2_std = max(0.05, float(np.std(d2)))
        self.latent_mean.copy_(mean)
        self.latent_inv_var.copy_(inv_var)
        self.dist_baseline.fill_(baseline)
        self.dist_scale.fill_(d2_std)

        if x_norm_dist_train is not None:
            xd = x_norm_dist_train.detach().float().reshape(-1).cpu().numpy()
            self.in_dist_baseline.fill_(float(np.percentile(xd, percentile_ref)))
            self.in_dist_scale.fill_(max(0.10, float(np.std(xd))))
        self.density_fitted.fill_(1.0)

    def _density_scale(self, h: torch.Tensor, x_norm_dist: torch.Tensor | None = None) -> torch.Tensor:
        if not self.density_gate:
            return torch.ones(h.shape[:-1] + (1,), dtype=h.dtype, device=h.device)
        d2 = (((h - self.latent_mean) ** 2) * self.latent_inv_var).mean(dim=-1, keepdim=True)
        z_lat = torch.clamp((d2 - self.dist_baseline) / self.dist_scale, min=0.0)
        if x_norm_dist is not None:
            z_in = torch.clamp((x_norm_dist.unsqueeze(-1) - self.in_dist_baseline) / self.in_dist_scale, min=0.0)
            z_eff = torch.maximum(z_lat, 0.5 * z_in)
        else:
            z_eff = z_lat
        g_raw = torch.exp(-self.density_beta * z_eff)
        return 1.0 - self.density_fitted + self.density_fitted * g_raw

    def forward_evidence(self, h: torch.Tensor, x_norm_dist: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        z = self.proj(h)
        gate = self._density_scale(h, x_norm_dist=x_norm_dist)
        evidence = gate * F.softplus(z)
        alpha = evidence + 1.0
        strength = alpha.sum(dim=-1, keepdim=True)
        probs = alpha / strength
        vacuity = float(self.num_classes) / strength
        return {
            "logits": z,
            "evidence": evidence,
            "alpha": alpha,
            "strength": strength,
            "probs": probs,
            "vacuity": vacuity,
            "density_gate": gate,
        }

    def forward(self, h: torch.Tensor, x_norm_dist: torch.Tensor | None = None) -> torch.Tensor:
        """ONNX-friendly packed prediction: ``[probs (K), vacuity (1), evidence_sum (1)]``."""
        res = self.forward_evidence(h, x_norm_dist=x_norm_dist)
        ev_sum = res["evidence"].sum(dim=-1, keepdim=True)
        return torch.cat([res["probs"], res["vacuity"], ev_sum], dim=-1)


def evidential_dirichlet_loss(
    alpha: torch.Tensor,
    target: torch.Tensor,
    *,
    kl_weight: float = 0.10,
    annealing_factor: float = 1.0,
) -> torch.Tensor:
    """R-EDL / Type-II ML Dirichlet Bayes Risk + annealed KL divergence on wrong-class evidence.

    Returns per-sample scalar loss of shape ``[B]``.
    """
    k = alpha.shape[-1]
    if target.ndim == alpha.ndim and target.shape[-1] == k:
        y_oh = target.float()
    else:
        y_oh = F.one_hot(target.long().reshape(-1), num_classes=k).float().view_as(alpha)

    s = alpha.sum(dim=-1, keepdim=True)
    # Digamma Type-II ML NLL (stronger gradient than pure MSE, no dead zones)
    nll = (y_oh * (torch.digamma(s) - torch.digamma(alpha))).sum(dim=-1)
    # Squared-error + Dirichlet variance risk (calibrates evidence magnitude cleanly)
    p = alpha / s
    err_sq = ((y_oh - p) ** 2).sum(dim=-1)
    var_term = (p * (1.0 - p) / (s + 1.0)).sum(dim=-1)

    # Annealed KL(Dir(alpha_tilde) || Dir(1)) shrinks misleading wrong-class evidence toward 0
    alpha_tilde = y_oh + (1.0 - y_oh) * alpha
    s_tilde = alpha_tilde.sum(dim=-1, keepdim=True)
    kl = (
        torch.lgamma(s_tilde.squeeze(-1))
        - math.lgamma(float(k))
        - torch.lgamma(alpha_tilde).sum(dim=-1)
        + ((alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(s_tilde))).sum(dim=-1)
    )
    loss = 0.80 * nll + 0.20 * (err_sq + var_term) + (kl_weight * annealing_factor) * kl
    return loss.reshape(loss.shape[0], -1).mean(dim=-1)


# ======================================================================
# 6. Low-SNR Heavy-Tail Mixture Density Network Head (Gaussian / Student-t)
# ======================================================================


class HeavyTailMDNHead(nn.Module):
    """Low-SNR & heavy-tail stabilized MDN supporting Gaussian and Student-t mixture components."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 1,
        *,
        num_components: int = 4,
        dist: str = "mdn_student_t",
        sigma_min: float = 0.002,
        sigma_max: float = 0.50,
        ranges: list[list[float]] | None = None,
        entropy_reg: float = 0.01,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.num_components = int(num_components)
        self.dist = str(dist)
        self.is_student_t = self.dist == "mdn_student_t"
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.entropy_reg = float(entropy_reg)

        self.pi_proj = nn.Linear(self.in_dim, self.out_dim * self.num_components)
        self.mu_proj = nn.Linear(self.in_dim, self.out_dim * self.num_components)
        self.sigma_proj = nn.Linear(self.in_dim, self.out_dim * self.num_components)
        self.df_proj = (
            nn.Linear(self.in_dim, self.out_dim * self.num_components) if self.is_student_t else None
        )

        # Spread initial component means slightly to prevent symmetric collapse
        nn.init.xavier_uniform_(self.mu_proj.weight, gain=0.5)
        with torch.no_grad():
            if self.num_components > 1:
                spread = torch.linspace(-0.02, 0.02, self.num_components)
                self.mu_proj.bias.copy_(spread.repeat(self.out_dim))
            nn.init.constant_(self.sigma_proj.bias, -2.5)
            nn.init.zeros_(self.pi_proj.bias)

        if ranges is not None:
            b = torch.tensor(ranges, dtype=torch.float32)
            self.register_buffer("out_mid", (0.5 * (b[:, 0] + b[:, 1])).view(1, self.out_dim, 1))
            self.register_buffer("out_half", (0.5 * (b[:, 1] - b[:, 0])).view(1, self.out_dim, 1))
            self.has_bounds = True
        else:
            self.has_bounds = False

    def forward_params(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        lead = h.shape[:-1]
        log_pi = F.log_softmax(self.pi_proj(h).view(*lead, self.out_dim, self.num_components), dim=-1)
        pi = torch.exp(log_pi)
        mu = self.mu_proj(h).view(*lead, self.out_dim, self.num_components)
        if self.has_bounds:
            mu = self.out_mid + self.out_half * torch.tanh(mu / torch.clamp(self.out_half, min=1e-4))
        sigma = torch.clamp(
            self.sigma_min + F.softplus(self.sigma_proj(h).view(*lead, self.out_dim, self.num_components)),
            min=self.sigma_min,
            max=self.sigma_max,
        )
        out: dict[str, torch.Tensor] = {"log_pi": log_pi, "pi": pi, "mu": mu, "sigma": sigma}
        if self.df_proj is not None:
            # Degrees of freedom nu in [2.5, 30.0] -> guaranteed finite variance + heavy tails!
            df = 2.5 + 27.5 * torch.sigmoid(self.df_proj(h).view(*lead, self.out_dim, self.num_components))
            out["df"] = df
        return out

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """ONNX-friendly packed tensor: ``[B, D, M * (4 if student_t else 3)]`` (ZERO lgamma ops!)."""
        p = self.forward_params(h)
        parts = [p["pi"], p["mu"], p["sigma"]]
        if "df" in p:
            parts.append(p["df"])
        return torch.cat(parts, dim=-1)


def mdn_nll_loss(
    params: dict[str, torch.Tensor],
    target: torch.Tensor,
    *,
    entropy_reg: float = 0.01,
    mean_huber_weight: float = 0.0,
) -> torch.Tensor:
    """Numerically stable Log-Sum-Exp NLL for Gaussian or Student-t MDN + mixing entropy regularization."""
    log_pi = params["log_pi"]  # [..., D, M]
    pi = params["pi"]
    mu = params["mu"]
    sigma = params["sigma"]

    y = target.float()
    if y.ndim == mu.ndim - 2:
        y = y.unsqueeze(-1)
    y_exp = y.unsqueeze(-1)  # [..., D, 1]

    z = (y_exp - mu) / sigma
    if "df" in params:
        nu = params["df"]
        log_norm = (
            torch.lgamma(0.5 * (nu + 1.0))
            - torch.lgamma(0.5 * nu)
            - 0.5 * torch.log(nu * math.pi)
            - torch.log(sigma)
        )
        log_pdf = log_norm - 0.5 * (nu + 1.0) * torch.log1p((z * z) / nu)
    else:
        log_pdf = -0.5 * math.log(2.0 * math.pi) - torch.log(sigma) - 0.5 * (z * z)

    # Log-Sum-Exp across M mixture components
    log_mix = torch.logsumexp(log_pi + log_pdf, dim=-1)  # [..., D]
    nll = -log_mix

    # Entropy penalty prevents component collapse (encourages non-degenerate mixing)
    ent = -(pi * log_pi).sum(dim=-1)
    loss = nll - float(entropy_reg) * ent

    if mean_huber_weight > 0.0:
        exp_mean = (pi * mu).sum(dim=-1)
        loss = loss + float(mean_huber_weight) * F.smooth_l1_loss(exp_mean, y, beta=0.02, reduction="none")

    return loss.reshape(loss.shape[0], -1).mean(dim=-1)


def decode_mdn_numpy(
    packed: np.ndarray,
    *,
    num_components: int,
    is_student_t: bool = True,
    decode_mode: str = "mean",
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Pure-NumPy zero-PyTorch MDN decoder returning mean, mode, sample, total/aleatoric/epistemic std, and 90% CI."""
    arr = np.asarray(packed, dtype=np.float64)
    m = int(num_components)
    pi = np.clip(arr[..., 0:m], 1e-8, 1.0)
    pi = pi / np.sum(pi, axis=-1, keepdims=True)
    mu = arr[..., m : 2 * m]
    sigma = np.maximum(arr[..., 2 * m : 3 * m], 1e-6)
    df = arr[..., 3 * m : 4 * m] if is_student_t else None

    mean = np.sum(pi * mu, axis=-1)
    # Dominant mode: mean of component with largest mixing weight
    dom_idx = np.argmax(pi, axis=-1, keepdims=True)
    mode = np.take_along_axis(mu, dom_idx, axis=-1).squeeze(-1)

    # Exact law-of-total-variance decomposition
    comp_var = (sigma * sigma) * (df / np.maximum(df - 2.0, 0.2)) if df is not None else (sigma * sigma)
    aleatoric_var = np.sum(pi * comp_var, axis=-1)
    epistemic_var = np.sum(pi * ((mu - mean[..., None]) ** 2), axis=-1)
    total_std = np.sqrt(np.maximum(aleatoric_var + epistemic_var, 1e-12))

    # Fast analytical / mixture 90% confidence interval via deterministic quantile grid
    ci_lo = mean - 1.645 * total_std
    ci_hi = mean + 1.645 * total_std

    if decode_mode == "sample":
        gen = rng if rng is not None else np.random.default_rng()
        flat_pi = pi.reshape(-1, m)
        flat_mu = mu.reshape(-1, m)
        flat_sig = sigma.reshape(-1, m)
        flat_df = df.reshape(-1, m) if df is not None else None
        sampled = np.empty((len(flat_pi),), dtype=np.float64)
        for i in range(len(flat_pi)):
            k = int(gen.choice(m, p=flat_pi[i]))
            if flat_df is not None:
                sampled[i] = flat_mu[i, k] + flat_sig[i, k] * gen.standard_t(flat_df[i, k])
            else:
                sampled[i] = flat_mu[i, k] + flat_sig[i, k] * gen.standard_normal()
        point = sampled.reshape(mean.shape)
    elif decode_mode == "mode":
        point = mode
    else:
        point = mean

    return {
        "value": point.astype(np.float32),
        "mean": mean.astype(np.float32),
        "mode": mode.astype(np.float32),
        "total_std": total_std.astype(np.float32),
        "aleatoric_std": np.sqrt(np.maximum(aleatoric_var, 1e-12)).astype(np.float32),
        "epistemic_std": np.sqrt(np.maximum(epistemic_var, 1e-12)).astype(np.float32),
        "ci90_lo": ci_lo.astype(np.float32),
        "ci90_hi": ci_hi.astype(np.float32),
        "pi": pi.astype(np.float32),
        "mu": mu.astype(np.float32),
        "sigma": sigma.astype(np.float32),
    }


# ======================================================================
# 7. Hierarchical Multi-Expert DAG Network (Studio Graph -> PyTorch/ONNX)
# ======================================================================


class _LeafExpertEncoder(nn.Module):
    """Compact MLP / ResMLP / SwiGLU leaf encoder projecting one named feature block -> unified token.

    Supports optional weight-tied R-step looping (``loop_steps > 1``) on residual backbones so
    leaf experts can also trade untied depth for wider shared representations.
    """

    def __init__(
        self,
        in_dim: int,
        *,
        arch: str = "resmlp",
        num_layers: int = 2,
        hidden_dim: int = 32,
        token_dim: int = 32,
        activation: str = "gelu",
        dropout: float = 0.1,
        loop_steps: int = 1,
        adaptive_halting: bool = False,
        ponder_prior: float = 0.25,
        ponder_kl_weight: float = 0.02,
        input_injection: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.token_dim = int(token_dim)
        self.arch = str(arch)
        self.loop_steps = max(1, int(loop_steps))
        self.adaptive_halting = bool(adaptive_halting) and self.loop_steps > 1 and self.arch not in {"linear", "mlp"}
        self.ponder_prior = float(min(0.95, max(0.05, ponder_prior)))
        self.ponder_kl_weight = float(max(0.0, ponder_kl_weight))
        self.input_injection = bool(input_injection)
        self.last_ponder_kl: torch.Tensor | None = None
        self.last_expected_steps: torch.Tensor | None = None
        self.last_halt_probs: torch.Tensor | None = None

        if self.arch == "linear":
            self.net: nn.Module = nn.Sequential(
                nn.Linear(self.in_dim, self.token_dim),
                nn.LayerNorm(self.token_dim),
            )
            self.in_proj = None
            self.blocks = None
            self.out_proj = None
        elif self.arch == "mlp":
            layers: list[nn.Module] = []
            d = self.in_dim
            for _ in range(max(1, int(num_layers))):
                layers.append(nn.Linear(d, hidden_dim))
                layers.append(nn.LayerNorm(hidden_dim))
                layers.append(_activation(activation))
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
                d = hidden_dim
            if d != self.token_dim:
                layers.append(nn.Linear(d, self.token_dim))
                layers.append(nn.LayerNorm(self.token_dim))
            self.net = nn.Sequential(*layers)
            self.in_proj = None
            self.blocks = None
            self.out_proj = None
        else:
            self.net = nn.Identity()
            self.in_proj = nn.Linear(self.in_dim, hidden_dim)
            blk_cls = PreLNSwiGLUBlock if self.arch == "swiglu_res" else PreLNResBlock
            self.blocks = nn.ModuleList(
                [
                    blk_cls(hidden_dim, hidden_dim * 2, dropout=dropout)
                    if self.arch == "swiglu_res"
                    else PreLNResBlock(hidden_dim, hidden_dim * 2, activation=activation, dropout=dropout)
                    for _ in range(max(1, int(num_layers)))
                ]
            )
            self.out_proj = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, self.token_dim) if hidden_dim != self.token_dim else nn.Identity(),
                nn.LayerNorm(self.token_dim),
            )
            if self.loop_steps > 1:
                self.loop_step_emb = nn.Parameter(torch.randn(self.loop_steps, hidden_dim) * 0.02)
                if self.input_injection:
                    self.loop_inj_gate: nn.Linear | None = nn.Linear(2 * hidden_dim, hidden_dim)
                    nn.init.constant_(self.loop_inj_gate.bias, -1.0)
                else:
                    self.loop_inj_gate = None
                if self.adaptive_halting:
                    self.loop_halt_head: nn.Linear | None = nn.Linear(hidden_dim, 1)
                    nn.init.zeros_(self.loop_halt_head.weight)
                    nn.init.constant_(self.loop_halt_head.bias, math.log(self.ponder_prior / (1.0 - self.ponder_prior)))
                    self.register_buffer(
                        "ponder_q_prior",
                        _make_truncated_geometric_prior(self.loop_steps, self.ponder_prior),
                    )
                else:
                    self.loop_halt_head = None
            else:
                self.loop_step_emb = None
                self.loop_inj_gate = None
                self.loop_halt_head = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.blocks is not None and self.in_proj is not None and self.out_proj is not None:
            h = self.in_proj(x)
            if self.loop_steps == 1:
                for blk in self.blocks:
                    h = blk(h)
                self.last_ponder_kl = None
                self.last_expected_steps = None
                self.last_halt_probs = None
                return self.out_proj(h)

            h0 = h
            states: list[torch.Tensor] = []
            h_logits: list[torch.Tensor] = []
            for r in range(self.loop_steps):
                if r > 0 and self.loop_inj_gate is not None:
                    g = torch.sigmoid(self.loop_inj_gate(torch.cat([h, h0], dim=-1)))
                    h = h + g * h0
                if self.loop_step_emb is not None:
                    h = h + self.loop_step_emb[r].unsqueeze(0)
                for blk in self.blocks:
                    h = blk(h)
                if self.adaptive_halting and self.loop_halt_head is not None:
                    states.append(h)
                    h_logits.append(self.loop_halt_head(h))

            if self.adaptive_halting:
                h, halt_probs, exp_steps, kl = _ponder_halting_combine(states, h_logits, self.ponder_q_prior)
                self.last_ponder_kl = kl if self.training else None
                self.last_expected_steps = exp_steps.detach()
                self.last_halt_probs = halt_probs.detach()
            else:
                self.last_ponder_kl = None
                self.last_expected_steps = torch.full(
                    (h.shape[0],), float(self.loop_steps), dtype=h.dtype, device=h.device
                )
                self.last_halt_probs = None
            return self.out_proj(h)
        return self.net(x)


def _trace_macro_moe_ownership(
    leaf_order: list[dict[str, Any]],
    converge_order: list[dict[str, Any]],
    router_st: dict[str, Any],
) -> dict[str, int]:
    """Identify every leaf & converge node exclusively feeding specialist branch ``d`` of ``router_st``.

    Returns ``{node_id: domain_idx}`` (0..num_domains-1). Shared/generalist, conditioning,
    multi-domain, and post-router nodes are excluded (they execute on the full batch ``x``).
    """
    router_id = str(router_st["id"])
    has_shared = bool(router_st.get("has_shared_branch", True))
    num_domains = int(router_st.get("num_domains", 5))
    src_ids = [str(s) for s in router_st.get("sources") or []]
    spec_offset = 1 if has_shared else 0
    if len(src_ids) < spec_offset + num_domains:
        return {}
    spec_roots = src_ids[spec_offset : spec_offset + num_domains]
    shared_roots: list[str] = []
    if has_shared and src_ids:
        shared_roots.append(src_ids[0])
    if router_st.get("cond_source"):
        shared_roots.append(str(router_st["cond_source"]))

    parents: dict[str, list[str]] = {}
    for lf in leaf_order:
        parents[str(lf["id"])] = []
    for cv in converge_order:
        cid = str(cv["id"])
        plist = [str(s) for s in cv.get("sources") or []]
        if cv.get("cond_source"):
            plist.append(str(cv["cond_source"]))
        parents[cid] = plist

    def _ancestors(roots: list[str]) -> set[str]:
        visited: set[str] = set()
        stack = [r for r in roots if r in parents]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for par in parents.get(cur, ()):
                if par not in visited and par in parents:
                    stack.append(par)
        return visited

    reach = [_ancestors([sr]) for sr in spec_roots]
    shared_reach = _ancestors(shared_roots)

    owner: dict[str, int] = {}
    for nid in parents:
        if nid == router_id or nid in shared_reach:
            continue
        matching = [d for d in range(num_domains) if nid in reach[d]]
        if len(matching) == 1:
            owner[nid] = matching[0]

    consumers: dict[str, list[str]] = {nid: [] for nid in parents}
    for cv in converge_order:
        cid = str(cv["id"])
        for par in parents.get(cid, ()):
            if par in consumers:
                consumers[par].append(cid)

    spec_root_to_dom = {sr: d for d, sr in enumerate(spec_roots)}
    changed = True
    while changed:
        changed = False
        for nid in list(owner.keys()):
            d = owner[nid]
            for cons in consumers.get(nid, ()):
                if cons == router_id and spec_root_to_dom.get(nid) == d and nid not in shared_roots:
                    continue
                if owner.get(cons) != d:
                    del owner[nid]
                    changed = True
                    break
    return owner


class HierarchicalMultiExpertNet(nn.Module):
    """End-to-end trainable & ONNX-exportable DAG built directly from a Studio ``v3_topology`` dict.

    Supports arbitrary convergence trees (both 3-way Domain Convergence and Binary 2-to-1 Trees),
    baked z-score normalization (skipping 2D CNN raster channels which are already normalized!),
    optional auxiliary leaf heads, Density-Aware Evidential classification, and Heavy-Tail MDN heads!
    """

    def __init__(self, spec: Any) -> None:
        super().__init__()
        self.spec = spec
        topo = (spec.metadata or {}).get("v3_topology")
        if not isinstance(topo, dict):
            raise ValueError("HierarchicalMultiExpertNet requires spec.metadata['v3_topology']")
        self.topo = topo

        # Compute exact slice offsets for every named input block inside flat X [B, input_dim]
        self.block_slices: dict[str, tuple[int, int]] = {}
        off = 0
        for blk in spec.resolved_blocks:
            self.block_slices[blk.name] = (off, off + blk.dim)
            off += blk.dim

        # Baked optional input preprocessing (mirrors ExpertNet._preprocess_x)
        self.has_input_norm = spec.input_mean is not None or spec.input_scale is not None
        if self.has_input_norm:
            norm_mean = (
                torch.tensor(spec.input_mean, dtype=torch.float32)
                if spec.input_mean is not None
                else torch.zeros((spec.input_dim,), dtype=torch.float32)
            )
            norm_inv_scale = (
                1.0 / torch.clamp(torch.tensor(spec.input_scale, dtype=torch.float32), min=1e-6)
                if spec.input_scale is not None
                else torch.ones((spec.input_dim,), dtype=torch.float32)
            )
            self.register_buffer("norm_mean", norm_mean)
            self.register_buffer("norm_inv_scale", norm_inv_scale)

        # Build Leaf Experts (BidirMultiScaleCNN + fine-grained leaf backbones)
        self.leaf_order: list[dict[str, Any]] = list(topo["leaf_experts"])
        self.leaf_modules = nn.ModuleDict()
        self.aux_heads = nn.ModuleDict()
        token_dim_by_id: dict[str, int] = {}

        for leaf in self.leaf_order:
            lid = str(leaf["id"])
            if leaf["kind"] == "leaf_identity":
                self.leaf_modules[lid] = nn.Identity()
                token_dim_by_id[lid] = int(leaf["token_dim"])
            elif leaf["kind"] == "bidir_cnn":
                self.leaf_modules[lid] = BidirMultiScaleCNN(
                    in_channels=int(leaf["in_channels"]),
                    grid_h=int(leaf["grid_h"]),
                    grid_w=int(leaf["grid_w"]),
                    num_stages=int(leaf["num_stages"]),
                    base_channels=int(leaf["base_channels"]),
                    bidirectional=bool(leaf.get("bidirectional", True)),
                    spatial_attention=bool(leaf.get("spatial_attention", True)),
                    token_dim=int(leaf["token_dim"]),
                    dropout=float(leaf.get("dropout", 0.1)),
                )
                token_dim_by_id[lid] = int(leaf["token_dim"])
            else:
                in_d = int(leaf["input_dim"])
                td = int(leaf["token_dim"])
                self.leaf_modules[lid] = _LeafExpertEncoder(
                    in_d,
                    arch=str(leaf.get("arch", "resmlp")),
                    num_layers=int(leaf.get("num_layers", 2)),
                    hidden_dim=int(leaf.get("hidden_dim", 32)),
                    token_dim=td,
                    dropout=float(leaf.get("dropout", 0.1)),
                    loop_steps=int(leaf.get("loop_steps", 1)),
                    adaptive_halting=bool(leaf.get("adaptive_halting", False)),
                    ponder_prior=float(leaf.get("ponder_prior", 0.25)),
                    ponder_kl_weight=float(leaf.get("ponder_kl_weight", 0.02)),
                    input_injection=bool(leaf.get("input_injection", True)),
                )
                token_dim_by_id[lid] = td
                aux = str(leaf.get("aux_head", "none"))
                if aux in {"regression", "binary"}:
                    self.aux_heads[lid] = nn.Linear(td, 1)

        # Build Hierarchical Convergence, Looped Reasoner & Looped MoE Stages (in exact topological order)
        self.converge_order: list[dict[str, Any]] = list(topo["convergence_stages"])
        self.converge_modules = nn.ModuleDict()
        self._moe_domain_slices: dict[str, tuple[int, int]] = {}
        self._macro_router_info: dict[str, dict[str, Any]] = {}
        self._macro_domain_slices: dict[str, tuple[int, int]] = {}
        self._macro_spec_projs = nn.ModuleDict()
        self._node_owner_domain: dict[str, tuple[str, int]] = {}
        self._macro_last_domain_counts: dict[str, list[int]] = {}

        def _resolve_domain_slice(dom_blk: str, dom_off: int, n_dom: int) -> tuple[int, int] | None:
            blk_name = str(dom_blk or "").strip()
            if blk_name and blk_name in self.block_slices:
                bs0, bs1 = self.block_slices[blk_name]
                bdim = bs1 - bs0
                d0 = (bs1 + dom_off) if dom_off < 0 else (bs0 + dom_off)
                d1 = d0 + n_dom
                if bs0 <= d0 and d1 <= bs1 and bdim >= n_dom:
                    return (d0, d1)
            return None

        for st in self.converge_order:
            cid = str(st["id"])
            st_kind = str(st.get("kind", "attention_converge"))
            in_dims = [token_dim_by_id[str(s)] for s in st["sources"]]
            cond_src = st.get("cond_source")
            cond_d = token_dim_by_id[str(cond_src)] if cond_src else 0
            if st_kind == "looped_moe_reasoner":
                n_dom = int(st.get("num_domains", 4))
                self.converge_modules[cid] = LoopedMoEReasoner(
                    in_dims,
                    hidden_dim=int(st.get("hidden_dim", st["out_dim"])),
                    out_dim=int(st["out_dim"]),
                    core_layers=int(st.get("core_layers", 2)),
                    max_loop_steps=int(st.get("max_loop_steps", 6)),
                    shared_ffn_mult=float(st.get("shared_ffn_mult", 2.0)),
                    expert_ffn_mult=float(st.get("expert_ffn_mult", 2.0)),
                    num_experts=int(st.get("num_experts", 8)),
                    top_k=int(st.get("top_k", 2)),
                    routing_mode=str(st.get("routing_mode", "domain_routed")),
                    num_domains=n_dom,
                    domain_prior_bias=float(st.get("domain_prior_bias", 2.0)),
                    moe_aux_weight=float(st.get("moe_aux_weight", 0.01)),
                    adaptive_halting=bool(st.get("adaptive_halting", True)),
                    ponder_prior=float(st.get("ponder_prior", 0.25)),
                    ponder_kl_weight=float(st.get("ponder_kl_weight", 0.002)),
                    input_injection=str(st.get("input_injection", "gated")),
                    dropout=float(st.get("dropout", 0.25)),
                    cond_dim=cond_d,
                )
                sl = _resolve_domain_slice(
                    str(st.get("domain_block", "cross_asset_ctx")),
                    int(st.get("domain_slice_offset", -n_dom)),
                    n_dom,
                )
                if sl is not None:
                    self._moe_domain_slices[cid] = sl
            elif st_kind == "looped_reasoner":
                self.converge_modules[cid] = LoopedLatentReasoner(
                    in_dims,
                    hidden_dim=int(st.get("hidden_dim", st["out_dim"])),
                    out_dim=int(st["out_dim"]),
                    core_layers=int(st.get("core_layers", 1)),
                    max_loop_steps=int(st.get("max_loop_steps", 6)),
                    ffn_mult=float(st.get("ffn_mult", 2.5)),
                    block_type=str(st.get("block_type", "swiglu_res")),
                    adaptive_halting=bool(st.get("adaptive_halting", True)),
                    ponder_prior=float(st.get("ponder_prior", 0.25)),
                    ponder_kl_weight=float(st.get("ponder_kl_weight", 0.02)),
                    input_injection=str(st.get("input_injection", "gated")),
                    dropout=float(st.get("dropout", 0.15)),
                    cond_dim=cond_d,
                )
            else:
                rmode = str(st.get("routing_mode", "attention_gate"))
                has_shared = bool(st.get("has_shared_branch", True))
                n_dom = int(st.get("num_domains", 5))
                if rmode == "domain_sparse_router":
                    src_ids_s = [str(s) for s in st["sources"]]
                    spec_offset = 1 if has_shared else 0
                    spec_srcs = src_ids_s[spec_offset : spec_offset + n_dom]
                    spec_dims = [token_dim_by_id[s] for s in spec_srcs]
                    if len(set(spec_dims)) == 1:
                        spec_out_dim = spec_dims[0]
                    else:
                        spec_out_dim = int(st["token_dim"])
                        self._macro_spec_projs[cid] = nn.ModuleList(
                            [
                                nn.Linear(sd, spec_out_dim) if sd != spec_out_dim else nn.Identity()
                                for sd in spec_dims
                            ]
                        )
                    eff_in_dims = (
                        [token_dim_by_id[src_ids_s[0]], spec_out_dim] if has_shared else [spec_out_dim]
                    )
                    self.converge_modules[cid] = CrossExpertAttentionConverge(
                        eff_in_dims,
                        token_dim=int(st["token_dim"]),
                        out_dim=int(st["out_dim"]),
                        num_layers=int(st["num_layers"]),
                        num_heads=int(st["num_heads"]),
                        ffn_mult=float(st.get("ffn_mult", 2.0)),
                        routing_mode=rmode,
                        modality_dropout=float(st.get("modality_dropout", 0.15)),
                        dropout=float(st.get("dropout", 0.1)),
                        cond_dim=cond_d,
                        loop_steps=int(st.get("loop_steps", 1)),
                        adaptive_halting=bool(st.get("adaptive_halting", False)),
                        ponder_prior=float(st.get("ponder_prior", 0.25)),
                        ponder_kl_weight=float(st.get("ponder_kl_weight", 0.02)),
                        input_injection=bool(st.get("input_injection", True)),
                        has_shared_branch=has_shared,
                        num_domains=n_dom,
                    )
                    sl = _resolve_domain_slice(
                        str(st.get("domain_block", "domain_routing_5d")),
                        int(st.get("domain_slice_offset", -n_dom)),
                        n_dom,
                    )
                    if sl is not None:
                        self._macro_domain_slices[cid] = sl
                    owner_map = _trace_macro_moe_ownership(self.leaf_order, self.converge_order, st)
                    domain_leaves: list[list[dict[str, Any]]] = [[] for _ in range(n_dom)]
                    domain_stages: list[list[dict[str, Any]]] = [[] for _ in range(n_dom)]
                    for lf in self.leaf_order:
                        lid_o = str(lf["id"])
                        if lid_o in owner_map:
                            d_o = owner_map[lid_o]
                            domain_leaves[d_o].append(lf)
                            self._node_owner_domain[lid_o] = (cid, d_o)
                    for cv in self.converge_order:
                        cid_o = str(cv["id"])
                        if cid_o in owner_map:
                            d_o = owner_map[cid_o]
                            domain_stages[d_o].append(cv)
                            self._node_owner_domain[cid_o] = (cid, d_o)
                    self._macro_router_info[cid] = {
                        "router_id": cid,
                        "has_shared_branch": has_shared,
                        "num_domains": n_dom,
                        "shared_source": src_ids_s[0] if has_shared else None,
                        "specialist_sources": spec_srcs,
                        "spec_out_dim": spec_out_dim,
                        "domain_leaves": domain_leaves,
                        "domain_stages": domain_stages,
                        "owner_map": owner_map,
                    }
                else:
                    if rmode == "hybrid_sparse_router":
                        sl = _resolve_domain_slice(
                            str(st.get("domain_block", "domain_routing_5d")),
                            int(st.get("domain_slice_offset", -n_dom)),
                            n_dom,
                        )
                        if sl is not None:
                            self._macro_domain_slices[cid] = sl
                    self.converge_modules[cid] = CrossExpertAttentionConverge(
                        in_dims,
                        token_dim=int(st["token_dim"]),
                        out_dim=int(st["out_dim"]),
                        num_layers=int(st["num_layers"]),
                        num_heads=int(st["num_heads"]),
                        ffn_mult=float(st.get("ffn_mult", 2.0)),
                        routing_mode=rmode,
                        modality_dropout=float(st.get("modality_dropout", 0.15)),
                        dropout=float(st.get("dropout", 0.1)),
                        cond_dim=cond_d,
                        loop_steps=int(st.get("loop_steps", 1)),
                        adaptive_halting=bool(st.get("adaptive_halting", False)),
                        ponder_prior=float(st.get("ponder_prior", 0.25)),
                        ponder_kl_weight=float(st.get("ponder_kl_weight", 0.02)),
                        input_injection=bool(st.get("input_injection", True)),
                        has_shared_branch=has_shared,
                        num_domains=n_dom,
                    )
            token_dim_by_id[cid] = int(st["out_dim"])

        self.top_node_id = str(self.converge_order[-1]["id"])
        self.trunk_dim = token_dim_by_id[self.top_node_id]

        # Build Probabilistic / Standard Output Heads
        prob_meta = topo.get("probabilistic_heads") or {}
        self.head_modules = nn.ModuleDict()
        self.head_modes: dict[str, str] = {}
        for hname, hspec in spec.resolved_heads.items():
            pm = prob_meta.get(hname) or {}
            if hspec.kind == "categorical" and pm.get("uncertainty_mode") == "evidential":
                self.head_modules[hname] = DensityAwareEvidentialHead(
                    self.trunk_dim,
                    hspec.dim,
                    density_gate=bool(pm.get("density_gate", True)),
                    abstain_vacuity_max=float(pm.get("abstain_vacuity_max", 0.65)),
                )
                self.head_modes[hname] = "evidential"
            elif hspec.kind == "continuous" and str(pm.get("distribution", "point")).startswith("mdn_"):
                self.head_modules[hname] = HeavyTailMDNHead(
                    self.trunk_dim,
                    hspec.dim,
                    num_components=int(pm.get("mdn_components", 4)),
                    dist=str(pm["distribution"]),
                    sigma_min=float(pm.get("mdn_sigma_min", 0.002)),
                    ranges=hspec.ranges,
                )
                self.head_modes[hname] = str(pm["distribution"])
            else:
                from .model import StructuredHead

                self.head_modules[hname] = StructuredHead(self.trunk_dim, hspec)
                self.head_modes[hname] = "standard"

        # Pre-resolve CNN input block slices once at init (avoids dict scan inside every batch forward)
        self._leaf_cnn_slices: dict[str, tuple[int, int]] = {}
        for leaf in self.leaf_order:
            if leaf["kind"] == "bidir_cnn":
                lid = str(leaf["id"])
                explicit_blk = str(leaf.get("input_block") or "").strip()
                if explicit_blk and explicit_blk in self.block_slices:
                    bname = explicit_blk
                else:
                    bname = f"{leaf['name']}_grid"
                    if bname not in self.block_slices:
                        target_d = int(leaf["in_channels"]) * int(leaf["grid_h"]) * int(leaf["grid_w"])
                        for k, (s0, s1) in self.block_slices.items():
                            if (s1 - s0) == target_d:
                                bname = k
                                break
                self._leaf_cnn_slices[lid] = self.block_slices[bname]
        # Runtime toggle (set by CUDA trainer only; never affects ONNX export or CPU inference)
        self._selective_bf16_cnn: bool = False

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def _module_param_counts(self, nid: str) -> tuple[int, int]:
        """Return ``(total_params, active_params)`` for a single leaf or converge node ID."""
        if nid in self.leaf_modules:
            tot = int(sum(p.numel() for p in self.leaf_modules[nid].parameters()))
            if nid in self.aux_heads:
                tot += int(sum(p.numel() for p in self.aux_heads[nid].parameters()))
            return tot, tot
        if nid in self.converge_modules:
            mod = self.converge_modules[nid]
            tot = int(sum(p.numel() for p in mod.parameters()))
            act = mod.count_active_parameters() if isinstance(mod, LoopedMoEReasoner) else tot
            return tot, act
        return 0, 0

    def count_active_parameters(self) -> int:
        """Return active per-sample parameter count (equals total for dense, sparse for MoE & Macro-MoE)."""
        total = self.count_parameters()
        inactive = 0
        # Internal MoE inactive params for unowned stages
        for cid, mod in self.converge_modules.items():
            if cid in self._node_owner_domain:
                continue
            if isinstance(mod, LoopedMoEReasoner):
                inactive += int(sum(p.numel() for p in mod.parameters())) - mod.count_active_parameters()
        # Macro-MoE upstream subgraph sparse dispatch: only 1 of D specialist lanes runs per sample!
        for cid, info in self._macro_router_info.items():
            n_dom = int(info["num_domains"])
            spec_projs = self._macro_spec_projs[cid] if cid in self._macro_spec_projs else None
            dom_tot = [0] * n_dom
            dom_act = [0] * n_dom
            for d in range(n_dom):
                for lf in info["domain_leaves"][d]:
                    t_p, a_p = self._module_param_counts(str(lf["id"]))
                    dom_tot[d] += t_p
                    dom_act[d] += a_p
                for cv in info["domain_stages"][d]:
                    t_p, a_p = self._module_param_counts(str(cv["id"]))
                    dom_tot[d] += t_p
                    dom_act[d] += a_p
                if spec_projs is not None:
                    sp_p = int(sum(p.numel() for p in spec_projs[d].parameters()))
                    dom_tot[d] += sp_p
                    dom_act[d] += sp_p
            max_dom_act = max(dom_act) if dom_act else 0
            inactive += max(0, sum(dom_tot) - max_dom_act)
        return int(max(1, total - inactive))

    def set_active_lanes(
        self,
        *,
        shared: bool = True,
        domains: list[int] | None = None,
        router_and_heads: bool = True,
    ) -> dict[str, int]:
        """Selectively enable/freeze Shared Generalist, Specialist domains, and Router/Heads (2-phase training helper)."""
        active_doms: set[int] | None = set(int(d) for d in domains) if domains is not None else None
        for lid, mod in self.leaf_modules.items():
            own = self._node_owner_domain.get(lid)
            req = shared if own is None else (True if active_doms is None else (own[1] in active_doms))
            for p in mod.parameters():
                p.requires_grad = req
            if lid in self.aux_heads:
                for p in self.aux_heads[lid].parameters():
                    p.requires_grad = req
        for cid, mod in self.converge_modules.items():
            own = self._node_owner_domain.get(cid)
            if cid in self._macro_router_info:
                req = router_and_heads
            elif own is None:
                req = shared
            else:
                req = True if active_doms is None else (own[1] in active_doms)
            for p in mod.parameters():
                p.requires_grad = req
        for cid, proj_list in self._macro_spec_projs.items():
            for d, proj in enumerate(proj_list):
                req = True if active_doms is None else (d in active_doms)
                for p in proj.parameters():
                    p.requires_grad = req
        for p in self.head_modules.parameters():
            p.requires_grad = router_and_heads
        n_train = int(sum(p.numel() for p in self.parameters() if p.requires_grad))
        n_total = self.count_parameters()
        return {"trainable_params": n_train, "frozen_params": n_total - n_train, "total_params": n_total}

    def freeze_lanes(
        self,
        *,
        freeze_shared: bool = False,
        freeze_domains: list[int] | None = None,
        freeze_router_and_heads: bool = False,
    ) -> dict[str, int]:
        """Inverse convenience wrapper around ``set_active_lanes``."""
        all_doms: set[int] = set()
        for info in self._macro_router_info.values():
            all_doms.update(range(int(info["num_domains"])))
        frozen_d = set(int(d) for d in (freeze_domains or []))
        active_d = sorted(all_doms - frozen_d) if all_doms else None
        return self.set_active_lanes(
            shared=not freeze_shared,
            domains=active_d,
            router_and_heads=not freeze_router_and_heads,
        )

    def _slice_leaf_input(self, x_norm: torch.Tensor, x_raw: torch.Tensor, leaf: dict[str, Any]) -> torch.Tensor:
        if leaf["kind"] == "bidir_cnn":
            s0, s1 = self._leaf_cnn_slices[str(leaf["id"])]
            return x_raw[:, s0:s1]
        parts = [x_norm[:, self.block_slices[b][0] : self.block_slices[b][1]] for b in leaf["input_blocks"]]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    def _run_leaf_module(
        self,
        leaf: dict[str, Any],
        x_norm: torch.Tensor,
        x_raw: torch.Tensor,
        *,
        use_cnn_bf16: bool,
    ) -> torch.Tensor:
        lid = str(leaf["id"])
        inp = self._slice_leaf_input(x_norm, x_raw, leaf)
        if use_cnn_bf16 and leaf["kind"] == "bidir_cnn":
            tok = self.leaf_modules[lid](inp.to(dtype=torch.bfloat16))
            return tok.to(dtype=x_norm.dtype)
        return self.leaf_modules[lid](inp)

    def _run_stage_module(
        self,
        st: dict[str, Any],
        src_toks: list[torch.Tensor],
        cond_tok: torch.Tensor | None,
        x_raw: torch.Tensor,
    ) -> torch.Tensor:
        cid = str(st["id"])
        mod = self.converge_modules[cid]
        if isinstance(mod, LoopedMoEReasoner):
            dom_sl = self._moe_domain_slices.get(cid)
            dom_oh = x_raw[:, dom_sl[0] : dom_sl[1]] if dom_sl is not None else None
            return mod(src_toks, cond_token=cond_tok, domain_oh=dom_oh)
        if isinstance(mod, CrossExpertAttentionConverge) and mod.routing_mode == "hybrid_sparse_router":
            dom_sl = self._macro_domain_slices.get(cid)
            dom_oh = x_raw[:, dom_sl[0] : dom_sl[1]] if dom_sl is not None else None
            return mod(src_toks, cond_token=cond_tok, domain_oh=dom_oh)
        return mod(src_toks, cond_token=cond_tok)

    def encode_trunk(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x_norm = (x - self.norm_mean) * self.norm_inv_scale if self.has_input_norm else x
        tokens: dict[str, torch.Tensor] = {}
        use_cnn_bf16 = bool(self._selective_bf16_cnn and x.is_cuda)

        # Standard fast path when no domain_sparse_router Macro-MoE stages exist
        if not self._macro_router_info:
            for leaf in self.leaf_order:
                lid = str(leaf["id"])
                tokens[lid] = self._run_leaf_module(leaf, x_norm, x, use_cnn_bf16=use_cnn_bf16)

            for st in self.converge_order:
                cid = str(st["id"])
                src_toks = [tokens[str(s)] for s in st["sources"]]
                cond_src = st.get("cond_source")
                cond_tok = tokens[str(cond_src)] if cond_src else None
                tokens[cid] = self._run_stage_module(st, src_toks, cond_tok, x)

            return tokens[self.top_node_id], tokens

        # Path B: Static ONNX opset-17 export path (exact mathematical parity with Path A, zero dynamic control flow!)
        if torch.onnx.is_in_onnx_export():
            for leaf in self.leaf_order:
                lid = str(leaf["id"])
                tokens[lid] = self._run_leaf_module(leaf, x_norm, x, use_cnn_bf16=False)

            for st in self.converge_order:
                cid = str(st["id"])
                if cid in self._macro_router_info:
                    info = self._macro_router_info[cid]
                    n_dom = int(info["num_domains"])
                    dom_sl = self._macro_domain_slices.get(cid)
                    if dom_sl is not None:
                        dom_oh = x[:, dom_sl[0] : dom_sl[1]]
                        dom_pos = torch.clamp(dom_oh.to(dtype=x_norm.dtype), min=0.0)
                        dom_sum = dom_pos.sum(dim=-1, keepdim=True)
                        has_dom = (dom_sum > 0.5).to(dtype=x_norm.dtype)
                        dom_idx = torch.argmax(dom_pos, dim=-1)
                        arange_d = torch.arange(n_dom, dtype=torch.long, device=x.device).unsqueeze(0)
                        oh_arg = (dom_idx.unsqueeze(-1) == arange_d).to(dtype=x_norm.dtype)
                        fallback = torch.zeros((1, n_dom), dtype=x_norm.dtype, device=x.device)
                        fallback[:, 0] = 1.0
                        dom_w = has_dom * oh_arg + (1.0 - has_dom) * fallback
                    else:
                        dom_w = torch.zeros((x.shape[0], n_dom), dtype=x_norm.dtype, device=x.device)
                        dom_w[:, 0] = 1.0

                    spec_projs = self._macro_spec_projs[cid] if cid in self._macro_spec_projs else None
                    spec_stack: list[torch.Tensor] = []
                    for d, spec_src_id in enumerate(info["specialist_sources"]):
                        td_tok = tokens[spec_src_id]
                        if spec_projs is not None:
                            td_tok = spec_projs[d](td_tok)
                        spec_stack.append(td_tok.unsqueeze(1))
                    stacked = torch.cat(spec_stack, dim=1)  # [B, D, spec_out_dim]
                    spec_tok = (stacked * dom_w.unsqueeze(-1)).sum(dim=1)

                    cond_src = st.get("cond_source")
                    cond_tok = tokens[str(cond_src)] if cond_src else None
                    router_inputs = (
                        [tokens[str(info["shared_source"])], spec_tok]
                        if info["has_shared_branch"]
                        else [spec_tok]
                    )
                    tokens[cid] = self.converge_modules[cid](router_inputs, cond_token=cond_tok)
                else:
                    src_toks = [tokens[str(s)] for s in st["sources"]]
                    cond_src = st.get("cond_source")
                    cond_tok = tokens[str(cond_src)] if cond_src else None
                    tokens[cid] = self._run_stage_module(st, src_toks, cond_tok, x)

            return tokens[self.top_node_id], tokens

        # Path A: True Upstream Subgraph Sparse Execution (training & batched eval)
        # Clear any previous step telemetry/KL on domain-owned modules so skipped domains hold zero stale graph refs!
        for own_nid in self._node_owner_domain:
            if own_nid in self.leaf_modules:
                mod_own: nn.Module | None = self.leaf_modules[own_nid]
            elif own_nid in self.converge_modules:
                mod_own = self.converge_modules[own_nid]
            else:
                mod_own = None
            if mod_own is not None:
                if hasattr(mod_own, "last_ponder_kl"):
                    mod_own.last_ponder_kl = None
                if hasattr(mod_own, "last_moe_aux_loss"):
                    mod_own.last_moe_aux_loss = None
                if hasattr(mod_own, "last_expected_steps"):
                    mod_own.last_expected_steps = None
                if hasattr(mod_own, "last_halt_probs"):
                    mod_own.last_halt_probs = None

        # 1. Execute all unowned (shared/generalist/conditioning) leaves on full batch x
        for leaf in self.leaf_order:
            lid = str(leaf["id"])
            if lid in self._node_owner_domain:
                continue
            tokens[lid] = self._run_leaf_module(leaf, x_norm, x, use_cnn_bf16=use_cnn_bf16)

        # 2. Execute unowned stages and dispatch domain-owned subgraphs sparsely at each Macro-MoE router
        b = x.shape[0]
        for st in self.converge_order:
            cid = str(st["id"])
            if cid in self._node_owner_domain:
                continue
            if cid in self._macro_router_info:
                info = self._macro_router_info[cid]
                n_dom = int(info["num_domains"])
                dom_sl = self._macro_domain_slices.get(cid)
                if dom_sl is not None:
                    dom_oh = x[:, dom_sl[0] : dom_sl[1]]  # Raw x BEFORE z-score norm!
                    dom_pos = torch.clamp(dom_oh, min=0.0)
                    dom_sum = dom_pos.sum(dim=-1)
                    dom_idx = torch.argmax(dom_pos, dim=-1)
                    dom_idx = torch.where(dom_sum > 0.5, dom_idx, torch.zeros_like(dom_idx))
                else:
                    dom_idx = torch.zeros((b,), dtype=torch.long, device=x.device)

                spec_out_dim = int(info["spec_out_dim"])
                spec_tok = torch.zeros((b, spec_out_dim), dtype=x_norm.dtype, device=x.device)
                spec_projs = self._macro_spec_projs[cid] if cid in self._macro_spec_projs else None
                dom_counts = [0] * n_dom

                for d in range(n_dom):
                    idx_d = torch.nonzero(dom_idx == d, as_tuple=False).squeeze(-1)
                    n_d = int(idx_d.numel())
                    dom_counts[d] = n_d
                    if n_d == 0:
                        # ZERO FLOPs, ZERO VRAM, EXACT 0.0 / None gradient on domain d's entire sub-network!
                        continue
                    x_d = x.index_select(0, idx_d)
                    xn_d = x_norm.index_select(0, idx_d)
                    dom_tokens: dict[str, torch.Tensor] = {}

                    for leaf_d in info["domain_leaves"][d]:
                        lid_d = str(leaf_d["id"])
                        dom_tokens[lid_d] = self._run_leaf_module(leaf_d, xn_d, x_d, use_cnn_bf16=use_cnn_bf16)
                        lmod = self.leaf_modules[lid_d]
                        kl_d = getattr(lmod, "last_ponder_kl", None)
                        if kl_d is not None:
                            lmod.last_ponder_kl = torch.zeros((b,), dtype=kl_d.dtype, device=kl_d.device).index_copy(
                                0, idx_d, kl_d
                            )

                    for st_d in info["domain_stages"][d]:
                        cid_d = str(st_d["id"])
                        s_toks_d = [
                            dom_tokens[str(s)] if str(s) in dom_tokens else tokens[str(s)].index_select(0, idx_d)
                            for s in st_d["sources"]
                        ]
                        c_src_d = st_d.get("cond_source")
                        c_tok_d = (
                            (
                                dom_tokens[str(c_src_d)]
                                if str(c_src_d) in dom_tokens
                                else tokens[str(c_src_d)].index_select(0, idx_d)
                            )
                            if c_src_d
                            else None
                        )
                        dom_tokens[cid_d] = self._run_stage_module(st_d, s_toks_d, c_tok_d, x_d)
                        cmod = self.converge_modules[cid_d]
                        kl_d = getattr(cmod, "last_ponder_kl", None)
                        if kl_d is not None:
                            cmod.last_ponder_kl = torch.zeros((b,), dtype=kl_d.dtype, device=kl_d.device).index_copy(
                                0, idx_d, kl_d
                            )

                    spec_src_id = info["specialist_sources"][d]
                    tok_d = (
                        dom_tokens[spec_src_id]
                        if spec_src_id in dom_tokens
                        else tokens[spec_src_id].index_select(0, idx_d)
                    )
                    if spec_projs is not None:
                        tok_d = spec_projs[d](tok_d)
                    spec_tok = spec_tok.index_copy(0, idx_d, tok_d.to(dtype=spec_tok.dtype))

                self._macro_last_domain_counts[cid] = dom_counts
                cond_src = st.get("cond_source")
                cond_tok = tokens[str(cond_src)] if cond_src else None
                router_inputs = (
                    [tokens[str(info["shared_source"])], spec_tok]
                    if info["has_shared_branch"]
                    else [spec_tok]
                )
                tokens[cid] = self.converge_modules[cid](router_inputs, cond_token=cond_tok)
            else:
                src_toks = [tokens[str(s)] for s in st["sources"]]
                cond_src = st.get("cond_source")
                cond_tok = tokens[str(cond_src)] if cond_src else None
                tokens[cid] = self._run_stage_module(st, src_toks, cond_tok, x)

        return tokens[self.top_node_id], tokens

    def compute_input_norm_dist(self, x: torch.Tensor) -> torch.Tensor:
        """Mean squared z-score magnitude over normalized input dimensions (immune to LayerNorm collapse)."""
        x_norm = (x - self.norm_mean) * self.norm_inv_scale if self.has_input_norm else x
        return (x_norm * x_norm).mean(dim=-1)

    def forward_train(self, x: torch.Tensor) -> tuple[dict[str, Any], torch.Tensor, dict[str, torch.Tensor]]:
        """Full training forward returning raw head payloads, trunk features, and leaf aux outputs."""
        trunk, tokens = self.encode_trunk(x)
        x_dist = self.compute_input_norm_dist(x)
        outs: dict[str, Any] = {}
        for hname, hmod in self.head_modules.items():
            mode = self.head_modes[hname]
            if mode == "evidential":
                assert isinstance(hmod, DensityAwareEvidentialHead)
                outs[hname] = hmod.forward_evidence(trunk, x_norm_dist=x_dist)
            elif mode.startswith("mdn_"):
                assert isinstance(hmod, HeavyTailMDNHead)
                outs[hname] = hmod.forward_params(trunk)
            else:
                outs[hname] = hmod(trunk, x_raw=x)
        aux_outs = {
            lid: aux_mod(tokens[lid])
            for lid, aux_mod in self.aux_heads.items()
            if lid in tokens and tokens[lid].shape[0] == x.shape[0]
        }
        return outs, trunk, aux_outs

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Standard/ONNX forward returning activated/packed tensors per head."""
        trunk, _ = self.encode_trunk(x)
        x_dist = self.compute_input_norm_dist(x)
        outs: dict[str, torch.Tensor] = {}
        for hname, hmod in self.head_modules.items():
            mode = self.head_modes[hname]
            if mode == "evidential":
                outs[hname] = hmod(trunk, x_norm_dist=x_dist)
            elif mode.startswith("mdn_"):
                outs[hname] = hmod(trunk)
            else:
                raw = hmod(trunk, x_raw=x)
                outs[hname] = hmod.apply_predict_activation(raw)
        return outs

    def get_routing_weights(self) -> dict[str, list[float]]:
        """Return latest mean dynamic expert routing weights per attention convergence stage."""
        report: dict[str, list[float]] = {}
        for st in self.converge_order:
            cid = str(st["id"])
            mod = self.converge_modules[cid]
            if isinstance(mod, CrossExpertAttentionConverge) and mod.last_routing_weights is not None:
                w = mod.last_routing_weights.mean(dim=0).cpu().tolist()
                report[cid] = [round(float(v), 4) for v in w]
        return report

    def collect_ponder_kl(self) -> torch.Tensor | None:
        """Sum weighted differentiable PonderNet halting KL penalties across all adaptive looped nodes."""
        total: torch.Tensor | None = None
        for mod in list(self.leaf_modules.values()) + list(self.converge_modules.values()):
            kl = getattr(mod, "last_ponder_kl", None)
            kw = float(getattr(mod, "ponder_kl_weight", 0.0))
            if kl is not None and kw > 0.0:
                term = kw * kl
                total = term if total is None else (total + term)
        return total

    def collect_moe_aux_loss(self) -> torch.Tensor | None:
        """Sum weighted MoE load-balancing auxiliary losses across all LoopedMoEReasoner stages."""
        total: torch.Tensor | None = None
        for mod in self.converge_modules.values():
            if isinstance(mod, LoopedMoEReasoner):
                aux = mod.last_moe_aux_loss
                w = float(mod.moe_aux_weight)
                if aux is not None and w > 0.0:
                    term = w * aux
                    total = term if total is None else (total + term)
        return total

    def get_moe_telemetry(self) -> dict[str, dict[str, Any]]:
        """Return MoE active/total params, routing mode, and expert utilization distribution."""
        out: dict[str, dict[str, Any]] = {}
        for nid, mod in self.converge_modules.items():
            if isinstance(mod, LoopedMoEReasoner):
                row: dict[str, Any] = {
                    "routing_mode": mod.routing_mode,
                    "num_experts": mod.num_experts,
                    "top_k": mod.top_k,
                    "num_domains": mod.num_domains,
                    "total_params": int(sum(p.numel() for p in mod.parameters())),
                    "active_params": mod.count_active_parameters(),
                }
                if mod.last_expert_usage is not None:
                    u = mod.last_expert_usage.mean(dim=0).cpu().tolist()
                    row["expert_usage"] = [round(float(v), 4) for v in u]
                out[str(nid)] = row
        return out

    def get_macro_moe_telemetry(self) -> dict[str, dict[str, Any]]:
        """Return Macro-MoE upstream subgraph sparse router telemetry (per-lane params, active params, gate weights)."""
        out: dict[str, dict[str, Any]] = {}
        for cid, info in self._macro_router_info.items():
            n_dom = int(info["num_domains"])
            spec_projs = self._macro_spec_projs[cid] if cid in self._macro_spec_projs else None
            domain_params: list[int] = []
            for d in range(n_dom):
                dp = 0
                for lf in info["domain_leaves"][d]:
                    dp += self._module_param_counts(str(lf["id"]))[0]
                for cv in info["domain_stages"][d]:
                    dp += self._module_param_counts(str(cv["id"]))[0]
                if spec_projs is not None:
                    dp += int(sum(p.numel() for p in spec_projs[d].parameters()))
                domain_params.append(int(dp))
            router_params = int(sum(p.numel() for p in self.converge_modules[cid].parameters()))
            heads_params = int(sum(p.numel() for p in self.head_modules.parameters()))
            total_params = self.count_parameters()
            shared_params = int(total_params - sum(domain_params) - router_params - heads_params)
            row: dict[str, Any] = {
                "routing_mode": "domain_sparse_router",
                "has_shared_branch": bool(info["has_shared_branch"]),
                "num_domains": n_dom,
                "total_params": total_params,
                "active_params": self.count_active_parameters(),
                "shared_lane_params": shared_params,
                "domain_params": domain_params,
                "router_params": router_params,
                "heads_params": heads_params,
            }
            if cid in self._macro_last_domain_counts:
                row["last_domain_counts"] = list(self._macro_last_domain_counts[cid])
            mod = self.converge_modules[cid]
            if isinstance(mod, CrossExpertAttentionConverge) and mod.last_routing_weights is not None:
                w = mod.last_routing_weights.mean(dim=0).cpu().tolist()
                row["gate_weights"] = [round(float(v), 4) for v in w]
            out[cid] = row
        return out

    def get_loop_telemetry(self) -> dict[str, dict[str, Any]]:
        """Return adaptive reasoning step statistics (E[R], std, halt_probs) per looped module."""
        out: dict[str, dict[str, Any]] = {}
        for nid, mod in list(self.leaf_modules.items()) + list(self.converge_modules.items()):
            exp_s = getattr(mod, "last_expected_steps", None)
            if exp_s is None:
                continue
            max_r = int(getattr(mod, "max_loop_steps", getattr(mod, "loop_steps", 1)))
            if max_r <= 1:
                continue
            row: dict[str, Any] = {
                "max_steps": max_r,
                "adaptive": bool(getattr(mod, "adaptive_halting", False)),
                "mean_steps": round(float(exp_s.mean().item()), 4),
                "std_steps": round(float(exp_s.std(unbiased=False).item()), 4),
            }
            hp = getattr(mod, "last_halt_probs", None)
            if hp is not None:
                row["halt_probs"] = [round(float(v), 4) for v in hp.mean(dim=0).cpu().tolist()]
            out[str(nid)] = row
        return out
