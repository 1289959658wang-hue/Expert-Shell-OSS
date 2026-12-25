"""Honest, minimal-but-complete standalone PyTorch + ONNX + Zero-PyTorch Runtime reference.

Implements the EXACT architectural equivalent of
``showcases/speed_benchmark/graphs/sweep_05_bidir_cnn_xattn.graph.json`` completely by hand:
  - Named 3-block input contract (spatial_map 3x8x16=384D, temporal_telemetry 24D, context_scalars 12D)
  - Baked Z-score normalization buffers (tabular blocks normalized; 2D spatial raster preserved)
  - Bidirectional Multi-Scale 2D CNN (3 stages, CBAM spatial+channel attention, top-down gated FPN)
  - Tabular Leaf Encoders (Pre-LN SwiGLU residual + Pre-LN ResMLP)
  - Cross-Expert Multi-Head Self-Attention + Dynamic Gating Convergence
  - Density-Aware Evidential Classification Head (baked Mahalanobis OOD density gate)
  - Heavy-Tail Student-t Mixture Density Network (MDN) Continuous Head
  - ONNX opset-17 export + numerical parity verification (<= 1e-4)
  - Zero-PyTorch ONNX Runtime wrapper + pure-NumPy Evidential & Student-t MDN decoders
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Mapping
import warnings

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# SECTION: Input Contract & Baked Z-Score Calibration
# ==============================================================================

INPUT_BLOCKS: tuple[tuple[str, int], ...] = (
    ("spatial_map", 384),        # 3 x 8 x 16 2D spatial grid
    ("temporal_telemetry", 24),  # continuous kinematics / sensor state
    ("context_scalars", 12),     # regime context scalars + 4D one-hot
)
TOTAL_INPUT_DIM: int = sum(dim for _, dim in INPUT_BLOCKS)
ACTION_CLASSES: tuple[str, ...] = ("idle", "advance", "evade", "interact")


def compute_block_slices(blocks: tuple[tuple[str, int], ...]) -> dict[str, tuple[int, int]]:
    slices: dict[str, tuple[int, int]] = {}
    offset = 0
    for name, dim in blocks:
        slices[name] = (offset, offset + dim)
        offset += dim
    return slices


def fit_tabular_zscore(x_cal: np.ndarray, cnn_slice: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    mean = x_cal.mean(axis=0).astype(np.float32)
    scale = x_cal.std(axis=0).astype(np.float32)
    scale = np.where(scale >= 1e-6, scale, 1.0).astype(np.float32)
    s0, s1 = cnn_slice
    mean[s0:s1] = 0.0
    scale[s0:s1] = 1.0
    return mean, scale


# ==============================================================================
# SECTION: Bidirectional Multi-Scale 2D CNN Encoder
# ==============================================================================


class SpatialChannelAttention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        mid = max(8, channels // 4)
        self.ch_mlp = nn.Sequential(nn.Linear(channels, mid), nn.SiLU(), nn.Linear(mid, channels))
        self.sp_conv = nn.Conv2d(2, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ch_w = torch.sigmoid(self.ch_mlp(x.mean(dim=(2, 3))) + self.ch_mlp(x.amax(dim=(2, 3))))
        x = x * ch_w.unsqueeze(-1).unsqueeze(-1)
        sp_in = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.sp_conv(sp_in))


class ResidualConvStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        groups = min(8, out_ch)
        while out_ch % groups != 0 and groups > 1:
            groups -= 1
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )
        self.attn = SpatialChannelAttention(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = F.silu(self.norm2(self.conv2(h)) + self.skip(x))
        return self.attn(h)


class HandwrittenBidirCNN(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        grid_h: int = 8,
        grid_w: int = 16,
        num_stages: int = 3,
        base_channels: int = 16,
        token_dim: int = 48,
    ) -> None:
        super().__init__()
        self.in_channels, self.grid_h, self.grid_w = in_channels, grid_h, grid_w
        self.num_stages = num_stages
        self.bu_stages = nn.ModuleList()
        self.stage_channels: list[int] = []
        prev_c, cur_h, cur_w = in_channels, grid_h, grid_w
        for s in range(num_stages):
            c_out = min(256, base_channels * (2 ** min(s, 2)))
            stride = 1 if s == 0 else (2 if min(cur_h, cur_w) >= 4 else 1)
            self.bu_stages.append(ResidualConvStage(prev_c, c_out, stride=stride))
            self.stage_channels.append(c_out)
            prev_c = c_out
            if stride == 2:
                cur_h, cur_w = (cur_h + 1) // 2, (cur_w + 1) // 2

        self.td_laterals = nn.ModuleList()
        self.td_gates = nn.ModuleList()
        self.td_refines = nn.ModuleList()
        for s in range(num_stages - 1, 0, -1):
            c_hi, c_lo = self.stage_channels[s], self.stage_channels[s - 1]
            self.td_laterals.append(nn.Conv2d(c_hi, c_lo, kernel_size=1))
            self.td_gates.append(nn.Conv2d(c_hi, c_lo, kernel_size=1))
            self.td_refines.append(ResidualConvStage(c_lo, c_lo, stride=1))

        fused_c = 2 * sum(self.stage_channels)
        self.out_proj = nn.Sequential(nn.Linear(fused_c, token_dim), nn.LayerNorm(token_dim), nn.SiLU())

    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        h = x_flat.view(x_flat.shape[0], self.in_channels, self.grid_h, self.grid_w)
        bu_feats: list[torch.Tensor] = []
        for stage in self.bu_stages:
            h = stage(h)
            bu_feats.append(h)

        td_feats: list[torch.Tensor | None] = [None] * self.num_stages
        td_feats[-1] = bu_feats[-1]
        cur = bu_feats[-1]
        for rev_i, s in enumerate(range(self.num_stages - 2, -1, -1)):
            target_f = bu_feats[s]
            up = F.interpolate(cur, size=(target_f.shape[2], target_f.shape[3]), mode="bilinear", align_corners=False)
            fused = target_f * (0.5 + torch.sigmoid(self.td_gates[rev_i](up))) + self.td_laterals[rev_i](up)
            cur = self.td_refines[rev_i](fused)
            td_feats[s] = cur

        pooled = []
        for feat in td_feats:
            assert feat is not None
            pooled.extend([feat.mean(dim=(2, 3)), feat.amax(dim=(2, 3))])
        return self.out_proj(torch.cat(pooled, dim=-1))


# ==============================================================================
# SECTION: Tabular Leaf Encoders (SwiGLU-Res & Pre-LN ResMLP)
# ==============================================================================


class SwiGLUResBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff)
        self.w_down = nn.Linear(d_ff, d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        gate, up = torch.chunk(self.w_gate_up(self.norm(h)), 2, dim=-1)
        return h + self.w_down(F.silu(gate) * up)


class ResMLPBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.fc2(F.gelu(self.fc1(self.norm(h))))


class TabularLeafEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, token_dim: int, num_layers: int, use_swiglu: bool) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        blk_cls = SwiGLUResBlock if use_swiglu else ResMLPBlock
        self.blocks = nn.ModuleList([blk_cls(hidden_dim, hidden_dim * 2) for _ in range(num_layers)])
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, token_dim) if hidden_dim != token_dim else nn.Identity(),
            nn.LayerNorm(token_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(h)


# ==============================================================================
# SECTION: Cross-Expert Multi-Head Attention Convergence
# ==============================================================================


class CrossExpertAttention(nn.Module):
    def __init__(self, in_dims: list[int], token_dim: int = 48, out_dim: int = 64, num_heads: int = 4) -> None:
        super().__init__()
        self.token_dim = token_dim
        self.num_heads = num_heads
        self.head_dim = token_dim // num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.in_projs = nn.ModuleList([nn.Linear(d, token_dim) if d != token_dim else nn.Identity() for d in in_dims])
        self.expert_pos = nn.Parameter(torch.randn(1, len(in_dims), token_dim) * 0.02)
        self.norm1 = nn.LayerNorm(token_dim)
        self.qkv = nn.Linear(token_dim, 3 * token_dim)
        self.attn_proj = nn.Linear(token_dim, token_dim)
        self.norm2 = nn.LayerNorm(token_dim)
        self.ff1 = nn.Linear(token_dim, token_dim * 2)
        self.ff2 = nn.Linear(token_dim * 2, token_dim)
        self.post_norm = nn.LayerNorm(token_dim)
        self.gate_scorer = nn.Sequential(nn.Linear(token_dim, token_dim // 2), nn.SiLU(), nn.Linear(token_dim // 2, 1))
        self.out_proj = nn.Sequential(nn.Linear(token_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, tokens: list[torch.Tensor]) -> torch.Tensor:
        x = torch.cat([p(t).unsqueeze(1) for p, t in zip(self.in_projs, tokens)], dim=1) + self.expert_pos
        b, m, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, m, 3, self.num_heads, self.head_dim)
        q, k, v = [qkv[:, :, i].transpose(1, 2) for i in range(3)]
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, m, d)
        x = x + self.attn_proj(ctx)
        x = x + self.ff2(F.gelu(self.ff1(self.norm2(x))))
        x_norm = self.post_norm(x)
        weights = torch.softmax(self.gate_scorer(x_norm).squeeze(-1), dim=-1)
        pooled = torch.sum(x_norm * weights.unsqueeze(-1), dim=1)
        return self.out_proj(pooled)


# ==============================================================================
# SECTION: Density-Aware Evidential Classification Head
# ==============================================================================


class HandwrittenEvidentialHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 4, density_beta: float = 0.5) -> None:
        super().__init__()
        self.in_dim, self.num_classes = in_dim, num_classes
        self.proj = nn.Linear(in_dim, num_classes)
        self.register_buffer("latent_mean", torch.zeros(in_dim))
        self.register_buffer("latent_inv_var", torch.ones(in_dim))
        self.register_buffer("dist_baseline", torch.tensor(1.0))
        self.register_buffer("dist_scale", torch.tensor(1.0))
        self.register_buffer("in_dist_baseline", torch.tensor(2.0))
        self.register_buffer("in_dist_scale", torch.tensor(1.0))
        self.register_buffer("density_beta", torch.tensor(float(density_beta)))
        self.register_buffer("density_fitted", torch.tensor(0.0))

    @torch.no_grad()
    def fit_density(self, h_train: torch.Tensor, x_dist_train: torch.Tensor) -> None:
        mean = h_train.mean(dim=0)
        var = h_train.var(dim=0, unbiased=False)
        inv_var = 1.0 / (var + torch.clamp(var.mean() * 0.10, min=1e-4))
        d2 = (((h_train - mean) ** 2) * inv_var).mean(dim=-1).cpu().numpy()
        self.latent_mean.copy_(mean)
        self.latent_inv_var.copy_(inv_var)
        self.dist_baseline.fill_(float(np.percentile(d2, 80.0)))
        self.dist_scale.fill_(max(0.05, float(np.std(d2))))
        xd = x_dist_train.cpu().numpy()
        self.in_dist_baseline.fill_(float(np.percentile(xd, 80.0)))
        self.in_dist_scale.fill_(max(0.10, float(np.std(xd))))
        self.density_fitted.fill_(1.0)

    def forward(self, h: torch.Tensor, x_norm_dist: torch.Tensor) -> torch.Tensor:
        d2 = (((h - self.latent_mean) ** 2) * self.latent_inv_var).mean(dim=-1, keepdim=True)
        z_lat = torch.clamp((d2 - self.dist_baseline) / self.dist_scale, min=0.0)
        z_in = torch.clamp((x_norm_dist.unsqueeze(-1) - self.in_dist_baseline) / self.in_dist_scale, min=0.0)
        gate = 1.0 - self.density_fitted + self.density_fitted * torch.exp(-self.density_beta * torch.maximum(z_lat, 0.5 * z_in))
        evidence = gate * F.softplus(self.proj(h))
        alpha = evidence + 1.0
        strength = alpha.sum(dim=-1, keepdim=True)
        probs = alpha / strength
        vacuity = float(self.num_classes) / strength
        return torch.cat([probs, vacuity, evidence.sum(dim=-1, keepdim=True)], dim=-1)


# ==============================================================================
# SECTION: Heavy-Tail Student-t MDN Continuous Head
# ==============================================================================


class HandwrittenStudentTMDNHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2, num_components: int = 4, sigma_min: float = 0.002) -> None:
        super().__init__()
        self.out_dim, self.num_components, self.sigma_min = out_dim, num_components, sigma_min
        flat = out_dim * num_components
        self.pi_proj = nn.Linear(in_dim, flat)
        self.mu_proj = nn.Linear(in_dim, flat)
        self.sigma_proj = nn.Linear(in_dim, flat)
        self.df_proj = nn.Linear(in_dim, flat)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b = h.shape[0]
        pi = torch.softmax(self.pi_proj(h).view(b, self.out_dim, self.num_components), dim=-1)
        mu = torch.tanh(self.mu_proj(h).view(b, self.out_dim, self.num_components))
        sigma = torch.clamp(self.sigma_min + F.softplus(self.sigma_proj(h).view(b, self.out_dim, self.num_components)), min=self.sigma_min, max=0.50)
        df = 2.5 + 27.5 * torch.sigmoid(self.df_proj(h).view(b, self.out_dim, self.num_components))
        return torch.cat([pi, mu, sigma, df], dim=-1)


# ==============================================================================
# SECTION: Full DAG Assembly, ONNX Export & Parity Verification
# ==============================================================================


class HandwrittenMultiExpertNet(nn.Module):
    def __init__(self, norm_mean: np.ndarray, norm_scale: np.ndarray) -> None:
        super().__init__()
        self.slices = compute_block_slices(INPUT_BLOCKS)
        self.register_buffer("norm_mean", torch.tensor(norm_mean, dtype=torch.float32))
        self.register_buffer("norm_inv_scale", 1.0 / torch.clamp(torch.tensor(norm_scale, dtype=torch.float32), min=1e-6))
        self.spatial_cnn = HandwrittenBidirCNN(in_channels=3, grid_h=8, grid_w=16, num_stages=3, base_channels=16, token_dim=48)
        self.telemetry_enc = TabularLeafEncoder(in_dim=24, hidden_dim=48, token_dim=48, num_layers=2, use_swiglu=True)
        self.context_enc = TabularLeafEncoder(in_dim=12, hidden_dim=32, token_dim=32, num_layers=1, use_swiglu=False)
        self.converge = CrossExpertAttention([48, 48, 32], token_dim=48, out_dim=64, num_heads=4)
        self.action_head = HandwrittenEvidentialHead(in_dim=64, num_classes=4)
        self.control_head = HandwrittenStudentTMDNHead(in_dim=64, out_dim=2, num_components=4)

    def encode_trunk(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_norm = (x - self.norm_mean) * self.norm_inv_scale
        s_sp0, s_sp1 = self.slices["spatial_map"]
        s_te0, s_te1 = self.slices["temporal_telemetry"]
        s_cx0, s_cx1 = self.slices["context_scalars"]
        tok_sp = self.spatial_cnn(x[:, s_sp0:s_sp1])
        tok_te = self.telemetry_enc(x_norm[:, s_te0:s_te1])
        tok_cx = self.context_enc(x_norm[:, s_cx0:s_cx1])
        trunk = self.converge([tok_sp, tok_te, tok_cx])
        x_dist = (x_norm * x_norm).mean(dim=-1)
        return trunk, x_dist

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trunk, x_dist = self.encode_trunk(x)
        return self.action_head(trunk, x_dist), self.control_head(trunk)


def export_and_verify_onnx(model: HandwrittenMultiExpertNet, onnx_path: Path, x_test: np.ndarray) -> float:
    model.eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, TOTAL_INPUT_DIM, dtype=torch.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            dynamo=False,
            input_names=["input"],
            output_names=["action", "control"],
            opset_version=17,
            dynamic_axes={"input": {0: "batch"}, "action": {0: "batch"}, "control": {0: "batch"}},
        )
    with torch.inference_mode():
        pt_act, pt_ctrl = model(torch.from_numpy(x_test))
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    ox_act, ox_ctrl = sess.run(["action", "control"], {"input": x_test})
    max_diff = float(max(np.max(np.abs(pt_act.numpy() - ox_act)), np.max(np.abs(pt_ctrl.numpy() - ox_ctrl))))
    if max_diff > 1e-4:
        raise AssertionError(f"ONNX parity failed: max_abs_diff={max_diff:.6g}")
    return max_diff


# ==============================================================================
# SECTION: Zero-PyTorch ONNX Runtime & Evidential/MDN Decoders
# ==============================================================================


def decode_evidential_np(packed: np.ndarray, num_classes: int = 4, vacuity_max: float = 0.65) -> dict[str, Any]:
    arr = np.asarray(packed, dtype=np.float64).reshape(-1)
    probs = np.clip(arr[:num_classes], 1e-8, 1.0)
    probs = probs / float(np.sum(probs))
    vacuity = float(np.clip(arr[num_classes], 0.0, 1.0))
    ev_sum = float(max(0.0, arr[num_classes + 1]))
    aleatoric = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
    act_id = int(np.argmax(probs))
    return {
        "action": act_id,
        "label": ACTION_CLASSES[act_id],
        "probs": probs.astype(np.float32).tolist(),
        "vacuity": round(vacuity, 5),
        "aleatoric": round(aleatoric, 5),
        "evidence_sum": round(ev_sum, 4),
        "abstain": bool(vacuity > vacuity_max),
    }


def decode_mdn_student_t_np(packed: np.ndarray, num_components: int = 4) -> dict[str, Any]:
    arr = np.asarray(packed, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    m = num_components
    pi = np.clip(arr[:, 0:m], 1e-8, 1.0)
    pi = pi / np.sum(pi, axis=-1, keepdims=True)
    mu = arr[:, m : 2 * m]
    sigma = np.maximum(arr[:, 2 * m : 3 * m], 1e-6)
    df = arr[:, 3 * m : 4 * m]
    mean = np.sum(pi * mu, axis=-1)
    comp_var = (sigma * sigma) * (df / np.maximum(df - 2.0, 0.2))
    aleatoric_var = np.sum(pi * comp_var, axis=-1)
    epistemic_var = np.sum(pi * ((mu - mean[:, None]) ** 2), axis=-1)
    total_std = np.sqrt(np.maximum(aleatoric_var + epistemic_var, 1e-12))
    return {
        "values": [round(float(v), 6) for v in mean.tolist()],
        "total_std": [round(float(v), 6) for v in total_std.tolist()],
        "aleatoric_std": [round(float(v), 6) for v in np.sqrt(np.maximum(aleatoric_var, 1e-12)).tolist()],
        "epistemic_std": [round(float(v), 6) for v in np.sqrt(np.maximum(epistemic_var, 1e-12)).tolist()],
        "ci90_lo": [round(float(v), 6) for v in (mean - 1.645 * total_std).tolist()],
        "ci90_hi": [round(float(v), 6) for v in (mean + 1.645 * total_std).tolist()],
    }


class HandwrittenOnnxRunner:
    def __init__(self, onnx_path: Path, cpu_threads: int = 2) -> None:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(cpu_threads)
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def assemble_blocks(self, blocks: Mapping[str, np.ndarray]) -> np.ndarray:
        parts: list[np.ndarray] = []
        for name, expected_dim in INPUT_BLOCKS:
            if name not in blocks:
                raise KeyError(f"Missing input block {name!r}")
            arr = np.asarray(blocks[name], dtype=np.float32).reshape(-1)
            if arr.shape[0] != expected_dim:
                raise ValueError(f"Block {name!r} dim {arr.shape[0]} != {expected_dim}")
            parts.append(arr)
        return np.concatenate(parts, axis=0)

    def act(self, blocks: Mapping[str, np.ndarray]) -> dict[str, Any]:
        t0 = time.perf_counter()
        x = self.assemble_blocks(blocks)[None, :]
        act_raw, ctrl_raw = self._sess.run(["action", "control"], {"input": x})
        return {
            "heads": {
                "action": decode_evidential_np(act_raw[0], num_classes=4),
                "control": decode_mdn_student_t_np(ctrl_raw[0], num_components=4),
            },
            "infer_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }


def run_handwritten_pipeline(out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    x_cal = rng.normal(0.0, 0.5, size=(32, TOTAL_INPUT_DIM)).astype(np.float32)
    slices = compute_block_slices(INPUT_BLOCKS)
    mean, scale = fit_tabular_zscore(x_cal, slices["spatial_map"])

    torch.manual_seed(42)
    model = HandwrittenMultiExpertNet(mean, scale).eval()
    with torch.inference_mode():
        trunk_cal, x_dist_cal = model.encode_trunk(torch.from_numpy(x_cal))
        model.action_head.fit_density(trunk_cal, x_dist_cal)

    onnx_path = out_dir / "handwritten_model.onnx"
    max_diff = export_and_verify_onnx(model, onnx_path, x_cal[:4])
    runner = HandwrittenOnnxRunner(onnx_path, cpu_threads=2)
    s_sp0, s_sp1 = slices["spatial_map"]
    s_te0, s_te1 = slices["temporal_telemetry"]
    s_cx0, s_cx1 = slices["context_scalars"]
    decision = runner.act(
        {
            "spatial_map": x_cal[0, s_sp0:s_sp1],
            "temporal_telemetry": x_cal[0, s_te0:s_te1],
            "context_scalars": x_cal[0, s_cx0:s_cx1],
        }
    )
    return {
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "max_abs_diff": float(f"{max_diff:.3e}"),
        "parity_ok": bool(max_diff <= 1e-4),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "sample_action": decision["heads"]["action"]["label"],
        "sample_control": decision["heads"]["control"]["values"],
    }


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parents[2] / "artifacts" / "showcases" / "speed_benchmark" / "ref_handwritten"
    print(json.dumps(run_handwritten_pipeline(default_out), indent=2))
