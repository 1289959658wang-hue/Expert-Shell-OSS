"""Unified PyTorch decision network supporting v1 MLP/LR and v2 scalable architectures.

Supported backbones:
  - ``linear``: direct projection (logistic / linear / softmax regression)
  - ``mlp``: standard feedforward MLP (100% state_dict compatible with v1)
  - ``resmlp``: Pre-LayerNorm residual MLP stack with optional FiLM conditioning
  - ``swiglu_res``: Pre-LayerNorm SwiGLU residual stack with optional FiLM conditioning

Supported temporal modes:
  - ``none``: stateless single-frame feedforward
  - ``frame_stack``: stateless stacked-frame feedforward (sliding window managed at runtime)
  - ``gru``: stateful GRU recurrent layer with explicit ``(h_in -> h_out)`` ONNX support

Supported heads (single-head or multi-head dict):
  - ``binary``, ``multi_binary``, ``categorical``, ``continuous``, ``regression``, ``trajectory``
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spec import HeadSpec, ModelSpec


def _activation(name: str) -> nn.Module:
    return {
        "gelu": nn.GELU,
        "relu": nn.ReLU,
        "silu": nn.SiLU,
        "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh,
    }[name]()


class PreLNResBlock(nn.Module):
    """Pre-LayerNorm Residual MLP block with optional FiLM conditioning."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        activation: str = "gelu",
        dropout: float = 0.0,
        cond_dim: int = 0,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.film = nn.Linear(cond_dim, 2 * d_model) if cond_dim > 0 else None
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = _activation(activation)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(d_ff, d_model)

        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        nn.init.xavier_uniform_(self.fc1.weight, gain=1.0)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight, gain=0.5)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor, cond_emb: torch.Tensor | None = None) -> torch.Tensor:
        h_n = self.norm(h)
        if self.film is not None and cond_emb is not None:
            gamma, beta = torch.chunk(self.film(cond_emb), 2, dim=-1)
            h_n = h_n * (1.0 + 0.75 * torch.tanh(gamma)) + beta
        ff = self.fc2(self.drop(self.act(self.fc1(h_n))))
        return h + self.drop(ff)


class PreLNSwiGLUBlock(nn.Module):
    """Pre-LayerNorm SwiGLU Residual block with optional FiLM conditioning."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        cond_dim: int = 0,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.film = nn.Linear(cond_dim, 2 * d_model) if cond_dim > 0 else None
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff)
        self.w_down = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        nn.init.xavier_uniform_(self.w_gate_up.weight, gain=1.0)
        nn.init.zeros_(self.w_gate_up.bias)
        nn.init.xavier_uniform_(self.w_down.weight, gain=0.5)
        nn.init.zeros_(self.w_down.bias)

    def forward(self, h: torch.Tensor, cond_emb: torch.Tensor | None = None) -> torch.Tensor:
        h_n = self.norm(h)
        if self.film is not None and cond_emb is not None:
            gamma, beta = torch.chunk(self.film(cond_emb), 2, dim=-1)
            h_n = h_n * (1.0 + 0.75 * torch.tanh(gamma)) + beta
        gate, up = torch.chunk(self.w_gate_up(h_n), 2, dim=-1)
        ff = self.w_down(self.drop(F.silu(gate) * up))
        return h + self.drop(ff)


class SpecialistSubHead(nn.Module):
    """Compact 2-layer LayerNorm+SiLU specialist head for structured/trajectory heads."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(hidden_dim, out_dim)

        nn.init.xavier_uniform_(self.fc1.weight, gain=1.0)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight, gain=0.25)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.silu(self.norm(self.fc1(x)))))


class StructuredHead(nn.Module):
    """Unified output head handling binary, multi_binary, categorical, continuous, regression, and trajectory."""

    def __init__(
        self,
        in_dim: int,
        hspec: HeadSpec,
        *,
        cond_dim: int = 0,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.hspec = hspec
        eff_in = in_dim + (cond_dim if hspec.cond_skip else 0)
        self.eff_in = eff_in
        self.cond_skip = bool(hspec.cond_skip and cond_dim > 0)

        # Build projection(s)
        self.cascaded_specs: list[dict[str, Any]] | None = None
        if hspec.cascaded_groups:
            self.cascaded_specs = list(hspec.cascaded_groups)
            self.sub_heads = nn.ModuleDict()
            dim_by_group: dict[str, int] = {}
            for g in self.cascaded_specs:
                gname = str(g["name"])
                gdim = int(g["dim"]) * hspec.horizon
                deps = [str(d) for d in g.get("depends_on", [])]
                dep_dim = sum(dim_by_group[d] for d in deps)
                ghidden = int(g.get("hidden_dim") or hspec.hidden_dim or max(64, gdim))
                gdrop = float(g.get("dropout", hspec.dropout))
                self.sub_heads[gname] = SpecialistSubHead(
                    eff_in + dep_dim, ghidden, gdim, dropout=gdrop
                )
                dim_by_group[gname] = gdim
            self.proj = None
        elif hspec.hidden_dim is not None:
            self.proj = SpecialistSubHead(
                eff_in, int(hspec.hidden_dim), hspec.flat_dim, dropout=hspec.dropout
            )
            self.sub_heads = None
        else:
            self.proj = nn.Linear(eff_in, hspec.flat_dim)
            if activation == "relu":
                nn.init.kaiming_normal_(self.proj.weight, nonlinearity="relu")
            else:
                nn.init.xavier_normal_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
            self.sub_heads = None

        # Output bounds
        if hspec.ranges is not None:
            bounds = torch.tensor(hspec.ranges, dtype=torch.float32)
            lo = bounds[:, 0]
            hi = bounds[:, 1]
            if hspec.kind == "trajectory":
                self.register_buffer("lo", lo.view(1, 1, hspec.dim))
                self.register_buffer("hi", hi.view(1, 1, hspec.dim))
                self.register_buffer("out_mid", (0.5 * (lo + hi)).view(1, 1, hspec.dim))
                self.register_buffer("out_half", (0.5 * (hi - lo)).view(1, 1, hspec.dim))
            else:
                self.register_buffer("lo", lo)
                self.register_buffer("hi", hi)
                self.register_buffer("out_mid", 0.5 * (lo + hi))
                self.register_buffer("out_half", 0.5 * (hi - lo))

        # Optional kinematic C^1 inertia anchor for continuous trajectory heads
        self.has_kinematic_anchor = bool(hspec.kinematic_anchor and hspec.kind == "trajectory")
        if self.has_kinematic_anchor:
            ka = hspec.kinematic_anchor
            assert ka is not None
            self.ka_p0_slice = (int(ka["p0_slice"][0]), int(ka["p0_slice"][1]))
            self.ka_v0_slice = (int(ka["v0_slice"][0]), int(ka["v0_slice"][1]))
            dt = float(ka.get("dt", 0.20))
            t_steps = torch.arange(1, hspec.horizon + 1, dtype=torch.float32) * dt
            delta_scale = torch.tensor(
                ka.get("delta_scale", [1.0] * hspec.dim), dtype=torch.float32
            ).view(1, 1, hspec.dim)
            step_ramp = torch.tensor(
                ka.get("step_ramp", [1.0] * hspec.horizon), dtype=torch.float32
            ).view(1, hspec.horizon, 1)
            p0_clip_lo = torch.tensor(
                ka.get("p0_clip_lo", [-1e6] * hspec.dim), dtype=torch.float32
            ).view(1, hspec.dim)
            p0_clip_hi = torch.tensor(
                ka.get("p0_clip_hi", [1e6] * hspec.dim), dtype=torch.float32
            ).view(1, hspec.dim)
            v0_clip_abs = torch.tensor(
                ka.get("v0_clip_abs", [1e6] * hspec.dim), dtype=torch.float32
            ).view(1, hspec.dim)
            self.ka_tau_lo = float(ka.get("tau_v_lo", 0.05))
            self.ka_tau_hi = float(ka.get("tau_v_hi", 0.42))
            self.register_buffer("ka_t_steps", t_steps.view(1, hspec.horizon, 1))
            self.register_buffer("ka_delta_scale", delta_scale)
            self.register_buffer("ka_step_ramp", step_ramp)
            self.register_buffer("ka_p0_clip_lo", p0_clip_lo)
            self.register_buffer("ka_p0_clip_hi", p0_clip_hi)
            self.register_buffer("ka_v0_clip_abs", v0_clip_abs)
            self.tau_v_logit = nn.Parameter(torch.zeros((1, 1, hspec.dim), dtype=torch.float32))

    def _soft_clamp(self, raw: torch.Tensor) -> torch.Tensor:
        u = (raw - self.out_mid) / self.out_half
        s = 0.86
        rem = 1.0 - s
        abs_u = torch.abs(u)
        excess = torch.clamp(abs_u - s, min=0.0)
        u_soft_abs = torch.where(abs_u <= s, abs_u, s + rem * torch.tanh(excess / rem))
        u_sign = torch.where(u >= 0.0, torch.ones_like(u), -torch.ones_like(u))
        return self.out_mid + self.out_half * (u_sign * u_soft_abs)

    def _apply_bounds(self, raw: torch.Tensor) -> torch.Tensor:
        if self.hspec.ranges is None or self.hspec.bound_mode == "none":
            return raw
        if self.hspec.bound_mode == "soft_clamp":
            return self._soft_clamp(raw)
        return self.lo + (self.hi - self.lo) * torch.sigmoid(raw)

    def forward(
        self,
        feat: torch.Tensor,
        *,
        cond_raw: torch.Tensor | None = None,
        x_raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inp = torch.cat([feat, cond_raw], dim=-1) if (self.cond_skip and cond_raw is not None) else feat
        lead_shape = inp.shape[:-1]

        if self.cascaded_specs is not None and self.sub_heads is not None:
            outs_by_name: dict[str, torch.Tensor] = {}
            ordered_chunks: list[torch.Tensor] = []
            for g in self.cascaded_specs:
                gname = str(g["name"])
                gdim = int(g["dim"])
                deps = [str(d) for d in g.get("depends_on", [])]
                if deps:
                    ctx_parts = [torch.tanh(outs_by_name[d] * 0.5) for d in deps]
                    g_in = torch.cat([inp, *ctx_parts], dim=-1)
                else:
                    g_in = inp
                g_out = self.sub_heads[gname](g_in)
                outs_by_name[gname] = g_out
                if self.hspec.kind == "trajectory":
                    ordered_chunks.append(g_out.view(*lead_shape, self.hspec.horizon, gdim))
                else:
                    ordered_chunks.append(g_out)
            z = torch.cat(ordered_chunks, dim=-1)
        else:
            assert self.proj is not None
            z = self.proj(inp)
            if self.hspec.kind == "trajectory":
                z = z.view(*lead_shape, self.hspec.horizon, self.hspec.dim)

        if self.hspec.kind == "trajectory":
            if self.has_kinematic_anchor and x_raw is not None:
                p0 = torch.clamp(
                    x_raw[..., self.ka_p0_slice[0] : self.ka_p0_slice[1]],
                    self.ka_p0_clip_lo,
                    self.ka_p0_clip_hi,
                )
                v0 = torch.clamp(
                    x_raw[..., self.ka_v0_slice[0] : self.ka_v0_slice[1]],
                    -self.ka_v0_clip_abs,
                    self.ka_v0_clip_abs,
                )
                tau_v = self.ka_tau_lo + (self.ka_tau_hi - self.ka_tau_lo) * torch.sigmoid(
                    self.tau_v_logit
                )
                gamma_k = tau_v * (1.0 - torch.exp(-self.ka_t_steps / tau_v))
                p_inertia = p0.unsqueeze(-2) + gamma_k * v0.unsqueeze(-2)
                z = p_inertia + z * self.ka_delta_scale * self.ka_step_ramp
            return self._apply_bounds(z)

        if self.hspec.kind == "continuous":
            return self._apply_bounds(z)
        return z

    def apply_predict_activation(self, raw_out: torch.Tensor) -> torch.Tensor:
        if self.hspec.export_activation == "none":
            return raw_out
        if self.hspec.kind in {"binary", "multi_binary"}:
            return torch.sigmoid(raw_out)
        if self.hspec.kind == "categorical":
            return torch.softmax(raw_out, dim=-1)
        return raw_out


class ExpertNet(nn.Module):
    """Unified parameter-scalable decision network (v1 + v2 backward compatible)."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self._is_v1_simple = (
            spec.arch in {"linear", "mlp"}
            and spec.norm == "none"
            and spec.temporal_mode not in {"gru", "causal_tcn"}
            and spec.heads is None
            and spec.head in {"binary", "multi_binary", "continuous"}
            and spec.head_hidden_dim is None
            and spec.cascaded_groups is None
            and spec.film_cond_slice is None
            and (spec.bound_mode in {None, "sigmoid"})
        )

        # --- Stage 1: Baked Input Preprocessing + Optional Explicit Input Mask ---
        self.has_input_norm = (
            spec.input_mean is not None
            or spec.input_scale is not None
            or spec.log1p_indices is not None
            or spec.clip_bounds is not None
        )
        if self.has_input_norm:
            clip_lo = torch.full((spec.input_dim,), -1e9, dtype=torch.float32)
            clip_hi = torch.full((spec.input_dim,), 1e9, dtype=torch.float32)
            if spec.clip_bounds:
                for key, (lo, hi) in spec.clip_bounds.items():
                    idx = int(key)
                    clip_lo[idx] = float(lo)
                    clip_hi[idx] = float(hi)
            log1p_mask = torch.zeros((spec.input_dim,), dtype=torch.float32)
            if spec.log1p_indices:
                for idx in spec.log1p_indices:
                    log1p_mask[int(idx)] = 1.0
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
            self.register_buffer("clip_lo", clip_lo)
            self.register_buffer("clip_hi", clip_hi)
            self.register_buffer("log1p_mask", log1p_mask)
            self.register_buffer("norm_mean", norm_mean)
            self.register_buffer("norm_inv_scale", norm_inv_scale)

        self.has_input_mask = spec.input_mask is not None
        if self.has_input_mask:
            assert spec.input_mask is not None
            self.register_buffer("input_mask_buf", torch.tensor(spec.input_mask, dtype=torch.float32))

        # --- Optional FiLM Conditioning Encoder ---
        self.has_film = spec.film_cond_slice is not None
        self.cond_raw_dim = 0
        if self.has_film:
            assert spec.film_cond_slice is not None
            self.cond_s0, self.cond_s1 = int(spec.film_cond_slice[0]), int(spec.film_cond_slice[1])
            self.cond_raw_dim = self.cond_s1 - self.cond_s0
            c_dim = int(spec.film_cond_dim)
            self.cond_enc = nn.Sequential(
                nn.Linear(self.cond_raw_dim, c_dim),
                nn.LayerNorm(c_dim),
                nn.SiLU(),
                nn.Linear(c_dim, c_dim),
                nn.SiLU(),
            )
        else:
            self.cond_s0 = 0
            self.cond_s1 = 0
            self.cond_enc = None

        # --- Stage 2: Backbone ---
        d = spec.input_dim
        if spec.arch in {"linear", "mlp"}:
            layers: list[nn.Module] = []
            for width in spec.hidden:
                layers.append(nn.Linear(d, width))
                if spec.norm == "layernorm":
                    layers.append(nn.LayerNorm(width))
                layers.append(_activation(spec.hidden_activation))
                if spec.dropout > 0:
                    layers.append(nn.Dropout(spec.dropout))
                d = width
            self.body: nn.Module = nn.Sequential(*layers) if layers else nn.Identity()
            self.in_proj = None
            self.in_drop = None
            self.blocks = None
            self.final_norm = None
            self._init_mlp_weights()
        elif spec.arch in {"resmlp", "swiglu_res"}:
            d_model = int(spec.hidden_dim or (spec.hidden[0] if spec.hidden else 128))
            n_layers = int(spec.num_layers if spec.num_layers is not None else max(1, len(spec.hidden)))
            d_ff = int(spec.ffn_dim or (2 * d_model))
            c_dim = int(spec.film_cond_dim) if self.has_film else 0

            self.body = nn.Identity()
            self.in_proj = nn.Linear(spec.input_dim, d_model)
            nn.init.xavier_uniform_(self.in_proj.weight, gain=1.0)
            nn.init.zeros_(self.in_proj.bias)
            self.in_drop = nn.Dropout(spec.dropout * 0.5) if spec.dropout > 0.0 else nn.Identity()

            if spec.arch == "resmlp":
                self.blocks = nn.ModuleList(
                    [
                        PreLNResBlock(
                            d_model,
                            d_ff,
                            activation=spec.hidden_activation,
                            dropout=spec.dropout,
                            cond_dim=c_dim,
                        )
                        for _ in range(n_layers)
                    ]
                )
            else:
                self.blocks = nn.ModuleList(
                    [
                        PreLNSwiGLUBlock(d_model, d_ff, dropout=spec.dropout, cond_dim=c_dim)
                        for _ in range(n_layers)
                    ]
                )
            self.final_norm = nn.LayerNorm(d_model)
            d = d_model
        else:  # pragma: no cover
            raise ValueError(f"unsupported arch: {spec.arch!r}")

        # --- Stage 3: Optional Stateful Temporal Layer (GRU or v3 Causal TCN) ---
        ts = spec.temporal_spec
        self.temporal_mode = ts.mode
        self.temporal_tcn: nn.Module | None = None
        if ts.mode == "gru":
            self.temporal_gru = nn.GRU(
                input_size=d,
                hidden_size=ts.gru_hidden_dim,
                num_layers=ts.gru_layers,
                batch_first=True,
            )
            d = ts.gru_hidden_dim
        elif ts.mode == "causal_tcn":
            from .v3_modules import CausalTCN

            self.temporal_gru = None
            self.temporal_tcn = CausalTCN(
                in_dim=d,
                channels=ts.tcn_channels,
                num_layers=ts.tcn_layers,
                kernel_size=ts.tcn_kernel_size,
                dropout=spec.dropout,
            )
            d = ts.tcn_channels
        else:
            self.temporal_gru = None

        self.backbone_out_dim = d

        # --- Stage 4: Output Head(s) ---
        if self._is_v1_simple:
            # Exact v1 attribute names (`self.head`, `self.lo`, `self.hi`) for 100% state_dict parity
            self.head: nn.Module | None = nn.Linear(d, spec.k)
            if spec.hidden_activation == "relu":
                nn.init.kaiming_normal_(self.head.weight, nonlinearity="relu")
            else:
                nn.init.xavier_normal_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            if spec.head == "continuous":
                assert spec.ranges is not None
                bounds = torch.tensor(spec.ranges, dtype=torch.float32)
                self.register_buffer("lo", bounds[:, 0])
                self.register_buffer("hi", bounds[:, 1])
            self.heads_dict = None
            self.single_head_module = None
        elif spec.is_multi_head:
            self.head = None
            self.single_head_module = None
            self.heads_dict = nn.ModuleDict(
                {
                    name: StructuredHead(
                        d,
                        hspec,
                        cond_dim=self.cond_raw_dim,
                        activation=spec.hidden_activation,
                    )
                    for name, hspec in spec.resolved_heads.items()
                }
            )
        else:
            self.head = None
            self.heads_dict = None
            only_hspec = next(iter(spec.resolved_heads.values()))
            self.single_head_module = StructuredHead(
                d,
                only_hspec,
                cond_dim=self.cond_raw_dim,
                activation=spec.hidden_activation,
            )

    def _init_mlp_weights(self) -> None:
        for module in self.body.modules():
            if isinstance(module, nn.Linear):
                if self.spec.hidden_activation == "relu":
                    nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                else:
                    nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def _preprocess_x(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        if self.has_input_norm:
            x_c = torch.clamp(out, self.clip_lo, self.clip_hi)
            x_log = torch.log1p(torch.clamp(x_c, min=0.0))
            x_sel = x_c * (1.0 - self.log1p_mask) + x_log * self.log1p_mask
            out = (x_sel - self.norm_mean) * self.norm_inv_scale
        if self.has_input_mask:
            out = out * self.input_mask_buf
        return out

    def _encode_backbone(self, xn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        cond_raw: torch.Tensor | None = None
        cond_emb: torch.Tensor | None = None
        if self.has_film and self.cond_enc is not None:
            cond_raw = xn[..., self.cond_s0 : self.cond_s1]
            cond_emb = self.cond_enc(cond_raw)

        if self.blocks is not None and self.in_proj is not None and self.final_norm is not None:
            h = self.in_drop(self.in_proj(xn))
            for blk in self.blocks:
                h = blk(h, cond_emb)
            h = self.final_norm(h)
            return h, cond_raw

        return self.body(xn), cond_raw

    def init_hidden(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor | None:
        if self.temporal_tcn is not None:
            return self.temporal_tcn.init_cache(batch_size=batch_size, device=device)  # type: ignore[operator]
        if self.temporal_gru is None:
            return None
        ts = self.spec.temporal_spec
        dev = device or next(self.parameters()).device
        return torch.zeros((ts.gru_layers, batch_size, ts.gru_hidden_dim), dtype=torch.float32, device=dev)

    def forward(
        self,
        x: torch.Tensor,
        h_in: torch.Tensor | None = None,
        *,
        return_state: bool = False,
    ) -> Any:
        """Forward pass returning logits for classification heads, values for continuous/regression/trajectory.

        For stateful temporal modes (``gru`` or ``causal_tcn``):
          - Accepts ``x`` of shape ``(B, D)`` (single step) or ``(B, T, D)`` (sequence).
          - Returns ``(out, h_out)`` if ``return_state=True`` or ``h_in is not None``; otherwise ``out``.
        """
        xn = self._preprocess_x(x)
        h_feat, cond_raw = self._encode_backbone(xn)

        h_out: torch.Tensor | None = None
        if self.temporal_gru is not None:
            squeezed = False
            if h_feat.ndim == 2:
                h_seq = h_feat.unsqueeze(1)
                squeezed = True
            elif h_feat.ndim == 3:
                h_seq = h_feat
            else:
                raise ValueError(f"GRU model expects 2D (B,D) or 3D (B,T,D) input, got shape {tuple(x.shape)}")
            gru_out, h_out = self.temporal_gru(h_seq, h_in)
            h_feat = gru_out.squeeze(1) if squeezed else gru_out
        elif self.temporal_tcn is not None:
            if return_state or h_in is not None:
                h_feat, h_out = self.temporal_tcn(h_feat, cache_in=h_in, return_state=True)
            else:
                h_feat = self.temporal_tcn(h_feat)

        if self._is_v1_simple:
            assert self.head is not None
            z = self.head(h_feat)
            if self.spec.head == "continuous":
                out: Any = self.lo + (self.hi - self.lo) * torch.sigmoid(z)
            else:
                out = z
        elif self.heads_dict is not None:
            out = {
                name: head_mod(h_feat, cond_raw=cond_raw, x_raw=x)
                for name, head_mod in self.heads_dict.items()
            }
        else:
            assert self.single_head_module is not None
            out = self.single_head_module(h_feat, cond_raw=cond_raw, x_raw=x)

        if (self.temporal_gru is not None or self.temporal_tcn is not None) and (return_state or h_in is not None):
            return out, h_out
        return out

    def apply_predict_activations(self, raw_out: Any) -> Any:
        if self._is_v1_simple:
            if self.spec.head == "continuous":
                return raw_out
            return torch.sigmoid(raw_out)
        if self.heads_dict is not None:
            return {
                name: head_mod.apply_predict_activation(raw_out[name])
                for name, head_mod in self.heads_dict.items()
            }
        assert self.single_head_module is not None
        return self.single_head_module.apply_predict_activation(raw_out)

    @torch.no_grad()
    def predict_proba(
        self,
        x: torch.Tensor,
        h_in: torch.Tensor | None = None,
        *,
        return_state: bool = False,
    ) -> Any:
        """Probabilities for classification heads, mapped/unbounded values for continuous/regression/trajectory."""
        self.eval()
        if (self.temporal_gru is not None or self.temporal_tcn is not None) and (return_state or h_in is not None):
            raw_out, h_out = self.forward(x, h_in=h_in, return_state=True)
            return self.apply_predict_activations(raw_out), h_out
        raw_out = self.forward(x)
        return self.apply_predict_activations(raw_out)


# Friendly v2 alias
DecisionModel = ExpertNet


def build_model(spec: ModelSpec) -> Any:
    if isinstance((spec.metadata or {}).get("v3_topology"), dict):
        from .v3_modules import HierarchicalMultiExpertNet

        return HierarchicalMultiExpertNet(spec)
    return ExpertNet(spec)
