"""V2 Translation-Equivariant 32x32 Multi-Scale Local-Tile Fluid Operator & Physics Engine.

Eliminates V1's global-pooling / absolute-pixel-memorization bottleneck by decomposing
the 32x32 dual-regime (Smoke/Cloud + Water Surface) PDE update into 8x8 = 64 translation-
equivariant 4x4 local tiles evaluated in ONE batched zero-PyTorch ONNX call (`B = 64`).

Each 4x4 tile (`48D` output = 4x4x3 residual state delta) receives 4 orthogonal local blocks (400D):
  1. `fine_stencil`   (192D = 8x8x3):  fine 2-cell halo around the 4x4 tile (ch0, ch1/1.5, ch2/1.5)
  2. `coarse_stencil` (108D = 6x6x3):  2x2 box-averaged 12x12 -> 6x6 wide pressure/wave halo (+-4 cells)
  3. `local_physics`  (96D):           6x6 solid/wall mask (36D) + exact 4x4x3 forcing (48D) + 12D local PDE cues
  4. `regime_ctx`     (4D):            [is_smoke, is_water, has_forcing_halo, near_solid_halo]
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from showcases.game_fluid.solver import (
    SMOKE_DENSITY_CLAMP,
    VEL_STATE_SCALE,
    VELOCITY_CLAMP,
    WATER_HEIGHT_CLAMP,
    ShallowWater2D,
    StableFluids2D,
    compute_divergence_field,
    compute_vorticity_field,
    make_circle_obstacle,
    splat_gaussian_emitter,
    splat_mexican_hat_water,
)

GRID_H: int = 32
GRID_W: int = 32
TILE_SIZE: int = 4
TILES_Y: int = GRID_H // TILE_SIZE  # 8
TILES_X: int = GRID_W // TILE_SIZE  # 8
NUM_TILES: int = TILES_Y * TILES_X  # 64

FINE_DIM: int = 8 * 8 * 3               # 192 (exact 1x resolution, +-2 cell halo)
COARSE_DIM: int = 6 * 6 * 3 + 4 * 4 * 3 # 156 (2x-avg 12x12 halo + 4x-avg 16x16 wide pressure halo!)
PHYS_DIM: int = 36 + 6 * 6 * 3 + 12     # 156 (6x6 solid mask + exact 6x6x3 halo forcing + 12D PDE cues!)
REGIME_DIM: int = 4
TOTAL_TILE_IN_DIM: int = FINE_DIM + COARSE_DIM + PHYS_DIM + REGIME_DIM  # 508
TILE_OUT_DIM: int = TILE_SIZE * TILE_SIZE * 3  # 48

DELTA_SCALE: float = 20.0
SMOKE_DT: float = 0.10
WATER_DT: float = 0.15


@dataclass
class Scenario32Config:
    """Deterministic 32x32 Smoke/Cloud OR Water Surface VFX scenario config."""

    name: str
    regime: str  # "smoke" | "water"
    kind: str
    seed: int
    n_steps: int = 60
    buoyancy: float = 0.85
    vorticity_eps: float = 1.60
    viscosity: float = 0.0008
    diffusion: float = 0.00035
    dissipation: float = 0.976
    # Emitter 1
    e1_x: float = 0.50
    e1_y: float = 0.82
    e1_vx: float = 0.0
    e1_vy: float = -7.2
    e1_d: float = 2.8
    e1_r: float = 0.056
    # Optional Emitter 2
    e2_active: bool = False
    e2_x: float = 0.82
    e2_y: float = 0.50
    e2_vx: float = -7.2
    e2_vy: float = 0.0
    e2_d: float = 2.6
    e2_r: float = 0.054
    # Optional solid circular obstacle
    has_obstacle: bool = False
    obs_cx: float = 0.48
    obs_cy: float = 0.50
    obs_r: float = 0.115
    # Motion / pulse parameters
    sway_amp: float = 0.04
    sway_freq: float = 0.16
    move_dx: float = 0.0
    move_dy: float = 0.0
    phase: float = 0.0


def create_solver_32(cfg: Scenario32Config) -> StableFluids2D | ShallowWater2D:
    if cfg.regime == "water":
        return ShallowWater2D(
            GRID_H,
            GRID_W,
            dt=WATER_DT,
            gravity=cfg.buoyancy,
            drag=cfg.vorticity_eps,
            height_damp=cfg.viscosity,
            surface_tension=cfg.diffusion,
            substeps=16,
            smooth_iters=18,
        )
    return StableFluids2D(
        GRID_H,
        GRID_W,
        dt=SMOKE_DT,
        buoyancy=cfg.buoyancy,
        vorticity_eps=cfg.vorticity_eps,
        viscosity=cfg.viscosity,
        diffusion=cfg.diffusion,
        dissipation=cfg.dissipation,
        vel_damping=0.994,
        pressure_iters=30,
        diffuse_iters=10,
    )


def build_obstacle_32(cfg: Scenario32Config) -> np.ndarray:
    if not cfg.has_obstacle:
        return np.zeros((GRID_H, GRID_W), dtype=np.float32)
    return make_circle_obstacle(cfg.obs_cx, cfg.obs_cy, cfg.obs_r, GRID_H, GRID_W)


def compute_forcing_32(
    step: int, cfg: Scenario32Config, obstacle: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = float(step)
    src0 = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    src1 = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    src2 = np.zeros((GRID_H, GRID_W), dtype=np.float32)

    if cfg.kind == "plume":
        cx = float(np.clip(cfg.e1_x + cfg.sway_amp * math.sin(cfg.sway_freq * t + cfg.phase), 0.16, 0.84))
        cy = cfg.e1_y
        vx_j = cfg.e1_vx + 0.30 * math.cos(cfg.sway_freq * 1.25 * t + cfg.phase) * abs(cfg.e1_vy)
        pulse = 0.88 + 0.22 * math.sin(0.20 * t + cfg.phase)
        s0, s1, s2 = splat_gaussian_emitter(cx, cy, cfg.e1_r, cfg.e1_d * pulse, vx_j, cfg.e1_vy, obstacle, GRID_H, GRID_W)
        src0 += s0; src1 += s1; src2 += s2

    elif cfg.kind == "twin_vortex":
        p1 = 0.90 + 0.18 * math.sin(0.18 * t + cfg.phase)
        p2 = 0.90 + 0.18 * math.cos(0.18 * t + cfg.phase)
        cy1 = float(np.clip(cfg.e1_y + cfg.sway_amp * math.sin(cfg.sway_freq * t + cfg.phase), 0.20, 0.80))
        cy2 = float(np.clip(cfg.e2_y - cfg.sway_amp * math.sin(cfg.sway_freq * t + cfg.phase), 0.20, 0.80))
        s0, s1, s2 = splat_gaussian_emitter(cfg.e1_x, cy1, cfg.e1_r, cfg.e1_d * p1, cfg.e1_vx, cfg.e1_vy, obstacle, GRID_H, GRID_W)
        q0, q1, q2 = splat_gaussian_emitter(cfg.e2_x, cy2, cfg.e2_r, cfg.e2_d * p2, cfg.e2_vx, cfg.e2_vy, obstacle, GRID_H, GRID_W)
        src0 += s0 + q0; src1 += s1 + q1; src2 += s2 + q2

    elif cfg.kind == "obstacle_wake":
        cy = float(np.clip(cfg.e1_y + cfg.sway_amp * math.sin(cfg.sway_freq * t + cfg.phase), 0.20, 0.80))
        s0, s1, s2 = splat_gaussian_emitter(cfg.e1_x, cy, cfg.e1_r, cfg.e1_d, cfg.e1_vx, cfg.e1_vy, obstacle, GRID_H, GRID_W)
        src0 += s0; src1 += s1; src2 += s2

    elif cfg.kind == "moving_linear":
        frac = min(1.0, t / max(1.0, float(cfg.n_steps - 1)))
        cx = float(np.clip(cfg.e1_x + cfg.move_dx * frac, 0.14, 0.86))
        cy = float(np.clip(cfg.e1_y + cfg.move_dy * frac, 0.14, 0.86))
        fx = cfg.move_dx * 10.5 + cfg.e1_vx
        fy = cfg.move_dy * 10.5 + cfg.e1_vy
        s0, s1, s2 = splat_gaussian_emitter(cx, cy, cfg.e1_r, cfg.e1_d, fx, fy, obstacle, GRID_H, GRID_W)
        src0 += s0; src1 += s1; src2 += s2

    elif cfg.kind == "moving_figure8":
        theta = cfg.phase + 2.0 * math.pi * (t / max(1.0, float(cfg.n_steps)))
        ax, ay = 0.27, 0.22
        cx = float(np.clip(0.50 + ax * math.sin(theta), 0.15, 0.85))
        cy = float(np.clip(0.52 + ay * math.sin(2.0 * theta), 0.15, 0.85))
        tx = ax * math.cos(theta)
        ty = 2.0 * ay * math.cos(2.0 * theta)
        nrm = math.sqrt(tx * tx + ty * ty) + 1e-6
        fx = 6.8 * (tx / nrm)
        fy = 6.8 * (ty / nrm)
        s0, s1, s2 = splat_gaussian_emitter(cx, cy, cfg.e1_r, cfg.e1_d, fx, fy, obstacle, GRID_H, GRID_W)
        src0 += s0; src1 += s1; src2 += s2

    elif cfg.kind == "water_raindrops":
        period = max(7, int(round(1.0 / max(0.05, cfg.sway_freq))))
        ph1 = int(step + round(cfg.phase * 5.0)) % period
        if ph1 < 2:
            amp = cfg.e1_d * (1.0 if ph1 == 0 else 0.45)
            s0, s1, s2 = splat_mexican_hat_water(cfg.e1_x, cfg.e1_y, cfg.e1_r, amp, 0.0, 0.0, obstacle, GRID_H, GRID_W)
            src0 += s0; src1 += s1; src2 += s2
        if cfg.e2_active:
            ph2 = int(step + round(cfg.phase * 5.0) + period // 2) % period
            if ph2 < 2:
                amp2 = cfg.e2_d * (1.0 if ph2 == 0 else 0.45)
                q0, q1, q2 = splat_mexican_hat_water(cfg.e2_x, cfg.e2_y, cfg.e2_r, amp2, 0.0, 0.0, obstacle, GRID_H, GRID_W)
                src0 += q0; src1 += q1; src2 += q2

    elif cfg.kind == "water_obstacle_wave":
        s_wave = math.sin(cfg.sway_freq * 2.2 * t + cfg.phase)
        amp = cfg.e1_d * s_wave
        cy = float(np.clip(cfg.e1_y + cfg.sway_amp * math.cos(cfg.sway_freq * t), 0.22, 0.78))
        s0, s1, s2 = splat_mexican_hat_water(cfg.e1_x, cy, cfg.e1_r, amp, cfg.e1_vx * s_wave, 0.0, obstacle, GRID_H, GRID_W)
        src0 += s0; src1 += s1; src2 += s2

    elif cfg.kind == "water_moving_linear":
        frac = min(1.0, t / max(1.0, float(cfg.n_steps - 1)))
        cx = float(np.clip(cfg.e1_x + cfg.move_dx * frac, 0.14, 0.86))
        cy = float(np.clip(cfg.e1_y + cfg.move_dy * frac, 0.14, 0.86))
        fx = cfg.move_dx * 2.4
        fy = cfg.move_dy * 2.4
        amp = cfg.e1_d * (0.78 + 0.32 * math.sin(0.50 * t + cfg.phase))
        s0, s1, s2 = splat_mexican_hat_water(cx, cy, cfg.e1_r, amp, fx, fy, obstacle, GRID_H, GRID_W)
        src0 += s0; src1 += s1; src2 += s2

    elif cfg.kind == "water_moving_figure8":
        theta = cfg.phase + 2.0 * math.pi * (t / max(1.0, float(cfg.n_steps)))
        ax, ay = 0.26, 0.22
        cx = float(np.clip(0.50 + ax * math.sin(theta), 0.15, 0.85))
        cy = float(np.clip(0.50 + ay * math.sin(2.0 * theta), 0.15, 0.85))
        tx = ax * math.cos(theta)
        ty = 2.0 * ay * math.cos(2.0 * theta)
        nrm = math.sqrt(tx * tx + ty * ty) + 1e-6
        fx = 2.0 * (tx / nrm)
        fy = 2.0 * (ty / nrm)
        amp = cfg.e1_d * (0.82 + 0.28 * math.sin(0.55 * t))
        s0, s1, s2 = splat_mexican_hat_water(cx, cy, cfg.e1_r, amp, fx, fy, obstacle, GRID_H, GRID_W)
        src0 += s0; src1 += s1; src2 += s2

    else:
        raise ValueError(f"Unknown scenario kind: {cfg.kind!r}")

    return src0, src1, src2


def _make_full_solid_mask(obstacle: np.ndarray) -> np.ndarray:
    solid = (obstacle > 0.5).astype(np.float32)
    solid[0, :] = solid[-1, :] = solid[:, 0] = solid[:, -1] = 1.0
    return solid


def extract_tile_features(
    ch0: np.ndarray,
    ch1: np.ndarray,
    ch2: np.ndarray,
    obstacle: np.ndarray,
    src0: np.ndarray,
    src1: np.ndarray,
    src2: np.ndarray,
    cfg: Scenario32Config,
    *,
    origins: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized extraction of 508D multi-scale local-tile features for arbitrary (r0, c0) origins.

    4 orthogonal local blocks (100% translation-equivariant, zero absolute coordinates!):
      1. `fine_stencil`   (192D): 8x8x3 exact 1x local state (+-2 cell halo around 4x4 tile)
      2. `coarse_stencil` (156D): 6x6x3 2x-averaged (+-4 cell) + 4x4x3 4x-averaged (+-6 cell elliptic pressure halo!)
      3. `local_physics`  (156D): 6x6 solid/wall mask (36D) + exact 6x6x3 halo forcing (108D) + 12D local PDE cues
      4. `regime_ctx`     (4D):   [is_smoke, is_water, has_forcing_halo, near_solid_halo]
    """
    inv_v = 1.0 / VEL_STATE_SCALE
    state = np.stack([ch0, ch1 * inv_v, ch2 * inv_v], axis=0).astype(np.float32)  # [3, 32, 32]
    solid = _make_full_solid_mask(obstacle)                                        # [32, 32]
    src = np.stack([src0 * (1.0 / 3.0), src1 * (1.0 / 8.0), src2 * (1.0 / 8.0)], axis=0).astype(np.float32)

    # Pad state by 6 on all sides with zeros (solid outside domain)
    st_pad6 = np.pad(state, ((0, 0), (6, 6), (6, 6)), mode="constant", constant_values=0.0)  # [3, 44, 44]
    st_pad4 = st_pad6[:, 2:-2, 2:-2]                                                          # [3, 40, 40]
    st_pad2 = st_pad6[:, 4:-4, 4:-4]                                                          # [3, 36, 36]
    sol_pad1 = np.pad(solid, ((1, 1), (1, 1)), mode="constant", constant_values=1.0)          # [34, 34]
    src_pad1 = np.pad(src, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)    # [3, 34, 34]

    # Exact local PDE diagnostics on full 32x32 grid
    gx = np.zeros_like(ch0, dtype=np.float32)
    gy = np.zeros_like(ch0, dtype=np.float32)
    lap = np.zeros_like(ch0, dtype=np.float32)
    gx[1:-1, 1:-1] = 0.5 * (ch0[1:-1, 2:] - ch0[1:-1, :-2])
    gy[1:-1, 1:-1] = 0.5 * (ch0[2:, 1:-1] - ch0[:-2, 1:-1])
    lap[1:-1, 1:-1] = ch0[:-2, 1:-1] + ch0[2:, 1:-1] + ch0[1:-1, :-2] + ch0[1:-1, 2:] - 4.0 * ch0[1:-1, 1:-1]
    gmag = np.sqrt(gx * gx + gy * gy)
    div_v = compute_divergence_field(ch1, ch2)
    curl_v = compute_vorticity_field(ch1, ch2)
    src_div = compute_divergence_field(src1, src2) * 0.125

    # Anti-aliased 2x2 box-averaged map [3, 39, 39] (from st_pad4) -> 6x6 covers 12x12 (+-4 cells)
    st_box2 = 0.25 * (
        st_pad4[:, :-1, :-1] + st_pad4[:, :-1, 1:] + st_pad4[:, 1:, :-1] + st_pad4[:, 1:, 1:]
    )
    # Anti-aliased 4x4 box-averaged map [3, 41, 41] (from st_pad6) -> 4x4 stride-4 covers 16x16 (+-6 cells!)
    st_b2_6 = 0.25 * (
        st_pad6[:, :-1, :-1] + st_pad6[:, :-1, 1:] + st_pad6[:, 1:, :-1] + st_pad6[:, 1:, 1:]
    )  # [3, 43, 43]
    st_box4 = 0.25 * (
        st_b2_6[:, :-2, :-2] + st_b2_6[:, :-2, 2:] + st_b2_6[:, 2:, :-2] + st_b2_6[:, 2:, 2:]
    )  # [3, 41, 41]

    # Sliding views indexed by (r0, c0) in [0..28, 0..28]
    fine_win = sliding_window_view(st_pad2, (8, 8), axis=(1, 2))        # [3, 29, 29, 8, 8]
    coarse2_win = sliding_window_view(st_box2, (11, 11), axis=(1, 2))   # [3, 29, 29, 11, 11] -> [::2,::2] = 6x6
    coarse4_win = sliding_window_view(st_box4, (13, 13), axis=(1, 2))   # [3, 29, 29, 13, 13] -> [::4,::4] = 4x4
    sol_win = sliding_window_view(sol_pad1, (6, 6), axis=(0, 1))        # [29, 29, 6, 6]
    src_halo_win = sliding_window_view(src_pad1, (6, 6), axis=(1, 2))   # [3, 29, 29, 6, 6]
    div_win = sliding_window_view(div_v, (4, 4), axis=(0, 1))
    curl_win = sliding_window_view(curl_v, (4, 4), axis=(0, 1))
    lap_win = sliding_window_view(lap, (4, 4), axis=(0, 1))
    gmag_win = sliding_window_view(gmag, (4, 4), axis=(0, 1))
    sdiv_win = sliding_window_view(src_div, (4, 4), axis=(0, 1))

    if origins is None:
        # Fast contiguous slice path for canonical 8x8 = 64 tiles (zero fancy-index overhead!)
        f_arr = fine_win[:, ::4, ::4, :, :].transpose(1, 2, 0, 3, 4).reshape(NUM_TILES, FINE_DIM)
        c2_arr = coarse2_win[:, ::4, ::4, ::2, ::2].transpose(1, 2, 0, 3, 4).reshape(NUM_TILES, 108)
        c4_arr = coarse4_win[:, ::4, ::4, ::4, ::4].transpose(1, 2, 0, 3, 4).reshape(NUM_TILES, 48)
        sol6 = sol_win[::4, ::4, :, :].reshape(NUM_TILES, 36)
        shalo = src_halo_win[:, ::4, ::4, :, :].transpose(1, 2, 0, 3, 4).reshape(NUM_TILES, 3, 6, 6)
        div_m = div_win[::4, ::4].mean(axis=(2, 3)).reshape(NUM_TILES)
        curl_m = curl_win[::4, ::4].mean(axis=(2, 3)).reshape(NUM_TILES)
        lap_m = lap_win[::4, ::4].mean(axis=(2, 3)).reshape(NUM_TILES)
        gmag_m = gmag_win[::4, ::4].mean(axis=(2, 3)).reshape(NUM_TILES)
        sdiv_m = sdiv_win[::4, ::4].mean(axis=(2, 3)).reshape(NUM_TILES)
        rs = np.repeat(np.arange(0, GRID_H, TILE_SIZE, dtype=np.int32), TILES_X)
        cs = np.tile(np.arange(0, GRID_W, TILE_SIZE, dtype=np.int32), TILES_Y)
        n = NUM_TILES
    else:
        rs = origins[:, 0].astype(np.int32)
        cs = origins[:, 1].astype(np.int32)
        n = len(rs)
        f_arr = fine_win[:, rs, cs, :, :].transpose(1, 0, 2, 3).reshape(n, FINE_DIM)
        c2_arr = coarse2_win[:, rs, cs, ::2, ::2].transpose(1, 0, 2, 3).reshape(n, 108)
        c4_arr = coarse4_win[:, rs, cs, ::4, ::4].transpose(1, 0, 2, 3).reshape(n, 48)
        sol6 = sol_win[rs, cs, :, :].reshape(n, 36)
        shalo = src_halo_win[:, rs, cs, :, :].transpose(1, 0, 2, 3)  # [N, 3, 6, 6]
        div_m = div_win[rs, cs].mean(axis=(1, 2))
        curl_m = curl_win[rs, cs].mean(axis=(1, 2))
        lap_m = lap_win[rs, cs].mean(axis=(1, 2))
        gmag_m = gmag_win[rs, cs].mean(axis=(1, 2))
        sdiv_m = sdiv_win[rs, cs].mean(axis=(1, 2))

    c_arr = np.concatenate([c2_arr, c4_arr], axis=1)             # [N, 156]
    src6_flat = shalo.reshape(n, 108)                            # [N, 108] exact 6x6x3 halo forcing!
    shalo_mean = shalo.mean(axis=(2, 3))                         # [N, 3]
    shalo_abs = np.abs(shalo).max(axis=(1, 2, 3))                # [N]

    p12 = np.empty((n, 12), dtype=np.float32)
    p12[:, 0:3] = shalo_mean
    p12[:, 3] = sdiv_m
    p12[:, 4] = div_m * 2.0
    p12[:, 5] = curl_m * 2.0
    p12[:, 6] = lap_m * 3.0
    p12[:, 7] = gmag_m * 4.0
    p12[:, 8] = float(cfg.buoyancy) * 0.5
    p12[:, 9] = float(cfg.vorticity_eps) * 0.5
    p12[:, 10] = sol6.mean(axis=1)
    p12[:, 11] = ((rs == 0) | (rs == GRID_H - TILE_SIZE) | (cs == 0) | (cs == GRID_W - TILE_SIZE)).astype(np.float32)

    phys = np.concatenate([sol6, src6_flat, p12], axis=1)        # [N, 156]

    reg = np.empty((n, REGIME_DIM), dtype=np.float32)
    reg[:, 0] = 1.0 if cfg.regime == "smoke" else 0.0
    reg[:, 1] = 1.0 if cfg.regime == "water" else 0.0
    reg[:, 2] = (shalo_abs > 1e-4).astype(np.float32)
    reg[:, 3] = (sol6.max(axis=1) > 0.5).astype(np.float32)

    return np.concatenate([f_arr, c_arr, phys, reg], axis=1).astype(np.float32)


def extract_tile_targets(
    ch0: np.ndarray,
    ch1: np.ndarray,
    ch2: np.ndarray,
    ch0_n: np.ndarray,
    ch1_n: np.ndarray,
    ch2_n: np.ndarray,
    origins: np.ndarray,
) -> np.ndarray:
    """Extract scaled residual delta targets [N, 48] for arbitrary (r0, c0) tile origins."""
    inv_v = 1.0 / VEL_STATE_SCALE
    d_grid = np.stack(
        [
            (ch0_n - ch0) * DELTA_SCALE,
            (ch1_n - ch1) * (inv_v * DELTA_SCALE),
            (ch2_n - ch2) * (inv_v * DELTA_SCALE),
        ],
        axis=0,
    ).astype(np.float32)  # [3, 32, 32]
    win = sliding_window_view(d_grid, (TILE_SIZE, TILE_SIZE), axis=(1, 2))  # [3, 29, 29, 4, 4]
    rs = origins[:, 0].astype(np.int32)
    cs = origins[:, 1].astype(np.int32)
    return win[:, rs, cs, :, :].transpose(1, 0, 2, 3).reshape(len(rs), TILE_OUT_DIM).astype(np.float32)


def apply_tile_deltas(
    ch0: np.ndarray,
    ch1: np.ndarray,
    ch2: np.ndarray,
    deltas_64x48: np.ndarray,
    obstacle: np.ndarray,
    *,
    regime: str = "smoke",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble 64 predicted 4x4x3 tile deltas back into the 32x32 fluid grid with exact BCs."""
    d_tiles = np.asarray(deltas_64x48, dtype=np.float32).reshape(TILES_Y, TILES_X, 3, TILE_SIZE, TILE_SIZE)
    d_full = d_tiles.transpose(2, 0, 3, 1, 4).reshape(3, GRID_H, GRID_W) * (1.0 / DELTA_SCALE)

    c0 = (ch0 + d_full[0]).astype(np.float32)
    c1 = (ch1 + d_full[1] * VEL_STATE_SCALE).astype(np.float32)
    c2 = (ch2 + d_full[2] * VEL_STATE_SCALE).astype(np.float32)

    if regime == "water":
        np.clip(c0, WATER_HEIGHT_CLAMP[0], WATER_HEIGHT_CLAMP[1], out=c0)
    else:
        np.clip(c0, SMOKE_DENSITY_CLAMP[0], SMOKE_DENSITY_CLAMP[1], out=c0)
    np.clip(c1, VELOCITY_CLAMP[0], VELOCITY_CLAMP[1], out=c1)
    np.clip(c2, VELOCITY_CLAMP[0], VELOCITY_CLAMP[1], out=c2)

    solid = obstacle > 0.5
    c0[solid] = 0.0; c1[solid] = 0.0; c2[solid] = 0.0
    c0[0, :] = c0[-1, :] = c0[:, 0] = c0[:, -1] = 0.0
    c1[0, :] = c1[-1, :] = c1[:, 0] = c1[:, -1] = 0.0
    c2[0, :] = c2[-1, :] = c2[:, 0] = c2[:, -1] = 0.0
    return c0, c1, c2


def simulate_episode_32(cfg: Scenario32Config) -> dict[str, Any]:
    solver = create_solver_32(cfg)
    obs = build_obstacle_32(cfg)
    c0 = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    c1 = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    c2 = np.zeros((GRID_H, GRID_W), dtype=np.float32)

    ch0_h, ch1_h, ch2_h = [c0.copy()], [c1.copy()], [c2.copy()]
    forcings: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for t in range(cfg.n_steps):
        s0, s1, s2 = compute_forcing_32(t, cfg, obs)
        c0_n, c1_n, c2_n = solver.step(c0, c1, c2, obs, s0, s1, s2)
        forcings.append((s0, s1, s2))
        c0, c1, c2 = c0_n, c1_n, c2_n
        ch0_h.append(c0.copy())
        ch1_h.append(c1.copy())
        ch2_h.append(c2.copy())

    return {
        "cfg": cfg,
        "obstacle": obs,
        "ch0": np.stack(ch0_h, axis=0),
        "ch1": np.stack(ch1_h, axis=0),
        "ch2": np.stack(ch2_h, axis=0),
        "forcings": forcings,
    }


def sample_random_scenario_32(kind: str, seed: int, n_steps: int = 38) -> Scenario32Config:
    rng = np.random.default_rng(int(seed))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))

    if kind == "plume":
        return Scenario32Config(
            name=f"plume32_s{seed}", regime="smoke", kind="plume", seed=seed, n_steps=n_steps,
            buoyancy=float(rng.uniform(0.55, 1.20)), vorticity_eps=float(rng.uniform(1.30, 2.10)),
            e1_x=float(rng.uniform(0.20, 0.80)), e1_y=float(rng.uniform(0.68, 0.86)),
            e1_vx=float(rng.uniform(-1.4, 1.4)), e1_vy=float(rng.uniform(-8.0, -5.6)),
            e1_d=float(rng.uniform(2.3, 3.3)), e1_r=float(rng.uniform(0.048, 0.068)),
            sway_amp=float(rng.uniform(0.025, 0.085)), sway_freq=float(rng.uniform(0.13, 0.22)),
            phase=phase,
        )

    if kind == "twin_vortex":
        y_mid = float(rng.uniform(0.36, 0.64))
        y_off = float(rng.uniform(-0.10, 0.10))
        spd = float(rng.uniform(6.0, 8.2))
        return Scenario32Config(
            name=f"twin32_s{seed}", regime="smoke", kind="twin_vortex", seed=seed, n_steps=n_steps,
            buoyancy=float(rng.uniform(0.15, 0.45)), vorticity_eps=float(rng.uniform(1.35, 2.10)),
            e1_x=float(rng.uniform(0.14, 0.22)), e1_y=float(np.clip(y_mid - y_off, 0.22, 0.78)),
            e1_vx=spd, e1_vy=float(rng.uniform(-0.8, 0.8)), e1_d=float(rng.uniform(2.2, 3.0)), e1_r=float(rng.uniform(0.048, 0.064)),
            e2_active=True,
            e2_x=float(rng.uniform(0.78, 0.86)), e2_y=float(np.clip(y_mid + y_off, 0.22, 0.78)),
            e2_vx=-spd * float(rng.uniform(0.88, 1.12)), e2_vy=float(rng.uniform(-0.8, 0.8)),
            e2_d=float(rng.uniform(2.2, 3.0)), e2_r=float(rng.uniform(0.048, 0.064)),
            sway_amp=float(rng.uniform(0.015, 0.045)), sway_freq=float(rng.uniform(0.13, 0.21)),
            phase=phase,
        )

    if kind == "obstacle_wake":
        obs_cx = float(rng.uniform(0.38, 0.58))
        obs_cy = float(rng.uniform(0.34, 0.66))
        return Scenario32Config(
            name=f"obswake32_s{seed}", regime="smoke", kind="obstacle_wake", seed=seed, n_steps=n_steps,
            buoyancy=float(rng.uniform(0.03, 0.16)), vorticity_eps=float(rng.uniform(1.50, 2.20)),
            e1_x=float(rng.uniform(0.12, 0.18)), e1_y=float(np.clip(obs_cy + rng.uniform(-0.08, 0.08), 0.24, 0.76)),
            e1_vx=float(rng.uniform(7.5, 10.2)), e1_vy=float(rng.uniform(-0.7, 0.7)),
            e1_d=float(rng.uniform(2.8, 3.8)), e1_r=float(rng.uniform(0.052, 0.068)),
            has_obstacle=True, obs_cx=obs_cx, obs_cy=obs_cy, obs_r=float(rng.uniform(0.095, 0.135)),
            sway_amp=float(rng.uniform(0.022, 0.052)), sway_freq=float(rng.uniform(0.15, 0.23)),
            phase=phase,
        )

    if kind == "moving_linear":
        x0, y0 = float(rng.uniform(0.18, 0.82)), float(rng.uniform(0.18, 0.82))
        x1, y1 = float(rng.uniform(0.18, 0.82)), float(rng.uniform(0.18, 0.82))
        while math.hypot(x1 - x0, y1 - y0) < 0.35:
            x1, y1 = float(rng.uniform(0.18, 0.82)), float(rng.uniform(0.18, 0.82))
        return Scenario32Config(
            name=f"movlin32_s{seed}", regime="smoke", kind="moving_linear", seed=seed, n_steps=n_steps,
            buoyancy=float(rng.uniform(0.20, 0.55)), vorticity_eps=float(rng.uniform(1.25, 1.95)),
            e1_x=x0, e1_y=y0, e1_vx=float(rng.uniform(-0.8, 0.8)), e1_vy=float(rng.uniform(-0.8, 0.8)),
            e1_d=float(rng.uniform(2.3, 3.1)), e1_r=float(rng.uniform(0.048, 0.064)),
            move_dx=x1 - x0, move_dy=y1 - y0, phase=phase,
        )

    if kind == "water_raindrops":
        has_obs = bool(rng.random() < 0.35)
        return Scenario32Config(
            name=f"wrain32_s{seed}", regime="water", kind="water_raindrops", seed=seed, n_steps=n_steps,
            buoyancy=float(rng.uniform(0.18, 0.28)), vorticity_eps=float(rng.uniform(0.14, 0.24)),
            viscosity=float(rng.uniform(0.035, 0.075)), diffusion=float(rng.uniform(0.00025, 0.00045)),
            dissipation=1.0,
            e1_x=float(rng.uniform(0.20, 0.80)), e1_y=float(rng.uniform(0.20, 0.80)),
            e1_d=float(rng.uniform(5.6, 8.2)), e1_r=float(rng.uniform(0.056, 0.076)),
            e2_active=True,
            e2_x=float(rng.uniform(0.20, 0.80)), e2_y=float(rng.uniform(0.20, 0.80)),
            e2_d=float(rng.uniform(5.4, 8.0)), e2_r=float(rng.uniform(0.056, 0.076)),
            has_obstacle=has_obs, obs_cx=float(rng.uniform(0.38, 0.62)), obs_cy=float(rng.uniform(0.38, 0.62)),
            obs_r=float(rng.uniform(0.090, 0.125)), sway_freq=float(rng.uniform(0.10, 0.15)), phase=phase,
        )

    if kind == "water_obstacle_wave":
        obs_cx = float(rng.uniform(0.42, 0.60))
        obs_cy = float(rng.uniform(0.36, 0.64))
        return Scenario32Config(
            name=f"wobs32_s{seed}", regime="water", kind="water_obstacle_wave", seed=seed, n_steps=n_steps,
            buoyancy=float(rng.uniform(0.19, 0.28)), vorticity_eps=float(rng.uniform(0.14, 0.23)),
            viscosity=float(rng.uniform(0.035, 0.070)), diffusion=float(rng.uniform(0.00025, 0.00045)),
            dissipation=1.0,
            e1_x=float(rng.uniform(0.14, 0.22)), e1_y=float(np.clip(obs_cy + rng.uniform(-0.10, 0.10), 0.24, 0.76)),
            e1_vx=float(rng.uniform(0.8, 1.8)), e1_vy=0.0,
            e1_d=float(rng.uniform(4.2, 6.0)), e1_r=float(rng.uniform(0.058, 0.078)),
            has_obstacle=True, obs_cx=obs_cx, obs_cy=obs_cy, obs_r=float(rng.uniform(0.095, 0.135)),
            sway_amp=float(rng.uniform(0.02, 0.06)), sway_freq=float(rng.uniform(0.17, 0.25)), phase=phase,
        )

    if kind == "water_moving_linear":
        x0, y0 = float(rng.uniform(0.18, 0.82)), float(rng.uniform(0.18, 0.82))
        x1, y1 = float(rng.uniform(0.18, 0.82)), float(rng.uniform(0.18, 0.82))
        while math.hypot(x1 - x0, y1 - y0) < 0.35:
            x1, y1 = float(rng.uniform(0.18, 0.82)), float(rng.uniform(0.18, 0.82))
        return Scenario32Config(
            name=f"wmov32_s{seed}", regime="water", kind="water_moving_linear", seed=seed, n_steps=n_steps,
            buoyancy=float(rng.uniform(0.19, 0.27)), vorticity_eps=float(rng.uniform(0.16, 0.25)),
            viscosity=float(rng.uniform(0.04, 0.075)), diffusion=float(rng.uniform(0.00025, 0.00045)),
            dissipation=1.0, e1_x=x0, e1_y=y0,
            e1_d=float(rng.uniform(2.4, 3.6)), e1_r=float(rng.uniform(0.052, 0.068)),
            move_dx=x1 - x0, move_dy=y1 - y0, phase=phase,
        )

    raise ValueError(f"Unsupported kind: {kind!r}")


def get_heldout_test_scenarios_32(n_steps: int = 90) -> list[Scenario32Config]:
    """Strictly held-out 32x32 test scenarios (3 Smoke/Cloud + 3 Water Surface, 90 frames for 3D cinema!)."""
    return [
        Scenario32Config(
            name="smoke_twin_vortex", regime="smoke", kind="twin_vortex", seed=9001, n_steps=n_steps,
            buoyancy=0.35, vorticity_eps=1.80,
            e1_x=0.16, e1_y=0.44, e1_vx=7.6, e1_vy=0.25, e1_d=2.8, e1_r=0.056,
            e2_active=True, e2_x=0.84, e2_y=0.58, e2_vx=-7.6, e2_vy=-0.25, e2_d=2.8, e2_r=0.056,
            sway_amp=0.025, sway_freq=0.16, phase=0.4,
        ),
        Scenario32Config(
            name="smoke_obstacle_wake", regime="smoke", kind="obstacle_wake", seed=9002, n_steps=n_steps,
            buoyancy=0.08, vorticity_eps=2.00,
            e1_x=0.14, e1_y=0.50, e1_vx=9.4, e1_vy=0.0, e1_d=3.4, e1_r=0.060,
            has_obstacle=True, obs_cx=0.46, obs_cy=0.50, obs_r=0.115,
            sway_amp=0.040, sway_freq=0.20, phase=0.8,
        ),
        Scenario32Config(
            name="smoke_unseen_emitter", regime="smoke", kind="moving_figure8", seed=9003, n_steps=n_steps,
            buoyancy=0.45, vorticity_eps=1.70, e1_d=2.8, e1_r=0.056, phase=0.3,
        ),
        Scenario32Config(
            name="water_raindrop_interference", regime="water", kind="water_raindrops", seed=9101, n_steps=n_steps,
            buoyancy=0.23, vorticity_eps=0.17, viscosity=0.045, diffusion=0.00032, dissipation=1.0,
            e1_x=0.33, e1_y=0.38, e1_d=7.8, e1_r=0.068,
            e2_active=True, e2_x=0.68, e2_y=0.64, e2_d=7.8, e2_r=0.068,
            sway_freq=0.12, phase=0.2,
        ),
        Scenario32Config(
            name="water_obstacle_diffraction", regime="water", kind="water_obstacle_wave", seed=9102, n_steps=n_steps,
            buoyancy=0.24, vorticity_eps=0.16, viscosity=0.045, diffusion=0.00032, dissipation=1.0,
            e1_x=0.16, e1_y=0.50, e1_vx=1.35, e1_vy=0.0, e1_d=5.4, e1_r=0.068,
            has_obstacle=True, obs_cx=0.50, obs_cy=0.50, obs_r=0.120,
            sway_amp=0.03, sway_freq=0.20, phase=0.5,
        ),
        Scenario32Config(
            name="water_unseen_boat_wake", regime="water", kind="water_moving_figure8", seed=9103, n_steps=n_steps,
            buoyancy=0.23, vorticity_eps=0.18, viscosity=0.050, diffusion=0.00032, dissipation=1.0,
            e1_d=3.1, e1_r=0.058, phase=0.4,
        ),
    ]


def build_tile_dataset_32(
    *,
    n_train_smoke_per_kind: int = 12,
    n_train_water_per_kind: int = 16,
    n_val_per_kind: int = 2,
    n_steps: int = 38,
    tiles_per_frame: int = 24,
    val_tiles_per_frame: int = 16,
    noise_frac: float = 0.22,
    noise_sigma_0: float = 0.004,
    noise_sigma_v: float = 0.005,
    seed: int = 42,
) -> dict[str, Any]:
    """Build balanced dual-regime 32x32 local-tile dataset (~90K-140K tiles, zero leakage!).

    Samples BOTH canonical 4x4 grid-aligned tiles AND arbitrary shifted (r0, c0) tiles,
    oversampling active plume/wave/forcing/obstacle regions alongside calm & wall tiles!
    """
    smoke_kinds = ("plume", "twin_vortex", "obstacle_wake", "moving_linear")
    water_kinds = ("water_raindrops", "water_obstacle_wave", "water_moving_linear")
    all_specs = [(k, n_train_smoke_per_kind) for k in smoke_kinds] + [
        (k, n_train_water_per_kind) for k in water_kinds
    ]
    rng = np.random.default_rng(int(seed))

    # Canonical 8x8 tile origins
    canon_r = np.repeat(np.arange(0, GRID_H, TILE_SIZE, dtype=np.int32), TILES_X)
    canon_c = np.tile(np.arange(0, GRID_W, TILE_SIZE, dtype=np.int32), TILES_Y)
    canon_origins = np.stack([canon_r, canon_c], axis=1)  # [64, 2]

    X_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    split_chunks: list[str] = []
    group_chunks: list[str] = []

    train_ep_idx = val_ep_idx = train_smoke_eps = train_water_eps = 0

    def _sample_origins_for_frame(
        c0: np.ndarray, s0: np.ndarray, obs: np.ndarray, dy_abs: np.ndarray, k_pick: int, shifted: bool
    ) -> np.ndarray:
        # Score each canonical tile by physical activity (delta energy + forcing + obstacle)
        act_grid = (
            dy_abs.reshape(TILES_Y, TILE_SIZE, TILES_X, TILE_SIZE).max(axis=(1, 3))
            + 0.4 * np.abs(c0).reshape(TILES_Y, TILE_SIZE, TILES_X, TILE_SIZE).max(axis=(1, 3))
            + 0.6 * np.abs(s0).reshape(TILES_Y, TILE_SIZE, TILES_X, TILE_SIZE).max(axis=(1, 3))
            + 0.25 * obs.reshape(TILES_Y, TILE_SIZE, TILES_X, TILE_SIZE).max(axis=(1, 3))
        ).reshape(-1)
        probs = (act_grid + 0.04) / np.sum(act_grid + 0.04)
        n_canon = int(round(k_pick * (0.65 if shifted else 1.0)))
        idx_c = rng.choice(NUM_TILES, size=min(n_canon, NUM_TILES), replace=False, p=probs)
        picks = canon_origins[idx_c]
        if shifted and (k_pick - len(picks)) > 0:
            n_sh = k_pick - len(picks)
            # Sample shifted tiles biased around active canonical tiles
            base = canon_origins[rng.choice(NUM_TILES, size=n_sh, replace=True, p=probs)]
            jitter = rng.integers(-2, 3, size=(n_sh, 2), dtype=np.int32)
            sh = np.clip(base + jitter, 0, GRID_H - TILE_SIZE)
            picks = np.concatenate([picks, sh], axis=0)
        return picks

    for ki, (kind, n_tr_ep) in enumerate(all_specs):
        # Train episodes (seeds 1000..4999)
        for i in range(n_tr_ep):
            cfg = sample_random_scenario_32(kind, 1000 + ki * 500 + i, n_steps=n_steps)
            ep = simulate_episode_32(cfg)
            gid = f"tr_{kind}_{train_ep_idx:03d}"
            train_ep_idx += 1
            if cfg.regime == "smoke":
                train_smoke_eps += 1
            else:
                train_water_eps += 1

            obs = ep["obstacle"]
            solver_ep = create_solver_32(cfg)
            solid = _make_full_solid_mask(obs) > 0.5
            active_mask = (~solid).astype(np.float32)
            c0_lo, c0_hi = WATER_HEIGHT_CLAMP if cfg.regime == "water" else SMOKE_DENSITY_CLAMP

            ep_x: list[np.ndarray] = []
            ep_y: list[np.ndarray] = []
            for t in range(cfg.n_steps):
                c0, c1, c2 = ep["ch0"][t], ep["ch1"][t], ep["ch2"][t]
                c0_n, c1_n, c2_n = ep["ch0"][t + 1], ep["ch1"][t + 1], ep["ch2"][t + 1]
                s0, s1, s2 = ep["forcings"][t]
                dy_abs = np.abs(c0_n - c0) + 0.5 * (np.abs(c1_n - c1) + np.abs(c2_n - c2))

                origs = _sample_origins_for_frame(c0, s0, obs, dy_abs, tiles_per_frame, shifted=True)
                X_t = extract_tile_features(c0, c1, c2, obs, s0, s1, s2, cfg, origins=origs)
                y_t = extract_tile_targets(c0, c1, c2, c0_n, c1_n, c2_n, origs)
                ep_x.append(X_t)
                ep_y.append(y_t)

                # Exact-PDE perturbation augmentation (NEVER corrupts targets with denoising blur!):
                # Calls the true PDE solver on the perturbed state so targets stay 100% physically exact!
                if rng.random() < noise_frac:
                    e0 = rng.normal(0.0, noise_sigma_0, (GRID_H, GRID_W)).astype(np.float32) * active_mask
                    e1 = rng.normal(0.0, noise_sigma_v, (GRID_H, GRID_W)).astype(np.float32) * active_mask
                    e2 = rng.normal(0.0, noise_sigma_v, (GRID_H, GRID_W)).astype(np.float32) * active_mask
                    p0 = np.clip(c0 + e0, c0_lo, c0_hi)
                    p1 = np.clip(c1 + e1, VELOCITY_CLAMP[0], VELOCITY_CLAMP[1])
                    p2 = np.clip(c2 + e2, VELOCITY_CLAMP[0], VELOCITY_CLAMP[1])
                    p0_n, p1_n, p2_n = solver_ep.step(p0, p1, p2, obs, s0, s1, s2)
                    origs_n = _sample_origins_for_frame(c0, s0, obs, dy_abs, max(8, tiles_per_frame // 2), shifted=False)
                    X_n = extract_tile_features(p0, p1, p2, obs, s0, s1, s2, cfg, origins=origs_n)
                    y_n = extract_tile_targets(p0, p1, p2, p0_n, p1_n, p2_n, origs_n)
                    ep_x.append(X_n)
                    ep_y.append(y_n)

            X_ep = np.concatenate(ep_x, axis=0)
            y_ep = np.concatenate(ep_y, axis=0)
            X_chunks.append(X_ep)
            y_chunks.append(y_ep)
            split_chunks.extend(["train"] * len(X_ep))
            group_chunks.extend([gid] * len(X_ep))

        # Validation episodes (seeds 5000..8499, strictly clean canonical tiles)
        for i in range(n_val_per_kind):
            cfg = sample_random_scenario_32(kind, 5000 + ki * 500 + i, n_steps=n_steps)
            ep = simulate_episode_32(cfg)
            gid = f"va_{kind}_{val_ep_idx:03d}"
            val_ep_idx += 1
            obs = ep["obstacle"]
            ep_x, ep_y = [], []
            for t in range(cfg.n_steps):
                c0, c1, c2 = ep["ch0"][t], ep["ch1"][t], ep["ch2"][t]
                c0_n, c1_n, c2_n = ep["ch0"][t + 1], ep["ch1"][t + 1], ep["ch2"][t + 1]
                s0, s1, s2 = ep["forcings"][t]
                dy_abs = np.abs(c0_n - c0) + 0.5 * (np.abs(c1_n - c1) + np.abs(c2_n - c2))
                origs = _sample_origins_for_frame(c0, s0, obs, dy_abs, val_tiles_per_frame, shifted=False)
                ep_x.append(extract_tile_features(c0, c1, c2, obs, s0, s1, s2, cfg, origins=origs))
                ep_y.append(extract_tile_targets(c0, c1, c2, c0_n, c1_n, c2_n, origs))
            X_ep = np.concatenate(ep_x, axis=0)
            y_ep = np.concatenate(ep_y, axis=0)
            X_chunks.append(X_ep)
            y_chunks.append(y_ep)
            split_chunks.extend(["val"] * len(X_ep))
            group_chunks.extend([gid] * len(X_ep))

    X_all = np.concatenate(X_chunks, axis=0).astype(np.float32)
    y_all = np.concatenate(y_chunks, axis=0).astype(np.float32)
    return {
        "X": X_all,
        "y": y_all,
        "split": np.asarray(split_chunks, dtype=str),
        "group_id": np.asarray(group_chunks, dtype=str),
        "meta": {
            "grid_h": GRID_H,
            "grid_w": GRID_W,
            "tile_size": TILE_SIZE,
            "num_tiles": NUM_TILES,
            "fine_dim": FINE_DIM,
            "coarse_dim": COARSE_DIM,
            "phys_dim": PHYS_DIM,
            "regime_dim": REGIME_DIM,
            "total_tile_in_dim": TOTAL_TILE_IN_DIM,
            "tile_out_dim": TILE_OUT_DIM,
            "n_train_episodes": train_ep_idx,
            "n_train_smoke_episodes": train_smoke_eps,
            "n_train_water_episodes": train_water_eps,
            "n_val_episodes": val_ep_idx,
            "n_steps": n_steps,
            "delta_scale": DELTA_SCALE,
        },
    }


if __name__ == "__main__":
    import time

    for sc in get_heldout_test_scenarios_32(60):
        t0 = time.perf_counter()
        ep = simulate_episode_32(sc)
        ms = (time.perf_counter() - t0) * 1000.0 / sc.n_steps
        c0 = ep["ch0"]
        t1 = time.perf_counter()
        for _ in range(30):
            xf = extract_tile_features(c0[20], ep["ch1"][20], ep["ch2"][20], ep["obstacle"], *ep["forcings"][20], sc)
        ex_ms = (time.perf_counter() - t1) * 1000.0 / 30
        print(
            f"[{sc.regime:5s}] {sc.name:28s} | solver={ms:.3f}ms ({1000/ms:5.0f}FPS) | "
            f"extract={ex_ms:.3f}ms | X={xf.shape} | ch0=[{c0.min():+.2f},{c0.max():+.2f}]"
        )
