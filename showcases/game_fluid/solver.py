"""Dual-Regime Real-Time Game Fluid VFX Physics Engine (Smoke/Cloud + Water Surface).

Provides two authentic vectorized NumPy 2D game-VFX PDE solvers sharing a unified
`(3, H, W)` state representation so ONE `expert-shell` Multi-Expert Sparse MoE ONNX
neural surrogate can master BOTH regimes simultaneously:

  1. **Smoke / Cloud VFX (`StableFluids2D`)**:
     Jos Stam (1999) 2D Stable Fluids + Fedkiw-Stam-Jensen (2001) Vorticity Confinement:
     semi-Lagrangian advection, 12-iter Red-Black Gauss-Seidel diffusion, 30-iter
     Red-Black Gauss-Seidel pressure projection with exact Neumann solid-obstacle BCs.
     State `(ch0, ch1, ch2) = (density, vx, vy)`.

  2. **Water Surface Waves (`ShallowWater2D`)**:
     2D nonlinear Shallow-Water Equations (Saint-Venant heightfield + depth-averaged velocity):
     16 symplectic CFL-stable substeps with reflective Neumann wall/obstacle BCs,
     wave interference, obstacle diffraction/reflection, Kelvin wakes, and 20-iter
     Red-Black Gauss-Seidel surface-tension smoothing.
     State `(ch0, ch1, ch2) = (height h, u, v)`.

Unified `expert-shell` Graph IR `input_blocks` (total 5224D):
  - `fluid_grid`   (5184D = 9 x 24 x 24): [ch0, ch1/1.5, ch2/1.5, obstacle, src0, src1, src2, coord_x, coord_y]
  - `regime_ctx`   (16D):                 [is_smoke, is_water, ...14 physics & emitter kinematics scalars]
  - `spatial_stats`(24D):                 2x2 quadrant energy/gradient/curl/divergence summary
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

GRID_H: int = 20
GRID_W: int = 20
IN_CHANNELS: int = 9
STATE_CHANNELS: int = 3
REGIME_CTX_DIM: int = 16
SPATIAL_STATS_DIM: int = 24
GRID_FLAT_DIM: int = IN_CHANNELS * GRID_H * GRID_W
STATE_FLAT_DIM: int = STATE_CHANNELS * GRID_H * GRID_W
TOTAL_INPUT_DIM: int = GRID_FLAT_DIM + REGIME_CTX_DIM + SPATIAL_STATS_DIM

# Safe physical clamp bounds for autoregressive rollout stability
SMOKE_DENSITY_CLAMP: tuple[float, float] = (0.0, 1.6)
WATER_HEIGHT_CLAMP: tuple[float, float] = (-0.95, 1.15)
VELOCITY_CLAMP: tuple[float, float] = (-4.5, 4.5)
VEL_STATE_SCALE: float = 1.5
# Scale residual delta targets to O(1) so neural regression heads avoid epoch-1 zero-saddle collapse
DELTA_TARGET_SCALE: float = 20.0


def _make_coord_grids(h: int = GRID_H, w: int = GRID_W) -> tuple[np.ndarray, np.ndarray]:
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return xx.astype(np.float32), yy.astype(np.float32)


COORD_X, COORD_Y = _make_coord_grids(GRID_H, GRID_W)


def _make_red_black_masks(h: int = GRID_H, w: int = GRID_W) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    interior = np.zeros((h, w), dtype=bool)
    interior[1 : h - 1, 1 : w - 1] = True
    red = interior & (((yy + xx) % 2) == 0)
    black = interior & (((yy + xx) % 2) == 1)
    return red, black


RED_MASK, BLACK_MASK = _make_red_black_masks(GRID_H, GRID_W)


# ======================================================================
# 1. Smoke / Cloud Solver: 2D Stable Fluids (Jos Stam 1999)
# ======================================================================


class StableFluids2D:
    """Classic Jos Stam (1999) 2D Stable Fluids + Vorticity Confinement for Game VFX."""

    def __init__(
        self,
        h: int = GRID_H,
        w: int = GRID_W,
        *,
        dt: float = 0.14,
        viscosity: float = 0.0012,
        diffusion: float = 0.0006,
        vorticity_eps: float = 1.45,
        buoyancy: float = 0.85,
        dissipation: float = 0.968,
        vel_damping: float = 0.992,
        pressure_iters: int = 30,
        diffuse_iters: int = 12,
    ) -> None:
        self.h = int(h)
        self.w = int(w)
        self.dt = float(dt)
        self.viscosity = float(viscosity)
        self.diffusion = float(diffusion)
        self.vorticity_eps = float(vorticity_eps)
        self.buoyancy = float(buoyancy)
        self.dissipation = float(dissipation)
        self.vel_damping = float(vel_damping)
        self.pressure_iters = int(pressure_iters)
        self.diffuse_iters = int(diffuse_iters)

        yy, xx = np.meshgrid(
            np.arange(self.h, dtype=np.float32),
            np.arange(self.w, dtype=np.float32),
            indexing="ij",
        )
        self._grid_y = yy
        self._grid_x = xx
        self._red, self._black = _make_red_black_masks(self.h, self.w)

    def _solid_and_fluid_masks(self, obstacle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        solid = (np.asarray(obstacle, dtype=np.float32) > 0.5).copy()
        solid[0, :] = solid[-1, :] = solid[:, 0] = solid[:, -1] = True
        return solid, ~solid

    def _diffuse(self, x0: np.ndarray, diff: float, fluid: np.ndarray, solid: np.ndarray) -> np.ndarray:
        a = self.dt * diff * float((self.h - 2) * (self.w - 2))
        if a <= 1e-8 or self.diffuse_iters <= 0:
            out = x0.copy()
            out[solid] = 0.0
            return out
        x = x0.copy()
        x[solid] = 0.0
        inv_c = 1.0 / (1.0 + 4.0 * a)
        r_in = (self._red & fluid)[1:-1, 1:-1]
        b_in = (self._black & fluid)[1:-1, 1:-1]
        x0_in = x0[1:-1, 1:-1]
        for _ in range(self.diffuse_iters):
            nb = x[:-2, 1:-1] + x[2:, 1:-1] + x[1:-1, :-2] + x[1:-1, 2:]
            x[1:-1, 1:-1][r_in] = (x0_in[r_in] + a * nb[r_in]) * inv_c
            nb = x[:-2, 1:-1] + x[2:, 1:-1] + x[1:-1, :-2] + x[1:-1, 2:]
            x[1:-1, 1:-1][b_in] = (x0_in[b_in] + a * nb[b_in]) * inv_c
        x[solid] = 0.0
        return x

    def _advect(self, field: np.ndarray, vx: np.ndarray, vy: np.ndarray, solid: np.ndarray) -> np.ndarray:
        scale = float(self.h - 2)
        src_x = np.clip(self._grid_x - self.dt * scale * vx, 0.5, float(self.w) - 1.5001)
        src_y = np.clip(self._grid_y - self.dt * scale * vy, 0.5, float(self.h) - 1.5001)
        x0 = np.floor(src_x).astype(np.int32)
        y0 = np.floor(src_y).astype(np.int32)
        x1 = x0 + 1
        y1 = y0 + 1
        sx = src_x - x0
        sy = src_y - y0
        out = (
            (1.0 - sy) * ((1.0 - sx) * field[y0, x0] + sx * field[y0, x1])
            + sy * ((1.0 - sx) * field[y1, x0] + sx * field[y1, x1])
        ).astype(np.float32)
        out[solid] = 0.0
        return out

    def _apply_vorticity_confinement(
        self, vx: np.ndarray, vy: np.ndarray, solid: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.vorticity_eps <= 0.0:
            return vx, vy
        curl = np.zeros((self.h, self.w), dtype=np.float32)
        curl[1:-1, 1:-1] = 0.5 * (
            (vy[1:-1, 2:] - vy[1:-1, :-2]) - (vx[2:, 1:-1] - vx[:-2, 1:-1])
        )
        abs_c = np.abs(curl)
        eta_x = np.zeros((self.h, self.w), dtype=np.float32)
        eta_y = np.zeros((self.h, self.w), dtype=np.float32)
        eta_x[1:-1, 1:-1] = 0.5 * (abs_c[1:-1, 2:] - abs_c[1:-1, :-2])
        eta_y[1:-1, 1:-1] = 0.5 * (abs_c[2:, 1:-1] - abs_c[:-2, 1:-1])
        mag = np.sqrt(eta_x * eta_x + eta_y * eta_y) + 1e-5
        nx = eta_x / mag
        ny = eta_y / mag
        vx_out = vx + self.dt * self.vorticity_eps * (ny * curl)
        vy_out = vy - self.dt * self.vorticity_eps * (nx * curl)
        vx_out[solid] = 0.0
        vy_out[solid] = 0.0
        return vx_out, vy_out

    def _project(
        self, vx: np.ndarray, vy: np.ndarray, fluid: np.ndarray, solid: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        h_step = 1.0 / float(self.h - 2)
        div = np.zeros((self.h, self.w), dtype=np.float32)
        div[1:-1, 1:-1] = -0.5 * h_step * (
            (vx[1:-1, 2:] - vx[1:-1, :-2]) + (vy[2:, 1:-1] - vy[:-2, 1:-1])
        )
        div[solid] = 0.0

        fl = fluid.astype(np.float32)
        f_up = fl[:-2, 1:-1]
        f_dn = fl[2:, 1:-1]
        f_lt = fl[1:-1, :-2]
        f_rt = fl[1:-1, 2:]
        inv_n_nb = (1.0 / np.maximum(1.0, f_up + f_dn + f_lt + f_rt)).astype(np.float32)

        p = np.zeros((self.h, self.w), dtype=np.float32)
        red_in = (self._red & fluid)[1:-1, 1:-1]
        blk_in = (self._black & fluid)[1:-1, 1:-1]
        div_in = div[1:-1, 1:-1]

        for _ in range(self.pressure_iters):
            nb = p[:-2, 1:-1] * f_up + p[2:, 1:-1] * f_dn + p[1:-1, :-2] * f_lt + p[1:-1, 2:] * f_rt
            p[1:-1, 1:-1][red_in] = (div_in[red_in] + nb[red_in]) * inv_n_nb[red_in]
            nb = p[:-2, 1:-1] * f_up + p[2:, 1:-1] * f_dn + p[1:-1, :-2] * f_lt + p[1:-1, 2:] * f_rt
            p[1:-1, 1:-1][blk_in] = (div_in[blk_in] + nb[blk_in]) * inv_n_nb[blk_in]

        p_c = p[1:-1, 1:-1]
        p_lt = np.where(fluid[1:-1, :-2], p[1:-1, :-2], p_c)
        p_rt = np.where(fluid[1:-1, 2:], p[1:-1, 2:], p_c)
        p_up = np.where(fluid[:-2, 1:-1], p[:-2, 1:-1], p_c)
        p_dn = np.where(fluid[2:, 1:-1], p[2:, 1:-1], p_c)

        vx_out = vx.copy()
        vy_out = vy.copy()
        inv_2h = 0.5 / h_step
        vx_out[1:-1, 1:-1] -= inv_2h * (p_rt - p_lt)
        vy_out[1:-1, 1:-1] -= inv_2h * (p_dn - p_up)
        vx_out[solid] = 0.0
        vy_out[solid] = 0.0
        return vx_out, vy_out

    def step(
        self,
        density: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        obstacle: np.ndarray,
        src_d: np.ndarray,
        src_vx: np.ndarray,
        src_vy: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        solid, fluid = self._solid_and_fluid_masks(obstacle)

        d = density + self.dt * src_d
        u = vx + self.dt * src_vx
        v = vy + self.dt * (src_vy - self.buoyancy * d)
        d[solid] = 0.0
        u[solid] = 0.0
        v[solid] = 0.0

        u, v = self._apply_vorticity_confinement(u, v, solid)
        u = self._diffuse(u, self.viscosity, fluid, solid)
        v = self._diffuse(v, self.viscosity, fluid, solid)
        u, v = self._project(u, v, fluid, solid)

        u_adv = self._advect(u, u, v, solid)
        v_adv = self._advect(v, u, v, solid)
        u, v = self._project(u_adv, v_adv, fluid, solid)

        u *= self.vel_damping
        v *= self.vel_damping
        np.clip(u, VELOCITY_CLAMP[0], VELOCITY_CLAMP[1], out=u)
        np.clip(v, VELOCITY_CLAMP[0], VELOCITY_CLAMP[1], out=v)
        u[solid] = 0.0
        v[solid] = 0.0

        d = self._diffuse(d, self.diffusion, fluid, solid)
        d = self._advect(d, u, v, solid)
        d *= self.dissipation
        np.clip(d, SMOKE_DENSITY_CLAMP[0], SMOKE_DENSITY_CLAMP[1], out=d)
        d[solid] = 0.0
        return d.astype(np.float32), u.astype(np.float32), v.astype(np.float32)


# ======================================================================
# 2. Water Surface Solver: 2D Shallow-Water Wave & Ripple Equations
# ======================================================================


class ShallowWater2D:
    """2D Nonlinear Shallow-Water Surface Wave Solver with Reflective Solid Obstacles.

    Solves coupled heightfield `h` and depth-averaged surface velocity `(u, v)`:
      du/dt = -g * dh/dx - drag * u + nu * lap(u)
      dv/dt = -g * dh/dy - drag * v + nu * lap(v)
      dh/dt = -div((H0 + alpha * h) * (u, v)) - h_damp * h + surf_tension * lap(h)

    Uses 16 symplectic CFL-stable substeps + 20-iter Red-Black Gauss-Seidel implicit
    surface-tension smoothing per frame with exact Neumann reflective obstacle BCs.
    """

    def __init__(
        self,
        h: int = GRID_H,
        w: int = GRID_W,
        *,
        dt: float = 0.16,
        gravity: float = 0.24,
        base_depth: float = 1.0,
        drag: float = 0.22,
        height_damp: float = 0.06,
        surface_tension: float = 0.00045,
        substeps: int = 16,
        smooth_iters: int = 20,
    ) -> None:
        self.h = int(h)
        self.w = int(w)
        self.dt = float(dt)
        self.gravity = float(gravity)
        self.base_depth = float(base_depth)
        self.drag = float(drag)
        self.height_damp = float(height_damp)
        self.surface_tension = float(surface_tension)
        self.substeps = int(substeps)
        self.smooth_iters = int(smooth_iters)
        self._red, self._black = _make_red_black_masks(self.h, self.w)

    def _solid_and_fluid_masks(self, obstacle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        solid = (np.asarray(obstacle, dtype=np.float32) > 0.5).copy()
        solid[0, :] = solid[-1, :] = solid[:, 0] = solid[:, -1] = True
        return solid, ~solid

    def _implicit_smooth_neumann(
        self, field0: np.ndarray, alpha: float, fluid: np.ndarray, solid: np.ndarray
    ) -> np.ndarray:
        """Implicit Red-Black Gauss-Seidel Neumann smoothing (preserves wave reflections!)."""
        a = self.dt * alpha * float((self.h - 2) * (self.w - 2))
        if a <= 1e-8 or self.smooth_iters <= 0:
            out = field0.copy()
            out[solid] = 0.0
            return out
        fl = fluid.astype(np.float32)
        f_up = fl[:-2, 1:-1]
        f_dn = fl[2:, 1:-1]
        f_lt = fl[1:-1, :-2]
        f_rt = fl[1:-1, 2:]
        n_nb = f_up + f_dn + f_lt + f_rt
        inv_denom = (1.0 / (1.0 + a * n_nb)).astype(np.float32)

        x = field0.copy()
        x[solid] = 0.0
        r_in = (self._red & fluid)[1:-1, 1:-1]
        b_in = (self._black & fluid)[1:-1, 1:-1]
        f0_in = field0[1:-1, 1:-1]

        for _ in range(self.smooth_iters):
            nb = x[:-2, 1:-1] * f_up + x[2:, 1:-1] * f_dn + x[1:-1, :-2] * f_lt + x[1:-1, 2:] * f_rt
            x[1:-1, 1:-1][r_in] = (f0_in[r_in] + a * nb[r_in]) * inv_denom[r_in]
            nb = x[:-2, 1:-1] * f_up + x[2:, 1:-1] * f_dn + x[1:-1, :-2] * f_lt + x[1:-1, 2:] * f_rt
            x[1:-1, 1:-1][b_in] = (f0_in[b_in] + a * nb[b_in]) * inv_denom[b_in]
        x[solid] = 0.0
        return x

    def step(
        self,
        height: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        obstacle: np.ndarray,
        src_h: np.ndarray,
        src_u: np.ndarray,
        src_v: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        solid, fluid = self._solid_and_fluid_masks(obstacle)
        dx = 1.0 / float(self.h - 2)
        inv_2dx = 0.5 / dx
        dt_s = self.dt / float(self.substeps)

        # Inject splash height / wake impulse smoothly
        h_cur = height.astype(np.float32) + self.dt * src_h.astype(np.float32)
        u_cur = u.astype(np.float32) + self.dt * src_u.astype(np.float32)
        v_cur = v.astype(np.float32) + self.dt * src_v.astype(np.float32)
        h_cur[solid] = 0.0
        u_cur[solid] = 0.0
        v_cur[solid] = 0.0

        fl_lt = fluid[1:-1, :-2]
        fl_rt = fluid[1:-1, 2:]
        fl_up = fluid[:-2, 1:-1]
        fl_dn = fluid[2:, 1:-1]
        fl_in = fluid[1:-1, 1:-1]

        vel_decay = max(0.0, 1.0 - self.drag * dt_s)
        h_decay = max(0.0, 1.0 - self.height_damp * dt_s)
        # Small Lax-Friedrichs-like diffusive stabilizer kills collocated odd-even checkerboard cleanly
        lap_eps = 0.018

        for _ in range(self.substeps):
            # 1. Symplectic momentum step: u^{n+1} = u^n - dt_s * g * grad(h^n) (exact reflective Neumann BC on h)
            hc = h_cur[1:-1, 1:-1]
            h_lt = np.where(fl_lt, h_cur[1:-1, :-2], hc)
            h_rt = np.where(fl_rt, h_cur[1:-1, 2:], hc)
            h_up = np.where(fl_up, h_cur[:-2, 1:-1], hc)
            h_dn = np.where(fl_dn, h_cur[2:, 1:-1], hc)

            dh_dx = (h_rt - h_lt) * inv_2dx
            dh_dy = (h_dn - h_up) * inv_2dx

            uc = u_cur[1:-1, 1:-1]
            vc = v_cur[1:-1, 1:-1]
            # Mild nonlinear self-advection for realistic breaking/wake curvature
            du_dx = (u_cur[1:-1, 2:] - u_cur[1:-1, :-2]) * inv_2dx
            du_dy = (u_cur[2:, 1:-1] - u_cur[:-2, 1:-1]) * inv_2dx
            dv_dx = (v_cur[1:-1, 2:] - v_cur[1:-1, :-2]) * inv_2dx
            dv_dy = (v_cur[2:, 1:-1] - v_cur[:-2, 1:-1]) * inv_2dx

            u_new = (uc - dt_s * (self.gravity * dh_dx + 0.18 * (uc * du_dx + vc * du_dy))) * vel_decay
            v_new = (vc - dt_s * (self.gravity * dh_dy + 0.18 * (uc * dv_dx + vc * dv_dy))) * vel_decay
            u_cur[1:-1, 1:-1] = np.where(fl_in, u_new, 0.0)
            v_cur[1:-1, 1:-1] = np.where(fl_in, v_new, 0.0)

            # 2. Continuity step: h^{n+1} = h^n - dt_s * div((H0 + 0.35 h) * u^{n+1})
            depth = np.maximum(0.30, self.base_depth + 0.35 * h_cur)
            qx = depth * u_cur
            qy = depth * v_cur
            # Solid cells have u=v=0 -> zero normal flux q=0 -> exact wave reflection!
            dqx_dx = (qx[1:-1, 2:] - qx[1:-1, :-2]) * inv_2dx
            dqy_dy = (qy[2:, 1:-1] - qy[:-2, 1:-1]) * inv_2dx

            # Mild Neumann Laplacian regularization suppresses collocated grid ringing
            lap_h = (h_lt + h_rt + h_up + h_dn - 4.0 * hc)
            h_new = (hc - dt_s * (dqx_dx + dqy_dy) + lap_eps * lap_h) * h_decay
            h_cur[1:-1, 1:-1] = np.where(fl_in, h_new, 0.0)

        # 3. Implicit surface-tension smoothing (smooth glistening game-water ripples)
        h_cur = self._implicit_smooth_neumann(h_cur, self.surface_tension, fluid, solid)
        np.clip(h_cur, WATER_HEIGHT_CLAMP[0], WATER_HEIGHT_CLAMP[1], out=h_cur)
        np.clip(u_cur, VELOCITY_CLAMP[0], VELOCITY_CLAMP[1], out=u_cur)
        np.clip(v_cur, VELOCITY_CLAMP[0], VELOCITY_CLAMP[1], out=v_cur)
        h_cur[solid] = 0.0
        u_cur[solid] = 0.0
        v_cur[solid] = 0.0
        return h_cur.astype(np.float32), u_cur.astype(np.float32), v_cur.astype(np.float32)


# ======================================================================
# 3. Geometry, Diagnostics, Feature Packing & Scenarios
# ======================================================================


def compute_vorticity_field(vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    curl = np.zeros_like(vx, dtype=np.float32)
    curl[1:-1, 1:-1] = 0.5 * (
        (vy[1:-1, 2:] - vy[1:-1, :-2]) - (vx[2:, 1:-1] - vx[:-2, 1:-1])
    )
    return curl


def compute_divergence_field(vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    div = np.zeros_like(vx, dtype=np.float32)
    div[1:-1, 1:-1] = 0.5 * (
        (vx[1:-1, 2:] - vx[1:-1, :-2]) + (vy[2:, 1:-1] - vy[:-2, 1:-1])
    )
    return div


def compute_spatial_stats(ch0: np.ndarray, ch1: np.ndarray, ch2: np.ndarray) -> np.ndarray:
    """Fast vectorized 24-D 2x2 quadrant physics summary (mean, std, |grad|, curl, div, kinetic energy)."""
    h, w = ch0.shape
    mh, mw = h // 2, w // 2
    gx = np.zeros_like(ch0, dtype=np.float32)
    gy = np.zeros_like(ch0, dtype=np.float32)
    gx[1:-1, 1:-1] = 0.5 * (ch0[1:-1, 2:] - ch0[1:-1, :-2])
    gy[1:-1, 1:-1] = 0.5 * (ch0[2:, 1:-1] - ch0[:-2, 1:-1])
    gmag = np.sqrt(gx * gx + gy * gy)
    curl = compute_vorticity_field(ch1, ch2)
    div = compute_divergence_field(ch1, ch2)
    ke = 0.5 * (ch1 * ch1 + ch2 * ch2)

    q0 = ch0.reshape(2, mh, 2, mw).transpose(0, 2, 1, 3).reshape(4, mh * mw)
    qg = gmag.reshape(2, mh, 2, mw).transpose(0, 2, 1, 3).reshape(4, mh * mw)
    qc = curl.reshape(2, mh, 2, mw).transpose(0, 2, 1, 3).reshape(4, mh * mw)
    qd = div.reshape(2, mh, 2, mw).transpose(0, 2, 1, 3).reshape(4, mh * mw)
    qk = ke.reshape(2, mh, 2, mw).transpose(0, 2, 1, 3).reshape(4, mh * mw)

    out = np.empty((4, 6), dtype=np.float32)
    out[:, 0] = q0.mean(axis=1) * 3.0
    out[:, 1] = q0.std(axis=1) * 3.0
    out[:, 2] = qg.mean(axis=1) * 6.0
    out[:, 3] = qc.mean(axis=1) * 2.5
    out[:, 4] = qd.mean(axis=1) * 2.5
    out[:, 5] = qk.mean(axis=1) * 2.0
    return out.reshape(-1)


def make_circle_obstacle(
    cx_norm: float, cy_norm: float, r_norm: float, h: int = GRID_H, w: int = GRID_W
) -> np.ndarray:
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    mask = (((xx - float(cx_norm)) ** 2 + (yy - float(cy_norm)) ** 2) <= float(r_norm) ** 2).astype(np.float32)
    mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0.0
    return mask


def splat_mexican_hat_water(
    cx_norm: float,
    cy_norm: float,
    radius_norm: float,
    amp_h: float,
    amp_u: float,
    amp_v: float,
    obstacle: np.ndarray,
    h: int = GRID_H,
    w: int = GRID_W,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-mean Mexican-hat wave displacement + velocity impulse (zero net water volume drift!)."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    sigma2 = max(1e-4, float(radius_norm) ** 2)
    r2 = (xx - float(cx_norm)) ** 2 + (yy - float(cy_norm)) ** 2
    g = np.exp(-r2 / (2.0 * sigma2)).astype(np.float32)
    # Ricker / Mexican-hat profile has zero spatial integral -> crisp ripples without flooding closed pool
    mh = ((1.0 - r2 / (2.0 * sigma2)) * g).astype(np.float32)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = 0.0
    mh[0, :] = mh[-1, :] = mh[:, 0] = mh[:, -1] = 0.0
    g[obstacle > 0.5] = 0.0
    mh[obstacle > 0.5] = 0.0
    # Subtract tiny residual discrete mean over active fluid cells
    active = (obstacle <= 0.5)
    active[0, :] = active[-1, :] = active[:, 0] = active[:, -1] = False
    if np.any(active):
        mh[active] -= float(np.mean(mh[active]))
    return (mh * float(amp_h)).astype(np.float32), (g * float(amp_u)).astype(np.float32), (g * float(amp_v)).astype(np.float32)


def splat_gaussian_emitter(
    cx_norm: float,
    cy_norm: float,
    radius_norm: float,
    amp_0: float,
    amp_1: float,
    amp_2: float,
    obstacle: np.ndarray,
    h: int = GRID_H,
    w: int = GRID_W,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    sigma2 = max(1e-4, float(radius_norm) ** 2)
    g = np.exp(-((xx - float(cx_norm)) ** 2 + (yy - float(cy_norm)) ** 2) / (2.0 * sigma2)).astype(np.float32)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = 0.0
    g[obstacle > 0.5] = 0.0
    return (g * float(amp_0)).astype(np.float32), (g * float(amp_1)).astype(np.float32), (g * float(amp_2)).astype(np.float32)


@dataclass
class ScenarioConfig:
    """Unified deterministic Smoke/Cloud OR Water Surface scenario config."""

    name: str
    regime: str  # "smoke" | "water"
    kind: str    # smoke: "plume"|"twin_vortex"|"obstacle_wake"|"moving_linear"|"moving_figure8"
                 # water: "water_raindrops"|"water_obstacle_wave"|"water_moving_linear"|"water_moving_figure8"
    seed: int
    n_steps: int = 50
    # Shared/regime physics params
    buoyancy: float = 0.85       # smoke buoyancy (or water gravity)
    vorticity_eps: float = 1.45  # smoke vorticity (or water drag)
    viscosity: float = 0.0012    # smoke visc (or water height_damp)
    diffusion: float = 0.0006    # smoke diff (or water surface_tension)
    dissipation: float = 0.968   # smoke dissipation (or 1.0 for water)
    # Emitter 1
    e1_x: float = 0.50
    e1_y: float = 0.80
    e1_vx: float = 0.0
    e1_vy: float = -7.0
    e1_d: float = 2.4
    e1_r: float = 0.066
    # Optional Emitter 2
    e2_active: bool = False
    e2_x: float = 0.80
    e2_y: float = 0.50
    e2_vx: float = -7.0
    e2_vy: float = 0.0
    e2_d: float = 2.2
    e2_r: float = 0.064
    # Optional solid circular obstacle
    has_obstacle: bool = False
    obs_cx: float = 0.48
    obs_cy: float = 0.50
    obs_r: float = 0.125
    # Motion / pulse / wave parameters
    sway_amp: float = 0.04
    sway_freq: float = 0.18
    move_dx: float = 0.0
    move_dy: float = 0.0
    phase: float = 0.0


def build_obstacle(cfg: ScenarioConfig) -> np.ndarray:
    if not cfg.has_obstacle:
        return np.zeros((GRID_H, GRID_W), dtype=np.float32)
    return make_circle_obstacle(cfg.obs_cx, cfg.obs_cy, cfg.obs_r, GRID_H, GRID_W)


def compute_step_forcing(
    step: int, cfg: ScenarioConfig, obstacle: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Compute instantaneous forcing (src_0, src_1, src_2) and emitter kinematics summary."""
    t = float(step)
    src_0 = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    src_1 = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    src_2 = np.zeros((GRID_H, GRID_W), dtype=np.float32)

    if cfg.kind == "plume":
        cx = float(np.clip(cfg.e1_x + cfg.sway_amp * math.sin(cfg.sway_freq * t + cfg.phase), 0.16, 0.84))
        cy = cfg.e1_y
        vx_j = cfg.e1_vx + 0.35 * math.cos(cfg.sway_freq * 1.3 * t + cfg.phase) * abs(cfg.e1_vy)
        vy_j = cfg.e1_vy
        pulse = 0.85 + 0.25 * math.sin(0.22 * t + cfg.phase)
        s0, s1, s2 = splat_gaussian_emitter(cx, cy, cfg.e1_r, cfg.e1_d * pulse, vx_j, vy_j, obstacle)
        src_0 += s0; src_1 += s1; src_2 += s2
        info = {"cx": cx, "cy": cy, "fx": vx_j, "fy": vy_j, "amp_0": cfg.e1_d * pulse}

    elif cfg.kind == "twin_vortex":
        p1 = 0.90 + 0.20 * math.sin(0.20 * t + cfg.phase)
        p2 = 0.90 + 0.20 * math.cos(0.20 * t + cfg.phase)
        cy1 = float(np.clip(cfg.e1_y + cfg.sway_amp * math.sin(cfg.sway_freq * t + cfg.phase), 0.20, 0.80))
        cy2 = float(np.clip(cfg.e2_y - cfg.sway_amp * math.sin(cfg.sway_freq * t + cfg.phase), 0.20, 0.80))
        s0, s1, s2 = splat_gaussian_emitter(cfg.e1_x, cy1, cfg.e1_r, cfg.e1_d * p1, cfg.e1_vx, cfg.e1_vy, obstacle)
        q0, q1, q2 = splat_gaussian_emitter(cfg.e2_x, cy2, cfg.e2_r, cfg.e2_d * p2, cfg.e2_vx, cfg.e2_vy, obstacle)
        src_0 += s0 + q0; src_1 += s1 + q1; src_2 += s2 + q2
        info = {
            "cx": 0.5 * (cfg.e1_x + cfg.e2_x),
            "cy": 0.5 * (cy1 + cy2),
            "fx": 0.5 * (cfg.e1_vx + cfg.e2_vx),
            "fy": 0.5 * (cfg.e1_vy + cfg.e2_vy),
            "amp_0": 0.5 * (cfg.e1_d * p1 + cfg.e2_d * p2),
        }

    elif cfg.kind == "obstacle_wake":
        cy = float(np.clip(cfg.e1_y + cfg.sway_amp * math.sin(cfg.sway_freq * t + cfg.phase), 0.20, 0.80))
        s0, s1, s2 = splat_gaussian_emitter(cfg.e1_x, cy, cfg.e1_r, cfg.e1_d, cfg.e1_vx, cfg.e1_vy, obstacle)
        src_0 += s0; src_1 += s1; src_2 += s2
        info = {"cx": cfg.e1_x, "cy": cy, "fx": cfg.e1_vx, "fy": cfg.e1_vy, "amp_0": cfg.e1_d}

    elif cfg.kind == "moving_linear":
        frac = min(1.0, t / max(1.0, float(cfg.n_steps - 1)))
        cx = float(np.clip(cfg.e1_x + cfg.move_dx * frac, 0.14, 0.86))
        cy = float(np.clip(cfg.e1_y + cfg.move_dy * frac, 0.14, 0.86))
        fx = cfg.move_dx * 11.0 + cfg.e1_vx
        fy = cfg.move_dy * 11.0 + cfg.e1_vy
        s0, s1, s2 = splat_gaussian_emitter(cx, cy, cfg.e1_r, cfg.e1_d, fx, fy, obstacle)
        src_0 += s0; src_1 += s1; src_2 += s2
        info = {"cx": cx, "cy": cy, "fx": fx, "fy": fy, "amp_0": cfg.e1_d}

    elif cfg.kind == "moving_figure8":
        theta = cfg.phase + 2.0 * math.pi * (t / max(1.0, float(cfg.n_steps)))
        ax, ay = 0.28, 0.23
        cx = float(np.clip(0.50 + ax * math.sin(theta), 0.15, 0.85))
        cy = float(np.clip(0.52 + ay * math.sin(2.0 * theta), 0.15, 0.85))
        tx = ax * math.cos(theta)
        ty = 2.0 * ay * math.cos(2.0 * theta)
        nrm = math.sqrt(tx * tx + ty * ty) + 1e-6
        fx = 7.2 * (tx / nrm)
        fy = 7.2 * (ty / nrm)
        s0, s1, s2 = splat_gaussian_emitter(cx, cy, cfg.e1_r, cfg.e1_d, fx, fy, obstacle)
        src_0 += s0; src_1 += s1; src_2 += s2
        info = {"cx": cx, "cy": cy, "fx": fx, "fy": fy, "amp_0": cfg.e1_d}

    # --- WATER SURFACE SCENARIOS ---
    elif cfg.kind == "water_raindrops":
        # Two staggered zero-mean raindrop splash rings creating high-contrast concentric wave interference!
        cx_out, cy_out, amp_out = cfg.e1_x, cfg.e1_y, 0.0
        period = max(6, int(round(1.0 / max(0.05, cfg.sway_freq))))
        ph1 = int(step + round(cfg.phase * 5.0)) % period
        if ph1 < 2:
            amp = cfg.e1_d * (1.0 if ph1 == 0 else 0.45)
            s0, s1, s2 = splat_mexican_hat_water(cfg.e1_x, cfg.e1_y, cfg.e1_r, amp, 0.0, 0.0, obstacle)
            src_0 += s0; src_1 += s1; src_2 += s2
            cx_out, cy_out, amp_out = cfg.e1_x, cfg.e1_y, amp
        if cfg.e2_active:
            ph2 = int(step + round(cfg.phase * 5.0) + period // 2) % period
            if ph2 < 2:
                amp2 = cfg.e2_d * (1.0 if ph2 == 0 else 0.45)
                q0, q1, q2 = splat_mexican_hat_water(cfg.e2_x, cfg.e2_y, cfg.e2_r, amp2, 0.0, 0.0, obstacle)
                src_0 += q0; src_1 += q1; src_2 += q2
                cx_out, cy_out, amp_out = cfg.e2_x, cfg.e2_y, amp2
        info = {"cx": cx_out, "cy": cy_out, "fx": 0.0, "fy": 0.0, "amp_0": amp_out}

    elif cfg.kind == "water_obstacle_wave":
        # Harmonic wave paddle pulsing zero-mean surface waves into a solid circular pillar (reflection + diffraction!)
        amp = cfg.e1_d * math.sin(cfg.sway_freq * 2.4 * t + cfg.phase)
        cy = float(np.clip(cfg.e1_y + cfg.sway_amp * math.cos(cfg.sway_freq * t), 0.22, 0.78))
        s0, s1, s2 = splat_mexican_hat_water(cfg.e1_x, cy, cfg.e1_r, amp, cfg.e1_vx * math.sin(cfg.sway_freq * 2.4 * t + cfg.phase), 0.0, obstacle)
        src_0 += s0; src_1 += s1; src_2 += s2
        info = {"cx": cfg.e1_x, "cy": cy, "fx": cfg.e1_vx, "fy": 0.0, "amp_0": amp}

    elif cfg.kind == "water_moving_linear":
        # Straight-line moving boat / finger dragging a crisp Kelvin V-wake across the pool (zero volume drift!)
        frac = min(1.0, t / max(1.0, float(cfg.n_steps - 1)))
        cx = float(np.clip(cfg.e1_x + cfg.move_dx * frac, 0.14, 0.86))
        cy = float(np.clip(cfg.e1_y + cfg.move_dy * frac, 0.14, 0.86))
        fx = cfg.move_dx * 2.6
        fy = cfg.move_dy * 2.6
        amp = cfg.e1_d * (0.75 + 0.35 * math.sin(0.55 * t + cfg.phase))
        s0, s1, s2 = splat_mexican_hat_water(cx, cy, cfg.e1_r, amp, fx, fy, obstacle)
        src_0 += s0; src_1 += s1; src_2 += s2
        info = {"cx": cx, "cy": cy, "fx": fx, "fy": fy, "amp_0": amp}

    elif cfg.kind == "water_moving_figure8":
        # HELD-OUT UNSEEN WATER SCENARIO: Curved Figure-8 boat/finger wake crossing its own reflected ripples!
        theta = cfg.phase + 2.0 * math.pi * (t / max(1.0, float(cfg.n_steps)))
        ax, ay = 0.27, 0.22
        cx = float(np.clip(0.50 + ax * math.sin(theta), 0.15, 0.85))
        cy = float(np.clip(0.50 + ay * math.sin(2.0 * theta), 0.15, 0.85))
        tx = ax * math.cos(theta)
        ty = 2.0 * ay * math.cos(2.0 * theta)
        nrm = math.sqrt(tx * tx + ty * ty) + 1e-6
        fx = 2.2 * (tx / nrm)
        fy = 2.2 * (ty / nrm)
        amp = cfg.e1_d * (0.80 + 0.30 * math.sin(0.60 * t))
        s0, s1, s2 = splat_mexican_hat_water(cx, cy, cfg.e1_r, amp, fx, fy, obstacle)
        src_0 += s0; src_1 += s1; src_2 += s2
        info = {"cx": cx, "cy": cy, "fx": fx, "fy": fy, "amp_0": amp}

    else:
        raise ValueError(f"Unknown scenario kind: {cfg.kind!r}")

    return src_0, src_1, src_2, info


def pack_model_input(
    ch0: np.ndarray,
    ch1: np.ndarray,
    ch2: np.ndarray,
    obstacle: np.ndarray,
    src_0: np.ndarray,
    src_1: np.ndarray,
    src_2: np.ndarray,
    cfg: ScenarioConfig,
    emitter_info: dict[str, float],
) -> np.ndarray:
    """Pack unified dual-regime input blocks: `fluid_grid` (5184D) + `regime_ctx` (16D) + `spatial_stats` (24D)."""
    inv_v = 1.0 / VEL_STATE_SCALE
    grid = np.stack(
        [
            ch0,
            ch1 * inv_v,
            ch2 * inv_v,
            obstacle,
            src_0 * (1.0 / 3.0),
            src_1 * (1.0 / 8.0),
            src_2 * (1.0 / 8.0),
            COORD_X,
            COORD_Y,
        ],
        axis=0,
    ).astype(np.float32)

    is_smoke = 1.0 if cfg.regime == "smoke" else 0.0
    is_water = 1.0 if cfg.regime == "water" else 0.0
    speed = np.sqrt(ch1 * ch1 + ch2 * ch2)
    regime_ctx = np.array(
        [
            is_smoke,  # [0] exact domain one-hot for Sparse MoE routing!
            is_water,  # [1] exact domain one-hot for Sparse MoE routing!
            cfg.buoyancy * 0.5,
            cfg.vorticity_eps * 0.5,
            cfg.viscosity * 10.0,
            cfg.diffusion * 100.0,
            float(np.mean(ch0)) * 3.0,
            float(np.max(np.abs(ch0))),
            float(np.mean(speed)),
            float(np.max(speed)) * 0.5,
            emitter_info["cx"] * 2.0 - 1.0,
            emitter_info["cy"] * 2.0 - 1.0,
            emitter_info["fx"] * 0.125,
            emitter_info["fy"] * 0.125,
            1.0 if cfg.has_obstacle else 0.0,
            float(np.mean(obstacle)) * 10.0,
        ],
        dtype=np.float32,
    )
    stats = compute_spatial_stats(ch0, ch1, ch2)
    return np.concatenate([grid.reshape(-1), regime_ctx, stats], axis=0)


def pack_state(ch0: np.ndarray, ch1: np.ndarray, ch2: np.ndarray) -> np.ndarray:
    inv_v = 1.0 / VEL_STATE_SCALE
    return np.stack([ch0, ch1 * inv_v, ch2 * inv_v], axis=0).astype(np.float32).reshape(-1)


def unpack_state(flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(flat, dtype=np.float32).reshape(3, GRID_H, GRID_W)
    return arr[0].copy(), (arr[1] * VEL_STATE_SCALE).copy(), (arr[2] * VEL_STATE_SCALE).copy()


def apply_forcing_step(
    ch0: np.ndarray,
    ch1: np.ndarray,
    ch2: np.ndarray,
    src_0: np.ndarray,
    src_1: np.ndarray,
    src_2: np.ndarray,
    obstacle: np.ndarray,
    *,
    regime: str = "smoke",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Operator-split Step 1: exact O(H*W) emitter/brush injection before Neural PDE evolution."""
    dt = 0.16 if regime == "water" else 0.14
    c0 = (ch0 + dt * src_0).astype(np.float32)
    c1 = (ch1 + dt * src_1).astype(np.float32)
    c2 = (ch2 + dt * src_2).astype(np.float32)
    solid = obstacle > 0.5
    c0[solid] = 0.0; c1[solid] = 0.0; c2[solid] = 0.0
    c0[0, :] = c0[-1, :] = c0[:, 0] = c0[:, -1] = 0.0
    c1[0, :] = c1[-1, :] = c1[:, 0] = c1[:, -1] = 0.0
    c2[0, :] = c2[-1, :] = c2[:, 0] = c2[:, -1] = 0.0
    return c0, c1, c2


def apply_residual_delta(
    ch0: np.ndarray,
    ch1: np.ndarray,
    ch2: np.ndarray,
    delta_flat: np.ndarray,
    obstacle: np.ndarray,
    *,
    regime: str = "smoke",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply predicted scaled residual delta + regime-appropriate physical bounds & solid obstacle BCs."""
    cur_s = pack_state(ch0, ch1, ch2)
    nxt_s = cur_s + (np.asarray(delta_flat, dtype=np.float32).reshape(-1) / DELTA_TARGET_SCALE)
    c0, c1, c2 = unpack_state(nxt_s)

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


def create_solver_for_cfg(cfg: ScenarioConfig) -> StableFluids2D | ShallowWater2D:
    if cfg.regime == "water":
        return ShallowWater2D(
            GRID_H,
            GRID_W,
            gravity=cfg.buoyancy,
            drag=cfg.vorticity_eps,
            height_damp=cfg.viscosity,
            surface_tension=cfg.diffusion,
        )
    return StableFluids2D(
        GRID_H,
        GRID_W,
        buoyancy=cfg.buoyancy,
        vorticity_eps=cfg.vorticity_eps,
        viscosity=cfg.viscosity,
        diffusion=cfg.diffusion,
        dissipation=cfg.dissipation,
        pressure_iters=30,
        diffuse_iters=12,
    )


def simulate_episode(cfg: ScenarioConfig) -> dict[str, Any]:
    """Run full ground-truth Smoke OR Water episode and return states, forcings, and packed transitions."""
    solver = create_solver_for_cfg(cfg)
    obstacle = build_obstacle(cfg)
    c0 = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    c1 = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    c2 = np.zeros((GRID_H, GRID_W), dtype=np.float32)

    ch0_hist: list[np.ndarray] = [c0.copy()]
    ch1_hist: list[np.ndarray] = [c1.copy()]
    ch2_hist: list[np.ndarray] = [c2.copy()]
    xs_in: list[np.ndarray] = []
    ys_delta: list[np.ndarray] = []
    forcings: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]] = []

    for t in range(cfg.n_steps):
        src_0, src_1, src_2, info = compute_step_forcing(t, cfg, obstacle)
        x_t = pack_model_input(c0, c1, c2, obstacle, src_0, src_1, src_2, cfg, info)
        s_t = pack_state(c0, c1, c2)

        c0_n, c1_n, c2_n = solver.step(c0, c1, c2, obstacle, src_0, src_1, src_2)
        s_n = pack_state(c0_n, c1_n, c2_n)

        xs_in.append(x_t)
        ys_delta.append(((s_n - s_t) * DELTA_TARGET_SCALE).astype(np.float32))
        forcings.append((src_0, src_1, src_2, info))

        c0, c1, c2 = c0_n, c1_n, c2_n
        ch0_hist.append(c0.copy())
        ch1_hist.append(c1.copy())
        ch2_hist.append(c2.copy())

    return {
        "cfg": cfg,
        "obstacle": obstacle,
        "ch0": np.stack(ch0_hist, axis=0),  # density (smoke) or height (water)
        "ch1": np.stack(ch1_hist, axis=0),  # vx / u
        "ch2": np.stack(ch2_hist, axis=0),  # vy / v
        "X": np.stack(xs_in, axis=0),
        "y_delta": np.stack(ys_delta, axis=0),
        "forcings": forcings,
    }


def sample_random_scenario(kind: str, seed: int, n_steps: int = 44) -> ScenarioConfig:
    """Deterministically sample a diverse Smoke OR Water VFX episode config for train/val splits."""
    rng = np.random.default_rng(int(seed))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))

    # --- SMOKE SCENARIOS ---
    if kind == "plume":
        return ScenarioConfig(
            name=f"plume_s{seed}",
            regime="smoke",
            kind="plume",
            seed=seed,
            n_steps=n_steps,
            buoyancy=float(rng.uniform(0.45, 1.15)),
            vorticity_eps=float(rng.uniform(1.10, 1.85)),
            e1_x=float(rng.uniform(0.22, 0.78)),
            e1_y=float(rng.uniform(0.68, 0.85)),
            e1_vx=float(rng.uniform(-1.5, 1.5)),
            e1_vy=float(rng.uniform(-8.2, -5.4)),
            e1_d=float(rng.uniform(1.9, 2.7)),
            e1_r=float(rng.uniform(0.056, 0.076)),
            sway_amp=float(rng.uniform(0.025, 0.08)),
            sway_freq=float(rng.uniform(0.14, 0.24)),
            phase=phase,
        )

    if kind == "twin_vortex":
        y_mid = float(rng.uniform(0.38, 0.64))
        y_off = float(rng.uniform(-0.11, 0.11))
        spd = float(rng.uniform(5.8, 8.2))
        return ScenarioConfig(
            name=f"twin_vortex_s{seed}",
            regime="smoke",
            kind="twin_vortex",
            seed=seed,
            n_steps=n_steps,
            buoyancy=float(rng.uniform(0.15, 0.48)),
            vorticity_eps=float(rng.uniform(1.15, 1.85)),
            e1_x=float(rng.uniform(0.14, 0.22)),
            e1_y=float(np.clip(y_mid - y_off, 0.22, 0.78)),
            e1_vx=spd,
            e1_vy=float(rng.uniform(-0.9, 0.9)),
            e1_d=float(rng.uniform(1.8, 2.5)),
            e1_r=float(rng.uniform(0.056, 0.072)),
            e2_active=True,
            e2_x=float(rng.uniform(0.78, 0.86)),
            e2_y=float(np.clip(y_mid + y_off, 0.22, 0.78)),
            e2_vx=-spd * float(rng.uniform(0.88, 1.12)),
            e2_vy=float(rng.uniform(-0.9, 0.9)),
            e2_d=float(rng.uniform(1.8, 2.5)),
            e2_r=float(rng.uniform(0.056, 0.072)),
            sway_amp=float(rng.uniform(0.015, 0.05)),
            sway_freq=float(rng.uniform(0.13, 0.22)),
            phase=phase,
        )

    if kind == "obstacle_wake":
        obs_r = float(rng.uniform(0.105, 0.148))
        obs_cx = float(rng.uniform(0.40, 0.56))
        obs_cy = float(rng.uniform(0.36, 0.64))
        return ScenarioConfig(
            name=f"obstacle_wake_s{seed}",
            regime="smoke",
            kind="obstacle_wake",
            seed=seed,
            n_steps=n_steps,
            buoyancy=float(rng.uniform(0.02, 0.16)),
            vorticity_eps=float(rng.uniform(1.35, 2.05)),
            e1_x=float(rng.uniform(0.12, 0.18)),
            e1_y=float(np.clip(obs_cy + rng.uniform(-0.08, 0.08), 0.24, 0.76)),
            e1_vx=float(rng.uniform(7.2, 10.4)),
            e1_vy=float(rng.uniform(-0.7, 0.7)),
            e1_d=float(rng.uniform(2.3, 3.3)),
            e1_r=float(rng.uniform(0.060, 0.078)),
            has_obstacle=True,
            obs_cx=obs_cx,
            obs_cy=obs_cy,
            obs_r=obs_r,
            sway_amp=float(rng.uniform(0.022, 0.055)),
            sway_freq=float(rng.uniform(0.15, 0.25)),
            phase=phase,
        )

    if kind == "moving_linear":
        x0, y0 = float(rng.uniform(0.18, 0.82)), float(rng.uniform(0.18, 0.82))
        x1, y1 = float(rng.uniform(0.18, 0.82)), float(rng.uniform(0.18, 0.82))
        while math.hypot(x1 - x0, y1 - y0) < 0.35:
            x1, y1 = float(rng.uniform(0.18, 0.82)), float(rng.uniform(0.18, 0.82))
        return ScenarioConfig(
            name=f"moving_linear_s{seed}",
            regime="smoke",
            kind="moving_linear",
            seed=seed,
            n_steps=n_steps,
            buoyancy=float(rng.uniform(0.20, 0.55)),
            vorticity_eps=float(rng.uniform(1.10, 1.80)),
            e1_x=x0, e1_y=y0,
            e1_vx=float(rng.uniform(-1.0, 1.0)),
            e1_vy=float(rng.uniform(-1.0, 1.0)),
            e1_d=float(rng.uniform(1.9, 2.6)),
            e1_r=float(rng.uniform(0.056, 0.072)),
            move_dx=x1 - x0, move_dy=y1 - y0,
            phase=phase,
        )

    # --- WATER SURFACE SCENARIOS ---
    if kind == "water_raindrops":
        has_obs = bool(rng.random() < 0.30)
        return ScenarioConfig(
            name=f"water_raindrops_s{seed}",
            regime="water",
            kind="water_raindrops",
            seed=seed,
            n_steps=n_steps,
            buoyancy=float(rng.uniform(0.20, 0.30)),      # gravity g
            vorticity_eps=float(rng.uniform(0.16, 0.28)),  # drag
            viscosity=float(rng.uniform(0.04, 0.09)),      # height_damp
            diffusion=float(rng.uniform(0.00035, 0.00065)),# surface_tension
            dissipation=1.0,
            e1_x=float(rng.uniform(0.22, 0.78)),
            e1_y=float(rng.uniform(0.22, 0.78)),
            e1_d=float(rng.uniform(5.8, 8.2)),
            e1_r=float(rng.uniform(0.068, 0.088)),
            e2_active=True,
            e2_x=float(rng.uniform(0.22, 0.78)),
            e2_y=float(rng.uniform(0.22, 0.78)),
            e2_d=float(rng.uniform(5.6, 8.0)),
            e2_r=float(rng.uniform(0.068, 0.088)),
            has_obstacle=has_obs,
            obs_cx=float(rng.uniform(0.38, 0.62)),
            obs_cy=float(rng.uniform(0.38, 0.62)),
            obs_r=float(rng.uniform(0.095, 0.130)),
            sway_freq=float(rng.uniform(0.11, 0.16)),
            phase=phase,
        )

    if kind == "water_obstacle_wave":
        obs_cx = float(rng.uniform(0.42, 0.60))
        obs_cy = float(rng.uniform(0.36, 0.64))
        return ScenarioConfig(
            name=f"water_obstacle_wave_s{seed}",
            regime="water",
            kind="water_obstacle_wave",
            seed=seed,
            n_steps=n_steps,
            buoyancy=float(rng.uniform(0.22, 0.30)),
            vorticity_eps=float(rng.uniform(0.15, 0.25)),
            viscosity=float(rng.uniform(0.04, 0.08)),
            diffusion=float(rng.uniform(0.00035, 0.00060)),
            dissipation=1.0,
            e1_x=float(rng.uniform(0.14, 0.22)),
            e1_y=float(np.clip(obs_cy + rng.uniform(-0.10, 0.10), 0.24, 0.76)),
            e1_vx=float(rng.uniform(0.8, 1.8)),
            e1_vy=0.0,
            e1_d=float(rng.uniform(4.0, 5.6)),
            e1_r=float(rng.uniform(0.068, 0.088)),
            has_obstacle=True,
            obs_cx=obs_cx,
            obs_cy=obs_cy,
            obs_r=float(rng.uniform(0.105, 0.145)),
            sway_amp=float(rng.uniform(0.02, 0.06)),
            sway_freq=float(rng.uniform(0.18, 0.26)),
            phase=phase,
        )

    if kind == "water_moving_linear":
        x0, y0 = float(rng.uniform(0.18, 0.82)), float(rng.uniform(0.18, 0.82))
        x1, y1 = float(rng.uniform(0.18, 0.82)), float(rng.uniform(0.18, 0.82))
        while math.hypot(x1 - x0, y1 - y0) < 0.35:
            x1, y1 = float(rng.uniform(0.18, 0.82)), float(rng.uniform(0.18, 0.82))
        return ScenarioConfig(
            name=f"water_moving_linear_s{seed}",
            regime="water",
            kind="water_moving_linear",
            seed=seed,
            n_steps=n_steps,
            buoyancy=float(rng.uniform(0.21, 0.29)),
            vorticity_eps=float(rng.uniform(0.18, 0.28)),
            viscosity=float(rng.uniform(0.05, 0.09)),
            diffusion=float(rng.uniform(0.00035, 0.00060)),
            dissipation=1.0,
            e1_x=x0, e1_y=y0,
            e1_d=float(rng.uniform(2.0, 3.2)),
            e1_r=float(rng.uniform(0.058, 0.075)),
            move_dx=x1 - x0, move_dy=y1 - y0,
            phase=phase,
        )

    raise ValueError(f"Unsupported random scenario kind: {kind!r}")


def get_heldout_test_scenarios(n_steps: int = 50) -> list[ScenarioConfig]:
    """Strictly held-out test scenarios across BOTH Smoke/Cloud (3) AND Water Surface (3)."""
    return [
        # --- SMOKE / CLOUD HELD-OUT SCENARIOS ---
        ScenarioConfig(
            name="smoke_twin_vortex",
            regime="smoke",
            kind="twin_vortex",
            seed=9001,
            n_steps=n_steps,
            buoyancy=0.30,
            vorticity_eps=1.65,
            e1_x=0.16, e1_y=0.44, e1_vx=7.4, e1_vy=0.25, e1_d=2.2, e1_r=0.064,
            e2_active=True,
            e2_x=0.84, e2_y=0.58, e2_vx=-7.4, e2_vy=-0.25, e2_d=2.2, e2_r=0.064,
            sway_amp=0.028, sway_freq=0.18, phase=0.4,
        ),
        ScenarioConfig(
            name="smoke_obstacle_wake",
            regime="smoke",
            kind="obstacle_wake",
            seed=9002,
            n_steps=n_steps,
            buoyancy=0.04,
            vorticity_eps=1.85,
            e1_x=0.14, e1_y=0.50, e1_vx=9.6, e1_vy=0.0, e1_d=3.1, e1_r=0.072,
            has_obstacle=True, obs_cx=0.45, obs_cy=0.50, obs_r=0.125,
            sway_amp=0.045, sway_freq=0.22, phase=0.8,
        ),
        ScenarioConfig(
            name="smoke_unseen_emitter",
            regime="smoke",
            kind="moving_figure8",
            seed=9003,
            n_steps=n_steps,
            buoyancy=0.38,
            vorticity_eps=1.55,
            e1_d=2.3, e1_r=0.064,
            phase=0.3,
        ),
        # --- WATER SURFACE HELD-OUT SCENARIOS ---
        ScenarioConfig(
            name="water_raindrop_interference",
            regime="water",
            kind="water_raindrops",
            seed=9101,
            n_steps=n_steps,
            buoyancy=0.25,
            vorticity_eps=0.18,
            viscosity=0.050,
            diffusion=0.00045,
            dissipation=1.0,
            e1_x=0.34, e1_y=0.40, e1_d=7.6, e1_r=0.078,
            e2_active=True,
            e2_x=0.68, e2_y=0.62, e2_d=7.6, e2_r=0.078,
            sway_freq=0.13, phase=0.2,
        ),
        ScenarioConfig(
            name="water_obstacle_diffraction",
            regime="water",
            kind="water_obstacle_wave",
            seed=9102,
            n_steps=n_steps,
            buoyancy=0.26,
            vorticity_eps=0.18,
            viscosity=0.05,
            diffusion=0.00045,
            dissipation=1.0,
            e1_x=0.16, e1_y=0.50, e1_vx=1.3, e1_vy=0.0, e1_d=5.0, e1_r=0.078,
            has_obstacle=True, obs_cx=0.50, obs_cy=0.50, obs_r=0.130,
            sway_amp=0.03, sway_freq=0.22, phase=0.5,
        ),
        ScenarioConfig(
            name="water_unseen_boat_wake",
            regime="water",
            kind="water_moving_figure8",
            seed=9103,
            n_steps=n_steps,
            buoyancy=0.25,
            vorticity_eps=0.21,
            viscosity=0.06,
            diffusion=0.00045,
            dissipation=1.0,
            e1_d=2.8, e1_r=0.064,
            phase=0.4,
        ),
    ]


def build_fluid_dataset(
    *,
    n_train_smoke_per_kind: int = 32,
    n_train_water_per_kind: int = 50,
    n_train_moving_bonus: int = 24,
    n_val_per_kind: int = 3,
    n_steps: int = 32,
    pushforward_noise_frac: float = 0.20,
    noise_sigma_0: float = 0.003,
    noise_sigma_v: float = 0.004,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate balanced dual-regime (Smoke + Water) leak-free train/val dataset."""
    smoke_kinds = ("plume", "twin_vortex", "obstacle_wake", "moving_linear")
    water_kinds = ("water_raindrops", "water_obstacle_wave", "water_moving_linear")
    all_specs = [
        (k, n_train_smoke_per_kind + (n_train_moving_bonus if k == "moving_linear" else 0))
        for k in smoke_kinds
    ] + [
        (k, n_train_water_per_kind + (int(round(0.4 * n_train_moving_bonus)) if k == "water_moving_linear" else 0))
        for k in water_kinds
    ]
    rng = np.random.default_rng(int(seed))

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    split_list: list[str] = []
    group_list: list[str] = []

    train_ep_idx = 0
    val_ep_idx = 0
    train_smoke_eps = 0
    train_water_eps = 0

    for ki, (kind, n_tr_ep) in enumerate(all_specs):
        # Train episodes: seeds 1000..4999
        for i in range(n_tr_ep):
            ep_seed = 1000 + ki * 500 + i
            cfg = sample_random_scenario(kind, ep_seed, n_steps=n_steps)
            ep = simulate_episode(cfg)
            gid = f"train_{kind}_{train_ep_idx:03d}"
            train_ep_idx += 1
            if cfg.regime == "smoke":
                train_smoke_eps += 1
            else:
                train_water_eps += 1

            X_clean = ep["X"]
            y_clean = ep["y_delta"]
            T = len(X_clean)
            X_list.append(X_clean)
            y_list.append(y_clean)
            split_list.extend(["train"] * T)
            group_list.extend([gid] * T)

            # Gentle pushforward denoising augmentation on a subset of TRAIN frames ONLY
            n_noisy = int(round(T * float(pushforward_noise_frac)))
            if n_noisy > 0:
                obs = ep["obstacle"]
                solid = obs > 0.5
                border = np.zeros((GRID_H, GRID_W), dtype=bool)
                border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
                active_mask = (~(solid | border)).astype(np.float32)
                c0_lo, c0_hi = WATER_HEIGHT_CLAMP if cfg.regime == "water" else SMOKE_DENSITY_CLAMP

                pick_ts = rng.choice(T, size=n_noisy, replace=False)
                X_noisy = X_clean[pick_ts].copy()
                y_noisy = y_clean[pick_ts].copy()
                for row_i, t in enumerate(pick_ts):
                    eps_0 = rng.normal(0.0, noise_sigma_0, size=(GRID_H, GRID_W)).astype(np.float32) * active_mask
                    eps_1 = rng.normal(0.0, noise_sigma_v, size=(GRID_H, GRID_W)).astype(np.float32) * active_mask
                    eps_2 = rng.normal(0.0, noise_sigma_v, size=(GRID_H, GRID_W)).astype(np.float32) * active_mask

                    c0_cur = X_clean[t, 0 : GRID_H * GRID_W].reshape(GRID_H, GRID_W)
                    c1_cur = X_clean[t, GRID_H * GRID_W : 2 * GRID_H * GRID_W].reshape(GRID_H, GRID_W)
                    c2_cur = X_clean[t, 2 * GRID_H * GRID_W : 3 * GRID_H * GRID_W].reshape(GRID_H, GRID_W)

                    c0_p = np.clip(c0_cur + eps_0, c0_lo, c0_hi)
                    c1_p = np.clip(c1_cur + eps_1, VELOCITY_CLAMP[0] / VEL_STATE_SCALE, VELOCITY_CLAMP[1] / VEL_STATE_SCALE)
                    c2_p = np.clip(c2_cur + eps_2, VELOCITY_CLAMP[0] / VEL_STATE_SCALE, VELOCITY_CLAMP[1] / VEL_STATE_SCALE)

                    eps_flat = np.stack([c0_p - c0_cur, c1_p - c1_cur, c2_p - c2_cur], axis=0).reshape(-1)
                    X_noisy[row_i, 0 : STATE_FLAT_DIM] = np.stack([c0_p, c1_p, c2_p], axis=0).reshape(-1)
                    y_noisy[row_i] = y_clean[t] - eps_flat * DELTA_TARGET_SCALE

                X_list.append(X_noisy)
                y_list.append(y_noisy)
                split_list.extend(["train"] * n_noisy)
                group_list.extend([gid] * n_noisy)

        # Validation episodes: seeds 5000..8499 (100% clean, zero leakage!)
        for i in range(n_val_per_kind):
            ep_seed = 5000 + ki * 500 + i
            cfg = sample_random_scenario(kind, ep_seed, n_steps=n_steps)
            ep = simulate_episode(cfg)
            gid = f"val_{kind}_{val_ep_idx:03d}"
            val_ep_idx += 1

            X_list.append(ep["X"])
            y_list.append(ep["y_delta"])
            split_list.extend(["val"] * len(ep["X"]))
            group_list.extend([gid] * len(ep["X"]))

    X_all = np.concatenate(X_list, axis=0).astype(np.float32)
    y_all = np.concatenate(y_list, axis=0).astype(np.float32)
    return {
        "X": X_all,
        "y": y_all,
        "split": np.asarray(split_list, dtype=str),
        "group_id": np.asarray(group_list, dtype=str),
        "meta": {
            "grid_h": GRID_H,
            "grid_w": GRID_W,
            "in_channels": IN_CHANNELS,
            "state_channels": STATE_CHANNELS,
            "regime_ctx_dim": REGIME_CTX_DIM,
            "spatial_stats_dim": SPATIAL_STATS_DIM,
            "n_train_episodes": train_ep_idx,
            "n_train_smoke_episodes": train_smoke_eps,
            "n_train_water_episodes": train_water_eps,
            "n_val_episodes": val_ep_idx,
            "n_steps": n_steps,
            "pushforward_noise_frac": pushforward_noise_frac,
            "noise_sigma_0": noise_sigma_0,
            "noise_sigma_v": noise_sigma_v,
            "delta_target_scale": DELTA_TARGET_SCALE,
        },
    }


if __name__ == "__main__":
    import time

    for sc in get_heldout_test_scenarios(50):
        t0 = time.perf_counter()
        ep = simulate_episode(sc)
        ms = (time.perf_counter() - t0) * 1000.0 / sc.n_steps
        c0 = ep["ch0"]
        spd = np.hypot(ep["ch1"], ep["ch2"])
        drms = float(np.sqrt(np.mean(ep["y_delta"] ** 2)))
        print(
            f"[{sc.regime:5s}] {sc.name:28s} | {ms:.3f} ms/f ({1000.0/ms:5.0f} FPS) | "
            f"ch0=[{c0.min():+.2f}, {c0.max():+.2f}] | spd_max={spd.max():.2f} | delta_rms={drms:.4f}"
        )
