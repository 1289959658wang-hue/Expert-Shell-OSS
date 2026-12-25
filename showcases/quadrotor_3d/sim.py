"""Exact 3D 6-DoF Quadrotor Rigid-Body Simulator (Pure NumPy RK4 @ 200Hz).

State vector (17D):
  - p      [0:3]   : 3D world position (m, ENU Z-up)
  - v      [3:6]   : 3D world velocity (m/s)
  - q      [6:10]  : Unit quaternion [qw, qx, qy, qz] (body -> world, re-normalized every step)
  - omega  [10:13] : 3D body angular velocity [wx, wy, wz] (rad/s)
  - f      [13:17] : 4 first-order rotor thrust lag states [f0, f1, f2, f3] (N)

Three evaluation stress regimes:
  1. ``calm``: 3D Figure-8 ascending/undulating hoop-gate tracking, zero wind, nominal motors.
  2. ``gusts``: Strong unmodeled 3D lateral + vertical shear wind bursts + gust torques.
  3. ``motor_fault_gusts``: Mid-flight -22% thrust efficiency drop on Motor #1 + 3D wind gusts.

All neural observations are strictly observable onboard telemetry (VIO/EKF tracking error,
attitude, noisy MEMS gyro & accelerometer, and previous motor commands) with ZERO privileged
wind or motor-efficiency hints.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np


# ======================================================================
# Quaternion & SO(3) Rigid-Body Math (Pure NumPy)
# ======================================================================


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    out = q / n
    if out[0] < 0.0:
        out = -out
    return out


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2])) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1])) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return quat_normalize(np.array([w, x, y, z], dtype=np.float64))


def quat_deriv(q: np.ndarray, omega: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    wx, wy, wz = float(omega[0]), float(omega[1]), float(omega[2])
    return 0.5 * np.array(
        [
            -x * wx - y * wy - z * wz,
            w * wx + y * wz - z * wy,
            w * wy - x * wz + z * wx,
            w * wz + x * wy - y * wx,
        ],
        dtype=np.float64,
    )


def yaw_from_rotmat(R: np.ndarray) -> float:
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


# ======================================================================
# Quadrotor Physical Parameters & Orthogonal X-Mixer
# ======================================================================


@dataclass
class QuadrotorParams:
    mass: float = 1.0
    g: float = 9.81
    arm_len: float = 0.22
    k_yaw: float = 0.025
    t_max: float = 7.0  # N per rotor (total 28.0 N -> TWR 2.85)
    tau_motor: float = 0.030  # 30 ms first-order rotor lag
    inertia: np.ndarray = field(default_factory=lambda: np.array([0.011, 0.011, 0.020], dtype=np.float64))
    drag_lin: np.ndarray = field(default_factory=lambda: np.array([0.20, 0.20, 0.15], dtype=np.float64))
    drag_quad: np.ndarray = field(default_factory=lambda: np.array([0.024, 0.024, 0.018], dtype=np.float64))
    gust_torque_coeff: np.ndarray = field(default_factory=lambda: np.array([0.034, 0.034, 0.008], dtype=np.float64))
    dt_phys: float = 0.005  # 200 Hz RK4 physics integration
    substeps: int = 2  # 100 Hz control loop (2 RK4 substeps per control step)
    # Realistic onboard sensor noise (applied to neural & PID observations)
    acc_noise_std: float = 0.70  # m/s^2 MEMS vibration noise
    gyro_noise_std: float = 0.035  # rad/s MEMS gyro noise
    pos_noise_std: float = 0.008  # m VIO/EKF noise
    vel_noise_std: float = 0.025  # m/s VIO/EKF noise

    def __post_init__(self) -> None:
        self.inertia = np.asarray(self.inertia, dtype=np.float64)
        self.inv_inertia = 1.0 / self.inertia
        self.drag_lin = np.asarray(self.drag_lin, dtype=np.float64)
        self.drag_quad = np.asarray(self.drag_quad, dtype=np.float64)
        self.gust_torque_coeff = np.asarray(self.gust_torque_coeff, dtype=np.float64)
        self.dt_ctrl = self.dt_phys * self.substeps
        d = self.arm_len / math.sqrt(2.0)
        c = self.k_yaw
        # Motors (X-config, body +X fwd, +Y left, +Z up):
        # M1 (idx 0): Front-Right (+d, -d) CCW -> roll -d, pitch -d, yaw -c
        # M2 (idx 1): Front-Left  (+d, +d) CW  -> roll +d, pitch -d, yaw +c
        # M3 (idx 2): Rear-Left   (-d, +d) CCW -> roll +d, pitch +d, yaw -c
        # M4 (idx 3): Rear-Right  (-d, -d) CW  -> roll -d, pitch +d, yaw +c
        self.mixer = np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [-d, d, d, -d],
                [-d, -d, d, d],
                [-c, c, -c, c],
            ],
            dtype=np.float64,
        )
        self.mixer_inv = np.linalg.inv(self.mixer)
        self.u_hover = (self.mass * self.g / 4.0) / self.t_max


# ======================================================================
# 3D Analytical Figure-8 + Racing Gate Hoops Trajectory
# ======================================================================


@dataclass
class Figure8Trajectory:
    """Smooth C^infty 3D Figure-8 (Lissajous lemniscate) with vertical undulation and hoop gates."""

    ax: float = 3.5
    ay: float = 2.0
    az: float = 0.72
    z0: float = 2.55
    period: float = 6.4
    phase0: float = 0.0
    phi_z: float = 0.45
    direction: float = 1.0

    @property
    def w0(self) -> float:
        return (2.0 * math.pi / self.period) * self.direction

    def sample(self, t: float) -> dict[str, Any]:
        w = self.w0
        th = w * t + self.phase0
        th2 = 2.0 * th
        thz = th + self.phi_z

        px = self.ax * math.sin(th)
        py = self.ay * math.sin(th2)
        pz = self.z0 + self.az * math.sin(thz)

        vx = self.ax * w * math.cos(th)
        vy = self.ay * (2.0 * w) * math.cos(th2)
        vz = self.az * w * math.cos(thz)

        ax_v = -self.ax * (w * w) * math.sin(th)
        ay_v = -self.ay * (4.0 * w * w) * math.sin(th2)
        az_v = -self.az * (w * w) * math.sin(thz)

        yaw = 0.45 * math.sin(th)
        yaw_rate = 0.45 * w * math.cos(th)

        return {
            "p": np.array([px, py, pz], dtype=np.float64),
            "v": np.array([vx, vy, vz], dtype=np.float64),
            "a": np.array([ax_v, ay_v, az_v], dtype=np.float64),
            "yaw": yaw,
            "yaw_rate": yaw_rate,
        }

    def get_hoops(self, n_hoops: int = 6, radius: float = 0.85) -> list[dict[str, Any]]:
        hoops: list[dict[str, Any]] = []
        for i in range(n_hoops):
            t_h = (i / float(n_hoops)) * self.period
            ref = self.sample(t_h)
            v = ref["v"]
            tangent = v / max(1e-6, float(np.linalg.norm(v)))
            hoops.append(
                {
                    "id": i + 1,
                    "t_nom": round(t_h, 3),
                    "center": [round(float(c), 4) for c in ref["p"]],
                    "normal": [round(float(n), 4) for n in tangent],
                    "radius": float(radius),
                }
            )
        return hoops

    @classmethod
    def random(cls, rng: np.random.Generator, *, canonical: bool = False) -> "Figure8Trajectory":
        if canonical:
            return cls(ax=3.5, ay=2.0, az=0.72, z0=2.55, period=6.4, phase0=0.0, phi_z=0.45, direction=1.0)
        return cls(
            ax=float(rng.uniform(3.0, 3.9)),
            ay=float(rng.uniform(1.7, 2.3)),
            az=float(rng.uniform(0.55, 0.85)),
            z0=float(rng.uniform(2.35, 2.85)),
            period=float(rng.uniform(6.0, 7.2)),
            phase0=float(rng.uniform(0.0, 2.0 * math.pi)),
            phi_z=float(rng.uniform(-0.8, 0.8)),
            direction=1.0 if rng.random() < 0.5 else -1.0,
        )


# ======================================================================
# 3-Regime Wind Gust & Mid-Flight Motor Degradation Model
# ======================================================================


@dataclass
class GustEvent:
    t_start: float
    duration: float
    ramp: float
    vec: np.ndarray  # peak 3D wind velocity vector (m/s)
    turb_amp: float = 1.2
    turb_freq: float = 5.5
    turb_phase: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))


@dataclass
class EpisodeDisturbance:
    regime: str  # "calm" | "gusts" | "motor_fault_gusts"
    gusts: list[GustEvent] = field(default_factory=list)
    fault_motor_idx: int = -1  # 0 = Motor #1 (Front-Right), -1 = no fault
    fault_time: float = 1e9
    fault_ramp: float = 0.05
    fault_efficiency: float = 1.0  # e.g., 0.78 for -22% thrust drop

    def wind_xyz_at(self, t: float) -> tuple[float, float, float]:
        if not self.gusts:
            return 0.0, 0.0, 0.0
        wx = 0.0
        wy = 0.0
        wz = 0.0
        for g in self.gusts:
            if t < g.t_start or t > g.t_start + g.duration:
                continue
            dt_in = t - g.t_start
            dt_out = (g.t_start + g.duration) - t
            if dt_in < g.ramp:
                s = dt_in / max(1e-6, g.ramp)
                env = s * s * (3.0 - 2.0 * s)
            elif dt_out < g.ramp * 1.4:
                s = dt_out / max(1e-6, g.ramp * 1.4)
                env = s * s * (3.0 - 2.0 * s)
            else:
                env = 1.0
            ta = g.turb_amp * env
            ft = g.turb_freq * t
            wx += env * float(g.vec[0]) + ta * math.sin(ft + float(g.turb_phase[0]))
            wy += env * float(g.vec[1]) + ta * math.sin(ft + float(g.turb_phase[1]))
            wz += env * float(g.vec[2]) + ta * math.sin(ft + float(g.turb_phase[2]))
        return wx, wy, wz

    def wind_at(self, t: float) -> np.ndarray:
        wx, wy, wz = self.wind_xyz_at(t)
        return np.array([wx, wy, wz], dtype=np.float64)

    def motor_eff_tuple_at(self, t: float) -> tuple[float, float, float, float]:
        if self.fault_motor_idx < 0 or t < self.fault_time:
            return 1.0, 1.0, 1.0, 1.0
        if t >= self.fault_time + self.fault_ramp:
            val = self.fault_efficiency
        else:
            s = (t - self.fault_time) / max(1e-6, self.fault_ramp)
            val = 1.0 - s * (1.0 - self.fault_efficiency)
        idx = self.fault_motor_idx
        return (
            val if idx == 0 else 1.0,
            val if idx == 1 else 1.0,
            val if idx == 2 else 1.0,
            val if idx == 3 else 1.0,
        )

    def motor_efficiency_at(self, t: float) -> np.ndarray:
        return np.array(self.motor_eff_tuple_at(t), dtype=np.float64)

    @classmethod
    def sample(
        cls,
        regime: str,
        rng: np.random.Generator,
        *,
        duration: float = 6.4,
        training: bool = False,
        canonical: bool = False,
    ) -> "EpisodeDisturbance":
        if regime == "calm":
            return cls(regime="calm")

        gusts: list[GustEvent] = []
        if canonical and regime == "gusts":
            # Dramatic 3-burst showcase gust profile with lateral reversal + vertical shear
            specs = [
                (0.95, 1.45, 0.12, np.array([10.5, -5.8, -3.6]), 1.0),
                (2.80, 1.55, 0.12, np.array([-9.6, 7.6, 3.5]), 1.1),
                (4.65, 1.40, 0.12, np.array([7.2, 9.4, -3.8]), 1.0),
            ]
            for ts, dur, rmp, vec, ta in specs:
                gusts.append(
                    GustEvent(ts, dur, rmp, vec.astype(np.float64), ta, 5.2, np.array([0.4, 1.7, 2.9]))
                )
            return cls(regime="gusts", gusts=gusts)

        if canonical and regime == "motor_fault_gusts":
            # Canonical showcase Regime 3: Motor #1 drops -22% at t=1.20s + 3 strong 3D gusts
            specs = [
                (1.40, 1.50, 0.12, np.array([10.2, -6.2, -3.5]), 1.0),
                (3.25, 1.55, 0.12, np.array([-9.4, 7.4, 3.4]), 1.1),
                (4.95, 1.25, 0.12, np.array([7.6, 8.8, -3.8]), 1.0),
            ]
            for ts, dur, rmp, vec, ta in specs:
                gusts.append(
                    GustEvent(ts, dur, rmp, vec.astype(np.float64), ta, 5.4, np.array([0.9, 2.2, 4.1]))
                )
            return cls(
                regime="motor_fault_gusts",
                gusts=gusts,
                fault_motor_idx=0,  # Motor #1 (Front-Right)
                fault_time=1.20,
                fault_ramp=0.05,
                fault_efficiency=0.78,  # exact -22% efficiency drop
            )

        # Randomized gust bursts: identical gust severity for Regime 2 & Regime 3 (apples-to-apples!)
        n_gusts = 3 if not training else int(rng.integers(2, 4))
        base_times = np.linspace(0.65, max(1.8, duration - 1.65), n_gusts)
        prev_az = float(rng.uniform(0.0, 2.0 * math.pi))
        for i in range(n_gusts):
            ts = float(np.clip(base_times[i] + rng.uniform(-0.22, 0.22), 0.35, duration - 1.1))
            dur = float(rng.uniform(1.20, 1.65))
            rmp = float(rng.uniform(0.10, 0.16))
            az = prev_az + float(rng.uniform(1.3, 4.9))
            prev_az = az
            h_spd = float(rng.uniform(8.2, 12.6) if training else rng.uniform(9.4, 12.0))
            vz_spd = float(rng.choice([-1.0, 1.0]) * (rng.uniform(2.2, 4.6) if training else rng.uniform(2.8, 4.2)))
            vec = np.array([h_spd * math.cos(az), h_spd * math.sin(az), vz_spd], dtype=np.float64)
            gusts.append(
                GustEvent(
                    t_start=ts,
                    duration=dur,
                    ramp=rmp,
                    vec=vec,
                    turb_amp=float(rng.uniform(0.8, 1.3)),
                    turb_freq=float(rng.uniform(4.2, 6.8)),
                    turb_phase=rng.uniform(0.0, 2.0 * math.pi, size=3),
                )
            )

        if regime == "gusts":
            return cls(regime="gusts", gusts=gusts)

        if regime == "motor_fault_gusts":
            if training:
                t_fault = float(rng.uniform(0.30, min(3.4, duration - 1.8)))
                eff = float(rng.uniform(0.73, 0.84))
            else:
                # Strict held-out spec: mid-flight -22% efficiency drop on Motor #1!
                t_fault = float(rng.uniform(0.95, 1.85))
                eff = 0.78
            return cls(
                regime="motor_fault_gusts",
                gusts=gusts,
                fault_motor_idx=0,  # Motor #1 (Front-Right)
                fault_time=t_fault,
                fault_ramp=0.05,
                fault_efficiency=eff,
            )

        raise ValueError(f"Unknown regime: {regime!r}")


# ======================================================================
# Observable Onboard Telemetry + History Ring Buffer (ZERO Privileged Info)
# ======================================================================


OBS_KINEMATICS_DIM = 18
OBS_ATTITUDE_IMU_DIM = 19
OBS_SINGLE_FRAME_DIM = OBS_KINEMATICS_DIM + OBS_ATTITUDE_IMU_DIM  # 37
OBS_HISTORY_WINDOW_DIM = 45
OBS_V3_TOTAL_DIM = OBS_SINGLE_FRAME_DIM + OBS_HISTORY_WINDOW_DIM  # 82


class ObservableHistoryTracker:
    """Strictly observable raw multi-scale IMU, tracking & lagged-command history (ZERO wind/fault hints).

    Maintains a causal ring buffer at lags {4, 10, 18} (40ms, 100ms, 180ms) of
    [vel_err(3), omega_b(3), acc_imu_b(3), u_prev(4)] (39D) plus low-pass EMAs of
    [pos_err(3), acc_imu_b(3)] (6D) -> 45D total. Pairing lagged commands u(t-4..18)
    with lagged IMU/gyro exposes both 3D wind forces and Motor #1 -22% efficiency drops
    while preventing 1-step copy-u_{t-1} causal confusion.
    """

    LAGS = (4, 10, 18)

    def __init__(self, params: QuadrotorParams | None = None) -> None:
        self.params = params if params is not None else QuadrotorParams()
        self._buf: deque[np.ndarray] = deque(maxlen=max(self.LAGS) + 1)
        self._ema_pos_err = np.zeros(3, dtype=np.float32)
        self._ema_acc_b = np.zeros(3, dtype=np.float32)
        self._initialized = False

    def reset(self) -> None:
        self._buf.clear()
        self._ema_pos_err.fill(0.0)
        self._ema_acc_b.fill(0.0)
        self._initialized = False

    def update_and_get(
        self,
        pos_err: np.ndarray,
        vel_err: np.ndarray,
        vel_w: np.ndarray,
        R: np.ndarray,
        omega_b: np.ndarray,
        acc_imu_b: np.ndarray,
        u_prev: np.ndarray,
    ) -> np.ndarray:
        snap = np.concatenate([vel_err, omega_b, acc_imu_b, u_prev]).astype(np.float32)  # 13D
        if not self._initialized:
            for _ in range(max(self.LAGS) + 1):
                self._buf.append(snap.copy())
            self._ema_pos_err = pos_err.astype(np.float32).copy()
            self._ema_acc_b = acc_imu_b.astype(np.float32).copy()
            self._initialized = True
        else:
            self._buf.append(snap)
            self._ema_pos_err = 0.88 * self._ema_pos_err + 0.12 * pos_err.astype(np.float32)
            self._ema_acc_b = 0.85 * self._ema_acc_b + 0.15 * acc_imu_b.astype(np.float32)

        buf_list = list(self._buf)
        n = len(buf_list)
        lag_parts = [buf_list[max(0, n - 1 - k)] for k in self.LAGS]  # 3 * 13 = 39D
        return np.concatenate(lag_parts + [self._ema_pos_err, self._ema_acc_b], axis=0).astype(np.float32)  # 45D


# ======================================================================
# 6-DoF RK4 Quadrotor Simulator Environment
# ======================================================================


class QuadrotorSim:
    """Exact 6-DoF rigid-body quadrotor simulator with 200Hz RK4 integration."""

    CRASH_ALT_MIN = 0.15
    CRASH_TILT_COS_MIN = math.cos(math.radians(82.0))
    CRASH_POS_ERR_MAX = 3.5
    CRASH_OMEGA_MAX = 18.0

    def __init__(self, params: QuadrotorParams | None = None) -> None:
        self.params = params if params is not None else QuadrotorParams()
        self.state = np.zeros(17, dtype=np.float64)
        self.t = 0.0
        self.u_prev = np.full(4, self.params.u_hover, dtype=np.float64)
        self.last_acc_imu_true_b = np.array([0.0, 0.0, self.params.g], dtype=np.float64)
        self.traj = Figure8Trajectory()
        self.dist = EpisodeDisturbance(regime="calm")
        self.rng = np.random.default_rng(0)
        self.history = ObservableHistoryTracker(self.params)
        self.crashed = False
        self.crash_reason = ""
        self.crash_time = -1.0

    def aero_forces_and_torques(
        self,
        v: np.ndarray,
        R: np.ndarray,
        v_wind: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(F_aero_w, F_aero_b, tau_wind_b)`` for current velocity, orientation, and wind."""
        pr = self.params
        v_rel_b = R.T @ (v - v_wind)
        f_aero_b = -pr.drag_lin * v_rel_b - pr.drag_quad * np.abs(v_rel_b) * v_rel_b
        f_aero_w = R @ f_aero_b
        c = pr.gust_torque_coeff
        tau_wind_b = np.array(
            [
                c[0] * v_rel_b[1],
                -c[1] * v_rel_b[0],
                c[2] * float(np.clip(v_rel_b[0] * v_rel_b[1], -25.0, 25.0)),
            ],
            dtype=np.float64,
        )
        return f_aero_w, f_aero_b, tau_wind_b

    def _state_deriv(
        self,
        s: np.ndarray,
        u_cmd: np.ndarray,
        v_wind: np.ndarray,
        motor_eff: np.ndarray,
    ) -> np.ndarray:
        pr = self.params
        v = s[3:6]
        q = quat_normalize(s[6:10])
        omega = s[10:13]
        f = np.clip(s[13:17], 0.0, pr.t_max * 1.2)

        R = quat_to_rotmat(q)
        f_aero_w, _, tau_wind_b = self.aero_forces_and_torques(v, R, v_wind)

        wrench = pr.mixer @ f  # [T_total, tau_x, tau_y, tau_z]
        t_total = wrench[0]
        tau_motor_b = wrench[1:4]

        acc_w = np.array([0.0, 0.0, -pr.g], dtype=np.float64) + (R[:, 2] * t_total + f_aero_w) / pr.mass
        dq = quat_deriv(q, omega)
        j_omega = pr.inertia * omega
        gyro_cross = np.cross(omega, j_omega)
        domega = pr.inv_inertia * (tau_motor_b + tau_wind_b - gyro_cross)
        f_target = motor_eff * pr.t_max * u_cmd
        df = (f_target - f) / pr.tau_motor

        ds = np.empty(17, dtype=np.float64)
        ds[0:3] = v
        ds[3:6] = acc_w
        ds[6:10] = dq
        ds[10:13] = domega
        ds[13:17] = df
        return ds

    def reset(
        self,
        regime: str = "calm",
        *,
        seed: int = 0,
        duration: float = 7.0,
        training: bool = False,
        canonical: bool = False,
        init_perturb: float = 0.0,
        traj: Figure8Trajectory | None = None,
        dist: EpisodeDisturbance | None = None,
    ) -> dict[str, Any]:
        self.rng = np.random.default_rng(seed)
        self.traj = traj if traj is not None else Figure8Trajectory.random(self.rng, canonical=canonical)
        self.dist = (
            dist
            if dist is not None
            else EpisodeDisturbance.sample(regime, self.rng, duration=duration, training=training, canonical=canonical)
        )
        self.t = 0.0
        self.crashed = False
        self.crash_reason = ""
        self.crash_time = -1.0

        ref0 = self.traj.sample(0.0)
        p0 = ref0["p"].copy()
        v0 = ref0["v"].copy()

        # Align initial orientation to trajectory feedforward thrust + yaw so t=0 starts smoothly in flight
        pr = self.params
        f_nom = pr.mass * (ref0["a"] + np.array([0.0, 0.0, pr.g]))
        t_nom = float(np.linalg.norm(f_nom))
        b3 = f_nom / max(1e-6, t_nom)
        c1 = np.array([math.cos(ref0["yaw"]), math.sin(ref0["yaw"]), 0.0])
        b2 = np.cross(b3, c1)
        b2 /= max(1e-6, float(np.linalg.norm(b2)))
        b1 = np.cross(b2, b3)
        R0 = np.column_stack([b1, b2, b3])
        q0 = rotmat_to_quat(R0)
        omega0 = np.array([0.0, 0.0, ref0["yaw_rate"]], dtype=np.float64)

        if init_perturb > 0.0:
            p0 = p0 + self.rng.normal(0.0, init_perturb * 0.25, size=3)
            v0 = v0 + self.rng.normal(0.0, init_perturb * 0.45, size=3)
            omega0 = omega0 + self.rng.normal(0.0, init_perturb * 0.35, size=3)
            dq_p = np.array([1.0, *(self.rng.normal(0.0, init_perturb * 0.08, size=3))], dtype=np.float64)
            q0 = quat_normalize(
                np.array(
                    [
                        q0[0] * dq_p[0] - q0[1] * dq_p[1] - q0[2] * dq_p[2] - q0[3] * dq_p[3],
                        q0[0] * dq_p[1] + q0[1] * dq_p[0] + q0[2] * dq_p[3] - q0[3] * dq_p[2],
                        q0[0] * dq_p[2] - q0[1] * dq_p[3] + q0[2] * dq_p[0] + q0[3] * dq_p[1],
                        q0[0] * dq_p[3] + q0[1] * dq_p[2] - q0[2] * dq_p[1] + q0[3] * dq_p[0],
                    ]
                )
            )

        u0 = float(np.clip((t_nom / 4.0) / pr.t_max, 0.05, 0.95))
        f0 = np.full(4, u0 * pr.t_max, dtype=np.float64)
        self.state = np.concatenate([p0, v0, q0, omega0, f0])
        self.u_prev = np.full(4, u0, dtype=np.float64)
        self.last_acc_imu_true_b = np.array([0.0, 0.0, t_nom / pr.mass], dtype=np.float64)
        self.history.reset()
        return self.get_observation()

    def get_true_info(self) -> dict[str, Any]:
        """Ground-truth state & disturbance (ONLY for PrivilegedAdaptiveOracle & benchmark metrics!)."""
        s = self.state
        p = s[0:3].copy()
        v = s[3:6].copy()
        q = quat_normalize(s[6:10])
        R = quat_to_rotmat(q)
        omega = s[10:13].copy()
        f = s[13:17].copy()
        v_wind = self.dist.wind_at(self.t)
        motor_eff = self.dist.motor_efficiency_at(self.t)
        f_aero_w, f_aero_b, tau_wind_b = self.aero_forces_and_torques(v, R, v_wind)
        ref = self.traj.sample(self.t)
        return {
            "t": self.t,
            "p": p,
            "v": v,
            "q": q,
            "R": R,
            "omega": omega,
            "f": f,
            "u_prev": self.u_prev.copy(),
            "ref": ref,
            "v_wind": v_wind,
            "motor_eff": motor_eff,
            "f_aero_w": f_aero_w,
            "f_aero_b": f_aero_b,
            "tau_wind_b": tau_wind_b,
            "pos_err_norm": float(np.linalg.norm(ref["p"] - p)),
        }

    def get_observation(self) -> dict[str, Any]:
        """Strictly observable onboard sensor packet (ZERO wind or motor-efficiency inputs!)."""
        pr = self.params
        s = self.state
        p_meas = s[0:3] + self.rng.normal(0.0, pr.pos_noise_std, size=3)
        v_meas = s[3:6] + self.rng.normal(0.0, pr.vel_noise_std, size=3)
        q = quat_normalize(s[6:10])
        R = quat_to_rotmat(q)
        omega_meas = s[10:13] + self.rng.normal(0.0, pr.gyro_noise_std, size=3)
        acc_imu_meas = self.last_acc_imu_true_b + self.rng.normal(0.0, pr.acc_noise_std, size=3)

        ref = self.traj.sample(self.t)
        ref_la = self.traj.sample(self.t + 0.25)

        pos_err = ref["p"] - p_meas
        vel_err = ref["v"] - v_meas
        lookahead = ref_la["p"] - p_meas
        yaw_now = yaw_from_rotmat(R)
        yaw_err = ref["yaw"] - yaw_now
        yaw_sc = np.array([math.sin(yaw_err), math.cos(yaw_err)], dtype=np.float64)

        kinematics_error = np.concatenate(
            [
                pos_err,
                vel_err,
                v_meas,
                ref["a"],
                lookahead,
                yaw_sc,
                np.array([ref["yaw_rate"]], dtype=np.float64),
            ]
        ).astype(np.float32)  # 18D

        attitude_imu_15 = np.concatenate(
            [
                R[:, 0],
                R[:, 1],
                R[:, 2],
                omega_meas,
                acc_imu_meas,
            ]
        ).astype(np.float32)  # 15D
        prev_motors = self.u_prev.astype(np.float32)  # 4D
        attitude_imu = np.concatenate([attitude_imu_15, prev_motors], axis=0)  # 19D

        history_window = self.history.update_and_get(
            pos_err, vel_err, v_meas, R, omega_meas, acc_imu_meas, self.u_prev
        )  # 18D

        return {
            "kinematics_error": kinematics_error,
            "attitude_imu": attitude_imu,
            "attitude_imu_15": attitude_imu_15,
            "prev_motors": prev_motors,
            "history_window": history_window,
            "flat_37": np.concatenate([kinematics_error, attitude_imu], axis=0),
            "flat_v3": np.concatenate([kinematics_error, attitude_imu_15, prev_motors, history_window], axis=0),
            # Observable state for ClassicalCascadedPID (noisy VIO + gyro only, NO wind/fault!)
            "pid_obs": {
                "p": p_meas,
                "v": v_meas,
                "R": R,
                "omega": omega_meas,
                "ref": ref,
            },
        }

    def _state_deriv_fast(
        self,
        s: np.ndarray,
        u0: float,
        u1: float,
        u2: float,
        u3: float,
        wx_wind: float,
        wy_wind: float,
        wz_wind: float,
        e0: float,
        e1: float,
        e2: float,
        e3: float,
        out: np.ndarray,
    ) -> None:
        pr = self.params
        vx, vy, vz = float(s[3]), float(s[4]), float(s[5])
        qw, qx, qy, qz = float(s[6]), float(s[7]), float(s[8]), float(s[9])
        qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if qn > 1e-12:
            inv_qn = 1.0 / qn
            qw *= inv_qn
            qx *= inv_qn
            qy *= inv_qn
            qz *= inv_qn
        ox, oy, oz = float(s[10]), float(s[11]), float(s[12])
        f_lim = pr.t_max * 1.2
        f0 = min(max(float(s[13]), 0.0), f_lim)
        f1 = min(max(float(s[14]), 0.0), f_lim)
        f2 = min(max(float(s[15]), 0.0), f_lim)
        f3 = min(max(float(s[16]), 0.0), f_lim)

        xx, yy, zz = qx * qx, qy * qy, qz * qz
        xy, xz, yz = qx * qy, qx * qz, qy * qz
        wqx, wqy, wqz = qw * qx, qw * qy, qw * qz

        r00 = 1.0 - 2.0 * (yy + zz)
        r01 = 2.0 * (xy - wqz)
        r02 = 2.0 * (xz + wqy)
        r10 = 2.0 * (xy + wqz)
        r11 = 1.0 - 2.0 * (xx + zz)
        r12 = 2.0 * (yz - wqx)
        r20 = 2.0 * (xz - wqy)
        r21 = 2.0 * (yz + wqx)
        r22 = 1.0 - 2.0 * (xx + yy)

        vrx = vx - wx_wind
        vry = vy - wy_wind
        vrz = vz - wz_wind

        vbx = r00 * vrx + r10 * vry + r20 * vrz
        vby = r01 * vrx + r11 * vry + r21 * vrz
        vbz = r02 * vrx + r12 * vry + r22 * vrz

        dl0, dl1, dl2 = float(pr.drag_lin[0]), float(pr.drag_lin[1]), float(pr.drag_lin[2])
        dq0, dq1, dq2 = float(pr.drag_quad[0]), float(pr.drag_quad[1]), float(pr.drag_quad[2])
        fbx = -dl0 * vbx - dq0 * abs(vbx) * vbx
        fby = -dl1 * vby - dq1 * abs(vby) * vby
        fbz = -dl2 * vbz - dq2 * abs(vbz) * vbz

        fwx = r00 * fbx + r01 * fby + r02 * fbz
        fwy = r10 * fbx + r11 * fby + r12 * fbz
        fwz = r20 * fbx + r21 * fby + r22 * fbz

        t_tot = f0 + f1 + f2 + f3
        inv_m = 1.0 / pr.mass
        out[0] = vx
        out[1] = vy
        out[2] = vz
        out[3] = (r02 * t_tot + fwx) * inv_m
        out[4] = (r12 * t_tot + fwy) * inv_m
        out[5] = -pr.g + (r22 * t_tot + fwz) * inv_m

        out[6] = 0.5 * (-qx * ox - qy * oy - qz * oz)
        out[7] = 0.5 * (qw * ox + qy * oz - qz * oy)
        out[8] = 0.5 * (qw * oy - qx * oz + qz * ox)
        out[9] = 0.5 * (qw * oz + qx * oy - qy * ox)

        d = float(pr.mixer[1, 1])
        c = float(pr.k_yaw)
        tm_x = d * (-f0 + f1 + f2 - f3)
        tm_y = d * (-f0 - f1 + f2 + f3)
        tm_z = c * (-f0 + f1 - f2 + f3)

        gt0, gt1, gt2 = float(pr.gust_torque_coeff[0]), float(pr.gust_torque_coeff[1]), float(pr.gust_torque_coeff[2])
        prod_xy = vbx * vby
        if prod_xy > 25.0:
            prod_xy = 25.0
        elif prod_xy < -25.0:
            prod_xy = -25.0
        tw_x = gt0 * vby
        tw_y = -gt1 * vbx
        tw_z = gt2 * prod_xy

        jx, jy, jz = float(pr.inertia[0]), float(pr.inertia[1]), float(pr.inertia[2])
        jox, joy, joz = jx * ox, jy * oy, jz * oz
        gx = oy * joz - oz * joy
        gy = oz * jox - ox * joz
        gz = ox * joy - oy * jox

        out[10] = (tm_x + tw_x - gx) * float(pr.inv_inertia[0])
        out[11] = (tm_y + tw_y - gy) * float(pr.inv_inertia[1])
        out[12] = (tm_z + tw_z - gz) * float(pr.inv_inertia[2])

        inv_tau = 1.0 / pr.tau_motor
        tmax = pr.t_max
        out[13] = (e0 * tmax * u0 - f0) * inv_tau
        out[14] = (e1 * tmax * u1 - f1) * inv_tau
        out[15] = (e2 * tmax * u2 - f2) * inv_tau
        out[16] = (e3 * tmax * u3 - f3) * inv_tau

    def step(self, u_cmd: np.ndarray) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        """Advance one control tick via ``substeps`` exact 200Hz RK4 physics integrations."""
        pr = self.params
        u0 = min(max(float(u_cmd[0]), 0.0), 1.0)
        u1 = min(max(float(u_cmd[1]), 0.0), 1.0)
        u2 = min(max(float(u_cmd[2]), 0.0), 1.0)
        u3 = min(max(float(u_cmd[3]), 0.0), 1.0)
        h = pr.dt_phys
        h_half = 0.5 * h
        h_sixth = h / 6.0
        f_lim = pr.t_max * 1.2

        s = self.state.copy()
        s_tmp = np.empty(17, dtype=np.float64)
        k1 = np.empty(17, dtype=np.float64)
        k2 = np.empty(17, dtype=np.float64)
        k3 = np.empty(17, dtype=np.float64)
        k4 = np.empty(17, dtype=np.float64)

        for _ in range(pr.substeps):
            t0 = self.t
            tm = self.t + h_half
            t1 = self.t + h

            w0x, w0y, w0z = self.dist.wind_xyz_at(t0)
            wmx, wmy, wmz = self.dist.wind_xyz_at(tm)
            w1x, w1y, w1z = self.dist.wind_xyz_at(t1)
            e00, e01, e02, e03 = self.dist.motor_eff_tuple_at(t0)
            em0, em1, em2, em3 = self.dist.motor_eff_tuple_at(tm)
            e10, e11, e12, e13 = self.dist.motor_eff_tuple_at(t1)

            self._state_deriv_fast(s, u0, u1, u2, u3, w0x, w0y, w0z, e00, e01, e02, e03, k1)
            np.multiply(k1, h_half, out=s_tmp)
            np.add(s, s_tmp, out=s_tmp)
            self._state_deriv_fast(s_tmp, u0, u1, u2, u3, wmx, wmy, wmz, em0, em1, em2, em3, k2)
            np.multiply(k2, h_half, out=s_tmp)
            np.add(s, s_tmp, out=s_tmp)
            self._state_deriv_fast(s_tmp, u0, u1, u2, u3, wmx, wmy, wmz, em0, em1, em2, em3, k3)
            np.multiply(k3, h, out=s_tmp)
            np.add(s, s_tmp, out=s_tmp)
            self._state_deriv_fast(s_tmp, u0, u1, u2, u3, w1x, w1y, w1z, e10, e11, e12, e13, k4)

            s = s + h_sixth * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            s[6:10] = quat_normalize(s[6:10])
            s[13:17] = np.clip(s[13:17], 0.0, f_lim)
            self.t = t1

        self.state = s
        self.u_prev = np.array([u0, u1, u2, u3], dtype=np.float64)

        # Compute true specific force (accelerometer reading) at end of control step
        R_end = quat_to_rotmat(s[6:10])
        v_wind_end = self.dist.wind_at(self.t)
        _, f_aero_b, _ = self.aero_forces_and_torques(s[3:6], R_end, v_wind_end)
        t_tot = float(np.sum(s[13:17]))
        self.last_acc_imu_true_b = (np.array([0.0, 0.0, t_tot]) + f_aero_b) / pr.mass

        # Check crash / flip envelope
        ref_end = self.traj.sample(self.t)
        pos_err = float(np.linalg.norm(ref_end["p"] - s[0:3]))
        omega_norm = float(np.linalg.norm(s[10:13]))
        if not np.all(np.isfinite(s)):
            self.crashed = True
            self.crash_reason = "nan_divergence"
        elif s[2] < self.CRASH_ALT_MIN:
            self.crashed = True
            self.crash_reason = "ground_collision"
        elif R_end[2, 2] < self.CRASH_TILT_COS_MIN:
            self.crashed = True
            self.crash_reason = "attitude_flip"
        elif pos_err > self.CRASH_POS_ERR_MAX:
            self.crashed = True
            self.crash_reason = "corridor_exit"
        elif omega_norm > self.CRASH_OMEGA_MAX:
            self.crashed = True
            self.crash_reason = "angular_spinout"

        if self.crashed and self.crash_time < 0.0:
            self.crash_time = self.t

        obs = self.get_observation()
        info = self.get_true_info()
        info["crashed"] = self.crashed
        info["crash_reason"] = self.crash_reason
        return obs, self.crashed, info
