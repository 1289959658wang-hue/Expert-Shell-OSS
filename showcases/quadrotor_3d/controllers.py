"""Quadrotor Flight Controllers: Classical Cascaded PID, Privileged Oracle Teacher, and ONNX Runner.

- ``ClassicalCascadedPID``: Strong nominal SE(3) geometric cascaded PID tuned for calm flight.
  Has ZERO knowledge of wind gusts or motor efficiency drops.
- ``PrivilegedAdaptiveOracle``: Disturbance- & motor-fault-aware geometric SE(3) teacher used
  STRICTLY to generate optimal recovery training targets + DAgger supervision.
- ``OnnxFlightController``: Zero-PyTorch CPU ONNX wrapper around ``expertshell.runtime.DecisionRunner``
  for all 4 neural ``.graph.json`` controllers (stateless ResMLP, streaming CausalTCN, stateful GRU,
  and v3 Hierarchical Looped Attention).
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from expertshell.runtime import DecisionRunner
from .sim import QuadrotorParams


def _vee(S: np.ndarray) -> np.ndarray:
    """Inverse skew-symmetric operator (vee map) for 3x3 matrix."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]], dtype=np.float64)


def _des_rotmat_from_force(f_des: np.ndarray, yaw_ref: float, max_tilt_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute desired SO(3) orientation aligning body +Z with tilt-clamped ``f_des`` and desired yaw."""
    fz = max(1.5, float(f_des[2]))
    f_horiz = np.array([f_des[0], f_des[1]], dtype=np.float64)
    h_norm = float(np.linalg.norm(f_horiz))
    max_h = fz * math.tan(max_tilt_rad)
    if h_norm > max_h and h_norm > 1e-8:
        f_horiz = f_horiz * (max_h / h_norm)
    f_clamped = np.array([f_horiz[0], f_horiz[1], fz], dtype=np.float64)

    b3_des = f_clamped / max(1e-8, float(np.linalg.norm(f_clamped)))
    b1_c = np.array([math.cos(yaw_ref), math.sin(yaw_ref), 0.0], dtype=np.float64)
    b2_des = np.cross(b3_des, b1_c)
    b2_norm = float(np.linalg.norm(b2_des))
    if b2_norm < 1e-6:
        b1_c = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        b2_des = np.cross(b3_des, b1_c)
        b2_norm = max(1e-6, float(np.linalg.norm(b2_des)))
    b2_des /= b2_norm
    b1_des = np.cross(b2_des, b3_des)
    R_des = np.column_stack([b1_des, b2_des, b3_des])
    return R_des, f_clamped


def _prioritized_rotor_allocation(
    wrench: np.ndarray,
    mixer_inv: np.ndarray,
    eff_t_max: np.ndarray,
) -> np.ndarray:
    """Allocate ``[T_total, tau_x, tau_y, tau_z]`` to normalized ``u in [0, 1]^4``.

    Preserves roll/pitch control authority by relaxing yaw torque first if actuators saturate.
    """
    f_cmd = mixer_inv @ wrench
    u = f_cmd / np.maximum(1e-4, eff_t_max)
    if float(np.min(u)) >= 0.0 and float(np.max(u)) <= 1.0:
        return u

    # Step 1: desaturate yaw torque first (keep roll/pitch + thrust intact)
    w_no_yaw = wrench.copy()
    w_no_yaw[3] *= 0.25
    u = (mixer_inv @ w_no_yaw) / np.maximum(1e-4, eff_t_max)
    if float(np.min(u)) >= 0.0 and float(np.max(u)) <= 1.0:
        return u

    # Step 2: if still saturating, uniformly shift collective thrust slightly to keep differential torque
    u_min = float(np.min(u))
    u_max = float(np.max(u))
    span = u_max - u_min
    if span <= 1.0:
        if u_max > 1.0:
            u = u - (u_max - 1.0)
        elif u_min < 0.0:
            u = u - u_min
    return np.clip(u, 0.0, 1.0)


def _tilt_prioritized_attitude_error(
    R: np.ndarray,
    b3_des: np.ndarray,
    yaw_ref: float,
) -> tuple[np.ndarray, float]:
    """PX4 / Brescianini-D'Andrea tilt-prioritized attitude error (globally free of yaw-tilt coupling).

    Returns ``(e_tilt_b [roll, pitch], e_yaw_rad)`` where positive ``e_tilt_b`` / ``e_yaw_rad``
    points in the desired restoring body-torque direction.
    """
    b3 = R[:, 2]
    # Shortest-arc rotation vector in world frame aligning b3 -> b3_des
    cross_w = np.cross(b3, b3_des)
    sin_ang = float(np.linalg.norm(cross_w))
    cos_ang = float(np.clip(np.dot(b3, b3_des), -1.0, 1.0))
    if sin_ang > 1e-7:
        ang = math.atan2(sin_ang, cos_ang)
        axis_w = cross_w * (ang / sin_ang)
    else:
        axis_w = np.zeros(3, dtype=np.float64)
    e_tilt_b = R.T @ axis_w  # body x, y components are exact roll/pitch tilt error!

    yaw_now = math.atan2(float(R[1, 0]), float(R[0, 0]))
    e_yaw = math.atan2(math.sin(yaw_ref - yaw_now), math.cos(yaw_ref - yaw_now))
    return e_tilt_b[:2], e_yaw


class ClassicalCascadedPID:
    """Well-tuned nominal Tilt-Prioritized Geometric Cascaded PID controller (tuned for calm flight).

    Has ZERO knowledge of wind gusts or motor efficiency drops.
    """

    def __init__(self, params: QuadrotorParams | None = None) -> None:
        self.params = params if params is not None else QuadrotorParams()
        self.kp_pos = np.array([4.8, 4.8, 6.5], dtype=np.float64)
        self.kv_pos = np.array([3.3, 3.3, 4.2], dtype=np.float64)
        self.ki_pos = np.array([0.75, 0.75, 1.05], dtype=np.float64)
        self.i_pos_max = np.array([2.2, 2.2, 2.5], dtype=np.float64)

        self.kr_att = np.array([105.0, 105.0, 36.0], dtype=np.float64)
        self.kw_att = np.array([18.5, 18.5, 9.0], dtype=np.float64)
        self.ki_att = np.array([6.0, 6.0, 2.5], dtype=np.float64)
        self.i_att_max = np.array([0.25, 0.25, 0.15], dtype=np.float64)
        self.max_tilt_rad = math.radians(52.0)

        self._i_pos = np.zeros(3, dtype=np.float64)
        self._i_att = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        self._i_pos.fill(0.0)
        self._i_att.fill(0.0)

    def act(self, obs: dict[str, Any]) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        pr = self.params
        po = obs["pid_obs"]
        p = po["p"]
        v = po["v"]
        R = po["R"]
        omega = po["omega"]
        ref = po["ref"]

        e_p = ref["p"] - p
        e_v = ref["v"] - v
        self._i_pos = np.clip(self._i_pos + e_p * pr.dt_ctrl, -self.i_pos_max, self.i_pos_max)

        a_des = ref["a"] + self.kp_pos * e_p + self.kv_pos * e_v + self.ki_pos * self._i_pos
        f_des = pr.mass * (a_des + np.array([0.0, 0.0, pr.g], dtype=np.float64))
        R_des, f_clamped = _des_rotmat_from_force(f_des, ref["yaw"], self.max_tilt_rad)
        b3_des = R_des[:, 2]

        t_des = float(np.clip(np.dot(f_clamped, R[:, 2]), 1.0, 4.0 * pr.t_max * 0.96))

        e_tilt_xy, e_yaw = _tilt_prioritized_attitude_error(R, b3_des, ref["yaw"])
        e_att = np.array([e_tilt_xy[0], e_tilt_xy[1], e_yaw], dtype=np.float64)
        omega_des = np.array([0.0, 0.0, ref["yaw_rate"]], dtype=np.float64)
        e_w = omega_des - omega
        self._i_att = np.clip(self._i_att + e_att * pr.dt_ctrl, -self.i_att_max, self.i_att_max)

        tau_des = (
            pr.inertia * (self.kr_att * e_att + self.kw_att * e_w + self.ki_att * self._i_att)
            + np.cross(omega, pr.inertia * omega)
        )
        wrench = np.array([t_des, tau_des[0], tau_des[1], tau_des[2]], dtype=np.float64)
        u = _prioritized_rotor_allocation(wrench, pr.mixer_inv, np.full(4, pr.t_max, dtype=np.float64))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return u, elapsed_ms


class PrivilegedAdaptiveOracle:
    """Privileged disturbance- & motor-fault-aware Tilt-Prioritized Geometric teacher.

    Used ONLY during training/DAgger data generation to produce optimal recovery targets.
    Neural models NEVER receive wind vectors or motor efficiency parameters!
    """

    def __init__(self, params: QuadrotorParams | None = None) -> None:
        self.params = params if params is not None else QuadrotorParams()
        self.kp_pos = np.array([9.0, 9.0, 11.0], dtype=np.float64)
        self.kv_pos = np.array([5.2, 5.2, 6.0], dtype=np.float64)
        self.kr_att = np.array([125.0, 125.0, 45.0], dtype=np.float64)
        self.kw_att = np.array([21.0, 21.0, 10.5], dtype=np.float64)
        self.max_tilt_rad = math.radians(60.0)

    def reset(self) -> None:
        pass

    def compute_target(self, true_info: dict[str, Any]) -> np.ndarray:
        """Compute exact optimal 4-rotor command ``u in [0, 1]^4`` given true rigid-body + disturbance state."""
        pr = self.params
        p = true_info["p"]
        v = true_info["v"]
        R = true_info["R"]
        omega = true_info["omega"]
        ref = true_info["ref"]
        f_aero_w = true_info["f_aero_w"]
        tau_wind_b = true_info["tau_wind_b"]
        motor_eff = true_info["motor_eff"]

        e_p = ref["p"] - p
        e_v = ref["v"] - v
        a_des = ref["a"] + self.kp_pos * e_p + self.kv_pos * e_v - (f_aero_w / pr.mass)
        f_des = pr.mass * (a_des + np.array([0.0, 0.0, pr.g], dtype=np.float64))
        R_des, f_clamped = _des_rotmat_from_force(f_des, ref["yaw"], self.max_tilt_rad)
        b3_des = R_des[:, 2]

        eff_t_max = motor_eff * pr.t_max
        t_des = float(np.clip(np.dot(f_clamped, R[:, 2]), 1.0, float(np.sum(eff_t_max)) * 0.96))

        e_tilt_xy, e_yaw = _tilt_prioritized_attitude_error(R, b3_des, ref["yaw"])
        e_att = np.array([e_tilt_xy[0], e_tilt_xy[1], e_yaw], dtype=np.float64)
        omega_des = np.array([0.0, 0.0, ref["yaw_rate"]], dtype=np.float64)
        e_w = omega_des - omega

        tau_des = (
            pr.inertia * (self.kr_att * e_att + self.kw_att * e_w)
            + np.cross(omega, pr.inertia * omega)
            - tau_wind_b
        )
        wrench = np.array([t_des, tau_des[0], tau_des[1], tau_des[2]], dtype=np.float64)
        return _prioritized_rotor_allocation(wrench, pr.mixer_inv, eff_t_max)


class OnnxFlightController:
    """Zero-PyTorch CPU ONNX flight controller backed by ``expertshell.runtime.DecisionRunner``."""

    def __init__(self, artifact_dir: str | Path, *, cpu_threads: int = 1) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.runner = DecisionRunner(self.artifact_dir, cpu_threads=cpu_threads)
        self.block_names = [b.name for b in self.runner.spec.resolved_blocks]
        self.head_name = self.runner.spec.head_names[0]
        self.uses_history_block = "history_window" in self.block_names
        self.uses_prev_motors_block = "prev_motors" in self.block_names

    def reset(self) -> None:
        self.runner.reset()

    def act(self, obs: dict[str, Any]) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        if self.uses_history_block and self.uses_prev_motors_block:
            inp = {
                "kinematics_error": obs["kinematics_error"],
                "attitude_imu": obs["attitude_imu_15"],
                "prev_motors": obs["prev_motors"],
                "history_window": obs["history_window"],
            }
        elif self.uses_history_block:
            inp = {
                "kinematics_error": obs["kinematics_error"],
                "attitude_imu": obs["attitude_imu"],
                "history_window": obs["history_window"],
            }
        else:
            inp = {
                "kinematics_error": obs["kinematics_error"],
                "attitude_imu": obs["attitude_imu"],
            }
        out = self.runner.step(inp)
        u = np.clip(np.asarray(out[self.head_name], dtype=np.float64).reshape(4), 0.0, 1.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return u, elapsed_ms
