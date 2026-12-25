"""Zero-PyTorch Local UDP Fluid Server for Godot 4.7.2 Interactive Demo (`127.0.0.1:7871`).

Strictly imports ONLY Python stdlib, NumPy, `DecisionRunner` (ONNX Runtime), and `solver.py`
(ZERO PyTorch dependency!).

Supports real-time interactive mouse smoke/water injection, draggable circular solid obstacle,
live regime switching (Smoke/Cloud vs Water Surface Waves using ONE unified Sparse MoE ONNX!),
and live comparison modes (ONNX Neural Fluid / Reference PDE Solver / Side-by-Side Split).

Protocol (little-endian):
  Request (36 bytes):  <4sBBBB7f  ("FLUD", mode, regime, flags, pad, mx, my, mvx, mvy, ox, oy, obs_r)
  Response (24 + H*W*4 bytes):
    Header (24 bytes): <4sBBBBIIff ("FDAT", mode, regime, W, H, solver_us, onnx_us, ox, oy)
    Payload (W*H*4 bytes): RGBA8 where R=ONNX ch0, G=Solver ch0, B=speed/vorticity, A=obstacle mask
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import socket
import struct
import sys
import time
from typing import Any

import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from showcases.game_fluid.solver import (
    GRID_H as V1_GRID_H,
    GRID_W as V1_GRID_W,
    ScenarioConfig,
    ShallowWater2D,
    StableFluids2D,
    apply_residual_delta,
    make_circle_obstacle,
    pack_model_input,
    splat_gaussian_emitter,
    splat_mexican_hat_water,
)
from showcases.game_fluid.stencil_ops import (
    GRID_H as V2_GRID_H,
    GRID_W as V2_GRID_W,
    TOTAL_TILE_IN_DIM,
    Scenario32Config,
    apply_tile_deltas,
    create_solver_32,
    extract_tile_features,
)


class ZeroTorchOnnxRunner:
    """Strictly zero-PyTorch ONNX Runtime runner (supports both V2 32x32 batched tiles & V1 20x20)."""

    def __init__(self, artifact_dir: Path, cpu_threads: int = 4) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.spec = json.loads((self.artifact_dir / "spec.json").read_text(encoding="utf-8"))
        self.input_dim = int(self.spec.get("input_dim", 0))
        self.is_v2_tile = (self.input_dim == TOTAL_TILE_IN_DIM)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(cpu_threads)
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(
            str(self.artifact_dir / "model.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._in_name = self._sess.get_inputs()[0].name
        self._out_name = self._sess.get_outputs()[0].name

    def step(self, x_vec: np.ndarray) -> dict[str, np.ndarray]:
        arr = np.asarray(x_vec, dtype=np.float32).reshape(1, -1)
        out = self._sess.run([self._out_name], {self._in_name: arr})[0][0]
        return {"delta_field": np.asarray(out, dtype=np.float32)}

    def predict_tiles(self, x_tiles: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_tiles, dtype=np.float32)
        return np.asarray(self._sess.run([self._out_name], {self._in_name: arr})[0], dtype=np.float32)

REQ_FMT = "<4sBBBB7f"
REQ_SIZE = struct.calcsize(REQ_FMT)
RESP_HDR_FMT = "<4sBBBBIIff"


def resolve_default_artifact() -> Path:
    report_path = REPO_ROOT / "showcases" / "game_fluid" / "report.json"
    if report_path.is_file():
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            rel = rep.get("best_model", {}).get("artifact_dir")
            if rel:
                cand = REPO_ROOT / rel
                if (cand / "model.onnx").is_file():
                    return cand
        except Exception:
            pass
    for fallback in ("fluid_v3_stencil_moe", "fluid_v3_moe_looped", "fluid_v3_bidir_cnn"):
        cand = REPO_ROOT / "artifacts" / "showcases" / "game_fluid" / fallback
        if (cand / "model.onnx").is_file():
            return cand
    raise FileNotFoundError(
        "No trained ONNX fluid artifact found under artifacts/showcases/game_fluid/. "
        "Run showcases/game_fluid/run_v2_showcase.py first."
    )


class LiveFluidBridgeState:
    """Manages synchronized ONNX Neural Surrogate and Reference PDE Solver buffers (auto V2 32x32 or V1 20x20)."""

    def __init__(self, artifact_dir: Path, cpu_threads: int = 4) -> None:
        self.artifact_dir = artifact_dir
        self.runner = ZeroTorchOnnxRunner(artifact_dir, cpu_threads=cpu_threads)
        self.is_v2 = self.runner.is_v2_tile
        self.grid_h = V2_GRID_H if self.is_v2 else V1_GRID_H
        self.grid_w = V2_GRID_W if self.is_v2 else V1_GRID_W
        if self.is_v2:
            self.smoke_solver = create_solver_32(Scenario32Config("live_s", "smoke", "plume", 0))
            self.water_solver = create_solver_32(Scenario32Config("live_w", "water", "water_raindrops", 0, buoyancy=0.23, vorticity_eps=0.18, viscosity=0.045, diffusion=0.00032, dissipation=1.0))
        else:
            self.smoke_solver = StableFluids2D(
                self.grid_h, self.grid_w, buoyancy=0.45, vorticity_eps=1.65, pressure_iters=30, diffuse_iters=12
            )
            self.water_solver = ShallowWater2D(
                self.grid_h, self.grid_w, gravity=0.25, drag=0.20, height_damp=0.055, surface_tension=0.00045
            )
        self.regime = 0  # 0=smoke, 1=water
        self.step_count = 0
        self.last_solver_us: int = 2400
        self.last_onnx_us: int = 950
        self.reset()
        self._calibrate_initial_timings()

    def reset(self) -> None:
        self.ox_c0 = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.ox_c1 = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.ox_c2 = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)

        self.sv_c0 = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.sv_c1 = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.sv_c2 = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.step_count = 0

    def _make_cfg(self, regime: int, has_obs: bool, ox: float, oy: float, obs_r: float) -> Any:
        cls = Scenario32Config if self.is_v2 else ScenarioConfig
        if regime == 1:
            return cls(
                name="live_water",
                regime="water",
                kind="water_moving_linear",
                seed=0,
                buoyancy=0.23,
                vorticity_eps=0.18,
                viscosity=0.045,
                diffusion=0.00032,
                dissipation=1.0,
                has_obstacle=has_obs,
                obs_cx=ox,
                obs_cy=oy,
                obs_r=obs_r,
            )
        return cls(
            name="live_smoke",
            regime="smoke",
            kind="plume",
            seed=0,
            buoyancy=0.45,
            vorticity_eps=1.70,
            viscosity=0.0008,
            diffusion=0.00035,
            dissipation=0.976,
            has_obstacle=has_obs,
            obs_cx=ox,
            obs_cy=oy,
            obs_r=obs_r,
        )

    def _calibrate_initial_timings(self) -> None:
        obs = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        z = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        cfg = self._make_cfg(0, False, 0.5, 0.5, 0.12)
        info = {"cx": 0.5, "cy": 0.5, "fx": 0.0, "fy": 0.0, "amp_0": 0.0}
        for _ in range(4):
            if self.is_v2:
                self.runner.predict_tiles(extract_tile_features(z, z, z, obs, z, z, z, cfg))
            else:
                self.runner.step(pack_model_input(z, z, z, obs, z, z, z, cfg, info))
            self.smoke_solver.step(z, z, z, obs, z, z, z)
        t0 = time.perf_counter()
        self.smoke_solver.step(z, z, z, obs, z, z, z)
        self.last_solver_us = max(1, int(round((time.perf_counter() - t0) * 1e6)))
        t0 = time.perf_counter()
        if self.is_v2:
            self.runner.predict_tiles(extract_tile_features(z, z, z, obs, z, z, z, cfg))
        else:
            self.runner.step(pack_model_input(z, z, z, obs, z, z, z, cfg, info))
        self.last_onnx_us = max(1, int(round((time.perf_counter() - t0) * 1e6)))

    def _build_forcing(
        self,
        regime: int,
        mouse_active: bool,
        auto_emitter: bool,
        mx: float,
        my: float,
        mvx: float,
        mvy: float,
        obstacle: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        src0 = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        src1 = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        src2 = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        cx_i, cy_i, fx_i, fy_i, amp_i = 0.5, 0.5, 0.0, 0.0, 0.0

        if mouse_active:
            cx = float(np.clip(mx, 0.08, 0.92))
            cy = float(np.clip(my, 0.08, 0.92))
            if regime == 1:
                fx = float(np.clip(mvx * 2.2, -3.5, 3.5))
                fy = float(np.clip(mvy * 2.2, -3.5, 3.5))
                amp = 3.8
                s0, s1, s2 = splat_mexican_hat_water(cx, cy, 0.064, amp, fx, fy, obstacle, self.grid_h, self.grid_w)
            else:
                fx = float(np.clip(mvx * 8.0, -9.5, 9.5))
                fy = float(np.clip(mvy * 8.0 - 2.2, -9.5, 9.5))
                amp = 2.8
                s0, s1, s2 = splat_gaussian_emitter(cx, cy, 0.058, amp, fx, fy, obstacle, self.grid_h, self.grid_w)
            src0 += s0; src1 += s1; src2 += s2
            cx_i, cy_i, fx_i, fy_i, amp_i = cx, cy, fx, fy, amp
        elif auto_emitter:
            t = float(self.step_count)
            if regime == 1:
                ph = self.step_count % 12
                if ph < 2:
                    cx = 0.32 if ((self.step_count // 12) % 2 == 0) else 0.68
                    cy = 0.38 if ((self.step_count // 12) % 2 == 0) else 0.62
                    amp = 7.4 if ph == 0 else 3.2
                    s0, s1, s2 = splat_mexican_hat_water(cx, cy, 0.068, amp, 0.0, 0.0, obstacle, self.grid_h, self.grid_w)
                    src0 += s0; src1 += s1; src2 += s2
                    cx_i, cy_i, amp_i = cx, cy, amp
            else:
                cy = 0.50 + 0.06 * math.sin(0.18 * t)
                s0, s1, s2 = splat_gaussian_emitter(0.14, cy, 0.060, 3.0, 8.6, 0.0, obstacle, self.grid_h, self.grid_w)
                src0 += s0; src1 += s1; src2 += s2
                cx_i, cy_i, fx_i, fy_i, amp_i = 0.14, cy, 8.6, 0.0, 3.0

        return src0, src1, src2, {"cx": cx_i, "cy": cy_i, "fx": fx_i, "fy": fy_i, "amp_0": amp_i}

    def step_packet(self, payload: bytes) -> bytes:
        magic, mode, regime, flags, _pad, mx, my, mvx, mvy, ox, oy, obs_r = struct.unpack(REQ_FMT, payload)
        if magic != b"FLUD":
            raise ValueError(f"Bad packet magic: {magic!r}")

        reset_req = bool(flags & 1)
        mouse_active = bool(flags & 2)
        has_obs = bool(flags & 4)
        auto_emitter = bool(flags & 8)

        if reset_req or (regime != self.regime):
            self.regime = int(regime)
            self.reset()

        obs = make_circle_obstacle(ox, oy, obs_r, self.grid_h, self.grid_w) if has_obs else np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        src0, src1, src2, info = self._build_forcing(
            self.regime, mouse_active, auto_emitter, mx, my, mvx, mvy, obs
        )
        cfg = self._make_cfg(self.regime, has_obs, ox, oy, obs_r)
        reg_str = "water" if self.regime == 1 else "smoke"
        solver = self.water_solver if self.regime == 1 else self.smoke_solver

        # Mode 0 = ONNX only, Mode 1 = Solver only, Mode 2 = Split (BOTH in lockstep!)
        if mode in (0, 2):
            t0 = time.perf_counter()
            if self.is_v2:
                x_tiles = extract_tile_features(self.ox_c0, self.ox_c1, self.ox_c2, obs, src0, src1, src2, cfg)
                deltas = self.runner.predict_tiles(x_tiles)
                self.ox_c0, self.ox_c1, self.ox_c2 = apply_tile_deltas(
                    self.ox_c0, self.ox_c1, self.ox_c2, deltas, obs, regime=reg_str
                )
            else:
                x_vec = pack_model_input(self.ox_c0, self.ox_c1, self.ox_c2, obs, src0, src1, src2, cfg, info)
                delta = self.runner.step(x_vec)["delta_field"]
                self.ox_c0, self.ox_c1, self.ox_c2 = apply_residual_delta(
                    self.ox_c0, self.ox_c1, self.ox_c2, delta, obs, regime=reg_str
                )
            self.last_onnx_us = max(1, int(round((time.perf_counter() - t0) * 1e6)))

        if mode in (1, 2):
            t0 = time.perf_counter()
            self.sv_c0, self.sv_c1, self.sv_c2 = solver.step(
                self.sv_c0, self.sv_c1, self.sv_c2, obs, src0, src1, src2
            )
            self.last_solver_us = max(1, int(round((time.perf_counter() - t0) * 1e6)))

        self.step_count += 1

        if self.regime == 1:
            r_u8 = np.clip(np.round((self.ox_c0 + 0.9) * (255.0 / 1.8)), 0, 255).astype(np.uint8)
            g_u8 = np.clip(np.round((self.sv_c0 + 0.9) * (255.0 / 1.8)), 0, 255).astype(np.uint8)
        else:
            r_u8 = np.clip(np.round(self.ox_c0 * (255.0 / 1.5)), 0, 255).astype(np.uint8)
            g_u8 = np.clip(np.round(self.sv_c0 * (255.0 / 1.5)), 0, 255).astype(np.uint8)

        spd = np.hypot(self.sv_c1, self.sv_c2) if mode == 1 else np.hypot(self.ox_c1, self.ox_c2)
        b_u8 = np.clip(np.round(spd * (255.0 / 2.0)), 0, 255).astype(np.uint8)
        a_u8 = (obs > 0.5).astype(np.uint8) * 255

        rgba = np.stack([r_u8, g_u8, b_u8, a_u8], axis=-1).tobytes()
        hdr = struct.pack(
            RESP_HDR_FMT,
            b"FDAT",
            int(mode),
            int(self.regime),
            self.grid_w,
            self.grid_h,
            int(self.last_solver_us),
            int(self.last_onnx_us),
            float(ox if has_obs else -1.0),
            float(oy if has_obs else -1.0),
        )
        return hdr + rgba


def serve(host: str, port: int, artifact_dir: Path, cpu_threads: int) -> None:
    state = LiveFluidBridgeState(artifact_dir, cpu_threads=cpu_threads)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, port))
    sock.settimeout(0.5)
    print(
        f"[godot_bridge] Zero-PyTorch ONNX Fluid Server listening on udp://{host}:{port}\n"
        f"               Artifact : {artifact_dir}\n"
        f"               Baseline : solver={state.last_solver_us}us | onnx={state.last_onnx_us}us",
        flush=True,
    )
    try:
        while True:
            try:
                data, addr = sock.recvfrom(2048)
            except socket.timeout:
                continue
            if len(data) < REQ_SIZE:
                continue
            try:
                resp = state.step_packet(data[:REQ_SIZE])
                sock.sendto(resp, addr)
            except Exception as exc:
                print(f"[godot_bridge] packet error: {exc}", flush=True)
    except KeyboardInterrupt:
        print("[godot_bridge] Shutting down cleanly.", flush=True)
    finally:
        sock.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-PyTorch ONNX Fluid UDP Server for Godot 4.7.2")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7871)
    ap.add_argument("--artifact", type=str, default="")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    art = Path(args.artifact) if args.artifact else resolve_default_artifact()
    serve(args.host, args.port, art, args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
