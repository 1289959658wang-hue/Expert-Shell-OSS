"""Zero-PyTorch ONNX Tank Agent & Exact Left-Right Mirror Augmentation Helpers.

Wraps `expertshell.DecisionRunner` for all tournament & replay matches so inference
uses 100% pure ONNXRuntime + NumPy with exact per-frame latency telemetry.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from expertshell.runtime import DecisionRunner

from .arena import (
    BULLETS_DIM,
    EGO_DIM,
    ENEMIES_DIM,
    GRID_C,
    GRID_DIM,
    GRID_H,
    GRID_W,
    TankArena,
)


def mirror_obs_blocks(
    ego: np.ndarray,
    enemies: np.ndarray,
    bullets: np.ndarray,
    grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Exact 2D physics left-right reflection across canonical +X axis (supports [D] or [N, D] or [N, T, D])."""
    ego_m = np.array(ego, copy=True)
    en_m = np.array(enemies, copy=True)
    bul_m = np.array(bullets, copy=True)

    # Flip lateral coordinates in ego_state
    for idx in (3, 5, 10, 23):
        ego_m[..., idx] = -ego_m[..., idx]
    # Swap symmetric raycast pairs: (45,315)=(15,21), (90,270)=(16,20), (135,225)=(17,19)
    for a, b in ((15, 21), (16, 20), (17, 19)):
        tmp = ego_m[..., a].copy()
        ego_m[..., a] = ego_m[..., b]
        ego_m[..., b] = tmp

    # Flip lateral coordinates in enemies
    for idx in (2, 6, 9, 13, 17):
        en_m[..., idx] = -en_m[..., idx]

    # Flip lateral coordinates, signed perp miss d_perp, & local lateral miss in bullets (4 slots x 8 dims)
    for k in range(4):
        off = k * 8
        bul_m[..., off + 1] = -bul_m[..., off + 1]
        bul_m[..., off + 3] = -bul_m[..., off + 3]
        bul_m[..., off + 5] = -bul_m[..., off + 5]
        bul_m[..., off + 7] = -bul_m[..., off + 7]

    grid_m: np.ndarray | None = None
    if grid is not None:
        lead = grid.shape[:-1]
        g_view = grid.reshape(*lead, GRID_C, GRID_H, GRID_W)
        grid_m = np.ascontiguousarray(g_view[..., :, ::-1, :]).reshape(*lead, GRID_DIM)

    return ego_m, en_m, bul_m, grid_m


def mirror_targets(
    move: np.ndarray,
    aim: np.ndarray,
    fire: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact reflection of canonical-frame action targets."""
    mv = np.array(move, copy=True)
    am = np.array(aim, copy=True)
    fr = np.array(fire, copy=True)
    mv[..., 1] = -mv[..., 1]
    am[..., 1] = -am[..., 1]
    return mv, am, fr


def assemble_flat_from_blocks(
    obs_blocks: dict[str, np.ndarray],
    block_names: list[str],
) -> np.ndarray:
    """Concatenate named observation blocks in exact ModelSpec order."""
    return np.concatenate([obs_blocks[name] for name in block_names], axis=-1).astype(np.float32)


class OnnxTankAgent:
    """Zero-PyTorch CPU ONNX Tank Controller powered by `expertshell.DecisionRunner`."""

    kind = "neural"

    def __init__(
        self,
        name: str,
        artifact_dir: str | Path,
        *,
        cpu_threads: int = 1,
        fire_threshold: float | None = None,
        seed: int = 0,
    ) -> None:
        self.name = str(name)
        self.artifact_dir = Path(artifact_dir)
        self.runner = DecisionRunner(self.artifact_dir, cpu_threads=cpu_threads)
        self.block_names = [b.name for b in self.runner.spec.resolved_blocks]
        self.needs_grid = "tactical_grid" in self.block_names
        self.fire_threshold = fire_threshold
        self.rng = np.random.default_rng(int(seed))
        self.latencies_ms: list[float] = []
        self.last_decoded: dict[str, Any] = {}
        self.last_raw: dict[str, np.ndarray] = {}

    def reset(self, seed: int = 0) -> None:
        self.runner.reset()
        self.rng = np.random.default_rng(int(seed))

    def act(self, tank_id: int, arena: TankArena) -> dict[str, Any]:
        obs = arena.extract_obs(tank_id, include_grid=self.needs_grid)
        feed = {b: obs[b] for b in self.block_names}
        res = self.runner.act(feed, rng=self.rng)
        self.latencies_ms.append(float(res["infer_ms"]))
        heads = res["heads"]
        self.last_decoded = heads
        self.last_raw = res["raw"]

        mv_vals = heads["move"]["values"]
        aim_vals = heads["aim"]["values"]
        fire_prob = float(heads["fire"]["prob"])
        thr = float(self.fire_threshold) if self.fire_threshold is not None else float(heads["fire"]["threshold"])
        fire = fire_prob >= thr
        return arena.local_action_to_world(
            tank_id,
            (float(mv_vals[0]), float(mv_vals[1])),
            (float(aim_vals[0]), float(aim_vals[1])),
            fire,
        )

    def inspect_mdn_components(self, obs: dict[str, np.ndarray]) -> dict[str, Any] | None:
        """Inspect raw MDN mixture weights & means (pi, mu, sigma) for the bimodal dodge micro-test."""
        pm = ((self.runner.spec.metadata or {}).get("v3_topology") or {}).get("probabilistic_heads") or {}
        m_meta = pm.get("move") or {}
        dist = str(m_meta.get("distribution", "point"))
        if not dist.startswith("mdn_"):
            return None
        feed = {b: obs[b] for b in self.block_names}
        res = self.runner.act(feed, rng=self.rng)
        raw = np.asarray(res["raw"]["move"], dtype=np.float64)
        if raw.ndim == 1:
            raw = raw[None, :]
        m = int(m_meta.get("mdn_components", 4))
        pi = raw[:, 0:m]
        mu = raw[:, m : 2 * m]
        sigma = raw[:, 2 * m : 3 * m]
        return {
            "move_decoded": res["heads"]["move"],
            "lat_pi": [round(float(v), 4) for v in pi[1].tolist()],
            "lat_mu": [round(float(v), 4) for v in mu[1].tolist()],
            "lat_sigma": [round(float(v), 4) for v in sigma[1].tolist()],
        }

    def latency_summary(self) -> dict[str, float]:
        if not self.latencies_ms:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "samples": 0}
        arr = np.asarray(self.latencies_ms, dtype=np.float64)
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "mean_ms": round(float(np.mean(arr)), 4),
            "samples": int(len(arr)),
        }
