"""60Hz 2D Top-Down Tank Battle Arena Simulator with Ricochet Physics & Storm Ring.

100% self-contained physics engine designed for `expert-shell` neural policies and
LLM-style rule script bots ("电子斗蛐蛐").

Key mechanics:
  - 800x600 continuous arena with 4 symmetrical tactical cover wall layouts
  - Ricocheting bullets bouncing cleanly off arena boundaries & cover walls up to 2 times
  - Shrinking poison storm ring starting at t = 15s
  - Continuous tank velocity (vx, vy), continuous turret aim (cos, sin), binary fire trigger
  - Canonical ego-to-target observation blocks (`ego_state`, `enemies`, `bullets`, `tactical_grid`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

import numpy as np

# ---------------------------------------------------------------------------
# Arena & Physics Constants
# ---------------------------------------------------------------------------
ARENA_W: float = 800.0
ARENA_H: float = 600.0
CENTER_X: float = ARENA_W * 0.5
CENTER_Y: float = ARENA_H * 0.5

HZ: int = 60
DT: float = 1.0 / float(HZ)
MAX_TICKS: int = 45 * HZ  # 45 seconds max per match

TANK_RADIUS: float = 16.0
TANK_SPEED: float = 185.0
TANK_VEL_BLEND: float = 0.36  # Smooth 60Hz responsiveness (~45ms time constant)
TURRET_SLEW_RATE: float = 14.5  # rad/s (~13.8 deg/tick)
MAX_HP: int = 5

FIRE_COOLDOWN: float = 0.55  # seconds
MAX_ACTIVE_BULLETS: int = 3
BULLET_RADIUS: float = 4.5
BULLET_SPEED: float = 360.0
BULLET_MAX_BOUNCES: int = 2
BULLET_MAX_AGE: float = 3.6
BULLET_MUZZLE_OFFSET: float = TANK_RADIUS + BULLET_RADIUS + 2.0

STORM_START_TIME: float = 15.0
STORM_END_TIME: float = 40.0
STORM_RADIUS_INIT: float = 510.0
STORM_RADIUS_MIN: float = 85.0
STORM_TICK_INTERVAL: float = 1.25  # 1 HP damage per 1.25s outside ring

DODGE_NEAR_MISS_RADIUS: float = 46.0  # Passes within 46px without hitting = dodged

# Observation block dimensions (must match all 4 .graph.json files!)
EGO_DIM: int = 24
ENEMIES_DIM: int = 20
BULLETS_DIM: int = 32  # top-4 threats x 8 features
GRID_C: int = 4
GRID_H: int = 8
GRID_W: int = 8
GRID_DIM: int = GRID_C * GRID_H * GRID_W  # 256
GRID_WORLD_SPAN: float = 420.0  # covers [-210, +210] px around ego tank

# Precomputed grid cell centers in local frame for ultra-fast vectorized rasterization
_CELL_OFFSETS = (np.arange(GRID_H, dtype=np.float32) + 0.5) / float(GRID_H) - 0.5  # [-0.5, 0.5]
_GRID_LX, _GRID_LY = np.meshgrid(
    _CELL_OFFSETS * GRID_WORLD_SPAN,
    _CELL_OFFSETS * GRID_WORLD_SPAN,
    indexing="xy",
)  # shape (8, 8): col -> +X (toward enemy), row -> +Y (left perp)

_RAY_ANGLES = np.array([i * (math.pi / 4.0) for i in range(8)], dtype=np.float64)
_RAY_COS = np.cos(_RAY_ANGLES)
_RAY_SIN = np.sin(_RAY_ANGLES)


@dataclass
class Wall:
    x0: float
    y0: float
    x1: float
    y1: float

    def to_list(self) -> list[float]:
        return [round(self.x0, 1), round(self.y0, 1), round(self.x1, 1), round(self.y1, 1)]


@dataclass
class Tank:
    tank_id: int
    name: str
    team: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    aim_angle: float = 0.0
    hp: int = MAX_HP
    cooldown: float = 0.0
    storm_timer: float = 0.0
    alive: bool = True
    # Match telemetry
    damage_dealt: int = 0
    hits_taken: int = 0
    ricochet_hits_dealt: int = 0
    shots_fired: int = 0
    bullets_dodged: int = 0
    kills: int = 0
    survival_ticks: int = 0
    storm_damage_taken: int = 0


@dataclass
class Bullet:
    bullet_id: int
    owner_id: int
    x: float
    y: float
    vx: float
    vy: float
    bounces: int = 0
    age: float = 0.0
    alive: bool = True
    trail: list[tuple[float, float]] = field(default_factory=list)
    closest_dist: dict[int, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Symmetrical Map Layouts (180-degree symmetric for 100% fair spawns)
# ---------------------------------------------------------------------------
def build_map_walls(layout_id: int, rng: np.random.Generator | None = None) -> list[Wall]:
    """Generate 180-degree symmetric tactical interior cover walls."""
    jitter_x = float(rng.uniform(-16.0, 16.0)) if rng is not None else 0.0
    jitter_y = float(rng.uniform(-14.0, 14.0)) if rng is not None else 0.0
    lid = int(layout_id) % 4

    raw: list[tuple[float, float, float, float]] = []
    if lid == 0:
        # Crossroads Pillars: 4 symmetric cover pillars + 2 mid-flank reflectors
        raw = [
            (215 + jitter_x, 145 + jitter_y, 265 + jitter_x, 225 + jitter_y),
            (535 - jitter_x, 375 - jitter_y, 585 - jitter_x, 455 - jitter_y),
            (535 - jitter_x, 145 + jitter_y, 585 - jitter_x, 225 + jitter_y),
            (215 + jitter_x, 375 - jitter_y, 265 + jitter_x, 455 - jitter_y),
            (372, 265, 428, 335),
        ]
    elif lid == 1:
        # Twin Bunkers: two symmetric L-shaped bunkers + wing cover bars
        raw = [
            (240 + jitter_x, 180, 275 + jitter_x, 315),
            (240 + jitter_x, 180, 345 + jitter_x, 212),
            (525 - jitter_x, 285, 560 - jitter_x, 420),
            (455 - jitter_x, 388, 560 - jitter_x, 420),
            (365, 88, 435, 118),
            (365, 482, 435, 512),
        ]
    elif lid == 2:
        # Ricochet Corridor: staggered horizontal deflectors inviting bank shots
        raw = [
            (210, 150 + jitter_y, 330, 184 + jitter_y),
            (470, 416 - jitter_y, 590, 450 - jitter_y),
            (470, 150 + jitter_y, 590, 184 + jitter_y),
            (210, 416 - jitter_y, 330, 450 - jitter_y),
            (355, 282, 445, 318),
        ]
    else:
        # Diamond Bastion: 4 angled/offset shield walls around an open core
        raw = [
            (270 + jitter_x, 130, 320 + jitter_x, 215),
            (480 - jitter_x, 385, 530 - jitter_x, 470),
            (480 - jitter_x, 130, 530 - jitter_x, 215),
            (270 + jitter_x, 385, 320 + jitter_x, 470),
            (155, 275, 195, 325),
            (605, 275, 645, 325),
        ]
    return [Wall(float(a), float(b), float(c), float(d)) for a, b, c, d in raw]


def get_spawn_points(n_tanks: int, rng: np.random.Generator | None = None) -> list[tuple[float, float, float]]:
    """Return symmetric spawn coordinates (x, y, aim_angle) clear of all cover walls."""
    if n_tanks == 2:
        pts = [
            (92.0, 92.0, math.atan2(CENTER_Y - 92.0, CENTER_X - 92.0)),
            (ARENA_W - 92.0, ARENA_H - 92.0, math.atan2(CENTER_Y - (ARENA_H - 92.0), CENTER_X - (ARENA_W - 92.0))),
        ]
        alt = [
            (92.0, ARENA_H - 92.0, math.atan2(CENTER_Y - (ARENA_H - 92.0), CENTER_X - 92.0)),
            (ARENA_W - 92.0, 92.0, math.atan2(CENTER_Y - 92.0, CENTER_X - (ARENA_W - 92.0))),
        ]
        if rng is not None and bool(rng.integers(0, 2)):
            pts = alt
        return pts

    corners = [
        (88.0, 88.0),
        (ARENA_W - 88.0, ARENA_H - 88.0),
        (ARENA_W - 88.0, 88.0),
        (88.0, ARENA_H - 88.0),
    ]
    if rng is not None:
        order = rng.permutation(len(corners))
        corners = [corners[int(i)] for i in order]
    out: list[tuple[float, float, float]] = []
    for i in range(n_tanks):
        cx, cy = corners[i % len(corners)]
        ang = math.atan2(CENTER_Y - cy, CENTER_X - cx)
        out.append((cx, cy, ang))
    return out


# ---------------------------------------------------------------------------
# Fast Exact Geometry: Ray-AABB, Circle-AABB, Swept Ricochet, Bank-Shot Solver
# ---------------------------------------------------------------------------
def _ray_aabb_hit(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    t_max: float,
) -> tuple[float, float, float] | None:
    """Exact ray vs AABB slab intersection. Returns ``(t, nx, ny)`` or ``None``."""
    # If origin is already on/inside the padded box and ray moves further inside, hit is at t=0!
    if x0 <= ox <= x1 and y0 <= oy <= y1:
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        if (ox - cx) * dx + (oy - cy) * dy < 0.0:
            nx = -1.0 if ox < cx else 1.0
            ny = -1.0 if oy < cy else 1.0
            return (0.0, nx, ny)
        return None

    tmin = 0.0
    tmax = t_max
    nx, ny = 0.0, 0.0

    if abs(dx) < 1e-9:
        if ox < x0 or ox > x1:
            return None
    else:
        inv_d = 1.0 / dx
        tx1 = (x0 - ox) * inv_d
        tx2 = (x1 - ox) * inv_d
        tnx = -1.0 if inv_d > 0.0 else 1.0
        if tx1 > tx2:
            tx1, tx2 = tx2, tx1
        if tx1 > tmin:
            tmin = tx1
            nx, ny = tnx, 0.0
        if tx2 < tmax:
            tmax = tx2
        if tmin > tmax:
            return None

    if abs(dy) < 1e-9:
        if oy < y0 or oy > y1:
            return None
    else:
        inv_d = 1.0 / dy
        ty1 = (y0 - oy) * inv_d
        ty2 = (y1 - oy) * inv_d
        tny = -1.0 if inv_d > 0.0 else 1.0
        if ty1 > ty2:
            ty1, ty2 = ty2, ty1
        if ty1 > tmin:
            tmin = ty1
            nx, ny = 0.0, tny
        if ty2 < tmax:
            tmax = ty2
        if tmin > tmax:
            return None

    if tmin < 0.0 or tmin > t_max:
        return None
    return (tmin, nx, ny)


def raycast_walls(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    walls: list[Wall],
    max_dist: float = 1200.0,
    pad: float = 0.0,
) -> tuple[float, float, float]:
    """Cast unit/scaled ray ``(ox, oy) + t*(dx, dy)`` against arena boundaries + cover walls.

    Returns ``(hit_t, normal_x, normal_y)``.
    """
    best_t = max_dist
    best_nx = 0.0
    best_ny = 0.0

    # Arena boundaries (padded inward by `pad`, including immediate contact t=0!)
    if dx < -1e-9:
        t = (pad - ox) / dx
        if ox <= pad + 1e-5:
            return 0.0, 1.0, 0.0
        if 0.0 <= t < best_t:
            best_t, best_nx, best_ny = t, 1.0, 0.0
    elif dx > 1e-9:
        t = (ARENA_W - pad - ox) / dx
        if ox >= ARENA_W - pad - 1e-5:
            return 0.0, -1.0, 0.0
        if 0.0 <= t < best_t:
            best_t, best_nx, best_ny = t, -1.0, 0.0

    if dy < -1e-9:
        t = (pad - oy) / dy
        if oy <= pad + 1e-5:
            return 0.0, 0.0, 1.0
        if 0.0 <= t < best_t:
            best_t, best_nx, best_ny = t, 0.0, 1.0
    elif dy > 1e-9:
        t = (ARENA_H - pad - oy) / dy
        if oy >= ARENA_H - pad - 1e-5:
            return 0.0, 0.0, -1.0
        if 0.0 <= t < best_t:
            best_t, best_nx, best_ny = t, 0.0, -1.0

    for w in walls:
        hit = _ray_aabb_hit(
            ox, oy, dx, dy, w.x0 - pad, w.y0 - pad, w.x1 + pad, w.y1 + pad, best_t
        )
        if hit is not None and hit[0] < best_t:
            best_t, best_nx, best_ny = hit

    return best_t, best_nx, best_ny


def has_line_of_sight(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    walls: list[Wall],
    pad: float = BULLET_RADIUS,
) -> bool:
    """Return True if straight segment from (x0, y0) to (x1, y1) is unobstructed by walls."""
    dx = x1 - x0
    dy = y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-5:
        return True
    ux, uy = dx / dist, dy / dist
    hit_t, _, _ = raycast_walls(x0, y0, ux, uy, walls, max_dist=dist, pad=pad)
    return hit_t >= dist - 1.0


def resolve_tank_wall_collisions(tank: Tank, walls: list[Wall]) -> None:
    """Push tank smoothly out of arena borders and rectangular cover walls."""
    r = TANK_RADIUS
    tank.x = max(r, min(ARENA_W - r, tank.x))
    tank.y = max(r, min(ARENA_H - r, tank.y))

    for _ in range(2):
        for w in walls:
            cx = max(w.x0, min(w.x1, tank.x))
            cy = max(w.y0, min(w.y1, tank.y))
            dx = tank.x - cx
            dy = tank.y - cy
            d2 = dx * dx + dy * dy
            if d2 < r * r:
                if d2 > 1e-8:
                    d = math.sqrt(d2)
                    push = r - d
                    nx, ny = dx / d, dy / d
                    tank.x += nx * push
                    tank.y += ny * push
                    # Remove inward velocity component
                    vn = tank.vx * nx + tank.vy * ny
                    if vn < 0.0:
                        tank.vx -= vn * nx
                        tank.vy -= vn * ny
                else:
                    # Deep inside AABB fallback: push out nearest edge
                    dl = tank.x - w.x0
                    dr = w.x1 - tank.x
                    dt_e = tank.y - w.y0
                    db = w.y1 - tank.y
                    m = min(dl, dr, dt_e, db)
                    if m == dl:
                        tank.x = w.x0 - r
                    elif m == dr:
                        tank.x = w.x1 + r
                    elif m == dt_e:
                        tank.y = w.y0 - r
                    else:
                        tank.y = w.y1 + r
        tank.x = max(r, min(ARENA_W - r, tank.x))
        tank.y = max(r, min(ARENA_H - r, tank.y))


def solve_lead_aim(
    sx: float,
    sy: float,
    tx: float,
    ty: float,
    tvx: float,
    tvy: float,
    bullet_speed: float = BULLET_SPEED,
) -> tuple[float, float, float]:
    """Iterative analytical lead-intercept solver returning ``(ux, uy, flight_time)``."""
    dx = tx - sx
    dy = ty - sy
    dist = math.hypot(dx, dy)
    t_est = dist / max(1.0, bullet_speed)
    for _ in range(2):
        px = max(TANK_RADIUS, min(ARENA_W - TANK_RADIUS, tx + tvx * t_est))
        py = max(TANK_RADIUS, min(ARENA_H - TANK_RADIUS, ty + tvy * t_est))
        dx = px - sx
        dy = py - sy
        dist = math.hypot(dx, dy)
        t_est = min(1.8, dist / max(1.0, bullet_speed))
    if dist < 1e-5:
        return 1.0, 0.0, 0.0
    return dx / dist, dy / dist, t_est


def build_ricochet_planes(walls: list[Wall]) -> list[tuple[float, float, float, float, str]]:
    """Precompute static wall reflection planes once per match."""
    planes: list[tuple[float, float, float, float, str]] = [
        (BULLET_RADIUS, 0.0, ARENA_H, 1.0, "x"),
        (ARENA_W - BULLET_RADIUS, 0.0, ARENA_H, -1.0, "x"),
        (BULLET_RADIUS, 0.0, ARENA_W, 1.0, "y"),
        (ARENA_H - BULLET_RADIUS, 0.0, ARENA_W, -1.0, "y"),
    ]
    for w in walls:
        planes.append((w.x0 - BULLET_RADIUS, w.y0, w.y1, -1.0, "x"))
        planes.append((w.x1 + BULLET_RADIUS, w.y0, w.y1, 1.0, "x"))
        planes.append((w.y0 - BULLET_RADIUS, w.x0, w.x1, -1.0, "y"))
        planes.append((w.y1 + BULLET_RADIUS, w.x0, w.x1, 1.0, "y"))
    return planes


def find_best_ricochet_shot(
    sx: float,
    sy: float,
    tx: float,
    ty: float,
    walls: list[Wall],
    *,
    max_path_len: float = 950.0,
    planes: list[tuple[float, float, float, float, str]] | None = None,
) -> tuple[bool, float, float, float]:
    """Find shortest valid 1-bounce geometric mirror reflection shot from (sx, sy) to (tx, ty).

    Checks arena boundaries + all cover wall faces. Returns ``(found, aim_ux, aim_uy, path_len)``.
    """
    candidates = planes if planes is not None else build_ricochet_planes(walls)

    best_found = False
    best_len = max_path_len
    best_ux, best_uy = 1.0, 0.0

    for plane_v, s_lo, s_hi, n_sign, axis in candidates:
        if axis == "x":
            # Both shooter and target must lie on the reflection side of plane_v
            if (sx - plane_v) * n_sign <= 2.0 or (tx - plane_v) * n_sign <= 2.0:
                continue
            mtx = 2.0 * plane_v - tx
            mty = ty
            dx = mtx - sx
            dy = mty - sy
            total_len = math.hypot(dx, dy)
            if total_len >= best_len or total_len < 15.0:
                continue
            if abs(dx) < 1e-6:
                continue
            frac = (plane_v - sx) / dx
            if not (0.04 < frac < 0.96):
                continue
            bx = plane_v
            by = sy + frac * dy
            if not (s_lo <= by <= s_hi):
                continue
        else:
            if (sy - plane_v) * n_sign <= 2.0 or (ty - plane_v) * n_sign <= 2.0:
                continue
            mtx = tx
            mty = 2.0 * plane_v - ty
            dx = mtx - sx
            dy = mty - sy
            total_len = math.hypot(dx, dy)
            if total_len >= best_len or total_len < 15.0:
                continue
            if abs(dy) < 1e-6:
                continue
            frac = (plane_v - sy) / dy
            if not (0.04 < frac < 0.96):
                continue
            bx = sx + frac * dx
            by = plane_v
            if not (s_lo <= bx <= s_hi):
                continue

        # Verify ray segment 1 (shooter -> bounce) hits THIS bounce point first,
        # and segment 2 (bounce -> target) is unobstructed!
        ux, uy = dx / total_len, dy / total_len
        seg1_len = math.hypot(bx - sx, by - sy)
        hit_t, _, _ = raycast_walls(sx, sy, ux, uy, walls, max_dist=seg1_len + 4.0, pad=BULLET_RADIUS)
        if abs(hit_t - seg1_len) > 6.5:
            continue
        # Offset slightly off wall along normal to test segment 2
        off_x = bx + (n_sign * 2.0 if axis == "x" else 0.0)
        off_y = by + (n_sign * 2.0 if axis == "y" else 0.0)
        if not has_line_of_sight(off_x, off_y, tx, ty, walls, pad=BULLET_RADIUS):
            continue

        best_found = True
        best_len = total_len
        best_ux, best_uy = ux, uy

    return best_found, best_ux, best_uy, best_len


def predict_bullet_segments(
    bullet: Bullet,
    walls: list[Wall],
    horizon_s: float = 0.85,
) -> list[tuple[float, float, float, float, float, float]]:
    """Predict future linear flight segments (with up to remaining bounces) over ``horizon_s``.

    Returns list of ``(x0, y0, vx, vy, t_start, t_end)``.
    """
    segs: list[tuple[float, float, float, float, float, float]] = []
    cx, cy = bullet.x, bullet.y
    cvx, cvy = bullet.vx, bullet.vy
    rem_t = min(horizon_s, max(0.0, BULLET_MAX_AGE - bullet.age))
    t_acc = 0.0
    bounces_left = BULLET_MAX_BOUNCES - bullet.bounces

    for _ in range(bounces_left + 1):
        if rem_t <= 1e-4:
            break
        spd = math.hypot(cvx, cvy)
        if spd < 1e-3:
            break
        ux, uy = cvx / spd, cvy / spd
        max_d = spd * rem_t
        hit_t, nx, ny = raycast_walls(cx, cy, ux, uy, walls, max_dist=max_d, pad=BULLET_RADIUS)
        seg_dt = hit_t / spd
        segs.append((cx, cy, cvx, cvy, t_acc, t_acc + seg_dt))
        if hit_t >= max_d - 1e-3 or bounces_left <= 0 or (abs(nx) < 1e-6 and abs(ny) < 1e-6):
            break
        cx = cx + ux * hit_t + nx * 0.5
        cy = cy + uy * hit_t + ny * 0.5
        dot = cvx * nx + cvy * ny
        cvx = cvx - 2.0 * dot * nx
        cvy = cvy - 2.0 * dot * ny
        t_acc += seg_dt
        rem_t -= seg_dt
        bounces_left -= 1

    return segs


def analyze_bullet_threat(
    bullet: Bullet,
    tank: Tank,
    walls: list[Wall],
    horizon_s: float = 1.1,
) -> dict[str, float]:
    """Compute exact closest-approach threat info (including reflected segments) for ``bullet`` vs ``tank``."""
    segs = predict_bullet_segments(bullet, walls, horizon_s=horizon_s)
    best_urgency = 0.0
    best_info = {
        "urgency": 0.0,
        "tti": horizon_s,
        "d_perp": 200.0,
        "seg_x": bullet.x,
        "seg_y": bullet.y,
        "seg_vx": bullet.vx,
        "seg_vy": bullet.vy,
        "hit_x": tank.x,
        "hit_y": tank.y,
    }
    for x0, y0, vx, vy, t0, t1 in segs:
        seg_dt = t1 - t0
        if seg_dt <= 1e-5:
            continue
        spd2 = vx * vx + vy * vy
        rx = tank.x - x0
        ry = tank.y - y0
        tau = max(0.0, min(seg_dt, (rx * vx + ry * vy) / max(1e-6, spd2)))
        cx = x0 + vx * tau
        cy = y0 + vy * tau
        # Signed perpendicular offset of bullet relative to tank?
        # Let's define: bullet dir u = (vx, vy)/spd, left-normal n = (-uy, ux).
        # Signed miss of bullet passing tank: dot((cx - tank.x, cy - tank.y), n_tank)
        # Simpler & consistent in local frame: we compute d_perp in extract_obs using bullet velocity cross!
        dx_c = cx - tank.x
        dy_c = cy - tank.y
        dist = math.hypot(dx_c, dy_c)
        tti = t0 + tau

        # Urgency peaks when bullet will pass within 56px soon
        if dist < 72.0 and tti < horizon_s:
            prox = max(0.0, 1.0 - dist / 72.0)
            time_w = max(0.0, 1.0 - tti / horizon_s)
            # Extra urgency for direct collision corridor (< 26px)
            corridor_boost = 1.35 if dist < (TANK_RADIUS + BULLET_RADIUS + 8.0) else 1.0
            urg = min(1.0, prox * (0.35 + 0.65 * time_w) * corridor_boost)
            if urg > best_urgency:
                best_urgency = urg
                # Signed cross product: bullet_vel x (tank - bullet_pos)
                spd = math.sqrt(spd2)
                # +1 if tank is to the left of bullet travel line, -1 if right
                signed_d = (vx * (tank.y - y0) - vy * (tank.x - x0)) / max(1e-6, spd)
                best_info = {
                    "urgency": urg,
                    "tti": tti,
                    "d_perp": signed_d,
                    "seg_x": x0,
                    "seg_y": y0,
                    "seg_vx": vx,
                    "seg_vy": vy,
                    "hit_x": cx,
                    "hit_y": cy,
                }
    return best_info


# ---------------------------------------------------------------------------
# Arena Environment Class
# ---------------------------------------------------------------------------
class TankArena:
    """60Hz multi-tank battle simulator supporting 1v1 duels, 4-tank Battle Royale, & dodge drills."""

    def __init__(
        self,
        tank_names: list[str],
        *,
        layout_id: int = 0,
        seed: int = 42,
        enable_storm: bool = True,
        walls_override: list[Wall] | None = None,
        spawns_override: list[tuple[float, float, float]] | None = None,
    ) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.layout_id = int(layout_id) % 4
        self.enable_storm = bool(enable_storm)
        self.walls = (
            list(walls_override)
            if walls_override is not None
            else build_map_walls(self.layout_id, self.rng)
        )
        spawns = (
            list(spawns_override)
            if spawns_override is not None
            else get_spawn_points(len(tank_names), self.rng)
        )
        self.tanks: list[Tank] = []
        for idx, name in enumerate(tank_names):
            sx, sy, sang = spawns[idx]
            self.tanks.append(
                Tank(
                    tank_id=idx,
                    name=name,
                    team=idx,
                    x=float(sx),
                    y=float(sy),
                    aim_angle=float(sang),
                )
            )
        self.bullets: list[Bullet] = []
        self._next_bullet_id: int = 1
        self.tick: int = 0
        self.done: bool = False
        self.winner_id: int | None = None
        self.events: list[dict[str, Any]] = []  # Explosions, hits, bounces for replay viewer
        self._ricochet_planes = build_ricochet_planes(self.walls)
        self._tick_ric_cache: dict[tuple[int, int], tuple[bool, float, float, float]] = {}
        self._tick_seg_cache: dict[int, list[tuple[float, float, float, float, float, float]]] = {}
        self._tick_threat_cache: dict[tuple[int, int], dict[str, float]] = {}

    def get_cached_ricochet(self, shooter_id: int, target_id: int) -> tuple[bool, float, float, float]:
        key = (shooter_id, target_id)
        hit = self._tick_ric_cache.get(key)
        if hit is not None:
            return hit
        me = self.tanks[shooter_id]
        en = self.tanks[target_id]
        res = find_best_ricochet_shot(me.x, me.y, en.x, en.y, self.walls, planes=self._ricochet_planes)
        self._tick_ric_cache[key] = res
        return res

    def get_cached_bullet_segments(self, b: Bullet) -> list[tuple[float, float, float, float, float, float]]:
        segs = self._tick_seg_cache.get(b.bullet_id)
        if segs is None:
            segs = predict_bullet_segments(b, self.walls, horizon_s=1.15)
            self._tick_seg_cache[b.bullet_id] = segs
        return segs

    def get_cached_threat(self, b: Bullet, tank: Tank, horizon_s: float = 1.15) -> dict[str, float]:
        key = (b.bullet_id, tank.tank_id)
        cached = self._tick_threat_cache.get(key)
        if cached is not None:
            if cached["tti"] <= horizon_s:
                return cached
            return {**cached, "urgency": 0.0}
        segs = self.get_cached_bullet_segments(b)
        best_urgency = 0.0
        best_info = {
            "urgency": 0.0,
            "tti": 1.15,
            "d_perp": 200.0,
            "seg_x": b.x,
            "seg_y": b.y,
            "seg_vx": b.vx,
            "seg_vy": b.vy,
            "hit_x": tank.x,
            "hit_y": tank.y,
        }
        for x0, y0, vx, vy, t0, t1 in segs:
            seg_dt = t1 - t0
            if seg_dt <= 1e-5:
                continue
            spd2 = vx * vx + vy * vy
            rx = tank.x - x0
            ry = tank.y - y0
            tau = max(0.0, min(seg_dt, (rx * vx + ry * vy) / max(1e-6, spd2)))
            cx = x0 + vx * tau
            cy = y0 + vy * tau
            dist = math.hypot(cx - tank.x, cy - tank.y)
            tti = t0 + tau
            if dist < 72.0 and tti < 1.15:
                prox = max(0.0, 1.0 - dist / 72.0)
                time_w = max(0.0, 1.0 - tti / 1.15)
                corridor_boost = 1.35 if dist < (TANK_RADIUS + BULLET_RADIUS + 8.0) else 1.0
                urg = min(1.0, prox * (0.35 + 0.65 * time_w) * corridor_boost)
                if urg > best_urgency:
                    best_urgency = urg
                    spd = math.sqrt(spd2)
                    signed_d = (vx * (tank.y - y0) - vy * (tank.x - x0)) / max(1e-6, spd)
                    best_info = {
                        "urgency": urg,
                        "tti": tti,
                        "d_perp": signed_d,
                        "seg_x": x0,
                        "seg_y": y0,
                        "seg_vx": vx,
                        "seg_vy": vy,
                        "hit_x": cx,
                        "hit_y": cy,
                    }
        self._tick_threat_cache[key] = best_info
        if best_info["tti"] <= horizon_s:
            return best_info
        return {**best_info, "urgency": 0.0}

    @property
    def time_s(self) -> float:
        return self.tick * DT

    @property
    def storm_radius(self) -> float:
        if not self.enable_storm:
            return 1000.0
        t = self.time_s
        if t <= STORM_START_TIME:
            return STORM_RADIUS_INIT
        if t >= STORM_END_TIME:
            return STORM_RADIUS_MIN
        frac = (t - STORM_START_TIME) / (STORM_END_TIME - STORM_START_TIME)
        return STORM_RADIUS_INIT + frac * (STORM_RADIUS_MIN - STORM_RADIUS_INIT)

    def alive_tanks(self) -> list[Tank]:
        return [t for t in self.tanks if t.alive]

    def active_bullet_count(self, owner_id: int) -> int:
        return sum(1 for b in self.bullets if b.alive and b.owner_id == owner_id)

    def get_canonical_frame(self, tank_id: int) -> tuple[float, float, float, float, Tank | None]:
        """Return ``(ux, uy, lx, ly, nearest_enemy)`` defining ego-to-target canonical axes.

        +X axis ``(ux, uy)`` points from ``tank`` toward nearest alive enemy.
        +Y axis ``(lx, ly) = (-uy, ux)`` points 90 degrees CCW (left perpendicular).
        """
        me = self.tanks[tank_id]
        enemies = [t for t in self.tanks if t.alive and t.tank_id != tank_id]
        if not enemies:
            return 1.0, 0.0, 0.0, 1.0, None
        nearest = min(enemies, key=lambda e: (e.x - me.x) ** 2 + (e.y - me.y) ** 2)
        dx = nearest.x - me.x
        dy = nearest.y - me.y
        dist = math.hypot(dx, dy)
        if dist < 1e-5:
            return 1.0, 0.0, 0.0, 1.0, nearest
        ux, uy = dx / dist, dy / dist
        return ux, uy, -uy, ux, nearest

    def extract_obs(self, tank_id: int, *, include_grid: bool = True) -> dict[str, np.ndarray]:
        """Extract named observation blocks for ``tank_id`` in canonical ego-to-enemy frame."""
        me = self.tanks[tank_id]
        ux, uy, lx, ly, e1 = self.get_canonical_frame(tank_id)

        def to_loc(dx: float, dy: float) -> tuple[float, float]:
            return dx * ux + dy * uy, dx * lx + dy * ly

        # --- Block 1: ego_state (24) ---
        ego = np.zeros((EGO_DIM,), dtype=np.float32)
        dist_center = math.hypot(me.x - CENTER_X, me.y - CENTER_Y)
        ego[0] = min(1.2, dist_center / 500.0)
        ego[1] = min(1.0, min(me.x, ARENA_W - me.x, me.y, ARENA_H - me.y) / 300.0)
        vf, vl = to_loc(me.vx, me.vy)
        ego[2] = vf / TANK_SPEED
        ego[3] = vl / TANK_SPEED
        af, al = to_loc(math.cos(me.aim_angle), math.sin(me.aim_angle))
        ego[4] = af
        ego[5] = al
        ego[6] = me.cooldown / FIRE_COOLDOWN
        can_fire = me.cooldown <= 1e-6 and self.active_bullet_count(tank_id) < MAX_ACTIVE_BULLETS
        ego[7] = 1.0 if can_fire else 0.0
        ego[8] = me.hp / float(MAX_HP)
        scf, scl = to_loc(CENTER_X - me.x, CENTER_Y - me.y)
        ego[9] = scf / 500.0
        ego[10] = scl / 500.0
        s_rad = self.storm_radius
        ego[11] = float(np.clip((s_rad - dist_center) / 300.0, -1.0, 1.0))
        ego[12] = min(1.0, self.time_s / 45.0)
        alive_enemies = [t for t in self.tanks if t.alive and t.tank_id != tank_id]
        ego[13] = len(alive_enemies) / 3.0

        # 8 local-frame wall raycasts + exact continuous wall repulsion gradient
        for r_idx in range(8):
            rc = float(_RAY_COS[r_idx])
            rs = float(_RAY_SIN[r_idx])
            wdx = rc * ux + rs * lx
            wdy = rc * uy + rs * ly
            hit_d, _, _ = raycast_walls(me.x, me.y, wdx, wdy, self.walls, max_dist=250.0, pad=TANK_RADIUS)
            ego[14 + r_idx] = min(1.0, hit_d / 250.0)

        # Continuous outward wall clearance repulsion (smooth & exact even when touching a wall!)
        margin = 56.0
        wfx, wfy = 0.0, 0.0
        if me.x < margin:
            wfx += ((margin - me.x) / margin) ** 1.4
        if ARENA_W - me.x < margin:
            wfx -= ((margin - (ARENA_W - me.x)) / margin) ** 1.4
        if me.y < margin:
            wfy += ((margin - me.y) / margin) ** 1.4
        if ARENA_H - me.y < margin:
            wfy -= ((margin - (ARENA_H - me.y)) / margin) ** 1.4
        for w in self.walls:
            cx_w = max(w.x0, min(w.x1, me.x))
            cy_w = max(w.y0, min(w.y1, me.y))
            dx_w = me.x - cx_w
            dy_w = me.y - cy_w
            d_w = math.hypot(dx_w, dy_w)
            if 1e-4 < d_w < margin:
                push_w = ((margin - d_w) / margin) ** 1.5
                wfx += (dx_w / d_w) * push_w * 1.35
                wfy += (dy_w / d_w) * push_w * 1.35
        clear_f, clear_l = to_loc(wfx, wfy)
        cnorm = math.hypot(clear_f, clear_l)
        if cnorm > 1.0:
            clear_f /= cnorm
            clear_l /= cnorm
        ego[22] = clear_f
        ego[23] = clear_l

        # --- Block 2: enemies (20) ---
        en_vec = np.zeros((ENEMIES_DIM,), dtype=np.float32)
        if e1 is not None:
            dist1 = math.hypot(e1.x - me.x, e1.y - me.y)
            en_vec[0] = min(2.0, dist1 / 500.0)
            evf, evl = to_loc(e1.vx, e1.vy)
            en_vec[1] = evf / TANK_SPEED
            en_vec[2] = evl / TANK_SPEED
            en_vec[3] = e1.hp / float(MAX_HP)
            en_vec[4] = e1.cooldown / FIRE_COOLDOWN
            eaf, eal = to_loc(math.cos(e1.aim_angle), math.sin(e1.aim_angle))
            en_vec[5] = eaf
            en_vec[6] = eal
            direct_los = has_line_of_sight(me.x, me.y, e1.x, e1.y, self.walls, pad=BULLET_RADIUS)
            en_vec[7] = 1.0 if direct_los else 0.0

            l_ux, l_uy, l_t = solve_lead_aim(me.x, me.y, e1.x, e1.y, e1.vx, e1.vy)
            lf, ll = to_loc(l_ux, l_uy)
            en_vec[8] = lf
            en_vec[9] = ll
            lead_px = max(TANK_RADIUS, min(ARENA_W - TANK_RADIUS, e1.x + e1.vx * l_t))
            lead_py = max(TANK_RADIUS, min(ARENA_H - TANK_RADIUS, e1.y + e1.vy * l_t))
            lead_los = has_line_of_sight(me.x, me.y, lead_px, lead_py, self.walls, pad=BULLET_RADIUS)
            en_vec[10] = 1.0 if lead_los else 0.0

            if direct_los:
                # Skip costly 28-plane mirror reflection scan when clear direct shot is already open
                ric_ok, ric_ux, ric_uy, ric_len = False, 1.0, 0.0, 950.0
            else:
                ric_ok, ric_ux, ric_uy, ric_len = self.get_cached_ricochet(tank_id, e1.tank_id)
            en_vec[11] = 1.0 if ric_ok else 0.0
            if ric_ok:
                rf, rl = to_loc(ric_ux, ric_uy)
                en_vec[12] = rf
                en_vec[13] = rl
            else:
                rf, rl = 1.0, 0.0
                en_vec[12] = 1.0
                en_vec[13] = 0.0
            # [14]: turret cosine alignment with best available shot (lead if clear else ricochet)
            best_af, best_al = (lf, ll) if lead_los else ((rf, rl) if ric_ok else (1.0, 0.0))
            en_vec[14] = float(np.clip(af * best_af + al * best_al, -1.0, 1.0))

            # Second nearest enemy for 4-tank Battle Royale
            others = [t for t in alive_enemies if t.tank_id != e1.tank_id]
            if others:
                e2 = min(others, key=lambda e: (e.x - me.x) ** 2 + (e.y - me.y) ** 2)
                e2f, e2l = to_loc(e2.x - me.x, e2.y - me.y)
                en_vec[15] = 1.0
                en_vec[16] = e2f / 500.0
                en_vec[17] = e2l / 500.0
                en_vec[18] = e2.hp / float(MAX_HP)
                en_vec[19] = (
                    1.0 if has_line_of_sight(me.x, me.y, e2.x, e2.y, self.walls, pad=BULLET_RADIUS) else 0.0
                )

        # --- Block 3: bullets (32 = 4 threats x 8) ---
        bul_vec = np.zeros((BULLETS_DIM,), dtype=np.float32)
        enemy_bullets = [b for b in self.bullets if b.alive and b.owner_id != tank_id]
        threat_rows: list[tuple[float, Bullet, dict[str, float]]] = []
        for b in enemy_bullets:
            info = self.get_cached_threat(b, me, horizon_s=1.15)
            d_now = math.hypot(b.x - me.x, b.y - me.y)
            score = info["urgency"] * 2.0 + max(0.0, 1.0 - d_now / 650.0) * 0.35
            threat_rows.append((score, b, info))
        threat_rows.sort(key=lambda r: r[0], reverse=True)

        for k in range(min(4, len(threat_rows))):
            _, b, info = threat_rows[k]
            off = k * 8
            # Use the active threat segment's velocity (handles reflected incoming bullets accurately!)
            bf, bl = to_loc(b.x - me.x, b.y - me.y)
            bvf, bvl = to_loc(info["seg_vx"], info["seg_vy"])
            bul_vec[off + 0] = float(np.clip(bf / 400.0, -2.0, 2.0))
            bul_vec[off + 1] = float(np.clip(bl / 400.0, -2.0, 2.0))
            bul_vec[off + 2] = float(np.clip(bvf / BULLET_SPEED, -1.5, 1.5))
            bul_vec[off + 3] = float(np.clip(bvl / BULLET_SPEED, -1.5, 1.5))
            bul_vec[off + 4] = float(np.clip(info["tti"] / 1.15, 0.0, 1.0))
            # [5]: true signed perpendicular distance d_perp (works at ALL angles incl. 90-deg ricochets!)
            bul_vec[off + 5] = float(np.clip(info["d_perp"] / 60.0, -1.0, 1.0))
            bul_vec[off + 6] = float(info["urgency"])
            # [7]: signed lateral offset of closest-approach point in ego frame
            _, miss_l = to_loc(info["hit_x"] - me.x, info["hit_y"] - me.y)
            bul_vec[off + 7] = float(np.clip(miss_l / 60.0, -1.0, 1.0))

        # Fill empty bullet slots with neutral non-threatening defaults (tti=1.0)
        for k in range(len(threat_rows), 4):
            bul_vec[k * 8 + 4] = 1.0

        obs: dict[str, np.ndarray] = {
            "ego_state": ego,
            "enemies": en_vec,
            "bullets": bul_vec,
        }
        if include_grid:
            obs["tactical_grid"] = self._rasterize_tactical_grid(me, ux, uy, lx, ly, alive_enemies, enemy_bullets)
        return obs

    def _rasterize_tactical_grid(
        self,
        me: Tank,
        ux: float,
        uy: float,
        lx: float,
        ly: float,
        alive_enemies: list[Tank],
        enemy_bullets: list[Bullet],
    ) -> np.ndarray:
        """Vectorized 4x12x12 local spatial grid in canonical ego-to-enemy frame (<0.05ms)."""
        grid = np.zeros((GRID_C, GRID_H, GRID_W), dtype=np.float32)

        # World coordinates of all 144 cell centers
        wx = me.x + _GRID_LX * ux + _GRID_LY * lx
        wy = me.y + _GRID_LX * uy + _GRID_LY * ly

        # Ch 0: walls & out-of-bounds occupancy
        wall_occ = (wx < 0.0) | (wx > ARENA_W) | (wy < 0.0) | (wy > ARENA_H)
        for w in self.walls:
            wall_occ |= (wx >= w.x0 - 8.0) & (wx <= w.x1 + 8.0) & (wy >= w.y0 - 8.0) & (wy <= w.y1 + 8.0)
        grid[0] = wall_occ.astype(np.float32)

        # Ch 1: enemy tank Gaussian splat (sigma ~ 30px)
        inv_2sig2_e = 1.0 / (2.0 * 30.0 * 30.0)
        for e in alive_enemies:
            d2 = (wx - e.x) ** 2 + (wy - e.y) ** 2
            grid[1] = np.maximum(grid[1], np.exp(-d2 * inv_2sig2_e).astype(np.float32))

        # Ch 2: incoming enemy bullet predicted paths (0.55s ray + bounce)
        inv_2sig2_b = 1.0 / (2.0 * 24.0 * 24.0)
        for b in enemy_bullets[:6]:
            segs = self.get_cached_bullet_segments(b)
            for x0, y0, bvx, bvy, t0, t1 in segs:
                if t0 >= 0.55:
                    break
                seg_dt = min(t1, 0.55) - t0
                if seg_dt <= 1e-4:
                    continue
                ex = x0 + bvx * seg_dt
                ey = y0 + bvy * seg_dt
                sx_v = ex - x0
                sy_v = ey - y0
                l2 = sx_v * sx_v + sy_v * sy_v
                if l2 < 1e-4:
                    continue
                proj = np.clip(((wx - x0) * sx_v + (wy - y0) * sy_v) / l2, 0.0, 1.0)
                px = x0 + proj * sx_v
                py = y0 + proj * sy_v
                d2 = (wx - px) ** 2 + (wy - py) ** 2
                # Higher intensity closer to bullet's current position / sooner arrival
                decay = np.clip(1.0 - (t0 + proj * seg_dt) / 0.70, 0.25, 1.0)
                val = np.exp(-d2 * inv_2sig2_b) * decay
                grid[2] = np.maximum(grid[2], val.astype(np.float32))

        # Ch 3: poison storm danger map
        s_rad = self.storm_radius
        dist_c = np.sqrt((wx - CENTER_X) ** 2 + (wy - CENTER_Y) ** 2)
        grid[3] = np.clip((dist_c - (s_rad - 40.0)) / 80.0, 0.0, 1.0).astype(np.float32)

        return grid.reshape(-1)

    def local_action_to_world(
        self,
        tank_id: int,
        move_local: tuple[float, float],
        aim_local: tuple[float, float],
        fire: bool,
    ) -> dict[str, Any]:
        """Convert canonical-frame ``(v_fwd, v_lat)`` & ``(aim_cos, aim_sin)`` to world controls."""
        ux, uy, lx, ly, _ = self.get_canonical_frame(tank_id)
        vf, vl = float(move_local[0]), float(move_local[1])
        m_norm = math.hypot(vf, vl)
        if m_norm > 1.0:
            vf /= m_norm
            vl /= m_norm
        vx = vf * ux + vl * lx
        vy = vf * uy + vl * ly

        af, al = float(aim_local[0]), float(aim_local[1])
        a_norm = math.hypot(af, al)
        if a_norm < 1e-5:
            af, al = 1.0, 0.0
        else:
            af /= a_norm
            al /= a_norm
        aim_cos = af * ux + al * lx
        aim_sin = af * uy + al * ly
        return {"vx": vx, "vy": vy, "aim_cos": aim_cos, "aim_sin": aim_sin, "fire": bool(fire)}

    def world_action_to_local(
        self,
        tank_id: int,
        action_world: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Convert world control dict into canonical-frame targets ``(move[2], aim[2], fire)``."""
        ux, uy, lx, ly, _ = self.get_canonical_frame(tank_id)
        wx = float(action_world.get("vx", 0.0))
        wy = float(action_world.get("vy", 0.0))
        m_norm = math.hypot(wx, wy)
        if m_norm > 1.0:
            wx /= m_norm
            wy /= m_norm
        vf = wx * ux + wy * uy
        vl = wx * lx + wy * ly

        ac = float(action_world.get("aim_cos", ux))
        as_ = float(action_world.get("aim_sin", uy))
        a_norm = math.hypot(ac, as_)
        if a_norm < 1e-5:
            ac, as_ = ux, uy
        else:
            ac /= a_norm
            as_ /= a_norm
        af = ac * ux + as_ * uy
        al = ac * lx + as_ * ly
        fire = 1.0 if bool(action_world.get("fire", False)) else 0.0
        return (
            np.array([np.clip(vf, -1.0, 1.0), np.clip(vl, -1.0, 1.0)], dtype=np.float32),
            np.array([np.clip(af, -1.0, 1.0), np.clip(al, -1.0, 1.0)], dtype=np.float32),
            fire,
        )

    def spawn_bullet_direct(
        self,
        owner_id: int,
        x: float,
        y: float,
        vx: float,
        vy: float,
    ) -> Bullet:
        """Spawn a bullet directly (used by normal fire and the bimodal dodge micro-test)."""
        b = Bullet(
            bullet_id=self._next_bullet_id,
            owner_id=owner_id,
            x=float(x),
            y=float(y),
            vx=float(vx),
            vy=float(vy),
            trail=[(round(float(x), 1), round(float(y), 1))],
        )
        self._next_bullet_id += 1
        self.bullets.append(b)
        return b

    def step(self, actions: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
        """Advance simulation by one 60Hz tick; returns visual events emitted on this tick."""
        tick_events: list[dict[str, Any]] = []
        if self.done:
            return tick_events

        self.tick += 1
        self._tick_ric_cache.clear()
        self._tick_seg_cache.clear()
        self._tick_threat_cache.clear()

        # 1. Update tanks (movement, turret slew, cooldown, firing)
        for tank in self.tanks:
            if not tank.alive:
                continue
            tank.survival_ticks += 1
            act = actions.get(tank.tank_id, {})

            cmd_vx = float(act.get("vx", 0.0))
            cmd_vy = float(act.get("vy", 0.0))
            mag = math.hypot(cmd_vx, cmd_vy)
            if mag > 1.0:
                cmd_vx /= mag
                cmd_vy /= mag
            target_vx = cmd_vx * TANK_SPEED
            target_vy = cmd_vy * TANK_SPEED
            tank.vx = (1.0 - TANK_VEL_BLEND) * tank.vx + TANK_VEL_BLEND * target_vx
            tank.vy = (1.0 - TANK_VEL_BLEND) * tank.vy + TANK_VEL_BLEND * target_vy

            tank.x += tank.vx * DT
            tank.y += tank.vy * DT
            resolve_tank_wall_collisions(tank, self.walls)

            # Turret aim slew
            ac = float(act.get("aim_cos", math.cos(tank.aim_angle)))
            as_ = float(act.get("aim_sin", math.sin(tank.aim_angle)))
            if math.hypot(ac, as_) > 1e-4:
                desired_ang = math.atan2(as_, ac)
                diff = math.atan2(math.sin(desired_ang - tank.aim_angle), math.cos(desired_ang - tank.aim_angle))
                max_step = TURRET_SLEW_RATE * DT
                if abs(diff) <= max_step:
                    tank.aim_angle = desired_ang
                else:
                    tank.aim_angle += max_step if diff > 0.0 else -max_step

            # Cooldown & Fire
            if tank.cooldown > 0.0:
                tank.cooldown = max(0.0, tank.cooldown - DT)
            want_fire = bool(act.get("fire", False))
            if want_fire and tank.cooldown <= 1e-6 and self.active_bullet_count(tank.tank_id) < MAX_ACTIVE_BULLETS:
                ca = math.cos(tank.aim_angle)
                sa = math.sin(tank.aim_angle)
                mx = tank.x + ca * BULLET_MUZZLE_OFFSET
                my = tank.y + sa * BULLET_MUZZLE_OFFSET
                # Ensure muzzle isn't embedded inside a wall
                hit_m, _, _ = raycast_walls(tank.x, tank.y, ca, sa, self.walls, max_dist=BULLET_MUZZLE_OFFSET, pad=BULLET_RADIUS)
                if hit_m >= BULLET_MUZZLE_OFFSET - 1.5:
                    self.spawn_bullet_direct(
                        tank.tank_id,
                        mx,
                        my,
                        ca * BULLET_SPEED,
                        sa * BULLET_SPEED,
                    )
                    tank.cooldown = FIRE_COOLDOWN
                    tank.shots_fired += 1
                    tick_events.append({"kind": "fire", "x": round(mx, 1), "y": round(my, 1), "id": tank.tank_id})

        # 2. Tank-tank separation
        alive = self.alive_tanks()
        min_sep = 2.0 * TANK_RADIUS
        for i in range(len(alive)):
            for j in range(i + 1, len(alive)):
                t1, t2 = alive[i], alive[j]
                dx = t2.x - t1.x
                dy = t2.y - t1.y
                d2 = dx * dx + dy * dy
                if 1e-6 < d2 < min_sep * min_sep:
                    d = math.sqrt(d2)
                    push = 0.5 * (min_sep - d)
                    nx, ny = dx / d, dy / d
                    t1.x -= nx * push
                    t1.y -= ny * push
                    t2.x += nx * push
                    t2.y += ny * push
                    resolve_tank_wall_collisions(t1, self.walls)
                    resolve_tank_wall_collisions(t2, self.walls)

        # 3. Advance bullets with exact swept wall ricochet & tank hit detection
        hit_r = TANK_RADIUS + BULLET_RADIUS
        hit_r2 = hit_r * hit_r
        for b in self.bullets:
            if not b.alive:
                continue
            b.age += DT
            if b.age >= BULLET_MAX_AGE:
                b.alive = False
                continue

            rem_dt = DT
            for _ in range(3):
                if rem_dt <= 1e-6 or not b.alive:
                    break
                spd = math.hypot(b.vx, b.vy)
                if spd < 1e-4:
                    b.alive = False
                    break
                ux, uy = b.vx / spd, b.vy / spd
                step_d = spd * rem_dt

                # Check wall hit along this sub-step
                wall_t, nx, ny = raycast_walls(b.x, b.y, ux, uy, self.walls, max_dist=step_d, pad=BULLET_RADIUS)
                seg_d = min(step_d, wall_t)
                nx_pos = b.x + ux * seg_d
                ny_pos = b.y + uy * seg_d

                # Swept bullet vs enemy tanks along (b.x, b.y) -> (nx_pos, ny_pos)
                hit_tank: Tank | None = None
                best_frac = 2.0
                for t in self.tanks:
                    if not t.alive or t.tank_id == b.owner_id:
                        continue
                    rx = t.x - b.x
                    ry = t.y - b.y
                    proj = max(0.0, min(seg_d, rx * ux + ry * uy))
                    cx = b.x + ux * proj
                    cy = b.y + uy * proj
                    d2 = (t.x - cx) ** 2 + (t.y - cy) ** 2
                    prev_min = b.closest_dist.get(t.tank_id, 1e9)
                    d_now = math.sqrt(d2)
                    if d_now < prev_min:
                        b.closest_dist[t.tank_id] = d_now
                    if d2 <= hit_r2:
                        frac = proj / max(1e-6, seg_d)
                        if frac < best_frac:
                            best_frac = frac
                            hit_tank = t

                if hit_tank is not None:
                    b.x = b.x + ux * (seg_d * best_frac)
                    b.y = b.y + uy * (seg_d * best_frac)
                    b.alive = False
                    hit_tank.hp -= 1
                    hit_tank.hits_taken += 1
                    if 0 <= b.owner_id < len(self.tanks):
                        shooter = self.tanks[b.owner_id]
                        shooter.damage_dealt += 1
                        if b.bounces > 0:
                            shooter.ricochet_hits_dealt += 1
                    tick_events.append(
                        {
                            "kind": "hit",
                            "x": round(b.x, 1),
                            "y": round(b.y, 1),
                            "target": hit_tank.tank_id,
                            "owner": b.owner_id,
                            "bounces": b.bounces,
                        }
                    )
                    if hit_tank.hp <= 0:
                        hit_tank.hp = 0
                        hit_tank.alive = False
                        if 0 <= b.owner_id < len(self.tanks):
                            self.tanks[b.owner_id].kills += 1
                        tick_events.append(
                            {
                                "kind": "kill",
                                "x": round(hit_tank.x, 1),
                                "y": round(hit_tank.y, 1),
                                "victim": hit_tank.tank_id,
                                "killer": b.owner_id,
                            }
                        )
                    break

                # Move bullet to end of sub-step
                b.x = nx_pos
                b.y = ny_pos

                if wall_t < step_d - 1e-5 and (abs(nx) > 1e-6 or abs(ny) > 1e-6):
                    if b.bounces < BULLET_MAX_BOUNCES:
                        b.bounces += 1
                        dot = b.vx * nx + b.vy * ny
                        b.vx -= 2.0 * dot * nx
                        b.vy -= 2.0 * dot * ny
                        b.x += nx * 0.5
                        b.y += ny * 0.5
                        b.trail.append((round(b.x, 1), round(b.y, 1)))
                        if len(b.trail) > 6:
                            b.trail = b.trail[-6:]
                        tick_events.append({"kind": "bounce", "x": round(b.x, 1), "y": round(b.y, 1)})
                        rem_dt -= wall_t / spd
                    else:
                        b.alive = False
                        break
                else:
                    rem_dt = 0.0

        # Credit dodged bullets when bullets expire or move past closest approach
        surviving_bullets: list[Bullet] = []
        for b in self.bullets:
            if b.alive:
                surviving_bullets.append(b)
            else:
                for tid, min_d in b.closest_dist.items():
                    if hit_r < min_d <= DODGE_NEAR_MISS_RADIUS:
                        self.tanks[tid].bullets_dodged += 1
        self.bullets = surviving_bullets

        # 4. Poison storm ring damage
        s_rad = self.storm_radius
        for tank in self.tanks:
            if not tank.alive:
                continue
            dist_c = math.hypot(tank.x - CENTER_X, tank.y - CENTER_Y)
            if dist_c > s_rad:
                tank.storm_timer += DT
                if tank.storm_timer >= STORM_TICK_INTERVAL:
                    tank.storm_timer -= STORM_TICK_INTERVAL
                    tank.hp -= 1
                    tank.storm_damage_taken += 1
                    tick_events.append({"kind": "storm_hit", "x": round(tank.x, 1), "y": round(tank.y, 1), "target": tank.tank_id})
                    if tank.hp <= 0:
                        tank.hp = 0
                        tank.alive = False
                        tick_events.append({"kind": "kill", "x": round(tank.x, 1), "y": round(tank.y, 1), "victim": tank.tank_id, "killer": -1})
            else:
                tank.storm_timer = max(0.0, tank.storm_timer - DT * 0.5)

        # 5. Termination check
        alive_now = self.alive_tanks()
        if len(alive_now) <= 1 or self.tick >= MAX_TICKS:
            self.done = True
            if len(alive_now) == 1:
                self.winner_id = alive_now[0].tank_id
            elif len(alive_now) > 1:
                # Tiebreaker: HP -> damage_dealt -> closer to storm center
                ranked = sorted(
                    alive_now,
                    key=lambda t: (t.hp, t.damage_dealt, -math.hypot(t.x - CENTER_X, t.y - CENTER_Y)),
                    reverse=True,
                )
                if ranked[0].hp > ranked[1].hp or ranked[0].damage_dealt > ranked[1].damage_dealt:
                    self.winner_id = ranked[0].tank_id
                else:
                    self.winner_id = None  # True draw
            else:
                self.winner_id = None  # Simultaneous KO draw

        self.events.extend(tick_events)
        return tick_events

    def snapshot_frame(self, tick_events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Compact JSON-serializable frame snapshot for the 60FPS HTML5 replay viewer."""
        return {
            "t": self.tick,
            "sr": round(self.storm_radius, 1),
            "tk": [
                [
                    round(t.x, 1),
                    round(t.y, 1),
                    round(t.aim_angle, 3),
                    int(t.hp),
                    1 if t.alive else 0,
                    round(t.cooldown / FIRE_COOLDOWN, 2),
                ]
                for t in self.tanks
            ],
            "bl": [
                [
                    b.owner_id,
                    round(b.x, 1),
                    round(b.y, 1),
                    b.bounces,
                    b.trail[-3:],
                ]
                for b in self.bullets
            ],
            "ev": tick_events or [],
        }
