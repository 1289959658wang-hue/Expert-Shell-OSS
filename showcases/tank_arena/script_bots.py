"""4 Strong, Distinct LLM-Style Rule Script Bots ("大模型脚本 电子斗蛐蛐").

Inspired by real Bilibili AI Tank Battle & open-source ricochet-tank algorithms
(`Ricochet-Tanks-RL`, `TOKRACE`):
  1. `deepseek_kite_script`: Classic potential-field bullet repulsion + kiting range
     control + iterative lead targeting.
  2. `claude_ricochet_script`: Geometric mirror-reflection 1-bounce bank-shot sniper +
     interior cover anchoring + perpendicular threat sidestep.
  3. `gpt_ambush_script`: Storm-center territorial controller + disciplined high-accuracy
     shots + anti-pinch spacing.
  4. `kimi_rusher_script`: High-tempo aggressive lead-aim pursuer + sinusoidal strafe +
     2-bounce reactive sidestep.

Each script implements its own authentic algorithm & tactical trade-offs (NOT clones of
a single omniscient oracle!). They serve BOTH as Stage 1 Distillation Teachers (winning
trajectories harvested directly from script battles) AND as fair tournament opponents.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .arena import (
    ARENA_H,
    ARENA_W,
    BULLET_RADIUS,
    CENTER_X,
    CENTER_Y,
    TANK_RADIUS,
    Tank,
    TankArena,
    has_line_of_sight,
    raycast_walls,
    solve_lead_aim,
)


def _norm2(x: float, y: float) -> tuple[float, float, float]:
    n = math.hypot(x, y)
    if n < 1e-6:
        return 0.0, 0.0, 0.0
    return x / n, y / n, n


def _wall_repulsion(tank: Tank, arena: TankArena, margin: float = 52.0) -> tuple[float, float]:
    fx, fy = 0.0, 0.0
    if tank.x < margin:
        fx += ((margin - tank.x) / margin) ** 1.5
    if ARENA_W - tank.x < margin:
        fx -= ((margin - (ARENA_W - tank.x)) / margin) ** 1.5
    if tank.y < margin:
        fy += ((margin - tank.y) / margin) ** 1.5
    if ARENA_H - tank.y < margin:
        fy -= ((margin - (ARENA_H - tank.y)) / margin) ** 1.5

    for w in arena.walls:
        cx = max(w.x0, min(w.x1, tank.x))
        cy = max(w.y0, min(w.y1, tank.y))
        dx = tank.x - cx
        dy = tank.y - cy
        d = math.hypot(dx, dy)
        if 1e-4 < d < margin:
            w_push = ((margin - d) / margin) ** 1.6
            fx += (dx / d) * w_push * 1.35
            fy += (dy / d) * w_push * 1.35
    return fx, fy


def _storm_pull(tank: Tank, arena: TankArena, buffer: float = 54.0) -> tuple[float, float]:
    dx = CENTER_X - tank.x
    dy = CENTER_Y - tank.y
    dist = math.hypot(dx, dy)
    safe_r = arena.storm_radius - buffer
    if dist <= safe_r or dist < 1e-4:
        return 0.0, 0.0
    strength = min(2.4, (dist - safe_r) / 38.0 + 0.70)
    return (dx / dist) * strength, (dy / dist) * strength


def _nearest_enemy(tank_id: int, arena: TankArena) -> Tank | None:
    me = arena.tanks[tank_id]
    enemies = [t for t in arena.tanks if t.alive and t.tank_id != tank_id]
    if not enemies:
        return None
    return min(enemies, key=lambda e: (e.x - me.x) ** 2 + (e.y - me.y) ** 2)


def _aim_alignment_deg(tank: Tank, aim_ux: float, aim_uy: float) -> float:
    dot = max(-1.0, min(1.0, math.cos(tank.aim_angle) * aim_ux + math.sin(tank.aim_angle) * aim_uy))
    return math.degrees(math.acos(dot))


def _clear_wall_score(
    x: float, y: float, dx: float, dy: float, arena: TankArena, check_dist: float = 60.0
) -> float:
    ux, uy, n = _norm2(dx, dy)
    if n < 1e-5:
        return 0.0
    hit_d, _, _ = raycast_walls(x, y, ux, uy, arena.walls, max_dist=check_dist, pad=TANK_RADIUS + 2.0)
    return hit_d / check_dist


def _perpendicular_dodge(
    me: Tank,
    tank_id: int,
    arena: TankArena,
    *,
    horizon_s: float,
    urg_threshold: float,
    tie_break_sign: float,
    choice_cache: dict[int, float],
    check_walls: bool = True,
) -> tuple[float, float, float]:
    """Perpendicular bullet escape solver using cached 2-bounce reflection threat tracking."""
    best_urg = 0.0
    best_bid = -1
    best_info: dict[str, float] | None = None
    active_ids: set[int] = set()

    for b in arena.bullets:
        if not b.alive or b.owner_id == tank_id:
            continue
        active_ids.add(b.bullet_id)
        info = arena.get_cached_threat(b, me, horizon_s=horizon_s)
        if info["urgency"] > urg_threshold and info["urgency"] > best_urg:
            best_urg = info["urgency"]
            best_bid = b.bullet_id
            best_info = info

    for bid in list(choice_cache.keys()):
        if bid not in active_ids:
            del choice_cache[bid]

    if best_info is None:
        return 0.0, 0.0, 0.0

    bux, buy, _ = _norm2(best_info["seg_vx"], best_info["seg_vy"])
    nlx, nly = -buy, bux

    if abs(best_info["d_perp"]) < 9.5:
        if best_bid not in choice_cache:
            choice_cache[best_bid] = 1.0 if tie_break_sign >= 0.0 else -1.0
        side = choice_cache[best_bid]
    else:
        side = 1.0 if best_info["d_perp"] >= 0.0 else -1.0

    if check_walls:
        chosen_c = _clear_wall_score(me.x, me.y, nlx * side, nly * side, arena, check_dist=52.0)
        other_c = _clear_wall_score(me.x, me.y, -nlx * side, -nly * side, arena, check_dist=52.0)
        if chosen_c < 0.32 and other_c > 0.65:
            side = -side

    return nlx * side, nly * side, best_urg


# ---------------------------------------------------------------------------
# 1. DeepSeek-Style Script Bot: Potential-Field Bullet Dodger & Kiter
# ---------------------------------------------------------------------------
class DeepSeekKiteScript:
    """DeepSeek-style potential-field kiter: additive bullet/wall fields + kiting spring + lead aim."""

    name = "deepseek_kite_script"
    kind = "script"

    def __init__(self, seed: int = 0) -> None:
        self.reset(seed)

    def reset(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed) + 101)
        self.strafe_dir = 1.0 if bool(self.rng.integers(0, 2)) else -1.0
        self.flip_timer = int(self.rng.integers(0, 40))
        self.choice_cache: dict[int, float] = {}

    def act(self, tank_id: int, arena: TankArena) -> dict[str, Any]:
        me = arena.tanks[tank_id]
        enemy = _nearest_enemy(tank_id, arena)
        if enemy is None:
            return {"vx": 0.0, "vy": 0.0, "aim_cos": 1.0, "aim_sin": 0.0, "fire": False}

        self.flip_timer += 1
        if self.flip_timer >= 80:
            self.flip_timer = 0
            self.strafe_dir = -self.strafe_dir

        fx, fy = _wall_repulsion(me, arena, margin=52.0)
        sx, sy = _storm_pull(me, arena, buffer=55.0)
        fx += sx * 1.55
        fy += sy * 1.55

        # Kiting spring around 265px + tangent strafe
        ex, ey, edist = _norm2(enemy.x - me.x, enemy.y - me.y)
        px, py = -ey * self.strafe_dir, ex * self.strafe_dir
        if edist < 220.0:
            fx -= ex * 1.0
            fy -= ey * 1.0
        elif edist > 325.0:
            fx += ex * 0.85
            fy += ey * 0.85
        if _clear_wall_score(me.x, me.y, px, py, arena, check_dist=50.0) < 0.40:
            self.strafe_dir = -self.strafe_dir
            px, py = -px, -py
        fx += px * 0.85
        fy += py * 0.85

        # Additive potential-field bullet repulsion (horizon 0.68s)
        ev_x, ev_y, top_urg = _perpendicular_dodge(
            me, tank_id, arena, horizon_s=0.68, urg_threshold=0.30,
            tie_break_sign=self.strafe_dir, choice_cache=self.choice_cache, check_walls=True,
        )
        if top_urg > 0.30:
            fx += ev_x * (top_urg * 2.55)
            fy += ev_y * (top_urg * 2.55)

        vx, vy, _ = _norm2(fx, fy)

        l_ux, l_uy, l_t = solve_lead_aim(me.x, me.y, enemy.x, enemy.y, enemy.vx, enemy.vy)
        lead_px = max(TANK_RADIUS, min(ARENA_W - TANK_RADIUS, enemy.x + enemy.vx * l_t))
        lead_py = max(TANK_RADIUS, min(ARENA_H - TANK_RADIUS, enemy.y + enemy.vy * l_t))
        lead_ok = has_line_of_sight(me.x, me.y, lead_px, lead_py, arena.walls, pad=BULLET_RADIUS)
        direct_ok = has_line_of_sight(me.x, me.y, enemy.x, enemy.y, arena.walls, pad=BULLET_RADIUS)

        if lead_ok:
            aim_x, aim_y = l_ux, l_uy
            fire = _aim_alignment_deg(me, aim_x, aim_y) < 7.0
        elif direct_ok:
            aim_x, aim_y = ex, ey
            fire = _aim_alignment_deg(me, aim_x, aim_y) < 7.0
        else:
            ric_ok, rux, ruy, rlen = arena.get_cached_ricochet(tank_id, enemy.tank_id)
            if ric_ok and rlen < 720.0:
                aim_x, aim_y = rux, ruy
                fire = _aim_alignment_deg(me, aim_x, aim_y) < 5.5
            else:
                aim_x, aim_y = l_ux, l_uy
                fire = False

        return {"vx": vx, "vy": vy, "aim_cos": aim_x, "aim_sin": aim_y, "fire": fire}


# ---------------------------------------------------------------------------
# 2. Claude-Style Script Bot: Geometric Ricochet Sniper + Cover Hugger
# ---------------------------------------------------------------------------
class ClaudeRicochetScript:
    """Claude-style geometric mirror-reflection bank-shot sniper using interior cover."""

    name = "claude_ricochet_script"
    kind = "script"

    def __init__(self, seed: int = 0) -> None:
        self.reset(seed)

    def reset(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed) + 202)
        self.orbit_sign = 1.0 if bool(self.rng.integers(0, 2)) else -1.0
        self.tick_i = 0
        self.choice_cache: dict[int, float] = {}

    def act(self, tank_id: int, arena: TankArena) -> dict[str, Any]:
        me = arena.tanks[tank_id]
        enemy = _nearest_enemy(tank_id, arena)
        if enemy is None:
            return {"vx": 0.0, "vy": 0.0, "aim_cos": 1.0, "aim_sin": 0.0, "fire": False}

        self.tick_i += 1
        if self.tick_i % 105 == 0:
            self.orbit_sign = -self.orbit_sign

        ev_x, ev_y, top_urg = _perpendicular_dodge(
            me, tank_id, arena, horizon_s=0.64, urg_threshold=0.34,
            tie_break_sign=self.orbit_sign, choice_cache=self.choice_cache, check_walls=True,
        )

        wx, wy = _wall_repulsion(me, arena, margin=42.0)
        sx, sy = _storm_pull(me, arena, buffer=52.0)

        if top_urg > 0.42:
            fx = ev_x * 2.5 + wx * 0.45 + sx * 0.6
            fy = ev_y * 2.5 + wy * 0.45 + sy * 0.6
        else:
            fx = wx + sx * 1.65 + ev_x * top_urg * 1.8
            fy = wy + sy * 1.65 + ev_y * top_urg * 1.8
            best_anchor = None
            best_score = 1e9
            for w in arena.walls:
                wcx = 0.5 * (w.x0 + w.x1)
                wcy = 0.5 * (w.y0 + w.y1)
                if math.hypot(wcx - CENTER_X, wcy - CENTER_Y) > arena.storm_radius - 58.0:
                    continue
                awx, awy, _ = _norm2(wcx - enemy.x, wcy - enemy.y)
                ax_p = max(55.0, min(ARENA_W - 55.0, wcx + awx * 58.0))
                ay_p = max(55.0, min(ARENA_H - 55.0, wcy + awy * 58.0))
                sc = math.hypot(ax_p - me.x, ay_p - me.y)
                if sc < best_score:
                    best_score = sc
                    best_anchor = (ax_p, ay_p)

            ex, ey, _ = _norm2(enemy.x - me.x, enemy.y - me.y)
            if best_anchor is not None and best_score > 34.0:
                ax, ay, _ = _norm2(best_anchor[0] - me.x, best_anchor[1] - me.y)
                fx += ax * 1.15
                fy += ay * 1.15
            else:
                fx += -ey * self.orbit_sign * 0.72
                fy += ex * self.orbit_sign * 0.72

        vx, vy, _ = _norm2(fx, fy)

        l_ux, l_uy, l_t = solve_lead_aim(me.x, me.y, enemy.x, enemy.y, enemy.vx, enemy.vy)
        lead_px = max(TANK_RADIUS, min(ARENA_W - TANK_RADIUS, enemy.x + enemy.vx * l_t))
        lead_py = max(TANK_RADIUS, min(ARENA_H - TANK_RADIUS, enemy.y + enemy.vy * l_t))
        lead_ok = has_line_of_sight(me.x, me.y, lead_px, lead_py, arena.walls, pad=BULLET_RADIUS)

        if lead_ok:
            aim_x, aim_y = l_ux, l_uy
            fire = _aim_alignment_deg(me, aim_x, aim_y) < 5.5
        else:
            ric_ok, rux, ruy, ric_len = arena.get_cached_ricochet(tank_id, enemy.tank_id)
            if ric_ok and ric_len < 850.0:
                aim_x, aim_y = rux, ruy
                fire = _aim_alignment_deg(me, aim_x, aim_y) < 4.5
            else:
                aim_x, aim_y = l_ux, l_uy
                fire = False

        return {"vx": vx, "vy": vy, "aim_cos": aim_x, "aim_sin": aim_y, "fire": fire}


# ---------------------------------------------------------------------------
# 3. GPT-Style Script Bot: Storm-Center Control Camper + Selective Sniper
# ---------------------------------------------------------------------------
class GPTAmbushScript:
    """GPT-style storm-center controller with anti-pinch spacing & selective high-EV shots."""

    name = "gpt_ambush_script"
    kind = "script"

    def __init__(self, seed: int = 0) -> None:
        self.reset(seed)

    def reset(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed) + 303)
        self.phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.dir_sign = 1.0 if bool(self.rng.integers(0, 2)) else -1.0
        self.choice_cache: dict[int, float] = {}

    def act(self, tank_id: int, arena: TankArena) -> dict[str, Any]:
        me = arena.tanks[tank_id]
        enemy = _nearest_enemy(tank_id, arena)
        if enemy is None:
            return {"vx": 0.0, "vy": 0.0, "aim_cos": 1.0, "aim_sin": 0.0, "fire": False}

        self.phase += 0.020 * self.dir_sign
        ev_x, ev_y, top_urg = _perpendicular_dodge(
            me, tank_id, arena, horizon_s=0.66, urg_threshold=0.33,
            tie_break_sign=math.sin(self.phase), choice_cache=self.choice_cache, check_walls=True,
        )

        wx, wy = _wall_repulsion(me, arena, margin=48.0)
        sx, sy = _storm_pull(me, arena, buffer=68.0)

        if top_urg > 0.44:
            fx = ev_x * 2.55 + wx * 0.45 + sx * 0.6
            fy = ev_y * 2.55 + wy * 0.45 + sy * 0.6
        else:
            fx = wx + sx * 1.80 + ev_x * top_urg * 1.9
            fy = wy + sy * 1.80 + ev_y * top_urg * 1.9
            orbit_r = min(125.0, max(38.0, arena.storm_radius * 0.44))
            ex_c, ey_c, _ = _norm2(CENTER_X - enemy.x, CENTER_Y - enemy.y)
            tx = CENTER_X + (ex_c * 0.62 + math.cos(self.phase) * 0.38) * orbit_r
            ty = CENTER_Y + (ey_c * 0.62 + math.sin(self.phase) * 0.38) * orbit_r
            dx_t, dy_t, dist_t = _norm2(tx - me.x, ty - me.y)
            if dist_t > 20.0:
                fx += dx_t * 1.15
                fy += dy_t * 1.15

        vx, vy, _ = _norm2(fx, fy)

        edist = math.hypot(enemy.x - me.x, enemy.y - me.y)
        l_ux, l_uy, l_t = solve_lead_aim(me.x, me.y, enemy.x, enemy.y, enemy.vx, enemy.vy)
        lead_px = max(TANK_RADIUS, min(ARENA_W - TANK_RADIUS, enemy.x + enemy.vx * l_t))
        lead_py = max(TANK_RADIUS, min(ARENA_H - TANK_RADIUS, enemy.y + enemy.vy * l_t))
        lead_ok = has_line_of_sight(me.x, me.y, lead_px, lead_py, arena.walls, pad=BULLET_RADIUS)
        direct_ok = has_line_of_sight(me.x, me.y, enemy.x, enemy.y, arena.walls, pad=BULLET_RADIUS)

        if lead_ok and edist < 530.0:
            aim_x, aim_y = l_ux, l_uy
            fire = _aim_alignment_deg(me, aim_x, aim_y) < 5.0
        elif direct_ok and edist < 510.0:
            aim_x, aim_y, _ = _norm2(enemy.x - me.x, enemy.y - me.y)
            fire = _aim_alignment_deg(me, aim_x, aim_y) < 5.0
        else:
            ric_ok, rux, ruy, rlen = arena.get_cached_ricochet(tank_id, enemy.tank_id)
            if ric_ok and rlen < 660.0:
                aim_x, aim_y = rux, ruy
                fire = _aim_alignment_deg(me, aim_x, aim_y) < 4.5
            else:
                aim_x, aim_y = l_ux, l_uy
                fire = False

        return {"vx": vx, "vy": vy, "aim_cos": aim_x, "aim_sin": aim_y, "fire": fire}


# ---------------------------------------------------------------------------
# 4. Kimi-Style Script Bot: Aggressive Lead-Aim Pursuer + Tempo Strafe
# ---------------------------------------------------------------------------
class KimiRusherScript:
    """Kimi-style high-tempo aggressive pursuer with sinusoidal strafe & flanking."""

    name = "kimi_rusher_script"
    kind = "script"

    def __init__(self, seed: int = 0) -> None:
        self.reset(seed)

    def reset(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed) + 404)
        self.t_step = int(self.rng.integers(0, 120))
        self.choice_cache: dict[int, float] = {}

    def act(self, tank_id: int, arena: TankArena) -> dict[str, Any]:
        me = arena.tanks[tank_id]
        enemy = _nearest_enemy(tank_id, arena)
        if enemy is None:
            return {"vx": 0.0, "vy": 0.0, "aim_cos": 1.0, "aim_sin": 0.0, "fire": False}

        self.t_step += 1
        strafe = math.sin(self.t_step * 0.072)

        ev_x, ev_y, top_urg = _perpendicular_dodge(
            me, tank_id, arena, horizon_s=0.60, urg_threshold=0.36,
            tie_break_sign=strafe, choice_cache=self.choice_cache, check_walls=True,
        )

        wx, wy = _wall_repulsion(me, arena, margin=46.0)
        sx, sy = _storm_pull(me, arena, buffer=48.0)

        if top_urg > 0.45:
            fx = ev_x * 2.6 + wx * 0.4 + sx * 0.55
            fy = ev_y * 2.6 + wy * 0.4 + sy * 0.55
        else:
            fx = wx + sx * 1.55 + ev_x * top_urg * 1.8
            fy = wy + sy * 1.55 + ev_y * top_urg * 1.8
            ex, ey, edist = _norm2(enemy.x - me.x, enemy.y - me.y)
            px, py = -ey, ex

            direct_los = has_line_of_sight(me.x, me.y, enemy.x, enemy.y, arena.walls, pad=BULLET_RADIUS)
            if not direct_los:
                lc = _clear_wall_score(me.x, me.y, px, py, arena, check_dist=85.0)
                rc = _clear_wall_score(me.x, me.y, -px, -py, arena, check_dist=85.0)
                flank = 1.0 if lc >= rc else -1.0
                fx += ex * 0.85 + px * flank * 1.05
                fy += ey * 0.85 + py * flank * 1.05
            else:
                if edist > 180.0:
                    fx += ex * 1.18
                    fy += ey * 1.18
                elif edist < 120.0:
                    fx -= ex * 0.65
                    fy -= ey * 0.65
                fx += px * strafe * 0.95
                fy += py * strafe * 0.95

        vx, vy, _ = _norm2(fx, fy)

        l_ux, l_uy, l_t = solve_lead_aim(me.x, me.y, enemy.x, enemy.y, enemy.vx, enemy.vy)
        lead_px = max(TANK_RADIUS, min(ARENA_W - TANK_RADIUS, enemy.x + enemy.vx * l_t))
        lead_py = max(TANK_RADIUS, min(ARENA_H - TANK_RADIUS, enemy.y + enemy.vy * l_t))
        lead_ok = has_line_of_sight(me.x, me.y, lead_px, lead_py, arena.walls, pad=BULLET_RADIUS)
        direct_ok = has_line_of_sight(me.x, me.y, enemy.x, enemy.y, arena.walls, pad=BULLET_RADIUS)

        if lead_ok:
            aim_x, aim_y = l_ux, l_uy
            fire = _aim_alignment_deg(me, aim_x, aim_y) < 7.5
        elif direct_ok:
            aim_x, aim_y, _ = _norm2(enemy.x - me.x, enemy.y - me.y)
            fire = _aim_alignment_deg(me, aim_x, aim_y) < 7.5
        else:
            ric_ok, rux, ruy, rlen = arena.get_cached_ricochet(tank_id, enemy.tank_id)
            if ric_ok and rlen < 760.0:
                aim_x, aim_y = rux, ruy
                fire = _aim_alignment_deg(me, aim_x, aim_y) < 6.0
            else:
                aim_x, aim_y = l_ux, l_uy
                fire = False

        return {"vx": vx, "vy": vy, "aim_cos": aim_x, "aim_sin": aim_y, "fire": fire}


SCRIPT_BOT_NAMES: list[str] = [
    "deepseek_kite_script",
    "claude_ricochet_script",
    "gpt_ambush_script",
    "kimi_rusher_script",
]


def make_script_bot(name: str, seed: int = 0) -> Any:
    registry = {
        "deepseek_kite_script": DeepSeekKiteScript,
        "claude_ricochet_script": ClaudeRicochetScript,
        "gpt_ambush_script": GPTAmbushScript,
        "kimi_rusher_script": KimiRusherScript,
    }
    if name not in registry:
        raise KeyError(f"Unknown script bot: {name!r}")
    return registry[name](seed=seed)
