"""Minimalist Pure-Arena 60FPS MP4 Recorder & Minimalist Replay Regenerator.

Renders ONLY the core `800×600` Tank Trouble arena (pure `#FFFFFF` background,
crisp `#3A3A3A` outer frame & rounded interior cover walls, solid colorful vector
tanks with centered circular turret & barrel, razor-sharp anti-aliased floating
black tank names, and pure solid `#111111` circular bullets) — ZERO headers,
ZERO footers, ZERO HUD bars, ZERO sidebars, ZERO watermarks!

Reuses already-trained zero-PyTorch ONNX artifacts in `artifacts/showcases/tank_arena/`
(no retraining required) and pipes exact analytical-SDF anti-aliased frames directly
into `ffmpeg` (`libx264 -pix_fmt yuv420p -crf 16 -movflags +faststart`).
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from showcases.tank_arena.arena import ARENA_H, ARENA_W, TankArena, Wall
from showcases.tank_arena.neural_agent import OnnxTankAgent
from showcases.tank_arena.replay_builder import (
    build_replay_html,
    resolve_minimal_tank_style,
)
from showcases.tank_arena.run_showcase import (
    ARTIFACTS_DIR,
    SHOWCASE_DIR,
    _record_dodge_showcase_replay,
    play_match,
)
from showcases.tank_arena.script_bots import make_script_bot

W = int(ARENA_W)  # 800
H = int(ARENA_H)  # 600
BORDER_W = 8.0

WALL_RGB = np.array([0x3A, 0x3A, 0x3A], dtype=np.float32)
OUTLINE_RGB = np.array([0x22, 0x22, 0x22], dtype=np.float32)
BULLET_RGB = np.array([0x11, 0x11, 0x11], dtype=np.float32)
STORM_RGB = np.array([0xCB, 0xD5, 0xE1], dtype=np.float32)


def _hex_to_rgb(hex_col: str) -> np.ndarray:
    h = hex_col.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32)


def _norm_angle_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def _sd_rounded_box(px: np.ndarray, py: np.ndarray, bx: float, by: float, r: float) -> np.ndarray:
    """Exact 2D signed distance field for an axis-aligned rounded box centered at origin."""
    qx = np.abs(px) - (bx - r)
    qy = np.abs(py) - (by - r)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - r


def _render_label_sprite_ffmpeg(label: str) -> tuple[np.ndarray, np.ndarray]:
    """Pre-render one crisp 2×-supersampled transparent floating black label sprite via ffmpeg.

    Renders `#111111` text on pure `#FFFFFF` (zero opaque-black alpha bug!), extracts exact
    anti-aliased glyph ink opacity, and adds a subtle 1.5px pure-white halo for legibility over
    dark walls while remaining 100% transparent on the white arena.
    """
    font_candidates = [
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    font_path = next((p for p in font_candidates if Path(p).exists()), font_candidates[0])
    ff_font = font_path.replace(":", r"\:")
    ff_text = label.replace(":", r"\:").replace("'", r"\'")

    w_hi, h_hi = 360, 64
    w_lo, h_lo = w_hi // 2, h_hi // 2
    vf = (
        f"drawtext=fontfile='{ff_font}':text='{ff_text}':fontsize=26:"
        f"fontcolor=0x111111:x=(w-text_w)/2:y=(h-text_h)/2,"
        f"scale={w_lo}:{h_lo}:flags=lanczos"
    )
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=white:s={w_hi}x{h_hi}:r=1:d=1",
        "-frames:v",
        "1",
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h_lo, w_lo, 3).astype(np.float32)
    gray = arr.mean(axis=2)
    # Exact ink coverage: 0.0 on pure white (255), 1.0 on solid #111111 (17)
    ink = np.clip((255.0 - gray) / (255.0 - 17.0), 0.0, 1.0)
    # Subtle 1px pure-white halo strictly around glyphs (invisible on white bg, crisp over dark walls)
    halo = np.clip(maximum_filter(ink, size=3) * 0.90, 0.0, 1.0)
    out_alpha = np.maximum(ink, halo)

    # Trim tightly to non-zero alpha bounding box
    nz_y = np.where(out_alpha.max(axis=1) > 0.02)[0]
    nz_x = np.where(out_alpha.max(axis=0) > 0.02)[0]
    if len(nz_y) > 0 and len(nz_x) > 0:
        y0, y1 = max(0, int(nz_y[0]) - 1), min(h_lo, int(nz_y[-1]) + 2)
        x0, x1 = max(0, int(nz_x[0]) - 1), min(w_lo, int(nz_x[-1]) + 2)
        ink = ink[y0:y1, x0:x1]
        out_alpha = out_alpha[y0:y1, x0:x1]

    # Blend pure black ink (#111111) over white halo (#FFFFFF) inside the non-zero alpha region
    ink_ratio = np.where(out_alpha > 1e-4, ink / np.maximum(out_alpha, 1e-4), 0.0)[..., None]
    rgb = (255.0 * (1.0 - ink_ratio) + 17.0 * ink_ratio).astype(np.float32)
    return rgb, out_alpha[..., None].astype(np.float32)


def _render_static_arena_bg(walls: list[list[float]]) -> np.ndarray:
    """Pre-render pure `#FFFFFF` arena with crisp `#3A3A3A` border & analytical-SDF rounded walls."""
    bg = np.full((H, W, 3), 255.0, dtype=np.float32)

    # Outer dark-charcoal perimeter frame
    bw = int(BORDER_W)
    bg[:bw, :, :] = WALL_RGB
    bg[H - bw :, :, :] = WALL_RGB
    bg[:, :bw, :] = WALL_RGB
    bg[:, W - bw :, :] = WALL_RGB

    # Interior rounded cover walls (analytical SDF AA per wall bbox)
    for x0, y0, x1, y1 in walls:
        ix0 = max(0, int(math.floor(x0)) - 2)
        iy0 = max(0, int(math.floor(y0)) - 2)
        ix1 = min(W, int(math.ceil(x1)) + 2)
        iy1 = min(H, int(math.ceil(y1)) + 2)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        hx = 0.5 * (x1 - x0)
        hy = 0.5 * (y1 - y0)
        xs = np.arange(ix0, ix1, dtype=np.float32) + 0.5 - cx
        ys = np.arange(iy0, iy1, dtype=np.float32) + 0.5 - cy
        gx, gy = np.meshgrid(xs, ys)
        sdf = _sd_rounded_box(gx, gy, hx, hy, min(3.0, hx, hy))
        cov = np.clip(0.5 - sdf, 0.0, 1.0)[..., None]
        patch = bg[iy0:iy1, ix0:ix1]
        bg[iy0:iy1, ix0:ix1] = patch * (1.0 - cov) + WALL_RGB * cov

    return bg


def _composite_sdf_layer(
    patch: np.ndarray,
    sdf: np.ndarray,
    fill_rgb: np.ndarray,
    stroke_rgb: np.ndarray,
    stroke_w: float = 1.8,
) -> None:
    """Blend an anti-aliased filled + outlined SDF shape in-place onto ``patch``."""
    outer_cov = np.clip(0.5 - sdf, 0.0, 1.0)
    if float(outer_cov.max()) <= 1e-4:
        return
    inner_cov = np.clip(0.5 - (sdf + stroke_w), 0.0, 1.0)
    # Mix fill vs stroke inside the silhouette
    mix_fill = inner_cov[..., None]
    shape_rgb = stroke_rgb * (1.0 - mix_fill) + fill_rgb * mix_fill
    a = outer_cov[..., None]
    patch[:] = patch * (1.0 - a) + shape_rgb * a


def _draw_tank_sdf(
    canvas: np.ndarray,
    x: float,
    y: float,
    body_ang: float,
    aim_ang: float,
    color_rgb: np.ndarray,
    flash: int,
) -> None:
    """Draw a razor-sharp classic Tank Trouble sprite at ``(x, y)`` using exact local SDFs."""
    half = 28
    ix0 = max(0, int(math.floor(x)) - half)
    iy0 = max(0, int(math.floor(y)) - half)
    ix1 = min(W, int(math.ceil(x)) + half)
    iy1 = min(H, int(math.ceil(y)) + half)
    if ix1 <= ix0 or iy1 <= iy0:
        return

    patch = canvas[iy0:iy1, ix0:ix1]
    xs = np.arange(ix0, ix1, dtype=np.float32) + 0.5 - x
    ys = np.arange(iy0, iy1, dtype=np.float32) + 0.5 - y
    gx, gy = np.meshgrid(xs, ys)

    fill_col = np.array([255.0, 255.0, 255.0], dtype=np.float32) if flash > 0 else color_rgb

    # 1. Rectangular chassis rotated by body heading
    cb, sb = math.cos(-body_ang), math.sin(-body_ang)
    bx = gx * cb - gy * sb
    by = gx * sb + gy * cb
    sdf_body = _sd_rounded_box(bx, by, 14.5, 11.5, 3.5)
    _composite_sdf_layer(patch, sdf_body, fill_col, OUTLINE_RGB, stroke_w=1.8)

    # 2. Gun barrel rotated by aim angle (centered at +11.75 along barrel axis)
    ca, sa = math.cos(-aim_ang), math.sin(-aim_ang)
    ax = gx * ca - gy * sa
    ay = gx * sa + gy * ca
    sdf_bar = _sd_rounded_box(ax - 11.75, ay, 8.75, 3.3, 1.3)
    _composite_sdf_layer(patch, sdf_bar, fill_col, OUTLINE_RGB, stroke_w=1.8)

    # 3. Centered circular turret cap over barrel root
    sdf_tur = np.hypot(gx, gy) - 7.6
    _composite_sdf_layer(patch, sdf_tur, fill_col, OUTLINE_RGB, stroke_w=1.8)


def _draw_circle_aa(
    canvas: np.ndarray,
    x: float,
    y: float,
    radius: float,
    rgb: np.ndarray,
    alpha_scale: float = 1.0,
) -> None:
    """Draw a crisp anti-aliased solid circle at ``(x, y)``."""
    pad = int(math.ceil(radius)) + 2
    ix0 = max(0, int(math.floor(x)) - pad)
    iy0 = max(0, int(math.floor(y)) - pad)
    ix1 = min(W, int(math.ceil(x)) + pad)
    iy1 = min(H, int(math.ceil(y)) + pad)
    if ix1 <= ix0 or iy1 <= iy0:
        return
    xs = np.arange(ix0, ix1, dtype=np.float32) + 0.5 - x
    ys = np.arange(iy0, iy1, dtype=np.float32) + 0.5 - y
    gx, gy = np.meshgrid(xs, ys)
    cov = np.clip(0.5 - (np.hypot(gx, gy) - radius), 0.0, 1.0) * alpha_scale
    a = cov[..., None]
    patch = canvas[iy0:iy1, ix0:ix1]
    patch[:] = patch * (1.0 - a) + rgb * a


def _draw_dashed_storm_ring(canvas: np.ndarray, radius: float) -> None:
    """Draw a subtle minimal light-gray dashed circle ONLY if storm has begun shrinking (<505px)."""
    if radius >= 505.0 or radius <= 10.0:
        return
    # Evaluate narrow ring band around radius using precomputed center
    ys = np.arange(H, dtype=np.float32) + 0.5 - 300.0
    xs = np.arange(W, dtype=np.float32) + 0.5 - 400.0
    gx, gy = np.meshgrid(xs, ys)
    dist = np.hypot(gx, gy)
    band = np.abs(dist - radius)
    mask = band < 1.8
    if not np.any(mask):
        return
    ang = np.arctan2(gy[mask], gx[mask])
    arc = ang * radius
    dash_on = (np.mod(arc, 14.0) < 7.5).astype(np.float32)
    cov = np.clip(1.2 - band[mask], 0.0, 1.0) * dash_on * 0.85
    c = cov[:, None]
    canvas[mask] = canvas[mask] * (1.0 - c) + STORM_RGB * c


def _blit_label(
    canvas: np.ndarray,
    x: float,
    y: float,
    rgb: np.ndarray,
    alpha: np.ndarray,
) -> None:
    """Blit crisp pre-rendered floating tank label centered directly above ``(x, y)`` (or below if near top wall)."""
    lh, lw = rgb.shape[:2]
    cx = max(lw * 0.5 + BORDER_W + 4.0, min(W - lw * 0.5 - BORDER_W - 4.0, x))
    if y < 44.0:
        y0 = int(round(y + 19.0))
    else:
        y0 = int(round(y - 19.0 - lh))
    x0 = int(round(cx - lw * 0.5))
    x1 = x0 + lw
    y1 = y0 + lh

    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    dx1 = min(W, x1)
    dy1 = min(H, y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sx1 = sx0 + (dx1 - dx0)
    sy1 = sy0 + (dy1 - dy0)
    a = alpha[sy0:sy1, sx0:sx1]
    patch = canvas[dy0:dy1, dx0:dx1]
    patch[:] = patch * (1.0 - a) + rgb[sy0:sy1, sx0:sx1] * a


def _select_exciting_1v1_match(
    rl_dir: Path,
    script_name: str,
    title: str,
    seed_start: int,
    n_candidates: int = 12,
) -> dict[str, Any]:
    """Pick an exciting, crisp, decisive 1v1 highlight where ExpertShell-RL battles a script bot."""
    best_rep: dict[str, Any] | None = None
    best_score = -1e9
    for k in range(n_candidates):
        s = seed_start + k
        lay = k % 4
        ag = OnnxTankAgent("tank_v3_looped_mdn_rl", rl_dir, cpu_threads=1)
        bot = make_script_bot(script_name, seed=s * 17 + 5)
        res = play_match(
            [ag, bot],
            layout_id=lay,
            seed=s,
            record_replay=True,
            replay_meta={"title": title},
        )
        dur = res["duration_s"]
        rl_won = (res["winner_id"] == 0)
        ric = sum(t["ricochet_hits"] for t in res["tanks"])
        ddg = res["tanks"][0]["bullets_dodged"]
        # Favor crisp action-packed wins in the 5.5s–12.5s sweet spot with ricochets & dodges
        dur_bonus = 12.0 if (5.0 <= dur <= 12.5) else (-abs(dur - 9.0) * 1.2)
        sc = (50.0 if rl_won else 0.0) + dur_bonus + ric * 6.0 + min(12, ddg) * 1.5
        if sc > best_score:
            best_score = sc
            best_rep = res["replay"]
    assert best_rep is not None
    return best_rep


def _select_exciting_4tank_match(rl_dir: Path, seed_start: int = 62000, n_candidates: int = 14) -> dict[str, Any]:
    """Pick a lively 4-Tank classic Tank Trouble match (ExpertShell-RL + DeepSeek + Kimi + Claude)."""
    best_rep: dict[str, Any] | None = None
    best_score = -1e9
    for k in range(n_candidates):
        s = seed_start + k
        lay = k % 4
        lineup: list[Any] = [
            OnnxTankAgent("tank_v3_looped_mdn_rl", rl_dir, cpu_threads=1),
            make_script_bot("deepseek_kite_script", seed=s * 11 + 1),
            make_script_bot("kimi_rusher_script", seed=s * 11 + 2),
            make_script_bot("claude_ricochet_script", seed=s * 11 + 3),
        ]
        res = play_match(
            lineup,
            layout_id=lay,
            seed=s,
            record_replay=True,
            replay_meta={"title": "4-Tank Arena"},
        )
        dur = res["duration_s"]
        rl_t = res["tanks"][0]
        rl_won = (res["winner_id"] == 0)
        ric = sum(t["ricochet_hits"] for t in res["tanks"])
        dur_bonus = 10.0 if (7.0 <= dur <= 16.0) else (-abs(dur - 12.0) * 1.0)
        sc = (
            (55.0 if rl_won else 0.0)
            + rl_t["kills"] * 12.0
            + rl_t["damage_dealt"] * 2.5
            + rl_t["survival_s"] * 0.8
            + ric * 4.0
            + dur_bonus
        )
        if sc > best_score:
            best_score = sc
            best_rep = res["replay"]
    assert best_rep is not None
    return best_rep


def render_replays_to_mp4(
    replays: list[dict[str, Any]],
    out_mp4: Path,
    *,
    fps: int = 60,
    hold_end_frames: int = 42,
) -> dict[str, Any]:
    """Render a list of replay dicts directly into a pure-arena 800×600 60FPS H.264 MP4."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Pre-render crisp anti-aliased floating name sprites once per unique label
    label_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for rep in replays:
        for idx, tm in enumerate(rep["tanks"]):
            lbl, _ = resolve_minimal_tank_style(str(tm["name"]), idx)
            if lbl not in label_cache:
                label_cache[lbl] = _render_label_sprite_ffmpeg(lbl)

    ff_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    total_frames = 0
    for r_i, rep in enumerate(replays):
        bg_static = _render_static_arena_bg(rep["walls"])
        n_tanks = len(rep["tanks"])
        styles = [resolve_minimal_tank_style(str(tm["name"]), i) for i, tm in enumerate(rep["tanks"])]
        tank_labels = [s[0] for s in styles]
        tank_rgbs = [_hex_to_rgb(s[1]) for s in styles]

        frames = rep["frames"]
        if not frames:
            continue

        body_angs = [float(frames[0]["tk"][i][2]) for i in range(n_tanks)]
        hit_flash = [0] * n_tanks
        particles: list[dict[str, Any]] = []

        # Run all recorded frames + a clean short post-KO hold so the final pop burst finishes cleanly
        total_loop = len(frames) + hold_end_frames
        for f_idx in range(total_loop):
            is_hold = f_idx >= len(frames)
            fr = frames[-1] if is_hold else frames[f_idx]
            prev = frames[f_idx - 1] if (not is_hold and f_idx > 0) else None

            if prev is not None:
                for i in range(n_tanks):
                    dx = float(fr["tk"][i][0]) - float(prev["tk"][i][0])
                    dy = float(fr["tk"][i][1]) - float(prev["tk"][i][1])
                    if dx * dx + dy * dy > 0.35:
                        mv_ang = math.atan2(dy, dx)
                        d1 = _norm_angle_diff(mv_ang, body_angs[i])
                        d2 = _norm_angle_diff(mv_ang + math.pi, body_angs[i])
                        body_angs[i] += (d1 if abs(d1) <= abs(d2) else d2) * 0.35

            for i in range(n_tanks):
                if hit_flash[i] > 0:
                    hit_flash[i] -= 1

            if not is_hold:
                for ev in fr.get("ev", []):
                    ek = ev.get("kind")
                    if ek == "hit":
                        vic = ev.get("victim")
                        if isinstance(vic, int) and 0 <= vic < n_tanks:
                            hit_flash[vic] = 4
                            pcol = tank_rgbs[vic]
                        else:
                            pcol = WALL_RGB
                        for p in range(5):
                            a = (2.0 * math.pi * p) / 5.0 + (f_idx % 7) * 0.23
                            sp = 1.6 + (p % 3) * 0.7
                            particles.append(
                                {
                                    "x": float(ev["x"]),
                                    "y": float(ev["y"]),
                                    "vx": math.cos(a) * sp,
                                    "vy": math.sin(a) * sp,
                                    "r": 2.6,
                                    "life": 12,
                                    "max_life": 12,
                                    "rgb": pcol,
                                }
                            )
                    elif ek == "kill":
                        vic = ev.get("victim")
                        pcol = tank_rgbs[vic] if (isinstance(vic, int) and 0 <= vic < n_tanks) else WALL_RGB
                        for p in range(14):
                            a = (2.0 * math.pi * p) / 14.0 + 0.15
                            sp = 1.4 + (p % 4) * 0.85
                            particles.append(
                                {
                                    "x": float(ev["x"]),
                                    "y": float(ev["y"]),
                                    "vx": math.cos(a) * sp,
                                    "vy": math.sin(a) * sp,
                                    "r": 4.4 if (p % 2 == 0) else 3.0,
                                    "life": 28,
                                    "max_life": 28,
                                    "rgb": WALL_RGB if (p % 3 == 0) else pcol,
                                }
                            )

            # Compose pure 800×600 arena frame
            canvas = bg_static.copy()
            sr = float(fr.get("sr", 510.0))
            if sr < 505.0:
                _draw_dashed_storm_ring(canvas, sr)

            # Pure solid black circular bullets (zero trails!)
            for b in fr.get("bl", []):
                _draw_circle_aa(canvas, float(b[1]), float(b[2]), 4.6, BULLET_RGB, 1.0)

            # Crisp pop-burst particles
            alive_pts = []
            for pt in particles:
                alpha_s = max(0.0, pt["life"] / float(pt["max_life"]))
                _draw_circle_aa(canvas, pt["x"], pt["y"], pt["r"], pt["rgb"], alpha_s)
                pt["x"] += pt["vx"]
                pt["y"] += pt["vy"]
                pt["vx"] *= 0.92
                pt["vy"] *= 0.92
                pt["life"] -= 1
                if pt["life"] > 0:
                    alive_pts.append(pt)
            particles = alive_pts

            # Tank Trouble sprites
            for i in range(n_tanks):
                st = fr["tk"][i]
                if int(st[4]) != 1:
                    continue
                _draw_tank_sdf(
                    canvas,
                    float(st[0]),
                    float(st[1]),
                    body_angs[i],
                    float(st[2]),
                    tank_rgbs[i],
                    hit_flash[i],
                )

            # Crisp floating black labels drawn on top so barrels never obscure names
            for i in range(n_tanks):
                st = fr["tk"][i]
                if int(st[4]) != 1:
                    continue
                l_rgb, l_a = label_cache[tank_labels[i]]
                _blit_label(canvas, float(st[0]), float(st[1]), l_rgb, l_a)

            frame_u8 = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
            proc.stdin.write(frame_u8.tobytes())
            total_frames += 1

        print(
            f"  [Encoded Match {r_i + 1}/{len(replays)}] {rep['title']} "
            f"({len(frames)} frames + {hold_end_frames} hold = {(len(frames)+hold_end_frames)/fps:.1f}s)",
            flush=True,
        )

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")

    size_bytes = out_mp4.stat().st_size
    return {
        "mp4_path": str(out_mp4),
        "frames": total_frames,
        "duration_s": round(total_frames / float(fps), 2),
        "fps": fps,
        "resolution": f"{W}x{H}",
        "size_bytes": size_bytes,
    }


def main() -> None:
    rl_dir = ARTIFACTS_DIR / "tank_v3_looped_mdn_rl"
    mse_dir = ARTIFACTS_DIR / "tank_v3_cnn_attn"
    assert (rl_dir / "model.onnx").exists(), f"Missing ONNX artifact: {rl_dir / 'model.onnx'}"

    print("=== Minimalist Tank Trouble Replay & Pure-Arena 60FPS Video Generator ===", flush=True)
    rep_kimi = _select_exciting_1v1_match(rl_dir, "kimi_rusher_script", "ExpertShell-RL vs Kimi", seed_start=71000)
    rep_ds = _select_exciting_1v1_match(rl_dir, "deepseek_kite_script", "ExpertShell-RL vs DeepSeek", seed_start=73000)
    rep_claude = _select_exciting_1v1_match(rl_dir, "claude_ricochet_script", "ExpertShell-RL vs Claude", seed_start=72000)
    rep_4tank = _select_exciting_4tank_match(rl_dir, seed_start=62000)

    # Also build minimalist MDN vs MSE dodge showcase for replay.html Tab 5
    rep_dodge = _record_dodge_showcase_replay(
        ("tank_v3_looped_mdn_rl", "MDN Student-t+RL", rl_dir),
        ("tank_v3_cnn_attn", "MSE (v3 MultiExp)", mse_dir),
    )
    rep_dodge["title"] = "MDN vs MSE Dodge"

    # 1. Regenerate minimalist pure-white replay.html (zero dark panels / zero HUD clutter!)
    html_path = build_replay_html(
        [rep_kimi, rep_ds, rep_claude, rep_4tank, rep_dodge],
        {},
        SHOWCASE_DIR / "replay.html",
    )
    print(f"  [replay.html] Regenerated minimalist viewer: {html_path} ({html_path.stat().st_size:,} bytes)", flush=True)

    # 2. Render pure-arena 800×600 60FPS MP4 (4 exciting highlight matches, ZERO UI chrome!)
    out_mp4 = ARTIFACTS_DIR / "tank_arena_minimal_demo.mp4"
    mp4_info = render_replays_to_mp4(
        [rep_kimi, rep_ds, rep_claude, rep_4tank],
        out_mp4,
        fps=60,
        hold_end_frames=42,
    )
    print(
        f"  [MP4 Ready] {mp4_info['mp4_path']} | {mp4_info['resolution']} @ {mp4_info['fps']}fps | "
        f"{mp4_info['duration_s']}s ({mp4_info['frames']} frames) | {mp4_info['size_bytes'] / 1024:.1f} KB",
        flush=True,
    )


if __name__ == "__main__":
    main()
