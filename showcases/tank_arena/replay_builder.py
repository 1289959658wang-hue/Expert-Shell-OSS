"""Minimalist Pure-White Tank Trouble 60FPS HTML5 Canvas Replay Viewer Generator.

Zero external CDN dependencies, zero dark panels, zero HUD clutter on the arena:
pure `#FFFFFF` canvas, crisp `#3A3A3A` walls, classic Tank Trouble colorful vector
tanks with centered circular turret & gun barrel, clean short black floating names,
and pure solid `#111111` circular bullets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


# Canonical Tank Trouble palette & crisp short floating labels
TANK_STYLE_MAP: dict[str, tuple[str, str]] = {
    "tank_v3_looped_mdn_rl": ("ExpertShell-RL", "#8B44B8"),  # Purple
    "tank_v3_moe_l_s1":      ("ExpertShell-S1", "#7C3AED"),  # Violet
    "tank_v3_looped_mdn":    ("ExpertShell-M",  "#9333EA"),  # Purple
    "tank_v3_cnn_attn":      ("ExpertShell-MSE", "#0D9488"), # Teal
    "tank_resmlp":           ("SmallDense",     "#64748B"),  # Slate
    "tank_tcn_temporal":     ("CausalTCN",      "#0891B2"),  # Cyan
    "deepseek_kite_script":  ("DeepSeek",       "#2E8B47"),  # Forest Green
    "kimi_rusher_script":    ("Kimi",           "#2563EB"),  # Blue
    "claude_ricochet_script": ("Claude",        "#DC2626"),  # Red
    "gpt_ambush_script":     ("GPT",            "#D97706"),  # Amber
    "DeadCenter-Turret-A":   ("Turret",         "#4B5563"),  # Charcoal
    "DeadCenter-Turret-B":   ("Turret",         "#4B5563"),  # Charcoal
}

FALLBACK_COLORS = ["#8B44B8", "#2E8B47", "#2563EB", "#DC2626", "#D97706"]


def resolve_minimal_tank_style(raw_name: str, index: int) -> tuple[str, str]:
    """Return ``(clean_short_label, hex_color)`` matching minimalist Tank Trouble style."""
    if raw_name in TANK_STYLE_MAP:
        return TANK_STYLE_MAP[raw_name]
    low = raw_name.lower()
    if "rl" in low or "mdn" in low:
        return ("ExpertShell-RL", "#8B44B8")
    if "deepseek" in low:
        return ("DeepSeek", "#2E8B47")
    if "kimi" in low:
        return ("Kimi", "#2563EB")
    if "claude" in low:
        return ("Claude", "#DC2626")
    if "gpt" in low:
        return ("GPT", "#D97706")
    if "cnn" in low or "mse" in low:
        return ("ExpertShell-MSE", "#0D9488")
    return (raw_name[:16], FALLBACK_COLORS[index % len(FALLBACK_COLORS)])


def _normalize_replay_payload(replays: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach clean Tank Trouble labels/colors and strip unnecessary trail bloat."""
    cleaned: list[dict[str, Any]] = []
    for rep in replays:
        tanks_clean = []
        for idx, tm in enumerate(rep.get("tanks", [])):
            raw_name = str(tm.get("name", f"Tank-{idx}"))
            label, color = resolve_minimal_tank_style(raw_name, idx)
            tanks_clean.append(
                {
                    "name": raw_name,
                    "label": str(tm.get("label") or label),
                    "color": str(tm.get("color") or color),
                }
            )
        frames_clean = []
        for fr in rep.get("frames", []):
            # Keep only [owner, x, y] for pure solid black circular bullets (zero trails!)
            bl_min = [[int(b[0]), b[1], b[2]] for b in fr.get("bl", [])]
            frames_clean.append(
                {
                    "t": fr["t"],
                    "sr": fr.get("sr", 510),
                    "tk": fr["tk"],
                    "bl": bl_min,
                    "ev": [e for e in fr.get("ev", []) if e.get("kind") in ("hit", "kill")],
                }
            )
        cleaned.append(
            {
                "title": rep.get("title", "Tank Arena"),
                "duration_s": rep.get("duration_s", round(len(frames_clean) / 60.0, 2)),
                "walls": rep.get("walls", []),
                "tanks": tanks_clean,
                "frames": frames_clean,
            }
        )
    return cleaned


def build_replay_html(
    replays: list[dict[str, Any]],
    summary_data: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Write a minimalist pure-white Tank Trouble 60FPS HTML5 replay viewer (`replay.html`)."""
    del summary_data  # Pure minimalist arena view: zero sidebars/scoreboards/clutter
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    payload = {"replays": _normalize_replay_payload(replays)}
    embedded_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Tank Arena</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: #ffffff;
    color: #111111;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 16px;
  }}
  .stage {{
    width: 100%;
    max-width: 800px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 12px;
  }}
  canvas {{
    width: 100%;
    height: auto;
    aspect-ratio: 4 / 3;
    display: block;
    background: #ffffff;
  }}
  .bar {{
    width: 100%;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    font-size: 12.5px;
  }}
  .btn {{
    background: #ffffff;
    color: #222222;
    border: 1px solid #d4d4d8;
    border-radius: 6px;
    padding: 5px 11px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    line-height: 1.2;
  }}
  .btn:hover {{ background: #f4f4f5; border-color: #a1a1aa; }}
  .btn.active {{ background: #18181b; color: #ffffff; border-color: #18181b; }}
  .scrubber {{
    flex: 1;
    min-width: 120px;
    accent-color: #18181b;
    cursor: pointer;
  }}
  .time {{
    font-variant-numeric: tabular-nums;
    color: #52525b;
    font-size: 12px;
    min-width: 78px;
    text-align: right;
  }}
  .matches {{
    width: 100%;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: 6px;
  }}
  .m-btn {{
    background: #ffffff;
    color: #3f3f46;
    border: 1px solid #e4e4e7;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
  }}
  .m-btn:hover {{ background: #f4f4f5; border-color: #a1a1aa; }}
  .m-btn.active {{ background: #18181b; color: #ffffff; border-color: #18181b; }}
</style>
</head>
<body>
<div class="stage">
  <canvas id="arena" width="800" height="600"></canvas>
  <div class="bar">
    <button class="btn active" id="btn-play">Pause</button>
    <button class="btn" id="btn-restart">Restart</button>
    <button class="btn spd" data-spd="0.5">0.5×</button>
    <button class="btn spd active" data-spd="1">1×</button>
    <button class="btn spd" data-spd="2">2×</button>
    <input class="scrubber" id="scrubber" type="range" min="0" max="100" value="0" />
    <span class="time" id="time-lbl">0.0s / 0.0s</span>
  </div>
  <div class="matches" id="match-strip"></div>
</div>

<script>
const DATA = {embedded_json};
const REPLAYS = DATA.replays || [];

const canvas = document.getElementById("arena");
const ctx = canvas.getContext("2d");
const btnPlay = document.getElementById("btn-play");
const btnRestart = document.getElementById("btn-restart");
const scrubber = document.getElementById("scrubber");
const timeLbl = document.getElementById("time-lbl");
const matchStrip = document.getElementById("match-strip");

const BORDER_W = 8;
const WALL_COLOR = "#3A3A3A";
const OUTLINE_COLOR = "#222222";
const BULLET_COLOR = "#111111";

let curIdx = 0;
let playing = true;
let speed = 1.0;
let frameFloat = 0.0;
let lastTs = null;
let prevRendered = -1;
let bodyAngles = [];
let hitFlash = [];
let particles = [];

function normAngleDiff(a, b) {{
  let d = a - b;
  while (d > Math.PI) d -= Math.PI * 2;
  while (d < -Math.PI) d += Math.PI * 2;
  return d;
}}

function drawRoundRect(x, y, w, h, r) {{
  const rr = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}}

function buildMatchStrip() {{
  matchStrip.innerHTML = "";
  REPLAYS.forEach((rep, i) => {{
    const b = document.createElement("button");
    b.className = "m-btn" + (i === curIdx ? " active" : "");
    b.textContent = rep.title || ("Match " + (i + 1));
    b.onclick = () => selectMatch(i);
    matchStrip.appendChild(b);
  }});
}}

function initMatchState(rep) {{
  const n = rep.tanks.length;
  bodyAngles = new Array(n).fill(0);
  hitFlash = new Array(n).fill(0);
  particles = [];
  if (rep.frames.length > 0) {{
    rep.frames[0].tk.forEach((st, i) => {{ bodyAngles[i] = st[2]; }});
  }}
}}

function selectMatch(idx) {{
  curIdx = idx;
  frameFloat = 0.0;
  prevRendered = -1;
  playing = true;
  btnPlay.textContent = "Pause";
  btnPlay.classList.add("active");
  const rep = REPLAYS[curIdx];
  scrubber.max = Math.max(0, rep.frames.length - 1);
  scrubber.value = 0;
  initMatchState(rep);
  document.querySelectorAll(".m-btn").forEach((el, i) => el.classList.toggle("active", i === idx));
  renderFrame(0);
}}

function stepVisualFX(rep, fromIdx, toIdx) {{
  for (let k = fromIdx + 1; k <= toIdx; k++) {{
    const fr = rep.frames[k];
    const prev = k > 0 ? rep.frames[k - 1] : null;
    if (prev) {{
      for (let i = 0; i < fr.tk.length; i++) {{
        const dx = fr.tk[i][0] - prev.tk[i][0];
        const dy = fr.tk[i][1] - prev.tk[i][1];
        if (dx * dx + dy * dy > 0.35) {{
          const moveAng = Math.atan2(dy, dx);
          // Align rectangular chassis along movement axis (symmetric 180° flip avoids awkward U-spin)
          let d1 = normAngleDiff(moveAng, bodyAngles[i]);
          let d2 = normAngleDiff(moveAng + Math.PI, bodyAngles[i]);
          const diff = Math.abs(d1) <= Math.abs(d2) ? d1 : d2;
          bodyAngles[i] += diff * 0.35;
        }}
        if (hitFlash[i] > 0) hitFlash[i]--;
      }}
    }}
    for (const ev of (fr.ev || [])) {{
      if (ev.kind === "hit") {{
        if (typeof ev.victim === "number" && ev.victim < hitFlash.length) {{
          hitFlash[ev.victim] = 4;
        }}
        const col = (typeof ev.victim === "number" && rep.tanks[ev.victim]) ? rep.tanks[ev.victim].color : "#3A3A3A";
        for (let p = 0; p < 5; p++) {{
          const a = (Math.PI * 2 * p) / 5 + (k % 7) * 0.23;
          const sp = 1.6 + (p % 3) * 0.7;
          particles.push({{ x: ev.x, y: ev.y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp, r: 2.6, life: 12, maxLife: 12, color: col }});
        }}
      }} else if (ev.kind === "kill") {{
        const col = (typeof ev.victim === "number" && rep.tanks[ev.victim]) ? rep.tanks[ev.victim].color : "#3A3A3A";
        for (let p = 0; p < 14; p++) {{
          const a = (Math.PI * 2 * p) / 14 + 0.15;
          const sp = 1.4 + (p % 4) * 0.85;
          particles.push({{
            x: ev.x, y: ev.y,
            vx: Math.cos(a) * sp, vy: Math.sin(a) * sp,
            r: (p % 2 === 0) ? 4.4 : 3.0,
            life: 28, maxLife: 28,
            color: (p % 3 === 0) ? "#3A3A3A" : col
          }});
        }}
      }}
    }}
    for (let i = particles.length - 1; i >= 0; i--) {{
      const pt = particles[i];
      pt.x += pt.vx;
      pt.y += pt.vy;
      pt.vx *= 0.92;
      pt.vy *= 0.92;
      pt.life--;
      if (pt.life <= 0) particles.splice(i, 1);
    }}
  }}
}}

function drawTank(x, y, bodyAng, aimAng, color, flash, label) {{
  // Classic Tank Trouble sprite: solid rectangular hull + centered circular turret & barrel
  ctx.save();
  ctx.translate(x, y);

  // 1. Rectangular chassis rotated by body heading
  ctx.save();
  ctx.rotate(bodyAng);
  drawRoundRect(-14.5, -11.5, 29, 23, 3.5);
  ctx.fillStyle = flash > 0 ? "#ffffff" : color;
  ctx.fill();
  ctx.strokeStyle = OUTLINE_COLOR;
  ctx.lineWidth = 1.8;
  ctx.stroke();
  ctx.restore();

  // 2. Turret barrel + centered circular cupola rotated by aim angle
  ctx.save();
  ctx.rotate(aimAng);
  ctx.fillStyle = flash > 0 ? "#ffffff" : color;
  ctx.strokeStyle = OUTLINE_COLOR;
  ctx.lineWidth = 1.8;
  // Barrel extends forward from center
  drawRoundRect(3.0, -3.3, 17.5, 6.6, 1.5);
  ctx.fill();
  ctx.stroke();
  // Centered circular turret cap over barrel root
  ctx.beginPath();
  ctx.arc(0, 0, 7.6, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.restore();

  ctx.restore();

  // 3. Clean short black floating label directly above tank (or cleanly below if near top wall)
  if (label) {{
    ctx.save();
    ctx.font = "600 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif";
    ctx.textAlign = "center";
    const nearTop = y < 44;
    ctx.textBaseline = nearTop ? "top" : "bottom";
    const ly = nearTop ? (y + 19) : (y - 19);
    const lx = Math.max(46, Math.min(754, x));
    ctx.lineJoin = "round";
    ctx.lineWidth = 3.0;
    ctx.strokeStyle = "rgba(255,255,255,0.90)";
    ctx.strokeText(label, lx, ly);
    ctx.fillStyle = "#111111";
    ctx.fillText(label, lx, ly);
    ctx.restore();
  }}
}}

function renderFrame(fIdx) {{
  const rep = REPLAYS[curIdx];
  if (!rep || !rep.frames.length) return;
  const idx = Math.max(0, Math.min(rep.frames.length - 1, fIdx));
  const fr = rep.frames[idx];

  if (idx !== prevRendered) {{
    if (idx > prevRendered && idx - prevRendered <= 6) {{
      stepVisualFX(rep, prevRendered, idx);
    }} else if (idx < prevRendered) {{
      initMatchState(rep);
      const start = Math.max(0, idx - 4);
      stepVisualFX(rep, start - 1, idx);
    }}
    prevRendered = idx;
  }}

  scrubber.value = idx;
  timeLbl.textContent = (fr.t / 60.0).toFixed(1) + "s / " + rep.duration_s.toFixed(1) + "s";

  // 1. Pure white arena
  ctx.fillStyle = "#FFFFFF";
  ctx.fillRect(0, 0, 800, 600);

  // 2. Minimal dashed ring ONLY when storm has actually begun shrinking (< 505px)
  if (fr.sr < 505) {{
    ctx.save();
    ctx.beginPath();
    ctx.arc(400, 300, fr.sr, 0, Math.PI * 2);
    ctx.strokeStyle = "#CBD5E1";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([7, 6]);
    ctx.stroke();
    ctx.restore();
  }}

  // 3. Crisp dark-charcoal outer border walls & interior maze cover walls
  ctx.fillStyle = WALL_COLOR;
  ctx.fillRect(0, 0, 800, BORDER_W);
  ctx.fillRect(0, 600 - BORDER_W, 800, BORDER_W);
  ctx.fillRect(0, 0, BORDER_W, 600);
  ctx.fillRect(800 - BORDER_W, 0, BORDER_W, 600);

  for (const w of rep.walls) {{
    const [x0, y0, x1, y1] = w;
    drawRoundRect(x0, y0, x1 - x0, y1 - y0, 3);
    ctx.fill();
  }}

  // 4. Pure solid black circular bullets (zero trails, zero glow)
  ctx.fillStyle = BULLET_COLOR;
  for (const b of fr.bl) {{
    ctx.beginPath();
    ctx.arc(b[1], b[2], 4.6, 0, Math.PI * 2);
    ctx.fill();
  }}

  // 5. Minimal pop burst particles
  for (const pt of particles) {{
    ctx.save();
    ctx.globalAlpha = Math.max(0, pt.life / pt.maxLife);
    ctx.fillStyle = pt.color;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, pt.r, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }}

  // 6. Colorful Tank Trouble sprites + floating short black labels
  fr.tk.forEach((st, i) => {{
    const [x, y, ang, _hp, alive] = st;
    if (!alive) return;
    const meta = rep.tanks[i];
    drawTank(x, y, bodyAngles[i], ang, meta.color, hitFlash[i] || 0, meta.label);
  }});
}}

function tickLoop(ts) {{
  if (lastTs === null) lastTs = ts;
  const dt = Math.min(0.05, (ts - lastTs) / 1000.0);
  lastTs = ts;
  const rep = REPLAYS[curIdx];
  if (playing && rep && rep.frames.length > 0) {{
    frameFloat += dt * 60.0 * speed;
    if (frameFloat >= rep.frames.length - 1) {{
      frameFloat = rep.frames.length - 1;
      playing = false;
      btnPlay.textContent = "Play";
      btnPlay.classList.remove("active");
    }}
  }}
  renderFrame(Math.floor(frameFloat));
  requestAnimationFrame(tickLoop);
}}

btnPlay.onclick = () => {{
  const rep = REPLAYS[curIdx];
  if (!playing && frameFloat >= rep.frames.length - 1) {{
    frameFloat = 0;
    prevRendered = -1;
    initMatchState(rep);
  }}
  playing = !playing;
  btnPlay.textContent = playing ? "Pause" : "Play";
  btnPlay.classList.toggle("active", playing);
}};

btnRestart.onclick = () => {{
  const rep = REPLAYS[curIdx];
  frameFloat = 0;
  prevRendered = -1;
  initMatchState(rep);
  playing = true;
  btnPlay.textContent = "Pause";
  btnPlay.classList.add("active");
}};

document.querySelectorAll(".spd").forEach(b => {{
  b.onclick = () => {{
    speed = parseFloat(b.dataset.spd);
    document.querySelectorAll(".spd").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
  }};
}});

scrubber.oninput = () => {{
  frameFloat = parseInt(scrubber.value, 10);
  renderFrame(Math.floor(frameFloat));
}};

window.addEventListener("keydown", e => {{
  if (e.code === "Space") {{ e.preventDefault(); btnPlay.click(); }}
}});

buildMatchStrip();
if (REPLAYS.length) selectMatch(0);
requestAnimationFrame(tickLoop);
</script>
</body>
</html>
"""
    out.write_text(html, encoding="utf-8")
    return out
