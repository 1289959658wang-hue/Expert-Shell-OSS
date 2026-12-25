"""Build the standalone zero-dependency dark-mode HTML5 Canvas viewer (`viewer.html`).

Supports live switching between BOTH physics regimes mastered by ONE unified
`expert-shell` Multi-Expert Sparse MoE ONNX neural surrogate:
  - **Smoke / Cloud VFX** (Fire & Cyan Plasma / Ember / Cloud shader):
      1. Twin Vortex Collision
      2. Obstacle Wake (Kármán shedding)
      3. Unseen Moving Emitter (curved Figure-8 stroke)
  - **Water Surface Waves** (Azure/Teal specular surface-normal & caustics shader):
      4. Raindrop Wave Interference
      5. Obstacle Wave Diffraction & Reflection
      6. Unseen Boat/Finger Wake (curved Figure-8 Kelvin wake)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _quantize_u8(arr_3d: Any, scale: float, offset: float = 0.0) -> list[list[int]]:
    import numpy as np

    a = np.asarray(arr_3d, dtype=np.float32)
    q = np.clip(np.round((a + offset) * scale), 0, 255).astype(np.uint8)
    return [q[t].reshape(-1).tolist() for t in range(q.shape[0])]


def build_viewer_html(
    rollout_payload: dict[str, Any],
    report: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Generate standalone single-file dark-mode HTML5 Canvas viewer with Smoke + Water shaders."""
    import numpy as np

    best_name = str(report["best_model"]["name"])
    best_entry = report["models"][best_name]
    sol_smoke = report["benchmarks"]["smoke_solver"]
    sol_water = report["benchmarks"]["water_solver"]
    scaling_rows = report["scaling_study"]["rungs"]

    ordered_keys = (
        "smoke_twin_vortex",
        "smoke_obstacle_wake",
        "smoke_unseen_emitter",
        "water_raindrop_interference",
        "water_obstacle_diffraction",
        "water_unseen_boat_wake",
    )

    scenarios_js: list[dict[str, Any]] = []
    for sc_key in ordered_keys:
        if sc_key not in rollout_payload["scenarios"]:
            continue
        sc_data = rollout_payload["scenarios"][sc_key]
        regime = str(sc_data["regime"])
        gt_0 = np.asarray(sc_data["gt_ch0"], dtype=np.float32)
        pr_0 = np.asarray(sc_data["pred_ch0"], dtype=np.float32)
        pr_curl = np.asarray(sc_data["pred_vorticity"], dtype=np.float32)
        obs = np.asarray(sc_data["obstacle"], dtype=np.float32)

        if regime == "water":
            # Height h in [-0.9, +0.9] -> [0..255] centered at 127.5
            gt_q = _quantize_u8(gt_0, scale=255.0 / 1.8, offset=0.9)
            pr_q = _quantize_u8(pr_0, scale=255.0 / 1.8, offset=0.9)
        else:
            # Smoke density in [0.0, 1.5] -> [0..255]
            gt_q = _quantize_u8(gt_0, scale=255.0 / 1.5, offset=0.0)
            pr_q = _quantize_u8(pr_0, scale=255.0 / 1.5, offset=0.0)

        scenarios_js.append(
            {
                "id": sc_key,
                "regime": regime,
                "title": sc_data["title"],
                "subtitle": sc_data["subtitle"],
                "badge": sc_data["badge"],
                "h": int(gt_0.shape[1]),
                "w": int(gt_0.shape[2]),
                "n_frames": int(gt_0.shape[0]),
                "obstacle": (obs > 0.5).astype(np.uint8).reshape(-1).tolist(),
                "gt_0": gt_q,
                "pred_0": pr_q,
                "pred_curl": _quantize_u8(pr_curl, scale=255.0 / 5.0, offset=2.5),
                "frame_psnr": [round(float(x), 2) for x in sc_data["frame_psnr"]],
                "frame_ssim": [round(float(x), 4) for x in sc_data["frame_ssim"]],
                "frame_rmse": [round(float(x), 4) for x in sc_data["frame_rmse"]],
                "summary": sc_data["summary"],
            }
        )

    arch_table = []
    for mname, m in report["models"].items():
        arch_table.append(
            {
                "name": mname,
                "label": m["label"],
                "params": m["param_count"],
                "active_params": m["active_param_count"],
                "smoke_psnr_30": m["eval"]["smoke"]["mean_30step_psnr"],
                "smoke_ssim_30": m["eval"]["smoke"]["mean_30step_ssim"],
                "water_psnr_30": m["eval"]["water"]["mean_30step_psnr"],
                "water_ssim_30": m["eval"]["water"]["mean_30step_ssim"],
                "overall_psnr_30": m["eval"]["mean_30step_psnr"],
                "overall_ssim_30": m["eval"]["mean_30step_ssim"],
                "onnx_ms": m["benchmark"]["onnx_3t_ms"],
                "onnx_fps": m["benchmark"]["onnx_3t_fps"],
                "speedup_smoke": m["benchmark"]["speedup_vs_smoke_solver"],
                "speedup_water": m["benchmark"]["speedup_vs_water_solver"],
                "speedup_pt": m["benchmark"]["speedup_vs_pytorch"],
                "is_best": (mname == best_name),
            }
        )

    embedded = {
        "best_model": {
            "name": best_name,
            "label": best_entry["label"],
            "params": best_entry["param_count"],
            "active_params": best_entry["active_param_count"],
            "onnx_ms": best_entry["benchmark"]["onnx_3t_ms"],
            "onnx_fps": best_entry["benchmark"]["onnx_3t_fps"],
            "pytorch_ms": best_entry["benchmark"]["pytorch_3t_ms"],
            "pytorch_fps": best_entry["benchmark"]["pytorch_3t_fps"],
            "speedup_smoke": best_entry["benchmark"]["speedup_vs_smoke_solver"],
            "speedup_water": best_entry["benchmark"]["speedup_vs_water_solver"],
            "speedup_pytorch": best_entry["benchmark"]["speedup_vs_pytorch"],
            "onnx_max_diff": best_entry["onnx_max_diff"],
            "smoke_30_psnr": best_entry["eval"]["smoke"]["mean_30step_psnr"],
            "smoke_30_ssim": best_entry["eval"]["smoke"]["mean_30step_ssim"],
            "water_30_psnr": best_entry["eval"]["water"]["mean_30step_psnr"],
            "water_30_ssim": best_entry["eval"]["water"]["mean_30step_ssim"],
            "overall_30_psnr": best_entry["eval"]["mean_30step_psnr"],
            "overall_30_ssim": best_entry["eval"]["mean_30step_ssim"],
        },
        "solvers": {
            "smoke_ms": sol_smoke["mean_ms"],
            "smoke_fps": sol_smoke["fps"],
            "water_ms": sol_water["mean_ms"],
            "water_fps": sol_water["fps"],
            "grid": f"{report['dataset']['grid_h']}x{report['dataset']['grid_w']}",
        },
        "arch_table": arch_table,
        "scaling": scaling_rows,
        "scenarios": scenarios_js,
    }
    data_json = json.dumps(embedded, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>expert-shell · Dual-Regime Game Fluid (Smoke + Water) Sparse MoE Viewer</title>
<style>
  :root {{
    --bg: #060a13;
    --panel: #0e1629;
    --border: rgba(148, 163, 184, 0.16);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --water: #22d3ee;
    --fire: #fb923c;
    --green: #34d399;
    --purple: #a78bfa;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: radial-gradient(circle at 20% 0%, #0f1d3a 0%, var(--bg) 55%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    min-height: 100vh;
    padding: 18px 22px 28px;
  }}
  .wrap {{ max-width: 1420px; margin: 0 auto; }}
  header {{
    display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between;
    gap: 14px; padding-bottom: 14px; border-bottom: 1px solid var(--border); margin-bottom: 16px;
  }}
  .title-block h1 {{
    font-size: 22px; font-weight: 700; letter-spacing: -0.02em;
    background: linear-gradient(90deg, #38bdf8, #a78bfa, #fb923c);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }}
  .title-block p {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .pill {{
    background: rgba(56, 189, 248, 0.10); border: 1px solid rgba(56, 189, 248, 0.28);
    color: #bae6fd; font-size: 12px; font-weight: 600; padding: 5px 10px; border-radius: 999px;
  }}
  .pill.green {{ background: rgba(52, 211, 153, 0.10); border-color: rgba(52, 211, 153, 0.30); color: #a7f3d0; }}
  .pill.fire {{ background: rgba(251, 146, 60, 0.12); border-color: rgba(251, 146, 60, 0.32); color: #fed7aa; }}

  .hud-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 10px; margin-bottom: 16px;
  }}
  .hud-card {{
    background: linear-gradient(180deg, rgba(30,41,59,0.68), rgba(15,23,42,0.88));
    border: 1px solid var(--border); border-radius: 12px; padding: 11px 14px;
  }}
  .hud-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .hud-val {{ font-size: 19px; font-weight: 700; margin-top: 3px; font-variant-numeric: tabular-nums; }}
  .hud-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .c-cyan {{ color: var(--cyan); }}
  .c-green {{ color: var(--green); }}
  .c-fire {{ color: var(--fire); }}
  .c-purple {{ color: var(--purple); }}

  .toolbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 10px 14px; margin-bottom: 12px;
  }}
  .regime-group {{ display: flex; align-items: center; gap: 6px; }}
  .regime-btn {{
    background: #17223a; color: var(--muted); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 14px; font-size: 13px; font-weight: 700; cursor: pointer;
  }}
  .regime-btn.active-smoke {{ background: rgba(251,146,60,0.20); border-color: var(--fire); color: #ffedd5; }}
  .regime-btn.active-water {{ background: rgba(34,211,238,0.20); border-color: var(--water); color: #cffafe; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 7px; }}
  .tab-btn {{
    background: #17223a; color: var(--muted); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 12px; font-size: 12.5px; font-weight: 600; cursor: pointer;
  }}
  .tab-btn.active {{
    background: linear-gradient(135deg, rgba(56,189,248,0.24), rgba(167,139,250,0.24));
    color: #fff; border-color: var(--cyan);
  }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
  .btn {{
    background: #1e293b; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer;
  }}
  .btn.primary {{ background: #0284c7; border-color: #38bdf8; color: #fff; }}
  .btn.active-toggle {{ background: rgba(52,211,153,0.18); border-color: var(--green); color: #a7f3d0; }}
  .ctrl-group {{ display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); }}
  select {{ background: #1e293b; color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 5px 8px; font-size: 12px; }}
  input[type="range"] {{ accent-color: var(--cyan); cursor: pointer; }}

  .scrubber {{
    display: flex; align-items: center; gap: 12px; margin-bottom: 14px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 9px 14px;
  }}
  .scrubber input {{ flex: 1; }}
  .frame-readout {{ font-size: 12.5px; font-variant-numeric: tabular-nums; color: #cbd5e1; min-width: 140px; }}
  .scenario-desc {{ font-size: 12.5px; color: var(--muted); margin-bottom: 10px; }}

  .viewports {{ display: grid; grid-template-columns: repeat(3, minmax(260px, 1fr)); gap: 14px; margin-bottom: 18px; }}
  @media (max-width: 960px) {{ .viewports {{ grid-template-columns: 1fr; }} }}
  .vp-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    overflow: hidden; display: flex; flex-direction: column;
  }}
  .vp-head {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 14px; background: rgba(15, 23, 42, 0.92); border-bottom: 1px solid var(--border);
  }}
  .vp-title {{ font-size: 13.5px; font-weight: 700; }}
  .vp-tag {{ font-size: 11px; color: var(--muted); }}
  .vp-body {{ position: relative; background: #03060c; aspect-ratio: 1 / 1; width: 100%; }}
  canvas {{ width: 100%; height: 100%; display: block; }}
  .vp-foot {{
    padding: 8px 14px; font-size: 11.5px; color: var(--muted);
    display: flex; justify-content: space-between; border-top: 1px solid var(--border);
  }}

  .tables-grid {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 14px; }}
  @media (max-width: 1060px) {{ .tables-grid {{ grid-template-columns: 1fr; }} }}
  .panel-card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
  .panel-card h3 {{ font-size: 13.5px; margin-bottom: 10px; color: #f1f5f9; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: 7px 7px; text-align: right; border-bottom: 1px solid rgba(148,163,184,0.10); }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.04em; }}
  tr.best-row {{ background: rgba(56, 189, 248, 0.11); }}
  tr.best-row td:first-child {{ color: #7dd3fc; font-weight: 700; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title-block">
      <h1>expert-shell · Unified Dual-Regime Game Fluid (Smoke/Cloud + Water Surface) Sparse MoE</h1>
      <p>ONE zero-PyTorch ONNX Multi-Expert Sparse MoE + Looped surrogate replacing both 2D Stable Fluids (Smoke) AND 2D Shallow-Water Waves (Water)</p>
    </div>
    <div class="pills" id="header-pills"></div>
  </header>

  <section class="hud-grid" id="hud-grid"></section>

  <section class="toolbar">
    <div class="regime-group">
      <button class="regime-btn active-smoke" id="reg-smoke">Smoke / Cloud VFX</button>
      <button class="regime-btn" id="reg-water">Water Surface Waves</button>
    </div>
    <div class="tabs" id="scenario-tabs"></div>
    <div class="controls">
      <button class="btn primary" id="btn-play">Pause</button>
      <button class="btn" id="btn-step">Step +1</button>
      <button class="btn" id="btn-reset">Reset</button>
      <button class="btn active-toggle" id="btn-loop">Loop: ON</button>
      <div class="ctrl-group">
        <span>Speed</span>
        <input type="range" id="speed-slider" min="4" max="30" value="14" style="width:76px" />
        <span id="speed-label">14 fps</span>
      </div>
      <div class="ctrl-group">
        <span>Smoke Theme</span>
        <select id="palette-select">
          <option value="plasma_fire">Fire &amp; Cyan Plasma</option>
          <option value="cyber_cyan">Cloud / Cyan Mist</option>
          <option value="ember_gold">Ember Inferno</option>
        </select>
      </div>
      <div class="ctrl-group">
        <span>Right View</span>
        <select id="right-mode">
          <option value="diff_vort">Error + Curl/Normals</option>
          <option value="vorticity">Vorticity / Wave Slope</option>
          <option value="diff">4x Amplified Error</option>
        </select>
      </div>
    </div>
  </section>

  <p class="scenario-desc" id="scenario-desc"></p>

  <section class="scrubber">
    <span class="frame-readout" id="frame-readout">Frame 0 / 50</span>
    <input type="range" id="frame-slider" min="0" max="50" value="0" />
    <span class="frame-readout" id="live-metrics" style="text-align:right; min-width: 245px;">PSNR -- dB · SSIM --</span>
  </section>

  <section class="viewports">
    <div class="vp-card">
      <div class="vp-head">
        <span class="vp-title" id="title-gt">Ground-Truth PDE Solver</span>
        <span class="vp-tag" id="tag-gt">Reference Solver</span>
      </div>
      <div class="vp-body"><canvas id="cv-gt" width="384" height="384"></canvas></div>
      <div class="vp-foot"><span id="foot-gt-l"></span><span id="foot-gt-r"></span></div>
    </div>

    <div class="vp-card">
      <div class="vp-head">
        <span class="vp-title">expert-shell Sparse MoE ONNX</span>
        <span class="vp-tag">Closed-Loop Autoregressive</span>
      </div>
      <div class="vp-body"><canvas id="cv-pred" width="384" height="384"></canvas></div>
      <div class="vp-foot"><span>Zero-PyTorch DecisionRunner</span><span id="foot-pred-r"></span></div>
    </div>

    <div class="vp-card">
      <div class="vp-head">
        <span class="vp-title">Error &amp; Surface/Vorticity Map</span>
        <span class="vp-tag">4x Error + Dynamics</span>
      </div>
      <div class="vp-body"><canvas id="cv-right" width="384" height="384"></canvas></div>
      <div class="vp-foot"><span id="foot-right-l">Vortex / Wave Telemetry</span><span id="foot-right-r"></span></div>
    </div>
  </section>

  <section class="tables-grid">
    <div class="panel-card">
      <h3>3-Architecture Dual-Regime Comparison (Small Dense vs Multi-Expert vs Sparse MoE Hero)</h3>
      <table id="arch-table"></table>
    </div>
    <div class="panel-card">
      <h3>Sparse MoE Parameter Scaling Inflection (S / M / L)</h3>
      <table id="scale-table"></table>
    </div>
  </section>
</div>

<script>
const DATA = {data_json};

function buildLUT(stops) {{
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {{
    const t = i / 255;
    let s0 = stops[0], s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {{
      if (t >= stops[k][0] && t <= stops[k + 1][0]) {{ s0 = stops[k]; s1 = stops[k + 1]; break; }}
    }}
    const u = s1[0] > s0[0] ? (t - s0[0]) / (s1[0] - s0[0]) : 0;
    lut[i * 3]     = Math.round(s0[1] + u * (s1[1] - s0[1]));
    lut[i * 3 + 1] = Math.round(s0[2] + u * (s1[2] - s0[2]));
    lut[i * 3 + 2] = Math.round(s0[3] + u * (s1[3] - s0[3]));
  }}
  return lut;
}}

const PALETTES = {{
  plasma_fire: buildLUT([
    [0.00, 4, 8, 18], [0.14, 10, 42, 82], [0.32, 14, 138, 185],
    [0.52, 95, 90, 215], [0.72, 232, 96, 42], [0.88, 253, 198, 68], [1.00, 255, 252, 235]
  ]),
  cyber_cyan: buildLUT([
    [0.00, 4, 9, 20], [0.22, 16, 62, 108], [0.46, 48, 160, 212],
    [0.72, 145, 224, 248], [0.90, 222, 246, 255], [1.00, 255, 255, 255]
  ]),
  ember_gold: buildLUT([
    [0.00, 6, 5, 12], [0.20, 68, 16, 34], [0.44, 178, 38, 28],
    [0.68, 248, 122, 26], [0.88, 255, 214, 78], [1.00, 255, 254, 235]
  ])
}};

const VORT_LUT = buildLUT([
  [0.00, 16, 224, 255], [0.25, 14, 88, 168], [0.50, 10, 14, 26], [0.75, 188, 64, 24], [1.00, 255, 216, 72]
]);

let activeRegime = "smoke";
let activeIdx = 0;
let frameIdx = 0;
let playing = true;
let looping = true;
let playFps = 14;
let paletteKey = "plasma_fire";
let rightMode = "diff_vort";
let lastTick = performance.now();

const cvGt = document.getElementById("cv-gt");
const cvPred = document.getElementById("cv-pred");
const cvRight = document.getElementById("cv-right");
const ctxGt = cvGt.getContext("2d");
const ctxPred = cvPred.getContext("2d");
const ctxRight = cvRight.getContext("2d");
const off = document.createElement("canvas");
const offCtx = off.getContext("2d");

function drawObstacleOverlay(targetCtx, obsU8, h, w) {{
  let sx = 0, sy = 0, cnt = 0;
  for (let y = 0; y < h; y++) {{
    for (let x = 0; x < w; x++) {{
      if (obsU8[y * w + x]) {{ sx += x; sy += y; cnt++; }}
    }}
  }}
  if (cnt > 0) {{
    const scaleX = targetCtx.canvas.width / w;
    const scaleY = targetCtx.canvas.height / h;
    const cx = (sx / cnt + 0.5) * scaleX;
    const cy = (sy / cnt + 0.5) * scaleY;
    const rad = Math.sqrt(cnt / Math.PI) * scaleX;
    targetCtx.beginPath();
    targetCtx.arc(cx, cy, rad, 0, Math.PI * 2);
    targetCtx.fillStyle = "rgba(30, 41, 59, 0.92)";
    targetCtx.fill();
    targetCtx.lineWidth = 2.5;
    targetCtx.strokeStyle = "rgba(186, 230, 253, 0.78)";
    targetCtx.stroke();
  }}
}}

function renderSmoke(targetCtx, valsU8, obsU8, h, w, lut) {{
  if (off.width !== w || off.height !== h) {{ off.width = w; off.height = h; }}
  const img = offCtx.createImageData(w, h);
  const px = img.data;
  for (let i = 0; i < h * w; i++) {{
    const p4 = i * 4;
    if (obsU8[i]) {{
      px[p4] = 42; px[p4 + 1] = 56; px[p4 + 2] = 78; px[p4 + 3] = 255;
    }} else {{
      const v = Math.min(255, Math.round(Math.pow(valsU8[i] / 255, 0.78) * 255));
      const l3 = v * 3;
      px[p4] = lut[l3]; px[p4 + 1] = lut[l3 + 1]; px[p4 + 2] = lut[l3 + 2]; px[p4 + 3] = 255;
    }}
  }}
  offCtx.putImageData(img, 0, 0);
  targetCtx.save();
  targetCtx.imageSmoothingEnabled = true;
  targetCtx.imageSmoothingQuality = "high";
  targetCtx.clearRect(0, 0, targetCtx.canvas.width, targetCtx.canvas.height);
  targetCtx.drawImage(off, 0, 0, targetCtx.canvas.width, targetCtx.canvas.height);
  drawObstacleOverlay(targetCtx, obsU8, h, w);
  targetCtx.restore();
}}

// Water surface shader on Canvas: bilinearly upscaled heightfield + computed surface normals,
// directional sunlight specular glints, Fresnel sky reflection, and caustic crest foam!
function renderWater(targetCtx, valsU8, obsU8, h, w) {{
  const outW = 192, outH = 192;
  if (off.width !== outW || off.height !== outH) {{ off.width = outW; off.height = outH; }}
  const img = offCtx.createImageData(outW, outH);
  const px = img.data;

  // Helper: bilinear sample height in [-0.9, +0.9]
  function sampleH(gx, gy) {{
    const x0 = Math.max(0, Math.min(w - 2, Math.floor(gx)));
    const y0 = Math.max(0, Math.min(h - 2, Math.floor(gy)));
    const fx = Math.max(0, Math.min(1, gx - x0));
    const fy = Math.max(0, Math.min(1, gy - y0));
    const v00 = valsU8[y0 * w + x0];
    const v10 = valsU8[y0 * w + x0 + 1];
    const v01 = valsU8[(y0 + 1) * w + x0];
    const v11 = valsU8[(y0 + 1) * w + x0 + 1];
    const u = (1 - fy) * ((1 - fx) * v00 + fx * v10) + fy * ((1 - fx) * v01 + fx * v11);
    return (u / 255.0) * 1.8 - 0.9;
  }}

  const lx = -0.46, ly = -0.52, lz = 0.72; // sunlight vector
  for (let py = 0; py < outH; py++) {{
    const gy = (py / (outH - 1)) * (h - 1);
    const iy = Math.min(h - 1, Math.round(gy));
    for (let px_i = 0; px_i < outW; px_i++) {{
      const gx = (px_i / (outW - 1)) * (w - 1);
      const ix = Math.min(w - 1, Math.round(gx));
      const p4 = (py * outW + px_i) * 4;
      if (obsU8[iy * w + ix]) {{
        px[p4] = 36; px[p4 + 1] = 48; px[p4 + 2] = 66; px[p4 + 3] = 255;
        continue;
      }}
      const hc = sampleH(gx, gy);
      const dhx = (sampleH(gx + 0.35, gy) - sampleH(gx - 0.35, gy)) * 3.4;
      const dhy = (sampleH(gx, gy + 0.35) - sampleH(gx, gy - 0.35)) * 3.4;
      const invLen = 1.0 / Math.sqrt(dhx * dhx + dhy * dhy + 1.0);
      const nx = -dhx * invLen, ny = -dhy * invLen, nz = invLen;

      const diff = Math.max(0.0, nx * lx + ny * ly + nz * lz);
      // Blinn-Phong half-vector with view=(0,0,1)
      let hx = lx, hy = ly, hz = lz + 1.0;
      const hInv = 1.0 / Math.sqrt(hx * hx + hy * hy + hz * hz);
      const spec = Math.pow(Math.max(0.0, nx * hx * hInv + ny * hy * hInv + nz * hz * hInv), 28.0);
      // Caustic shimmer on wave curvature / bright crests
      const crest = Math.max(0.0, hc * 2.2);
      const caustic = Math.min(1.0, Math.max(0.0, (dhx * dhx + dhy * dhy) * 0.45 + crest * 0.55));

      const r = Math.min(255, Math.round(8 + 26 * diff + 45 * caustic + 230 * spec));
      const g = Math.min(255, Math.round(44 + 88 * diff + 110 * caustic + 245 * spec));
      const b = Math.min(255, Math.round(86 + 115 * diff + 95 * caustic + 255 * spec));
      px[p4] = r; px[p4 + 1] = g; px[p4 + 2] = b; px[p4 + 3] = 255;
    }}
  }}
  offCtx.putImageData(img, 0, 0);
  targetCtx.save();
  targetCtx.imageSmoothingEnabled = true;
  targetCtx.imageSmoothingQuality = "high";
  targetCtx.clearRect(0, 0, targetCtx.canvas.width, targetCtx.canvas.height);
  targetCtx.drawImage(off, 0, 0, targetCtx.canvas.width, targetCtx.canvas.height);
  drawObstacleOverlay(targetCtx, obsU8, h, w);
  targetCtx.restore();
}}

function renderRight(sc, f) {{
  const h = sc.h, w = sc.w;
  const gt = sc.gt_0[f];
  const pr = sc.pred_0[f];
  const curl = sc.pred_curl[f];
  const obs = sc.obstacle;
  if (off.width !== w || off.height !== h) {{ off.width = w; off.height = h; }}
  const img = offCtx.createImageData(w, h);
  const px = img.data;
  for (let i = 0; i < h * w; i++) {{
    const p4 = i * 4;
    if (obs[i]) {{
      px[p4] = 42; px[p4 + 1] = 56; px[p4 + 2] = 78; px[p4 + 3] = 255;
      continue;
    }}
    const diff = Math.min(255, Math.abs(gt[i] - pr[i]) * 4);
    const c3 = curl[i] * 3;
    if (rightMode === "vorticity") {{
      px[p4] = VORT_LUT[c3]; px[p4 + 1] = VORT_LUT[c3 + 1]; px[p4 + 2] = VORT_LUT[c3 + 2]; px[p4 + 3] = 255;
    }} else if (rightMode === "diff") {{
      const l3 = diff * 3;
      px[p4] = PALETTES.ember_gold[l3]; px[p4 + 1] = PALETTES.ember_gold[l3 + 1]; px[p4 + 2] = PALETTES.ember_gold[l3 + 2]; px[p4 + 3] = 255;
    }} else {{
      const a = diff / 255;
      px[p4]     = Math.min(255, Math.round(VORT_LUT[c3] * 0.70 + 255 * a * 0.85));
      px[p4 + 1] = Math.min(255, Math.round(VORT_LUT[c3 + 1] * 0.70 + 75 * a * 0.45));
      px[p4 + 2] = Math.min(255, Math.round(VORT_LUT[c3 + 2] * 0.70 + 215 * a * 0.80));
      px[p4 + 3] = 255;
    }}
  }}
  offCtx.putImageData(img, 0, 0);
  ctxRight.save();
  ctxRight.imageSmoothingEnabled = true;
  ctxRight.imageSmoothingQuality = "high";
  ctxRight.clearRect(0, 0, cvRight.width, cvRight.height);
  ctxRight.drawImage(off, 0, 0, cvRight.width, cvRight.height);
  drawObstacleOverlay(ctxRight, obs, h, w);
  ctxRight.restore();
}}

function drawCurrentFrame() {{
  const sc = DATA.scenarios[activeIdx];
  const f = Math.max(0, Math.min(sc.n_frames - 1, frameIdx));
  if (sc.regime === "water") {{
    renderWater(ctxGt, sc.gt_0[f], sc.obstacle, sc.h, sc.w);
    renderWater(ctxPred, sc.pred_0[f], sc.obstacle, sc.h, sc.w);
  }} else {{
    const lut = PALETTES[paletteKey];
    renderSmoke(ctxGt, sc.gt_0[f], sc.obstacle, sc.h, sc.w, lut);
    renderSmoke(ctxPred, sc.pred_0[f], sc.obstacle, sc.h, sc.w, lut);
  }}
  renderRight(sc, f);

  document.getElementById("frame-slider").value = f;
  document.getElementById("frame-readout").textContent = `Frame ${{f}} / ${{sc.n_frames - 1}}`;
  document.getElementById("live-metrics").textContent =
    `PSNR ${{sc.frame_psnr[f].toFixed(1)}} dB · SSIM ${{sc.frame_ssim[f].toFixed(3)}} · RMSE ${{sc.frame_rmse[f].toFixed(4)}}`;
}}

function rebuildTabs() {{
  const tabs = document.getElementById("scenario-tabs");
  tabs.innerHTML = "";
  DATA.scenarios.forEach((sc, i) => {{
    if (sc.regime !== activeRegime) return;
    const btn = document.createElement("button");
    btn.className = "tab-btn" + (i === activeIdx ? " active" : "");
    btn.textContent = sc.title;
    btn.onclick = () => selectScenario(i);
    tabs.appendChild(btn);
  }});
}}

function selectRegime(reg) {{
  activeRegime = reg;
  document.getElementById("reg-smoke").className = "regime-btn" + (reg === "smoke" ? " active-smoke" : "");
  document.getElementById("reg-water").className = "regime-btn" + (reg === "water" ? " active-water" : "");
  const firstIdx = DATA.scenarios.findIndex(s => s.regime === reg);
  if (firstIdx >= 0) selectScenario(firstIdx);
}}

function selectScenario(idx) {{
  activeIdx = idx;
  frameIdx = 0;
  const sc = DATA.scenarios[activeIdx];
  activeRegime = sc.regime;
  document.getElementById("reg-smoke").className = "regime-btn" + (activeRegime === "smoke" ? " active-smoke" : "");
  document.getElementById("reg-water").className = "regime-btn" + (activeRegime === "water" ? " active-water" : "");
  rebuildTabs();

  document.getElementById("frame-slider").max = sc.n_frames - 1;
  const isWater = sc.regime === "water";
  document.getElementById("title-gt").textContent = isWater ? "Ground-Truth Shallow-Water PDE" : "Ground-Truth Stable Fluids";
  document.getElementById("tag-gt").textContent = isWater ? "16-Substep SWE + 20-Iter Smooth" : "30-Iter Pressure Projection";
  document.getElementById("foot-gt-l").textContent = isWater ? "2D Shallow-Water Wave Solver" : "Jos Stam 2D Navier-Stokes";
  document.getElementById("foot-gt-r").textContent = isWater
    ? `${{DATA.solvers.water_ms.toFixed(2)}} ms · ${{DATA.solvers.water_fps.toFixed(0)}} FPS`
    : `${{DATA.solvers.smoke_ms.toFixed(2)}} ms · ${{DATA.solvers.smoke_fps.toFixed(0)}} FPS`;
  document.getElementById("scenario-desc").innerHTML =
    `<strong>${{sc.title}}</strong> <span style="color:${{isWater ? '#22d3ee' : '#fb923c'}}">[${{sc.badge}}]</span> — ${{sc.subtitle}} ` +
    `· 30-step Avg PSNR: <strong>${{sc.summary.rollout_30_psnr.toFixed(2)}} dB</strong> · ` +
    `30-step Avg SSIM: <strong>${{sc.summary.rollout_30_ssim.toFixed(4)}}</strong>`;
  drawCurrentFrame();
}}

function initUI() {{
  const bm = DATA.best_model;
  const sv = DATA.solvers;
  document.getElementById("header-pills").innerHTML = `
    <span class="pill">Grid ${{sv.grid}} · Dual Smoke + Water · Zero-PyTorch ONNX</span>
    <span class="pill green">${{bm.onnx_fps.toFixed(0)}} FPS (${{bm.speedup_smoke.toFixed(1)}}x Smoke / ${{bm.speedup_water.toFixed(1)}}x Water / ${{bm.speedup_pytorch.toFixed(1)}}x PT)</span>
    <span class="pill fire">Smoke ${{bm.smoke_30_psnr.toFixed(1)}} dB · Water ${{bm.water_30_psnr.toFixed(1)}} dB (30-Step)</span>
  `;

  document.getElementById("hud-grid").innerHTML = `
    <div class="hud-card"><div class="hud-label">Hero Architecture</div><div class="hud-val c-cyan" style="font-size:15px">${{bm.label}}</div><div class="hud-sub">${{(bm.params/1e6).toFixed(2)}}M tot / ${{(bm.active_params/1e6).toFixed(2)}}M active · diff ${{bm.onnx_max_diff.toExponential(1)}}</div></div>
    <div class="hud-card"><div class="hud-label">Unified ONNX FPS</div><div class="hud-val c-green">${{bm.onnx_fps.toFixed(0)}} FPS</div><div class="hud-sub">${{bm.onnx_ms.toFixed(3)}} ms/frame (3 CPU threads)</div></div>
    <div class="hud-card"><div class="hud-label">Speedup vs Solvers</div><div class="hud-val c-fire">${{bm.speedup_smoke.toFixed(2)}}x / ${{bm.speedup_water.toFixed(2)}}x</div><div class="hud-sub">Smoke ${{sv.smoke_ms.toFixed(2)}}ms · Water ${{sv.water_ms.toFixed(2)}}ms</div></div>
    <div class="hud-card"><div class="hud-label">Speedup vs PyTorch</div><div class="hud-val c-purple">${{bm.speedup_pytorch.toFixed(2)}}x</div><div class="hud-sub">PyTorch CPU: ${{bm.pytorch_ms.toFixed(2)}}ms (${{bm.pytorch_fps.toFixed(0)}} FPS)</div></div>
    <div class="hud-card"><div class="hud-label">Smoke 30-Step Realism</div><div class="hud-val c-fire">${{bm.smoke_30_psnr.toFixed(2)}} dB</div><div class="hud-sub">SSIM ${{bm.smoke_30_ssim.toFixed(4)}} · 50f stable</div></div>
    <div class="hud-card"><div class="hud-label">Water 30-Step Realism</div><div class="hud-val c-cyan">${{bm.water_30_psnr.toFixed(2)}} dB</div><div class="hud-sub">SSIM ${{bm.water_30_ssim.toFixed(4)}} · 50f stable</div></div>
  `;
  document.getElementById("foot-pred-r").textContent = `${{bm.onnx_ms.toFixed(3)}} ms · ${{bm.onnx_fps.toFixed(0)}} FPS`;

  let aHtml = `<thead><tr><th>Architecture (.graph.json)</th><th>Tot/Act</th><th>Smoke 30s</th><th>Water 30s</th><th>Mean SSIM</th><th>ONNX FPS</th><th>vs Smoke / PT</th></tr></thead><tbody>`;
  DATA.arch_table.forEach(r => {{
    aHtml += `<tr class="${{r.is_best ? 'best-row' : ''}}"><td>${{r.label}}</td><td>${{(r.params/1e6).toFixed(2)}}M / ${{(r.active_params/1e6).toFixed(2)}}M</td><td>${{r.smoke_psnr_30.toFixed(2)}} dB</td><td>${{r.water_psnr_30.toFixed(2)}} dB</td><td>${{r.overall_ssim_30.toFixed(4)}}</td><td>${{r.onnx_fps.toFixed(0)}}</td><td>${{r.speedup_smoke.toFixed(2)}}x / ${{r.speedup_pt.toFixed(1)}}x</td></tr>`;
  }});
  aHtml += `</tbody>`;
  document.getElementById("arch-table").innerHTML = aHtml;

  let sHtml = `<thead><tr><th>Rung</th><th>Tot/Act</th><th>Smoke 30s</th><th>Water 30s</th><th>ONNX FPS</th><th>ΔPSNR/+1M</th></tr></thead><tbody>`;
  DATA.scaling.forEach(r => {{
    sHtml += `<tr class="${{r.is_sweet_spot ? 'best-row' : ''}}"><td>${{r.rung}}${{r.is_sweet_spot ? ' ★' : ''}}</td><td>${{(r.param_count/1e6).toFixed(2)}}M/${{(r.active_param_count/1e6).toFixed(2)}}M</td><td>${{r.smoke_30step_psnr.toFixed(2)}}</td><td>${{r.water_30step_psnr.toFixed(2)}}</td><td>${{r.onnx_3t_fps.toFixed(0)}}</td><td>${{r.marginal_psnr_per_mparam !== null ? (r.marginal_psnr_per_mparam >= 0 ? '+' : '') + r.marginal_psnr_per_mparam.toFixed(2) : 'base'}}</td></tr>`;
  }});
  sHtml += `</tbody>`;
  document.getElementById("scale-table").innerHTML = sHtml;

  document.getElementById("reg-smoke").onclick = () => selectRegime("smoke");
  document.getElementById("reg-water").onclick = () => selectRegime("water");
  document.getElementById("btn-play").onclick = () => {{ playing = !playing; document.getElementById("btn-play").textContent = playing ? "Pause" : "Play"; }};
  document.getElementById("btn-step").onclick = () => {{ playing = false; document.getElementById("btn-play").textContent = "Play"; frameIdx = (frameIdx + 1) % DATA.scenarios[activeIdx].n_frames; drawCurrentFrame(); }};
  document.getElementById("btn-reset").onclick = () => {{ frameIdx = 0; drawCurrentFrame(); }};
  document.getElementById("btn-loop").onclick = (e) => {{ looping = !looping; e.target.textContent = looping ? "Loop: ON" : "Loop: OFF"; e.target.classList.toggle("active-toggle", looping); }};
  document.getElementById("speed-slider").oninput = (e) => {{ playFps = parseInt(e.target.value, 10); document.getElementById("speed-label").textContent = playFps + " fps"; }};
  document.getElementById("palette-select").onchange = (e) => {{ paletteKey = e.target.value; drawCurrentFrame(); }};
  document.getElementById("right-mode").onchange = (e) => {{ rightMode = e.target.value; drawCurrentFrame(); }};
  document.getElementById("frame-slider").oninput = (e) => {{ frameIdx = parseInt(e.target.value, 10); drawCurrentFrame(); }};

  selectScenario(0);
  requestAnimationFrame(loopTick);
}}

function loopTick(now) {{
  if (playing && (now - lastTick) >= (1000 / playFps)) {{
    lastTick = now;
    const sc = DATA.scenarios[activeIdx];
    if (frameIdx + 1 < sc.n_frames) frameIdx++;
    else if (looping) frameIdx = 0;
    else {{ playing = false; document.getElementById("btn-play").textContent = "Play"; }}
    drawCurrentFrame();
  }}
  requestAnimationFrame(loopTick);
}}

initUI();
</script>
</body>
</html>
"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
