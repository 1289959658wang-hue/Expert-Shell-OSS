"""Standalone dark-mode HTML5 Canvas 3D Perspective Quadrotor Replay Viewer generator.

Zero external CDN dependencies — pure self-contained HTML + CSS + Canvas 2D 3D projection JS
with mouse drag-to-orbit, scroll zoom, 3-regime switcher, animated 3D quadrotors (arms, rotors,
body axes, ground shadows), 3D Figure-8 path & gate hoops, animated 3D wind gust arrows,
Motor #1 fault alert, live 3D position error graph, 4-rotor thrust bars, and latency us HUD.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>expert-shell Showcase 4 — 3D 6-DoF Quadrotor Flight Control Replay</title>
<style>
  :root {
    --bg: #070b14;
    --panel: #0d1424;
    --panel2: #121c31;
    --border: #1e2d4a;
    --text: #e2e8f0;
    --muted: #8fa3c4;
    --cyan: #22d3ee;
    --emerald: #34d399;
    --coral: #fb7185;
    --amber: #fbbf24;
    --red: #ef4444;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Inter", monospace, sans-serif;
    height: 100vh;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 18px;
    background: linear-gradient(90deg, #0b1222 0%, #101b33 100%);
    border-bottom: 1px solid var(--border);
    gap: 12px;
    flex-shrink: 0;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .badge {
    background: rgba(34, 211, 238, 0.14);
    border: 1px solid rgba(34, 211, 238, 0.45);
    color: var(--cyan);
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
  }
  .brand h1 {
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.01em;
  }
  .brand .sub {
    font-size: 11px;
    color: var(--muted);
  }
  .regime-tabs {
    display: flex;
    gap: 6px;
  }
  .tab-btn {
    background: var(--panel2);
    color: var(--muted);
    border: 1px solid var(--border);
    padding: 6px 12px;
    border-radius: 7px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s;
  }
  .tab-btn:hover { border-color: var(--cyan); color: var(--text); }
  .tab-btn.active {
    background: rgba(34, 211, 238, 0.16);
    border-color: var(--cyan);
    color: #fff;
    box-shadow: 0 0 12px rgba(34, 211, 238, 0.22);
  }
  .main {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 380px;
    min-height: 0;
  }
  .viewport-wrap {
    position: relative;
    background: radial-gradient(circle at 50% 35%, #111c33 0%, #070b14 75%);
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  #canvas3d {
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }
  #canvas3d:active { cursor: grabbing; }
  .hud-top-left {
    position: absolute;
    top: 12px;
    left: 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    pointer-events: none;
  }
  .legend-card {
    background: rgba(13, 20, 36, 0.84);
    border: 1px solid var(--border);
    backdrop-filter: blur(6px);
    padding: 8px 12px;
    border-radius: 8px;
    font-size: 12px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
  }
  .leg-item { display: flex; align-items: center; gap: 6px; font-weight: 600; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  .alert-banner {
    display: none;
    align-items: center;
    gap: 8px;
    padding: 7px 12px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.03em;
    animation: pulseWarn 0.9s infinite alternate;
  }
  .alert-fault {
    background: rgba(239, 68, 68, 0.22);
    border: 1px solid rgba(239, 68, 68, 0.8);
    color: #fecaca;
  }
  .alert-gust {
    background: rgba(251, 191, 36, 0.18);
    border: 1px solid rgba(251, 191, 36, 0.75);
    color: #fde68a;
  }
  @keyframes pulseWarn {
    from { opacity: 0.78; transform: scale(1.0); }
    to   { opacity: 1.0;  transform: scale(1.015); }
  }
  .hud-top-right {
    position: absolute;
    top: 12px;
    right: 14px;
    display: flex;
    gap: 6px;
  }
  .cam-btn {
    background: rgba(13, 20, 36, 0.84);
    border: 1px solid var(--border);
    color: var(--muted);
    padding: 5px 9px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
  }
  .cam-btn:hover, .cam-btn.active {
    border-color: var(--cyan);
    color: #fff;
    background: rgba(34, 211, 238, 0.16);
  }
  .hud-bottom {
    position: absolute;
    left: 14px;
    right: 14px;
    bottom: 12px;
    background: rgba(13, 20, 36, 0.90);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 14px;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .ctrl-btn {
    background: var(--panel2);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 5px 11px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
  }
  .ctrl-btn:hover { border-color: var(--cyan); }
  .ctrl-btn.primary { background: rgba(34, 211, 238, 0.22); border-color: var(--cyan); color: #fff; }
  #scrubber {
    flex: 1;
    accent-color: var(--cyan);
    cursor: pointer;
  }
  .time-readout {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px;
    color: var(--cyan);
    min-width: 92px;
    text-align: right;
  }
  .sidebar {
    background: var(--panel);
    border-left: 1px solid var(--border);
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    overflow-y: auto;
  }
  .card {
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 10px 12px;
  }
  .card-title {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    font-weight: 700;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 7px;
  }
  .kpi {
    background: rgba(7, 11, 20, 0.6);
    border: 1px solid rgba(30, 45, 74, 0.9);
    border-radius: 7px;
    padding: 7px 9px;
  }
  .kpi .lbl { font-size: 10px; color: var(--muted); text-transform: uppercase; }
  .kpi .val {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 15px;
    font-weight: 700;
    margin-top: 2px;
  }
  .kpi .subv { font-size: 10px; color: var(--muted); margin-top: 1px; }
  .val-cyan { color: var(--cyan); }
  .val-emerald { color: var(--emerald); }
  .val-coral { color: var(--coral); }
  .val-amber { color: var(--amber); }
  .budget-bar-wrap {
    margin-top: 8px;
    background: #070b14;
    border-radius: 6px;
    height: 10px;
    overflow: hidden;
    border: 1px solid var(--border);
    position: relative;
  }
  .budget-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--emerald), var(--cyan));
    border-radius: 5px;
  }
  .motor-row {
    display: grid;
    grid-template-columns: 62px 1fr 44px;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
    font-size: 11px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  .motor-row:last-child { margin-bottom: 0; }
  .bar-track {
    height: 12px;
    background: #070b14;
    border-radius: 4px;
    border: 1px solid var(--border);
    position: relative;
    overflow: hidden;
  }
  .bar-champ {
    position: absolute;
    top: 0; left: 0; bottom: 50%;
    background: var(--cyan);
  }
  .bar-pid {
    position: absolute;
    top: 50%; left: 0; bottom: 0;
    background: var(--coral);
  }
  .fault-tag {
    color: #fecaca;
    background: rgba(239, 68, 68, 0.25);
    border: 1px solid rgba(239, 68, 68, 0.7);
    padding: 1px 4px;
    border-radius: 4px;
    font-size: 9px;
    font-weight: 700;
  }
  #errChart {
    width: 100%;
    height: 128px;
    display: block;
    background: #070b14;
    border-radius: 6px;
    border: 1px solid var(--border);
  }
  table.mini {
    width: 100%;
    border-collapse: collapse;
    font-size: 11px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  table.mini th, table.mini td {
    padding: 4px 4px;
    border-bottom: 1px solid rgba(30, 45, 74, 0.65);
    text-align: right;
  }
  table.mini th:first-child, table.mini td:first-child { text-align: left; }
  table.mini th { color: var(--muted); font-weight: 600; font-size: 10px; }
  .hint {
    position: absolute;
    bottom: 62px;
    right: 16px;
    font-size: 11px;
    color: rgba(143, 163, 196, 0.72);
    pointer-events: none;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="badge">EXPERT-SHELL · ONNX 200Hz</span>
    <div>
      <h1>3D 6-DoF Quadrotor Flight Control — Wind Gusts &amp; Motor Degradation</h1>
      <div class="sub" id="subtitleText">Exact 17D Rigid-Body RK4 · Zero Privileged Wind/Fault Inputs</div>
    </div>
  </div>
  <div class="regime-tabs" id="regimeTabs"></div>
</header>

<div class="main">
  <div class="viewport-wrap">
    <canvas id="canvas3d"></canvas>
    <div class="hud-top-left">
      <div class="legend-card">
        <span class="leg-item"><span class="dot" style="background:var(--cyan)"></span><span id="champLabel">ONNX Champion</span></span>
        <span class="leg-item"><span class="dot" style="background:var(--coral)"></span>Classical Cascaded PID</span>
        <span class="leg-item"><span class="dot" style="background:var(--emerald)"></span>Target 3D Figure-8 &amp; Hoops</span>
        <span class="leg-item"><span class="dot" style="background:var(--amber)"></span>3D Wind Gust Vectors</span>
      </div>
      <div class="alert-banner alert-fault" id="faultBanner">
        ⚠ MOTOR #1 FAULT ACTIVE: -22% THRUST EFFICIENCY (η₁ = 0.78) — ONLINE ADAPTATION ENGAGED
      </div>
      <div class="alert-banner alert-gust" id="gustBanner">
        💨 3D WIND GUST SHEAR: <span id="gustSpeedTxt">0.0</span> m/s
      </div>
    </div>
    <div class="hud-top-right">
      <button class="cam-btn active" onclick="setCamPreset('iso', this)">Isometric</button>
      <button class="cam-btn" onclick="setCamPreset('top', this)">Top-Down</button>
      <button class="cam-btn" onclick="setCamPreset('side', this)">Side</button>
      <button class="cam-btn" onclick="setCamPreset('chase', this)">Chase</button>
    </div>
    <div class="hint">Drag to orbit 3D camera · Scroll to zoom</div>
    <div class="hud-bottom">
      <button class="ctrl-btn primary" id="btnPlay" onclick="togglePlay()">⏸ Pause</button>
      <button class="ctrl-btn" onclick="resetPlayback()">↺ Reset</button>
      <button class="ctrl-btn" id="btnSpeed" onclick="cycleSpeed()">1.0×</button>
      <input type="range" id="scrubber" min="0" max="100" value="0" />
      <span class="time-readout" id="timeReadout">t = 0.00 s</span>
    </div>
  </div>

  <aside class="sidebar">
    <div class="card">
      <div class="card-title">
        <span>Zero-PyTorch ONNX Control Loop HUD</span>
        <span style="color:var(--emerald)" id="parityBadge">PARITY OK</span>
      </div>
      <div class="kpi-grid">
        <div class="kpi">
          <div class="lbl">ONNX Latency P50</div>
          <div class="val val-cyan" id="kpiP50">-- µs</div>
          <div class="subv" id="kpiP95">P95: -- µs</div>
        </div>
        <div class="kpi">
          <div class="lbl">Max Control Rate</div>
          <div class="val val-emerald" id="kpiHz">-- Hz</div>
          <div class="subv">Budget: 200Hz (5000 µs)</div>
        </div>
        <div class="kpi">
          <div class="lbl">Live 3D Err (ONNX)</div>
          <div class="val val-cyan" id="kpiErrChamp">0.00 m</div>
          <div class="subv" id="kpiStateChamp">STATUS: NOMINAL</div>
        </div>
        <div class="kpi">
          <div class="lbl">Live 3D Err (PID)</div>
          <div class="val val-coral" id="kpiErrPid">0.00 m</div>
          <div class="subv" id="kpiStatePid">STATUS: NOMINAL</div>
        </div>
      </div>
      <div class="budget-bar-wrap" title="Fraction of 200Hz (5000 us) CPU budget consumed">
        <div class="budget-bar-fill" id="budgetFill" style="width: 4%;"></div>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:10px;color:var(--muted);margin-top:4px;">
        <span id="budgetTxt">CPU Budget Used: --%</span>
        <span id="windLiveTxt">Wind: 0.0 m/s</span>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>Live 3D Position Error (m)</span>
        <span style="font-size:10px;color:var(--muted)">Top=Champ · Coral=PID</span>
      </div>
      <canvas id="errChart" width="340" height="128"></canvas>
    </div>

    <div class="card">
      <div class="card-title">
        <span>4-Rotor Thrust Commands (Top=ONNX, Bottom=PID)</span>
        <span id="effReadout" style="color:var(--amber)">η₁=100%</span>
      </div>
      <div id="motorBars"></div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>Held-Out 3-Regime Benchmark (60 Episodes)</span>
        <span style="color:var(--purple)" id="champParams">-- params</span>
      </div>
      <table class="mini" id="benchTable"></table>
    </div>
  </aside>
</div>

<script>
const REPLAY_DATA = __REPLAY_JSON__;

const canvas = document.getElementById('canvas3d');
const ctx = canvas.getContext('2d');
const errCanvas = document.getElementById('errChart');
const errCtx = errCanvas.getContext('2d');

let activeRegimeKey = REPLAY_DATA.default_regime || Object.keys(REPLAY_DATA.episodes)[0];
let frameIdx = 0;
let playing = true;
let speedMult = 1.0;
let lastTs = 0;
let accTime = 0;

// Orbit Camera State
let camYaw = -0.68;
let camPitch = 0.46;
let camDist = 11.8;
let camTarget = [0.0, 0.0, 2.3];
let chaseMode = false;
let dragging = false;
let lastMouse = [0, 0];

function resizeCanvas() {
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(300, Math.floor(rect.width * dpr));
  canvas.height = Math.max(300, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener('resize', resizeCanvas);

canvas.addEventListener('mousedown', (e) => {
  dragging = true;
  chaseMode = false;
  lastMouse = [e.clientX, e.clientY];
});
window.addEventListener('mouseup', () => { dragging = false; });
window.addEventListener('mousemove', (e) => {
  if (!dragging) return;
  const dx = e.clientX - lastMouse[0];
  const dy = e.clientY - lastMouse[1];
  lastMouse = [e.clientX, e.clientY];
  camYaw -= dx * 0.008;
  camPitch = Math.max(-0.2, Math.min(1.48, camPitch + dy * 0.008));
});
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  camDist = Math.max(4.5, Math.min(24.0, camDist * (1 + e.deltaY * 0.001)));
}, { passive: false });

function setCamPreset(mode, btn) {
  document.querySelectorAll('.cam-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  chaseMode = (mode === 'chase');
  if (mode === 'iso')  { camYaw = -0.68; camPitch = 0.46; camDist = 11.8; camTarget = [0, 0, 2.3]; }
  if (mode === 'top')  { camYaw = -Math.PI / 2; camPitch = 1.46; camDist = 13.0; camTarget = [0, 0, 2.3]; }
  if (mode === 'side') { camYaw = 0.0; camPitch = 0.14; camDist = 12.2; camTarget = [0, 0, 2.4]; }
}

function togglePlay() {
  playing = !playing;
  document.getElementById('btnPlay').textContent = playing ? '⏸ Pause' : '▶ Play';
}
function resetPlayback() {
  frameIdx = 0;
  accTime = 0;
}
function cycleSpeed() {
  const speeds = [0.25, 0.5, 1.0, 1.5];
  const i = (speeds.indexOf(speedMult) + 1) % speeds.length;
  speedMult = speeds[i];
  document.getElementById('btnSpeed').textContent = speedMult.toFixed(2).replace(/\.00$/, '.0') + '×';
}

document.getElementById('scrubber').addEventListener('input', (e) => {
  frameIdx = parseInt(e.target.value, 10) || 0;
});

function buildUI() {
  const meta = REPLAY_DATA.champion;
  document.getElementById('champLabel').textContent = `ONNX Champion (${meta.label})`;
  document.getElementById('subtitleText').textContent =
    `Exact 17D Rigid-Body RK4 @ 200Hz · Champion: ${meta.label} (${meta.params.toLocaleString()} params) · Zero Wind/Fault Hints`;
  document.getElementById('kpiP50').textContent = `${meta.p50_us.toFixed(0)} µs`;
  document.getElementById('kpiP95').textContent = `P95: ${meta.p95_us.toFixed(0)} µs`;
  document.getElementById('kpiHz').textContent = `${Math.round(meta.max_hz).toLocaleString()} Hz`;
  document.getElementById('parityBadge').textContent = `DIFF ${meta.onnx_max_diff.toExponential(1)}`;
  const pct = Math.min(100, (meta.p50_us / 5000.0) * 100.0);
  document.getElementById('budgetFill').style.width = `${Math.max(2, pct).toFixed(1)}%`;
  document.getElementById('budgetTxt').textContent = `200Hz Budget Used: ${pct.toFixed(2)}%`;
  document.getElementById('champParams').textContent = `${meta.params.toLocaleString()} params`;

  // Regime tabs
  const tabsEl = document.getElementById('regimeTabs');
  tabsEl.innerHTML = '';
  for (const key of Object.keys(REPLAY_DATA.episodes)) {
    const ep = REPLAY_DATA.episodes[key];
    const btn = document.createElement('button');
    btn.className = 'tab-btn' + (key === activeRegimeKey ? ' active' : '');
    btn.textContent = ep.title;
    btn.onclick = () => {
      activeRegimeKey = key;
      frameIdx = 0;
      accTime = 0;
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('scrubber').max = ep.frames.length - 1;
    };
    tabsEl.appendChild(btn);
  }
  document.getElementById('scrubber').max = REPLAY_DATA.episodes[activeRegimeKey].frames.length - 1;

  // Motor bars skeleton
  const mb = document.getElementById('motorBars');
  const mLabels = ['M1 (FR)', 'M2 (FL)', 'M3 (RL)', 'M4 (RR)'];
  mb.innerHTML = mLabels.map((lbl, i) => `
    <div class="motor-row">
      <span id="mlbl${i}">${lbl}</span>
      <div class="bar-track">
        <div class="bar-champ" id="mbarC${i}" style="width:38%"></div>
        <div class="bar-pid" id="mbarP${i}" style="width:38%"></div>
      </div>
      <span id="mval${i}" style="text-align:right;color:var(--cyan)">38%</span>
    </div>
  `).join('');

  // Mini held-out benchmark table
  const tbl = document.getElementById('benchTable');
  let html = `<thead><tr><th>Controller</th><th>G2 Crash</th><th>G2 RMSE</th><th>G3 Crash</th><th>G3 RMSE</th><th>P50 µs</th></tr></thead><tbody>`;
  for (const row of REPLAY_DATA.summary_table) {
    const hl = row.is_champion ? ' style="color:var(--cyan);font-weight:700;"' : (row.is_pid ? ' style="color:var(--coral);"' : '');
    html += `<tr${hl}><td>${row.short_name}</td><td>${row.g2_crash.toFixed(0)}%</td><td>${row.g2_rmse.toFixed(2)}m</td><td>${row.g3_crash.toFixed(0)}%</td><td>${row.g3_rmse.toFixed(2)}m</td><td>${row.p50_us ? Math.round(row.p50_us) : 'PID'}</td></tr>`;
  }
  html += `</tbody>`;
  tbl.innerHTML = html;
}

// 3D Camera Projection
function project3D(pt, W, H) {
  const cx = camTarget[0] + camDist * Math.cos(camPitch) * Math.cos(camYaw);
  const cy = camTarget[1] + camDist * Math.cos(camPitch) * Math.sin(camYaw);
  const cz = camTarget[2] + camDist * Math.sin(camPitch);

  // Forward, right, up vectors (Z-up world)
  let fx = camTarget[0] - cx, fy = camTarget[1] - cy, fz = camTarget[2] - cz;
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;

  // right = forward x [0, 0, 1]
  let rx = fy, ry = -fx, rz = 0;
  const rl = Math.hypot(rx, ry) || 1;
  rx /= rl; ry /= rl;

  // up = right x forward
  const ux = ry * fz - rz * fy;
  const uy = rz * fx - rx * fz;
  const uz = rx * fy - ry * fx;

  const dx = pt[0] - cx, dy = pt[1] - cy, dz = pt[2] - cz;
  const zc = dx * fx + dy * fy + dz * fz;
  if (zc < 0.2) return null;
  const xc = dx * rx + dy * ry + dz * rz;
  const yc = dx * ux + dy * uy + dz * uz;
  const fov = Math.min(W, H) * 0.92;
  return [W * 0.5 + (xc / zc) * fov, H * 0.52 - (yc / zc) * fov, zc];
}

function drawLine3D(a, b, W, H, color, width = 1.5, dash = null) {
  const pa = project3D(a, W, H);
  const pb = project3D(b, W, H);
  if (!pa || !pb) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(pa[0], pa[1]);
  ctx.lineTo(pb[0], pb[1]);
  ctx.stroke();
  ctx.restore();
}

function drawHoop3D(hoop, W, H, passed) {
  const c = hoop.center;
  const n = hoop.normal;
  const r = hoop.radius;
  // Orthonormal basis (u, v) in hoop plane
  let ux = -n[1], uy = n[0], uz = 0;
  const ul = Math.hypot(ux, uy) || 1;
  ux /= ul; uy /= ul;
  const vx = n[1] * uz - n[2] * uy;
  const vy = n[2] * ux - n[0] * uz;
  const vz = n[0] * uy - n[1] * ux;

  const segs = 28;
  ctx.save();
  ctx.strokeStyle = passed ? 'rgba(52, 211, 153, 0.92)' : 'rgba(56, 189, 248, 0.48)';
  ctx.lineWidth = passed ? 2.6 : 1.7;
  ctx.beginPath();
  let started = false;
  for (let i = 0; i <= segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    const ca = Math.cos(a), sa = Math.sin(a);
    const p = [
      c[0] + r * (ca * ux + sa * vx),
      c[1] + r * (ca * uy + sa * vy),
      c[2] + r * (ca * uz + sa * vz),
    ];
    const pr = project3D(p, W, H);
    if (!pr) continue;
    if (!started) { ctx.moveTo(pr[0], pr[1]); started = true; }
    else ctx.lineTo(pr[0], pr[1]);
  }
  ctx.stroke();
  // Gate pedestal line to ground
  drawLine3D([c[0], c[1], 0], [c[0], c[1], Math.max(0, c[2] - r)], W, H, 'rgba(56,189,248,0.16)', 1.0, [3, 4]);
  ctx.restore();
}

function drawQuadrotor3D(drone, W, H, color, label, faultActive, timeSec) {
  const p = drone.p;
  const R = drone.R; // 9 floats row-major
  const u = drone.u;
  const crashed = drone.crashed;

  // Ground shadow + drop line
  const pShadow = project3D([p[0], p[1], 0.01], W, H);
  if (pShadow) {
    ctx.save();
    ctx.fillStyle = crashed ? 'rgba(239, 68, 68, 0.35)' : 'rgba(0, 0, 0, 0.45)';
    ctx.beginPath();
    ctx.ellipse(pShadow[0], pShadow[1], 14, 7, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
  drawLine3D([p[0], p[1], 0.01], p, W, H, crashed ? 'rgba(239,68,68,0.35)' : 'rgba(148,163,184,0.22)', 1.0, [3, 3]);

  function bodyToWorld(bx, by, bz) {
    return [
      p[0] + R[0] * bx + R[1] * by + R[2] * bz,
      p[1] + R[3] * bx + R[4] * by + R[5] * bz,
      p[2] + R[6] * bx + R[7] * by + R[8] * bz,
    ];
  }

  // Visual arm scale (slightly enlarged for crisp 3D readability)
  const d = 0.30;
  const motors = [
    bodyToWorld( d, -d, 0), // M1 Front-Right
    bodyToWorld( d,  d, 0), // M2 Front-Left
    bodyToWorld(-d,  d, 0), // M3 Rear-Left
    bodyToWorld(-d, -d, 0), // M4 Rear-Right
  ];

  // X-frame arms
  drawLine3D(motors[0], motors[2], W, H, crashed ? '#ef4444' : color, 3.2);
  drawLine3D(motors[1], motors[3], W, H, crashed ? '#ef4444' : color, 3.2);

  // Orientation axes (Nose +X, Left +Y, Thrust +Z)
  drawLine3D(p, bodyToWorld(0.42, 0, 0), W, H, '#f43f5e', 2.0);
  drawLine3D(p, bodyToWorld(0, 0.34, 0), W, H, '#22c55e', 1.6);
  const thrustScale = 0.25 + 0.45 * ((u[0] + u[1] + u[2] + u[3]) * 0.25);
  drawLine3D(p, bodyToWorld(0, 0, thrustScale), W, H, '#38bdf8', 2.0);

  // Rotor disks & thrust glows
  for (let i = 0; i < 4; i++) {
    const pm = project3D(motors[i], W, H);
    if (!pm) continue;
    const isFaultM1 = (i === 0 && faultActive);
    const rad = Math.max(4, (115 / pm[2]) * (0.65 + 0.55 * u[i]));
    ctx.save();
    ctx.strokeStyle = isFaultM1 ? '#ef4444' : (crashed ? '#fb7185' : color);
    ctx.lineWidth = isFaultM1 ? 2.6 : 1.6;
    ctx.fillStyle = isFaultM1
      ? `rgba(239, 68, 68, ${0.25 + 0.25 * Math.sin(timeSec * 20)})`
      : (crashed ? 'rgba(239,68,68,0.18)' : 'rgba(255,255,255,0.10)');
    ctx.beginPath();
    ctx.arc(pm[0], pm[1], rad, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // Center hub + label
  const pc = project3D(p, W, H);
  if (pc) {
    ctx.save();
    ctx.fillStyle = crashed ? '#ef4444' : '#ffffff';
    ctx.beginPath();
    ctx.arc(pc[0], pc[1], 4.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = '700 11px ui-monospace, monospace';
    ctx.fillStyle = crashed ? '#fca5a5' : color;
    ctx.fillText(crashed ? `${label} [CRASHED]` : label, pc[0] + 10, pc[1] - 10);
    ctx.restore();
  }
}

function drawWindArrows3D(wind, W, H, timeSec) {
  const spd = Math.hypot(wind[0], wind[1], wind[2]);
  if (spd < 0.8) return;
  const scale = 0.14;
  const dir = [wind[0] * scale, wind[1] * scale, wind[2] * scale];
  const intensity = Math.min(1.0, spd / 13.0);
  const col = intensity > 0.65
    ? `rgba(251, 146, 60, ${0.35 + 0.45 * intensity})`
    : `rgba(251, 191, 36, ${0.28 + 0.42 * intensity})`;

  const anchors = [
    [-3.2, -2.0, 2.8], [0.0, -2.2, 3.2], [3.2, -2.0, 2.5],
    [-3.2,  2.0, 2.4], [0.0,  2.2, 2.9], [3.2,  2.0, 3.1],
    [-1.5,  0.0, 1.8], [1.5,  0.0, 3.5],
  ];
  const drift = (timeSec * 1.8) % 1.0;
  for (const a of anchors) {
    const s = [
      a[0] + dir[0] * (drift - 0.5),
      a[1] + dir[1] * (drift - 0.5),
      Math.max(0.4, a[2] + dir[2] * (drift - 0.5)),
    ];
    const e = [s[0] + dir[0], s[1] + dir[1], Math.max(0.3, s[2] + dir[2])];
    drawLine3D(s, e, W, H, col, 2.1);
    const pe = project3D(e, W, H);
    const ps = project3D(s, W, H);
    if (pe && ps) {
      const ang = Math.atan2(pe[1] - ps[1], pe[0] - ps[0]);
      ctx.save();
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.moveTo(pe[0], pe[1]);
      ctx.lineTo(pe[0] - 8 * Math.cos(ang - 0.42), pe[1] - 8 * Math.sin(ang - 0.42));
      ctx.lineTo(pe[0] - 8 * Math.cos(ang + 0.42), pe[1] - 8 * Math.sin(ang + 0.42));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
  }
}

function drawErrorChart(ep, curIdx) {
  const W = errCanvas.width, H = errCanvas.height;
  errCtx.clearRect(0, 0, W, H);
  const frames = ep.frames;
  const n = frames.length;
  const maxY = 3.8;

  // Shaded gust intervals
  for (let i = 0; i < n; i++) {
    const w = frames[i].wind;
    const wspd = Math.hypot(w[0], w[1], w[2]);
    if (wspd > 2.5) {
      const x = (i / (n - 1)) * W;
      errCtx.fillStyle = 'rgba(251, 191, 36, 0.10)';
      errCtx.fillRect(x, 0, Math.max(1.5, W / n + 0.5), H);
    }
  }

  // 3.5m crash threshold line
  const yCrash = H - (3.5 / maxY) * (H - 12) - 6;
  errCtx.strokeStyle = 'rgba(239, 68, 68, 0.48)';
  errCtx.setLineDash([4, 3]);
  errCtx.beginPath();
  errCtx.moveTo(0, yCrash); errCtx.lineTo(W, yCrash);
  errCtx.stroke();
  errCtx.setLineDash([]);
  errCtx.fillStyle = 'rgba(239,68,68,0.75)';
  errCtx.font = '10px ui-monospace, monospace';
  errCtx.fillText('3.5m crash limit', 5, yCrash - 3);

  // Fault event vertical line
  if (ep.fault_time > 0 && ep.fault_time < 100) {
    const xF = (ep.fault_time / frames[n - 1].t) * W;
    errCtx.strokeStyle = 'rgba(239, 68, 68, 0.85)';
    errCtx.lineWidth = 1.4;
    errCtx.beginPath();
    errCtx.moveTo(xF, 0); errCtx.lineTo(xF, H);
    errCtx.stroke();
    errCtx.fillStyle = '#fca5a5';
    errCtx.fillText('M1 -22%', Math.min(W - 52, xF + 3), 11);
  }

  function plotSeries(getVal, color) {
    errCtx.strokeStyle = color;
    errCtx.lineWidth = 2.0;
    errCtx.beginPath();
    for (let i = 0; i <= curIdx; i++) {
      const x = (i / (n - 1)) * W;
      const v = Math.min(maxY, getVal(frames[i]));
      const y = H - (v / maxY) * (H - 12) - 6;
      if (i === 0) errCtx.moveTo(x, y); else errCtx.lineTo(x, y);
    }
    errCtx.stroke();
  }
  plotSeries(f => f.pid.err, '#fb7185');
  plotSeries(f => f.champ.err, '#22d3ee');

  // Playhead
  const xp = (curIdx / (n - 1)) * W;
  errCtx.strokeStyle = 'rgba(255,255,255,0.45)';
  errCtx.lineWidth = 1;
  errCtx.beginPath();
  errCtx.moveTo(xp, 0); errCtx.lineTo(xp, H);
  errCtx.stroke();
}

function render(ts) {
  requestAnimationFrame(render);
  const ep = REPLAY_DATA.episodes[activeRegimeKey];
  const frames = ep.frames;
  if (!lastTs) lastTs = ts;
  const dt = Math.min(0.05, (ts - lastTs) / 1000.0);
  lastTs = ts;

  if (playing) {
    accTime += dt * speedMult;
    const stepDt = ep.dt_frame || 0.02;
    while (accTime >= stepDt) {
      accTime -= stepDt;
      frameIdx = (frameIdx + 1) % frames.length;
    }
  }

  const f = frames[frameIdx];
  document.getElementById('scrubber').value = frameIdx;
  document.getElementById('timeReadout').textContent = `t = ${f.t.toFixed(2)} s`;

  if (chaseMode) {
    camTarget = [
      camTarget[0] * 0.88 + f.champ.p[0] * 0.12,
      camTarget[1] * 0.88 + f.champ.p[1] * 0.12,
      camTarget[2] * 0.88 + f.champ.p[2] * 0.12,
    ];
    camDist = 6.5;
  }

  const rect = canvas.parentElement.getBoundingClientRect();
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);

  // 1. Ground grid (10m x 8m at z=0)
  for (let gx = -5; gx <= 5; gx += 1) {
    drawLine3D([gx, -4, 0], [gx, 4, 0], W, H, gx === 0 ? 'rgba(56,189,248,0.22)' : 'rgba(30,45,74,0.55)', 1.0);
  }
  for (let gy = -4; gy <= 4; gy += 1) {
    drawLine3D([-5, gy, 0], [5, gy, 0], W, H, gy === 0 ? 'rgba(56,189,248,0.22)' : 'rgba(30,45,74,0.55)', 1.0);
  }

  // 2. Reference 3D Figure-8 path
  const refPath = ep.ref_path;
  for (let i = 0; i < refPath.length - 1; i++) {
    drawLine3D(refPath[i], refPath[i + 1], W, H, 'rgba(52, 211, 153, 0.34)', 1.5, [4, 4]);
  }

  // 3. 3D Gate Hoops
  for (const hp of ep.hoops) {
    const passed = f.t >= hp.t_nom;
    drawHoop3D(hp, W, H, passed);
  }

  // 4. Target Ghost Sphere
  const pRef = project3D(f.ref_p, W, H);
  if (pRef) {
    ctx.save();
    ctx.strokeStyle = 'rgba(52, 211, 153, 0.9)';
    ctx.fillStyle = 'rgba(52, 211, 153, 0.25)';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(pRef[0], pRef[1], 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // 5. Flight trails (last 110 frames)
  const tStart = Math.max(0, frameIdx - 110);
  for (let i = tStart; i < frameIdx; i++) {
    const a = (i - tStart + 1) / Math.max(1, frameIdx - tStart);
    drawLine3D(frames[i].pid.p, frames[i + 1].pid.p, W, H, `rgba(251, 113, 133, ${(a * 0.65).toFixed(2)})`, 2.0);
    drawLine3D(frames[i].champ.p, frames[i + 1].champ.p, W, H, `rgba(34, 211, 238, ${(a * 0.85).toFixed(2)})`, 2.3);
  }

  // 6. Wind Gust Arrows
  drawWindArrows3D(f.wind, W, H, f.t);

  // 7. 3D Quadrotors
  const faultActive = f.m1_eff < 0.99;
  drawQuadrotor3D(f.pid, W, H, '#fb7185', 'PID', faultActive, f.t);
  drawQuadrotor3D(f.champ, W, H, '#22d3ee', 'ONNX', faultActive, f.t);

  // 8. Update HUD readouts
  const windSpd = Math.hypot(f.wind[0], f.wind[1], f.wind[2]);
  document.getElementById('faultBanner').style.display = faultActive ? 'flex' : 'none';
  const gustEl = document.getElementById('gustBanner');
  gustEl.style.display = windSpd > 2.2 ? 'flex' : 'none';
  document.getElementById('gustSpeedTxt').textContent = windSpd.toFixed(1);
  document.getElementById('windLiveTxt').textContent = `Wind: ${windSpd.toFixed(1)} m/s`;
  document.getElementById('effReadout').textContent = faultActive
    ? `η₁=${Math.round(f.m1_eff * 100)}% (-22% FAULT!)`
    : 'η₁=100% (Nominal)';
  document.getElementById('effReadout').style.color = faultActive ? '#f87171' : '#34d399';

  document.getElementById('kpiErrChamp').textContent = `${f.champ.err.toFixed(2)} m`;
  document.getElementById('kpiStateChamp').textContent = f.champ.crashed
    ? `CRASH: ${f.champ.reason}` : 'STATUS: LOCKED';
  document.getElementById('kpiErrPid').textContent = `${f.pid.err.toFixed(2)} m`;
  document.getElementById('kpiStatePid').textContent = f.pid.crashed
    ? `CRASH: ${f.pid.reason}` : 'STATUS: TRACKING';

  for (let i = 0; i < 4; i++) {
    const uc = f.champ.u[i] * 100;
    const up = f.pid.u[i] * 100;
    document.getElementById(`mbarC${i}`).style.width = `${uc.toFixed(1)}%`;
    document.getElementById(`mbarP${i}`).style.width = `${up.toFixed(1)}%`;
    document.getElementById(`mval${i}`).textContent = `${Math.round(uc)}%`;
    if (i === 0) {
      document.getElementById('mlbl0').innerHTML = faultActive
        ? `M1 <span class="fault-tag">-22%</span>` : 'M1 (FR)';
    }
  }

  drawErrorChart(ep, frameIdx);
}

buildUI();
resizeCanvas();
requestAnimationFrame(render);
</script>
</body>
</html>
"""


def write_replay_html(replay_payload: dict[str, Any], out_path: str | Path) -> Path:
    """Embed compact replay JSON into standalone single-file dark-mode 3D HTML5 viewer."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(replay_payload, separators=(",", ":"), ensure_ascii=False)
    html = HTML_TEMPLATE.replace("__REPLAY_JSON__", blob)
    out.write_text(html, encoding="utf-8")
    return out
