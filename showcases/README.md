# Expert Shell Public Showcases & Benchmarks

**English** | [简体中文](README.zh-CN.md)

> **Core Thesis**: Using **4 completely orthogonal, zero-proprietary-data public domains + 1 isolated PyTorch speed & build benchmark suite** — with **zero edits to `src/expertshell/`** — this directory proves two practical claims:
> 1. **Fast**: Building and sweeping heterogeneous architectures via `.graph.json` cuts Python boilerplate by **`87.3%`** (`0` custom `nn.Module` classes), while zero-PyTorch ONNX Runtime runs up to **`8.93x`–`9.65x`** faster than PyTorch CPU Eager with up to **`11.10x`** faster cold start and **`5.35x`** lower Peak RSS memory.
> 2. **General**: Keeping the exact same **4 model primitives** (`backbone`, `bidir_cnn`, `attention_converge`, `raw_spec_override`), purely swapping `.graph.json` blueprints solves **60Hz tactical tank combat (script distillation + RL)**, **real human cross-modal audio classification + OOD abstention**, **real-time 3D game fluid VFX (water tank + volumetric clouds in Godot 4.7.2)**, and **3D 6-DoF quadrotor flight control under gusts & motor faults**.

---

## 1. Summary Scorecard (38 Showcase `.graph.json` Files — 100% Validated, 0 Errors / 0 Warnings)

| Pillar / Domain | Task & Modalities | Highlighted Capabilities | Verified Key Results | Reports & Viewers |
| :--- | :--- | :--- | :--- | :--- |
| **Pillar 0**<br>[`speed_benchmark/`](speed_benchmark/) | **Build & Runtime Speed**<br>(`25.9K → 75.5M` params) | 8 heterogeneous architectures in isolated subprocesses vs PyTorch CPU Eager + 7-topology zero-code sweep | Up to **`8.93x`–`9.65x`** 2T latency speedup (`4.17x` geomean across 7 standard/micro-MoE models); **`9.84x`** median (**`11.10x`** max) cold-start speedup; **`5.04x`** median (**`5.35x`** max) RSS reduction; 7-topology sweep in **`3.67 s`** / **`0`** `nn.Module`; AST code LOC **`394 → 50`** (**`-87.3%`**) | [REPORT.md](speed_benchmark/REPORT.md) · [report.json](speed_benchmark/report.json) |
| **Showcase 1**<br>[`tank_arena/`](tank_arena/) | **60Hz AI Tank Battle Arena**<br>2D cover maze + ricochet bullets + continuous move/aim/fire | Script teachers → 4-rung MoE scaling → **Stage 2 RL surpassing teachers** + **`HeavyTailMDN`** bimodal dodging | Small dense `ResMLP` **`9.4%`** → Sparse MoE-L distilled **`34.4%`** → **Stage 2 RL `59.4%`** (`100%` sweep vs kite script, `62%` vs #1 rusher script); dead-center bullet dodge **`100% (60/60)`** with MDN vs **`20%`** MSE mean-collapse; CPU **`0.342 ms`** (`2,924 Hz`) | Minimalist HTML5 Replay: [replay.html](tank_arena/replay.html) · [REPORT.md](tank_arena/REPORT.md) · [report.json](tank_arena/report.json) |
| **Showcase 2**<br>[`signal_classification/`](signal_classification/) | **Real Human Audio Classification**<br>Open FSDD 3,000 8 kHz `.wav` clips (1D envelope + 2D log-Mel STFT) | `BidirCNN` + `CausalTCN` + `CrossAttn` + **Sparse MoE** + **`DensityAwareEvidential`** unknown-noise abstention | In-dist **`99.0%–100.0%`**; completely unseen speaker **`89.2%–89.6%`** (**`+15.6 pp`** over `HistGBDT 74.0%` at **`32x–50x`** speed); 50% unknown-noise mixed set **`93.50%`** (`93.5%` OOD rejected vs `46.0%` LogReg); CPU **`0.70–1.11 ms`** | [REPORT.md](signal_classification/REPORT.md) · [report.json](signal_classification/report.json) |
| **Showcase 3**<br>[`game_fluid/`](game_fluid/) | **Real-Time Dual-Physics Game Fluid VFX**<br>Smoke/Volumetric Clouds + Shallow-Water Waves (`32x32` local-tile operator) | Translation-equivariant `4x4` tile + **Domain-Routed Sparse MoE (`6E/K2 x 2R`)** + **Godot 4.7.2 real 3D demo** | One **`220K / 163K active`** ONNX handles both Smoke & Water (exact zero cross-domain routing leak); Water 1-step **`46.53 dB`** / 30-step **`35.54 dB`**, Smoke 30-step **`29.18 dB`**, unseen Figure-8 trajectories **`+5.46 to +8.88 dB`** over V1 global pooling; CPU **`1.45 ms`** (**`691 FPS`**), beating Smoke solver **`2.68x`**, Water **`1.22x`**, PyTorch **`2.40x`** | Godot 4.7.2 3D Launcher: [launch_godot_3d_demo.ps1](game_fluid/launch_godot_3d_demo.ps1) · [viewer.html](game_fluid/viewer.html) · [REPORT.md](game_fluid/REPORT.md) |
| **Showcase 4**<br>[`quadrotor_3d/`](quadrotor_3d/) | **3D 6-DoF Quadrotor Flight Control**<br>RK4 quaternion rigid-body + sudden 3D gusts + Motor #1 `-22%` fault | Strictly onboard IMU/command history (zero wind/fault inputs) + **`GRU` / `CausalTCN` / Sparse MoE (`6E/K2`)** | 60 held-out stress episodes: Classical PID crashes **`40%`** (gusts) / **`30%`** (fault+gusts, RMSE `1.219 m`), small dense `ResMLP` still crashes **`15%`**; `GRU` & **v3 Sparse MoE** achieve **`0.0%` crash** (`-72.2%` to `-74.6%` RMSE; `CausalTCN` `0.266 m`, `-78.2%`); zero-label emergent MoE specialization (`3.6x` gust expert surge); CPU **`0.038–0.158 ms`** (`6,351–26,596 Hz`) | Interactive 3D Orbit Replay: [replay_3d.html](quadrotor_3d/replay_3d.html) · [REPORT.md](quadrotor_3d/REPORT.md) · [report.json](quadrotor_3d/report.json) |

---

## 2. Cross-Domain Findings

1. **Multi-Expert Sparse MoE consistently outperforms small dense networks on high-dimensional control**:
   - Tank Arena: small dense `ResMLP (23K)` **`9.4%`** → Sparse MoE + MDN + RL **`59.4%`**.
   - Game Fluid: small dense `ResMLP` `30.87 / 24.18 dB` (Water / Smoke 30-step) → Local-Tile Sparse MoE **`35.54 / 29.18 dB`** with strict zero-leakage dual-regime routing.
   - 3D Quadrotor: small dense `ResMLP` **`15.0%`** gust crash rate → Sparse MoE / temporal experts **`0.0%`** crash across all 60/60 episodes.
   - Audio Classification: small dense `ResMLP` `86.4%` unseen-speaker / `88.5%` mixed OOD → Multi-Expert Sparse MoE + Evidential **`89.2%` / `93.5%`**.
2. **Data-matched scaling inflection points emerge cleanly across domains**: Every showcase sweeps `S/M/L` parameter rungs purely via `.graph.json` edits to pinpoint the diminishing-return knee (`M: 497K active` on FSDD, `M: 163K active` on Fluid, `L: 434K active` on Tank Arena, `S: 94K` on Quadrotor).
3. **Strict ONNX parity and zero-PyTorch runtime**: Across all 5 pillars, worst PyTorch-to-ONNX opset-17 `max_abs_diff` is **`<= 1.53e-5`** (well below the `1e-4` gate), with zero `torch` imports at inference time.

---

## 3. One-Command Reproduction

```powershell
# 0. Build & Runtime Speed Benchmark (run --full on a quiet machine)
.\.venv\Scripts\python.exe showcases\speed_benchmark\run_benchmark.py --full

# 1. 60Hz AI Tank Battle Arena (distillation + 4-rung scaling + Stage 2 RL + minimalist 60FPS MP4)
.\.venv\Scripts\python.exe showcases\tank_arena\run_showcase.py
.\.venv\Scripts\python.exe showcases\tank_arena\record_video.py

# 2. Real Human Audio Cross-Modal Classification (FSDD 3,000 clips + unseen speaker + OOD abstention)
.\.venv\Scripts\python.exe showcases\signal_classification\run_showcase.py

# 3. Real-Time Dual-Physics Game Fluid VFX (32x32 Local-Tile Sparse MoE + Godot 4.7.2 3D demo)
.\.venv\Scripts\python.exe showcases\game_fluid\run_v2_showcase.py
.\showcases\game_fluid\launch_godot_3d_demo.ps1

# 4. 3D 6-DoF Quadrotor Flight Control under Gusts & Motor Degradation
.\.venv\Scripts\python.exe showcases\quadrotor_3d\run_showcase.py
```
