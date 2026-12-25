# Showcase 4: 3D 6-DoF Quadrotor Drone Flight Control under Wind Gusts & Motor Degradation

End-to-end **zero-PyTorch ONNX** 3D robotics flight control benchmark built purely via `expert-shell` `.graph.json` blueprints (zero custom `nn.Module`). Contrasts a **small dense reactive baseline** against **temporal adaptive models** and a **v3 Multi-Expert + Sparse MoE (6E/Top-2) Hero Controller** under strict onboard-only observability (zero wind or motor-efficiency inputs).

## 1. Simulator & Task Setup
- **Physics**: Exact 17D 6-DoF rigid-body quadrotor (`p, v, unit quaternion q, omega, 4 first-order rotor lag states`) integrated via pure-NumPy **RK4 at 200Hz** (`dt_phys = 5ms`, 100Hz control loop = 2 RK4 substeps/step).
- **Trajectory**: Smooth analytical 3D Figure-8 (`T = 6.4s`) threading 6 oriented 3D gate hoops with randomized held-out phase, scale, and direction.
- **3 Stress Regimes** (60 held-out episodes: 20 per regime, unseen seeds `5000–5059`):
  1. **Regime 1 (Calm)**: Zero wind, nominal motors (`η = [1, 1, 1, 1]`), realistic MEMS IMU/VIO noise.
  2. **Regime 2 (Sudden 3D Gusts)**: 3 sharp unmodeled 3D lateral (`9.4–12.0 m/s`) + vertical shear (`±2.8–4.2 m/s`) wind bursts + aerodynamic crosswind torques.
  3. **Regime 3 (Motor #1 -22% Fault + Gusts)**: Sudden mid-flight **-22% thrust efficiency loss on Motor #1** (`η₁: 1.0 → 0.78`) combined with identical 3D wind gusts.
- **Closed-Loop DAgger Dataset**: 136 episodes (81,160 transitions, 1,142 causal sequences of length 128) across Round 0 Teacher + 2 closed-loop DAgger rounds (strictly episode-grouped train/val split).

## 2. `.graph.json` Validation, ONNX Parity & 200Hz CPU Latency

| Graph Blueprint | Architecture | Total / Active Params | Graph Valid | ONNX Parity Max Diff | CPU P50 (ms) | CPU P95 (ms) | Max Rate (Hz) | ONNX Size |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `drone_resmlp_reactive.graph.json` | Small Dense ResMLP (21K, 1-step) | 21,028 | PASS | `1.19e-07` (OK) | 0.029 | 0.054 | **34,783 Hz** | 89.1 KB |
| `drone_tcn_adaptive.graph.json` | CausalTCN Adaptive | 86,500 | PASS | `1.19e-07` (OK) | 0.053 | 0.056 | **19,030 Hz** | 359.5 KB |
| `drone_gru_adaptive.graph.json` | GRU Adaptive | 94,420 | PASS | `2.38e-07` (OK) | 0.038 | 0.053 | **26,596 Hz** | 377.0 KB |
| `drone_v3_looped_attn.graph.json` | v3 Multi-Expert + Sparse MoE (6E/K2) | 125,915 / 84,443 | PASS | `1.79e-07` (OK) | 0.158 | 0.309 | **6,351 Hz** | 605.6 KB |

> Every `.graph.json` passed `python -m expertshell graph validate` with zero errors/warnings, achieved `max_abs_diff <= 1e-4` across 24-step streaming PyTorch↔ONNX rollouts, and executes well under `< 1ms` (> 1,500–20,000 Hz on 1 CPU thread vs the 200Hz = 5.0ms flight-control budget).

## 3. Held-Out 3-Regime Stress Benchmark (60 Episodes = 20 / Regime)

| Controller | Calm Crash% | Calm RMSE | Gusts Crash% | Gusts RMSE | Gusts MaxDev | Fault+Gust Crash% | Fault+Gust RMSE | Fault+Gust MaxDev | Stressed RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ClassicalCascadedPID | 0.0% | 0.195m | 40.0% | 1.207m | 2.63m | 30.0% | 1.232m | 2.54m | **1.219m** |
| drone_resmlp_reactive | 0.0% | 0.156m | 15.0% | 0.452m | 1.05m | 5.0% | 0.405m | 0.97m | **0.428m** |
| drone_tcn_adaptive | 0.0% | 0.157m | 0.0% | 0.264m | 0.55m | 5.0% | 0.269m | 0.59m | **0.266m** |
| **drone_gru_adaptive (Champion)** | 0.0% | 0.159m | 0.0% | 0.328m | 0.77m | 0.0% | 0.291m | 0.61m | **0.309m** |
| drone_v3_looped_attn | 0.0% | 0.167m | 0.0% | 0.338m | 0.75m | 0.0% | 0.340m | 0.77m | **0.339m** |
| PrivilegedAdaptiveOracle (Teacher Upper Bound) | 0.0% | 0.157m | 0.0% | 0.230m | 0.50m | 0.0% | 0.200m | 0.40m | **0.215m** |

### Key Flight Control Findings
- **Champion (`drone_gru_adaptive`) vs Classical Cascaded PID**:
  - **Regime 2 (Sudden 3D Gusts)**: Crash rate drops from **40.0% → 0.0%**; 3D RMSE drops **72.8%** (`1.207m → 0.328m`).
  - **Regime 3 (Motor #1 -22% Fault + Gusts)**: Crash rate drops from **30.0% → 0.0%**; 3D RMSE drops **76.4%** (`1.232m → 0.291m`).
- **Why Small Dense Models Fail vs Multi-Expert Sparse MoE**: The small dense reactive baseline (`drone_resmlp_reactive`, 21.0K params) handles calm flight (`0.156m`), but degrades sharply under coupled 6-DoF wind & motor faults (`15.0%` Gusts crash / `0.452m` RMSE; `5.0%` Fault+Gusts crash / `0.405m` RMSE; `10.0%` stressed crash / `0.428m` stressed RMSE). In contrast, the v3 **Multi-Expert + Sparse MoE (6E/Top-2)** controller (`drone_v3_looped_attn`, 125.9K total / 84.4K active) achieves **0.0% crash across all 60/60 episodes** (`0.338m` Gusts, `0.340m` Fault+Gusts, `0.339m` stressed RMSE) at `0.158ms` P50 CPU latency (`6,351 Hz`), with emergent per-regime expert specialization (`E5: 31.1%` in Calm → `E3: 21.3%` surging 3.6× in Gusts → `E2: 16.5%` & `E0: 15.6%` adapting to Motor #1 -22% asymmetric torque redistribution) without any regime labels!

### Sparse MoE Expert & Cross-Expert Attention Specialization (Zero Regime Labels)

| Flight Regime | E0 | E1 | E2 | E3 | E4 | E5 | Leaf Attn `[Kin, IMU, Mot, Hist]` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Regime 1: Calm Figure-8 | 22.7% | 17.5% | 11.3% | 5.9% | 11.5% | 31.1% | `[33%, 19%, 25%, 22%]` |
| Regime 2: Sudden 3D Gusts | 12.0% | 20.3% | 11.5% | 21.3% | 16.6% | 18.3% | `[28%, 25%, 24%, 23%]` |
| Regime 3: Motor #1 (-22%) + Gusts | 15.6% | 19.4% | 16.5% | 15.8% | 9.5% | 23.1% | `[28%, 21%, 26%, 25%]` |

## 4. Parameter Scaling Marginal Return & Inflection Check (`drone_gru_adaptive`)

Matched to our fixed DAgger training budget (81,160 transitions / 136 episodes), we swept `XS / S / M` parameter budgets purely via `.graph.json`:

| Rung | Graph File | Total / Active Params | Stressed Crash% | Stressed 3D RMSE | Fault+Gust RMSE | CPU P50 (ms) | CPU P95 (ms) | Max Hz | ΔRMSE / +10K Params |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XS** | `graphs/drone_gru_adaptive_scale_xs.graph.json` | 20,812 | 10.0% | **0.322m** | 0.319m | 0.032 | 0.046 | 31,646 | baseline |
| **S** **(Inflection)** | `graphs/drone_gru_adaptive.graph.json` | 94,420 | 0.0% | **0.309m** | 0.291m | 0.038 | 0.053 | 26,596 | -0.0017m |
| **M** | `graphs/drone_gru_adaptive_scale_m.graph.json` | 257,204 | 0.0% | **0.294m** | 0.280m | 0.046 | 0.062 | 21,598 | -0.0009m |

- **Inflection Point Analysis**: **Rung S (`94,420` params)** is the clean knee/inflection point for this 81,160-transition DAgger dataset: scaling XS → S eliminates stressed crashes (`10.0% → 0.0%`, `-10.0 pp`) and cuts stressed 3D RMSE (`0.322m → 0.309m`, `-0.013m`, `-0.0017m / +10K params`) while holding P50 latency at `0.038ms` (`26,596 Hz`), whereas nearly tripling capacity S → M (`257,204` params) yields diminishing marginal return (`0.309m → 0.294m`, `-0.0009m / +10K params`, zero further crash reduction) while increasing P50 latency to `0.046ms`.

## 5. Interactive 3D HTML5 Trajectory Replay Viewer
- Standalone single-file dark-mode 3D viewer: [`replay_3d.html`](replay_3d.html) (mouse drag-to-orbit, scroll zoom, 3-regime tabs, animated 3D quadrotors with orientation axes, 3D Figure-8 hoops, animated wind gust vectors, flashing Motor #1 -22% fault alert, live 3D error chart, 4-rotor thrust bars, and control latency µs HUD).
