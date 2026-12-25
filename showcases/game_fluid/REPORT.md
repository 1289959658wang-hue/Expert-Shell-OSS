# Showcase 3 (V2): Real-Time Dual-Regime 32×32 Game Fluid VFX (3D Water Tank + 3D Volumetric Clouds) via `expert-shell` Translation-Equivariant Sparse MoE

> **Engineering Framing**: Built for **Real-Time Game VFX & Interactive 3D Smoke/Cloud + Water Surface Simulation** (visual realism, crisp vortex & wave propagation, 60–90 frame closed-loop stability, and real-time CPU FPS speedup) — **not** strict scientific/aerospace CFD.

## 1. V1 → V2 Architectural Breakthrough (Fixing Global-Pooling Spatial Memorization)

- **V1 Bottleneck (20×20 Global-Pooled → 1,200D Linear)**: Global pooling discarded pixel coordinates and relied on a dense linear projection that memorized fixed emitter positions — causing blur on moving trajectories (Smoke 30-step `25.49 dB / SSIM 0.6259`, Water 30-step `27.43 dB / SSIM 0.4718`).
- **V2 Solution (32×32 Translation-Equivariant Multi-Scale `4×4`-Tile Sparse MoE Neural Operator)**: Evaluates all `8×8 = 64` local tiles in **ONE batched zero-PyTorch ONNX call (`B = 64`)** from 4 orthogonal local physics blocks (`fine_stencil` `8×8×3`, `coarse_stencil` `2× + 4×` wide pressure/wave halo, `local_physics` `6×6` obstacle + `6×6×3` halo forcing + 12D PDE cues, `regime_ctx` 4D) → Cross-Expert Attention → **Domain-Routed Sparse MoE (`6E / Top-2`, Smoke & Water mathematically isolated)** + **Looped ×2R refinement**, trained with leak-free Stage-2 Exact-PDE Rollout-Manifold Fine-Tuning.

| Generation & Topology | Grid | Smoke 30s PSNR / SSIM | Water 30s PSNR / SSIM | Unseen Figure-8 Smoke | Unseen Figure-8 Water | ONNX FPS (CPU) |
|---|---|---:|---:|---:|---:|---:|
| V1 Global-Pooled Sparse MoE (`fluid_v3_moe_looped`) | 20×20 | 25.49 dB / 0.6259 | 27.43 dB / 0.4718 | 21.73 dB | 20.46 dB | 2177 FPS |
| **V2 Local-Tile Sparse MoE HERO (`fluid_v3_stencil_moe`)** | **32×32** | **29.18 dB / 0.7746** | **35.54 dB / 0.7931** | **27.19 dB** | **29.34 dB** | **691 FPS** |

## 2. V2 Architecture Comparison & `S / M / L` Parameter Scaling Study (Pure `.graph.json`)

Reference `32×32` Vectorized NumPy Solvers: **Smoke Stable Fluids (30-iter)** = **`3.882 ms`** (`258 FPS`); **Water Shallow-Water (16 substeps + 18-iter)** = **`1.772 ms`** (`564 FPS`).

| Model (`.graph.json`) | Role | Total / Active Params | Smoke 1s / 30s PSNR (SSIM) | Water 1s / 30s PSNR (SSIM) | PyTorch 4t (ms) | ONNX 4t (ms / FPS) | Speedup (Smk / Wtr / PT) | ONNX Diff |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `fluid_stencil_dense` | Small Dense Tile Baseline | 18,312 / 18,312 | 35.96 / **24.18 dB** (0.5863) | 41.52 / **30.87 dB** (0.5621) | 0.31 | **0.175 / 5718** | **22.19× / 10.13× / 1.79×** | `3.81e-06` |
| `fluid_v3_stencil_moe_S` | Sparse MoE 4E/K2 ×1R (S) | 64,277 / 55,061 | 38.85 / **27.43 dB** (0.6924) | 44.53 / **33.34 dB** (0.7130) | 1.59 | **0.643 / 1556** | **6.04× / 2.76× / 2.47×** | `3.10e-06` |
| `fluid_v3_stencil_moe` | **V2 HERO Sparse MoE 6E/K2 ×2R (M ★)** | 219,619 / 163,171 | 40.44 / **29.18 dB** (0.7746) | 46.53 / **35.54 dB** (0.7931) | 3.47 | **1.447 / 691** | **2.68× / 1.22× / 2.40×** | `4.05e-06` |
| `fluid_v3_stencil_moe_L` | Sparse MoE 8E/K2 ×2R (L) | 517,225 / 315,625 | 41.09 / **28.18 dB** (0.7902) | 47.27 / **37.39 dB** (0.8636) | 3.23 | **1.841 / 543** | **2.11× / 0.96× / 1.76×** | `1.91e-06` |

**Scaling Inflection Analysis (`S / M / L`)**: Scaling S (64K tot / 55K act) → M (220K tot / 163K act) delivers +1.98 dB dual-regime 30-step PSNR (+12.73 dB / +1M params) at 691 FPS (2.68× Smoke / 1.22× Water). Scaling M → L (517K tot / 316K act) adds +0.42 dB (+1.42 dB / +1M params) while hitting the CPU L3 cache wall (1.84 ms / 543 FPS) — confirming **M (`fluid_v3_stencil_moe`)** as the sweet spot.

### Learned Sparse MoE Domain Specialization Telemetry (`fluid_v3_stencil_moe`)
- **`SMOKE` tiles** → `moe_stencil_core` expert weights (E0..E2 Smoke-only, E3..E5 Water-only): `[0.3855, 0.3485, 0.266, 0.0, 0.0, 0.0]`
- **`WATER` tiles** → `moe_stencil_core` expert weights (E0..E2 Smoke-only, E3..E5 Water-only): `[0.0, 0.0, 0.0, 0.4488, 0.1978, 0.3534]`

## 3. Per-Scenario 32×32 Held-Out Test Results (V2 Hero Sparse MoE)

| Held-Out 32×32 Scenario | Regime | 1-Step PSNR / SSIM | 30-Step Avg PSNR / SSIM | 60-Step Avg PSNR / SSIM | Stable (60f) |
|---|---|---:|---:|---:|:---:|
| `smoke_twin_vortex` | `smoke` | 40.90 dB / 0.9884 | **29.85 dB / 0.7991** | 23.49 dB / 0.5909 | YES |
| `smoke_obstacle_wake` | `smoke` | 42.66 dB / 0.9951 | **30.48 dB / 0.8296** | 25.65 dB / 0.6851 | YES |
| `smoke_unseen_emitter` | `smoke` | 37.76 dB / 0.9842 | **27.19 dB / 0.6951** | 23.18 dB / 0.4776 | YES |
| `water_raindrop_interference` | `water` | 47.84 dB / 0.9888 | **39.31 dB / 0.8418** | 34.61 dB / 0.7013 | YES |
| `water_obstacle_diffraction` | `water` | 49.42 dB / 0.9940 | **37.98 dB / 0.8360** | 33.80 dB / 0.7285 | YES |
| `water_unseen_boat_wake` | `water` | 42.34 dB / 0.9825 | **29.34 dB / 0.7016** | 23.07 dB / 0.4439 | YES |

## 4. Real 3D Godot 4.7.2 Glass Water Tank & Ray-Marched Volumetric Cloud Showcase

- **Recorded 3D Cinema Video**: `artifacts/showcases/game_fluid/fluid_3d_godot_showcase.mp4` (captured directly from Godot 4.7.2 real-time 3D GPU renderer via `--write-movie` + `ffmpeg` H.264!).
- **Interactive 3D Godot 4.7.2 Project**: `showcases/game_fluid/godot_3d_demo/` (one-click launcher: `powershell -ExecutionPolicy Bypass -File showcases/game_fluid/launch_godot_3d_demo.ps1`).
  - **3D Glass Water Tank**: Dual side-by-side glass aquariums (Left = Ground-Truth PDE, Right = V2 ONNX Sparse MoE) with 64×64 vertex-displaced wave surface, Fresnel sky reflection, Beer-Lambert depth absorption, specular highlights, crest foam, solid 3D pillar obstacle, and animated floor caustics.
  - **3D Ray-Marched Volumetric Cloud**: Dual side-by-side 3D sunlit sky chambers with 44-step ray-marched volumetric clouds (advected 3D FBM billow lifted from the 32×32 density/velocity field, Beer-Lambert transmittance, sun light-march self-shadowing, Henyey-Greenstein silver-lining forward scattering, and 3D pillar wake splitting).
- **Standalone 2D Side-by-Side HTML5 Viewer**: `showcases/game_fluid/viewer.html` (updated with V2 32×32 rollouts & metrics).
