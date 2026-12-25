# Expert Shell (OSS)

**English** | [简体中文](README.zh-CN.md)

**Declarative Multi-Expert & Sparse MoE Architecture Workbench + Zero-PyTorch ONNX Runtime.**

Compose arbitrarily flexible neural topologies (`ResMLP`, `SwiGLU-Res`, `GRU`, streaming `CausalTCN`, bidirectional multi-scale `BidirCNN`, `Cross-Expert Attention`, `LoopedLatentReasoner`, `Sparse FFN-MoE`, `5+1 Sparse Macro-MoE`, `Density-Aware Evidential`, and `Heavy-Tail Student-t MDN`) purely via strongly-typed `.graph.json` graphs — using **4 orthogonal model primitives** (`backbone`, `bidir_cnn`, `attention_converge`, `raw_spec_override`) — through either the **Google Material 3 Expert Studio Web UI** or the **Agent headless CLI with live hot-sync**, and compile them into fast **zero-PyTorch ONNX Runtime** artifacts.

---

## Why Expert Shell?

1. **Fast to Build**:
   - Sweep **7 radically different topologies** (`Linear` → `ResMLP` → `GRU` → `CausalTCN` → `BidirCNN+CrossAttn` → `Looped R=4` → `Sparse MoE 8E/K2`) on one unified task contract in **`3.67 s`** with **`0` lines of custom `nn.Module`**.
   - AST-audited boilerplate reduction on an equivalent multi-expert `BidirCNN + CrossAttn + Evidential + Student-t MDN + ONNX Runtime` pipeline: **`394` → `50` Python code LOC (`-87.3%`, `7.9x` less Python code)**.
2. **Fast to Run**:
   - Isolated subprocess benchmarks (`25.9K → 75.5M` params) show zero-PyTorch CPU ONNX `DecisionRunner` achieving up to **`8.93x`–`9.65x`** single-step latency speedup over PyTorch CPU Eager (`4.17x` geometric mean across the 7 standard & micro-MoE architectures at 2 threads), **`9.84x` median** (up to **`11.10x`**) faster cold-start Time-to-First-Inference, and **`5.04x` median** (up to **`5.35x`**) lower Peak RSS memory footprint, with strict numerical parity (`max_abs_diff <= 1.05e-5`).
3. **Cross-Domain by Construction**:
   - **Zero edits** to `src/expertshell/` across 4 completely orthogonal open-source showcases under [`showcases/`](showcases/README.md):
     - **60Hz AI Tank Battle Arena** ([`showcases/tank_arena/`](showcases/tank_arena/)): Ricochet physics, LLM-style script teachers → 4-rung MoE scaling → Stage 2 RL (`59.4%` win rate vs `9.4%` small dense; `100%` bimodal bullet dodge with `HeavyTailMDN` vs `20%` MSE collapse; `0.34 ms` CPU).
     - **Real Human Audio Cross-Modal Classification** ([`showcases/signal_classification/`](showcases/signal_classification/)): Open FSDD 3,000 `.wav` clips (`1D` temporal envelope + `2D` log-Mel STFT), `99.0%–100.0%` ID accuracy, `89.2%–89.6%` completely unseen speaker (`+15.6 pp` over `HistGBDT` at `32x–50x` faster inference), `93.5%` mixed ID + unknown-noise accuracy via `DensityAwareEvidentialHead`.
     - **Real-Time Game Fluid VFX (Smoke/Cloud + Water Waves)** ([`showcases/game_fluid/`](showcases/game_fluid/)): Translation-equivariant `32x32` local-tile domain-routed Sparse MoE (`220K / 163K active` params, zero cross-domain routing leak) mastering BOTH 3D Glass Water Tank waves (`46.53 dB` 1-step / `35.54 dB` 30-step) and 3D Ray-Marched Volumetric Clouds (`40.44 dB` 1-step / `29.18 dB` 30-step) in a single ONNX artifact at **`691 FPS`** (`1.45 ms`), complete with a **Godot 4.7.2 3D interactive demo**.
     - **3D 6-DoF Quadrotor Flight Control** ([`showcases/quadrotor_3d/`](showcases/quadrotor_3d/)): RK4 quaternion rigid-body dynamics under sudden 3D wind gusts & `-22%` motor failure (onboard IMU only): **`0.0%`** crash rate across `60/60` stress episodes (vs `40%` / `30%` classical PID crash and `15%` small dense crash), `-72% to -78%` 3D RMSE reduction, emergent zero-label MoE specialization, `0.038–0.158 ms` CPU (`6,351–26,596 Hz`).

---

## Repository Layout

```text
Expert-Shell-OSS/
├── src/expertshell/      # Core v1/v2/v3 multi-expert engine, Graph IR, Studio HTTP+SSE & Material 3 UI, zero-PyTorch runtime
├── examples/
│   ├── blueprints/       # 4 generic declarative ModelSpec templates
│   └── graphs/           # 9 generic Studio .graph.json templates (v2 + v3 Hierarchical / Looped / Sparse MoE / 5+1 Macro-MoE)
├── tests/                # Core engine, Graph IR, Game AI templates, v3 modules, and Studio API unit tests (33/33 PASS)
├── showcases/            # Isolated 4-domain public proof-of-value showcases & PyTorch speed benchmark suite
├── SPEC.md               # Model, data contract, and zero-PyTorch runtime specification
├── CONTRACT.md           # Engineering discipline (research-first, eval-first, determinism)
├── command.md            # CLI & Studio command handbook (English)
└── command.zh-CN.md      # CLI & Studio command handbook (Simplified Chinese)
```

---

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps

# Launch Expert Studio (light/dark themes, EN/ZH UI switcher, live Agent disk hot-sync)
.\.venv\Scripts\python.exe -m expertshell studio --port 7860 --open

# Run core unit test suite
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

For full CLI commands and showcase reproduction steps, see [`command.md`](command.md) and [`showcases/README.md`](showcases/README.md).
