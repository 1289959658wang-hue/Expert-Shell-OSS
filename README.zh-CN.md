# Expert Shell（开源版）

[English](README.md) | **简体中文**

**声明式多专家与稀疏 MoE 网络架构工作台 + 零 PyTorch 依赖 ONNX 推理运行时。**

仅靠强类型的 `.graph.json` 节点图与 **4 个正交模型原语**（`backbone`、`bidir_cnn`、`attention_converge`、`raw_spec_override`），即可通过 **Google Material 3 风格的 Expert Studio 可视化工作台** 或 **Agent 无头 CLI 磁盘热同步通道**，自由拼装各类灵活网络拓扑（`ResMLP`、`SwiGLU-Res`、`GRU`、流式 `CausalTCN`、双向多尺度 `BidirCNN`、跨专家注意力收敛、`LoopedLatentReasoner`、稀疏 `FFN-MoE`、`5+1` 独立子网稀疏宏 MoE、密度感知 `Evidential` 不确定性拒识头与重尾 `Student-t MDN` 多峰连续头），并一键编译为高速、**完全脱离 PyTorch** 的 ONNX Runtime 生产工件。

---

## 核心优势

1. **构图与架构探索快**：
   - 在同一任务契约下，**`3.67 秒`** 完成 **7 种截然不同拓扑**（`Linear` → `ResMLP` → `GRU` → `CausalTCN` → `BidirCNN+CrossAttn` → `Looped R=4` → `Sparse MoE 8E/K2`）的校验、预算求解、编译、ONNX 导出与数值对齐检查，**`0` 行自定义 `nn.Module`**。
   - 对等价的 `BidirCNN + CrossAttn + Evidential + Student-t MDN + ONNX 运行时` 多专家全流程做 AST 静态代码审计：从手写 PyTorch 的 **`394` 行代码** 降至 **`50` 行**（**减少 `87.3%`，代码量缩减 `7.9 倍`**）。
2. **推理与部署运行快**：
   - 独立子进程隔离实测（横跨 `25.9K → 75.5M` 参数）：零 PyTorch CPU ONNX `DecisionRunner` 对比 PyTorch CPU Eager，单步延迟最高加速 **`8.93×`–`9.65×`**（7 档常规与微观 MoE 双线程几何平均 **`4.17×`**），冷启动首推理中位提速 **`9.84×`**（最高 **`11.10×`**），进程峰值 RSS 内存占用中位降低 **`5.04×`**（最高 **`5.35×`**），数值误差严格控制在 **`≤ 1.05e-5`**。
3. **跨领域零修改核心通用**：
   - **不修改 `src/expertshell/` 中任何一行源码**，直接通过 [`showcases/`](showcases/README.zh-CN.md) 跑通 4 个完全正交的开源实证领域：
     - **60Hz AI 坦克大战竞技场**（[`showcases/tank_arena/`](showcases/tank_arena/)）：迷宫反弹弹道，强脚本老师蒸馏 → 4 档稀疏 MoE 拐点探测 → Stage 2 强化学习突破老师上限（胜率从 `9.4%` 小稠密跃升至 **`59.4%`**；`HeavyTailMDN` 贴脸正中来弹避弹存活 **`100%`** vs 普通 MSE 坍缩 `20%`；CPU **`0.34 ms`**）。
     - **真实人声跨模态分类与未知噪声拒识**（[`showcases/signal_classification/`](showcases/signal_classification/)）：公开 FSDD 3,000 条真实 8kHz 人声 `.wav`（1D 时序包络 + 2D 梅尔频谱），同分布 **`99.0%–100.0%`**，完全未见说话人 **`89.2%–89.6%`**（领先 `HistGBDT` **+15.6 个百分点** 且快 **`32×–50×`**），`DensityAwareEvidentialHead` 在 50% 未知噪声混合考卷上达 **`93.5%`**。
     - **游戏实时双物理流体特效（烟雾/体积云 + 水体波浪）**（[`showcases/game_fluid/`](showcases/game_fluid/)）：空间平移等变 `32×32` 局部模板域路由稀疏 MoE（`220K / 163K 激活参`，域路由零串台），同一份 ONNX 模型同时驱动 3D 玻璃水箱波浪（单步 `46.53 dB` / 30 步 `35.54 dB`）与 3D 光线步进体积云（单步 `40.44 dB` / 30 步 `29.18 dB`），CPU 实测 **`691 FPS`**（`1.45 ms`），配套 **Godot 4.7.2 真 3D 交互工程**。
     - **3D 六自由度四旋翼无人机抗强风与电机故障飞控**（[`showcases/quadrotor_3d/`](showcases/quadrotor_3d/)）：RK4 四元数刚体动力学 + 突发 3D 侧风 + 1 号电机 `-22%` 故障（仅看机载 IMU，零特权输入）：60 场压力盲测 **`0.0%` 坠机**（经典 PID 坠机 `40% / 30%`，小稠密坠机 `15%`），3D 轨迹误差直降 **`72%–78%`**，稀疏 MoE 无标签自发分工，CPU **`0.038–0.158 ms`**（`6,351–26,596 Hz`）。

---

## 目录结构

```text
Expert-Shell-OSS/
├── src/expertshell/      # 核心 v1/v2/v3 多专家引擎、图 IR、Studio HTTP+SSE 后端与 Material 3 前端、零 PyTorch 运行时
├── examples/
│   ├── blueprints/       # 4 份通用声明式 ModelSpec 蓝图模板
│   └── graphs/           # 9 份通用 Studio .graph.json 模板（覆盖 v2 与 v3 层次/循环/稀疏 MoE/5+1 宏 MoE）
├── tests/                # 核心引擎、图 IR、游戏模板、v3 模块与 Studio API 单元测试（33/33 全部通过）
├── showcases/            # 独立隔离的 4 领域公开实证套件与 PyTorch 速度压测基准
├── SPEC.md               # 模型规格、数据契约与零 PyTorch 运行时规范
├── CONTRACT.md           # 工程纪律（研究先行、评估先于模型、确定性复现）
├── command.md            # 启动与 CLI 命令手册（英文版）
└── command.zh-CN.md      # 启动与 CLI 命令手册（简体中文版）
```

---

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps

# 启动 Expert Studio 可视化工作台（支持浅色/深色主题、中英双语切换、Agent 磁盘热同步）
.\.venv\Scripts\python.exe -m expertshell studio --port 7860 --open

# 运行核心单元测试套件
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

完整 CLI 命令与全部公开实证复现步骤，请参阅 [`command.zh-CN.md`](command.zh-CN.md) 与 [`showcases/README.zh-CN.md`](showcases/README.zh-CN.md)。
