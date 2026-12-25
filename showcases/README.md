# `expert-shell` 公开实用价值实证套件（Showcases）

> **核心命题**：用 **100% 开源可复现、零私有业务泄密、零修改 `src/expertshell/` 核心引擎** 的 **4 个极低相关性跨领域标杆 + 1 套 PyTorch 硬核对比压测**，证明 `expert-shell` 具备两大核心实用价值：
> 1. **「快」**：构图与多拓扑扫荡比手写 PyTorch 快一个量级（代码量 `-87.3%`，0 行自定义 `nn.Module`），零 PyTorch ONNX 推理比 PyTorch CPU Eager 最高快 **`8.51×`**、冷启动快 **`11.21×`**、内存省 **`5.35×`**；
> 2. **「通用」**：严守相同的 4 个模型原语（`backbone` / `bidir_cnn` / `attention_converge` / `raw_spec_override`），**不改一行引擎源码**，仅靠 `.graph.json` 蓝图就一口气打穿 **60Hz 坦克博弈（脚本蒸馏 + RL）、真实人声跨模态分类 + 拒识、Godot 4.7.2 真 3D 水箱/体积云流体替代、3D 6-DoF 四旋翼抗风容错飞控** 四大完全正交的领域。

---

## 一、总览成绩单（37 份 `.graph.json` 全部 `graph validate` 零报错零警告）

| 支柱 / 领域 | 任务与模态 | 核心工作台能力 | 关键实测硬证 | 直观验收物（视频 / 交互页 / 报告） |
| :--- | :--- | :--- | :--- | :--- |
| **Pillar 0**<br>[`speed_benchmark/`](speed_benchmark/) | **构图快 + 跑得快**<br>(`25.9K → 75.5M`) | 8 档异构网络独立子进程对决 PyTorch + 同契约 7 拓扑零代码扫荡 | 单步推理最高 **`8.51×`**（2T 常规均 **`2.87×`**）；冷启动中位 **`9.81×`**（最高 **`11.21×`**）；RSS 内存省 **`5.02×`**（最高 **`5.35×`**）；7 拓扑扫荡 **`3.74s`** / **`0`** 行自定义 `nn.Module`；AST 代码量 `394 → 50`（**`-87.3%`**） | [REPORT.md](speed_benchmark/REPORT.md) · [report.json](speed_benchmark/report.json) |
| **Showcase 1**<br>[`tank_arena/`](tank_arena/) | **60Hz AI 坦克大战**<br>2D 迷宫 + 反弹弹道 + 连续走位/瞄准/开火 | 脚本老师蒸馏 → 4 档 MoE 拐点 → **Stage 2 RL 突破老师** + **`HeavyTailMDN` 多峰避弹** | 小稠密 ResMLP 仅 **`9.4%`**；多专家稀疏 MoE-L 蒸馏升至 **`34.4%`** → RL 后训练跃升 **`59.4%`**（横扫 DeepSeek 风筝流 **`100%`**，反杀 #1 Kimi 脚本 **`62%`**）；贴脸正中来弹 MDN 避弹 **`100% (60/60)`** vs MSE 坍缩 **`20%`**；CPU **`0.342 ms`**（`2,924 Hz`） | **极简纯场地 60FPS 视频**：[`tank_arena_minimal_demo.mp4`](../artifacts/showcases/tank_arena/tank_arena_minimal_demo.mp4)<br>**极简交互回放**：[replay.html](tank_arena/replay.html) · [REPORT.md](tank_arena/REPORT.md) |
| **Showcase 2**<br>[`signal_classification/`](signal_classification/) | **真实人声跨模态分类**<br>FSDD 3,000 条 8kHz 真实 `.wav`（1D 包络 + 2D 频谱） | `BidirCNN` + `CausalTCN` + `CrossAttn` + **稀疏 MoE** + **`DensityAwareEvidential` 未知噪声拒识** | 同分布 **`99.0%–100.0%`**；完全未见说话人 **`89.2%–89.6%`**（甩开 `HistGBDT 74.0%` **+15.6 pp** 且快 **32×–50×**）；50% 未知噪声混合考卷 **`93.50%`**（拦截 `93.5%` OOD 噪声 vs 逻辑回归 `46.0%`）；CPU **`0.70–1.11 ms`** | [REPORT.md](signal_classification/REPORT.md) · [report.json](signal_classification/report.json) |
| **Showcase 3**<br>[`game_fluid/`](game_fluid/) | **游戏实时双物理流体**<br>烟雾/体积云 + 浅水波浪（`32×32` 局部模板算子） | 空间平移等变局部 `4×4` Tile + **域路由稀疏 MoE (`6E/K2 × 2R`)** + **Godot 4.7.2 真 3D 渲染** | 同一份 `220K/163K活` ONNX 同时掌握烟雾与水体（域路由零串台）；水体 1 步 **`46.53 dB`** / 30 步 **`35.54 dB`**（障碍物绕射 `37.98 dB`），烟雾 30 步 **`29.18 dB`**，未见 8 字轨迹比全局池化 v1 暴涨 **`+5.46 ~ +8.88 dB`**；CPU **`1.45 ms`（`691 FPS`）**，超越烟雾求解器 **`2.68×`**、水体 **`1.22×`**、PyTorch **`2.40×`** | **Godot 4.7.2 真 3D 水箱/体积云直录 MP4**：[`fluid_3d_godot_showcase.mp4`](../artifacts/showcases/game_fluid/fluid_3d_godot_showcase.mp4)<br>**一键启动 Godot 3D**：[launch_godot_3d_demo.ps1](game_fluid/launch_godot_3d_demo.ps1) · [viewer.html](game_fluid/viewer.html) · [REPORT.md](game_fluid/REPORT.md) |
| **Showcase 4**<br>[`quadrotor_3d/`](quadrotor_3d/) | **3D 6-DoF 四旋翼飞控**<br>RK4 刚体四元数 + 强 3D 侧风 + 1 号电机 `-22%` 故障 | 仅看机载 IMU/指令历史（零特权风速/故障输入）+ **`GRU` / `CausalTCN` / 多专家稀疏 MoE (`6E/K2`)** | 60 场三工况盲测：经典 PID 侧风坠机 **`40%`** / 故障坠机 **`30%`**（RMSE `1.219m`），小稠密 `ResMLP` 仍坠机 **`15%`**；`GRU` 与 **v3 稀疏 MoE** 全场 **`0.0%` 坠机**，RMSE 降 **72.2%–74.6%**（`CausalTCN` 达 `0.266m`, `-78.2%`）；稀疏 MoE 零标签自发分工（阵风期 E3 调用暴涨 `3.6×`）；CPU **`0.038–0.158 ms`**（`6,351–26,596 Hz`） | **可拖拽旋转 3D 轨迹回放**：[replay_3d.html](quadrotor_3d/replay_3d.html) · [REPORT.md](quadrotor_3d/REPORT.md) |

---

## 二、贯穿四个领域的共性结论

1. **「多专家稀疏 MoE」在高维复杂控制中全面压制小参数稠密网络**：
   - 坦克大战：小稠密 `ResMLP (23K)` 胜率仅 **`9.4%`** → 稀疏 MoE + MDN + RL **`59.4%`**；
   - 游戏流体：小稠密 `ResMLP` 水体/烟雾 30 步 `30.87 / 24.18 dB` → 局部模板稀疏 MoE **`35.54 / 29.18 dB`**（且一模双域严格零串台）；
   - 3D 无人机：小稠密 `ResMLP` 强阵风坠机 **`15.0%`** → 稀疏 MoE / 时序专家 **`0.0%` 坠机**；
   - 人声分类：小稠密 `ResMLP` 未见说话人 `86.4%` / 混合 OOD `88.5%` → 多专家稀疏 MoE + Evidential **`89.2%` / `93.5%`**。
2. **数据匹配的参数拐点规律普遍成立**：每个领域均通过 `.graph.json` 快速扫描 `S/M/L` 参数阶梯并锁定边际收益拐点（如语音 `M: 497K act`、流体 `M: 163K act`、坦克 `L: 434K act`、无人机 `S: 94K`）。
3. **100% 数值对齐与零 PyTorch 运行时**：全部 5 个支柱导出的 ONNX opset 17 模型最差误差 **`≤ 1.53e-5`**（远严于 `1e-4` 红线），运行时完全不导入 `torch`。

---

## 三、一键复现命令

```powershell
# 0. 构图快 + 跑得快硬核压测（空载静默机器执行 --full）
.\.venv\Scripts\python.exe showcases\speed_benchmark\run_benchmark.py --full

# 1. 60Hz AI 坦克大战（脚本蒸馏 + 4档拐点 + Stage 2 RL + 极简 60FPS 录屏）
.\.venv\Scripts\python.exe showcases\tank_arena\run_showcase.py
.\.venv\Scripts\python.exe showcases\tank_arena\record_video.py

# 2. 真实人声跨模态分类（FSDD 3,000 条真实 wav + 未知说话人 + OOD 拒识）
.\.venv\Scripts\python.exe showcases\signal_classification\run_showcase.py

# 3. 游戏实时双物理流体（32x32 局部模板稀疏 MoE + Godot 4.7.2 真 3D 水箱/体积云）
.\.venv\Scripts\python.exe showcases\game_fluid\run_v2_showcase.py
.\showcases\game_fluid\launch_godot_3d_demo.ps1

# 4. 3D 6-DoF 四旋翼无人机抗风/电机故障飞控
.\.venv\Scripts\python.exe showcases\quadrotor_3d\run_showcase.py
```
