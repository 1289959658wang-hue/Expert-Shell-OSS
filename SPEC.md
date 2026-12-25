# SPEC — 通用决策模型引擎（Expert Shell v2）

版本 2.0 · 2026-12-22 · 状态：已落地并验证（向后兼容 v1 工件）

> **变更说明（依据 `CONTRACT.md` §9）**：
> - `2026-11-27 (v0.1)`：初版 CPU 逻辑回归/MLP 壳子，面向英文短文本筛选（M0/M1）。
> - `2026-12-22 (v2.0)`：将引擎升级为**参数可缩放、多输入块、多输出头、支持时序状态（Frame-Stack / GRU）与视觉模型桥接**的通用决策模型引擎（`schema_version = 2`），统一覆盖门控专家、连续轨迹/动作块专家（如 Live2D 30Hz）及实时游戏 AI（如 2048、2D 坦克大战），同时保持 v1 `spec.json` 与已部署 ONNX 工件 100% 向后兼容。

---

## 1. 设计目标与硬约束

1. **CPU 实时量级**：覆盖 `10³`（Nano/线性门控）到 `3×10⁶`（Large/SwiGLU-Res 轨迹专家）参数预算，单步 CPU ONNX 推理延迟控制在 µs–数 ms 级，可直接替代游戏/交互场景中的状态决策机。
2. **规格驱动与参数可缩放**：用户只需声明输入维度/命名块、输出头、骨干族与目标参数量（`target_params` 或 `preset`）及层数，即可自动求解 AVX2 8-对齐的隐藏层宽度并导出蓝图与数据契约。
3. **预处理烘焙进 ONNX**：`clip`、`log1p`、`zscore`、`block_scale` 与显式 `input_mask` 全部作为模型前向缓冲区烘焙进 `model.onnx`，推理端喂入原始特征即可保证与训练端数值误差 `≤ 1e-4`。
4. **训练/推理彻底解耦**：训练依赖 PyTorch CPU；推理运行时（`DecisionRunner`）**仅依赖 `numpy` + `onnxruntime` + 标准库**，不引入 PyTorch。
5. **100% 向后兼容 v1**：旧版无 `schema_version` 的 `spec.json`、`model.pt` 与 `model.onnx` 可无缝由 `ModelSpec.from_dict`、`load_artifact` 与 `DecisionRunner` 加载。

---

## 2. 模型规格契约（`spec.json`, `schema_version = 2`）

模型的一切结构、预处理、多头语义与校准阈值均序列化保存在 `spec.json` 中（实现见 [`src/expertshell/spec.py`](src/expertshell/spec.py)）。

### 2.1 顶层结构

```json
{
  "schema_version": 2,
  "name": "tank_ai_fs4",
  "input_dim": 224,
  "arch": "resmlp",
  "hidden": [112, 112],
  "num_layers": 2,
  "hidden_dim": 112,
  "ffn_dim": 224,
  "target_params": 60000,
  "param_count": 61489,
  "hidden_activation": "gelu",
  "norm": "layernorm",
  "dropout": 0.1,
  "l2": 0.0001,
  "input_blocks": [
    {"name": "visual_emb", "dim": 32},
    {"name": "ego_state", "dim": 8},
    {"name": "enemies", "dim": 16}
  ],
  "temporal": {
    "mode": "frame_stack",
    "stack_frames": 4,
    "frame_dim": 56
  },
  "heads": {
    "move": {"kind": "categorical", "dim": 5, "class_names": ["stay", "up", "down", "left", "right"]},
    "fire": {"kind": "binary", "dim": 1}
  },
  "preprocess": {
    "kind": "zscore",
    "clip": 8.0
  }
}
```

### 2.2 支持的骨干架构（`arch`）

| `arch` | 结构说明 | 典型场景 |
|---|---|---|
| `linear` | 无隐藏层（线性层 + 输出头） | 超低延迟门控基线、高维向量线性探针 |
| `mlp` | 顺序全连接 + 可选 LayerNorm + 激活 + Dropout | `nano` / `tiny` 级门控与小样本任务 |
| `resmlp` | 投影层 + `N` 个 Pre-LN 残差 FFN 块 | `small` / `medium` 级多特征融合与游戏 AI |
| `swiglu_res` | 投影层 + `N` 个 SwiGLU 门控残差块 + 可选 FiLM 条件调制 | `large` 级多模态连续控制 / 30Hz 轨迹专家 |
| `auto` | 按 `target_params` 自动选型（`<80K -> mlp`，`>=80K -> resmlp`） | 快速原型 |

可选全局扩展字段：
- `input_mask: list[float] | null`：长度为 `input_dim` 的逐维掩码，在预处理之后、主干之前烘焙为逐元素乘法，用于特征消融或屏蔽泄露维度。
- `film: dict | null`：特征级线性调制（FiLM），从输入中切分指定 `cond_slice` 条件向量对主干/头进行缩放平移调制。
- `preprocess: dict | null`：支持 `identity`、`zscore`（含 `clip`、`log1p_indices`、条件子集拟合 `fit_when`）、`block_scale`（按切片缩放，如轨迹控制中的上下文/潜变量分段缩放）。

### 2.3 参数预算与预设（[`src/expertshell/sizing.py`](src/expertshell/sizing.py)）

`resolve_spec_for_budget(spec, target_params=..., num_layers=..., arch=...)` 使用二分搜索在 **8-对齐宽度（AVX2 SIMD 友好）** 网格上精确求解最接近目标参数量的隐藏层宽度，并写出精确 `param_count`。

| 预设 (`--preset`) | `target_params` | `num_layers` | 默认 `arch` |
|---|---:|---:|---|
| `nano` | 8,000 | 1 | `mlp` |
| `tiny` | 32,000 | 2 | `mlp` |
| `small` | 120,000 | 2 | `resmlp` |
| `medium` | 500,000 | 3 | `resmlp` |
| `large` | 2,500,000 | 2 | `swiglu_res` |

### 2.4 时序上下文模式（`TemporalSpec`）

| `temporal.mode` | 输入形态 | 推理状态管理 | 典型场景 |
|---|---|---|---|
| `none` | `[N, input_dim]` | 无状态 | 静态/单帧分类、2048 棋盘决策 |
| `frame_stack` | 单帧 `frame_dim`，拼接为 `[N, stack_frames * frame_dim]` | `DecisionRunner` 维护长度 `stack_frames` 环形缓冲（冷启动用首帧填满） | 2D 坦克大战速度/弹道推断、短窗节奏判断 |
| `gru` | 训练 `[N, T, input_dim]`，推理单步 `[1, input_dim]` + `h_in` -> `h_out` | ONNX 显式输入输出隐状态 `h_in`/`h_out`，`DecisionRunner` 自动持态与 `reset()` | 长程局部可观测决策（POMDP） |

### 2.5 输出头类型（`HeadSpec`）

支持单头（兼容 v1 `head` + `k`）与多头（`heads: dict[str, HeadSpec]`）：

| `kind` | 输出形状 | 激活 / 边界映射 | 默认损失（可覆盖） |
|---|---|---|---|
| `binary` | `[N, 1]` | `sigmoid` | `bce` |
| `multi_binary` | `[N, dim]` | 逐维独立 `sigmoid` | `bce` |
| `categorical` | `[N, dim]` | `softmax`（或 `export_activation="none"` 导出 logits） | `ce`（硬标签）或 `kl_distill`（软策略概率分布） |
| `continuous` | `[N, dim]` | `ranges=[lo, hi]` 区间映射（`sigmoid` / `soft_clamp`） | `huber`（可选 `bounded_bce_huber` + `dim_weights`） |
| `regression` | `[N, dim]` | 线性无界 | `huber` / `mse` / `smooth_l1` |
| `trajectory` | `[N, horizon, dim]` | 可选 `ranges` + `soft_clamp` / `cascaded_groups` / `kinematic_anchor` | `smooth_l1` / `range_smooth_l1`（支持 `dim_weights`） |

---

## 3. 标准数据契约（`StandardDataset` & `data_contract.json`）

实现见 [`src/expertshell/data_contract.py`](src/expertshell/data_contract.py)。蓝图导出时自动生成机器可读的 `data_contract.json`，训练前由 `validate_dataset(ds, spec)` 强制校验。

### 3.1 支持格式

1. **`.npz`（推荐，数值高效）**：
   - 输入：扁平 `X`（`float32`, `[N, input_dim]` 或 GRU 序列 `[N, T, input_dim]`），或按 `input_blocks` 分别存放 `X_<block_name>`（加载器自动校验维度并按 `spec.input_blocks` 顺序拼接）。
   - 标签：单头用 `y`；多头用 `y_<head_name>`。`categorical` 头同时接受 `[N]` 类索引（`int64`）或 `[N, K]` 软策略分布（`float32`）。
   - 可选辅助数组：
     - `split`：字符串数组，取值 `train | val | gold | test`
     - `group_id`：会话/视频/对局分组 ID（用于防泄漏检验）
     - `sample_weight`：`float32 [N]` 正样本权重
     - `action_mask`：`float32 [N, K]`（或多头 `action_mask_<head_name>`），`0/1` 合法动作掩码
     - `meta_json`：可选数据集元信息 JSON 字符串
2. **`.jsonl`（可读性高，适合轻量/文本驱动任务）**：
   - 每行 JSON 对象，包含 `x`（列表或 `{block_name: [...]}` 字典）、`y`（单头值/列表或多头 `{head_name: ...}` 字典），及可选 `split`、`group_id`、`sample_weight`、`action_mask`。

### 3.2 强制校验规则（`validate_dataset`）

- 维度与形状严格匹配 `spec.input_dim` / `temporal` / 每个 `HeadSpec`；
- 禁止 `NaN` / `Inf`；
- 标签值域校验：`binary`/`multi_binary` ∈ `[0, 1]`，`categorical` 硬索引 ∈ `[0, K-1]` 或软概率和≈1；
- **`group_id` 跨划分防泄漏检查**：若 `train` 与 `val`/`gold`/`test` 出现相同 `group_id`，校验直接报错；
- `gold` / `test` 划分**永不参与**权重更新、预处理统计量 `fit` 或阈值选择。

---

## 4. 训练、评估与校准契约（`TrainSpec` & `metrics.py`）

实现见 [`src/expertshell/train.py`](src/expertshell/train.py) 与 [`src/expertshell/metrics.py`](src/expertshell/metrics.py)。

- **预处理拟合**：仅在 `train` 折上拟合 `preprocess` 统计量（支持 `fit_when` 条件子集过滤，如仅在有效帧上统计均值方差），随后写入 `fitted_spec` 并作为常量缓冲区烘焙进模型。
- **训练特性**：CPU 确定性种子、`Adam`/`AdamW`、`none`/`cosine` 学习率调度、梯度裁剪（`grad_clip`）、EMA 权重滑动平均（`ema_decay`）、早停（`patience` + `min_epochs` 保护）、最佳验证集权重恢复。
- **代价不对称阈值校准**：支持在验证集上按策略自动选定工作阈值（写入 `spec.json` 与 `metrics.json`）：
  - `max_leak`：漏放率 `FP / N_neg ≤ ε` 约束下最小化误杀率；
  - `max_kill`：误杀率 `FN / N_pos ≤ ε` 约束下最小化漏放率；
  - `fbeta`：最大化加权 F-beta 分数。

---

## 5. 工件与 ONNX 导出契约（`artifact.py`）

训练完成后，[`save_artifact`](src/expertshell/artifact.py) 输出自包含目录：

```text
<artifact_dir>/
  spec.json          完整 ModelSpec（含已拟合的 preprocess、param_count、threshold）
  model.pt           PyTorch state_dict 权重
  model.onnx         ONNX opset 17 计算图（dynamo=False，单/多头或有状态 GRU）
  metrics.json       训练/验证/gold 指标、工作阈值、ONNX 数值对齐误差与延迟基准
  dataset.json       数据来源与形状摘要
  README.md          自动生成的工件卡
```

**导出验收红线**：
- 自动运行 `verify_onnx_parity_and_benchmark`：对比 PyTorch 与 ONNX Runtime 前向输出，最大绝对误差必须 `≤ 1e-4`（默认校验开启）；
- 有状态 `GRU` 模型导出双输入 `(x, h_in)` 与多输出 `(*head_outputs, h_out)`，保证多步滚动状态一致。

---

## 6. 零 PyTorch 运行时与视觉模型桥接（`runtime.py`）

[`DecisionRunner`](src/expertshell/runtime.py) 仅依赖 `numpy` + `onnxruntime` + Python 标准库，线程安全（`RLock`）：

- `runner = DecisionRunner(artifact_dir, onnx_filename="model.onnx", cpu_threads=2)`
- `runner.reset()`：清空 `frame_stack` 环形缓冲或归零 `GRU` 隐状态；
- `runner.predict(x_or_blocks)` / `runner.step(x_or_blocks)`：接受扁平向量或 `{block_name: array}` 字典，自动校验命名块维度并按 `spec.input_blocks` 顺序拼接，返回各头输出；
- `runner.act(x_or_blocks, policy_head=..., legal_mask=..., temperature=0.0)`：面向游戏 AI 的决策接口，应用合法动作掩码（`select_categorical_action`）并返回最终动作索引、归一化概率分布与其余辅助头输出；
- `pack_vision_decision_input(vision_out, state_scalars=..., board=..., text_emb=..., extra_blocks=..., spatial_pool_hw=...)`：将视觉卷积模型的 `visual_emb` / `image_emb` / `spatial_embs` / `salience` / `scene_conf` / `roi_box` 一键打包为 `DecisionRunner` 所需的命名输入块。

---

## 7. CLI 接口规范（`python -m expertshell`）

实现见 [`src/expertshell/cli.py`](src/expertshell/cli.py)：

```text
python -m expertshell design        --config <json|yaml> | (--input-blocks ... --heads ... --target-params ...) --out <dir>
python -m expertshell validate-data --spec <spec.json> --data <dataset.npz|jsonl>
python -m expertshell train         --spec <spec.json> --data <dataset.npz|jsonl> --out <artifact_dir> [--train-config <json|yaml>]
python -m expertshell inspect       <artifact_dir> [--onnx-name model.onnx]
python -m expertshell benchmark     <artifact_dir> [--threads 2 --warmup 30 --runs 300]
python -m expertshell graph validate  --graph <file.graph.json>
python -m expertshell graph compile   --graph <file.graph.json> [--out <dir> --export-onnx]
python -m expertshell graph from-spec --spec <spec.json> [--out <file.graph.json>]
python -m expertshell studio        [--host 127.0.0.1 --port 7860 --graph <path> --open]
```

---

## 8. 节点图 IR 与 Expert Studio（双通道 GUI + Agent 架构）

- **唯一真相源（`graph.json`）**：节点图定义位于 [`src/expertshell/graph/`](src/expertshell/graph/)，内置 5 大类别 18 种强类型节点（视觉/文本/状态输入、块拼装/预处理/时序、`linear`/`mlp`/`resmlp`/`swiglu_res` 主干、6 类输出头、训练器/动作选择器/执行出口）及 **`raw_spec_override` Agent 逃生舱**。
- **双向编译**：`compile_graph` 将图编译为标准 `ModelSpec`、`TrainSpec` 与 `data_contract.json`；`spec_to_graph` 可将任意既有 v1/v2 `spec.json` 自动布局为可视化节点图。
- **Agent 绕过 GUI 热同步**：[`src/expertshell/studio/server.py`](src/expertshell/studio/server.py) 监听活动 `graph.json` 磁盘变更，Agent 直接编辑文件或执行 CLI 时通过 SSE（`event: graph_external_change`）秒级热同步到画布，同时支持在线训练流式 Loss 监控与 `DecisionRunner` 实时探针。

---

## 8. 测试与验收基准

核心测试位于 [`tests/`](tests/)，通过 `python -m unittest discover -s tests -v` 执行：

1. [`tests/test_engine_v2.py`](tests/test_engine_v2.py)：v1 向后兼容、参数预算求解精度、显式 ONNX `input_mask` 与条件预处理烘焙、`.npz`/`.jsonl` 往返与跨组防泄漏、SwiGLU-Res + FiLM + 级联轨迹 + 运动学锚点 ONNX 导出、完整 CLI 闭环。
2. [`tests/test_game_ai_templates.py`](tests/test_game_ai_templates.py)：
   - **2048 AI**：视觉槽位 + 棋盘特征 + 软策略 KL 蒸馏 + 价值回归 + `legal_mask` 动作选择；
   - **2D 坦克大战（Frame-Stack）**：4 帧堆叠环形缓冲 + 5 分类移动头 + 二分类开火头；
   - **2D 坦克大战（Stateful GRU）**：6 步连续滚动推理 PyTorch vs ONNX 隐状态与输出对齐 `< 1e-4`。
