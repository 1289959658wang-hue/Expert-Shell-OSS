# Expert Shell 与 Studio 命令手册

[English](command.md) | **简体中文**

以下命令均在仓库根目录（`Expert-Shell-OSS`）下执行。

## 1. 环境初始化

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

## 2. 启动 Expert Studio（可视化节点画布 + Agent 磁盘热同步）

```powershell
# 在 http://127.0.0.1:7860 启动 Material 3 工作台并自动打开浏览器
.\.venv\Scripts\python.exe -m expertshell studio --host 127.0.0.1 --port 7860 --open

# 绑定指定 .graph.json 启动（外部脚本或 Agent 修改磁盘文件时画布通过 SSE 自动热同步）
.\.venv\Scripts\python.exe -m expertshell studio --port 7860 --graph examples\graphs\v3_hierarchical_multiexpert.graph.json
```

## 3. 无头图编排 CLI（Agent 直连通道）

```powershell
# 静态校验节点拓扑、端口维度与参数预算
.\.venv\Scripts\python.exe -m expertshell graph validate --graph examples\graphs\v3_macro_moe_5plus1_75m.graph.json

# 编译节点图 -> 输出 spec.json + data_contract.json + 骨架 ONNX
.\.venv\Scripts\python.exe -m expertshell graph compile --graph examples\graphs\game_2048_studio.graph.json --out out\2048_bp

# 将已有 ModelSpec JSON 反向转换为可编辑的 Studio .graph.json
.\.venv\Scripts\python.exe -m expertshell graph from-spec --spec examples\blueprints\game_tank_gru.json --out out\tank_gru.graph.json
```

## 4. 核心引擎 CLI 与单元测试

```powershell
# 按参数预算求解网络尺寸并导出蓝图
.\.venv\Scripts\python.exe -m expertshell design --config examples\blueprints\game_2048_policy_value.json --out out\bp

# 校验数据契约、训练导出、工件巡检与 ONNX 延迟压测
.\.venv\Scripts\python.exe -m expertshell validate-data --spec out\bp\spec.json --data dataset.npz
.\.venv\Scripts\python.exe -m expertshell train --spec out\bp\spec.json --data dataset.npz --out out\artifact
.\.venv\Scripts\python.exe -m expertshell inspect out\artifact
.\.venv\Scripts\python.exe -m expertshell benchmark out\artifact --threads 2

# 运行核心单元测试套件
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 5. 运行公开实证与速度压测

全部 4 个跨领域公开实证与 PyTorch 对比压测的一键复现命令，请参阅 [`showcases/README.zh-CN.md`](showcases/README.zh-CN.md)。
