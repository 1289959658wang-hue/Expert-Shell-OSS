# Expert Shell & Studio Command Handbook

**English** | [简体中文](command.zh-CN.md)

All commands below run from the repository root (`Expert-Shell-OSS`).

## 1. Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

## 2. Launch Expert Studio (Visual Node Canvas + Agent Hot-Sync)

```powershell
# Launch Material 3 Web UI on http://127.0.0.1:7860 and open browser
.\.venv\Scripts\python.exe -m expertshell studio --host 127.0.0.1 --port 7860 --open

# Launch bound to a specific .graph.json file (external edits hot-sync live via SSE)
.\.venv\Scripts\python.exe -m expertshell studio --port 7860 --graph examples\graphs\v3_hierarchical_multiexpert.graph.json
```

## 3. Headless Graph CLI (Agent Direct Channel)

```powershell
# Validate topology, port dimensions, and parameter budget
.\.venv\Scripts\python.exe -m expertshell graph validate --graph examples\graphs\v3_macro_moe_5plus1_75m.graph.json

# Compile graph -> spec.json + data_contract.json + skeleton ONNX
.\.venv\Scripts\python.exe -m expertshell graph compile --graph examples\graphs\game_2048_studio.graph.json --out out\2048_bp

# Convert an existing ModelSpec JSON into a Studio .graph.json
.\.venv\Scripts\python.exe -m expertshell graph from-spec --spec examples\blueprints\game_tank_gru.json --out out\tank_gru.graph.json
```

## 4. Core Engine CLI & Tests

```powershell
# Solve a parameter budget and export blueprint
.\.venv\Scripts\python.exe -m expertshell design --config examples\blueprints\game_2048_policy_value.json --out out\bp

# Validate dataset contract, train, inspect, and benchmark ONNX artifact
.\.venv\Scripts\python.exe -m expertshell validate-data --spec out\bp\spec.json --data dataset.npz
.\.venv\Scripts\python.exe -m expertshell train --spec out\bp\spec.json --data dataset.npz --out out\artifact
.\.venv\Scripts\python.exe -m expertshell inspect out\artifact
.\.venv\Scripts\python.exe -m expertshell benchmark out\artifact --threads 2

# Run core unit test suite
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 5. Run Public Showcases & Speed Benchmarks

See [`showcases/README.md`](showcases/README.md) for all 4 public domains and the PyTorch vs ONNX speed benchmark suite.
