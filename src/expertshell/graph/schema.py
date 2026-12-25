"""Headless ComfyUI-style Graph IR schema and node catalog for ``expert-shell`` v2.

``graph.json`` is the Single Source of Truth shared between the Studio GUI and
headless Agent automation. Every node type declares typed input/output ports,
default parameters, and a UI/agent parameter schema.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

NODE_CATEGORIES: list[dict[str, str]] = [
    {"id": "sensor", "label": "感知与输入", "color": "#1A73E8"},
    {"id": "feature", "label": "特征与时序", "color": "#007B83"},
    {"id": "model", "label": "决策骨干", "color": "#9334E6"},
    {"id": "head", "label": "输出头", "color": "#188038"},
    {"id": "runtime", "label": "训练与执行", "color": "#E37400"},
]

NODE_CATALOG: dict[str, dict[str, Any]] = {
    # ------------------------------------------------------------------
    # 感知与输入 (sensor)
    # ------------------------------------------------------------------
    "visual_model": {
        "type": "visual_model",
        "title": "视觉感知模型",
        "category": "sensor",
        "description": "接入视觉编码器，输出全局视觉向量、空间特征网格、显著性与目标区域框。",
        "inputs": [],
        "outputs": [
            {"name": "visual_emb", "label": "视觉向量", "type": "block"},
            {"name": "spatial_grid", "label": "空间网格", "type": "block"},
            {"name": "salience", "label": "显著性", "type": "block"},
            {"name": "roi_box", "label": "目标框", "type": "block"},
        ],
        "default_params": {
            "visual_emb_dim": 32,
            "spatial_grid_dim": 0,
            "include_salience": False,
            "include_roi_box": False,
            "model_path": "",
        },
        "param_schema": [
            {"name": "visual_emb_dim", "label": "视觉向量维度", "type": "int", "default": 32, "min": 0, "max": 4096},
            {"name": "spatial_grid_dim", "label": "空间网格维度", "type": "int", "default": 0, "min": 0, "max": 8192},
            {"name": "include_salience", "label": "包含显著性标量 (1维)", "type": "bool", "default": False},
            {"name": "include_roi_box", "label": "包含目标框坐标 (4维)", "type": "bool", "default": False},
            {"name": "model_path", "label": "视觉模型路径 (ONNX/目录)", "type": "str", "default": ""},
        ],
    },
    "text_encoder": {
        "type": "text_encoder",
        "title": "文本语义编码器",
        "category": "sensor",
        "description": "冻结的语义文本向量输入块（例如 E5-small 384维向量）。",
        "inputs": [],
        "outputs": [
            {"name": "text_emb", "label": "文本向量", "type": "block"},
        ],
        "default_params": {
            "dim": 384,
            "block_name": "text_emb",
            "encoder_name": "e5-small",
        },
        "param_schema": [
            {"name": "dim", "label": "向量维度", "type": "int", "default": 384, "min": 1, "max": 4096},
            {"name": "block_name", "label": "特征块名称", "type": "str", "default": "text_emb"},
            {"name": "encoder_name", "label": "编码器名称", "type": "str", "default": "e5-small"},
        ],
    },
    "state_block": {
        "type": "state_block",
        "title": "数值状态块",
        "category": "sensor",
        "description": "命名结构化数值向量（如棋盘局势、自身状态、上下文标量等）。",
        "inputs": [],
        "outputs": [
            {"name": "block", "label": "特征块", "type": "block"},
        ],
        "default_params": {
            "block_name": "scalars",
            "dim": 8,
            "description": "结构化数值状态",
        },
        "param_schema": [
            {"name": "block_name", "label": "特征块名称", "type": "str", "default": "scalars"},
            {"name": "dim", "label": "特征维度", "type": "int", "default": 8, "min": 1, "max": 4096},
            {"name": "description", "label": "含义说明", "type": "str", "default": "结构化数值状态"},
        ],
    },
    # ------------------------------------------------------------------
    # 特征与时序 (feature)
    # ------------------------------------------------------------------
    "block_packer": {
        "type": "block_packer",
        "title": "特征块拼装器",
        "category": "feature",
        "description": "将多个感知与数值状态块按顺序拼接为单帧特征向量。",
        "inputs": [
            {"name": "blocks", "label": "输入块", "type": "block", "multi": True},
        ],
        "outputs": [
            {"name": "features", "label": "聚合特征", "type": "features"},
        ],
        "default_params": {
            "order_override": "",
        },
        "param_schema": [
            {
                "name": "order_override",
                "label": "拼接顺序覆盖（逗号分隔）",
                "type": "str",
                "default": "",
            },
        ],
    },
    "preprocess": {
        "type": "preprocess",
        "title": "特征预处理",
        "category": "feature",
        "description": "在训练集上拟合归一化、截断与置零掩码规则，并烘焙进 ONNX 计算图。",
        "inputs": [
            {"name": "features", "label": "输入特征", "type": "features"},
        ],
        "outputs": [
            {"name": "features", "label": "输出特征", "type": "features"},
        ],
        "default_params": {
            "kind": "zscore",
            "clip": 8.0,
            "mask_indices": "",
        },
        "param_schema": [
            {
                "name": "kind",
                "label": "归一化方式",
                "type": "select",
                "default": "zscore",
                "options": ["zscore", "identity", "block_scale"],
            },
            {"name": "clip", "label": "绝对值截断上限", "type": "float", "default": 8.0, "min": 0.0, "max": 1000.0},
            {
                "name": "mask_indices",
                "label": "置零屏蔽维索引（逗号分隔）",
                "type": "str",
                "default": "",
            },
        ],
    },
    "temporal": {
        "type": "temporal",
        "title": "时序上下文",
        "category": "feature",
        "description": "配置无状态单帧、滑动多帧堆叠或有状态 GRU 时序记忆。",
        "inputs": [
            {"name": "features", "label": "输入特征", "type": "features"},
        ],
        "outputs": [
            {"name": "features", "label": "时序特征", "type": "features"},
        ],
        "default_params": {
            "mode": "none",
            "stack_frames": 4,
            "gru_hidden_dim": 64,
            "gru_layers": 1,
            "tcn_channels": 32,
            "tcn_layers": 3,
            "tcn_kernel_size": 3,
        },
        "param_schema": [
            {
                "name": "mode",
                "label": "时序模式",
                "type": "select",
                "default": "none",
                "options": ["none", "frame_stack", "gru", "causal_tcn"],
            },
            {"name": "stack_frames", "label": "堆叠帧数", "type": "int", "default": 4, "min": 2, "max": 64},
            {"name": "gru_hidden_dim", "label": "GRU 隐藏维度", "type": "int", "default": 64, "min": 4, "max": 1024},
            {"name": "gru_layers", "label": "GRU 层数", "type": "int", "default": 1, "min": 1, "max": 4},
            {"name": "tcn_channels", "label": "TCN 通道数", "type": "int", "default": 32, "min": 8, "max": 512},
            {"name": "tcn_layers", "label": "TCN 膨胀层数", "type": "int", "default": 3, "min": 1, "max": 8},
            {"name": "tcn_kernel_size", "label": "TCN 卷积核宽", "type": "int", "default": 3, "min": 2, "max": 9},
        ],
    },
    # ------------------------------------------------------------------
    # 决策骨干 (model)
    # ------------------------------------------------------------------
    "backbone": {
        "type": "backbone",
        "title": "决策骨干 / 维度专家",
        "category": "model",
        "description": "通用正交神经计算块：可作单主干、维度叶专家，也可串联在 trunk/tokens 后作深层主干；通过参数直接开启 Looped 权重复用循环 (loop_steps>1) 与稀疏 MoE 领域专家路由 (moe_experts>=2)，无需额外节点。",
        "inputs": [
            {"name": "features", "label": "输入特征", "type": "features", "optional": True},
            {"name": "block", "label": "直连特征块", "type": "block", "multi": True, "optional": True},
            {"name": "tokens", "label": "上游 Token 列表", "type": "token", "multi": True, "optional": True},
            {"name": "trunk", "label": "上游主干表征", "type": "trunk", "optional": True},
            {"name": "film_cond", "label": "条件调制 (特征块)", "type": "block", "optional": True},
            {"name": "cond_token", "label": "宏观/条件调制 Token", "type": "token", "optional": True},
        ],
        "outputs": [
            {"name": "trunk", "label": "骨干表征", "type": "trunk"},
            {"name": "token", "label": "专家 Token", "type": "token"},
        ],
        "default_params": {
            "arch": "resmlp",
            "target_params": 60000,
            "num_layers": 2,
            "hidden_dim": 0,
            "token_dim": 0,
            "ffn_mult": 2.0,
            "activation": "gelu",
            "norm": "layernorm",
            "dropout": 0.05,
            "l2": 0.0001,
            "aux_head": "none",
            "loop_steps": 1,
            "adaptive_halting": False,
            "ponder_prior": 0.25,
            "ponder_kl_weight": 0.02,
            "input_injection": True,
            "moe_experts": 0,
            "moe_top_k": 2,
            "moe_routing_mode": "domain_routed",
            "moe_num_domains": 4,
            "moe_domain_block": "cross_asset_ctx",
            "moe_domain_slice_offset": -4,
            "moe_domain_prior_bias": 2.0,
            "moe_expert_ffn_mult": 2.0,
            "moe_aux_weight": 0.01,
        },
        "param_schema": [
            {
                "name": "arch",
                "label": "网络架构",
                "type": "select",
                "default": "resmlp",
                "options": ["auto", "linear", "mlp", "resmlp", "swiglu_res"],
            },
            {"name": "target_params", "label": "目标参数预算 (0=按层宽)", "type": "int", "default": 60000, "min": 0, "max": 50000000},
            {"name": "num_layers", "label": "隐藏层数", "type": "int", "default": 2, "min": 0, "max": 16},
            {"name": "hidden_dim", "label": "显式层宽 (0=自动求解)", "type": "int", "default": 0, "min": 0, "max": 4096},
            {"name": "token_dim", "label": "输出维度 (0=同层宽)", "type": "int", "default": 0, "min": 0, "max": 2048},
            {"name": "ffn_mult", "label": "FFN 宽度扩张倍率", "type": "float", "default": 2.0, "min": 0.5, "max": 6.0, "step": 0.5},
            {
                "name": "activation",
                "label": "激活函数",
                "type": "select",
                "default": "gelu",
                "options": ["gelu", "relu", "silu", "tanh"],
            },
            {
                "name": "norm",
                "label": "层归一化",
                "type": "select",
                "default": "layernorm",
                "options": ["layernorm", "none"],
            },
            {"name": "dropout", "label": "随机失活率", "type": "float", "default": 0.05, "min": 0.0, "max": 0.9, "step": 0.01},
            {"name": "l2", "label": "L2 权重衰减", "type": "float", "default": 0.0001, "min": 0.0, "max": 1.0, "step": 0.0001},
            {
                "name": "aux_head",
                "label": "叶专家辅助监督",
                "type": "select",
                "default": "none",
                "options": ["none", "regression", "binary"],
            },
            {"name": "loop_steps", "label": "Looped 循环步数 R (1=关闭)", "type": "int", "default": 1, "min": 1, "max": 16},
            {"name": "adaptive_halting", "label": "PonderNet 自适应停机", "type": "bool", "default": False},
            {"name": "ponder_prior", "label": "停机几何先验 λ_p", "type": "float", "default": 0.25, "min": 0.05, "max": 0.9, "step": 0.05},
            {"name": "ponder_kl_weight", "label": "停机正则权重", "type": "float", "default": 0.02, "min": 0.0, "max": 0.5, "step": 0.002},
            {"name": "input_injection", "label": "每步输入锚点注入 (防漂移)", "type": "bool", "default": True},
            {"name": "moe_experts", "label": "稀疏 MoE 专家数 E (0=稠密)", "type": "int", "default": 0, "min": 0, "max": 32},
            {"name": "moe_top_k", "label": "MoE 激活专家数 Top-K", "type": "int", "default": 2, "min": 1, "max": 8},
            {
                "name": "moe_routing_mode",
                "label": "MoE 路由隔离模式",
                "type": "select",
                "default": "domain_routed",
                "options": ["domain_routed", "hybrid_guided", "soft_topk"],
            },
            {"name": "moe_num_domains", "label": "MoE 领域桶数量", "type": "int", "default": 4, "min": 1, "max": 16},
            {"name": "moe_domain_block", "label": "领域 One-Hot 特征块名", "type": "str", "default": "domain_ctx"},
            {"name": "moe_domain_slice_offset", "label": "领域块内切片偏移", "type": "int", "default": -4, "min": -64, "max": 64},
            {"name": "moe_domain_prior_bias", "label": "混合引导先验偏置", "type": "float", "default": 2.0, "min": 0.0, "max": 8.0, "step": 0.5},
            {"name": "moe_expert_ffn_mult", "label": "MoE 单专家 FFN 倍率", "type": "float", "default": 2.0, "min": 0.5, "max": 6.0, "step": 0.5},
            {"name": "moe_aux_weight", "label": "MoE 负载均衡权重", "type": "float", "default": 0.01, "min": 0.0, "max": 0.5, "step": 0.005},
        ],
    },
    "bidir_cnn": {
        "type": "bidir_cnn",
        "title": "双向多尺度 CNN 专家",
        "category": "model",
        "description": "正向(局部→大局)+反向(大局→局部)双向注意力卷积视觉专家，支持任意 2D 空间网格、时频谱图与多尺度物理场，层数/通道自由可配。",
        "inputs": [
            {"name": "image_grid", "label": "2D 栅格输入", "type": "block", "optional": True},
        ],
        "outputs": [
            {"name": "token", "label": "视觉 Token", "type": "token"},
            {"name": "visual_emb", "label": "视觉特征块", "type": "block"},
        ],
        "default_params": {
            "expert_name": "chart_cnn",
            "in_channels": 5,
            "grid_h": 32,
            "grid_w": 48,
            "num_stages": 4,
            "base_channels": 24,
            "bidirectional": True,
            "spatial_attention": True,
            "token_dim": 32,
            "target_params": 0,
            "dropout": 0.1,
        },
        "param_schema": [
            {"name": "expert_name", "label": "视觉专家名称", "type": "str", "default": "spatial_cnn"},
            {"name": "in_channels", "label": "输入通道数 (如双标尺+量+Coord)", "type": "int", "default": 5, "min": 1, "max": 64},
            {"name": "grid_h", "label": "网格高度 H (价格/空间行)", "type": "int", "default": 32, "min": 8, "max": 256},
            {"name": "grid_w", "label": "网格宽度 W (时间/空间列)", "type": "int", "default": 48, "min": 8, "max": 256},
            {"name": "num_stages", "label": "多尺度阶段层数", "type": "int", "default": 4, "min": 2, "max": 6},
            {"name": "base_channels", "label": "基础卷积通道数", "type": "int", "default": 24, "min": 8, "max": 128},
            {"name": "bidirectional", "label": "双向监测 (局部↔大局)", "type": "bool", "default": True},
            {"name": "spatial_attention", "label": "多点空间注意力调制", "type": "bool", "default": True},
            {"name": "token_dim", "label": "输出 Token 维度", "type": "int", "default": 32, "min": 8, "max": 256},
            {"name": "target_params", "label": "目标参数预算 (0=按通道计算)", "type": "int", "default": 0, "min": 0, "max": 10000000},
            {"name": "dropout", "label": "随机失活率", "type": "float", "default": 0.1, "min": 0.0, "max": 0.8, "step": 0.01},
        ],
    },
    "attention_converge": {
        "type": "attention_converge",
        "title": "跨专家注意力收敛层",
        "category": "model",
        "description": "汇聚多个维度专家 Token，经多头自注意力与动态权重门控逐步收敛降维；可多层树状串联，最顶层直接输出 trunk 接决策头。",
        "inputs": [
            {"name": "tokens", "label": "专家 Token 列表", "type": "token", "multi": True},
            {"name": "cond_token", "label": "宏观/条件调制", "type": "token", "optional": True},
            {"name": "domain_cond", "label": "领域路由块", "type": "block", "optional": True},
        ],
        "outputs": [
            {"name": "token", "label": "收敛 Token", "type": "token"},
            {"name": "trunk", "label": "决策主干表征", "type": "trunk"},
        ],
        "default_params": {
            "stage_name": "converge",
            "num_layers": 1,
            "num_heads": 4,
            "token_dim": 32,
            "out_dim": 48,
            "ffn_mult": 2.0,
            "routing_mode": "attention_gate",
            "modality_dropout": 0.15,
            "dropout": 0.1,
            "loop_steps": 1,
            "adaptive_halting": False,
            "ponder_prior": 0.25,
            "ponder_kl_weight": 0.02,
            "input_injection": True,
            "has_shared_branch": True,
            "num_domains": 5,
            "domain_block": "domain_routing_5d",
            "domain_slice_offset": -5,
        },
        "param_schema": [
            {"name": "stage_name", "label": "收敛节点名称", "type": "str", "default": "converge"},
            {"name": "num_layers", "label": "注意力层数", "type": "int", "default": 1, "min": 1, "max": 8},
            {"name": "num_heads", "label": "注意力头数", "type": "int", "default": 4, "min": 1, "max": 16},
            {"name": "token_dim", "label": "统一 Token 维度", "type": "int", "default": 32, "min": 8, "max": 1024},
            {"name": "out_dim", "label": "收敛降维输出宽度", "type": "int", "default": 48, "min": 8, "max": 2048},
            {"name": "ffn_mult", "label": "FFN 扩张倍率", "type": "float", "default": 2.0, "min": 1.0, "max": 6.0, "step": 0.5},
            {
                "name": "routing_mode",
                "label": "动态权重路由方式",
                "type": "select",
                "default": "attention_gate",
                "options": [
                    "attention_gate",
                    "softmax_weighted",
                    "cls_token",
                    "domain_sparse_router",
                    "hybrid_sparse_router",
                ],
            },
            {"name": "modality_dropout", "label": "专家块失活率 (防坍缩)", "type": "float", "default": 0.15, "min": 0.0, "max": 0.6, "step": 0.05},
            {"name": "dropout", "label": "注意力随机失活", "type": "float", "default": 0.1, "min": 0.0, "max": 0.8, "step": 0.01},
            {"name": "loop_steps", "label": "Looped 循环步数 R (1=关闭)", "type": "int", "default": 1, "min": 1, "max": 12},
            {"name": "adaptive_halting", "label": "PonderNet 自适应停机", "type": "bool", "default": False},
            {"name": "ponder_prior", "label": "停机几何先验 λ_p", "type": "float", "default": 0.25, "min": 0.05, "max": 0.9, "step": 0.05},
            {"name": "ponder_kl_weight", "label": "停机正则权重", "type": "float", "default": 0.02, "min": 0.0, "max": 0.5, "step": 0.005},
            {"name": "input_injection", "label": "每步输入锚点注入 (防漂移)", "type": "bool", "default": True},
            {"name": "has_shared_branch", "label": "首路为共享通才主网 (tokens[0])", "type": "bool", "default": True},
            {"name": "num_domains", "label": "稀疏分支领域数 D", "type": "int", "default": 5, "min": 1, "max": 16},
            {"name": "domain_block", "label": "领域 One-Hot 特征块名", "type": "str", "default": "domain_routing_5d"},
            {"name": "domain_slice_offset", "label": "领域块内切片偏移", "type": "int", "default": -5, "min": -64, "max": 64},
        ],
    },
    "raw_spec_override": {
        "type": "raw_spec_override",
        "title": "底层规格覆写",
        "category": "model",
        "description": "Agent 逃生舱：直接加载本地 spec.json 或内联 JSON 覆写规则，绕过常规界面控件。",
        "inputs": [
            {"name": "features", "label": "输入特征", "type": "features", "optional": True},
        ],
        "outputs": [
            {"name": "trunk", "label": "骨干表征", "type": "trunk"},
        ],
        "default_params": {
            "spec_path": "",
            "override_json": "{}",
        },
        "param_schema": [
            {"name": "spec_path", "label": "基础 spec.json 路径", "type": "str", "default": ""},
            {"name": "override_json", "label": "内联 JSON 覆写内容", "type": "json", "default": "{}"},
        ],
    },
    # ------------------------------------------------------------------
    # 输出头 (head)
    # ------------------------------------------------------------------
    "head_binary": {
        "type": "head_binary",
        "title": "二分类门控头",
        "category": "head",
        "description": "单路 Sigmoid 二分类开关输出头，支持按约束自动校准工作阈值。",
        "inputs": [
            {"name": "trunk", "label": "骨干表征", "type": "trunk"},
        ],
        "outputs": [
            {"name": "head", "label": "输出头", "type": "head"},
        ],
        "default_params": {
            "head_name": "output",
            "loss_weight": 1.0,
            "threshold": 0.5,
        },
        "param_schema": [
            {"name": "head_name", "label": "输出头名称", "type": "str", "default": "output"},
            {"name": "loss_weight", "label": "损失权重", "type": "float", "default": 1.0, "min": 0.001, "max": 100.0},
            {"name": "threshold", "label": "判定阈值", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
        ],
    },
    "head_multi_binary": {
        "type": "head_multi_binary",
        "title": "多标签开关头",
        "category": "head",
        "description": "多路独立 Sigmoid 布尔标记输出头（适合组合按键或并行触发）。",
        "inputs": [
            {"name": "trunk", "label": "骨干表征", "type": "trunk"},
        ],
        "outputs": [
            {"name": "head", "label": "输出头", "type": "head"},
        ],
        "default_params": {
            "head_name": "flags",
            "dim": 4,
            "loss_weight": 1.0,
        },
        "param_schema": [
            {"name": "head_name", "label": "输出头名称", "type": "str", "default": "flags"},
            {"name": "dim", "label": "标记数量", "type": "int", "default": 4, "min": 2, "max": 512},
            {"name": "loss_weight", "label": "损失权重", "type": "float", "default": 1.0, "min": 0.001, "max": 100.0},
        ],
    },
    "head_categorical": {
        "type": "head_categorical",
        "title": "离散策略分类头",
        "category": "head",
        "description": "离散动作或类别 Softmax 策略头，支持交叉熵与软策略 KL 蒸馏。",
        "inputs": [
            {"name": "trunk", "label": "骨干表征", "type": "trunk"},
        ],
        "outputs": [
            {"name": "head", "label": "输出头", "type": "head"},
        ],
        "default_params": {
            "head_name": "policy",
            "dim": 4,
            "class_names": "up,down,left,right",
            "loss": "auto",
            "uncertainty_mode": "softmax",
            "density_gate": True,
            "abstain_vacuity_max": 0.65,
            "loss_weight": 1.0,
        },
        "param_schema": [
            {"name": "head_name", "label": "输出头名称", "type": "str", "default": "policy"},
            {"name": "dim", "label": "动作类别数", "type": "int", "default": 4, "min": 2, "max": 1024},
            {"name": "class_names", "label": "类别名称（逗号分隔）", "type": "str", "default": "up,down,left,right"},
            {
                "name": "loss",
                "label": "损失模式",
                "type": "select",
                "default": "auto",
                "options": ["auto", "ce", "kl_distill"],
            },
            {
                "name": "uncertainty_mode",
                "label": "不确定性 / 拒识模式",
                "type": "select",
                "default": "softmax",
                "options": ["softmax", "evidential"],
            },
            {"name": "density_gate", "label": "隐空间密度 OOD 门控", "type": "bool", "default": True},
            {"name": "abstain_vacuity_max", "label": "拒识 Vacuity 上限", "type": "float", "default": 0.65, "min": 0.05, "max": 0.99, "step": 0.05},
            {"name": "loss_weight", "label": "损失权重", "type": "float", "default": 1.0, "min": 0.001, "max": 100.0},
        ],
    },
    "head_continuous": {
        "type": "head_continuous",
        "title": "有界连续控制头",
        "category": "head",
        "description": "将连续控制量平滑映射至指定区间 [下界, 上界]（如摇杆、转向或姿态参数）。",
        "inputs": [
            {"name": "trunk", "label": "骨干表征", "type": "trunk"},
        ],
        "outputs": [
            {"name": "head", "label": "输出头", "type": "head"},
        ],
        "default_params": {
            "head_name": "control",
            "dim": 2,
            "range_lo": -1.0,
            "range_hi": 1.0,
            "bound_mode": "sigmoid",
            "distribution": "point",
            "mdn_components": 4,
            "mdn_sigma_min": 0.002,
            "mdn_decode": "mean",
            "loss_weight": 1.0,
        },
        "param_schema": [
            {"name": "head_name", "label": "输出头名称", "type": "str", "default": "control"},
            {"name": "dim", "label": "输出维度", "type": "int", "default": 2, "min": 1, "max": 512},
            {"name": "range_lo", "label": "区间下界", "type": "float", "default": -1.0},
            {"name": "range_hi", "label": "区间上界", "type": "float", "default": 1.0},
            {
                "name": "bound_mode",
                "label": "边界映射方式",
                "type": "select",
                "default": "sigmoid",
                "options": ["sigmoid", "soft_clamp"],
            },
            {
                "name": "distribution",
                "label": "输出分布模式",
                "type": "select",
                "default": "point",
                "options": ["point", "mdn_gaussian", "mdn_student_t"],
            },
            {"name": "mdn_components", "label": "MDN 混合分量数", "type": "int", "default": 4, "min": 2, "max": 12},
            {"name": "mdn_sigma_min", "label": "MDN 最小标准差下界", "type": "float", "default": 0.002, "min": 0.0001, "max": 1.0, "step": 0.001},
            {
                "name": "mdn_decode",
                "label": "MDN 推理输出策略",
                "type": "select",
                "default": "mean",
                "options": ["mean", "mode", "sample"],
            },
            {"name": "loss_weight", "label": "损失权重", "type": "float", "default": 1.0, "min": 0.001, "max": 100.0},
        ],
    },
    "head_regression": {
        "type": "head_regression",
        "title": "回归与价值评估头",
        "category": "head",
        "description": "无界标量或向量回归输出头（常用于局势打分与状态价值评估）。",
        "inputs": [
            {"name": "trunk", "label": "骨干表征", "type": "trunk"},
        ],
        "outputs": [
            {"name": "head", "label": "输出头", "type": "head"},
        ],
        "default_params": {
            "head_name": "value",
            "dim": 1,
            "loss": "huber",
            "loss_weight": 0.5,
        },
        "param_schema": [
            {"name": "head_name", "label": "输出头名称", "type": "str", "default": "value"},
            {"name": "dim", "label": "输出维度", "type": "int", "default": 1, "min": 1, "max": 512},
            {
                "name": "loss",
                "label": "损失函数",
                "type": "select",
                "default": "huber",
                "options": ["auto", "huber", "mse", "smooth_l1"],
            },
            {"name": "loss_weight", "label": "损失权重", "type": "float", "default": 0.5, "min": 0.001, "max": 100.0},
        ],
    },
    "head_trajectory": {
        "type": "head_trajectory",
        "title": "多步轨迹预测头",
        "category": "head",
        "description": "输出未来多帧连续动作块 [时间步, 通道数]（适用于 30Hz Live2D 躯干控制）。",
        "inputs": [
            {"name": "trunk", "label": "骨干表征", "type": "trunk"},
        ],
        "outputs": [
            {"name": "head", "label": "输出头", "type": "head"},
        ],
        "default_params": {
            "head_name": "trajectory",
            "dim": 15,
            "horizon": 8,
            "range_lo": -1.0,
            "range_hi": 1.0,
            "loss_weight": 1.0,
        },
        "param_schema": [
            {"name": "head_name", "label": "输出头名称", "type": "str", "default": "trajectory"},
            {"name": "dim", "label": "单步通道数", "type": "int", "default": 15, "min": 1, "max": 256},
            {"name": "horizon", "label": "预测步长", "type": "int", "default": 8, "min": 1, "max": 128},
            {"name": "range_lo", "label": "区间下界", "type": "float", "default": -1.0},
            {"name": "range_hi", "label": "区间上界", "type": "float", "default": 1.0},
            {"name": "loss_weight", "label": "损失权重", "type": "float", "default": 1.0, "min": 0.001, "max": 100.0},
        ],
    },
    # ------------------------------------------------------------------
    # 训练与执行 (runtime)
    # ------------------------------------------------------------------
    "dataset_source": {
        "type": "dataset_source",
        "title": "数据源节点",
        "category": "runtime",
        "description": "加载标准 .npz/.jsonl 数据集，或自动生成符合当前契约的合成验证数据。",
        "inputs": [],
        "outputs": [
            {"name": "dataset", "label": "数据集", "type": "dataset"},
        ],
        "default_params": {
            "data_path": "",
            "use_synthetic": True,
            "synthetic_samples": 360,
        },
        "param_schema": [
            {"name": "data_path", "label": "数据文件路径 (.npz/.jsonl)", "type": "str", "default": ""},
            {"name": "use_synthetic", "label": "无数据时使用合成数据", "type": "bool", "default": True},
            {"name": "synthetic_samples", "label": "合成样本数量", "type": "int", "default": 360, "min": 20, "max": 100000},
        ],
    },
    "trainer": {
        "type": "trainer",
        "title": "训练与 ONNX 导出器",
        "category": "runtime",
        "description": "按编译规格执行训练并导出经过数值对齐校验的 ONNX 与权重产物。",
        "inputs": [
            {"name": "heads", "label": "输出头", "type": "head", "multi": True},
            {"name": "dataset", "label": "数据集", "type": "dataset", "optional": True},
        ],
        "outputs": [
            {"name": "artifact", "label": "模型产物", "type": "artifact"},
        ],
        "default_params": {
            "epochs": 30,
            "batch_size": 64,
            "lr": 0.003,
            "optimizer": "adamw",
            "scheduler": "cosine",
            "patience": 10,
            "seed": 42,
            "out_dir": "",
        },
        "param_schema": [
            {"name": "epochs", "label": "训练轮数", "type": "int", "default": 30, "min": 1, "max": 5000},
            {"name": "batch_size", "label": "批大小", "type": "int", "default": 64, "min": 1, "max": 8192},
            {"name": "lr", "label": "学习率", "type": "float", "default": 0.003, "min": 1e-6, "max": 1.0, "step": 0.0005},
            {
                "name": "optimizer",
                "label": "优化器",
                "type": "select",
                "default": "adamw",
                "options": ["adamw", "adam"],
            },
            {
                "name": "scheduler",
                "label": "学习率调度",
                "type": "select",
                "default": "cosine",
                "options": ["cosine", "none"],
            },
            {"name": "patience", "label": "早停耐心轮数", "type": "int", "default": 10, "min": 1, "max": 500},
            {"name": "seed", "label": "随机种子", "type": "int", "default": 42, "min": 0, "max": 999999},
            {"name": "out_dir", "label": "产物输出目录", "type": "str", "default": ""},
        ],
    },
    "action_selector": {
        "type": "action_selector",
        "title": "动作决策与持仓门控",
        "category": "runtime",
        "description": "从输出头实时筛选最终动作，支持合法动作掩码、Evidential 拒识，以及可选第 6 维持仓状态与异步慢速层熔断接入。",
        "inputs": [
            {"name": "heads", "label": "输出头", "type": "head", "multi": True},
            {"name": "ego_state", "label": "自身持仓状态 (第6维)", "type": "block", "optional": True},
            {"name": "slow_macro", "label": "慢速风控 / 选池", "type": "block", "optional": True},
        ],
        "outputs": [
            {"name": "action", "label": "选定动作", "type": "action"},
        ],
        "default_params": {
            "policy_head": "policy",
            "temperature": 0.0,
            "use_legal_mask": True,
            "market_rule": "generic",
            "fee_bps": 5.0,
            "min_rebalance_delta": 0.05,
            "abstain_to_flat": True,
        },
        "param_schema": [
            {"name": "policy_head", "label": "主策略 / 门控头名称", "type": "str", "default": "policy"},
            {"name": "temperature", "label": "采样温度", "type": "float", "default": 0.0, "min": 0.0, "max": 5.0, "step": 0.05},
            {"name": "use_legal_mask", "label": "启用合法动作掩码", "type": "bool", "default": True},
            {
                "name": "market_rule",
                "label": "执行护栏规则模板",
                "type": "select",
                "default": "generic",
                "options": ["generic", "generic_gate", "strict_guard"],
            },
            {"name": "fee_bps", "label": "执行代价/摩擦系数", "type": "float", "default": 5.0, "min": 0.0, "max": 100.0, "step": 0.5},
            {"name": "min_rebalance_delta", "label": "最小切换死区", "type": "float", "default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01},
            {"name": "abstain_to_flat", "label": "OOD 拒识时自动回退安全态", "type": "bool", "default": True},
        ],
    },
    "action_sink": {
        "type": "action_sink",
        "title": "动作执行出口",
        "category": "runtime",
        "description": "将决策结果下发至业务目标（游戏按键、Live2D 驱动、大模型门控或回调）。",
        "inputs": [
            {"name": "action", "label": "选定动作", "type": "action"},
        ],
        "outputs": [],
        "default_params": {
            "sink_kind": "game_key",
            "target_label": "游戏控制器",
        },
        "param_schema": [
            {
                "name": "sink_kind",
                "label": "执行通道类型",
                "type": "select",
                "default": "game_key",
                "options": ["game_key", "live2d", "llm_gate", "callback"],
            },
            {"name": "target_label", "label": "目标设备 / 服务名", "type": "str", "default": "游戏控制器"},
        ],
    },
}


def get_node_catalog() -> dict[str, Any]:
    """Return UI/Agent-ready node catalog with ordered categories and node definitions."""
    return {
        "categories": copy.deepcopy(NODE_CATEGORIES),
        "nodes": [copy.deepcopy(NODE_CATALOG[k]) for k in NODE_CATALOG],
    }


def resolve_node_params(node: "GraphNode") -> dict[str, Any]:
    """Merge node's explicit params over its catalog default_params."""
    cat = NODE_CATALOG.get(node.type)
    defaults = copy.deepcopy(cat["default_params"]) if cat is not None else {}
    defaults.update(node.params or {})
    return defaults


@dataclass
class GraphNode:
    """Single node instance on a headless decision pipeline graph."""

    id: str
    type: str
    title: str = ""
    x: float = 0.0
    y: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id = str(self.id)
        self.type = str(self.type)
        if not self.title and self.type in NODE_CATALOG:
            self.title = str(NODE_CATALOG[self.type]["title"])
        self.x = float(self.x)
        self.y = float(self.y)
        self.params = dict(self.params) if self.params is not None else {}

    def resolved_params(self) -> dict[str, Any]:
        return resolve_node_params(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "title": self.title,
            "x": self.x,
            "y": self.y,
            "params": copy.deepcopy(self.params),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GraphNode":
        pos = data.get("pos")
        x = data.get("x", pos[0] if isinstance(pos, (list, tuple)) and len(pos) >= 2 else 0.0)
        y = data.get("y", pos[1] if isinstance(pos, (list, tuple)) and len(pos) >= 2 else 0.0)
        return cls(
            id=str(data.get("id", "")),
            type=str(data.get("type", "")),
            title=str(data.get("title", "")),
            x=float(x),
            y=float(y),
            params=dict(data.get("params") or {}),
        )


@dataclass
class GraphEdge:
    """Typed directed connection between an output port and an input port."""

    id: str
    source: str
    source_port: str
    target: str
    target_port: str

    def __post_init__(self) -> None:
        self.source = str(self.source)
        self.source_port = str(self.source_port)
        self.target = str(self.target)
        self.target_port = str(self.target_port)
        if not self.id:
            self.id = f"{self.source}.{self.source_port}->{self.target}.{self.target_port}"
        else:
            self.id = str(self.id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "source_port": self.source_port,
            "target": self.target,
            "target_port": self.target_port,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GraphEdge":
        src = str(data.get("source", data.get("from", "")))
        src_p = str(data.get("source_port", data.get("from_port", "")))
        dst = str(data.get("target", data.get("to", "")))
        dst_p = str(data.get("target_port", data.get("to_port", "")))
        eid = str(data.get("id", "")) or f"{src}.{src_p}->{dst}.{dst_p}"
        return cls(
            id=eid,
            source=src,
            source_port=src_p,
            target=dst,
            target_port=dst_p,
        )


@dataclass
class GraphSpec:
    """Top-level serializable Graph IR shared by Studio GUI and headless Agents."""

    schema_version: int = 1
    name: str = "untitled_pipeline"
    description: str = ""
    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def node_map(self) -> dict[str, GraphNode]:
        return {n.id: n for n in self.nodes}

    def incoming_edges(self, node_id: str, port: str | None = None) -> list[GraphEdge]:
        return [
            e
            for e in self.edges
            if e.target == node_id and (port is None or e.target_port == port)
        ]

    def outgoing_edges(self, node_id: str, port: str | None = None) -> list[GraphEdge]:
        return [
            e
            for e in self.edges
            if e.source == node_id and (port is None or e.source_port == port)
        ]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": int(self.schema_version),
            "name": self.name,
            "description": self.description,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }
        if self.metadata:
            out["metadata"] = copy.deepcopy(self.metadata)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GraphSpec":
        nodes = [
            n if isinstance(n, GraphNode) else GraphNode.from_dict(n)
            for n in (data.get("nodes") or [])
        ]
        edges = [
            e if isinstance(e, GraphEdge) else GraphEdge.from_dict(e)
            for e in (data.get("edges") or [])
        ]
        return cls(
            schema_version=int(data.get("schema_version", 1)),
            name=str(data.get("name", "untitled_pipeline")),
            description=str(data.get("description", "")),
            nodes=nodes,
            edges=edges,
            metadata=copy.deepcopy(data.get("metadata") or {}),
        )


def load_graph(path: str | Path) -> GraphSpec:
    """Load a ``GraphSpec`` from a ``.graph.json`` / ``.json`` file."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return GraphSpec.from_dict(raw)


def save_graph(graph: GraphSpec | dict[str, Any], path: str | Path) -> Path:
    """Save a ``GraphSpec`` (or graph dict) as formatted JSON."""
    g = graph if isinstance(graph, GraphSpec) else GraphSpec.from_dict(graph)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(g.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out
