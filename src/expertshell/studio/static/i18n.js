/**
 * Expert Studio · Bilingual i18n Module (Simplified Chinese / English)
 * Persists user preference in localStorage, syncs across tabs, and provides
 * zero-reload instant translation for UI chrome, node catalog, ports,
 * parameter schemas, select options, training monitor, and live probe.
 */

const STORAGE_KEY = "studio-lang";
const listeners = new Set();

function readStoredLang() {
  try {
    const v = localStorage.getItem(STORAGE_KEY);
    if (v === "en" || v === "zh") return v;
  } catch {}
  return "zh";
}

let currentLang = readStoredLang();

export function getLang() {
  return currentLang;
}

export function setLang(lang, { persist = true } = {}) {
  const next = lang === "en" ? "en" : "zh";
  if (next === currentLang && !persist) return;
  currentLang = next;
  if (persist) {
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch {}
  }
  document.documentElement.lang = next === "en" ? "en" : "zh-CN";
  document.title = t("doc.title");
  applyStaticI18n();
  for (const cb of listeners) {
    try {
      cb(next);
    } catch {}
  }
}

export function toggleLang() {
  setLang(currentLang === "zh" ? "en" : "zh");
}

export function onLangChange(cb) {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

window.addEventListener("storage", (e) => {
  if (e.key === STORAGE_KEY) {
    setLang(e.newValue === "en" ? "en" : "zh", { persist: false });
  }
});

const DICT = {
  zh: {
    "doc.title": "决策图工作台 · Expert Studio",
    "brand.title": "决策图工作台",
    "tpl.placeholder": "切换模板与蓝图…",
    "tpl.group.graphs": "预置计算图",
    "tpl.group.blueprints": "蓝图规格",
    "graph.untitled": "未命名计算图",
    "telemetry.checking": "校验中…",
    "telemetry.valid": "校验通过",
    "telemetry.valid_warn": "通过 ({n} 警告)",
    "telemetry.errors": "错误 ({n})",
    "telemetry.error_exc": "校验异常",
    "telemetry.in": "输入",
    "telemetry.params": "参数",
    "telemetry.temporal": "时序",
    "sync.ready": "实时同步就绪",
    "sync.synced": "已热同步",
    "sync.reconnecting": "等待重连…",
    "btn.undo": "撤销",
    "btn.redo": "重做",
    "btn.contract": "契约",
    "btn.save": "保存",
    "btn.train_export": "训练导出 ONNX",
    "btn.import_file": "导入文件 → 图",
    "btn.fit": "适配",
    "btn.layout": "整理",
    "btn.snap": "吸附",
    "btn.add": "添加",
    "btn.close": "关闭",
    "btn.cancel": "取消",
    "btn.format": "格式化",
    "btn.copy_json": "复制 JSON",
    "btn.apply_graph": "应用 graph.json 到画布",
    "btn.start_train": "开始训练并导出",
    "btn.config_train": "配置并训练",
    "btn.export_blueprint": "导出蓝图",
    "btn.probe_step": "单步推理",
    "btn.probe_run": "连续运行 (5Hz)",
    "btn.probe_stop": "暂停运行",
    "btn.probe_reset": "重置状态",
    "btn.mask_all": "全部允许",
    "btn.duplicate": "复制节点",
    "btn.delete": "删除节点",
    "btn.disconnect": "断开连接",
    "btn.import_confirm": "导入并载入画布",
    "btn.choose_file": "选择本地文件…",
    "btn.change_file": "重新选择",
    "palette.title": "节点库",
    "palette.search": "搜索节点…",
    "palette.tip": "点击或拖拽节点到画布 · 支持拖入 .json 文件",
    "palette.empty": "没有匹配「{q}」的节点。",
    "canvas.empty_title": "画布暂无节点",
    "canvas.empty_desc": "从左侧节点库拖拽节点、拖入本地 JSON 文件，或在顶部选择预置模板快速开始。",
    "canvas.wiring_hint": "拖拽至高亮兼容端口以建立连接 · 按 Esc 取消",
    "canvas.ctx_search": "快速添加节点…",
    "canvas.ctx_layout": "自动整理布局",
    "canvas.ctx_fit": "适配画布视图 (F)",
    "canvas.ctx_delete": "删除当前选中项",
    "canvas.minimap_stats": "{n} 节点 · {e} 连线",
    "drawer.palette": "节点库",
    "drawer.inspector": "检查器",
    "tab.props": "属性配置",
    "tab.runtime": "训练与探针",
    "train.title": "训练监控 · ONNX 导出",
    "train.idle": "空闲",
    "train.done_onnx": "已完成 ONNX",
    "train.failed": "失败",
    "train.not_started": "尚未运行训练",
    "train.loss_train": "训练损失",
    "train.loss_val": "验证损失",
    "train.wait_curve": "等待训练曲线数据…",
    "train.p50": "推理 p50",
    "train.hz": "峰值频率",
    "train.metric": "验证指标",
    "train.artifact_dir": "产物目录",
    "train.epoch_fmt": "第 {ep} / {total} 轮 · {stage}",
    "probe.title": "实时推理探针",
    "probe.temp": "采样温度",
    "probe.stimulus": "观测激励",
    "probe.stim_random": "随机向量",
    "probe.stim_zeros": "全零",
    "probe.stim_custom": "自定义",
    "probe.custom_ph": '例如: [0.1, -0.4, 0.8, ...] 或 {"obs": [...]}',
    "probe.mask_title": "合法动作掩码",
    "probe.empty": "点击「单步推理」或「连续运行」测试决策模型输出与画布信号流。",
    "probe.mode_trained": "ONNX",
    "probe.mode_skeleton": "骨架",
    "probe.chosen": "选定: {val}",
    "probe.prob": "概率",
    "probe.active": "触发",
    "probe.silent": "静默",
    "probe.dim_badge": "{n} 维",
    "probe.folded": "… 其余 {n} 维输出已折叠",
    "probe.default_head": "决策输出",
    "insp.node_title": "节点标题",
    "insp.solved_fmt": "实解: <strong>{arch}</strong> · 宽度 <strong>{hidden}</strong> · 精确 <strong>{exact}</strong>",
    "insp.v3_node_fmt": "节点估算: <strong>{params}</strong>",
    "insp.v3_moe_fmt": "总参 <strong>{total}</strong> · 激活 <strong>{active}</strong>",
    "insp.agent_hatch": "Agent 逃生舱",
    "insp.comma_sep": "逗号分隔",
    "insp.group_core": "基础参数",
    "insp.group_looped": "Looped 循环推理",
    "insp.group_moe": "Sparse MoE 稀疏专家",
    "insp.group_off_loop": "关闭 (1R)",
    "insp.group_off_moe": "稠密 (0)",
    "insp.explicit_width": "按层宽 (0)",
    "insp.active_params": "激活",
    "tooltip.port_in": "输入端口",
    "tooltip.port_out": "输出端口",
    "toast.copied_artifact": "已复制产物目录路径",
    "insp.edge_title": "连接边属性",
    "insp.edge_badge": "连线",
    "insp.edge_src": "源端输出",
    "insp.edge_dst": "目标输入",
    "insp.edge_shape": "推导张量形状",
    "insp.overview_title": "计算图总览",
    "insp.node_count": "{n} 节点",
    "insp.graph_name": "图名称",
    "insp.graph_desc": "描述说明",
    "insp.graph_desc_ph": "描述该决策模型的传感器、时序与策略目标…",
    "insp.compiled_summary": "编译模型摘要",
    "insp.in_dim": "输入维度",
    "insp.exact_params": "精确参数量",
    "insp.temporal_mode": "时序模式",
    "insp.heads_label": "输出头",
    "insp.diag_title": "图校验与诊断",
    "insp.diag_ok": "拓扑结构、张量维度与契约校验全部通过，可直接训练或实时探针推理。",
    "dialog.contract_title": "JSON 契约与编译产物",
    "dialog.tab_graph": "计算图 (graph.json)",
    "dialog.tab_spec": "模型规格 (spec.json)",
    "dialog.tab_dc": "数据契约",
    "dialog.hint_graph": "可直接编辑 graph.json 并应用到画布（双向同步）",
    "dialog.hint_spec": "由当前图实时编译生成的 ModelSpec (spec.json)",
    "dialog.hint_dc": "由当前图实时编译生成的数据契约 (data_contract.json)",
    "dialog.spec_unavail": "// 当前图尚未通过校验，暂无法编译 spec.json",
    "dialog.dc_unavail": "// 暂无数据契约",
    "dialog.train_title": "训练决策模型并导出 ONNX",
    "dialog.train_syn_title": "使用合成基准数据集快速验证",
    "dialog.train_syn_desc": "无需外部数据文件，自动按当前图契约生成样本并验证 ONNX 导出延迟",
    "dialog.train_samples": "合成样本数",
    "dialog.train_epochs": "训练轮数",
    "dialog.train_data_path": "数据集路径 (.jsonl / .npz)",
    "dialog.train_out_dir": "导出目录（留空则使用默认工作区目录）",
    "dialog.import_title": "从本地文件导入计算图或模型规格",
    "dialog.import_desc": "选择本地的 <code>.graph.json</code> 计算图或 <code>spec.json</code>（v1/v2 模型规格），系统会自动识别格式并载入画布。",
    "dialog.import_drop_title": "点击选择文件，或拖拽 JSON 文件到此处",
    "dialog.import_drop_sub": "支持 .graph.json 计算图 与 spec.json 模型规格文件",
    "dialog.import_paste_summary": "高级：手动粘贴 JSON 内容（可选）",
    "dialog.import_kind_graph": "计算图 (graph.json)",
    "dialog.import_kind_spec": "模型规格 (spec.json)",
    "dialog.import_no_file": "请先选择一个 .json 文件，或在下方粘贴有效的 JSON 内容。",
    "toast.saved": "已保存计算图到工作区",
    "toast.save_err": "保存失败：{msg}",
    "toast.loaded_tpl": "已载入模板：{name}",
    "toast.loaded_bp": "已载入蓝图：{name}",
    "toast.load_err": "载入模板失败：{msg}",
    "toast.agent_synced": "Agent 已更新底层图结构，画布已热同步",
    "toast.train_started": "训练任务已启动 ({id})",
    "toast.train_done": "训练完成，ONNX 产物已导出并就绪！",
    "toast.train_err": "训练失败：{msg}",
    "toast.bp_exported": "蓝图与骨架 ONNX 已导出：{path}",
    "toast.bp_err": "导出蓝图失败：{msg}",
    "toast.probe_err": "实时探针推理失败：{msg}",
    "toast.probe_reset": "已重置时序隐藏状态并执行初始推理",
    "toast.copied": "已复制到剪贴板",
    "toast.copy_err": "复制失败，请手动复制",
    "toast.applied_json": "已将编辑后的 graph.json 应用到画布",
    "toast.imported_graph": "已从文件载入计算图：{name}",
    "toast.imported_spec": "已从模型规格生成可视化节点图：{name}",
    "toast.layout_done": "已按拓扑层次自动整理节点布局",
    "toast.port_mismatch": "端口类型不兼容：{a} → {b}",
    "toast.min_legal": "至少需要保留 1 个合法动作",
    "toast.lang_switched": "已切换为简体中文界面",
    "theme.system": "跟随系统",
    "theme.light": "浅色模式",
    "theme.dark": "深色模式",
    "badge.dim": "{n}维",
    "badge.input": "输入",
    "badge.override": "底层覆写",
    "badge.runtime": "执行器",
    "badge.legal_mask": "合法掩码",
    "chip.vis": "视觉 {n}维",
    "chip.grid": "网格 {n}维",
    "chip.budget": "预算 {n}",
    "chip.width": "宽度 [{w}]",
    "chip.hidden": "隐层 {n}维",
    "chip.frames": "堆叠 ×{n}帧",
    "chip.horizon": "步长 {n}",
    "chip.epochs": "{n} 轮",
    "chip.lr": "学习率 {n}",
    "chip.bs": "批大小 {n}",
    "chip.samples": "{n} 样本",
    "chip.head": "主头 {n}",
    "chip.json_override": "JSON 覆写",
  },
  en: {
    "doc.title": "Expert Studio · Decision Graph Workbench",
    "brand.title": "Expert Studio",
    "tpl.placeholder": "Templates & Blueprints…",
    "tpl.group.graphs": "Preset Graphs",
    "tpl.group.blueprints": "Model Blueprints",
    "graph.untitled": "Untitled Graph",
    "telemetry.checking": "Validating…",
    "telemetry.valid": "Valid",
    "telemetry.valid_warn": "Valid ({n} warn)",
    "telemetry.errors": "{n} Errors",
    "telemetry.error_exc": "Check Error",
    "telemetry.in": "In",
    "telemetry.params": "Params",
    "telemetry.temporal": "Temporal",
    "sync.ready": "Live Sync",
    "sync.synced": "Hot-Synced",
    "sync.reconnecting": "Reconnecting…",
    "btn.undo": "Undo",
    "btn.redo": "Redo",
    "btn.contract": "Contract",
    "btn.save": "Save",
    "btn.train_export": "Train & Export ONNX",
    "btn.import_file": "Import File → Graph",
    "btn.fit": "Fit",
    "btn.layout": "Layout",
    "btn.snap": "Snap",
    "btn.add": "Add",
    "btn.close": "Close",
    "btn.cancel": "Cancel",
    "btn.format": "Format",
    "btn.copy_json": "Copy JSON",
    "btn.apply_graph": "Apply graph.json to Canvas",
    "btn.start_train": "Start Training & Export",
    "btn.config_train": "Configure & Train",
    "btn.export_blueprint": "Export Blueprint",
    "btn.probe_step": "Step",
    "btn.probe_run": "Auto-Run (5Hz)",
    "btn.probe_stop": "Pause",
    "btn.probe_reset": "Reset State",
    "btn.mask_all": "Allow All",
    "btn.duplicate": "Duplicate",
    "btn.delete": "Delete Node",
    "btn.disconnect": "Disconnect Edge",
    "btn.import_confirm": "Import to Canvas",
    "btn.choose_file": "Choose Local File…",
    "btn.change_file": "Change File",
    "palette.title": "Node Palette",
    "palette.search": "Search nodes…",
    "palette.tip": "Click or drag nodes · Drop .json files onto canvas",
    "palette.empty": 'No nodes matching "{q}".',
    "canvas.empty_title": "Canvas is Empty",
    "canvas.empty_desc": "Drag nodes from the palette, drop a local JSON file, or pick a template from the top bar.",
    "canvas.wiring_hint": "Drop onto a highlighted compatible port · Press Esc to cancel",
    "canvas.ctx_search": "Quick add node…",
    "canvas.ctx_layout": "Auto-Layout Graph",
    "canvas.ctx_fit": "Fit View (F)",
    "canvas.ctx_delete": "Delete Selection",
    "canvas.minimap_stats": "{n} nodes · {e} edges",
    "drawer.palette": "Nodes",
    "drawer.inspector": "Inspector",
    "tab.props": "Properties",
    "tab.runtime": "Train & Probe",
    "train.title": "Training Monitor · ONNX",
    "train.idle": "Idle",
    "train.done_onnx": "ONNX Ready",
    "train.failed": "Failed",
    "train.not_started": "No training run yet",
    "train.loss_train": "Train Loss",
    "train.loss_val": "Val Loss",
    "train.wait_curve": "Waiting for loss curve…",
    "train.p50": "Latency p50",
    "train.hz": "Peak Rate",
    "train.metric": "Val Metric",
    "train.artifact_dir": "Artifact Dir",
    "train.epoch_fmt": "Epoch {ep} / {total} · {stage}",
    "probe.title": "Live Inference Probe",
    "probe.temp": "Temperature",
    "probe.stimulus": "Input Stimulus",
    "probe.stim_random": "Random",
    "probe.stim_zeros": "Zeros",
    "probe.stim_custom": "Custom",
    "probe.custom_ph": 'e.g. [0.1, -0.4, 0.8, ...] or {"obs": [...]}',
    "probe.mask_title": "Legal Action Mask",
    "probe.empty": 'Click "Step" or "Auto-Run" to inspect live head outputs and signal flow.',
    "probe.mode_trained": "ONNX",
    "probe.mode_skeleton": "Skeleton",
    "probe.chosen": "Chosen: {val}",
    "probe.prob": "Prob",
    "probe.active": "ACTIVE",
    "probe.silent": "SILENT",
    "probe.dim_badge": "{n}D",
    "probe.folded": "… {n} more dims hidden",
    "probe.default_head": "Decision Output",
    "insp.node_title": "Node Title",
    "insp.solved_fmt": "Solved: <strong>{arch}</strong> · Width <strong>{hidden}</strong> · Exact <strong>{exact}</strong>",
    "insp.v3_node_fmt": "Est. Node Params: <strong>{params}</strong>",
    "insp.v3_moe_fmt": "Total <strong>{total}</strong> · Active <strong>{active}</strong>",
    "insp.agent_hatch": "Agent Escape Hatch",
    "insp.comma_sep": "comma-separated",
    "insp.group_core": "Core Parameters",
    "insp.group_looped": "Looped Reasoning",
    "insp.group_moe": "Sparse MoE Experts",
    "insp.group_off_loop": "Off (1R)",
    "insp.group_off_moe": "Dense (0)",
    "insp.explicit_width": "Explicit (0)",
    "insp.active_params": "act",
    "tooltip.port_in": "Input Port",
    "tooltip.port_out": "Output Port",
    "toast.copied_artifact": "Copied artifact directory path",
    "insp.edge_title": "Edge Connection",
    "insp.edge_badge": "Edge",
    "insp.edge_src": "Source Output",
    "insp.edge_dst": "Target Input",
    "insp.edge_shape": "Inferred Tensor Shape",
    "insp.overview_title": "Graph Overview",
    "insp.node_count": "{n} nodes",
    "insp.graph_name": "Graph Name",
    "insp.graph_desc": "Description",
    "insp.graph_desc_ph": "Describe sensors, temporal context, and decision heads…",
    "insp.compiled_summary": "Compiled Model Summary",
    "insp.in_dim": "Input Dim",
    "insp.exact_params": "Exact Params",
    "insp.temporal_mode": "Temporal",
    "insp.heads_label": "Heads",
    "insp.diag_title": "Validation & Diagnostics",
    "insp.diag_ok": "Topology, tensor shapes, and contract checks passed. Ready to train or probe.",
    "dialog.contract_title": "JSON Contracts & Compiled Spec",
    "dialog.tab_graph": "graph.json (Editable)",
    "dialog.tab_spec": "spec.json (Compiled)",
    "dialog.tab_dc": "data_contract.json",
    "dialog.hint_graph": "Edit graph.json directly and apply back to canvas (two-way sync)",
    "dialog.hint_spec": "Live-compiled ModelSpec (spec.json) from current graph",
    "dialog.hint_dc": "Live-compiled dataset schema (data_contract.json)",
    "dialog.spec_unavail": "// Graph has validation errors; spec.json unavailable",
    "dialog.dc_unavail": "// No data contract available",
    "dialog.train_title": "Train Decision Model & Export ONNX",
    "dialog.train_syn_title": "Use Synthetic Benchmark Dataset",
    "dialog.train_syn_desc": "Auto-generate contract-compliant data to test convergence & ONNX latency instantly",
    "dialog.train_samples": "Synthetic Samples",
    "dialog.train_epochs": "Epochs",
    "dialog.train_data_path": "Dataset Path (.jsonl / .npz)",
    "dialog.train_out_dir": "Output Dir (leave blank for default workspace dir)",
    "dialog.import_title": "Import Graph or Model Spec from File",
    "dialog.import_desc": "Select a local <code>.graph.json</code> workflow or <code>spec.json</code> (v1/v2 ModelSpec). Format is auto-detected.",
    "dialog.import_drop_title": "Click to browse or drop a JSON file here",
    "dialog.import_drop_sub": "Supports .graph.json workflows and spec.json blueprints",
    "dialog.import_paste_summary": "Advanced: Paste raw JSON manually (optional)",
    "dialog.import_kind_graph": "Workflow Graph (.graph.json)",
    "dialog.import_kind_spec": "Model Spec (spec.json)",
    "dialog.import_no_file": "Please choose a local .json file first, or paste valid JSON below.",
    "toast.saved": "Saved graph.json to workspace",
    "toast.save_err": "Save failed: {msg}",
    "toast.loaded_tpl": "Loaded template: {name}",
    "toast.loaded_bp": "Loaded blueprint: {name}",
    "toast.load_err": "Failed to load template: {msg}",
    "toast.agent_synced": "Agent updated graph.json on disk — canvas hot-synced",
    "toast.train_started": "Training job started ({id})",
    "toast.train_done": "Training complete — verified ONNX artifact is ready!",
    "toast.train_err": "Training failed: {msg}",
    "toast.bp_exported": "Exported blueprint & skeleton ONNX: {path}",
    "toast.bp_err": "Blueprint export failed: {msg}",
    "toast.probe_err": "Live probe failed: {msg}",
    "toast.probe_reset": "Temporal state reset and initial step executed",
    "toast.copied": "Copied to clipboard",
    "toast.copy_err": "Copy failed; please copy manually",
    "toast.applied_json": "Applied edited graph.json to canvas",
    "toast.imported_graph": "Imported graph from file: {name}",
    "toast.imported_spec": "Converted model spec to visual graph: {name}",
    "toast.layout_done": "Applied topological auto-layout",
    "toast.port_mismatch": "Incompatible port types: {a} → {b}",
    "toast.min_legal": "At least 1 legal action must remain enabled",
    "toast.lang_switched": "Switched UI language to English",
    "theme.system": "Follow System",
    "theme.light": "Light Mode",
    "theme.dark": "Dark Mode",
    "badge.dim": "{n}D",
    "badge.input": "Input",
    "badge.override": "Override",
    "badge.runtime": "Runtime",
    "badge.legal_mask": "Legal Mask",
    "chip.vis": "vis {n}D",
    "chip.grid": "grid {n}D",
    "chip.budget": "budget {n}",
    "chip.width": "width [{w}]",
    "chip.hidden": "h={n}",
    "chip.frames": "×{n} frames",
    "chip.horizon": "H={n}",
    "chip.epochs": "{n} ep",
    "chip.lr": "lr {n}",
    "chip.bs": "bs {n}",
    "chip.samples": "{n} samples",
    "chip.head": "head:{n}",
    "chip.json_override": "JSON Override",
  },
};

const CATEGORIES_I18N = {
  sensor: { zh: "感知与输入", en: "Perception & Inputs" },
  feature: { zh: "特征与时序", en: "Feature & Temporal" },
  model: { zh: "决策骨干", en: "Decision Backbone" },
  head: { zh: "输出头", en: "Output Heads" },
  runtime: { zh: "训练与执行", en: "Train & Execution" },
};

const NODES_I18N = {
  visual_model: {
    zh: { title: "视觉感知模型", description: "接入视觉编码器，输出全局视觉向量、空间特征网格、显著性与目标区域框。" },
    en: { title: "Visual Model", description: "Connects a visual perception encoder emitting embeddings, spatial grid, salience, and ROI boxes." },
  },
  text_encoder: {
    zh: { title: "文本语义编码器", description: "冻结的语义文本向量输入块（例如 E5-small 384维向量）。" },
    en: { title: "Text Encoder", description: "Frozen semantic text embedding block (e.g. E5-small 384D)." },
  },
  state_block: {
    zh: { title: "数值状态块", description: "命名结构化数值向量（如棋盘局势、自身状态、上下文标量等）。" },
    en: { title: "State Block", description: "Named structured numeric vector (board state, ego telemetry, context scalars)." },
  },
  block_packer: {
    zh: { title: "特征块拼装器", description: "将多个感知与数值状态块按顺序拼接为单帧特征向量。" },
    en: { title: "Block Packer", description: "Concatenates named perception and state blocks into a per-frame feature vector." },
  },
  preprocess: {
    zh: { title: "特征预处理", description: "在训练集上拟合归一化、截断与置零掩码规则，并烘焙进 ONNX 计算图。" },
    en: { title: "Preprocess", description: "Fits normalization, clipping, and zero-mask rules on train split and bakes them into ONNX." },
  },
  temporal: {
    zh: { title: "时序上下文", description: "配置无状态单帧、滑动多帧堆叠或有状态 GRU 时序记忆。" },
    en: { title: "Temporal Context", description: "Configures stateless single-frame, sliding frame stack, or stateful GRU memory." },
  },
  backbone: {
    zh: { title: "决策骨干 / 维度专家", description: "通用正交神经计算块：可作单主干、维度叶专家或深层主干，支持参数直接开启 Looped 循环与稀疏 MoE 领域路由。" },
    en: { title: "Decision Backbone / Expert", description: "Unified neural trunk or leaf expert with optional Looped latent reasoning (loop_steps>1) and Sparse MoE routing (moe_experts>=2)." },
  },
  bidir_cnn: {
    zh: { title: "双向多尺度 CNN 专家", description: "正向(局部→大局)+反向(大局→局部)双向注意力卷积视觉专家，支持 2D 空间网格与双标尺 K 线像素图。" },
    en: { title: "Bidirectional Multi-Scale CNN", description: "Bottom-up + top-down bidirectional attention CNN expert for 2D spatial grids and chart rasters." },
  },
  attention_converge: {
    zh: { title: "跨专家注意力收敛层", description: "汇聚多个维度专家 Token，经多头自注意力与动态权重门控逐步收敛降维，支持可选 Looped 循环收敛。" },
    en: { title: "Attention Convergence Stage", description: "Fuses multi-expert tokens via gated multi-head attention with optional Looped latent steps." },
  },
  raw_spec_override: {
    zh: { title: "底层规格覆写", description: "Agent 逃生舱：直接加载本地 spec.json 或内联 JSON 覆写规则，绕过常规界面控件。" },
    en: { title: "Raw Spec Override", description: "Agent escape hatch: load a local spec.json or inline JSON overrides bypassing GUI widgets." },
  },
  head_binary: {
    zh: { title: "二分类门控头", description: "单路 Sigmoid 二分类开关输出头，支持按约束自动校准工作阈值。" },
    en: { title: "Binary Gate Head", description: "Single sigmoid binary gate head with constraint-calibrated operating threshold." },
  },
  head_multi_binary: {
    zh: { title: "多标签开关头", description: "多路独立 Sigmoid 布尔标记输出头（适合组合按键或并行触发）。" },
    en: { title: "Multi-Binary Head", description: "Independent multi-label sigmoid flags head for combo actions or parallel gates." },
  },
  head_categorical: {
    zh: { title: "离散策略分类头", description: "离散动作或类别 Softmax 策略头，支持交叉熵与软策略 KL 蒸馏。" },
    en: { title: "Categorical Policy Head", description: "Discrete action/class softmax policy head supporting CE and KL distillation." },
  },
  head_continuous: {
    zh: { title: "有界连续控制头", description: "将连续控制量平滑映射至指定区间 [下界, 上界]（如摇杆、转向或姿态参数）。" },
    en: { title: "Continuous Control Head", description: "Maps continuous outputs smoothly into [low, high] bounds (e.g. steering or rig params)." },
  },
  head_regression: {
    zh: { title: "回归与价值评估头", description: "无界标量或向量回归输出头（常用于局势打分与状态价值评估）。" },
    en: { title: "Regression / Value Head", description: "Unbounded scalar or vector regression head (e.g. critic state value)." },
  },
  head_trajectory: {
    zh: { title: "多步轨迹预测头", description: "输出未来多帧连续动作块 [时间步, 通道数]（适用于 30Hz Live2D 躯干控制）。" },
    en: { title: "Trajectory Horizon Head", description: "Multi-step bounded action-chunk trajectory head [horizon, dim] (e.g. 30Hz Live2D)." },
  },
  dataset_source: {
    zh: { title: "数据源节点", description: "加载标准 .npz/.jsonl 数据集，或自动生成符合当前契约的合成验证数据。" },
    en: { title: "Dataset Source", description: "Loads a standard .npz/.jsonl dataset or generates synthetic benchmark samples." },
  },
  trainer: {
    zh: { title: "训练与 ONNX 导出器", description: "按编译规格执行训练并导出经过数值对齐校验的 ONNX 与权重产物。" },
    en: { title: "Trainer & ONNX Exporter", description: "Trains the compiled ModelSpec and exports a parity-verified ONNX + PyTorch artifact." },
  },
  action_selector: {
    zh: { title: "动作决策与持仓门控", description: "从输出头实时筛选最终动作，支持合法动作掩码、Evidential 拒识与第 6 维持仓状态门控。" },
    en: { title: "Action & Position Selector", description: "Selects real-time actions with legal masking, Evidential abstention, and optional ego-position gating." },
  },
  action_sink: {
    zh: { title: "动作执行出口", description: "将决策结果下发至业务目标（游戏按键、Live2D 驱动、大模型门控或回调）。" },
    en: { title: "Action Sink", description: "Runtime target for chosen actions (game keys, Live2D rig, LLM gate, or callback)." },
  },
};

const PARAMS_I18N = {
  visual_emb_dim: { zh: "视觉向量维度", en: "Visual Emb Dim" },
  spatial_grid_dim: { zh: "空间网格维度", en: "Spatial Grid Dim" },
  include_salience: { zh: "包含显著性标量 (1维)", en: "Include Salience (1D)" },
  include_roi_box: { zh: "包含目标框坐标 (4维)", en: "Include ROI Box (4D)" },
  model_path: { zh: "视觉模型路径 (ONNX/目录)", en: "Vision Model Path" },
  dim: { zh: "特征 / 输出维度", en: "Dimension" },
  block_name: { zh: "特征块名称", en: "Block Name" },
  encoder_name: { zh: "编码器名称", en: "Encoder Name" },
  description: { zh: "含义说明", en: "Description" },
  order_override: { zh: "拼接顺序覆盖（逗号分隔）", en: "Block Order Override" },
  kind: { zh: "归一化方式", en: "Normalization Kind" },
  clip: { zh: "绝对值截断上限", en: "Clip Abs Bound" },
  mask_indices: { zh: "置零屏蔽维索引（逗号分隔）", en: "Zero-Mask Indices" },
  mode: { zh: "时序模式", en: "Temporal Mode" },
  stack_frames: { zh: "堆叠帧数", en: "Stack Frames" },
  gru_hidden_dim: { zh: "GRU 隐藏维度", en: "GRU Hidden Dim" },
  gru_layers: { zh: "GRU 层数", en: "GRU Layers" },
  tcn_channels: { zh: "TCN 通道数", en: "TCN Channels" },
  tcn_layers: { zh: "TCN 膨胀层数", en: "TCN Dilated Layers" },
  tcn_kernel_size: { zh: "TCN 卷积核宽", en: "TCN Kernel Size" },
  arch: { zh: "网络架构", en: "Architecture" },
  target_params: { zh: "目标参数预算 (0=按层宽)", en: "Target Params (0=Explicit)" },
  num_layers: { zh: "隐藏层数", en: "Num Layers" },
  hidden_dim: { zh: "显式层宽 (0=自动求解)", en: "Hidden Width (0=Auto)" },
  token_dim: { zh: "输出维度 (0=同层宽)", en: "Output / Token Dim" },
  ffn_mult: { zh: "FFN 宽度扩张倍率", en: "FFN Expansion Mult" },
  activation: { zh: "激活函数", en: "Activation" },
  norm: { zh: "层归一化", en: "Normalization" },
  dropout: { zh: "随机失活率", en: "Dropout" },
  l2: { zh: "L2 权重衰减", en: "L2 / Weight Decay" },
  aux_head: { zh: "叶专家辅助监督", en: "Leaf Auxiliary Head" },
  loop_steps: { zh: "Looped 循环步数 R (1=关闭)", en: "Looped Steps R (1=Off)" },
  adaptive_halting: { zh: "PonderNet 自适应停机", en: "PonderNet Adaptive Halting" },
  ponder_prior: { zh: "停机几何先验 λ_p", en: "Halting Prior λ_p" },
  ponder_kl_weight: { zh: "停机正则权重", en: "Halting KL Weight" },
  input_injection: { zh: "每步输入锚点注入 (防漂移)", en: "Input Anchor Injection" },
  moe_experts: { zh: "稀疏 MoE 专家数 E (0=稠密)", en: "MoE Experts E (0=Dense)" },
  moe_top_k: { zh: "MoE 激活专家数 Top-K", en: "MoE Active Top-K" },
  moe_routing_mode: { zh: "MoE 路由隔离模式", en: "MoE Routing Mode" },
  moe_num_domains: { zh: "MoE 领域桶数量", en: "MoE Domain Buckets" },
  moe_domain_block: { zh: "领域 One-Hot 特征块名", en: "Domain One-Hot Block" },
  moe_domain_slice_offset: { zh: "领域块内切片偏移", en: "Domain Slice Offset" },
  moe_domain_prior_bias: { zh: "混合引导先验偏置", en: "Hybrid Prior Bias" },
  moe_expert_ffn_mult: { zh: "MoE 单专家 FFN 倍率", en: "MoE Expert FFN Mult" },
  moe_aux_weight: { zh: "MoE 负载均衡权重", en: "MoE Load-Balance Weight" },
  expert_name: { zh: "视觉专家名称", en: "Expert Name" },
  in_channels: { zh: "输入通道数", en: "Input Channels" },
  grid_h: { zh: "网格高度 H", en: "Grid Height H" },
  grid_w: { zh: "网格宽度 W", en: "Grid Width W" },
  num_stages: { zh: "多尺度阶段层数", en: "Multi-Scale Stages" },
  base_channels: { zh: "基础卷积通道数", en: "Base Conv Channels" },
  bidirectional: { zh: "双向监测 (局部↔大局)", en: "Bidirectional Pyramid" },
  spatial_attention: { zh: "多点空间注意力调制", en: "Spatial Attention" },
  stage_name: { zh: "收敛节点名称", en: "Stage Name" },
  num_heads: { zh: "注意力头数", en: "Attention Heads" },
  out_dim: { zh: "收敛降维输出宽度", en: "Converged Out Dim" },
  routing_mode: { zh: "动态权重路由方式", en: "Dynamic Routing Mode" },
  modality_dropout: { zh: "专家块失活率 (防坍缩)", en: "Modality Dropout" },
  spec_path: { zh: "基础 spec.json 路径", en: "Base spec.json Path" },
  override_json: { zh: "内联 JSON 覆写内容", en: "Inline Override JSON" },
  head_name: { zh: "输出头名称", en: "Head Name" },
  loss_weight: { zh: "损失权重", en: "Loss Weight" },
  threshold: { zh: "判定阈值", en: "Threshold" },
  class_names: { zh: "类别名称（逗号分隔）", en: "Class Names" },
  loss: { zh: "损失函数", en: "Loss Function" },
  uncertainty_mode: { zh: "不确定性 / 拒识模式", en: "Uncertainty / Abstain Mode" },
  density_gate: { zh: "隐空间密度 OOD 门控", en: "Latent Density OOD Gate" },
  abstain_vacuity_max: { zh: "拒识 Vacuity 上限", en: "Abstain Vacuity Max" },
  range_lo: { zh: "区间下界", en: "Range Low" },
  range_hi: { zh: "区间上界", en: "Range High" },
  bound_mode: { zh: "边界映射方式", en: "Bound Mode" },
  distribution: { zh: "输出分布模式", en: "Output Distribution" },
  mdn_components: { zh: "MDN 混合分量数", en: "MDN Components" },
  mdn_sigma_min: { zh: "MDN 最小标准差下界", en: "MDN Min Sigma" },
  mdn_decode: { zh: "MDN 推理输出策略", en: "MDN Decode Strategy" },
  horizon: { zh: "预测步长", en: "Horizon Steps" },
  data_path: { zh: "数据文件路径 (.npz/.jsonl)", en: "Dataset Path (.npz/.jsonl)" },
  use_synthetic: { zh: "无数据时使用合成数据", en: "Use Synthetic Fallback" },
  synthetic_samples: { zh: "合成样本数量", en: "Synthetic Samples" },
  epochs: { zh: "训练轮数", en: "Epochs" },
  batch_size: { zh: "批大小", en: "Batch Size" },
  lr: { zh: "学习率", en: "Learning Rate" },
  optimizer: { zh: "优化器", en: "Optimizer" },
  scheduler: { zh: "学习率调度", en: "LR Scheduler" },
  patience: { zh: "早停耐心轮数", en: "Early-Stop Patience" },
  seed: { zh: "随机种子", en: "Random Seed" },
  out_dir: { zh: "产物输出目录", en: "Artifact Output Dir" },
  policy_head: { zh: "主策略 / 门控头名称", en: "Primary Policy/Gate Head" },
  temperature: { zh: "采样温度", en: "Sampling Temperature" },
  use_legal_mask: { zh: "启用合法动作掩码", en: "Apply Legal Action Mask" },
  market_rule: { zh: "交易 / 市场规则模板", en: "Market Rule Preset" },
  fee_bps: { zh: "单边交易摩擦 (bps)", en: "One-Way Fee (bps)" },
  min_rebalance_delta: { zh: "最小调仓死区", en: "Min Rebalance Delta" },
  abstain_to_flat: { zh: "OOD 拒识时自动归零空仓", en: "Abstain to Flat on OOD" },
  sink_kind: { zh: "执行通道类型", en: "Sink Kind" },
  target_label: { zh: "目标设备 / 服务名", en: "Target Label" },
};

const OPTIONS_I18N = {
  auto: { zh: "自动选型", en: "Auto" },
  linear: { zh: "线性模型 (Linear)", en: "Linear" },
  mlp: { zh: "多层感知机 (MLP)", en: "MLP" },
  resmlp: { zh: "残差网络 (ResMLP)", en: "ResMLP" },
  swiglu_res: { zh: "SwiGLU 残差网络", en: "SwiGLU-Res" },
  gelu: { zh: "GELU", en: "GELU" },
  relu: { zh: "ReLU", en: "ReLU" },
  silu: { zh: "SiLU", en: "SiLU" },
  tanh: { zh: "Tanh", en: "Tanh" },
  layernorm: { zh: "LayerNorm 归一化", en: "LayerNorm" },
  none: { zh: "无", en: "None" },
  zscore: { zh: "Z-Score 标准化", en: "Z-Score" },
  identity: { zh: "不做归一化", en: "Identity (None)" },
  block_scale: { zh: "分块缩放", en: "Block Scale" },
  frame_stack: { zh: "多帧滑动堆叠", en: "Frame Stack" },
  gru: { zh: "有状态 GRU 记忆", en: "Stateful GRU" },
  causal_tcn: { zh: "因果膨胀 TCN", en: "Causal TCN" },
  domain_routed: { zh: "领域隔离硬路由 (Domain)", en: "Domain Routed (Isolated)" },
  hybrid_guided: { zh: "混合先验引导路由 (Hybrid)", en: "Hybrid Guided" },
  soft_topk: { zh: "全局软 Top-K 路由", en: "Soft Top-K" },
  attention_gate: { zh: "注意力动态门控", en: "Attention Gate" },
  softmax_weighted: { zh: "Softmax 加权融合", en: "Softmax Weighted" },
  cls_token: { zh: "CLS 汇聚 Token", en: "CLS Token" },
  softmax: { zh: "标准 Softmax", en: "Standard Softmax" },
  evidential: { zh: "Evidential 不确定性拒识", en: "Evidential Uncertainty" },
  point: { zh: "点估计 (Point)", en: "Point Estimate" },
  mdn_gaussian: { zh: "高斯混合密度 (MDN)", en: "MDN Gaussian" },
  mdn_student_t: { zh: "重尾 Student-t MDN", en: "MDN Student-t" },
  mean: { zh: "期望均值 (Mean)", en: "Expected Mean" },
  mode: { zh: "最大众数 (Mode)", en: "Distribution Mode" },
  sample: { zh: "随机采样 (Sample)", en: "Stochastic Sample" },
  generic: { zh: "通用规则", en: "Generic" },
  generic_gate: { zh: "门控安全护栏", en: "Gated Guard" },
  strict_guard: { zh: "严格安全回退", en: "Strict Guard" },
  regression: { zh: "回归辅助监督", en: "Regression Aux" },
  binary: { zh: "二分类辅助监督", en: "Binary Aux" },
  ce: { zh: "交叉熵 (CE)", en: "Cross-Entropy (CE)" },
  kl_distill: { zh: "软策略蒸馏 (KL)", en: "KL Distillation" },
  huber: { zh: "Huber 损失", en: "Huber" },
  mse: { zh: "均方误差 (MSE)", en: "MSE" },
  smooth_l1: { zh: "平滑 L1 损失", en: "Smooth L1" },
  sigmoid: { zh: "Sigmoid 区间映射", en: "Sigmoid" },
  soft_clamp: { zh: "平滑软截断", en: "Soft Clamp" },
  adamw: { zh: "AdamW", en: "AdamW" },
  adam: { zh: "Adam", en: "Adam" },
  cosine: { zh: "余弦退火调度", en: "Cosine Annealing" },
  game_key: { zh: "游戏按键控制", en: "Game Keys" },
  live2d: { zh: "Live2D 动作驱动", en: "Live2D Rig" },
  llm_gate: { zh: "大模型唤起门控", en: "LLM Gate" },
  callback: { zh: "自定义回调", en: "Callback" },
};

const PORTS_I18N = {
  visual_emb: { zh: "视觉向量", en: "visual_emb" },
  spatial_grid: { zh: "空间网格", en: "spatial_grid" },
  salience: { zh: "显著性", en: "salience" },
  roi_box: { zh: "目标框", en: "roi_box" },
  text_emb: { zh: "文本向量", en: "text_emb" },
  block: { zh: "特征块", en: "block" },
  blocks: { zh: "输入块", en: "blocks" },
  features: { zh: "特征", en: "features" },
  film_cond: { zh: "条件调制", en: "film_cond" },
  trunk: { zh: "骨干表征", en: "trunk" },
  token: { zh: "专家 Token", en: "token" },
  tokens: { zh: "Token 列表", en: "tokens" },
  cond_token: { zh: "条件 Token", en: "cond_token" },
  image_grid: { zh: "2D 栅格", en: "image_grid" },
  ego_state: { zh: "自身持仓", en: "ego_state" },
  slow_macro: { zh: "慢速风控", en: "slow_macro" },
  head: { zh: "输出头", en: "head" },
  heads: { zh: "输出头", en: "heads" },
  dataset: { zh: "数据集", en: "dataset" },
  artifact: { zh: "模型产物", en: "artifact" },
  action: { zh: "选定动作", en: "action" },
};

const HEAD_KINDS_I18N = {
  binary: { zh: "二分类", en: "binary" },
  multi_binary: { zh: "多标签", en: "multi_binary" },
  categorical: { zh: "离散策略", en: "categorical" },
  continuous: { zh: "连续控制", en: "continuous" },
  regression: { zh: "回归估值", en: "regression" },
  trajectory: { zh: "多步轨迹", en: "trajectory" },
};

const TEMPORAL_SHORT_I18N = {
  none: { zh: "无", en: "none" },
  frame_stack: { zh: "多帧堆叠", en: "frame_stack" },
  gru: { zh: "GRU 记忆", en: "gru" },
  causal_tcn: { zh: "因果 TCN", en: "causal_tcn" },
};

const STAGES_I18N = {
  queued: { zh: "排队中", en: "Queued" },
  compiling: { zh: "编译图契约", en: "Compiling" },
  validating_data: { zh: "准备数据集", en: "Preparing Data" },
  training: { zh: "训练中", en: "Training" },
  exporting_onnx: { zh: "导出 ONNX", en: "Exporting ONNX" },
  benchmarking: { zh: "延迟基准测试", en: "Benchmarking" },
  done: { zh: "已完成", en: "Done" },
  failed: { zh: "失败", en: "Failed" },
};

export const PARAM_PRESETS_I18N = [
  { value: 0, zh: "0 按层宽", en: "0 Explicit" },
  { value: 8000, zh: "超轻 8K", en: "Nano 8K" },
  { value: 32000, zh: "微型 32K", en: "Tiny 32K" },
  { value: 120000, zh: "轻量 120K", en: "Small 120K" },
  { value: 500000, zh: "标准 500K", en: "Medium 500K" },
  { value: 2500000, zh: "大型 2.5M", en: "Large 2.5M" },
];

export function t(key, vars = null) {
  const table = DICT[currentLang] || DICT.zh;
  let str = table[key] ?? DICT.zh[key] ?? key;
  if (vars && typeof vars === "object") {
    for (const [k, v] of Object.entries(vars)) {
      str = str.replaceAll(`{${k}}`, String(v));
    }
  }
  return str;
}

export function localizeCategory(catId, fallback = "") {
  const key = String(catId || "").toLowerCase();
  return CATEGORIES_I18N[key]?.[currentLang] || fallback || catId;
}

export function localizeNodeDef(def) {
  if (!def) return { title: "", description: "" };
  const entry = NODES_I18N[def.type]?.[currentLang];
  if (entry) return entry;
  return { title: def.title || def.type, description: def.description || "" };
}

export function localizeParamLabel(paramName, fallback = "") {
  return PARAMS_I18N[paramName]?.[currentLang] || fallback || paramName;
}

export function localizeOption(optVal, fallback = "") {
  return OPTIONS_I18N[String(optVal)]?.[currentLang] || fallback || String(optVal);
}

export function localizePort(portName, fallback = "") {
  return PORTS_I18N[portName]?.[currentLang] || (currentLang === "zh" && fallback ? fallback : portName);
}

export function localizeHeadKind(kind) {
  return HEAD_KINDS_I18N[kind]?.[currentLang] || kind;
}

export function localizeTemporal(mode) {
  return TEMPORAL_SHORT_I18N[mode]?.[currentLang] || mode;
}

export function localizeStage(stage) {
  return STAGES_I18N[stage]?.[currentLang] || stage || (currentLang === "en" ? "Running" : "运行中");
}

export function applyStaticI18n(root = document) {
  for (const el of root.querySelectorAll("[data-i18n]")) {
    const key = el.getAttribute("data-i18n");
    if (key) el.textContent = t(key);
  }
  for (const el of root.querySelectorAll("[data-i18n-html]")) {
    const key = el.getAttribute("data-i18n-html");
    if (key) el.innerHTML = t(key);
  }
  for (const el of root.querySelectorAll("[data-i18n-placeholder]")) {
    const key = el.getAttribute("data-i18n-placeholder");
    if (key) el.setAttribute("placeholder", t(key));
  }
  for (const el of root.querySelectorAll("[data-i18n-title]")) {
    const key = el.getAttribute("data-i18n-title");
    if (key) el.setAttribute("title", t(key));
  }
}
