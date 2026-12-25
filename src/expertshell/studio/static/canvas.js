/**
 * Expert Studio · Interactive ComfyUI-Style Node Graph Canvas
 * Pure ES2022 module with infinite pan/zoom, cubic Bezier wires, magnetic
 * port snapping, animated data-flow signal pulses, topological auto-layout,
 * interactive minimap, and cursor-anchored native [popover] context menu.
 */

import {
  t,
  localizePort,
  localizeHeadKind,
  localizeTemporal,
  localizeOption,
  localizeNodeDef,
} from "./i18n.js";

export const CATEGORY_COLORS = {
  sensor: "var(--cat-sensor)",
  input: "var(--cat-sensor)",
  sensors: "var(--cat-sensor)",
  feature: "var(--cat-feature)",
  features: "var(--cat-feature)",
  preprocess: "var(--cat-feature)",
  temporal: "var(--cat-feature)",
  model: "var(--cat-model)",
  backbone: "var(--cat-model)",
  architecture: "var(--cat-model)",
  head: "var(--cat-head)",
  heads: "var(--cat-head)",
  output: "var(--cat-head)",
  runtime: "var(--cat-runtime)",
  training: "var(--cat-runtime)",
  train: "var(--cat-runtime)",
  export: "var(--cat-runtime)",
};

export const PORT_TYPE_COLORS = {
  block: "var(--cat-sensor)",
  tensor: "var(--cat-sensor)",
  vector: "var(--cat-sensor)",
  features: "var(--cat-feature)",
  feature: "var(--cat-feature)",
  trunk: "var(--cat-model)",
  token: "var(--cat-feature)",
  tokens: "var(--cat-feature)",
  latent: "var(--cat-model)",
  hidden: "var(--cat-model)",
  embedding: "var(--cat-model)",
  head: "var(--cat-head)",
  heads: "var(--cat-head)",
  decision: "var(--cat-head)",
  action: "var(--cat-runtime)",
  logits: "var(--cat-head)",
  config: "var(--cat-runtime)",
  dataset: "var(--cat-runtime)",
  train: "var(--cat-runtime)",
  runtime: "var(--cat-runtime)",
  spec: "var(--cat-runtime)",
  any: "var(--primary)",
};

export const PORT_LABELS_ZH = {
  visual_emb: "视觉向量",
  spatial_grid: "空间网格",
  salience: "显著性",
  roi_box: "目标框",
  text_emb: "文本向量",
  block: "特征块",
  blocks: "输入块",
  features: "特征",
  film_cond: "条件调制",
  trunk: "骨干表征",
  token: "专家 Token",
  tokens: "专家 Token 列表",
  cond_token: "宏观条件 Token",
  image_grid: "2D 栅格",
  ego_state: "自身持仓 (第6维)",
  slow_macro: "慢速风控",
  head: "输出头",
  heads: "输出头",
  dataset: "数据集",
  artifact: "模型产物",
  action: "选定动作",
};

const HEAD_KIND_ZH = {
  binary: "二分类",
  multi_binary: "多标签",
  categorical: "离散策略",
  continuous: "连续控制",
  regression: "回归估值",
  trajectory: "多步轨迹",
};

const TEMPORAL_ZH = {
  none: "无状态",
  frame_stack: "多帧堆叠",
  gru: "GRU 记忆",
  causal_tcn: "因果 TCN",
};

const SINK_ZH = {
  game_key: "游戏按键",
  live2d: "Live2D 驱动",
  llm_gate: "大模型门控",
  callback: "自定义回调",
};

export function formatParamsCount(n) {
  if (n == null || !Number.isFinite(Number(n))) return "—";
  const v = Number(n);
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
  if (v >= 1_000) return `${(v / 1_000).toFixed(1)}K`;
  return String(Math.round(v));
}

export function getNodePosition(node) {
  if (!node) return { x: 0, y: 0 };
  if (node.position && typeof node.position === "object") {
    return { x: Number(node.position.x ?? 0), y: Number(node.position.y ?? 0) };
  }
  if (node.pos && Array.isArray(node.pos)) {
    return { x: Number(node.pos[0] ?? 0), y: Number(node.pos[1] ?? 0) };
  }
  if (node.pos && typeof node.pos === "object") {
    return { x: Number(node.pos.x ?? 0), y: Number(node.pos.y ?? 0) };
  }
  return { x: Number(node.x ?? 0), y: Number(node.y ?? 0) };
}

export function setNodePosition(node, x, y) {
  const rx = Math.round(x);
  const ry = Math.round(y);
  if (node.position && typeof node.position === "object") {
    node.position.x = rx;
    node.position.y = ry;
  } else if (Array.isArray(node.pos)) {
    node.pos[0] = rx;
    node.pos[1] = ry;
  } else if (node.pos && typeof node.pos === "object") {
    node.pos.x = rx;
    node.pos.y = ry;
  } else {
    node.x = rx;
    node.y = ry;
  }
}

export function getEdgeEndpoints(edge) {
  return {
    id: edge.id ?? `${edge.source ?? edge.from_node}:${edge.source_port ?? edge.from_port}->${edge.target ?? edge.to_node}:${edge.target_port ?? edge.to_port}`,
    fromNode: edge.from_node ?? edge.source ?? edge.src ?? edge.from?.node ?? "",
    fromPort: edge.from_port ?? edge.source_port ?? edge.src_port ?? edge.sourceHandle ?? edge.from?.port ?? "out",
    toNode: edge.to_node ?? edge.target ?? edge.dst ?? edge.to?.node ?? "",
    toPort: edge.to_port ?? edge.target_port ?? edge.dst_port ?? edge.targetHandle ?? edge.to?.port ?? "in",
  };
}

export function detectEdgeStyle(graph) {
  const sample = (graph?.edges || [])[0];
  if (!sample) return "source_target";
  if ("from_node" in sample || "to_node" in sample) return "from_to";
  if ("src" in sample || "dst" in sample) return "src_dst";
  return "source_target";
}

export function buildEdgeObject(style, id, fromNode, fromPort, toNode, toPort) {
  if (style === "from_to") {
    return { id, from_node: fromNode, from_port: fromPort, to_node: toNode, to_port: toPort };
  }
  if (style === "src_dst") {
    return { id, src: fromNode, src_port: fromPort, dst: toNode, dst_port: toPort };
  }
  return { id, source: fromNode, source_port: fromPort, target: toNode, target_port: toPort };
}

function getCategoryIconSvg(category) {
  const key = String(category || "").toLowerCase();
  if (key.includes("sensor") || key.includes("input")) {
    return `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="2"/><path d="M16.24 7.76a6 6 0 0 1 0 8.49m-8.48-.01a6 6 0 0 1 0-8.49m11.31-2.82a10 10 0 0 1 0 14.14m-14.14 0a10 10 0 0 1 0-14.14"/></svg>`;
  }
  if (key.includes("feature") || key.includes("prep") || key.includes("temp")) {
    return `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>`;
  }
  if (key.includes("model") || key.includes("backbone") || key.includes("arch")) {
    return `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="3"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>`;
  }
  if (key.includes("head") || key.includes("output")) {
    return `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>`;
  }
  return `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09c-.66 0-1.25.4-1.51 1z"/></svg>`;
}

let _colorProbeEl = null;

function resolveColorVar(colorToken) {
  if (!colorToken) return "#1A73E8";
  if (typeof document === "undefined" || !document.body) return "#1A73E8";
  if (!_colorProbeEl) {
    _colorProbeEl = document.createElement("span");
    _colorProbeEl.style.cssText =
      "position:fixed;left:-9999px;top:-9999px;width:0;height:0;visibility:hidden;pointer-events:none;";
    document.body.appendChild(_colorProbeEl);
  }
  _colorProbeEl.style.color = "";
  _colorProbeEl.style.color = colorToken;
  const resolved = getComputedStyle(_colorProbeEl).color;
  return resolved || "#1A73E8";
}

let _measureCtx = null;

function measureTextPx(text, font) {
  const s = String(text ?? "");
  if (!s) return 0;
  if (typeof document !== "undefined") {
    if (!_measureCtx) {
      const c = document.createElement("canvas");
      _measureCtx = c.getContext?.("2d") || false;
    }
    if (_measureCtx) {
      _measureCtx.font = font;
      return _measureCtx.measureText(s).width;
    }
  }
  let px = 0;
  for (const ch of s) {
    px += ch.charCodeAt(0) > 0x2e80 ? 12.5 : 7.2;
  }
  return px;
}

const FONT_NODE_TITLE = '600 12.5px "Segoe UI", system-ui, sans-serif';
const FONT_NODE_BADGE = '600 10.5px Consolas, ui-monospace, monospace';
const FONT_PORT_LABEL = '11.5px "Segoe UI", system-ui, sans-serif';
const FONT_PORT_SHAPE = '10px Consolas, ui-monospace, monospace';

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export class StudioCanvas {
  constructor(elements, callbacks) {
    this.el = elements;
    this.cb = callbacks;

    this.panX = 80;
    this.panY = 70;
    this.zoom = 1.0;
    this.snapToGrid = true;
    this.gridStep = 16;

    this.graph = { name: "", nodes: [], edges: [] };
    this.catalogMap = new Map();
    this.categoryColorMap = new Map();
    this.validation = null;
    this.compiled = null;

    this.selectedNodeId = null;
    this.selectedEdgeId = null;
    this.nodeElements = new Map();
    this.lastNodeIds = new Set();

    // Interaction states
    this.spacePressed = false;
    this.isPanning = false;
    this.panStart = null;
    this.draggingNode = null;
    this.wiring = null; // { fromNode, fromPort, direction: 'out'|'in', portType, startX, startY, curX, curY }
    this.minimapBounds = null;
    this.minimapDragging = false;
    this.contextWorldPos = { x: 240, y: 180 };

    this._edgeRaf = null;
    this._nodeResizeObserver = null;
    this._bindEvents();
    this._applyTransform();
    if (typeof document !== "undefined" && document.fonts?.ready) {
      document.fonts.ready.then(() => this._scheduleEdgeRedraw()).catch(() => {});
    }
  }

  setCatalog(catalog) {
    this.catalogMap.clear();
    this.categoryColorMap.clear();
    for (const cat of catalog?.categories || []) {
      const fallback = CATEGORY_COLORS[String(cat.id || "").toLowerCase()] || cat.color || "var(--primary)";
      this.categoryColorMap.set(cat.id, fallback);
    }
    for (const nodeDef of catalog?.nodes || []) {
      this.catalogMap.set(nodeDef.type, nodeDef);
    }
  }

  getNodeDef(type) {
    return this.catalogMap.get(type) || {
      type,
      title: type,
      category: "model",
      description: "",
      inputs: [],
      outputs: [],
      default_params: {},
      param_schema: [],
    };
  }

  getCategoryColor(category) {
    if (!category) return "var(--primary)";
    const key = String(category).toLowerCase();
    return this.categoryColorMap.get(category) || CATEGORY_COLORS[key] || "var(--primary)";
  }

  getPortColor(portType, fallbackCategory) {
    const key = String(portType || "").toLowerCase();
    for (const [k, v] of Object.entries(PORT_TYPE_COLORS)) {
      if (key === k || key.includes(k)) return v;
    }
    return this.getCategoryColor(fallbackCategory);
  }

  setData({ graph, validation, compiled, preserveSelection = true }) {
    this.graph = graph || { name: "", nodes: [], edges: [] };
    this.validation = validation || null;
    this.compiled = compiled || null;

    if (!preserveSelection) {
      this.selectedNodeId = null;
      this.selectedEdgeId = null;
    } else {
      const nodeIds = new Set((this.graph.nodes || []).map((n) => n.id));
      const edgeIds = new Set((this.graph.edges || []).map((e) => getEdgeEndpoints(e).id));
      if (this.selectedNodeId && !nodeIds.has(this.selectedNodeId)) {
        this.selectedNodeId = null;
      }
      if (this.selectedEdgeId && !edgeIds.has(this.selectedEdgeId)) {
        this.selectedEdgeId = null;
      }
    }

    this.render();
  }

  selectNode(nodeId, { notify = true } = {}) {
    this.selectedNodeId = nodeId;
    this.selectedEdgeId = null;
    this._syncSelectionClasses();
    if (notify) this.cb.onSelectionChange?.({ type: nodeId ? "node" : "none", id: nodeId });
  }

  selectEdge(edgeId, { notify = true } = {}) {
    this.selectedNodeId = null;
    this.selectedEdgeId = edgeId;
    this._syncSelectionClasses();
    if (notify) this.cb.onSelectionChange?.({ type: edgeId ? "edge" : "none", id: edgeId });
  }

  clearSelection({ notify = true } = {}) {
    this.selectedNodeId = null;
    this.selectedEdgeId = null;
    this._syncSelectionClasses();
    if (notify) this.cb.onSelectionChange?.({ type: "none", id: null });
  }

  focusNode(nodeId) {
    const node = (this.graph.nodes || []).find((n) => n.id === nodeId);
    if (!node) return;
    this.selectNode(nodeId);
    const pos = getNodePosition(node);
    const card = this.nodeElements.get(nodeId);
    const w = card ? card.offsetWidth : 260;
    const h = card ? card.offsetHeight : 140;
    const rect = this.el.stage.getBoundingClientRect();
    this.panX = rect.width * 0.5 - (pos.x + w * 0.5) * this.zoom;
    this.panY = rect.height * 0.5 - (pos.y + h * 0.5) * this.zoom;
    this._applyTransform();
    this.renderMinimap();
  }

  setSnapToGrid(enabled) {
    this.snapToGrid = Boolean(enabled);
  }

  screenToWorld(clientX, clientY) {
    const rect = this.el.stage.getBoundingClientRect();
    return {
      x: (clientX - rect.left - this.panX) / this.zoom,
      y: (clientY - rect.top - this.panY) / this.zoom,
    };
  }

  getViewportCenterWorld() {
    const rect = this.el.stage.getBoundingClientRect();
    return {
      x: (rect.width * 0.5 - this.panX) / this.zoom - 120,
      y: (rect.height * 0.5 - this.panY) / this.zoom - 60,
    };
  }

  zoomBy(factor, clientX = null, clientY = null) {
    const rect = this.el.stage.getBoundingClientRect();
    const cx = clientX ?? rect.left + rect.width * 0.5;
    const cy = clientY ?? rect.top + rect.height * 0.5;
    const before = this.screenToWorld(cx, cy);
    const nextZoom = Math.min(2.2, Math.max(0.08, this.zoom * factor));
    this.zoom = nextZoom;
    this.panX = cx - rect.left - before.x * this.zoom;
    this.panY = cy - rect.top - before.y * this.zoom;
    this._applyTransform();
    this.renderMinimap();
  }

  resetZoom() {
    const rect = this.el.stage.getBoundingClientRect();
    const cx = rect.left + rect.width * 0.5;
    const cy = rect.top + rect.height * 0.5;
    const before = this.screenToWorld(cx, cy);
    this.zoom = 1.0;
    this.panX = cx - rect.left - before.x;
    this.panY = cy - rect.top - before.y;
    this._applyTransform();
    this.renderMinimap();
  }

  fitView() {
    const nodes = this.graph?.nodes || [];
    const rect = this.el.stage.getBoundingClientRect();
    if (!nodes.length || rect.width === 0 || rect.height === 0) {
      this.panX = 80;
      this.panY = 70;
      this.zoom = 1.0;
      this._applyTransform();
      this.renderMinimap();
      return;
    }

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of nodes) {
      const { x, y } = getNodePosition(n);
      const card = this.nodeElements.get(n.id);
      const w = card ? card.offsetWidth : 244;
      const h = card ? card.offsetHeight : 140;
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x + w);
      maxY = Math.max(maxY, y + h);
    }

    const pad = 72;
    const graphW = Math.max(120, maxX - minX);
    const graphH = Math.max(120, maxY - minY);
    const scaleX = (rect.width - pad * 2) / graphW;
    const scaleY = (rect.height - pad * 2) / graphH;
    this.zoom = Math.min(1.18, Math.max(0.08, Math.min(scaleX, scaleY)));
    this.panX = (rect.width - graphW * this.zoom) * 0.5 - minX * this.zoom;
    this.panY = (rect.height - graphH * this.zoom) * 0.5 - minY * this.zoom;
    this._applyTransform();
    this.renderMinimap();
  }

  autoLayout() {
    const nodes = this.graph?.nodes || [];
    const edges = (this.graph?.edges || []).map(getEdgeEndpoints);
    if (!nodes.length) return;

    const inDeg = new Map();
    const outAdj = new Map();
    const inAdj = new Map();
    for (const n of nodes) {
      inDeg.set(n.id, 0);
      outAdj.set(n.id, []);
      inAdj.set(n.id, []);
    }
    for (const e of edges) {
      if (outAdj.has(e.fromNode) && inAdj.has(e.toNode) && e.fromNode !== e.toNode) {
        outAdj.get(e.fromNode).push(e.toNode);
        inAdj.get(e.toNode).push(e.fromNode);
        inDeg.set(e.toNode, (inDeg.get(e.toNode) || 0) + 1);
      }
    }

    // Kahn topological rank (longest path from sources)
    const rank = new Map();
    const queue = [];
    for (const n of nodes) {
      if ((inDeg.get(n.id) || 0) === 0) {
        rank.set(n.id, 0);
        queue.push(n.id);
      }
    }
    while (queue.length) {
      const u = queue.shift();
      const r = rank.get(u) || 0;
      for (const v of outAdj.get(u) || []) {
        rank.set(v, Math.max(rank.get(v) || 0, r + 1));
        inDeg.set(v, (inDeg.get(v) || 1) - 1);
        if (inDeg.get(v) <= 0) queue.push(v);
      }
    }

    // Place any cycle/disconnected runtime nodes sensibly
    const catRankFallback = { sensor: 0, input: 0, feature: 1, temporal: 1, model: 2, backbone: 2, head: 3, runtime: 3, training: 3 };
    for (const n of nodes) {
      if (!rank.has(n.id)) {
        const def = this.getNodeDef(n.type);
        const catKey = String(def.category || "").toLowerCase();
        rank.set(n.id, catRankFallback[catKey] ?? 1);
      }
    }

    const columns = new Map();
    for (const n of nodes) {
      const c = rank.get(n.id);
      if (!columns.has(c)) columns.set(c, []);
      columns.get(c).push(n);
    }

    const sortedCols = Array.from(columns.keys()).sort((a, b) => a - b);
    const yOrder = new Map();
    const colGapX = 96;
    const rowGapY = 34;

    const getCardSize = (n) => {
      const card = this.nodeElements.get(n.id);
      return {
        w: card?.offsetWidth || 280,
        h: card?.offsetHeight || 160,
      };
    };

    let curX = 64;
    for (const colIdx of sortedCols) {
      const colNodes = columns.get(colIdx);
      colNodes.sort((a, b) => {
        const parentsA = inAdj.get(a.id) || [];
        const parentsB = inAdj.get(b.id) || [];
        const avgA = parentsA.length
          ? parentsA.reduce((s, p) => s + (yOrder.get(p) ?? 0), 0) / parentsA.length
          : getNodePosition(a).y;
        const avgB = parentsB.length
          ? parentsB.reduce((s, p) => s + (yOrder.get(p) ?? 0), 0) / parentsB.length
          : getNodePosition(b).y;
        return avgA - avgB;
      });

      const sizes = colNodes.map(getCardSize);
      const colMaxW = Math.max(248, ...sizes.map((s) => s.w));
      const totalH = sizes.reduce((sum, s) => sum + s.h, 0) + Math.max(0, colNodes.length - 1) * rowGapY;
      let curY = Math.max(48, 280 - totalH * 0.5);

      colNodes.forEach((n, idx) => {
        const sz = sizes[idx];
        const rx = Math.round(curX / 10) * 10;
        const ry = Math.round(curY / 10) * 10;
        setNodePosition(n, rx, ry);
        yOrder.set(n.id, ry + sz.h * 0.5);
        curY += sz.h + rowGapY;
      });
      curX += colMaxW + colGapX;
    }

    this.render();
    this.fitView();
    this.cb.onGraphMutated?.({ commitHistory: true, validate: false });
  }

  /* ========================================================================
     Rendering Nodes, Bezier Edges, Pulses & Minimap
     ======================================================================== */

  render() {
    const nodes = this.graph?.nodes || [];
    const edges = (this.graph?.edges || []).map(getEdgeEndpoints);

    if (this.el.emptyState) {
      this.el.emptyState.hidden = nodes.length > 0;
    }

    const connectedPorts = new Set();
    for (const e of edges) {
      connectedPorts.add(`${e.fromNode}:out:${e.fromPort}`);
      connectedPorts.add(`${e.toNode}:in:${e.toPort}`);
    }

    const nodeDiags = this._buildNodeDiagnosticsMap();
    const portShapes = this.validation?.port_shapes || {};

    if (this._nodeResizeObserver) {
      this._nodeResizeObserver.disconnect();
    } else if (typeof ResizeObserver !== "undefined") {
      this._nodeResizeObserver = new ResizeObserver(() => this._scheduleEdgeRedraw());
    }

    this.el.nodesLayer.innerHTML = "";
    this.nodeElements.clear();

    const newCount = nodes.filter((n) => !this.lastNodeIds.has(n.id)).length;
    const animateEnter = this.lastNodeIds.size > 0 && newCount > 0 && newCount <= 3;

    const nextIds = new Set();
    for (const node of nodes) {
      nextIds.add(node.id);
      const isNew = animateEnter && !this.lastNodeIds.has(node.id);
      const card = this._createNodeElement(node, {
        connectedPorts,
        diags: nodeDiags.get(node.id) || [],
        portShapes,
        isNew,
      });
      if (isNew) {
        card.addEventListener("animationend", () => card.classList.remove("is-entering"), { once: true });
      }
      this.el.nodesLayer.appendChild(card);
      this.nodeElements.set(node.id, card);
      this._nodeResizeObserver?.observe(card);
    }
    this.lastNodeIds = nextIds;

    this._syncSelectionClasses();
    this.renderEdges();
    this.renderMinimap();
  }

  _buildNodeDiagnosticsMap() {
    const map = new Map();
    const pushDiag = (nodeId, level, text) => {
      if (!nodeId) return;
      if (!map.has(nodeId)) map.set(nodeId, []);
      map.get(nodeId).push({ level, text });
    };
    const nodes = this.graph?.nodes || [];

    const ingest = (items, level) => {
      for (const item of items || []) {
        if (typeof item === "string") {
          for (const n of nodes) {
            if (item.includes(n.id)) pushDiag(n.id, level, item);
          }
        } else if (item && typeof item === "object") {
          const nid = item.node_id || item.node || item.id;
          const msg = item.message || item.msg || JSON.stringify(item);
          if (nid) pushDiag(nid, level, msg);
          else {
            for (const n of nodes) {
              if (String(msg).includes(n.id)) pushDiag(n.id, level, msg);
            }
          }
        }
      }
    };

    ingest(this.validation?.errors, "error");
    ingest(this.validation?.warnings, "warn");
    return map;
  }

  _getV3NodeRecord(nodeId) {
    const v3 = this.compiled?.spec?.metadata?.v3_topology;
    if (!v3) return null;
    for (const rec of v3.leaf_experts || []) {
      if (rec.id === nodeId) return rec;
    }
    for (const rec of v3.convergence_stages || []) {
      if (rec.id === nodeId) return rec;
    }
    return null;
  }

  _computeNodeBadgeAndChips(node, def, portShapes) {
    const params = node.params || node.config || {};
    const type = String(node.type || "").toLowerCase();
    const spec = this.compiled?.spec || {};
    const v3Topo = spec?.metadata?.v3_topology || null;
    const v3Rec = this._getV3NodeRecord(node.id);
    let badge = def.category || type;
    const chips = [];

    if (type === "visual_model") {
      const dim = Number(params.visual_emb_dim || 0) + Number(params.spatial_grid_dim || 0) + (params.include_salience ? 1 : 0) + (params.include_roi_box ? 4 : 0);
      badge = t("badge.dim", { n: dim });
      if (params.visual_emb_dim) chips.push(t("chip.vis", { n: params.visual_emb_dim }));
      if (params.spatial_grid_dim) chips.push(t("chip.grid", { n: params.spatial_grid_dim }));
    } else if (type.includes("sensor") || type.includes("input") || type === "state_block" || type === "text_encoder") {
      const dim = params.dim ?? params.input_dim ?? params.size;
      badge = dim ? t("badge.dim", { n: dim }) : t("badge.input");
      if (params.block_name) chips.push(String(params.block_name));
      else if (params.name) chips.push(String(params.name));
      if (params.encoder_name) chips.push(String(params.encoder_name));
    } else if (type === "raw_spec_override") {
      badge = t("badge.override");
      if (params.spec_path) chips.push(String(params.spec_path));
    } else if (type === "bidir_cnn") {
      const tag = params.bidirectional !== false ? "BiDir" : "UniDir";
      const stages = Number(params.num_stages ?? 4);
      badge = v3Rec?.est_params ? `${tag} ${stages}S · ${formatParamsCount(v3Rec.est_params)}` : `${tag} ${stages}S`;
      chips.push(`${params.in_channels ?? 5}×${params.grid_h ?? 32}×${params.grid_w ?? 48}`);
      chips.push(`tok ${params.token_dim ?? 32}D`);
      if (params.base_channels) chips.push(`c=${params.base_channels}`);
    } else if (type === "attention_converge") {
      const heads = Number(params.num_heads ?? 4);
      const rSteps = Number(params.loop_steps ?? 1);
      badge = rSteps > 1 ? `Attn ${heads}H · ×${rSteps}R` : `Attn · ${heads}H`;
      chips.push(`${params.token_dim ?? 32}→${params.out_dim ?? 48}D`);
      if (v3Rec?.est_params) chips.push(formatParamsCount(v3Rec.est_params));
      if (rSteps > 1 && params.adaptive_halting) chips.push("Ponder");
    } else if (type.includes("backbone") || type.includes("model") || def.category === "model") {
      const arch = params.arch || spec.arch || "auto";
      const moeE = Number(params.moe_experts ?? 0);
      const loopR = Number(params.loop_steps ?? 1);
      const hdim = Number(params.hidden_dim ?? 0);

      if (moeE >= 2) {
        const tk = Number(params.moe_top_k ?? 2);
        badge = `MoE ${moeE}E/K${tk}${loopR > 1 ? ` ×${loopR}R` : ""}`;
        chips.push(`${arch} ${hdim || v3Rec?.hidden_dim || "?"}D`);
        if (v3Rec?.est_params) {
          chips.push(`${formatParamsCount(v3Rec.est_params)}/${formatParamsCount(v3Rec.est_active_params)}act`);
        }
        if (loopR > 1 && params.adaptive_halting) chips.push("Ponder");
        else if (params.moe_routing_mode) chips.push(String(params.moe_routing_mode));
      } else if (loopR > 1) {
        badge = `${arch} · ×${loopR}R`;
        if (hdim > 0) chips.push(`${hdim}D · L${params.num_layers ?? 2}`);
        else if (Number(params.target_params) > 0) chips.push(t("chip.budget", { n: formatParamsCount(params.target_params) }));
        if (v3Rec?.est_params) chips.push(formatParamsCount(v3Rec.est_params));
        if (params.adaptive_halting) chips.push("Ponder");
      } else if (v3Topo || v3Rec) {
        const effW = hdim || v3Rec?.hidden_dim || Number(params.token_dim ?? 0) || "?";
        badge = `${arch} · ${effW}D`;
        chips.push(`L${params.num_layers ?? 2}`);
        if (v3Rec?.est_params) chips.push(formatParamsCount(v3Rec.est_params));
        if (params.aux_head && params.aux_head !== "none") chips.push(`aux:${params.aux_head}`);
      } else {
        const solvedArch = spec.arch || arch;
        const solvedParams = spec.param_count ?? this.validation?.summary?.param_count;
        badge = solvedParams ? `${solvedArch} · ${formatParamsCount(solvedParams)}` : solvedArch;
        if (params.target_params) chips.push(t("chip.budget", { n: formatParamsCount(params.target_params) }));
        if (Array.isArray(spec.hidden) && spec.hidden.length) {
          chips.push(t("chip.width", { w: spec.hidden.join(",") }));
        }
      }
    } else if (type.includes("temporal") || type.includes("gru") || type.includes("frame_stack")) {
      const mode = params.mode || (type.includes("gru") ? "gru" : type.includes("stack") ? "frame_stack" : "none");
      badge = localizeTemporal(mode);
      if (mode === "gru" && params.gru_hidden_dim) chips.push(t("chip.hidden", { n: params.gru_hidden_dim }));
      if (mode === "frame_stack" && params.stack_frames) chips.push(t("chip.frames", { n: params.stack_frames }));
      if (mode === "causal_tcn" && params.tcn_channels) chips.push(`c=${params.tcn_channels} L${params.tcn_layers ?? 3}`);
    } else if (type.includes("head") || def.category === "head") {
      const kind = params.kind || type.replace(/_head$/, "").replace(/^head_/, "") || "head";
      const dim = params.dim ?? (Array.isArray(params.class_names) ? params.class_names.length : 1);
      badge = `${localizeHeadKind(kind)}(${dim})`;
      if (params.head_name || params.name) chips.push(String(params.head_name || params.name));
      if (params.uncertainty_mode === "evidential") chips.push("Evidential");
      if (String(params.distribution || "").startsWith("mdn_")) {
        chips.push(`MDN-${params.mdn_components ?? 4}`);
      }
      if (params.horizon && Number(params.horizon) > 1) chips.push(t("chip.horizon", { n: params.horizon }));
    } else if (type.includes("train") || type.includes("dataset") || def.category === "runtime" || def.category === "training") {
      if (params.epochs) chips.push(t("chip.epochs", { n: params.epochs }));
      if (params.lr) chips.push(t("chip.lr", { n: params.lr }));
      if (params.batch_size) chips.push(t("chip.bs", { n: params.batch_size }));
      if (type === "dataset_source") {
        if (!params.use_synthetic && params.data_path) {
          const fname = String(params.data_path).split(/[\\/]/).pop();
          if (fname) chips.push(fname);
        } else if (params.synthetic_samples) {
          chips.push(t("chip.samples", { n: params.synthetic_samples }));
        }
      } else if (params.synthetic_samples) {
        chips.push(t("chip.samples", { n: params.synthetic_samples }));
      }
      if (params.sink_kind) chips.push(localizeOption(params.sink_kind));
      if (params.policy_head) chips.push(t("chip.head", { n: params.policy_head }));
      if (params.market_rule && params.market_rule !== "generic") chips.push(String(params.market_rule));
      badge = params.optimizer || (params.sink_kind ? localizeOption(params.sink_kind) : (params.use_legal_mask ? t("badge.legal_mask") : t("badge.runtime")));
    } else {
      const outShape = this._lookupPortShape(portShapes, node.id, (def.outputs?.[0]?.name || "out"), "out", def);
      if (outShape) badge = outShape;
      if (params.kind || params.method || params.mode) chips.push(localizeOption(params.kind || params.method || params.mode));
      if (params.dim) chips.push(t("badge.dim", { n: params.dim }));
    }

    if (params.override_json && String(params.override_json).trim() !== "{}" && String(params.override_json).trim() !== "") {
      chips.push(t("chip.json_override"));
    }
    return { badge, chips: chips.slice(0, 3) };
  }

  _lookupPortShape(portShapes, nodeId, portName, dir = "out", def = null) {
    if (!portShapes) return "";
    if (dir === "in") {
      const explicitIn = portShapes[`${nodeId}.${portName}_in`] ?? portShapes[`${nodeId}:${portName}_in`];
      if (explicitIn != null) return String(explicitIn);
      const hasSameOut = Array.isArray(def?.outputs)
        && def.outputs.some((o) => (typeof o === "string" ? o : (o.name || o.id)) === portName);
      if (hasSameOut) return "";
    }
    const direct = portShapes[`${nodeId}.${portName}`] ?? portShapes[`${nodeId}:${portName}`];
    if (direct != null) {
      if (Array.isArray(direct)) return `[${direct.join("×")}]`;
      if (typeof direct === "object") return direct.shape ? `[${direct.shape.join("×")}]` : String(direct.dim ?? "");
      return String(direct);
    }
    const nested = portShapes[nodeId];
    if (nested && typeof nested === "object") {
      const p = nested[portName] ?? nested.outputs?.[portName] ?? nested.inputs?.[portName];
      if (p != null) {
        return Array.isArray(p) ? `[${p.join("×")}]` : String(p);
      }
    }
    return "";
  }

  _createNodeElement(node, { connectedPorts, diags, portShapes, isNew }) {
    const def = this.getNodeDef(node.type);
    const accent = this.getCategoryColor(def.category);
    const pos = getNodePosition(node);
    const hasError = diags.some((d) => d.level === "error");
    const hasWarn = diags.some((d) => d.level === "warn");

    const card = document.createElement("div");
    card.className = "node-card";
    if (isNew) card.classList.add("is-entering");
    if (hasError) card.classList.add("has-error");
    else if (hasWarn) card.classList.add("has-warn");
    card.dataset.nodeId = node.id;
    card.style.setProperty("--node-accent", accent);
    card.style.left = `${pos.x}px`;
    card.style.top = `${pos.y}px`;

    const locDef = localizeNodeDef(def);
    const displayTitle = node.label || node.title || locDef.title || node.type;
    const { badge, chips } = this._computeNodeBadgeAndChips(node, def, portShapes);

    const inputs = Array.isArray(def.inputs) ? def.inputs : [];
    const outputs = Array.isArray(def.outputs) ? def.outputs : [];
    const hasBothCols = inputs.length > 0 && outputs.length > 0;

    const preparePort = (port, dir) => {
      const pName = typeof port === "string" ? port : (port.name || port.id || dir);
      const pLabel = localizePort(pName, typeof port === "string" ? port : (port.label || pName));
      const pType = typeof port === "string" ? "tensor" : (port.type || port.dtype || "tensor");
      const pColor = this.getPortColor(pType, def.category);
      const isConn = connectedPorts.has(`${node.id}:${dir}:${pName}`);
      const rawShape = (dir === "in" && !isConn) ? "" : this._lookupPortShape(portShapes, node.id, pName, dir, def);
      const labelW = measureTextPx(pLabel, FONT_PORT_LABEL);
      const shapeW = rawShape ? measureTextPx(rawShape, FONT_PORT_SHAPE) + 12 : 0;
      const stackShape = Boolean(
        rawShape && (
          hasBothCols
            ? (rawShape.length > 13 || (labelW + shapeW + 26) > 168)
            : (labelW + shapeW + 34) > 356
        )
      );
      const colW = stackShape
        ? Math.max(labelW + 20, shapeW + 16)
        : (labelW + (shapeW ? shapeW + 6 : 0) + 22);
      return { pName, pLabel, pType, pColor, isConn, shape: rawShape, stackShape, colW };
    };

    const inPorts = inputs.map((p) => preparePort(p, "in"));
    const outPorts = outputs.map((p) => preparePort(p, "out"));

    // Dynamically compute optimal node width within [248px, 380px]
    const titleW = measureTextPx(displayTitle, FONT_NODE_TITLE);
    const badgeW = Math.min(128, measureTextPx(badge, FONT_NODE_BADGE) + 16);
    const headerNeed = 24 + 8 + Math.min(titleW, 240) + 10 + badgeW + 24;
    const maxInW = inPorts.reduce((m, p) => Math.max(m, p.colW), 0);
    const maxOutW = outPorts.reduce((m, p) => Math.max(m, p.colW), 0);
    const portsNeed = hasBothCols
      ? (Math.min(200, maxInW) + Math.min(235, maxOutW) + 24)
      : (Math.max(maxInW, maxOutW) + 28);
    const cardWidth = Math.round(Math.min(380, Math.max(248, headerNeed, portsNeed)));
    card.style.setProperty("--node-width", `${cardWidth}px`);

    let portsStyle = "";
    if (hasBothCols) {
      const effIn = Math.max(88, Math.min(195, maxInW));
      const effOut = Math.max(88, Math.min(245, maxOutW));
      const avg = Math.max(1, (effIn + effOut) * 0.5);
      const inFr = Math.max(0.66, Math.min(1.42, effIn / avg));
      const outFr = Math.max(0.66, Math.min(1.42, effOut / avg));
      portsStyle = ` style="--in-fr:${inFr.toFixed(2)}fr;--out-fr:${outFr.toFixed(2)}fr"`;
    }

    const renderPort = (p, dir) => {
      const tooltipTitle = p.shape
        ? `${p.pLabel} (${p.pType}) · ${p.shape}`
        : `${p.pLabel} (${p.pType})`;
      return `
        <div class="port-row port-row--${dir}${p.stackShape ? " port-row--stacked" : ""}">
          <div class="port-row__main">
            <span class="port-dot ${p.isConn ? "is-connected" : ""}"
                  style="--port-color: ${p.pColor}"
                  data-port-dir="${dir}"
                  data-node-id="${escapeHtml(node.id)}"
                  data-port-name="${escapeHtml(p.pName)}"
                  data-port-type="${escapeHtml(p.pType)}"
                  data-port-shape="${escapeHtml(p.shape)}"
                  title="${escapeHtml(tooltipTitle)}"></span>
            <span class="port-label" title="${escapeHtml(tooltipTitle)}">${escapeHtml(p.pLabel)}</span>
            ${p.shape && !p.stackShape ? `<span class="port-shape mono" title="${escapeHtml(p.shape)}">${escapeHtml(p.shape)}</span>` : ""}
          </div>
          ${p.shape && p.stackShape ? `<div class="port-row__sub"><span class="port-shape mono" title="${escapeHtml(p.shape)}">${escapeHtml(p.shape)}</span></div>` : ""}
        </div>
      `;
    };

    const firstDiag = diags[0];
    card.innerHTML = `
      <div class="node-card__strip"></div>
      <div class="node-card__header" data-drag-handle="true">
        <div class="node-card__title-group">
          <span class="node-card__icon">${getCategoryIconSvg(def.category)}</span>
          <span class="node-card__title" title="${escapeHtml(displayTitle)}">${escapeHtml(displayTitle)}</span>
        </div>
        <span class="node-card__badge mono" title="${escapeHtml(badge)}">${escapeHtml(badge)}</span>
      </div>
      ${chips.length ? `<div class="node-card__summary">${chips.map((c) => `<span class="summary-chip mono" title="${escapeHtml(c)}">${escapeHtml(c)}</span>`).join("")}</div>` : ""}
      ${firstDiag ? `<div class="node-card__diag ${firstDiag.level === "warn" ? "is-warn" : ""}" title="${escapeHtml(firstDiag.text)}"><span class="node-card__diag-icon">${firstDiag.level === "warn" ? "!" : "×"}</span><span class="node-card__diag-text">${escapeHtml(firstDiag.text)}</span></div>` : ""}
      <div class="node-card__ports${hasBothCols ? " node-card__ports--dual" : " node-card__ports--single"}"${portsStyle}>
        ${inPorts.length ? `<div class="ports-col ports-col--in">${inPorts.map((p) => renderPort(p, "in")).join("")}</div>` : ""}
        ${outPorts.length ? `<div class="ports-col ports-col--out">${outPorts.map((p) => renderPort(p, "out")).join("")}</div>` : ""}
      </div>
    `;

    return card;
  }

  _getPortWorldCenter(nodeId, dir, portName) {
    const card = this.nodeElements.get(nodeId);
    if (!card) return null;
    const nodeObj = (this.graph.nodes || []).find((n) => n.id === nodeId);
    const pos = getNodePosition(nodeObj);
    let dot = card.querySelector(
      `.port-dot[data-port-dir="${dir}"][data-port-name="${CSS.escape(portName)}"]`
    );
    if (!dot) {
      dot = card.querySelector(`.port-dot[data-port-dir="${dir}"]`);
    }
    if (!dot) {
      const w = card.offsetWidth || 260;
      const h = card.offsetHeight || 140;
      return { x: pos.x + (dir === "out" ? w : 0), y: pos.y + h * 0.5, portType: "tensor" };
    }
    // Pure layout-box coordinates relative to card (immune to CSS zoom & node-enter scale animations)
    if (dot.offsetWidth > 0 && dot.offsetHeight > 0) {
      let lx = dot.offsetWidth * 0.5;
      let ly = dot.offsetHeight * 0.5;
      let cur = dot;
      while (cur && cur !== card) {
        lx += cur.offsetLeft;
        ly += cur.offsetTop;
        const parent = cur.offsetParent;
        if (!parent) break;
        lx += parent.clientLeft || 0;
        ly += parent.clientTop || 0;
        cur = parent;
      }
      if (cur === card) {
        return {
          x: pos.x + lx,
          y: pos.y + ly,
          portType: dot.dataset.portType || "tensor",
        };
      }
    }
    const stageRect = this.el.stage.getBoundingClientRect();
    const dotRect = dot.getBoundingClientRect();
    const cx = dotRect.left + dotRect.width * 0.5;
    const cy = dotRect.top + dotRect.height * 0.5;
    return {
      x: (cx - stageRect.left - this.panX) / this.zoom,
      y: (cy - stageRect.top - this.panY) / this.zoom,
      portType: dot.dataset.portType || "tensor",
    };
  }

  _makeBezierPath(x1, y1, x2, y2) {
    const dx = Math.abs(x2 - x1);
    const offset = Math.max(54, Math.min(220, dx * 0.48 + (x2 < x1 ? 65 : 0)));
    const cx1 = x1 + offset;
    const cx2 = x2 - offset;
    return `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${cx1.toFixed(1)} ${y1.toFixed(1)}, ${cx2.toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
  }

  renderEdges() {
    const group = this.el.edgesGroup;
    if (!group) return;
    group.innerHTML = "";

    const edges = this.graph?.edges || [];
    for (const rawEdge of edges) {
      const ep = getEdgeEndpoints(rawEdge);
      const fromPt = this._getPortWorldCenter(ep.fromNode, "out", ep.fromPort);
      const toPt = this._getPortWorldCenter(ep.toNode, "in", ep.toPort);
      if (!fromPt || !toPt) continue;

      const d = this._makeBezierPath(fromPt.x, fromPt.y, toPt.x, toPt.y);
      const fromNodeObj = (this.graph.nodes || []).find((n) => n.id === ep.fromNode);
      const def = fromNodeObj ? this.getNodeDef(fromNodeObj.type) : null;
      const strokeColor = this.getPortColor(fromPt.portType, def?.category);

      const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
      g.setAttribute("class", `edge-group${this.selectedEdgeId === ep.id ? " is-selected" : ""}`);
      g.dataset.edgeId = ep.id;

      const halo = document.createElementNS("http://www.w3.org/2000/svg", "path");
      halo.setAttribute("class", "edge-halo");
      halo.setAttribute("fill", "none");
      halo.setAttribute("d", d);

      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("class", "edge-path");
      path.setAttribute("fill", "none");
      path.setAttribute("d", d);
      path.setAttribute("stroke", strokeColor);

      const hit = document.createElementNS("http://www.w3.org/2000/svg", "path");
      hit.setAttribute("class", "edge-hit");
      hit.setAttribute("fill", "none");
      hit.setAttribute("d", d);

      hit.addEventListener("pointerdown", (ev) => {
        ev.stopPropagation();
        this.selectEdge(ep.id);
      });
      hit.addEventListener("dblclick", (ev) => {
        ev.stopPropagation();
        this.cb.onDeleteEdge?.(ep.id);
      });

      g.appendChild(halo);
      g.appendChild(path);
      g.appendChild(hit);
      group.appendChild(g);
    }
  }

  _scheduleEdgeRedraw() {
    if (this._edgeRaf != null) return;
    this._edgeRaf = requestAnimationFrame(() => {
      this._edgeRaf = null;
      this.renderEdges();
      this.renderMinimap();
    });
  }

  _renderGhostWire() {
    const g = this.el.ghostEdgeGroup;
    if (!g) return;
    g.innerHTML = "";
    if (!this.wiring) return;
    const { direction, startX, startY, curX, curY } = this.wiring;
    const d = direction === "out"
      ? this._makeBezierPath(startX, startY, curX, curY)
      : this._makeBezierPath(curX, curY, startX, startY);
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("class", "ghost-edge");
    path.setAttribute("fill", "none");
    path.setAttribute("d", d);
    g.appendChild(path);
  }

  /**
   * Spawns glowing data-flow signal orbs flowing along edges (e.g. Live Probe or Train Done).
   */
  triggerSignalPulse(colorOverride = null) {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const pulsesGroup = this.el.pulsesGroup;
    if (!pulsesGroup) return;

    const edgePaths = Array.from(this.el.edgesGroup.querySelectorAll(".edge-path"));
    if (!edgePaths.length) return;

    const duration = 560;
    const startTs = performance.now();

    const orbs = edgePaths.map((pathEl, idx) => {
      const len = pathEl.getTotalLength();
      const color = colorOverride || pathEl.getAttribute("stroke") || "var(--primary)";
      const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      circle.setAttribute("r", "4.8");
      circle.setAttribute("fill", color);
      circle.setAttribute("class", "signal-pulse-orb");
      circle.setAttribute("filter", "url(#pulse-glow)");
      pulsesGroup.appendChild(circle);
      return { pathEl, len, circle, delay: (idx % 4) * 55 };
    });

    const step = (now) => {
      let anyAlive = false;
      for (const orb of orbs) {
        const t = (now - startTs - orb.delay) / duration;
        if (t < 0) {
          orb.circle.setAttribute("opacity", "0");
          anyAlive = true;
          continue;
        }
        if (t <= 1) {
          const pt = orb.pathEl.getPointAtLength(orb.len * t);
          orb.circle.setAttribute("cx", pt.x.toFixed(1));
          orb.circle.setAttribute("cy", pt.y.toFixed(1));
          const fade = t < 0.12 ? t / 0.12 : t > 0.84 ? (1 - t) / 0.16 : 1;
          orb.circle.setAttribute("opacity", fade.toFixed(2));
          anyAlive = true;
        } else {
          orb.circle.remove();
        }
      }
      if (anyAlive) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  renderMinimap() {
    const canvas = this.el.minimapCanvas;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const nodes = this.graph?.nodes || [];
    if (this.el.minimapStats) {
      this.el.minimapStats.textContent = t("canvas.minimap_stats", { n: nodes.length, e: (this.graph?.edges || []).length });
    }

    const stageRect = this.el.stage.getBoundingClientRect();
    const viewMinX = -this.panX / this.zoom;
    const viewMinY = -this.panY / this.zoom;
    const viewW = stageRect.width / this.zoom;
    const viewH = stageRect.height / this.zoom;

    let minX = viewMinX, minY = viewMinY, maxX = viewMinX + viewW, maxY = viewMinY + viewH;
    for (const n of nodes) {
      const p = getNodePosition(n);
      const card = this.nodeElements.get(n.id);
      const cw = card?.offsetWidth || 260;
      const ch = card?.offsetHeight || 150;
      minX = Math.min(minX, p.x);
      minY = Math.min(minY, p.y);
      maxX = Math.max(maxX, p.x + cw);
      maxY = Math.max(maxY, p.y + ch);
    }

    const pad = 120;
    minX -= pad; minY -= pad; maxX += pad; maxY += pad;
    const worldW = Math.max(400, maxX - minX);
    const worldH = Math.max(260, maxY - minY);
    const scale = Math.min((w - 12) / worldW, (h - 12) / worldH);
    const offX = (w - worldW * scale) * 0.5;
    const offY = (h - worldH * scale) * 0.5;
    this.minimapBounds = { minX, minY, scale, offX, offY };

    const toMini = (x, y) => ({
      mx: offX + (x - minX) * scale,
      my: offY + (y - minY) * scale,
    });

    // Edges
    ctx.strokeStyle = resolveColorVar("var(--border)");
    ctx.lineWidth = 1;
    for (const raw of this.graph?.edges || []) {
      const ep = getEdgeEndpoints(raw);
      const n1 = nodes.find((n) => n.id === ep.fromNode);
      const n2 = nodes.find((n) => n.id === ep.toNode);
      if (!n1 || !n2) continue;
      const p1 = getNodePosition(n1);
      const p2 = getNodePosition(n2);
      const c1 = this.nodeElements.get(n1.id);
      const c2 = this.nodeElements.get(n2.id);
      const a = toMini(p1.x + (c1?.offsetWidth || 260), p1.y + (c1?.offsetHeight || 150) * 0.5);
      const b = toMini(p2.x, p2.y + (c2?.offsetHeight || 150) * 0.5);
      ctx.beginPath();
      ctx.moveTo(a.mx, a.my);
      ctx.lineTo(b.mx, b.my);
      ctx.stroke();
    }

    // Nodes
    for (const n of nodes) {
      const p = getNodePosition(n);
      const def = this.getNodeDef(n.type);
      const card = this.nodeElements.get(n.id);
      const { mx, my } = toMini(p.x, p.y);
      const nw = Math.max(7, (card?.offsetWidth || 260) * scale);
      const nh = Math.max(4, (card?.offsetHeight || 150) * scale);
      ctx.fillStyle = resolveColorVar(this.getCategoryColor(def.category));
      ctx.globalAlpha = n.id === this.selectedNodeId ? 1.0 : 0.72;
      ctx.beginPath();
      ctx.roundRect(mx, my, nw, nh, 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    // Viewport rectangle
    const vp1 = toMini(viewMinX, viewMinY);
    ctx.strokeStyle = resolveColorVar("var(--primary)");
    ctx.fillStyle = resolveColorVar("var(--primary-tint)");
    ctx.lineWidth = 1.5;
    ctx.fillRect(vp1.mx, vp1.my, viewW * scale, viewH * scale);
    ctx.strokeRect(vp1.mx, vp1.my, viewW * scale, viewH * scale);
  }

  _syncSelectionClasses() {
    for (const [id, el] of this.nodeElements.entries()) {
      el.classList.toggle("is-selected", id === this.selectedNodeId);
    }
    for (const g of this.el.edgesGroup.querySelectorAll(".edge-group")) {
      g.classList.toggle("is-selected", g.dataset.edgeId === this.selectedEdgeId);
    }
  }

  _applyTransform() {
    this.el.world.style.transform = `translate(${this.panX.toFixed(1)}px, ${this.panY.toFixed(1)}px) scale(${this.zoom.toFixed(4)})`;
    const gridPx = Math.max(12, 22 * this.zoom);
    this.el.stage.style.setProperty("--grid-size", `${gridPx.toFixed(2)}px`);
    this.el.stage.style.setProperty("--grid-x", `${(this.panX % gridPx).toFixed(1)}px`);
    this.el.stage.style.setProperty("--grid-y", `${(this.panY % gridPx).toFixed(1)}px`);
    if (this.el.zoomLabel) {
      this.el.zoomLabel.textContent = `${Math.round(this.zoom * 100)}%`;
    }
  }

  _highlightCompatiblePorts(wiring) {
    const allDots = this.el.nodesLayer.querySelectorAll(".port-dot");
    if (!wiring) {
      for (const dot of allDots) {
        dot.classList.remove("is-compatible", "is-incompatible");
      }
      return;
    }
    const wantDir = wiring.direction === "out" ? "in" : "out";
    for (const dot of allDots) {
      const sameNode = dot.dataset.nodeId === wiring.fromNode;
      const rightDir = dot.dataset.portDir === wantDir;
      const compat = !sameNode && rightDir && this._portsCompatible(wiring.portType, dot.dataset.portType);
      dot.classList.toggle("is-compatible", compat);
      dot.classList.toggle("is-incompatible", !compat && !(sameNode && dot.dataset.portName === wiring.fromPort));
    }
  }

  _portsCompatible(typeA, typeB) {
    if (!typeA || !typeB) return true;
    const a = String(typeA).toLowerCase();
    const b = String(typeB).toLowerCase();
    if (a === "any" || b === "any" || a === b) return true;
    return false;
  }

  _showHint(text) {
    if (!this.el.hint) return;
    if (!text) {
      this.el.hint.hidden = true;
      return;
    }
    this.el.hint.textContent = text;
    this.el.hint.hidden = false;
  }

  /* ========================================================================
     Pointer, Keyboard, Drag-Drop & Context Menu Event Binding
     ======================================================================== */

  _bindEvents() {
    const stage = this.el.stage;

    // Keyboard space-pan & Escape wire cancel
    window.addEventListener("keydown", (e) => {
      if (e.code === "Space" && !e.repeat && !this._isTypingTarget(e.target)) {
        this.spacePressed = true;
        stage.classList.add("is-panning");
      }
      if (e.key === "Escape" && this.wiring) {
        this._cancelWiring();
      }
    });
    window.addEventListener("keyup", (e) => {
      if (e.code === "Space") {
        this.spacePressed = false;
        if (!this.isPanning) stage.classList.remove("is-panning");
      }
    });

    // Wheel zoom around pointer
    stage.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.11 : 0.90;
      this.zoomBy(factor, e.clientX, e.clientY);
    }, { passive: false });

    // PointerDown: port wiring, node drag, or canvas pan
    stage.addEventListener("pointerdown", (e) => {
      if (e.button === 2) return; // Right-click handled by context menu

      // Ignore clicks on floating controls / minimap / popover
      if (e.target.closest(".canvas-toolbar, .minimap-card, .drawer-reopen, .context-menu")) return;

      const portDot = e.target.closest(".port-dot");
      if (portDot && e.button === 0 && !this.spacePressed) {
        e.stopPropagation();
        this._startWiring(portDot, e);
        return;
      }

      const nodeCard = e.target.closest(".node-card");
      if (nodeCard && e.button === 0 && !this.spacePressed) {
        e.stopPropagation();
        const nodeId = nodeCard.dataset.nodeId;
        this.selectNode(nodeId);
        this._startNodeDrag(nodeId, nodeCard, e);
        return;
      }

      // Background pan (left click on empty space, middle click anywhere, or Space+drag)
      if (e.button === 1 || e.button === 0) {
        if (e.button === 0 && !this.spacePressed && !e.target.closest(".edge-hit")) {
          this.clearSelection();
        }
        this.isPanning = true;
        this.panStart = { x: e.clientX, y: e.clientY, origX: this.panX, origY: this.panY };
        stage.classList.add("is-panning");
        stage.setPointerCapture(e.pointerId);
      }
    });

    stage.addEventListener("pointermove", (e) => {
      if (this.wiring) {
        const w = this.screenToWorld(e.clientX, e.clientY);
        this.wiring.curX = w.x;
        this.wiring.curY = w.y;
        this._renderGhostWire();
        return;
      }

      if (this.draggingNode) {
        const d = this.draggingNode;
        const dx = (e.clientX - d.startX) / this.zoom;
        const dy = (e.clientY - d.startY) / this.zoom;
        let nx = d.origX + dx;
        let ny = d.origY + dy;
        if (this.snapToGrid) {
          nx = Math.round(nx / this.gridStep) * this.gridStep;
          ny = Math.round(ny / this.gridStep) * this.gridStep;
        }
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) d.moved = true;
        setNodePosition(d.node, nx, ny);
        d.card.style.left = `${nx}px`;
        d.card.style.top = `${ny}px`;
        this._scheduleEdgeRedraw();
        return;
      }

      if (this.isPanning && this.panStart) {
        this.panX = this.panStart.origX + (e.clientX - this.panStart.x);
        this.panY = this.panStart.origY + (e.clientY - this.panStart.y);
        this._applyTransform();
        this.renderMinimap();
      }
    });

    const endInteractions = (e) => {
      if (this.wiring) {
        this._finishWiring(e);
        return;
      }
      if (this.draggingNode) {
        const d = this.draggingNode;
        d.card.classList.remove("is-dragging");
        this.draggingNode = null;
        if (d.moved) {
          this.renderEdges();
          this.renderMinimap();
          this.cb.onGraphMutated?.({ commitHistory: true, validate: false });
        }
        return;
      }
      if (this.isPanning) {
        this.isPanning = false;
        this.panStart = null;
        if (!this.spacePressed) stage.classList.remove("is-panning");
      }
    };

    stage.addEventListener("pointerup", endInteractions);
    stage.addEventListener("pointercancel", endInteractions);

    // Port hover tooltip
    stage.addEventListener("pointerover", (e) => {
      const dot = e.target.closest(".port-dot");
      if (!dot || !this.el.portTooltip) return;
      const name = dot.dataset.portName || "";
      const type = dot.dataset.portType || "tensor";
      const shape = dot.dataset.portShape || "";
      const dir = dot.dataset.portDir === "in" ? t("tooltip.port_in") : t("tooltip.port_out");
      this.el.portTooltip.innerHTML = `<strong>${escapeHtml(name)}</strong> · ${escapeHtml(dir)} <span class="mono">(${escapeHtml(type)}${shape ? ` · ${escapeHtml(shape)}` : ""})</span>`;
      const r = dot.getBoundingClientRect();
      this.el.portTooltip.hidden = false;
      const tipW = this.el.portTooltip.offsetWidth || 220;
      const tipH = this.el.portTooltip.offsetHeight || 30;
      const left = Math.max(12, Math.min(window.innerWidth - tipW - 12, r.left + 16));
      const top = Math.max(60, r.top - tipH - 8);
      this.el.portTooltip.style.left = `${left}px`;
      this.el.portTooltip.style.top = `${top}px`;
    });
    stage.addEventListener("pointerout", (e) => {
      if (e.target.closest(".port-dot") && this.el.portTooltip) {
        this.el.portTooltip.hidden = true;
      }
    });

    // HTML5 Drag & Drop from Left Node Palette
    stage.addEventListener("dragover", (e) => {
      e.preventDefault();
      e.dataTransfer.dropEffect = "copy";
    });
    stage.addEventListener("drop", (e) => {
      e.preventDefault();
      const nodeType = e.dataTransfer.getData("application/x-expertshell-node");
      if (!nodeType) return;
      const world = this.screenToWorld(e.clientX, e.clientY);
      const x = this.snapToGrid ? Math.round((world.x - 122) / this.gridStep) * this.gridStep : world.x - 122;
      const y = this.snapToGrid ? Math.round((world.y - 40) / this.gridStep) * this.gridStep : world.y - 40;
      this.cb.onAddNodeAt?.(nodeType, x, y);
    });

    // Right-click Context Menu (Native Popover + Cursor Anchor + Coordinate Fallback)
    stage.addEventListener("contextmenu", (e) => {
      if (e.target.closest(".canvas-toolbar, .minimap-card")) return;
      e.preventDefault();
      this._openContextMenuAt(e.clientX, e.clientY);
    });

    // Interactive Minimap Navigation
    if (this.el.minimapCanvas) {
      const navigateMini = (e) => {
        if (!this.minimapBounds) return;
        const rect = this.el.minimapCanvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        const { minX, minY, scale, offX, offY } = this.minimapBounds;
        const worldX = minX + (mx - offX) / scale;
        const worldY = minY + (my - offY) / scale;
        const stageRect = stage.getBoundingClientRect();
        this.panX = stageRect.width * 0.5 - worldX * this.zoom;
        this.panY = stageRect.height * 0.5 - worldY * this.zoom;
        this._applyTransform();
        this.renderMinimap();
      };
      this.el.minimapCanvas.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        this.minimapDragging = true;
        this.el.minimapCanvas.setPointerCapture(e.pointerId);
        navigateMini(e);
      });
      this.el.minimapCanvas.addEventListener("pointermove", (e) => {
        if (this.minimapDragging) navigateMini(e);
      });
      this.el.minimapCanvas.addEventListener("pointerup", () => {
        this.minimapDragging = false;
      });
    }

    // Resize observer to refresh minimap cleanly
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(() => this.renderMinimap()).observe(stage);
    }
  }

  _openContextMenuAt(clientX, clientY) {
    const popover = this.el.contextMenu;
    const anchor = this.el.menuAnchor;
    if (!popover || !anchor) return;

    this.contextWorldPos = this.screenToWorld(clientX, clientY);
    this.cb.onContextMenuOpening?.(this.contextWorldPos);

    if (window.CSS?.supports?.("anchor-name: --a")) {
      anchor.style.left = `${clientX}px`;
      anchor.style.top = `${clientY}px`;
      popover.style.removeProperty("left");
      popover.style.removeProperty("top");
      if (!("source" in (window.ToggleEvent?.prototype || {}))) {
        popover.style.setProperty("position-area", "block-end span-inline-end");
      }
    } else {
      const clampedX = Math.min(window.innerWidth - 260, Math.max(12, clientX));
      const clampedY = Math.min(window.innerHeight - 360, Math.max(60, clientY));
      popover.style.left = `${clampedX}px`;
      popover.style.top = `${clampedY}px`;
    }

    try {
      popover.showPopover({ source: anchor });
    } catch {
      popover.showPopover?.();
    }
  }

  _startNodeDrag(nodeId, card, e) {
    const node = (this.graph.nodes || []).find((n) => n.id === nodeId);
    if (!node) return;
    const pos = getNodePosition(node);
    this.draggingNode = {
      node,
      card,
      startX: e.clientX,
      startY: e.clientY,
      origX: pos.x,
      origY: pos.y,
      moved: false,
    };
    card.classList.add("is-dragging");
    this.el.stage.setPointerCapture(e.pointerId);
  }

  _startWiring(portDot, e) {
    const nodeId = portDot.dataset.nodeId;
    const portName = portDot.dataset.portName;
    const dir = portDot.dataset.portDir;
    const portType = portDot.dataset.portType || "tensor";
    const pt = this._getPortWorldCenter(nodeId, dir, portName);
    if (!pt) return;

    this.wiring = {
      fromNode: nodeId,
      fromPort: portName,
      direction: dir,
      portType,
      startX: pt.x,
      startY: pt.y,
      curX: pt.x,
      curY: pt.y,
    };
    this.el.stage.classList.add("is-wiring");
    this._highlightCompatiblePorts(this.wiring);
    this._showHint(t("canvas.wiring_hint"));
    this._renderGhostWire();
    this.el.stage.setPointerCapture(e.pointerId);
  }

  _finishWiring(e) {
    const wiring = this.wiring;
    this._cancelWiring();

    // Release capture temporarily to hit-test element underneath cursor
    const targetEl = document.elementFromPoint(e.clientX, e.clientY);
    const targetDot = targetEl?.closest?.(".port-dot");
    if (!targetDot) return;

    const targetNode = targetDot.dataset.nodeId;
    const targetPort = targetDot.dataset.portName;
    const targetDir = targetDot.dataset.portDir;
    const targetType = targetDot.dataset.portType;

    if (targetNode === wiring.fromNode) return;
    if (targetDir === wiring.direction) return;
    if (!this._portsCompatible(wiring.portType, targetType)) {
      this.cb.onToast?.(t("toast.port_mismatch", { a: wiring.portType, b: targetType }), "error");
      return;
    }

    const fromNode = wiring.direction === "out" ? wiring.fromNode : targetNode;
    const fromPort = wiring.direction === "out" ? wiring.fromPort : targetPort;
    const toNode = wiring.direction === "out" ? targetNode : wiring.fromNode;
    const toPort = wiring.direction === "out" ? targetPort : wiring.fromPort;
    this.cb.onConnectPorts?.({ fromNode, fromPort, toNode, toPort });
  }

  _cancelWiring() {
    this.wiring = null;
    this.el.stage.classList.remove("is-wiring");
    this._highlightCompatiblePorts(null);
    this._renderGhostWire();
    this._showHint("");
  }

  _isTypingTarget(el) {
    if (!el) return false;
    const tag = el.tagName?.toLowerCase();
    return tag === "input" || tag === "textarea" || tag === "select" || el.isContentEditable;
  }
}
