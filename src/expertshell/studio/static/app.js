/**
 * Expert Studio · Main Application Orchestrator
 * Connects HTTP/SSE Studio backend, Undo/Redo history stack, debounced live
 * validation, Agent external hot-sync, template/spec loading, JSON contract
 * modal, and background ONNX training monitor.
 */

import { initThemeSwitcher, initDialogEnhancements, closeDialogSmooth } from "./theme.js";
import {
  t,
  getLang,
  setLang,
  onLangChange,
  applyStaticI18n,
  localizeCategory,
  localizeNodeDef,
  localizeTemporal,
} from "./i18n.js";
import {
  StudioCanvas,
  CATEGORY_COLORS,
  buildEdgeObject,
  detectEdgeStyle,
  formatParamsCount,
  getEdgeEndpoints,
  getNodePosition,
  setNodePosition,
} from "./canvas.js";
import { StudioInspector } from "./inspector.js";

const MAX_HISTORY = 60;

function deepClone(obj) {
  return JSON.parse(JSON.stringify(obj));
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.ok === false) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

class ExpertStudioApp {
  constructor() {
    this.catalog = { categories: [], nodes: [] };
    this.templates = { graphs: [], blueprints: [] };
    this.graph = { schema_version: 2, name: "studio_graph", nodes: [], edges: [] };
    this.validation = null;
    this.compiled = null;
    this.lastSavedSha = null;
    this.dirty = false;
    this.lastParamCount = null;
    this.edgeStyle = "source_target";

    this.history = [];
    this.historyIndex = -1;
    this.validateTimer = null;
    this.pollJobTimer = null;
    this.activeJobId = null;
    this.eventSource = null;
    this.activeContractTab = "graph";

    this.dom = this._collectDom();
    this.canvas = new StudioCanvas(
      {
        stage: this.dom.canvasStage,
        world: this.dom.canvasWorld,
        nodesLayer: this.dom.nodesLayer,
        edgesGroup: this.dom.edgesGroup,
        ghostEdgeGroup: this.dom.ghostEdgeGroup,
        pulsesGroup: this.dom.pulsesGroup,
        zoomLabel: this.dom.btnZoomReset,
        hint: this.dom.canvasHint,
        emptyState: this.dom.canvasEmpty,
        portTooltip: this.dom.portTooltip,
        minimapCanvas: this.dom.minimapCanvas,
        minimapStats: this.dom.minimapStats,
        contextMenu: this.dom.contextMenu,
        menuAnchor: this.dom.menuAnchor,
      },
      {
        onSelectionChange: (sel) => {
          this.inspector.updateState({
            graph: this.graph,
            validation: this.validation,
            compiled: this.compiled,
            selection: sel,
          });
        },
        onGraphMutated: ({ commitHistory = true, validate = true } = {}) => {
          this.markDirty();
          if (commitHistory) this.pushHistory();
          if (validate) this.scheduleValidate();
        },
        onConnectPorts: (conn) => this.connectPorts(conn),
        onDeleteEdge: (edgeId) => this.deleteEdge(edgeId),
        onAddNodeAt: (type, x, y) => this.addNode(type, x, y),
        onContextMenuOpening: () => this.renderContextMenuList(),
        onToast: (msg, kind) => this.showToast(msg, kind),
      }
    );

    this.inspector = new StudioInspector(
      {
        tabProps: this.dom.tabProps,
        tabRuntime: this.dom.tabRuntime,
        panelProps: this.dom.panelProps,
        panelRuntime: this.dom.panelRuntime,
        propsContent: this.dom.propsContent,
        trainLiveDot: this.dom.trainLiveDot,
        trainStatusChip: this.dom.trainStatusChip,
        trainProgressTrack: this.dom.trainProgressTrack,
        trainProgressFill: this.dom.trainProgressFill,
        trainEpochText: this.dom.trainEpochText,
        trainPctText: this.dom.trainPctText,
        lossChartGrid: this.dom.lossChartGrid,
        lossLineTrain: this.dom.lossLineTrain,
        lossLineVal: this.dom.lossLineVal,
        lossTrainVal: this.dom.lossTrainVal,
        lossValVal: this.dom.lossValVal,
        benchP50: this.dom.benchP50,
        benchHz: this.dom.benchHz,
        benchMetric: this.dom.benchMetric,
        artifactRow: this.dom.artifactRow,
        artifactDirText: this.dom.artifactDirText,
        btnCopyArtifact: this.dom.btnCopyArtifact,
        trainErrorBanner: this.dom.trainErrorBanner,
        probeLatencyPill: this.dom.probeLatencyPill,
        btnProbeStep: this.dom.btnProbeStep,
        btnProbeRun: this.dom.btnProbeRun,
        btnProbeReset: this.dom.btnProbeReset,
        probeTempSlider: this.dom.probeTempSlider,
        probeTempVal: this.dom.probeTempVal,
        probeCustomWrap: this.dom.probeCustomWrap,
        probeCustomInput: this.dom.probeCustomInput,
        probeMaskSection: this.dom.probeMaskSection,
        probeMaskChips: this.dom.probeMaskChips,
        btnMaskAll: this.dom.btnMaskAll,
        probeOutputs: this.dom.probeOutputs,
      },
      {
        onNodeParamChange: (nodeId, { commitHistory, validate }) => {
          this.markDirty();
          this.canvas.render();
          if (commitHistory) this.pushHistory();
          if (validate) this.scheduleValidate();
        },
        onGraphMetaChange: (commitHistory) => {
          this.markDirty();
          this.updateTopBarTitle();
          if (commitHistory) this.pushHistory();
        },
        onDuplicateNode: (nodeId) => this.duplicateNode(nodeId),
        onDeleteNode: (nodeId) => this.deleteNode(nodeId),
        onDeleteEdge: (edgeId) => this.deleteEdge(edgeId),
        onFocusNode: (nodeId) => this.canvas.focusNode(nodeId),
        onRunProbe: (payload) => this.runLiveProbe(payload),
        onToast: (msg, kind) => this.showToast(msg, kind),
      }
    );
  }

  _collectDom() {
    const $ = (id) => document.getElementById(id);
    return {
      appVersion: $("app-version"),
      templateSelect: $("template-select"),
      graphNameDisplay: $("graph-name-display"),
      dirtyDot: $("dirty-dot"),
      telemetryStatusBtn: $("telemetry-status-btn"),
      validationDot: $("validation-dot"),
      validationLabel: $("validation-label"),
      telemetryInputDim: $("telemetry-input-dim"),
      telemetryParamsWrap: $("telemetry-params-wrap"),
      telemetryParams: $("telemetry-params"),
      telemetryTemporal: $("telemetry-temporal"),
      agentSyncPill: $("agent-sync-pill"),
      agentSyncText: $("agent-sync-text"),
      btnUndo: $("btn-undo"),
      btnRedo: $("btn-redo"),
      btnOpenContract: $("btn-open-contract"),
      btnSave: $("btn-save"),
      btnOpenTrain: $("btn-open-train"),
      langSwitcher: $("lang-switcher"),
      themeSwitcher: $("theme-switcher"),

      paletteDrawer: $("palette-drawer"),
      inspectorDrawer: $("inspector-drawer"),
      btnCollapseLeft: $("btn-collapse-left"),
      btnCollapseRight: $("btn-collapse-right"),
      btnExpandLeft: $("btn-expand-left"),
      btnExpandRight: $("btn-expand-right"),
      catalogCount: $("catalog-count"),
      paletteSearch: $("palette-search"),
      paletteList: $("palette-list"),
      btnImportSpec: $("btn-import-spec"),

      canvasStage: $("canvas-stage"),
      canvasWorld: $("canvas-world"),
      edgesGroup: $("edges-group"),
      ghostEdgeGroup: $("ghost-edge-group"),
      pulsesGroup: $("pulses-group"),
      nodesLayer: $("nodes-layer"),
      canvasHint: $("canvas-hint"),
      canvasEmpty: $("canvas-empty"),
      portTooltip: $("port-tooltip"),
      btnZoomOut: $("btn-zoom-out"),
      btnZoomReset: $("btn-zoom-reset"),
      btnZoomIn: $("btn-zoom-in"),
      btnFitView: $("btn-fit-view"),
      btnAutoLayout: $("btn-auto-layout"),
      btnSnapToggle: $("btn-snap-toggle"),
      btnAddMenuTrigger: $("btn-add-menu-trigger"),
      minimapCanvas: $("minimap-canvas"),
      minimapStats: $("minimap-stats"),
      contextMenu: $("canvas-context-menu"),
      menuAnchor: $("canvas-menu-anchor"),
      contextMenuSearch: $("context-menu-search"),
      contextMenuList: $("context-menu-list"),
      ctxDeleteBtn: $("ctx-delete-btn"),

      tabProps: $("tab-props"),
      tabRuntime: $("tab-runtime"),
      panelProps: $("panel-props"),
      panelRuntime: $("panel-runtime"),
      propsContent: $("inspector-props-content"),
      trainLiveDot: $("train-live-dot"),
      trainStatusChip: $("train-status-chip"),
      trainProgressTrack: $("train-progress-track"),
      trainProgressFill: $("train-progress-fill"),
      trainEpochText: $("train-epoch-text"),
      trainPctText: $("train-pct-text"),
      lossChartGrid: $("loss-chart-grid"),
      lossLineTrain: $("loss-line-train"),
      lossLineVal: $("loss-line-val"),
      lossTrainVal: $("loss-train-val"),
      lossValVal: $("loss-val-val"),
      benchP50: $("bench-p50"),
      benchHz: $("bench-hz"),
      benchMetric: $("bench-metric"),
      artifactRow: $("artifact-row"),
      artifactDirText: $("artifact-dir-text"),
      btnCopyArtifact: $("btn-copy-artifact"),
      trainErrorBanner: $("train-error-banner"),
      btnRuntimeTrain: $("btn-runtime-train"),
      btnExportBlueprint: $("btn-export-blueprint"),

      probeLatencyPill: $("probe-latency-pill"),
      btnProbeStep: $("btn-probe-step"),
      btnProbeRun: $("btn-probe-run"),
      btnProbeReset: $("btn-probe-reset"),
      probeTempSlider: $("probe-temp-slider"),
      probeTempVal: $("probe-temp-val"),
      probeCustomWrap: $("probe-custom-wrap"),
      probeCustomInput: $("probe-custom-input"),
      probeMaskSection: $("probe-mask-section"),
      probeMaskChips: $("probe-mask-chips"),
      btnMaskAll: $("btn-mask-all"),
      probeOutputs: $("probe-outputs"),

      contractDialog: $("contract-dialog"),
      contractEditor: $("contract-editor"),
      contractMetaHint: $("contract-meta-hint"),
      contractError: $("contract-error"),
      btnContractFormat: $("btn-contract-format"),
      btnContractCopy: $("btn-contract-copy"),
      btnContractApply: $("btn-contract-apply"),

      trainDialog: $("train-dialog"),
      trainUseSynthetic: $("train-use-synthetic"),
      fieldSyntheticSamples: $("field-synthetic-samples"),
      trainSyntheticSamples: $("train-synthetic-samples"),
      trainEpochs: $("train-epochs"),
      fieldDataPath: $("field-data-path"),
      trainDataPath: $("train-data-path"),
      trainOutDir: $("train-out-dir"),
      trainFormError: $("train-form-error"),
      btnStartTrain: $("btn-start-train"),

      importSpecDialog: $("import-spec-dialog"),
      importFileInput: $("import-file-input"),
      importDropzone: $("import-dropzone"),
      btnBrowseImportFile: $("btn-browse-import-file"),
      importFilePreview: $("import-file-preview"),
      importFileName: $("import-file-name"),
      importFileKind: $("import-file-kind"),
      importFileMeta: $("import-file-meta"),
      btnChangeImportFile: $("btn-change-import-file"),
      importPasteDetails: $("import-paste-details"),
      importSpecTextarea: $("import-spec-textarea"),
      importSpecError: $("import-spec-error"),
      btnConfirmImportSpec: $("btn-confirm-import-spec"),

      toastStack: $("toast-stack"),
    };
  }

  async init() {
    this.pendingImportData = null;
    this.pendingImportMeta = null;

    this._initLangSwitcher();
    initThemeSwitcher(this.dom.themeSwitcher, () => {
      // Repaint minimap when color scheme flips
      this.canvas.renderMinimap();
    });
    initDialogEnhancements();
    this._bindUiEvents();
    this._connectSse();

    try {
      const [health, catalog, templates, activeGraph] = await Promise.all([
        apiJson("/api/health").catch(() => null),
        apiJson("/api/catalog"),
        apiJson("/api/templates").catch(() => ({ graphs: [], blueprints: [] })),
        apiJson("/api/graph"),
      ]);

      if (health?.version && this.dom.appVersion) {
        this.dom.appVersion.textContent = `v${health.version.split(".")[0]}`;
      }

      this.catalog = {
        categories: catalog.categories || [],
        nodes: catalog.nodes || [],
      };
      this.canvas.setCatalog(this.catalog);
      this.inspector.setCatalog(this.catalog);
      this.renderPalette();

      this.templates = {
        graphs: templates.graphs || [],
        blueprints: templates.blueprints || [],
      };
      this.renderTemplatePicker();

      this.loadGraphPayload(activeGraph, { resetHistory: true, fit: true });
    } catch (err) {
      this.showToast(`连接 Studio 后端失败：${err.message}`, "error");
    }
  }

  /* ========================================================================
     Graph Loading, Validation, Save & History
     ======================================================================== */

  loadGraphPayload(payload, { resetHistory = false, fit = false, preserveSelection = false } = {}) {
    this.graph = deepClone(payload.graph || { schema_version: 2, name: "studio_graph", nodes: [], edges: [] });
    if (!Array.isArray(this.graph.nodes)) this.graph.nodes = [];
    if (!Array.isArray(this.graph.edges)) this.graph.edges = [];
    this.edgeStyle = detectEdgeStyle(this.graph);
    this.validation = payload.validation || null;
    this.compiled = payload.compiled || null;
    if (payload.sha256) this.lastSavedSha = payload.sha256;
    this.dirty = false;

    const allAtOrigin = this.graph.nodes.length > 1 && this.graph.nodes.every((n) => {
      const p = getNodePosition(n);
      return p.x === 0 && p.y === 0;
    });

    this.updateTopBarTitle();
    this.updateTelemetry();
    this.canvas.setData({
      graph: this.graph,
      validation: this.validation,
      compiled: this.compiled,
      preserveSelection,
    });
    if (allAtOrigin) {
      this.canvas.autoLayout();
    } else if (fit) {
      requestAnimationFrame(() => this.canvas.fitView());
    }

    this.inspector.updateState({
      graph: this.graph,
      validation: this.validation,
      compiled: this.compiled,
      selection: preserveSelection
        ? { type: this.canvas.selectedNodeId ? "node" : (this.canvas.selectedEdgeId ? "edge" : "none"), id: this.canvas.selectedNodeId || this.canvas.selectedEdgeId }
        : { type: "none", id: null },
    });

    if (resetHistory) {
      this.history = [deepClone(this.graph)];
      this.historyIndex = 0;
      this.updateUndoRedoButtons();
    }
  }

  _initLangSwitcher() {
    const syncButtons = (lang) => {
      if (!this.dom.langSwitcher) return;
      for (const btn of this.dom.langSwitcher.querySelectorAll(".lang-btn")) {
        const active = btn.dataset.lang === lang;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", String(active));
      }
    };

    const initial = getLang();
    document.documentElement.lang = initial === "en" ? "en" : "zh-CN";
    document.title = t("doc.title");
    applyStaticI18n();
    syncButtons(initial);

    if (this.dom.langSwitcher) {
      for (const btn of this.dom.langSwitcher.querySelectorAll(".lang-btn")) {
        btn.addEventListener("click", () => {
          const next = btn.dataset.lang;
          if (next === getLang()) return;
          setLang(next);
          this.showToast(t("toast.lang_switched"), "info");
        });
      }
    }

    onLangChange((lang) => {
      syncButtons(lang);
      this.updateTopBarTitle();
      this.updateTelemetry();
      this.renderPalette(this.dom.paletteSearch?.value || "");
      this.renderTemplatePicker();
      this.canvas.render();
      this.inspector.renderPropsPanel();
      if (this.inspector.lastProbeResult) {
        this.inspector.renderProbeResult(this.inspector.lastProbeResult);
      } else {
        this.inspector._renderLossChart();
      }
      if (this.dom.agentSyncPill.classList.contains("is-connected")) {
        this.dom.agentSyncText.textContent = t("sync.ready");
      }
    });
  }

  markDirty() {
    this.dirty = true;
    this.dom.dirtyDot.hidden = false;
  }

  updateTopBarTitle() {
    const fullName = this.graph?.name || t("graph.untitled");
    this.dom.graphNameDisplay.textContent = fullName;
    this.dom.graphNameDisplay.title = fullName;
    this.dom.dirtyDot.hidden = !this.dirty;
  }

  updateTelemetry() {
    const valid = Boolean(this.validation?.valid);
    const errors = this.validation?.errors || [];
    const warnings = this.validation?.warnings || [];

    this.dom.validationDot.className = `status-dot ${valid ? (warnings.length ? "is-warn" : "is-valid") : "is-error"}`;
    this.dom.validationLabel.textContent = valid
      ? (warnings.length ? t("telemetry.valid_warn", { n: warnings.length }) : t("telemetry.valid"))
      : t("telemetry.errors", { n: errors.length });

    const spec = this.compiled?.spec;
    const summary = this.validation?.summary || {};
    const inputDim = spec?.input_dim ?? summary.input_dim;
    const v3Topo = spec?.metadata?.v3_topology || null;
    const paramCount = spec?.param_count ?? summary.param_count;
    const activeParams = v3Topo?.est_active_params != null ? Number(v3Topo.est_active_params) : null;
    const isSparseMoe = activeParams != null && paramCount != null && activeParams < Number(paramCount);
    const temporalMode = spec?.temporal?.mode ?? summary.temporal_mode ?? "none";

    this.dom.telemetryInputDim.textContent = inputDim != null ? String(inputDim) : "—";
    this.dom.telemetryTemporal.textContent = localizeTemporal(temporalMode);

    const formattedParams = isSparseMoe
      ? `${formatParamsCount(paramCount)} / ${formatParamsCount(activeParams)}${t("insp.active_params")}`
      : formatParamsCount(paramCount);
    this.dom.telemetryParams.textContent = formattedParams;
    if (this.dom.telemetryParamsWrap) {
      this.dom.telemetryParamsWrap.title = isSparseMoe
        ? `${Number(paramCount).toLocaleString()} total / ${Number(activeParams).toLocaleString()} active`
        : (paramCount != null ? `${Number(paramCount).toLocaleString()} params` : "");
    }
    if (paramCount != null && paramCount !== this.lastParamCount) {
      this.lastParamCount = paramCount;
      this.dom.telemetryParamsWrap.classList.remove("is-flash");
      void this.dom.telemetryParamsWrap.offsetWidth;
      this.dom.telemetryParamsWrap.classList.add("is-flash");
    }
  }

  pushHistory() {
    const snap = deepClone(this.graph);
    this.history = this.history.slice(0, this.historyIndex + 1);
    this.history.push(snap);
    if (this.history.length > MAX_HISTORY) {
      this.history.shift();
    }
    this.historyIndex = this.history.length - 1;
    this.updateUndoRedoButtons();
  }

  undo() {
    if (this.historyIndex <= 0) return;
    this.historyIndex -= 1;
    this.graph = deepClone(this.history[this.historyIndex]);
    this.markDirty();
    this.canvas.setData({ graph: this.graph, validation: this.validation, compiled: this.compiled, preserveSelection: true });
    this.inspector.updateState({ graph: this.graph, validation: this.validation, compiled: this.compiled });
    this.updateTopBarTitle();
    this.updateUndoRedoButtons();
    this.scheduleValidate(40);
  }

  redo() {
    if (this.historyIndex >= this.history.length - 1) return;
    this.historyIndex += 1;
    this.graph = deepClone(this.history[this.historyIndex]);
    this.markDirty();
    this.canvas.setData({ graph: this.graph, validation: this.validation, compiled: this.compiled, preserveSelection: true });
    this.inspector.updateState({ graph: this.graph, validation: this.validation, compiled: this.compiled });
    this.updateTopBarTitle();
    this.updateUndoRedoButtons();
    this.scheduleValidate(40);
  }

  updateUndoRedoButtons() {
    this.dom.btnUndo.disabled = this.historyIndex <= 0;
    this.dom.btnRedo.disabled = this.historyIndex >= this.history.length - 1;
  }

  scheduleValidate(delayMs = 120) {
    clearTimeout(this.validateTimer);
    this.validateTimer = setTimeout(() => this.validateNow(), delayMs);
  }

  async validateNow() {
    try {
      const res = await apiJson("/api/graph/validate", {
        method: "POST",
        body: JSON.stringify({ graph: this.graph }),
      });
      this.validation = res.validation || { valid: res.valid, errors: res.errors || [], warnings: res.warnings || [], port_shapes: res.port_shapes || {}, summary: res.summary || {} };
      this.compiled = res.compiled || null;
      this.updateTelemetry();
      this.canvas.setData({ graph: this.graph, validation: this.validation, compiled: this.compiled, preserveSelection: true });
      this.inspector.updateState({ graph: this.graph, validation: this.validation, compiled: this.compiled });
    } catch (err) {
      this.dom.validationDot.className = "status-dot is-error";
      this.dom.validationLabel.textContent = "校验异常";
    }
  }

  async saveGraph() {
    try {
      const res = await apiJson("/api/graph", {
        method: "PUT",
        body: JSON.stringify({ graph: this.graph }),
      });
      this.lastSavedSha = res.sha256 || this.lastSavedSha;
      this.validation = res.validation || this.validation;
      this.compiled = res.compiled || this.compiled;
      this.dirty = false;
      this.updateTopBarTitle();
      this.updateTelemetry();
      this.canvas.setData({ graph: this.graph, validation: this.validation, compiled: this.compiled, preserveSelection: true });
      this.showToast("已保存计算图到工作区", "success");
    } catch (err) {
      this.showToast(`保存失败：${err.message}`, "error");
    }
  }

  /* ========================================================================
     Node & Edge Editing Operations
     ======================================================================== */

  _generateUniqueId(prefix) {
    const used = new Set((this.graph.nodes || []).map((n) => n.id));
    let i = 1;
    while (used.has(`${prefix}_${i}`)) i += 1;
    return `${prefix}_${i}`;
  }

  addNode(nodeType, x = null, y = null) {
    const def = this.canvas.getNodeDef(nodeType);
    const center = this.canvas.getViewportCenterWorld();
    const jitter = ((this.graph.nodes?.length || 0) % 5) * 20;
    const nx = x ?? Math.round((center.x + jitter) / 16) * 16;
    const ny = y ?? Math.round((center.y + jitter) / 16) * 16;

    const idPrefix = String(nodeType).replace(/[^a-zA-Z0-9_]+/g, "_");
    const node = {
      id: this._generateUniqueId(idPrefix),
      type: nodeType,
      title: def.title || nodeType,
      params: deepClone(def.default_params || {}),
    };

    // Match position convention of existing nodes
    const sample = (this.graph.nodes || [])[0];
    if (sample?.position && typeof sample.position === "object") {
      node.position = { x: nx, y: ny };
    } else if (Array.isArray(sample?.pos)) {
      node.pos = [nx, ny];
    } else {
      node.x = nx;
      node.y = ny;
    }

    this.graph.nodes.push(node);
    this.markDirty();
    this.pushHistory();
    this.canvas.setData({ graph: this.graph, validation: this.validation, compiled: this.compiled, preserveSelection: false });
    this.canvas.selectNode(node.id);
    this.scheduleValidate(60);
  }

  duplicateNode(nodeId) {
    const orig = (this.graph.nodes || []).find((n) => n.id === nodeId);
    if (!orig) return;
    const copy = deepClone(orig);
    copy.id = this._generateUniqueId(String(orig.type).replace(/[^a-zA-Z0-9_]+/g, "_"));
    const pos = getNodePosition(orig);
    setNodePosition(copy, pos.x + 36, pos.y + 36);
    this.graph.nodes.push(copy);
    this.markDirty();
    this.pushHistory();
    this.canvas.setData({ graph: this.graph, validation: this.validation, compiled: this.compiled, preserveSelection: false });
    this.canvas.selectNode(copy.id);
    this.scheduleValidate(60);
  }

  deleteNode(nodeId) {
    this.graph.nodes = (this.graph.nodes || []).filter((n) => n.id !== nodeId);
    this.graph.edges = (this.graph.edges || []).filter((e) => {
      const ep = getEdgeEndpoints(e);
      return ep.fromNode !== nodeId && ep.toNode !== nodeId;
    });
    this.markDirty();
    this.pushHistory();
    this.canvas.clearSelection({ notify: true });
    this.canvas.setData({ graph: this.graph, validation: this.validation, compiled: this.compiled, preserveSelection: false });
    this.scheduleValidate(60);
  }

  connectPorts({ fromNode, fromPort, toNode, toPort }) {
    const exists = (this.graph.edges || []).some((e) => {
      const ep = getEdgeEndpoints(e);
      return ep.fromNode === fromNode && ep.fromPort === fromPort && ep.toNode === toNode && ep.toPort === toPort;
    });
    if (exists) return;

    const edgeId = `e_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
    const edgeObj = buildEdgeObject(this.edgeStyle, edgeId, fromNode, fromPort, toNode, toPort);
    this.graph.edges.push(edgeObj);
    this.markDirty();
    this.pushHistory();
    this.canvas.setData({ graph: this.graph, validation: this.validation, compiled: this.compiled, preserveSelection: true });
    this.scheduleValidate(60);
  }

  deleteEdge(edgeId) {
    const before = (this.graph.edges || []).length;
    this.graph.edges = (this.graph.edges || []).filter((e) => getEdgeEndpoints(e).id !== edgeId);
    if (this.graph.edges.length === before) return;
    this.markDirty();
    this.pushHistory();
    this.canvas.clearSelection({ notify: true });
    this.canvas.setData({ graph: this.graph, validation: this.validation, compiled: this.compiled, preserveSelection: false });
    this.scheduleValidate(60);
  }

  /* ========================================================================
     Left Palette, Context Menu & Template Picker
     ======================================================================== */

  renderPalette(filter = "") {
    const q = filter.trim().toLowerCase();
    const list = this.dom.paletteList;
    if (!list) return;
    list.innerHTML = "";

    const nodes = this.catalog.nodes || [];
    if (this.dom.catalogCount) this.dom.catalogCount.textContent = String(nodes.length);

    const catOrder = (this.catalog.categories || []).map((c) => c.id);
    const catTitles = new Map(
      (this.catalog.categories || []).map((c) => [c.id, localizeCategory(c.id, c.label || c.title || c.id)])
    );

    const grouped = new Map();
    for (const n of nodes) {
      const loc = localizeNodeDef(n);
      if (q) {
        const hay = `${loc.title || ""} ${loc.description || ""} ${n.title || ""} ${n.type || ""} ${n.description || ""} ${n.category || ""}`.toLowerCase();
        if (!hay.includes(q)) continue;
      }
      const cat = n.category || "other";
      if (!grouped.has(cat)) grouped.set(cat, []);
      grouped.get(cat).push({ def: n, loc });
    }

    const keys = Array.from(grouped.keys()).sort((a, b) => {
      const ia = catOrder.indexOf(a);
      const ib = catOrder.indexOf(b);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });

    if (!keys.length) {
      list.innerHTML = `<p class="muted-empty">${escapeHtml(t("palette.empty", { q: filter }))}</p>`;
      return;
    }

    for (const cat of keys) {
      const color = CATEGORY_COLORS[String(cat).toLowerCase()] || "var(--primary)";
      const section = document.createElement("div");
      section.className = "palette-category";
      section.innerHTML = `
        <h3 class="palette-category__header">
          <span class="palette-category__dot" style="background:${color}"></span>
          <span>${escapeHtml(catTitles.get(cat) || localizeCategory(cat))}</span>
        </h3>
        <div class="palette-items"></div>
      `;
      const itemsEl = section.querySelector(".palette-items");
      for (const { def: nodeDef, loc } of grouped.get(cat)) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "palette-item";
        btn.draggable = true;
        btn.title = loc.description ? `${loc.title || nodeDef.type} (${nodeDef.type}) — ${loc.description}` : `${loc.title || nodeDef.type} (${nodeDef.type})`;
        btn.innerHTML = `
          <span class="palette-item__accent" style="background:${color}"></span>
          <span class="palette-item__body">
            <span class="palette-item__title">
              <span class="palette-item__title-text">${escapeHtml(loc.title || nodeDef.type)}</span>
            </span>
            ${loc.description ? `<span class="palette-item__desc">${escapeHtml(loc.description)}</span>` : ""}
          </span>
        `;
        btn.addEventListener("click", () => this.addNode(nodeDef.type));
        btn.addEventListener("dragstart", (e) => {
          e.dataTransfer.setData("application/x-expertshell-node", nodeDef.type);
          e.dataTransfer.effectAllowed = "copy";
        });
        itemsEl.appendChild(btn);
      }
      list.appendChild(section);
    }
  }

  renderContextMenuList(filter = "") {
    const q = filter.trim().toLowerCase();
    const list = this.dom.contextMenuList;
    if (!list) return;
    list.innerHTML = "";

    const hasSel = Boolean(this.canvas.selectedNodeId || this.canvas.selectedEdgeId);
    if (this.dom.ctxDeleteBtn) this.dom.ctxDeleteBtn.hidden = !hasSel;

    const nodes = (this.catalog.nodes || []).filter((n) => {
      if (!q) return true;
      const loc = localizeNodeDef(n);
      return `${loc.title || ""} ${n.title || ""} ${n.type || ""} ${n.category || ""}`.toLowerCase().includes(q);
    });

    for (const nodeDef of nodes) {
      const loc = localizeNodeDef(nodeDef);
      const color = CATEGORY_COLORS[String(nodeDef.category || "").toLowerCase()] || "var(--primary)";
      const item = document.createElement("button");
      item.type = "button";
      item.className = "context-menu__item";
      item.setAttribute("role", "menuitem");
      item.title = `${loc.title || nodeDef.type} (${nodeDef.type})`;
      item.innerHTML = `
        <span class="context-menu__item-main">
          <span class="context-menu__dot" style="background:${color}"></span>
          <span class="context-menu__item-label">${escapeHtml(loc.title || nodeDef.type)}</span>
        </span>
        <span class="palette-item__type">${escapeHtml(localizeCategory(nodeDef.category))}</span>
      `;
      item.addEventListener("click", () => {
        const pt = this.canvas.contextWorldPos || this.canvas.getViewportCenterWorld();
        this.addNode(nodeDef.type, pt.x, pt.y);
        this.dom.contextMenu.hidePopover?.();
      });
      list.appendChild(item);
    }
  }

  renderTemplatePicker() {
    const sel = this.dom.templateSelect;
    if (!sel) return;
    sel.innerHTML = `<option value="">${escapeHtml(t("tpl.placeholder"))}</option>`;

    if (this.templates.graphs.length) {
      const og = document.createElement("optgroup");
      og.label = t("tpl.group.graphs");
      for (const g of this.templates.graphs) {
        const opt = document.createElement("option");
        opt.value = `graph:${g.id}`;
        const label = g.name || g.id;
        opt.textContent = label;
        opt.title = g.description ? `${label} — ${g.description}` : label;
        og.appendChild(opt);
      }
      sel.appendChild(og);
    }

    if (this.templates.blueprints.length) {
      const ob = document.createElement("optgroup");
      ob.label = t("tpl.group.blueprints");
      for (const b of this.templates.blueprints) {
        const opt = document.createElement("option");
        opt.value = `blueprint:${b.id}`;
        const label = b.name || b.id;
        opt.textContent = label;
        opt.title = b.description ? `${label} — ${b.description}` : label;
        ob.appendChild(opt);
      }
      sel.appendChild(ob);
    }
  }

  async applyTemplateSelection(val) {
    if (!val) return;
    const [kind, id] = val.split(":");
    this.dom.templateSelect.value = "";
    try {
      if (kind === "graph") {
        const tpl = this.templates.graphs.find((g) => g.id === id);
        if (!tpl?.graph) return;
        const validated = await apiJson("/api/graph/validate", {
          method: "POST",
          body: JSON.stringify({ graph: tpl.graph }),
        });
        this.loadGraphPayload({ graph: tpl.graph, validation: validated.validation, compiled: validated.compiled }, { resetHistory: true, fit: true });
        this.markDirty();
        this.showToast(`已载入模板：${tpl.name || id}`, "success");
      } else if (kind === "blueprint") {
        const bp = this.templates.blueprints.find((b) => b.id === id);
        if (!bp) return;
        if (bp.graph) {
          const validated = await apiJson("/api/graph/validate", {
            method: "POST",
            body: JSON.stringify({ graph: bp.graph }),
          });
          this.loadGraphPayload({ graph: bp.graph, validation: validated.validation, compiled: validated.compiled }, { resetHistory: true, fit: true });
        } else {
          const converted = await apiJson("/api/graph/from-spec", {
            method: "POST",
            body: JSON.stringify({ spec: bp.spec, name: bp.name }),
          });
          this.loadGraphPayload(converted, { resetHistory: true, fit: true });
        }
        this.markDirty();
        this.showToast(`已载入蓝图：${bp.name || id}`, "success");
      }
    } catch (err) {
      this.showToast(`载入模板失败：${err.message}`, "error");
    }
  }

  /* ========================================================================
     SSE Real-Time Agent Sync & Background Training Events
     ======================================================================== */

  _connectSse() {
    if (this.eventSource) {
      this.eventSource.close();
    }
    const es = new EventSource("/api/events");
    this.eventSource = es;

    es.addEventListener("connected", () => {
      this.dom.agentSyncPill.classList.add("is-connected");
      this.dom.agentSyncText.textContent = t("sync.ready");
    });

    es.addEventListener("graph_external_change", (ev) => {
      try {
        const data = JSON.parse(ev.data);
        if (data.sha256 && data.sha256 === this.lastSavedSha) return;
        this.loadGraphPayload(data, { resetHistory: false, fit: false, preserveSelection: true });
        this.pushHistory();

        // Trigger Google Blue ripple pulse on Agent sync pill
        this.dom.agentSyncPill.classList.remove("is-syncing");
        void this.dom.agentSyncPill.offsetWidth;
        this.dom.agentSyncPill.classList.add("is-syncing");
        this.dom.agentSyncText.textContent = t("sync.synced");
        setTimeout(() => {
          this.dom.agentSyncPill.classList.remove("is-syncing");
          this.dom.agentSyncText.textContent = t("sync.ready");
        }, 2600);

        this.canvas.triggerSignalPulse("var(--primary)");
        this.showToast(t("toast.agent_synced"), "info");
      } catch {
        // Ignore malformed frame
      }
    });

    es.addEventListener("train_started", (ev) => {
      try {
        const data = JSON.parse(ev.data);
        this.inspector.resetTrainingHistory();
        this.inspector.setTrainingState(data);
      } catch {}
    });

    es.addEventListener("train_progress", (ev) => {
      try {
        const data = JSON.parse(ev.data);
        this.inspector.setTrainingState(data);
      } catch {}
    });

    es.addEventListener("train_complete", (ev) => {
      try {
        const data = JSON.parse(ev.data);
        this.stopJobPolling();
        this.inspector.setTrainingState(data);
        this.canvas.triggerSignalPulse("var(--success)");
        this.showToast("训练完成，ONNX 产物已导出并就绪，可立即探针推理！", "success");
      } catch {}
    });

    const handleTrainErr = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        this.stopJobPolling();
        this.inspector.setTrainingState({ ...data, status: "failed" });
        this.showToast(`训练失败：${data.error || "未知错误"}`, "error");
      } catch {}
    };
    es.addEventListener("train_failed", handleTrainErr);
    es.addEventListener("train_error", handleTrainErr);

    es.onerror = () => {
      this.dom.agentSyncPill.classList.remove("is-connected");
      this.dom.agentSyncText.textContent = "等待重连…";
    };
  }

  /* ========================================================================
     Training, Export Blueprint & Live Probe API Calls
     ======================================================================== */

  async startTraining() {
    this.dom.trainFormError.hidden = true;
    const useSynthetic = this.dom.trainUseSynthetic.checked;
    const payload = {
      graph: this.graph,
      use_synthetic: useSynthetic,
      synthetic_samples: parseInt(this.dom.trainSyntheticSamples.value, 10) || 512,
      epochs: parseInt(this.dom.trainEpochs.value, 10) || 12,
      data_path: useSynthetic ? null : (this.dom.trainDataPath.value.trim() || null),
      out_dir: this.dom.trainOutDir.value.trim() || null,
    };

    try {
      this.dom.btnStartTrain.disabled = true;
      const res = await apiJson("/api/train", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      this.activeJobId = res.job_id;
      await closeDialogSmooth(this.dom.trainDialog);

      // Expand right inspector and switch to Runtime tab
      this._setDrawerCollapsed("right", false);
      this.inspector.switchTab("runtime");
      this.inspector.resetTrainingHistory();
      this.inspector.setTrainingState(res.job || { job_id: res.job_id, status: "queued", stage: "queued", progress: 0.02 });
      this.showToast(`训练任务已启动 (${res.job_id})`, "info");
      this._startJobPolling(res.job_id);
    } catch (err) {
      this.dom.trainFormError.textContent = err.message;
      this.dom.trainFormError.hidden = false;
    } finally {
      this.dom.btnStartTrain.disabled = false;
    }
  }

  _startJobPolling(jobId) {
    this.stopJobPolling();
    this.pollJobTimer = setInterval(async () => {
      try {
        const res = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
        const job = res.job || res;
        this.inspector.setTrainingState(job);
        if (job.status === "completed" || job.status === "failed") {
          this.stopJobPolling();
        }
      } catch {
        // Keep silent while SSE handles updates
      }
    }, 1500);
  }

  stopJobPolling() {
    if (this.pollJobTimer) {
      clearInterval(this.pollJobTimer);
      this.pollJobTimer = null;
    }
  }

  async exportBlueprint() {
    try {
      const res = await apiJson("/api/graph/export-blueprint", {
        method: "POST",
        body: JSON.stringify({ graph: this.graph, export_skeleton_onnx: true }),
      });
      const outPath = res.blueprint?.out_dir || res.graph_path || "artifacts/blueprints";
      this.showToast(`蓝图与骨架 ONNX 已导出：${outPath}`, "success");
    } catch (err) {
      this.showToast(`导出蓝图失败：${err.message}`, "error");
    }
  }

  async runLiveProbe(probeOpts) {
    try {
      const res = await apiJson("/api/probe", {
        method: "POST",
        body: JSON.stringify({
          graph: this.graph,
          ...probeOpts,
        }),
      });
      this.inspector.renderProbeResult(res);
      this.canvas.triggerSignalPulse();
    } catch (err) {
      this.inspector.stopContinuousProbe();
      this.showToast(`实时探针推理失败：${err.message}`, "error");
    }
  }

  /* ========================================================================
     Contract Modal & Import spec.json Modal
     ======================================================================== */

  openContractDialog(initialTab = "graph") {
    this.activeContractTab = initialTab;
    this._syncContractModalContent();
    this.dom.contractDialog.showModal();
  }

  _syncContractModalContent() {
    this.dom.contractError.hidden = true;
    for (const btn of this.dom.contractDialog.querySelectorAll("[data-contract-tab]")) {
      const active = btn.dataset.contractTab === this.activeContractTab;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    }

    const isGraph = this.activeContractTab === "graph";
    this.dom.contractEditor.readOnly = !isGraph;
    this.dom.btnContractApply.hidden = !isGraph;
    this.dom.btnContractFormat.hidden = !isGraph;

    if (this.activeContractTab === "graph") {
      this.dom.contractMetaHint.textContent = t("dialog.hint_graph");
      this.dom.contractEditor.value = JSON.stringify(this.graph, null, 2);
    } else if (this.activeContractTab === "spec") {
      this.dom.contractMetaHint.textContent = t("dialog.hint_spec");
      this.dom.contractEditor.value = this.compiled?.spec
        ? JSON.stringify(this.compiled.spec, null, 2)
        : t("dialog.spec_unavail");
    } else {
      this.dom.contractMetaHint.textContent = t("dialog.hint_dc");
      const dc = this.compiled?.data_contract || this.compiled?.spec?.data_contract || this.compiled;
      this.dom.contractEditor.value = dc
        ? JSON.stringify(dc, null, 2)
        : t("dialog.dc_unavail");
    }
  }

  async applyContractGraphJson() {
    this.dom.contractError.hidden = true;
    try {
      const parsed = JSON.parse(this.dom.contractEditor.value);
      if (!parsed || typeof parsed !== "object" || !Array.isArray(parsed.nodes)) {
        throw new Error("graph.json must contain a nodes array");
      }
      const validated = await apiJson("/api/graph/validate", {
        method: "POST",
        body: JSON.stringify({ graph: parsed }),
      });
      this.loadGraphPayload(
        { graph: parsed, validation: validated.validation, compiled: validated.compiled },
        { resetHistory: false, fit: false }
      );
      this.markDirty();
      this.pushHistory();
      await closeDialogSmooth(this.dom.contractDialog);
      this.showToast(t("toast.applied_json"), "success");
    } catch (err) {
      this.dom.contractError.textContent = err.message;
      this.dom.contractError.hidden = false;
    }
  }

  _resetImportModal() {
    this.pendingImportData = null;
    this.pendingImportMeta = null;
    this.dom.importSpecError.hidden = true;
    this.dom.importDropzone.hidden = false;
    this.dom.importFilePreview.hidden = true;
    if (this.dom.importFileInput) this.dom.importFileInput.value = "";
    if (this.dom.importSpecTextarea) this.dom.importSpecTextarea.value = "";
    if (this.dom.importPasteDetails) this.dom.importPasteDetails.open = false;
  }

  _detectJsonImportKind(parsed) {
    if (parsed && typeof parsed === "object" && Array.isArray(parsed.nodes)) {
      return "graph";
    }
    return "spec";
  }

  async _handleSelectedImportFile(file, { autoApply = false } = {}) {
    if (!file) return;
    this.dom.importSpecError.hidden = true;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      if (!parsed || typeof parsed !== "object") {
        throw new Error("Invalid JSON object");
      }
      const kind = this._detectJsonImportKind(parsed);
      const sizeKb = (file.size / 1024).toFixed(1);
      const fallbackName = file.name.replace(/\.graph\.json$/i, "").replace(/\.json$/i, "");

      this.pendingImportData = parsed;
      this.pendingImportMeta = { kind, fileName: file.name, fallbackName };

      if (autoApply) {
        await this._executeImportPayload(parsed, kind, fallbackName);
        return;
      }

      this.dom.importFileName.textContent = file.name;
      this.dom.importFileKind.textContent = kind === "graph"
        ? t("dialog.import_kind_graph")
        : t("dialog.import_kind_spec");
      this.dom.importFileMeta.textContent = kind === "graph"
        ? `${sizeKb} KB · ${(parsed.nodes || []).length} nodes · ${(parsed.edges || []).length} edges`
        : `${sizeKb} KB · input_dim=${parsed.input_dim ?? "?"} · arch=${parsed.arch || "auto"}`;
      this.dom.importDropzone.hidden = true;
      this.dom.importFilePreview.hidden = false;
    } catch (err) {
      this.pendingImportData = null;
      this.pendingImportMeta = null;
      if (autoApply) {
        this.showToast(`${file.name}: ${err.message}`, "error");
      } else {
        this.dom.importSpecError.textContent = `${file.name}: ${err.message}`;
        this.dom.importSpecError.hidden = false;
      }
    }
  }

  async _executeImportPayload(parsed, kind, fallbackName = "") {
    if (kind === "graph") {
      if (!parsed.name && fallbackName) parsed.name = fallbackName;
      const validated = await apiJson("/api/graph/validate", {
        method: "POST",
        body: JSON.stringify({ graph: parsed }),
      });
      this.loadGraphPayload(
        { graph: parsed, validation: validated.validation, compiled: validated.compiled },
        { resetHistory: true, fit: true }
      );
      this.markDirty();
      this.showToast(t("toast.imported_graph", { name: parsed.name || fallbackName || "graph.json" }), "success");
    } else {
      const res = await apiJson("/api/graph/from-spec", {
        method: "POST",
        body: JSON.stringify({ spec: parsed, name: parsed.name || fallbackName || undefined }),
      });
      this.loadGraphPayload(res, { resetHistory: true, fit: true });
      this.markDirty();
      this.showToast(t("toast.imported_spec", { name: parsed.name || fallbackName || "spec.json" }), "success");
    }
  }

  async confirmImportSpec() {
    this.dom.importSpecError.hidden = true;
    try {
      let parsed = this.pendingImportData;
      let kind = this.pendingImportMeta?.kind;
      let fallbackName = this.pendingImportMeta?.fallbackName || "";

      if (!parsed) {
        const rawText = (this.dom.importSpecTextarea?.value || "").trim();
        if (!rawText) {
          throw new Error(t("dialog.import_no_file"));
        }
        parsed = JSON.parse(rawText);
        if (!parsed || typeof parsed !== "object") {
          throw new Error(t("dialog.import_no_file"));
        }
        kind = this._detectJsonImportKind(parsed);
      }

      await this._executeImportPayload(parsed, kind, fallbackName);
      await closeDialogSmooth(this.dom.importSpecDialog);
    } catch (err) {
      this.dom.importSpecError.textContent = err.message;
      this.dom.importSpecError.hidden = false;
    }
  }

  /* ========================================================================
     UI Events, Drawers, Keyboard Shortcuts & Toasts
     ======================================================================== */

  _setDrawerCollapsed(side, collapsed) {
    if (side === "left") {
      this.dom.paletteDrawer.classList.toggle("is-collapsed", collapsed);
      this.dom.btnExpandLeft.hidden = !collapsed;
    } else {
      this.dom.inspectorDrawer.classList.toggle("is-collapsed", collapsed);
      this.dom.btnExpandRight.hidden = !collapsed;
    }
    setTimeout(() => this.canvas.renderMinimap(), 240);
  }

  showToast(message, kind = "info") {
    const toast = document.createElement("div");
    toast.className = `toast toast--${kind}`;
    toast.innerHTML = `<span class="toast__dot"></span><span>${escapeHtml(message)}</span>`;
    this.dom.toastStack.appendChild(toast);
    setTimeout(() => {
      toast.style.transition = "opacity 220ms ease, transform 220ms ease";
      toast.style.opacity = "0";
      toast.style.transform = "translateY(6px)";
      setTimeout(() => toast.remove(), 240);
    }, 3200);
  }

  _bindUiEvents() {
    // Top bar
    this.dom.templateSelect.addEventListener("change", (e) => this.applyTemplateSelection(e.target.value));
    this.dom.btnUndo.addEventListener("click", () => this.undo());
    this.dom.btnRedo.addEventListener("click", () => this.redo());
    this.dom.btnSave.addEventListener("click", () => this.saveGraph());
    this.dom.btnOpenContract.addEventListener("click", () => this.openContractDialog("graph"));
    this.dom.btnOpenTrain.addEventListener("click", () => {
      this.dom.trainFormError.hidden = true;
      this.dom.trainDialog.showModal();
    });
    this.dom.btnRuntimeTrain.addEventListener("click", () => {
      this.dom.trainFormError.hidden = true;
      this.dom.trainDialog.showModal();
    });
    this.dom.btnExportBlueprint.addEventListener("click", () => this.exportBlueprint());
    this.dom.telemetryStatusBtn.addEventListener("click", () => {
      this._setDrawerCollapsed("right", false);
      this.canvas.clearSelection({ notify: true });
      this.inspector.switchTab("props");
    });

    // Drawers
    this.dom.btnCollapseLeft.addEventListener("click", () => this._setDrawerCollapsed("left", true));
    this.dom.btnExpandLeft.addEventListener("click", () => this._setDrawerCollapsed("left", false));
    this.dom.btnCollapseRight.addEventListener("click", () => this._setDrawerCollapsed("right", true));
    this.dom.btnExpandRight.addEventListener("click", () => this._setDrawerCollapsed("right", false));

    // Palette search & import file dialog
    this.dom.paletteSearch.addEventListener("input", (e) => this.renderPalette(e.target.value));
    this.dom.btnImportSpec.addEventListener("click", () => {
      this._resetImportModal();
      this.dom.importSpecDialog.showModal();
    });

    // File picker & dropzone inside import dialog
    const openPicker = () => this.dom.importFileInput?.click();
    this.dom.btnBrowseImportFile?.addEventListener("click", (e) => {
      e.stopPropagation();
      openPicker();
    });
    this.dom.btnChangeImportFile?.addEventListener("click", () => openPicker());
    this.dom.importDropzone?.addEventListener("click", () => openPicker());
    this.dom.importDropzone?.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openPicker();
      }
    });
    this.dom.importFileInput?.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (file) this._handleSelectedImportFile(file, { autoApply: false });
    });
    this.dom.importDropzone?.addEventListener("dragover", (e) => {
      e.preventDefault();
      this.dom.importDropzone.classList.add("is-dragover");
    });
    this.dom.importDropzone?.addEventListener("dragleave", () => {
      this.dom.importDropzone.classList.remove("is-dragover");
    });
    this.dom.importDropzone?.addEventListener("drop", (e) => {
      e.preventDefault();
      this.dom.importDropzone.classList.remove("is-dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file) this._handleSelectedImportFile(file, { autoApply: false });
    });

    // Direct drag & drop of .json / .graph.json files onto canvas stage
    this.dom.canvasStage.addEventListener("dragover", (e) => {
      if (e.dataTransfer?.types?.includes("Files")) {
        e.preventDefault();
        this.dom.canvasStage.classList.add("is-file-dragover");
      }
    });
    this.dom.canvasStage.addEventListener("dragleave", (e) => {
      if (!this.dom.canvasStage.contains(e.relatedTarget)) {
        this.dom.canvasStage.classList.remove("is-file-dragover");
      }
    });
    this.dom.canvasStage.addEventListener("drop", (e) => {
      this.dom.canvasStage.classList.remove("is-file-dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file && /\.json$/i.test(file.name)) {
        e.preventDefault();
        this._handleSelectedImportFile(file, { autoApply: true });
      }
    });

    // Canvas floating toolbar
    this.dom.btnZoomIn.addEventListener("click", () => this.canvas.zoomBy(1.18));
    this.dom.btnZoomOut.addEventListener("click", () => this.canvas.zoomBy(0.84));
    this.dom.btnZoomReset.addEventListener("click", () => this.canvas.resetZoom());
    this.dom.btnFitView.addEventListener("click", () => this.canvas.fitView());
    this.dom.btnAutoLayout.addEventListener("click", () => {
      this.canvas.autoLayout();
      this.showToast("已按拓扑层次自动整理节点布局", "info");
    });
    this.dom.btnSnapToggle.addEventListener("click", () => {
      const next = !this.canvas.snapToGrid;
      this.canvas.setSnapToGrid(next);
      this.dom.btnSnapToggle.classList.toggle("is-active", next);
      this.dom.btnSnapToggle.setAttribute("aria-pressed", String(next));
    });

    // Context menu popover trigger & actions
    this.dom.contextMenu.addEventListener("beforetoggle", (ev) => {
      const open = ev.newState === "open";
      this.dom.btnAddMenuTrigger.setAttribute("aria-expanded", String(open));
      if (open) {
        this.dom.contextMenuSearch.value = "";
        this.renderContextMenuList("");
        if (!window.CSS?.supports?.("anchor-name: --a") && ev.source === this.dom.btnAddMenuTrigger) {
          const r = this.dom.btnAddMenuTrigger.getBoundingClientRect();
          this.dom.contextMenu.style.left = `${Math.min(window.innerWidth - 260, r.left)}px`;
          this.dom.contextMenu.style.top = `${Math.max(64, r.top - 320)}px`;
        }
        requestAnimationFrame(() => this.dom.contextMenuSearch.focus());
      }
    });
    this.dom.contextMenuSearch.addEventListener("input", (e) => this.renderContextMenuList(e.target.value));
    for (const btn of this.dom.contextMenu.querySelectorAll("[data-action]")) {
      btn.addEventListener("click", () => {
        const act = btn.dataset.action;
        if (act === "auto-layout") this.canvas.autoLayout();
        else if (act === "fit-view") this.canvas.fitView();
        else if (act === "delete-selected") this._deleteCurrentSelection();
        this.dom.contextMenu.hidePopover?.();
      });
    }

    // Contract dialog controls
    for (const btn of this.dom.contractDialog.querySelectorAll("[data-contract-tab]")) {
      btn.addEventListener("click", () => {
        this.activeContractTab = btn.dataset.contractTab;
        this._syncContractModalContent();
      });
    }
    this.dom.btnContractFormat.addEventListener("click", () => {
      try {
        this.dom.contractEditor.value = JSON.stringify(JSON.parse(this.dom.contractEditor.value), null, 2);
        this.dom.contractError.hidden = true;
      } catch (err) {
        this.dom.contractError.textContent = `JSON 语法错误: ${err.message}`;
        this.dom.contractError.hidden = false;
      }
    });
    this.dom.btnContractCopy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(this.dom.contractEditor.value);
        this.showToast("已复制到剪贴板", "success");
      } catch {
        this.showToast("复制失败，请手动复制", "error");
      }
    });
    this.dom.btnContractApply.addEventListener("click", () => this.applyContractGraphJson());

    // Train dialog controls
    this.dom.trainUseSynthetic.addEventListener("change", () => {
      const syn = this.dom.trainUseSynthetic.checked;
      this.dom.fieldSyntheticSamples.hidden = !syn;
      this.dom.fieldDataPath.hidden = syn;
    });
    this.dom.btnStartTrain.addEventListener("click", () => this.startTraining());

    // Import spec dialog
    this.dom.btnConfirmImportSpec.addEventListener("click", () => this.confirmImportSpec());

    // Global keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      const isCtrl = e.ctrlKey || e.metaKey;
      const typing = this._isTyping(e.target);

      if (isCtrl && e.key.toLowerCase() === "s") {
        e.preventDefault();
        this.saveGraph();
        return;
      }
      if (typing) return;

      if (isCtrl && e.key.toLowerCase() === "z" && !e.shiftKey) {
        e.preventDefault();
        this.undo();
      } else if ((isCtrl && e.key.toLowerCase() === "z" && e.shiftKey) || (isCtrl && e.key.toLowerCase() === "y")) {
        e.preventDefault();
        this.redo();
      } else if (e.key === "Delete" || e.key === "Backspace") {
        e.preventDefault();
        this._deleteCurrentSelection();
      } else if (e.key.toLowerCase() === "f" && !isCtrl && !e.altKey) {
        e.preventDefault();
        this.canvas.fitView();
      }
    });
  }

  _deleteCurrentSelection() {
    if (this.canvas.selectedNodeId) {
      this.deleteNode(this.canvas.selectedNodeId);
    } else if (this.canvas.selectedEdgeId) {
      this.deleteEdge(this.canvas.selectedEdgeId);
    }
  }

  _isTyping(el) {
    if (!el) return false;
    const tag = el.tagName?.toLowerCase();
    return tag === "input" || tag === "textarea" || tag === "select" || el.isContentEditable;
  }
}

const app = new ExpertStudioApp();
app.init();
