/**
 * Expert Studio · Contextual Inspector, Live Training Monitor & Inference Probe
 * Pure ES2022 module rendering dynamic param_schema editors, logarithmic
 * target_params sizing controls, inline SVG dual-line loss curves, and an
 * interactive DecisionRunner probe with live Legal Action Mask toggles.
 */

import { CATEGORY_COLORS, formatParamsCount, getEdgeEndpoints } from "./canvas.js";
import {
  t,
  getLang,
  PARAM_PRESETS_I18N,
  localizeCategory,
  localizeNodeDef,
  localizeParamLabel,
  localizeOption,
  localizeTemporal,
  localizeStage,
} from "./i18n.js";

const LOG_MIN = Math.log10(4000);
const LOG_MAX = Math.log10(3000000);

const LOOPED_PARAM_NAMES = new Set([
  "loop_steps",
  "adaptive_halting",
  "ponder_prior",
  "ponder_kl_weight",
  "input_injection",
]);

const MOE_PARAM_NAMES = new Set([
  "moe_experts",
  "moe_top_k",
  "moe_routing_mode",
  "moe_num_domains",
  "moe_domain_block",
  "moe_domain_slice_offset",
  "moe_domain_prior_bias",
  "moe_expert_ffn_mult",
  "moe_aux_weight",
]);

function paramsToSlider(val) {
  const clamped = Math.min(3000000, Math.max(4000, Number(val) || 32000));
  return Math.round(((Math.log10(clamped) - LOG_MIN) / (LOG_MAX - LOG_MIN)) * 1000);
}

function sliderToParams(pos) {
  const frac = Math.min(1, Math.max(0, Number(pos) / 1000));
  const raw = Math.pow(10, LOG_MIN + frac * (LOG_MAX - LOG_MIN));
  if (raw < 20000) return Math.round(raw / 500) * 500;
  if (raw < 100000) return Math.round(raw / 1000) * 1000;
  if (raw < 500000) return Math.round(raw / 5000) * 5000;
  return Math.round(raw / 25000) * 25000;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function normalizeParamSchema(def, nodeParams) {
  const raw = def?.param_schema;
  const fields = [];
  const seen = new Set();

  if (Array.isArray(raw)) {
    for (const f of raw) {
      if (!f || typeof f !== "object") continue;
      const name = f.name || f.key;
      if (!name) continue;
      seen.add(name);
      fields.push({
        name,
        label: f.label || f.title || name,
        type: String(f.type || "string").toLowerCase(),
        description: f.description || f.help || "",
        options: f.options || f.choices || f.enum || null,
        min: f.min ?? f.minimum ?? null,
        max: f.max ?? f.maximum ?? null,
        step: f.step ?? null,
        defaultValue: f.default,
      });
    }
  } else if (raw && typeof raw === "object") {
    for (const [name, f] of Object.entries(raw)) {
      if (!f || typeof f !== "object") continue;
      seen.add(name);
      fields.push({
        name,
        label: f.label || f.title || name,
        type: String(f.type || "string").toLowerCase(),
        description: f.description || f.help || "",
        options: f.options || f.choices || f.enum || null,
        min: f.min ?? f.minimum ?? null,
        max: f.max ?? f.maximum ?? null,
        step: f.step ?? null,
        defaultValue: f.default,
      });
    }
  }

  // Include any extra keys present on the node params so nothing is hidden from user/Agent
  for (const [key, val] of Object.entries(nodeParams || {})) {
    if (seen.has(key)) continue;
    let inferredType = "string";
    if (typeof val === "boolean") inferredType = "boolean";
    else if (typeof val === "number") inferredType = Number.isInteger(val) ? "integer" : "number";
    else if (val !== null && typeof val === "object") inferredType = "json";
    fields.push({
      name: key,
      label: key,
      type: inferredType,
      description: "",
      options: null,
      min: null,
      max: null,
      step: null,
      defaultValue: val,
    });
  }
  return fields;
}

export class StudioInspector {
  constructor(elements, callbacks) {
    this.el = elements;
    this.cb = callbacks;

    this.graph = null;
    this.catalogMap = new Map();
    this.validation = null;
    this.compiled = null;
    this.selection = { type: "none", id: null };

    // Live Probe state
    this.probeTimer = null;
    this.probeRunning = false;
    this.probeStimulus = "random";
    this.probeTemperature = 1.0;
    this.legalMask = null; // boolean[]
    this.maskLabels = [];
    this.lastProbeResult = null;

    // Training state
    this.trainHistory = [];
    this.latestArtifactDir = null;
    this.latestJobId = null;

    // Preserve user-toggled collapsible parameter group state per node
    this._groupOpenState = new Map();
    this._renderedNodeId = null;

    this._bindStaticControls();
  }

  setCatalog(catalog) {
    this.catalogMap.clear();
    for (const n of catalog?.nodes || []) {
      this.catalogMap.set(n.type, n);
    }
  }

  switchTab(tabName) {
    const isProps = tabName === "props";
    this.el.tabProps.classList.toggle("is-active", isProps);
    this.el.tabProps.setAttribute("aria-selected", String(isProps));
    this.el.tabRuntime.classList.toggle("is-active", !isProps);
    this.el.tabRuntime.setAttribute("aria-selected", String(!isProps));
    this.el.panelProps.hidden = !isProps;
    this.el.panelRuntime.hidden = isProps;
  }

  updateState({ graph, validation, compiled, selection }) {
    const prevNodeId = this.selection?.type === "node" ? this.selection.id : null;
    this.graph = graph;
    this.validation = validation;
    this.compiled = compiled;
    if (selection) this.selection = selection;

    this._syncLegalMaskFromSpec();

    // Avoid blowing away active input focus during debounced validation on the same node
    const curNodeId = this.selection?.type === "node" ? this.selection.id : null;
    const activeEl = document.activeElement;
    if (
      curNodeId &&
      curNodeId === prevNodeId &&
      curNodeId === this._renderedNodeId &&
      activeEl &&
      this.el.propsContent?.contains(activeEl) &&
      ["INPUT", "TEXTAREA", "SELECT"].includes(activeEl.tagName)
    ) {
      this._refreshActiveNodeDynamicReadouts(curNodeId);
      return;
    }

    this.renderPropsPanel();
  }

  _refreshActiveNodeDynamicReadouts(nodeId) {
    const host = this.el.propsContent;
    if (!host) return;
    const node = (this.graph?.nodes || []).find((n) => n.id === nodeId);
    if (!node) return;

    // Update diagnostics list in-place
    const diagHost = host.querySelector("[data-node-diags]");
    if (diagHost) {
      const nodeDiags = this._getDiagnosticsForNode(nodeId);
      diagHost.innerHTML = "";
      diagHost.hidden = nodeDiags.length === 0;
      for (const d of nodeDiags) {
        const el = document.createElement("div");
        el.className = `diag-item${d.level === "warn" ? " is-warn" : ""}`;
        el.textContent = d.text;
        el.title = d.text;
        diagHost.appendChild(el);
      }
    }

    // Update solved summary in-place
    const solvedEl = host.querySelector("[data-solved-summary]");
    if (solvedEl) {
      const html = this._formatSolvedSummaryHtml(node);
      solvedEl.innerHTML = html;
      solvedEl.hidden = !html;
    }

    // Update param-group active badges in-place
    const params = node.params || node.config || {};
    this._syncParamGroupHeaders(host, node.type, params);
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

  _formatSolvedSummaryHtml(node) {
    const spec = this.compiled?.spec;
    if (!spec) return "";
    const v3Rec = this._getV3NodeRecord(node.id);
    if (v3Rec) {
      if (v3Rec.est_active_params != null && v3Rec.est_active_params < v3Rec.est_params) {
        return t("insp.v3_moe_fmt", {
          total: escapeHtml(formatParamsCount(v3Rec.est_params)),
          active: escapeHtml(formatParamsCount(v3Rec.est_active_params)),
        });
      }
      if (v3Rec.est_params != null) {
        return t("insp.v3_node_fmt", {
          params: escapeHtml(formatParamsCount(v3Rec.est_params)),
        });
      }
    }
    const hiddenStr = Array.isArray(spec.hidden) ? `[${spec.hidden.join(", ")}]` : "—";
    const exactStr = spec.param_count != null ? Number(spec.param_count).toLocaleString() : "—";
    return t("insp.solved_fmt", {
      arch: escapeHtml(spec.arch || "auto"),
      hidden: escapeHtml(hiddenStr),
      exact: escapeHtml(exactStr),
    });
  }

  _syncParamGroupHeaders(container, nodeType, params) {
    const loopDet = container.querySelector('details.param-group[data-group="looped"]');
    if (loopDet) {
      const r = Number(params.loop_steps ?? 1);
      const active = r > 1;
      loopDet.classList.toggle("is-inactive", !active);
      const pill = loopDet.querySelector("[data-group-status]");
      if (pill) {
        pill.textContent = active
          ? `×${r}R${params.adaptive_halting ? " · Ponder" : ""}`
          : t("insp.group_off_loop");
        pill.classList.toggle("is-active", active);
      }
    }
    const moeDet = container.querySelector('details.param-group[data-group="moe"]');
    if (moeDet) {
      const e = Number(params.moe_experts ?? 0);
      const active = e >= 2;
      moeDet.classList.toggle("is-inactive", !active);
      const pill = moeDet.querySelector("[data-group-status]");
      if (pill) {
        const k = Number(params.moe_top_k ?? 2);
        pill.textContent = active ? `${e}E / K${k}` : t("insp.group_off_moe");
        pill.classList.toggle("is-active", active);
      }
    }
  }

  /* ========================================================================
     Tab 1: Contextual Properties & Diagnostics
     ======================================================================== */

  renderPropsPanel() {
    const host = this.el.propsContent;
    if (!host) return;
    host.innerHTML = "";
    this._renderedNodeId = null;

    if (this.selection.type === "node" && this.selection.id) {
      const node = (this.graph?.nodes || []).find((n) => n.id === this.selection.id);
      if (node) {
        this._renderedNodeId = node.id;
        this._renderNodeEditor(host, node);
        return;
      }
    }

    if (this.selection.type === "edge" && this.selection.id) {
      const edge = (this.graph?.edges || []).find((e) => getEdgeEndpoints(e).id === this.selection.id);
      if (edge) {
        this._renderEdgeInspector(host, edge);
        return;
      }
    }

    this._renderGraphOverview(host);
  }

  _renderNodeEditor(host, node) {
    const def = this.catalogMap.get(node.type) || {
      type: node.type,
      title: node.type,
      category: "model",
      description: "",
      param_schema: [],
    };
    const accent = CATEGORY_COLORS[String(def.category || "").toLowerCase()] || "var(--primary)";
    const params = node.params || node.config || {};
    if (!node.params && !node.config) node.params = {};
    const targetParamsObj = node.params || node.config;

    const catLabel = localizeCategory(def.category, def.category || "node");
    const locDef = localizeNodeDef(def);
    const titleText = node.title || node.label || locDef.title || node.type;
    // Header
    const head = document.createElement("div");
    head.className = "node-inspector-head";
    head.innerHTML = `
      <div class="node-inspector-head__top">
        <span class="category-pill" style="--pill-color: ${accent}">${escapeHtml(catLabel)}</span>
        <span class="count-badge mono" title="${escapeHtml(node.id)}">${escapeHtml(node.id)}</span>
      </div>
      <h3 class="node-inspector-head__title" title="${escapeHtml(titleText)}">${escapeHtml(titleText)}</h3>
      ${locDef.description ? `<p class="node-inspector-head__desc">${escapeHtml(locDef.description)}</p>` : ""}
    `;
    host.appendChild(head);

    // Node-specific diagnostics
    const nodeDiags = this._getDiagnosticsForNode(node.id);
    const diagBox = document.createElement("div");
    diagBox.className = "diag-list";
    diagBox.dataset.nodeDiags = "1";
    diagBox.hidden = nodeDiags.length === 0;
    for (const d of nodeDiags) {
      const el = document.createElement("div");
      el.className = `diag-item${d.level === "warn" ? " is-warn" : ""}`;
      el.textContent = d.text;
      el.title = d.text;
      diagBox.appendChild(el);
    }
    host.appendChild(diagBox);

    // Dynamic Param Form
    const form = document.createElement("div");
    form.className = "m3-form";

    // Optional title field (canonical graph.json uses node.title)
    const labelField = document.createElement("label");
    labelField.className = "m3-field";
    labelField.innerHTML = `<span>${escapeHtml(t("insp.node_title"))}</span>`;
    const labelInput = document.createElement("input");
    labelInput.type = "text";
    labelInput.className = "m3-input";
    labelInput.value = node.title || node.label || "";
    labelInput.placeholder = locDef.title || node.type;
    labelInput.addEventListener("input", () => {
      node.title = labelInput.value;
      if ("label" in node) delete node.label;
      const titleEl = head.querySelector(".node-inspector-head__title");
      if (titleEl) {
        const nextTitle = labelInput.value || locDef.title || node.type;
        titleEl.textContent = nextTitle;
        titleEl.title = nextTitle;
      }
      this.cb.onNodeParamChange?.(node.id, { commitHistory: false, validate: false });
    });
    labelInput.addEventListener("change", () => {
      this.cb.onNodeParamChange?.(node.id, { commitHistory: true, validate: false });
    });
    labelField.appendChild(labelInput);
    form.appendChild(labelField);

    const fields = normalizeParamSchema(def, targetParamsObj).map((f) => ({
      ...f,
      label: localizeParamLabel(f.name, f.label),
    }));

    const buildFieldEl = (field) => {
      const val = targetParamsObj[field.name] !== undefined ? targetParamsObj[field.name] : field.defaultValue;
      if (field.name === "target_params") {
        return this._buildTargetParamsControl(node, targetParamsObj, field, val);
      }
      if (field.name === "override_json" || field.name === "raw_spec_override" || field.type === "json" || field.type === "object" || field.type === "dict") {
        return this._buildJsonField(node, targetParamsObj, field, val);
      }
      if (Array.isArray(field.options) && field.options.length > 0) {
        return this._buildSelectField(node, targetParamsObj, field, val);
      }
      if (field.type === "boolean" || field.type === "bool") {
        return this._buildBooleanField(node, targetParamsObj, field, val);
      }
      if (field.type === "integer" || field.type === "int" || field.type === "number" || field.type === "float") {
        return this._buildNumberField(node, targetParamsObj, field, val);
      }
      if (field.type === "array" || field.type === "list") {
        return this._buildListField(node, targetParamsObj, field, val);
      }
      return this._buildTextField(node, targetParamsObj, field, val);
    };

    const supportsParamGroups = node.type === "backbone" || node.type === "attention_converge";
    if (supportsParamGroups) {
      const coreFields = [];
      const loopedFields = [];
      const moeFields = [];
      for (const f of fields) {
        if (LOOPED_PARAM_NAMES.has(f.name)) loopedFields.push(f);
        else if (MOE_PARAM_NAMES.has(f.name)) moeFields.push(f);
        else coreFields.push(f);
      }

      if (coreFields.length) {
        const coreHeader = document.createElement("div");
        coreHeader.className = "param-section-label";
        coreHeader.textContent = t("insp.group_core");
        form.appendChild(coreHeader);
        for (const f of coreFields) form.appendChild(buildFieldEl(f));
      }

      const appendCollapsibleGroup = (groupKey, titleKey, groupFields, isActive) => {
        if (!groupFields.length) return;
        const stateKey = `${node.id}:${groupKey}`;
        const savedOpen = this._groupOpenState.has(stateKey) ? this._groupOpenState.get(stateKey) : null;
        const details = document.createElement("details");
        details.className = `param-group${isActive ? "" : " is-inactive"}`;
        details.dataset.group = groupKey;
        details.open = savedOpen !== null ? savedOpen : isActive;
        details.addEventListener("toggle", () => {
          this._groupOpenState.set(stateKey, details.open);
        });

        const summary = document.createElement("summary");
        summary.className = "param-group__summary";
        summary.innerHTML = `
          <span class="param-group__title">${escapeHtml(t(titleKey))}</span>
          <span class="param-group__status mono${isActive ? " is-active" : ""}" data-group-status></span>
        `;
        details.appendChild(summary);

        const body = document.createElement("div");
        body.className = "param-group__body m3-form";
        for (const f of groupFields) body.appendChild(buildFieldEl(f));
        details.appendChild(body);
        form.appendChild(details);
      };

      const loopActive = Number(targetParamsObj.loop_steps ?? def.default_params?.loop_steps ?? 1) > 1;
      appendCollapsibleGroup("looped", "insp.group_looped", loopedFields, loopActive);

      if (moeFields.length) {
        const moeActive = Number(targetParamsObj.moe_experts ?? def.default_params?.moe_experts ?? 0) >= 2;
        appendCollapsibleGroup("moe", "insp.group_moe", moeFields, moeActive);
      }

      this._syncParamGroupHeaders(form, node.type, targetParamsObj);
    } else {
      for (const field of fields) {
        form.appendChild(buildFieldEl(field));
      }
    }

    host.appendChild(form);

    // Actions row
    const actions = document.createElement("div");
    actions.className = "inspector-btn-row";
    actions.style.marginTop = "14px";
    actions.innerHTML = `
      <button type="button" class="m3-btn m3-btn--outlined m3-btn--sm" data-act="duplicate">${escapeHtml(t("btn.duplicate"))}</button>
      <button type="button" class="m3-btn m3-btn--danger m3-btn--sm" data-act="delete">${escapeHtml(t("btn.delete"))}</button>
    `;
    actions.querySelector('[data-act="duplicate"]').addEventListener("click", () => {
      this.cb.onDuplicateNode?.(node.id);
    });
    actions.querySelector('[data-act="delete"]').addEventListener("click", () => {
      this.cb.onDeleteNode?.(node.id);
    });
    host.appendChild(actions);
  }

  _buildTargetParamsControl(node, paramsObj, field, value) {
    const rawNum = Number(value);
    const numVal = Number.isFinite(rawNum) && rawNum >= 0 ? Math.round(rawNum) : 60000;
    const wrap = document.createElement("div");
    wrap.className = "m3-field";

    const fmtDisplay = (v) => (Number(v) === 0 ? t("insp.explicit_width") : formatParamsCount(v));
    const label = document.createElement("span");
    label.innerHTML = `<span>${escapeHtml(field.label || "目标参数预算")}</span><strong class="mono">${escapeHtml(fmtDisplay(numVal))}</strong>`;
    wrap.appendChild(label);

    const box = document.createElement("div");
    box.className = "target-params-box";

    const top = document.createElement("div");
    top.className = "target-params-top";

    const slider = document.createElement("input");
    slider.type = "range";
    slider.className = "m3-range";
    slider.min = "0";
    slider.max = "1000";
    slider.step = "1";
    slider.value = numVal === 0 ? "0" : String(paramsToSlider(numVal));

    const numInput = document.createElement("input");
    numInput.type = "number";
    numInput.className = "m3-input target-params-input mono";
    numInput.min = "0";
    numInput.max = "50000000";
    numInput.step = "1000";
    numInput.value = String(numVal);

    const chipsRow = document.createElement("div");
    chipsRow.className = "preset-chips";

    const updateChipsActive = (cur) => {
      for (const btn of chipsRow.querySelectorAll(".preset-chip")) {
        btn.classList.toggle("is-active", Number(btn.dataset.val) === Number(cur));
      }
      label.querySelector("strong").textContent = fmtDisplay(cur);
    };

    const applyValue = (nextVal, commitHistory = false) => {
      const parsed = Number(nextVal);
      const clean = !Number.isFinite(parsed) || parsed <= 0 ? 0 : Math.round(parsed);
      paramsObj[field.name] = clean;
      numInput.value = String(clean);
      slider.value = clean === 0 ? "0" : String(paramsToSlider(clean));
      updateChipsActive(clean);
      this.cb.onNodeParamChange?.(node.id, { commitHistory, validate: true });
    };

    slider.addEventListener("input", () => applyValue(sliderToParams(slider.value), false));
    slider.addEventListener("change", () => applyValue(sliderToParams(slider.value), true));
    numInput.addEventListener("input", () => {
      const v = Number(numInput.value);
      if (Number.isFinite(v) && v >= 0) {
        const clean = Math.round(v);
        paramsObj[field.name] = clean;
        slider.value = clean === 0 ? "0" : String(paramsToSlider(clean));
        updateChipsActive(clean);
        this.cb.onNodeParamChange?.(node.id, { commitHistory: false, validate: true });
      }
    });
    numInput.addEventListener("change", () => applyValue(numInput.value, true));

    const lang = getLang();
    for (const preset of PARAM_PRESETS_I18N) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `preset-chip${numVal === preset.value ? " is-active" : ""}`;
      chip.dataset.val = String(preset.value);
      chip.textContent = preset[lang] || preset.zh;
      chip.addEventListener("click", () => applyValue(preset.value, true));
      chipsRow.appendChild(chip);
    }

    top.appendChild(slider);
    top.appendChild(numInput);
    box.appendChild(top);
    box.appendChild(chipsRow);

    // Live solved architecture readout
    const solvedHtml = this._formatSolvedSummaryHtml(node);
    const solved = document.createElement("div");
    solved.className = "solved-summary mono";
    solved.dataset.solvedSummary = "1";
    solved.innerHTML = solvedHtml;
    solved.hidden = !solvedHtml;
    box.appendChild(solved);

    wrap.appendChild(box);
    return wrap;
  }

  _buildJsonField(node, paramsObj, field, value) {
    const wrap = document.createElement("div");
    wrap.className = "m3-field";
    const isOverride = field.name === "override_json" || field.name === "raw_spec_override";
    const storeAsString = typeof field.defaultValue === "string" || typeof value === "string" || field.name === "override_json";

    const header = document.createElement("span");
    header.innerHTML = `<span>${escapeHtml(field.label)} ${isOverride ? `(${escapeHtml(t("insp.agent_hatch"))})` : ""}</span>`;
    const fmtBtn = document.createElement("button");
    fmtBtn.type = "button";
    fmtBtn.className = "link-btn";
    fmtBtn.textContent = t("btn.format");
    header.appendChild(fmtBtn);
    wrap.appendChild(header);

    const ta = document.createElement("textarea");
    ta.className = "m3-textarea mono";
    ta.rows = isOverride ? 4 : 3;
    ta.spellcheck = false;
    if (typeof value === "string") {
      try {
        ta.value = value.trim() ? JSON.stringify(JSON.parse(value), null, 2) : "{}";
      } catch {
        ta.value = value;
      }
    } else {
      ta.value = value != null ? JSON.stringify(value, null, 2) : (isOverride ? "{}" : "");
    }

    const err = document.createElement("div");
    err.className = "form-error";
    err.hidden = true;

    const commitJson = (commitHistory) => {
      const raw = ta.value.trim();
      if (!raw) {
        paramsObj[field.name] = storeAsString ? "{}" : (isOverride ? {} : null);
        err.hidden = true;
        this.cb.onNodeParamChange?.(node.id, { commitHistory, validate: true });
        return;
      }
      try {
        const parsed = JSON.parse(raw);
        paramsObj[field.name] = storeAsString ? JSON.stringify(parsed) : parsed;
        err.hidden = true;
        this.cb.onNodeParamChange?.(node.id, { commitHistory, validate: true });
      } catch (e) {
        err.textContent = `JSON 语法错误: ${e.message}`;
        err.hidden = false;
      }
    };

    ta.addEventListener("input", () => commitJson(false));
    ta.addEventListener("change", () => commitJson(true));
    fmtBtn.addEventListener("click", () => {
      try {
        ta.value = JSON.stringify(JSON.parse(ta.value || "{}"), null, 2);
        commitJson(true);
      } catch (e) {
        err.textContent = `JSON 语法错误: ${e.message}`;
        err.hidden = false;
      }
    });

    wrap.appendChild(ta);
    wrap.appendChild(err);
    if (field.description) {
      const help = document.createElement("small");
      help.className = "m3-field__help";
      help.textContent = field.description;
      wrap.appendChild(help);
    }
    return wrap;
  }

  _buildSelectField(node, paramsObj, field, value) {
    const wrap = document.createElement("label");
    wrap.className = "m3-field";
    wrap.innerHTML = `<span>${escapeHtml(field.label)}</span>`;

    const sel = document.createElement("select");
    sel.className = "m3-select m3-select--full";
    for (const opt of field.options) {
      const o = document.createElement("option");
      const optVal = typeof opt === "object" ? opt.value : opt;
      const optLabel = typeof opt === "object"
        ? (opt.label || localizeOption(optVal))
        : localizeOption(opt);
      o.value = String(optVal);
      o.textContent = String(optLabel);
      if (String(optVal) === String(value)) o.selected = true;
      sel.appendChild(o);
    }
    sel.addEventListener("change", () => {
      paramsObj[field.name] = sel.value;
      this.cb.onNodeParamChange?.(node.id, { commitHistory: true, validate: true });
    });
    wrap.appendChild(sel);
    if (field.description) {
      const help = document.createElement("small");
      help.className = "m3-field__help";
      help.textContent = field.description;
      wrap.appendChild(help);
    }
    return wrap;
  }

  _buildBooleanField(node, paramsObj, field, value) {
    const label = document.createElement("label");
    label.className = "switch-row";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = Boolean(value);
    cb.addEventListener("change", () => {
      paramsObj[field.name] = cb.checked;
      if (this.el.propsContent) this._syncParamGroupHeaders(this.el.propsContent, node.type, paramsObj);
      this.cb.onNodeParamChange?.(node.id, { commitHistory: true, validate: true });
    });
    const text = document.createElement("span");
    text.innerHTML = `<strong>${escapeHtml(field.label)}</strong>${field.description ? `<small>${escapeHtml(field.description)}</small>` : ""}`;
    label.appendChild(cb);
    label.appendChild(text);
    return label;
  }

  _buildNumberField(node, paramsObj, field, value) {
    const wrap = document.createElement("label");
    wrap.className = "m3-field";
    wrap.innerHTML = `<span>${escapeHtml(field.label)}</span>`;

    const input = document.createElement("input");
    input.type = "number";
    input.className = "m3-input mono";
    if (field.min != null) input.min = String(field.min);
    if (field.max != null) input.max = String(field.max);
    input.step = field.step != null ? String(field.step) : (field.type.includes("int") ? "1" : "any");
    input.value = value != null ? String(value) : "";

    const update = (commitHistory) => {
      if (input.value === "") {
        paramsObj[field.name] = null;
      } else {
        const parsed = field.type.includes("int") ? parseInt(input.value, 10) : parseFloat(input.value);
        if (Number.isFinite(parsed)) paramsObj[field.name] = parsed;
      }
      if (this.el.propsContent) this._syncParamGroupHeaders(this.el.propsContent, node.type, paramsObj);
      this.cb.onNodeParamChange?.(node.id, { commitHistory, validate: true });
    };
    input.addEventListener("input", () => update(false));
    input.addEventListener("change", () => update(true));

    wrap.appendChild(input);
    if (field.description) {
      const help = document.createElement("small");
      help.className = "m3-field__help";
      help.textContent = field.description;
      wrap.appendChild(help);
    }
    return wrap;
  }

  _buildListField(node, paramsObj, field, value) {
    const wrap = document.createElement("label");
    wrap.className = "m3-field";
    const isNested = Array.isArray(value) && value.some((v) => Array.isArray(v) || (v && typeof v === "object"));
    if (isNested) {
      return this._buildJsonField(node, paramsObj, field, value);
    }

    wrap.innerHTML = `<span>${escapeHtml(field.label)} <small>(逗号分隔)</small></span>`;
    const input = document.createElement("input");
    input.type = "text";
    input.className = "m3-input mono";
    input.value = Array.isArray(value) ? value.join(", ") : "";
    const commit = (commitHistory) => {
      const items = input.value
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean)
        .map((s) => (s !== "" && !Number.isNaN(Number(s)) && !field.name.includes("name") ? Number(s) : s));
      paramsObj[field.name] = items;
      this.cb.onNodeParamChange?.(node.id, { commitHistory, validate: true });
    };
    input.addEventListener("change", () => commit(true));
    wrap.appendChild(input);
    return wrap;
  }

  _buildTextField(node, paramsObj, field, value) {
    const wrap = document.createElement("label");
    wrap.className = "m3-field";
    wrap.innerHTML = `<span>${escapeHtml(field.label)}</span>`;
    const input = document.createElement("input");
    input.type = "text";
    input.className = "m3-input";
    input.value = value != null ? String(value) : "";
    input.addEventListener("input", () => {
      paramsObj[field.name] = input.value;
      this.cb.onNodeParamChange?.(node.id, { commitHistory: false, validate: true });
    });
    input.addEventListener("change", () => {
      this.cb.onNodeParamChange?.(node.id, { commitHistory: true, validate: true });
    });
    wrap.appendChild(input);
    if (field.description) {
      const help = document.createElement("small");
      help.className = "m3-field__help";
      help.textContent = field.description;
      wrap.appendChild(help);
    }
    return wrap;
  }

  _renderEdgeInspector(host, edge) {
    const ep = getEdgeEndpoints(edge);
    const shape = this.validation?.port_shapes?.[`${ep.fromNode}.${ep.fromPort}`]
      ?? this.validation?.port_shapes?.[`${ep.fromNode}:${ep.fromPort}`]
      ?? "";

    const srcTxt = `${ep.fromNode}.${ep.fromPort}`;
    const dstTxt = `${ep.toNode}.${ep.toPort}`;
    const shapeTxt = shape ? (Array.isArray(shape) ? `[${shape.join("×")}]` : String(shape)) : "";
    const card = document.createElement("section");
    card.className = "inspector-card";
    card.innerHTML = `
      <div class="inspector-card__header">
        <h3>${escapeHtml(t("insp.edge_title"))}</h3>
        <span class="count-badge">${escapeHtml(t("insp.edge_badge"))}</span>
      </div>
      <div class="m3-form">
        <div class="metric-tile">
          <span class="metric-tile__label">${escapeHtml(t("insp.edge_src"))}</span>
          <strong class="metric-tile__val mono" title="${escapeHtml(srcTxt)}">${escapeHtml(srcTxt)}</strong>
        </div>
        <div class="metric-tile">
          <span class="metric-tile__label">${escapeHtml(t("insp.edge_dst"))}</span>
          <strong class="metric-tile__val mono" title="${escapeHtml(dstTxt)}">${escapeHtml(dstTxt)}</strong>
        </div>
        ${shapeTxt ? `<div class="metric-tile"><span class="metric-tile__label">${escapeHtml(t("insp.edge_shape"))}</span><strong class="metric-tile__val mono" title="${escapeHtml(shapeTxt)}">${escapeHtml(shapeTxt)}</strong></div>` : ""}
        <button type="button" class="m3-btn m3-btn--danger m3-btn--sm" id="btn-disconnect-edge">${escapeHtml(t("btn.disconnect"))}</button>
      </div>
    `;
    card.querySelector("#btn-disconnect-edge").addEventListener("click", () => {
      this.cb.onDeleteEdge?.(ep.id);
    });
    host.appendChild(card);
  }

  _renderGraphOverview(host) {
    const graph = this.graph || { name: "", description: "", nodes: [], edges: [] };
    const spec = this.compiled?.spec || null;
    const valid = Boolean(this.validation?.valid);
    const errors = this.validation?.errors || [];
    const warnings = this.validation?.warnings || [];

    // Graph Metadata Card
    const metaCard = document.createElement("section");
    metaCard.className = "inspector-card";
    metaCard.innerHTML = `
      <div class="inspector-card__header">
        <h3>${escapeHtml(t("insp.overview_title"))}</h3>
        <span class="count-badge mono">${escapeHtml(t("insp.node_count", { n: (graph.nodes || []).length }))}</span>
      </div>
    `;
    const form = document.createElement("div");
    form.className = "m3-form";

    const nameField = document.createElement("label");
    nameField.className = "m3-field";
    nameField.innerHTML = `<span>${escapeHtml(t("insp.graph_name"))}</span>`;
    const nameInput = document.createElement("input");
    nameInput.type = "text";
    nameInput.className = "m3-input";
    nameInput.value = graph.name || "";
    nameInput.placeholder = "game_2048_studio";
    nameInput.addEventListener("input", () => {
      graph.name = nameInput.value;
      this.cb.onGraphMetaChange?.(false);
    });
    nameInput.addEventListener("change", () => this.cb.onGraphMetaChange?.(true));
    nameField.appendChild(nameInput);

    const descField = document.createElement("label");
    descField.className = "m3-field";
    descField.innerHTML = `<span>${escapeHtml(t("insp.graph_desc"))}</span>`;
    const descTa = document.createElement("textarea");
    descTa.className = "m3-textarea";
    descTa.rows = 2;
    descTa.value = graph.description || "";
    descTa.placeholder = t("insp.graph_desc_ph");
    descTa.addEventListener("change", () => {
      graph.description = descTa.value;
      this.cb.onGraphMetaChange?.(true);
    });
    descField.appendChild(descTa);

    form.appendChild(nameField);
    form.appendChild(descField);
    metaCard.appendChild(form);
    host.appendChild(metaCard);

    // Compiled Model Summary
    if (spec) {
      const heads = spec.heads && typeof spec.heads === "object"
        ? Object.entries(spec.heads).map(([k, h]) => `${k}: ${h.kind}(${h.dim ?? 1})`)
        : [`${spec.head || "binary"}(${spec.k ?? 1})`];
      const tempMode = spec.temporal?.mode || "none";
      const tempLabel = localizeTemporal(tempMode);
      const v3Topo = spec.metadata?.v3_topology || null;
      const activeP = v3Topo?.est_active_params;
      const isMoe = activeP != null && spec.param_count != null && Number(activeP) < Number(spec.param_count);
      const paramDisp = isMoe
        ? `${formatParamsCount(spec.param_count)} / ${formatParamsCount(activeP)}`
        : formatParamsCount(spec.param_count);
      const paramTitle = isMoe
        ? `${Number(spec.param_count).toLocaleString()} total / ${Number(activeP).toLocaleString()} active`
        : (spec.param_count != null ? Number(spec.param_count).toLocaleString() : "");
      const sumCard = document.createElement("section");
      sumCard.className = "inspector-card";
      sumCard.innerHTML = `
        <div class="inspector-card__header">
          <h3>${escapeHtml(t("insp.compiled_summary"))}</h3>
          <span class="category-pill" style="--pill-color: var(--cat-model)">${escapeHtml(spec.arch || "auto")}</span>
        </div>
        <div class="metrics-grid">
          <div class="metric-tile">
            <span class="metric-tile__label">${escapeHtml(t("insp.in_dim"))}</span>
            <strong class="metric-tile__val mono" title="${escapeHtml(spec.input_dim ?? "")}">${escapeHtml(spec.input_dim ?? "—")}</strong>
          </div>
          <div class="metric-tile">
            <span class="metric-tile__label">${escapeHtml(t("insp.exact_params"))}</span>
            <strong class="metric-tile__val mono" title="${escapeHtml(paramTitle)}">${escapeHtml(paramDisp)}</strong>
          </div>
          <div class="metric-tile">
            <span class="metric-tile__label">${escapeHtml(t("insp.temporal_mode"))}</span>
            <strong class="metric-tile__val" title="${escapeHtml(tempLabel)}">${escapeHtml(tempLabel)}</strong>
          </div>
        </div>
        <div class="solved-summary mono">
          <span>${escapeHtml(t("insp.heads_label"))}: <strong>${escapeHtml(heads.join(" · "))}</strong></span>
        </div>
      `;
      host.appendChild(sumCard);
    }

    // Diagnostics Card
    const diagCard = document.createElement("section");
    diagCard.className = "inspector-card";
    diagCard.innerHTML = `
      <div class="inspector-card__header">
        <h3>${escapeHtml(t("insp.diag_title"))}</h3>
        <span class="status-chip ${valid ? "is-done" : "is-error"}">${valid ? escapeHtml(t("telemetry.valid")) : escapeHtml(t("telemetry.errors", { n: errors.length }))}</span>
      </div>
    `;
    const diagList = document.createElement("div");
    diagList.className = "diag-list";

    if (valid && warnings.length === 0) {
      const ok = document.createElement("div");
      ok.className = "diag-item is-ok";
      ok.textContent = t("insp.diag_ok");
      diagList.appendChild(ok);
    } else {
      const addDiagBtn = (item, level) => {
        const text = typeof item === "string" ? item : (item.message || item.msg || JSON.stringify(item));
        const nid = (typeof item === "object" && (item.node_id || item.node))
          || (graph.nodes || []).find((n) => text.includes(n.id))?.id;
        const el = document.createElement(nid ? "button" : "div");
        if (nid) el.type = "button";
        el.className = `diag-item${level === "warn" ? " is-warn" : ""}`;
        el.textContent = text;
        if (nid) {
          el.title = `定位并选中节点 ${nid}`;
          el.addEventListener("click", () => this.cb.onFocusNode?.(nid));
        }
        diagList.appendChild(el);
      };
      for (const e of errors) addDiagBtn(e, "error");
      for (const w of warnings) addDiagBtn(w, "warn");
    }
    diagCard.appendChild(diagList);
    host.appendChild(diagCard);
  }

  _getDiagnosticsForNode(nodeId) {
    const out = [];
    const scan = (items, level) => {
      for (const item of items || []) {
        const text = typeof item === "string" ? item : (item.message || item.msg || JSON.stringify(item));
        const target = typeof item === "object" ? (item.node_id || item.node) : null;
        if (target === nodeId || (!target && text.includes(nodeId))) {
          out.push({ level, text });
        }
      }
    };
    scan(this.validation?.errors, "error");
    scan(this.validation?.warnings, "warn");
    return out;
  }

  /* ========================================================================
     Tab 2: Live Training Monitor & SVG Dual-Line Loss Chart
     ======================================================================== */

  setTrainingState(payload) {
    const status = payload.status || "running";
    const chip = this.el.trainStatusChip;
    const dot = this.el.trainLiveDot;

    chip.className = "status-chip";
    if (status === "running" || status === "queued") {
      chip.classList.add("is-running");
      chip.textContent = localizeStage(payload.stage || "training");
      dot.hidden = false;
    } else if (status === "completed") {
      chip.classList.add("is-done");
      chip.textContent = t("train.done_onnx");
      dot.hidden = true;
    } else if (status === "failed") {
      chip.classList.add("is-error");
      chip.textContent = t("train.failed");
      dot.hidden = true;
    } else {
      chip.textContent = t("train.idle");
      dot.hidden = true;
    }

    const pct = Math.round(Math.min(1, Math.max(0, Number(payload.progress ?? 0))) * 100);
    this.el.trainProgressFill.style.width = `${pct}%`;
    this.el.trainProgressTrack.setAttribute("aria-valuenow", String(pct));
    this.el.trainPctText.textContent = `${pct}%`;

    if (payload.epochs) {
      const ep = payload.epoch ?? payload.current_epoch ?? 0;
      this.el.trainEpochText.textContent = t("train.epoch_fmt", {
        ep,
        total: payload.epochs,
        stage: localizeStage(payload.stage),
      });
    } else if (payload.stage) {
      this.el.trainEpochText.textContent = localizeStage(payload.stage);
    }

    if (Array.isArray(payload.history) && payload.history.length) {
      this.trainHistory = payload.history.slice();
    } else if (payload.train_loss != null || payload.val_loss != null) {
      this.trainHistory.push({
        epoch: payload.epoch ?? this.trainHistory.length + 1,
        train_loss: payload.train_loss,
        val_loss: payload.val_loss,
      });
    }
    this._renderLossChart();

    if (payload.benchmark) {
      const b = payload.benchmark;
      this.el.benchP50.textContent = b.p50_ms != null ? `${Number(b.p50_ms).toFixed(2)} ms` : "—";
      this.el.benchHz.textContent = b.max_hz != null ? `${Math.round(Number(b.max_hz))} Hz` : "—";
    }
    if (payload.metrics) {
      const m = payload.metrics;
      const keyVal = m.val_accuracy ?? m.accuracy ?? m.val_f1 ?? m.f1 ?? m.val_mae ?? m.val_loss ?? m.best_val_loss;
      const keyName = m.val_accuracy != null ? "准确率 " : (m.val_f1 != null ? "F1 " : (m.val_mae != null ? "误差 " : ""));
      this.el.benchMetric.textContent = keyVal != null ? `${keyName}${Number(keyVal).toFixed(3)}` : "—";
    }

    if (payload.artifact_dir) {
      this.latestArtifactDir = payload.artifact_dir;
      this.el.artifactRow.hidden = false;
      this.el.artifactDirText.textContent = payload.artifact_dir;
      this.el.artifactDirText.title = payload.artifact_dir;
    }
    if (payload.job_id) {
      this.latestJobId = payload.job_id;
    }

    if (payload.error) {
      this.el.trainErrorBanner.hidden = false;
      this.el.trainErrorBanner.textContent = String(payload.error);
    } else {
      this.el.trainErrorBanner.hidden = true;
    }
  }

  resetTrainingHistory() {
    this.trainHistory = [];
    this.el.trainErrorBanner.hidden = true;
    this._renderLossChart();
  }

  _stageLabel(stage) {
    const map = {
      queued: "排队中",
      compiling: "编译图契约",
      validating_data: "准备数据集",
      training: "训练中",
      exporting_onnx: "导出 ONNX",
      benchmarking: "延迟基准测试",
      done: "已完成",
      failed: "失败",
    };
    return map[stage] || stage || "运行中";
  }

  _renderLossChart() {
    const grid = this.el.lossChartGrid;
    const trainPath = this.el.lossLineTrain;
    const valPath = this.el.lossLineVal;
    if (!grid || !trainPath || !valPath) return;

    const W = 288, H = 124;
    const padL = 34, padR = 8, padT = 10, padB = 16;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const hist = this.trainHistory;
    if (!hist.length) {
      grid.innerHTML = `<line class="loss-grid-line" x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}"/><text class="loss-axis-text" x="${W / 2}" y="${H / 2}" text-anchor="middle">${escapeHtml(t("train.wait_curve"))}</text>`;
      trainPath.setAttribute("d", "");
      valPath.setAttribute("d", "");
      this.el.lossTrainVal.textContent = "—";
      this.el.lossValVal.textContent = "—";
      return;
    }

    const vals = [];
    for (const r of hist) {
      if (Number.isFinite(Number(r.train_loss))) vals.push(Number(r.train_loss));
      if (Number.isFinite(Number(r.val_loss))) vals.push(Number(r.val_loss));
    }
    const minV = Math.min(...vals, 0);
    const maxV = Math.max(...vals, minV + 0.05);
    const spanV = Math.max(1e-6, maxV - minV);

    // Grid lines
    const rows = 3;
    let gridHtml = "";
    for (let i = 0; i <= rows; i++) {
      const frac = i / rows;
      const y = padT + frac * plotH;
      const v = maxV - frac * spanV;
      gridHtml += `<line class="loss-grid-line" x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}"/>`;
      gridHtml += `<text class="loss-axis-text" x="${padL - 4}" y="${(y + 3).toFixed(1)}" text-anchor="end">${v.toFixed(2)}</text>`;
    }
    grid.innerHTML = gridHtml;

    const buildLine = (key) => {
      const pts = [];
      hist.forEach((row, idx) => {
        const v = Number(row[key]);
        if (!Number.isFinite(v)) return;
        const x = padL + (hist.length === 1 ? plotW * 0.5 : (idx / (hist.length - 1)) * plotW);
        const y = padT + ((maxV - v) / spanV) * plotH;
        pts.push(`${pts.length === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`);
      });
      return pts.join(" ");
    };

    trainPath.setAttribute("d", buildLine("train_loss"));
    valPath.setAttribute("d", buildLine("val_loss"));

    const last = hist[hist.length - 1];
    this.el.lossTrainVal.textContent = last.train_loss != null ? Number(last.train_loss).toFixed(4) : "—";
    this.el.lossValVal.textContent = last.val_loss != null ? Number(last.val_loss).toFixed(4) : "—";
  }

  /* ========================================================================
     Tab 2: Live Inference Probe (DecisionRunner + Legal Action Mask)
     ======================================================================== */

  _syncLegalMaskFromSpec() {
    const spec = this.compiled?.spec;
    let labels = [];

    if (spec) {
      if (spec.heads && typeof spec.heads === "object") {
        for (const [, h] of Object.entries(spec.heads)) {
          if (h?.kind === "categorical") {
            const dim = Number(h.dim || 0);
            labels = Array.isArray(h.class_names) && h.class_names.length === dim
              ? h.class_names.map(String)
              : Array.from({ length: dim }, (_, i) => `动作 ${i}`);
            break;
          }
        }
      } else if (spec.head === "categorical") {
        const dim = Number(spec.k || spec.dim || 0);
        labels = Array.isArray(spec.class_names) && spec.class_names.length === dim
          ? spec.class_names.map(String)
          : Array.from({ length: dim }, (_, i) => `动作 ${i}`);
      }
    }

    if (labels.length === 0) {
      this.maskLabels = [];
      this.legalMask = null;
      this.el.probeMaskSection.hidden = true;
      return;
    }

    const sameShape = this.maskLabels.length === labels.length && this.maskLabels.every((l, i) => l === labels[i]);
    if (!sameShape) {
      this.maskLabels = labels;
      this.legalMask = labels.map(() => true);
    }
    this.el.probeMaskSection.hidden = false;
    this._renderMaskChips();
  }

  _renderMaskChips() {
    const container = this.el.probeMaskChips;
    if (!container) return;
    container.innerHTML = "";

    this.maskLabels.forEach((label, idx) => {
      const allowed = this.legalMask[idx];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `mask-chip${allowed ? "" : " is-masked"}`;
      btn.setAttribute("aria-pressed", String(allowed));
      btn.textContent = allowed ? `✓ ${label}` : `× ${label}`;
      btn.addEventListener("click", () => {
        // Keep at least one legal action enabled so softmax remains well-defined
        const activeCount = this.legalMask.filter(Boolean).length;
        if (allowed && activeCount <= 1) {
          this.cb.onToast?.("至少需要保留 1 个合法动作", "info");
          return;
        }
        this.legalMask[idx] = !allowed;
        this._renderMaskChips();
        this.runProbeStep({ reset: false });
      });
      container.appendChild(btn);
    });
  }

  getProbePayload({ reset = false } = {}) {
    const spec = this.compiled?.spec;
    const dim = Number(spec?.frame_dim || spec?.input_dim || 8);
    let inputs = null;

    if (this.probeStimulus === "zeros") {
      inputs = Array.from({ length: dim }, () => 0.0);
    } else if (this.probeStimulus === "custom") {
      const raw = (this.el.probeCustomInput?.value || "").trim();
      if (raw) {
        try {
          inputs = JSON.parse(raw);
        } catch {
          this.cb.onToast?.("自定义输入 JSON 格式无效，已回退随机向量", "error");
        }
      }
    }

    return {
      inputs,
      legal_mask: this.legalMask ? this.legalMask.map((v) => (v ? 1.0 : 0.0)) : null,
      temperature: this.probeTemperature,
      reset,
      artifact_dir: this.latestArtifactDir || undefined,
      job_id: this.latestJobId || undefined,
    };
  }

  async runProbeStep({ reset = false } = {}) {
    await this.cb.onRunProbe?.(this.getProbePayload({ reset }));
  }

  stopContinuousProbe() {
    if (this.probeTimer) {
      clearInterval(this.probeTimer);
      this.probeTimer = null;
    }
    this.probeRunning = false;
    if (this.el.btnProbeRun) {
      this.el.btnProbeRun.textContent = t("btn.probe_run");
      this.el.btnProbeRun.classList.remove("m3-btn--danger");
      this.el.btnProbeRun.classList.add("m3-btn--tonal");
    }
  }

  toggleContinuousProbe() {
    if (this.probeRunning) {
      this.stopContinuousProbe();
      return;
    }
    this.probeRunning = true;
    this.el.btnProbeRun.textContent = t("btn.probe_stop");
    this.el.btnProbeRun.classList.remove("m3-btn--tonal");
    this.el.btnProbeRun.classList.add("m3-btn--danger");

    let inFlight = false;
    const tick = async () => {
      if (!this.probeRunning || inFlight) return;
      inFlight = true;
      try {
        await this.runProbeStep({ reset: false });
      } finally {
        inFlight = false;
      }
    };
    tick();
    this.probeTimer = setInterval(tick, 200);
  }

  renderProbeResult(resp) {
    this.lastProbeResult = resp;
    const lat = resp?.latency_ms ?? resp?.result?.latency_ms ?? resp?.result?.infer_ms;
    if (lat != null && this.el.probeLatencyPill) {
      const modeTag = resp?.mode === "trained" ? t("probe.mode_trained") : t("probe.mode_skeleton");
      this.el.probeLatencyPill.textContent = `${modeTag} · ${Number(lat).toFixed(2)} ms`;
    }

    const host = this.el.probeOutputs;
    if (!host) return;
    host.innerHTML = "";

    const res = resp?.result || resp || {};
    const headsObj = res.heads && typeof res.heads === "object" ? res.heads : null;

    if (headsObj && Object.keys(headsObj).length > 0) {
      for (const [headName, headVal] of Object.entries(headsObj)) {
        host.appendChild(this._renderSingleHeadProbe(headName, headVal));
      }
    } else {
      host.appendChild(this._renderSingleHeadProbe(t("probe.default_head"), res));
    }
  }

  _renderSingleHeadProbe(headName, data) {
    const card = document.createElement("div");
    card.className = "probe-head-card";

    // Extract probabilities if available
    const probs = Array.isArray(data?.probs)
      ? data.probs
      : (Array.isArray(data?.probabilities) ? data.probabilities : null);

    if (probs && probs.length > 0) {
      let chosenIdx = data?.action ?? data?.action_index ?? data?.argmax;
      if (typeof chosenIdx === "string" && this.maskLabels.includes(chosenIdx)) {
        chosenIdx = this.maskLabels.indexOf(chosenIdx);
      }
      if (chosenIdx == null) {
        chosenIdx = probs.reduce((best, v, i, arr) => (v > arr[best] ? i : best), 0);
      }
      const chosenLabel = data?.label || data?.action_name || this.maskLabels[chosenIdx] || `#${chosenIdx}`;

      card.innerHTML = `
        <div class="probe-head-card__top">
          <span class="probe-head-card__name">${escapeHtml(headName)}</span>
          <span class="probe-chosen-badge mono">${escapeHtml(t("probe.chosen", { val: chosenLabel }))}</span>
        </div>
      `;

      probs.forEach((p, idx) => {
        const pct = Math.max(0, Math.min(100, Number(p) * 100));
        const label = (Array.isArray(data?.class_names) && data.class_names[idx])
          || this.maskLabels[idx]
          || `dim ${idx}`;
        const isMasked = this.legalMask && this.legalMask[idx] === false;
        const row = document.createElement("div");
        row.className = `prob-bar-row${idx === chosenIdx ? " is-top" : ""}${isMasked ? " is-masked" : ""}`;
        row.innerHTML = `
          <span class="prob-bar-label" title="${escapeHtml(label)}">${escapeHtml(label)}</span>
          <div class="prob-bar-track"><div class="prob-bar-fill" style="width: ${pct.toFixed(1)}%"></div></div>
          <span class="prob-bar-val mono">${pct.toFixed(1)}%</span>
        `;
        card.appendChild(row);
      });
      return card;
    }

    // Scalar probability (binary head)
    if (typeof data?.prob === "number" || typeof data?.probability === "number") {
      const p = Number(data.prob ?? data.probability);
      const pct = Math.max(0, Math.min(100, p * 100));
      const active = data.active ?? data.decision ?? data.label ?? (p >= 0.5);
      card.innerHTML = `
        <div class="probe-head-card__top">
          <span class="probe-head-card__name">${escapeHtml(headName)}</span>
          <span class="probe-chosen-badge">${escapeHtml(active ? t("probe.active") : t("probe.silent"))}</span>
        </div>
        <div class="prob-bar-row is-top">
          <span class="prob-bar-label">${escapeHtml(t("probe.prob"))}</span>
          <div class="prob-bar-track"><div class="prob-bar-fill" style="width: ${pct.toFixed(1)}%"></div></div>
          <span class="prob-bar-val mono">${pct.toFixed(1)}%</span>
        </div>
      `;
      return card;
    }

    // Continuous / Regression / Trajectory numeric values
    const rawVals = data?.value ?? data?.values ?? data?.output ?? data?.prediction ?? data;
    const flat = Array.isArray(rawVals) ? rawVals.flat(2) : (typeof rawVals === "number" ? [rawVals] : null);
    if (flat && flat.length > 0 && flat.every((v) => typeof v === "number")) {
      card.innerHTML = `
        <div class="probe-head-card__top">
          <span class="probe-head-card__name">${escapeHtml(headName)}</span>
          <span class="count-badge mono">${escapeHtml(t("probe.dim_badge", { n: flat.length }))}</span>
        </div>
      `;
      const maxAbs = Math.max(1, ...flat.map((v) => Math.abs(v)));
      flat.slice(0, 8).forEach((v, idx) => {
        const pct = Math.min(100, (Math.abs(v) / maxAbs) * 100);
        const row = document.createElement("div");
        row.className = "prob-bar-row";
        row.innerHTML = `
          <span class="prob-bar-label mono">y[${idx}]</span>
          <div class="prob-bar-track"><div class="prob-bar-fill" style="width: ${pct.toFixed(1)}%"></div></div>
          <span class="prob-bar-val mono">${Number(v).toFixed(3)}</span>
        `;
        card.appendChild(row);
      });
      if (flat.length > 8) {
        const more = document.createElement("span");
        more.className = "muted-text mono";
        more.textContent = `… 其余 ${flat.length - 8} 维输出已折叠`;
        card.appendChild(more);
      }
      return card;
    }

    // Generic JSON fallback
    card.innerHTML = `
      <div class="probe-head-card__top">
        <span class="probe-head-card__name">${escapeHtml(headName)}</span>
      </div>
      <pre class="muted-text mono" style="margin:0;white-space:pre-wrap;word-break:break-all">${escapeHtml(JSON.stringify(data, null, 2))}</pre>
    `;
    return card;
  }

  _bindStaticControls() {
    this.el.tabProps?.addEventListener("click", () => this.switchTab("props"));
    this.el.tabRuntime?.addEventListener("click", () => this.switchTab("runtime"));

    this.el.btnProbeStep?.addEventListener("click", () => this.runProbeStep({ reset: false }));
    this.el.btnProbeRun?.addEventListener("click", () => this.toggleContinuousProbe());
    this.el.btnProbeReset?.addEventListener("click", () => {
      this.stopContinuousProbe();
      this.runProbeStep({ reset: true });
      this.cb.onToast?.("已重置时序隐藏状态并执行初始推理", "info");
    });

    this.el.probeTempSlider?.addEventListener("input", () => {
      this.probeTemperature = Number(this.el.probeTempSlider.value);
      if (this.el.probeTempVal) {
        this.el.probeTempVal.textContent = this.probeTemperature.toFixed(2);
      }
    });

    for (const btn of document.querySelectorAll("[data-stimulus]")) {
      btn.addEventListener("click", () => {
        this.probeStimulus = btn.dataset.stimulus;
        for (const b of document.querySelectorAll("[data-stimulus]")) {
          b.classList.toggle("is-active", b === btn);
        }
        if (this.el.probeCustomWrap) {
          this.el.probeCustomWrap.hidden = this.probeStimulus !== "custom";
        }
      });
    }

    this.el.btnMaskAll?.addEventListener("click", () => {
      if (!this.legalMask) return;
      this.legalMask = this.legalMask.map(() => true);
      this._renderMaskChips();
      this.runProbeStep({ reset: false });
    });

    this.el.btnCopyArtifact?.addEventListener("click", async () => {
      if (!this.latestArtifactDir) return;
      try {
        await navigator.clipboard.writeText(this.latestArtifactDir);
        this.cb.onToast?.(t("toast.copied_artifact"), "success");
      } catch {
        this.cb.onToast?.(t("toast.copy_err"), "error");
      }
    });
  }
}
