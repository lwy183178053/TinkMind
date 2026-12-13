/* TinkMind Minimalist Flat Client Agent Harness & Offline Renderer (Zero-CDN) */
(function () {
  "use strict";

  const STORAGE_KEY_SESSIONS = "tinkmind_sessions_v1";
  const STORAGE_KEY_THEME = "tinkmind_theme_v1";
  const STORAGE_KEY_SIDEBAR = "tinkmind_sidebar_v1";
  const STORAGE_KEY_PREFS = "tinkmind_prefs_v1";
  const MAX_SAVED_SESSIONS = 50;
  const DEFAULT_CONTEXT_LENGTH = 131072; // 128K
  const COMPACT_TRIGGER_RATIO = 0.90;
  const RING_CIRCUMFERENCE = 43.98;
  const MAX_CLIENT_TOOL_ROUNDS = 20;

  const MAX_CALC_EXPR_LEN = 256;
  const MAX_CALC_AST_DEPTH = 64;
  const MAX_CALC_EXPONENT = 1000;
  const MAX_FACTORIAL_ARG = 170;

  const EFFORT_STOPS = [
    { key: "low", label: "Low" },
    { key: "medium", label: "Medium" },
    { key: "high", label: "High" },
  ];

  const WORKFLOW_COMMANDS = [
    { cmd: "/compact", desc: "压缩上下文" },
  ];

  const TOOL_LABELS = {
    web_search: "联网搜索",
    get_current_time: "当前时间",
    calculator: "科学计算",
    python_eval: "Python 沙箱",
  };

  const TOOL_ICONS = {
    web_search: "⌕",
    get_current_time: "◷",
    calculator: "∑",
    python_eval: "λ",
  };

  const LOCAL_CLIENT_TOOL_NAMES = new Set(["get_current_time", "calculator"]);

  const CLIENT_TOOL_DEFINITIONS = [
    {
      type: "function",
      name: "get_current_time",
      description: "获取浏览器所在设备的当前精确日期、时间、星期与 IANA 时区。",
      parameters: {
        type: "object",
        properties: {
          timezone: {
            type: "string",
            description: "可选 IANA 时区名称（如 Asia/Shanghai、UTC、Europe/London），留空则使用浏览器本地时区",
          },
        },
        required: [],
      },
    },
    {
      type: "function",
      name: "calculator",
      description: "在浏览器本地安全执行精确数学与科学计算（支持四则、幂次、sqrt/sin/cos/log/factorial 等）。",
      parameters: {
        type: "object",
        properties: {
          expression: {
            type: "string",
            description: "数学表达式，如 (128*64)+sqrt(256)",
          },
        },
        required: ["expression"],
      },
    },
  ];

  const LOCAL_TOOL_META = [
    {
      name: "get_current_time",
      label: "当前时间",
      description: "浏览器本地读取设备时钟与 IANA 时区",
      enabled: true,
      scope: "浏览器本地执行",
    },
    {
      name: "calculator",
      label: "科学计算",
      description: "浏览器本地纯 JS 数学解析器计算（零 eval）",
      enabled: true,
      scope: "浏览器本地执行",
    },
  ];

  const state = {
    theme: "dark",
    sessions: [],
    activeSessionId: null,
    renameSessionId: null,
    searchQuery: "",
    sidebarCollapsed: false,
    enableTools: true,
    effortIdx: 1,
    selectedModelId: "TinkMind-1.3B",
    models: [
      { id: "TinkMind-1.3B", name: "TinkMind-1.3B", context_length: DEFAULT_CONTEXT_LENGTH, description: "128K" },
    ],
    activeStreams: new Map(),
    lastTps: null,
    lastHealthFetchAt: 0,
    slashSelectedIdx: 0,
    health: {
      brand: "TinkMind",
      model_name: "TinkMind-1.3B",
      default_context_length: DEFAULT_CONTEXT_LENGTH,
      backend_online: false,
      model_loaded: false,
      model_admin_enabled: false,
    },
    sandboxTools: [],
    previewCode: "",
    previewLang: "html",
    renderedCodeBlocks: [],
    thinkTimerHandle: null,
    isCompacting: false,
  };

  const $ = (id) => (typeof document !== "undefined" && document.getElementById ? document.getElementById(id) : null);

  const el = {
    app: $("app"),
    sidebar: $("sidebar"),
    brandHome: $("brand-home"),
    sidebarLogoImg: $("sidebar-logo-img"),
    welcomeLogoImg: $("welcome-logo-img"),
    btnSearchToggle: $("btn-search-toggle"),
    btnSidebarCollapse: $("btn-sidebar-collapse"),
    btnSidebarExpand: $("btn-sidebar-expand"),
    btnNewChat: $("btn-new-chat"),
    searchWrap: $("sidebar-search-wrap"),
    searchInput: $("sidebar-search-input"),
    historyList: $("history-list"),

    btnPrefsToggle: $("btn-prefs-toggle"),
    btnToolsModal: $("btn-tools-modal"),
    prefsPopover: $("prefs-popover"),

    main: $("main"),
    chatTitleBar: $("chat-title-bar"),
    chatScroll: $("chat-scroll"),
    chatMessages: $("chat-messages"),
    chatInput: $("chat-input"),
    btnSend: $("btn-send"),

    quickPopover: $("quick-popover"),

    btnEffortTrigger: $("btn-effort-trigger"),
    effortTriggerLabel: $("effort-trigger-label"),
    effortPopover: $("effort-popover"),
    modelList: $("model-list"),
    effortSlider: $("effort-slider"),
    effortSliderVal: $("effort-slider-val"),

    tpsReadout: $("tps-readout"),
    btnVialTrigger: $("btn-vial-trigger"),
    ringProgress: $("ring-progress"),
    contextRingPct: $("context-ring-pct"),
    vialPopover: $("vial-popover"),
    vialCapLabel: $("vial-cap-label"),
    vialTick1: $("vial-tick-1"),
    vialTick2: $("vial-tick-2"),
    vialTick3: $("vial-tick-3"),
    vialPctText: $("vial-pct-text"),
    vialLiquid: $("vial-liquid"),
    vialEngineName: $("vial-engine-name"),
    vialTotalTokens: $("vial-total-tokens"),
    bkSystem: $("bk-system"),
    bkConv: $("bk-conv"),
    bkTools: $("bk-tools"),
    btnCompactNow: $("btn-compact-now"),

    previewDrawer: $("preview-drawer"),
    previewLangLabel: $("preview-lang-label"),
    btnPreviewRefresh: $("btn-preview-refresh"),
    btnPreviewClose: $("btn-preview-close"),
    previewIframe: $("preview-iframe"),

    toolsModal: $("tools-modal"),
    btnCloseToolsModal: $("btn-close-tools-modal"),
    toolsInfoList: $("tools-info-list"),

    renameModal: $("rename-modal"),
    renameModalInput: $("rename-modal-input"),
    btnCloseRenameModal: $("btn-close-rename-modal"),
    btnRenameCancel: $("btn-rename-cancel"),
    btnRenameSave: $("btn-rename-save"),

    toastContainer: $("toast-container"),
  };

  // ==================== Utilities ====================

  function genId() {
    return "tm_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 8);
  }

  function escapeHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatContextShort(tokens, upper) {
    const val = Number(tokens || DEFAULT_CONTEXT_LENGTH);
    if (val >= 1024) {
      return Math.round(val / 1024) + (upper ? "K" : "k");
    }
    return String(Math.max(0, Math.round(val)));
  }

  function showToast(msg, isError) {
    if (!el.toastContainer || typeof document === "undefined") return;
    const node = document.createElement("div");
    node.className = "toast" + (isError ? " error" : "");
    node.textContent = msg;
    el.toastContainer.appendChild(node);
    const raf = typeof requestAnimationFrame === "function" ? requestAnimationFrame : (fn) => setTimeout(fn, 0);
    raf(() => node.classList.add("show"));
    setTimeout(() => {
      node.classList.remove("show");
      setTimeout(() => node.remove(), 200);
    }, 2400);
  }

  async function apiJson(url, options) {
    const res = await fetch(url, options);
    let data = null;
    try {
      data = await res.json();
    } catch (_) {
      data = null;
    }
    if (!res.ok) {
      const errObj = data && data.error;
      const detail =
        (data && data.detail) ||
        (errObj && (typeof errObj === "string" ? errObj : errObj.message)) ||
        (data && data.message) ||
        ("HTTP " + res.status);
      const err = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
      err.status = res.status;
      throw err;
    }
    return data;
  }

  async function copyToClipboard(text) {
    try {
      if (typeof navigator !== "undefined" && navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        showToast("已复制");
        return;
      }
    } catch (_) {}
    if (typeof document === "undefined" || !document.body) return;
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      showToast("已复制");
    } catch (_) {
      showToast("复制失败", true);
    }
    ta.remove();
  }

  // ==================== Popover Controller ====================

  const popoverRegistry = [
    { pop: () => el.prefsPopover, btn: () => el.btnPrefsToggle },
    { pop: () => el.quickPopover, btn: () => null },
    { pop: () => el.effortPopover, btn: () => el.btnEffortTrigger },
    { pop: () => el.vialPopover, btn: () => el.btnVialTrigger },
  ];

  function closeAllPopovers(exceptPop) {
    popoverRegistry.forEach(({ pop, btn }) => {
      const p = pop();
      const b = btn();
      if (!p) return;
      if (p !== exceptPop) {
        p.classList.add("hidden");
        if (b) b.setAttribute("aria-expanded", "false");
      }
    });
  }

  function togglePopover(popEl, btnEl) {
    if (!popEl) return;
    const willOpen = popEl.classList.contains("hidden");
    closeAllPopovers(willOpen ? popEl : null);
    popEl.classList.toggle("hidden", !willOpen);
    if (btnEl) btnEl.setAttribute("aria-expanded", willOpen ? "true" : "false");
  }

  // ==================== Theme, Models & Preferences ====================

  function getSelectedModel() {
    if (!Array.isArray(state.models) || state.models.length === 0) {
      return {
        id: "",
        name: "暂无可用模型",
        context_length: Number(state.health && state.health.default_context_length) || DEFAULT_CONTEXT_LENGTH,
      };
    }
    const found = state.models.find((m) => m.id === state.selectedModelId);
    return found || state.models[0];
  }

  function applyTheme(theme) {
    state.theme = theme === "light" ? "light" : "dark";
    if (typeof document !== "undefined" && document.documentElement) {
      document.documentElement.setAttribute("data-theme", state.theme);
    }
    const logoSrc = state.theme === "dark" ? "/assets/tinkmind_logo_dark.svg" : "/assets/tinkmind_logo_light.svg";
    if (el.sidebarLogoImg) el.sidebarLogoImg.src = logoSrc;
    if (el.welcomeLogoImg) el.welcomeLogoImg.src = logoSrc;
    if (typeof document !== "undefined" && document.querySelectorAll) {
      document.querySelectorAll("[data-theme-choice]").forEach((b) => {
        b.classList.toggle("active", b.dataset.themeChoice === state.theme);
      });
    }
    try {
      localStorage.setItem(STORAGE_KEY_THEME, state.theme);
    } catch (_) {}
  }

  function applySidebarState() {
    if (el.app) el.app.classList.toggle("sidebar-collapsed", state.sidebarCollapsed);
    try {
      localStorage.setItem(STORAGE_KEY_SIDEBAR, state.sidebarCollapsed ? "1" : "0");
    } catch (_) {}
  }

  function loadPrefs() {
    try {
      const savedTheme = localStorage.getItem(STORAGE_KEY_THEME);
      if (savedTheme === "dark" || savedTheme === "light") {
        state.theme = savedTheme;
      }
      state.sidebarCollapsed = localStorage.getItem(STORAGE_KEY_SIDEBAR) === "1";
      const rawPrefs = localStorage.getItem(STORAGE_KEY_PREFS);
      if (rawPrefs) {
        const p = JSON.parse(rawPrefs);
        if (typeof p.effortIdx === "number" && Number.isFinite(p.effortIdx)) {
          state.effortIdx = Math.max(0, Math.min(EFFORT_STOPS.length - 1, Math.trunc(p.effortIdx)));
        }
        if (typeof p.selectedModelId === "string" && p.selectedModelId) {
          state.selectedModelId = p.selectedModelId;
        }
      }
      state.enableTools = true;
    } catch (_) {}
  }

  function savePrefs() {
    try {
      localStorage.setItem(STORAGE_KEY_PREFS, JSON.stringify({
        enableTools: state.enableTools,
        effortIdx: state.effortIdx,
        selectedModelId: state.selectedModelId,
      }));
    } catch (_) {}
  }

  function currentEffortStop() {
    return EFFORT_STOPS[state.effortIdx] || EFFORT_STOPS[1];
  }

  function renderModelSelector() {
    if (!el.modelList) return;
    if (!Array.isArray(state.models) || state.models.length === 0) {
      el.modelList.innerHTML = '<div class="model-empty">暂无可用模型</div>';
      return;
    }
    const sel = getSelectedModel();
    el.modelList.innerHTML = state.models
      .map((m) => {
        const isActive = m.id === sel.id;
        return (
          '<button class="model-opt' + (isActive ? " active" : "") + '" type="button" data-model-id="' + escapeHtml(m.id) + '">' +
            '<span class="model-opt-name">' + escapeHtml(m.name || m.id) + "</span>" +
            '<span class="model-opt-ctx">' + escapeHtml(formatContextShort(m.context_length, true)) + "</span>" +
          "</button>"
        );
      })
      .join("");
  }

  function syncToolbarAndEffortUI() {
    const stop = currentEffortStop();
    const sel = getSelectedModel();
    const effortPct = Math.max(0, Math.min(100, state.effortIdx * 50)) + "%";
    if (el.effortTriggerLabel) el.effortTriggerLabel.textContent = (sel.name || sel.id) + " · " + stop.label;
    if (el.vialEngineName) el.vialEngineName.textContent = sel.name || sel.id;
    if (el.effortSlider) {
      el.effortSlider.value = String(state.effortIdx);
      el.effortSlider.style.setProperty("--effort-pct", effortPct);
    }
    if (el.effortSliderVal) el.effortSliderVal.textContent = stop.label;
    if (typeof document !== "undefined" && document.querySelectorAll) {
      document.querySelectorAll(".effort-tick").forEach((b) => {
        b.classList.toggle("active", Number(b.dataset.effortIdx) === state.effortIdx);
      });
    }
    renderModelSelector();
    updateContextMeter();
  }

  // ==================== Sessions (LocalStorage + /api/sessions Sync) ====================

  function loadLocalSessions() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY_SESSIONS);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        state.sessions = parsed
          .filter((s) => s && typeof s.id === "string" && Array.isArray(s.messages))
          .map((s) => ({ ...s, messages: s.messages.filter((m) => m && !m.pending) }));
      }
    } catch (_) {
      state.sessions = [];
    }
  }

  function saveLocalSessions() {
    try {
      localStorage.setItem(STORAGE_KEY_SESSIONS, JSON.stringify(state.sessions.slice(0, MAX_SAVED_SESSIONS)));
    } catch (_) {}
  }

  async function syncSessionToServer(sess) {
    if (!sess) return;
    try {
      const cleanMsgs = (sess.messages || [])
        .filter((m) => m && !m.pending)
        .map((m) => ({
          role: m.role,
          content: String(m.content || ""),
          trace: m.trace || undefined,
          meta: m.meta || undefined,
          timestamp: m.timestamp || Date.now(),
          error: Boolean(m.error),
        }));
      await fetch("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          id: sess.id,
          title: sess.title,
          createdAt: sess.createdAt,
          updatedAt: sess.updatedAt,
          messages: cleanMsgs,
        }),
      });
    } catch (_) {}
  }

  async function hydrateServerSessions() {
    try {
      const data = await apiJson("/api/sessions");
      const serverList = Array.isArray(data && data.sessions) ? data.sessions : [];
      if (serverList.length === 0) return;
      const byId = new Map();
      state.sessions.forEach((s) => byId.set(s.id, s));
      serverList.forEach((s) => {
        if (!s || !s.id) return;
        const local = byId.get(s.id);
        if (!local || Number(s.updatedAt || 0) > Number(local.updatedAt || 0)) {
          byId.set(s.id, { ...s });
        }
      });
      state.sessions = Array.from(byId.values())
        .sort((a, b) => Number(b.updatedAt || 0) - Number(a.updatedAt || 0))
        .slice(0, MAX_SAVED_SESSIONS);
      saveLocalSessions();
      renderHistoryList();
    } catch (_) {}
  }

  function getActiveSession() {
    if (!state.activeSessionId) return null;
    return state.sessions.find((s) => s.id === state.activeSessionId) || null;
  }

  function ensureActiveSession(firstPromptText) {
    let sess = getActiveSession();
    if (!sess) {
      const cleanTitle = String(firstPromptText || "新建对话").trim().replace(/\s+/g, " ").slice(0, 28) || "新建对话";
      sess = {
        id: genId(),
        title: cleanTitle,
        createdAt: Date.now(),
        updatedAt: Date.now(),
        messages: [],
      };
      state.sessions.unshift(sess);
      state.activeSessionId = sess.id;
    } else if (sess.messages.length === 0 && firstPromptText) {
      sess.title = String(firstPromptText).trim().replace(/\s+/g, " ").slice(0, 28) || "新建对话";
    }
    return sess;
  }

  // ==================== Dynamic Context Meter & Compaction ====================

  function estimateSessionTokens(includeDraft) {
    const sess = getActiveSession();
    const sysTokens = state.enableTools ? 210 : 64;
    let convTokens = 0;
    let toolTokens = 0;

    const estText = (txt) => {
      let cjk = 0;
      let nonCjk = 0;
      for (let i = 0; i < txt.length; i++) {
        const code = txt.charCodeAt(i);
        if (code <= 32) continue;
        if (code >= 0x4e00 && code <= 0x9fff) cjk++;
        else nonCjk++;
      }
      return Math.round(cjk * 1.25 + nonCjk * 0.35 + 4);
    };

    if (sess && Array.isArray(sess.messages)) {
      sess.messages.forEach((m) => {
        if (!m) return;
        if (m.content) convTokens += estText(String(m.content));
        if (Array.isArray(m.trace)) {
          m.trace.forEach((t) => {
            if (t && t.type === "tool") {
              toolTokens += estText(JSON.stringify(t.arguments || {}) + JSON.stringify(t.result || {}));
            }
          });
        }
      });
    }
    if (includeDraft && el.chatInput && el.chatInput.value) {
      convTokens += estText(el.chatInput.value);
    }
    const maxLen = Math.max(1024, Number(getSelectedModel().context_length || DEFAULT_CONTEXT_LENGTH));
    const total = sysTokens + convTokens + toolTokens;
    const ratio = Math.min(1, total / maxLen);
    return { sysTokens, convTokens, toolTokens, total, maxLen, ratio };
  }

  function updateContextMeter() {
    if (!el.ringProgress) return;
    const m = estimateSessionTokens(true);
    const pctNum = Math.min(100, Math.round(m.ratio * 1000) / 10);
    const pctLabel = pctNum < 1 && m.total > 0 ? "<1%" : Math.round(pctNum) + "%";

    const dashOffset = RING_CIRCUMFERENCE * (1 - m.ratio);
    el.ringProgress.style.strokeDashoffset = dashOffset.toFixed(2);
    if (el.contextRingPct) el.contextRingPct.textContent = pctLabel;

    if (el.vialCapLabel) el.vialCapLabel.textContent = formatContextShort(m.maxLen, true);
    if (el.vialTick1) el.vialTick1.textContent = formatContextShort(m.maxLen * 0.25, false);
    if (el.vialTick2) el.vialTick2.textContent = formatContextShort(m.maxLen * 0.5, false);
    if (el.vialTick3) el.vialTick3.textContent = formatContextShort(m.maxLen * 0.75, false);

    if (el.vialPctText) el.vialPctText.textContent = pctNum.toFixed(1) + "%";
    if (el.vialLiquid) el.vialLiquid.style.height = Math.max(6, Math.min(100, pctNum)).toFixed(1) + "%";
    if (el.vialTotalTokens) el.vialTotalTokens.textContent = m.total.toLocaleString() + " / " + formatContextShort(m.maxLen, false);
    if (el.bkSystem) el.bkSystem.textContent = String(m.sysTokens);
    if (el.bkConv) el.bkConv.textContent = m.convTokens.toLocaleString();
    if (el.bkTools) el.bkTools.textContent = m.toolTokens.toLocaleString();

    const sess = getActiveSession();
    if (el.btnCompactNow) {
      el.btnCompactNow.disabled = state.isCompacting || !sess || sess.messages.length < 3;
    }
  }

  function buildLocalExtractiveSummary(messages) {
    const list = Array.isArray(messages) ? messages : [];
    const lines = [];
    let totalChars = 0;
    const maxChars = 1200;
    for (let i = 0; i < list.length; i++) {
      const m = list[i];
      if (!m || m.role === "system") continue;
      const clean = stripThinkAndToolTags(String(m.content || "")).replace(/\s+/g, " ").trim();
      if (!clean) continue;
      const roleTag = m.role === "user" ? "用户" : "助手";
      const snippet = clean.length > 140 ? clean.slice(0, 140) + "…" : clean;
      const entry = "- [" + roleTag + "] " + snippet;
      if (totalChars + entry.length > maxChars && lines.length > 0) {
        lines.push("- …（共略去更早对话 " + (list.length - i) + " 条）");
        break;
      }
      lines.push(entry);
      totalChars += entry.length;
    }
    if (lines.length === 0) {
      return "已保留近期对话上下文。";
    }
    return "历史对话要点：\n" + lines.join("\n");
  }

  function extractResponseOutputText(respObj) {
    if (!respObj || typeof respObj !== "object") return "";
    if (typeof respObj.output_text === "string" && respObj.output_text.trim()) {
      return respObj.output_text.trim();
    }
    const out = Array.isArray(respObj.output) ? respObj.output : [];
    const parts = [];
    for (let i = 0; i < out.length; i++) {
      const item = out[i];
      if (!item || item.type !== "message") continue;
      const contentArr = Array.isArray(item.content) ? item.content : [];
      for (let j = 0; j < contentArr.length; j++) {
        const c = contentArr[j];
        if (c && typeof c.text === "string" && c.text.trim()) {
          parts.push(c.text.trim());
        }
      }
    }
    return parts.join("\n").trim();
  }

  async function compactActiveSession(isThresholdTriggered) {
    const sess = getActiveSession();
    if (!sess || sess.messages.length < 3) {
      if (!isThresholdTriggered) showToast("对话轮次不足，无需压缩");
      return false;
    }
    if (state.isCompacting) return false;
    state.isCompacting = true;
    updateContextMeter();

    const beforeStats = estimateSessionTokens(false);
    const beforePct = Math.round(beforeStats.ratio * 100);

    try {
      const cleanMsgs = sess.messages
        .filter((m) => m && !m.pending && !m.error)
        .map((m) => ({
          role: m.role,
          content: m.role === "assistant" ? stripThinkAndToolTags(m.content) : String(m.content || ""),
        }))
        .filter((m) => m.content && m.content.trim());

      const leadingSystem = [];
      let idx = 0;
      while (idx < cleanMsgs.length && cleanMsgs[idx].role === "system") {
        leadingSystem.push(cleanMsgs[idx]);
        idx++;
      }
      const nonSys = cleanMsgs.slice(idx);
      const keepRecentCount = nonSys.length > 4 ? 4 : 2;
      if (nonSys.length <= keepRecentCount) {
        if (!isThresholdTriggered) showToast("对话轮次不足，无需压缩");
        return false;
      }

      const toSummarize = nonSys.slice(0, nonSys.length - keepRecentCount);
      const recentMsgs = nonSys.slice(nonSys.length - keepRecentCount);
      const transcript = toSummarize
        .map((m) => (m.role === "user" ? "User" : "Assistant") + ": " + m.content)
        .join("\n\n");

      let summaryText = "";
      try {
        const resp = await apiJson("/v1/responses", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model: getSelectedModel().id,
            instructions: "请将以下对话历史压缩为简洁、准确的中文摘要，保留关键事实、数字、决策与约束条件。",
            input: transcript,
            stream: false,
            max_output_tokens: 512,
            temperature: 0.2,
            enable_thinking: false,
            reasoning: { effort: "low" },
          }),
        });
        summaryText = extractResponseOutputText(resp);
      } catch (_) {
        summaryText = "";
      }

      if (!summaryText || !summaryText.trim()) {
        summaryText = buildLocalExtractiveSummary(toSummarize);
      }

      const nextMsgs = [
        ...leadingSystem,
        { role: "assistant", content: "【上下文摘要】\n" + summaryText.trim() },
        ...recentMsgs,
      ];
      sess.messages = nextMsgs.map((m) => ({
        role: m.role,
        content: String(m.content || ""),
        trace: [],
        tokens: [],
        timestamp: Date.now(),
      }));
      sess.updatedAt = Date.now();
      saveLocalSessions();
      syncSessionToServer(sess);
      renderChatView();

      const afterStats = estimateSessionTokens(false);
      const afterPct = Math.round(afterStats.ratio * 100);
      const prefix = isThresholdTriggered ? "上下文超 90% 已压缩 " : "已压缩上下文 ";
      showToast(prefix + beforePct + "% → " + afterPct + "%");
      return true;
    } catch (err) {
      if (!isThresholdTriggered) showToast("压缩失败: " + (err && err.message ? err.message : String(err)), true);
      return false;
    } finally {
      state.isCompacting = false;
      updateContextMeter();
    }
  }

  // ==================== Pure-JS Browser Local Tools ====================

  function isClientToolName(name) {
    return LOCAL_CLIENT_TOOL_NAMES.has(String(name || "").trim().toLowerCase());
  }

  function buildClientToolsPayload() {
    if (!state.enableTools) return undefined;
    return [
      { type: "web_search" },
      ...CLIENT_TOOL_DEFINITIONS,
    ];
  }

  function execLocalGetCurrentTime(args) {
    const rawTZ = String((args && args.timezone) || "").trim();
    let resolvedTZ = rawTZ;
    if (!resolvedTZ) {
      try {
        resolvedTZ = Intl.DateTimeFormat().resolvedOptions().timeZone || "Asia/Shanghai";
      } catch (_) {
        resolvedTZ = "Asia/Shanghai";
      }
    }
    const low = resolvedTZ.toLowerCase();
    if (low === "asia/beijing" || low === "beijing" || low === "cst" || low === "utc+8") {
      resolvedTZ = "Asia/Shanghai";
    } else if (low === "utc") {
      resolvedTZ = "UTC";
    }

    const now = new Date();
    let partsMap = {};
    try {
      const fmt = new Intl.DateTimeFormat("en-US", {
        timeZone: resolvedTZ,
        year: "numeric",
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
        weekday: "long",
        hourCycle: "h23",
      });
      fmt.formatToParts(now).forEach((p) => {
        if (p.type !== "literal") partsMap[p.type] = p.value;
      });
    } catch (_) {
      return { error: "invalid timezone: " + (rawTZ || resolvedTZ) };
    }

    const wdMap = {
      Sunday: "星期日",
      Monday: "星期一",
      Tuesday: "星期二",
      Wednesday: "星期三",
      Thursday: "星期四",
      Friday: "星期五",
      Saturday: "星期六",
    };
    const wdEn = partsMap.weekday || "Monday";
    const wdZh = wdMap[wdEn] || "";
    const dateStr = (partsMap.year || "1970") + "-" + (partsMap.month || "01") + "-" + (partsMap.day || "01");
    const timeStr = (partsMap.hour || "00") + ":" + (partsMap.minute || "00") + ":" + (partsMap.second || "00");

    return {
      timezone: resolvedTZ,
      datetime: dateStr + " " + timeStr,
      date: dateStr,
      time: timeStr,
      weekday: wdZh ? wdZh + " (" + wdEn + ")" : wdEn,
      unix_timestamp: Math.floor(now.getTime() / 1000),
    };
  }

  function normalizeMathExpr(expr) {
    return String(expr || "")
      .replace(/×/g, "*")
      .replace(/÷/g, "/")
      .replace(/（/g, "(")
      .replace(/）/g, ")")
      .replace(/−/g, "-")
      .replace(/，/g, ",")
      .replace(/π/g, "pi")
      .trim();
  }

  function tokenizeMath(s) {
    const tokens = [];
    let i = 0;
    const n = s.length;
    while (i < n) {
      const c = s[i];
      if (/\s/.test(c)) {
        i++;
        continue;
      }
      if ((c >= "0" && c <= "9") || c === ".") {
        const start = i;
        let hasDot = false;
        while (i < n && ((s[i] >= "0" && s[i] <= "9") || s[i] === ".")) {
          if (s[i] === ".") {
            if (hasDot) throw new Error("invalid numeric literal");
            hasDot = true;
          }
          i++;
        }
        if (i < n && (s[i] === "e" || s[i] === "E")) {
          const expPos = i;
          i++;
          if (i < n && (s[i] === "+" || s[i] === "-")) i++;
          const digitStart = i;
          while (i < n && s[i] >= "0" && s[i] <= "9") i++;
          if (i === digitStart) i = expPos;
        }
        const rawNum = s.slice(start, i);
        const val = Number(rawNum);
        if (!Number.isFinite(val)) throw new Error("invalid number: " + rawNum);
        tokens.push({ kind: "num", num: val, text: rawNum });
        continue;
      }
      if ((c >= "a" && c <= "z") || (c >= "A" && c <= "Z") || c === "_") {
        const start = i;
        while (
          i < n &&
          ((s[i] >= "a" && s[i] <= "z") ||
            (s[i] >= "A" && s[i] <= "Z") ||
            (s[i] >= "0" && s[i] <= "9") ||
            s[i] === "_")
        ) {
          i++;
        }
        tokens.push({ kind: "ident", text: s.slice(start, i).toLowerCase() });
        continue;
      }
      if (c === "+") {
        tokens.push({ kind: "+", text: "+" });
        i++;
      } else if (c === "-") {
        tokens.push({ kind: "-", text: "-" });
        i++;
      } else if (c === "*") {
        if (i + 1 < n && s[i + 1] === "*") {
          tokens.push({ kind: "pow", text: "**" });
          i += 2;
        } else {
          tokens.push({ kind: "*", text: "*" });
          i++;
        }
      } else if (c === "/") {
        if (i + 1 < n && s[i + 1] === "/") {
          tokens.push({ kind: "//", text: "//" });
          i += 2;
        } else {
          tokens.push({ kind: "/", text: "/" });
          i++;
        }
      } else if (c === "%") {
        tokens.push({ kind: "%", text: "%" });
        i++;
      } else if (c === "^") {
        tokens.push({ kind: "pow", text: "^" });
        i++;
      } else if (c === "(") {
        tokens.push({ kind: "(", text: "(" });
        i++;
      } else if (c === ")") {
        tokens.push({ kind: ")", text: ")" });
        i++;
      } else if (c === ",") {
        tokens.push({ kind: ",", text: "," });
        i++;
      } else {
        throw new Error("disallowed character in expression: " + c);
      }
    }
    tokens.push({ kind: "eof", text: "" });
    return tokens;
  }

  function evalSafeMathFunc(name, args) {
    const needOne = () => {
      if (args.length !== 1) throw new Error(name + " expects 1 argument");
      return args[0];
    };
    switch (name) {
      case "abs":
        return Math.abs(needOne());
      case "sqrt": {
        const x = needOne();
        if (x < 0) throw new Error("sqrt of negative number");
        return Math.sqrt(x);
      }
      case "floor":
        return Math.floor(needOne());
      case "ceil":
        return Math.ceil(needOne());
      case "sin":
        return Math.sin(needOne());
      case "cos":
        return Math.cos(needOne());
      case "tan":
        return Math.tan(needOne());
      case "asin":
        return Math.asin(needOne());
      case "acos":
        return Math.acos(needOne());
      case "atan":
        return Math.atan(needOne());
      case "log":
        if (args.length === 1) {
          if (args[0] <= 0) throw new Error("log domain error");
          return Math.log(args[0]);
        }
        if (args.length === 2) {
          if (args[0] <= 0 || args[1] <= 0 || args[1] === 1) throw new Error("log base domain error");
          return Math.log(args[0]) / Math.log(args[1]);
        }
        throw new Error("log expects 1 or 2 arguments");
      case "log10": {
        const x = needOne();
        if (x <= 0) throw new Error("log10 domain error");
        return Math.log10(x);
      }
      case "log2": {
        const x = needOne();
        if (x <= 0) throw new Error("log2 domain error");
        return Math.log2(x);
      }
      case "exp": {
        const x = needOne();
        if (Math.abs(x) > 709) throw new Error("exp argument overflow");
        return Math.exp(x);
      }
      case "round":
        if (args.length === 1) return Math.round(args[0]);
        if (args.length === 2) {
          const digits = Math.trunc(args[1]);
          if (digits < -10 || digits > 12) throw new Error("round digits out of range");
          const scale = Math.pow(10, digits);
          return Math.round(args[0] * scale) / scale;
        }
        throw new Error("round expects 1 or 2 arguments");
      case "min":
        if (args.length === 0) throw new Error("min expects at least 1 argument");
        return args.reduce((acc, v) => (v < acc ? v : acc), args[0]);
      case "max":
        if (args.length === 0) throw new Error("max expects at least 1 argument");
        return args.reduce((acc, v) => (v > acc ? v : acc), args[0]);
      case "pow":
        if (args.length !== 2) throw new Error("pow expects 2 arguments");
        if (Math.abs(args[1]) > MAX_CALC_EXPONENT) throw new Error("exponent too large (max |exp| <= 1000)");
        return Math.pow(args[0], args[1]);
      case "factorial": {
        const x = needOne();
        if (x < 0 || x > MAX_FACTORIAL_ARG || Math.floor(x) !== x) {
          throw new Error("factorial requires integer in 0..170");
        }
        let res = 1;
        for (let k = 2; k <= x; k++) res *= k;
        return res;
      }
      default:
        throw new Error("unsupported function: " + name);
    }
  }

  function execLocalCalculator(args) {
    const raw = args && (args.expression != null ? args.expression : args.expr);
    const expr = String(raw == null ? "" : raw).trim();
    if (!expr || expr.length > MAX_CALC_EXPR_LEN) {
      return { expression: expr, error: "表达式为空或过长（上限 256 字符）" };
    }

    try {
      const norm = normalizeMathExpr(expr);
      const tokens = tokenizeMath(norm);
      let pos = 0;
      let depth = 0;

      const peek = () => (pos < tokens.length ? tokens[pos] : { kind: "eof", text: "" });
      const next = () => {
        const tok = peek();
        if (pos < tokens.length) pos++;
        return tok;
      };
      const withDepth = (fn) => {
        depth++;
        if (depth > MAX_CALC_AST_DEPTH) throw new Error("expression nesting too deep");
        try {
          return fn();
        } finally {
          depth--;
        }
      };

      const parseExpr = () =>
        withDepth(() => {
          let left = parseTerm();
          while (peek().kind === "+" || peek().kind === "-") {
            const op = next().kind;
            const right = parseTerm();
            left = op === "+" ? left + right : left - right;
          }
          return left;
        });

      const parseTerm = () =>
        withDepth(() => {
          let left = parseUnary();
          while (peek().kind === "*" || peek().kind === "/" || peek().kind === "//" || peek().kind === "%") {
            const op = next().kind;
            const right = parseUnary();
            if (op === "*") {
              left *= right;
            } else if (op === "/") {
              if (right === 0) throw new Error("division by zero");
              left /= right;
            } else if (op === "//") {
              if (right === 0) throw new Error("division by zero");
              left = Math.floor(left / right);
            } else {
              if (right === 0) throw new Error("modulo by zero");
              left %= right;
            }
          }
          return left;
        });

      const parseUnary = () =>
        withDepth(() => {
          const k = peek().kind;
          if (k === "+") {
            next();
            return parseUnary();
          }
          if (k === "-") {
            next();
            return -parseUnary();
          }
          return parsePower();
        });

      const parsePower = () =>
        withDepth(() => {
          const base = parsePrimary();
          if (peek().kind === "pow") {
            next();
            const exp = parseUnary();
            if (Math.abs(exp) > MAX_CALC_EXPONENT) {
              throw new Error("exponent too large (max |exp| <= 1000)");
            }
            return Math.pow(base, exp);
          }
          return base;
        });

      const parsePrimary = () =>
        withDepth(() => {
          const tok = next();
          if (tok.kind === "num") return tok.num;
          if (tok.kind === "(") {
            const v = parseExpr();
            if (next().kind !== ")") throw new Error("missing closing parenthesis");
            return v;
          }
          if (tok.kind === "ident") {
            if (peek().kind === "(") {
              next();
              const fnArgs = [];
              if (peek().kind !== ")") {
                while (true) {
                  fnArgs.push(parseExpr());
                  if (peek().kind === ",") {
                    next();
                    continue;
                  }
                  break;
                }
              }
              if (next().kind !== ")") throw new Error("missing closing parenthesis in function call");
              return evalSafeMathFunc(tok.text, fnArgs);
            }
            if (tok.text === "pi") return Math.PI;
            if (tok.text === "e") return Math.E;
            if (tok.text === "tau") return 2 * Math.PI;
            throw new Error("unknown identifier: " + tok.text);
          }
          throw new Error("unexpected token in expression");
        });

      let val = parseExpr();
      if (peek().kind !== "eof") throw new Error("unexpected trailing tokens");
      if (!Number.isFinite(val)) {
        return { expression: expr, error: "计算结果溢出或无定义" };
      }
      if (Math.abs(val) < 1e15) {
        if (Math.abs(val - Math.round(val)) < 1e-12) {
          return { expression: expr, result: Math.round(val) };
        }
        const rounded = Math.round(val * 1e10) / 1e10;
        if (Math.abs(rounded) < 1e15 && Math.abs(rounded - Math.round(rounded)) === 0) {
          return { expression: expr, result: Math.round(rounded) };
        }
        val = rounded;
      }
      if (!Number.isFinite(val)) {
        return { expression: expr, error: "计算结果溢出或无定义" };
      }
      return { expression: expr, result: val };
    } catch (err) {
      return { expression: expr, error: err && err.message ? err.message : String(err) };
    }
  }

  function executeClientTool(name, rawArgs) {
    const startMs = typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
    const cleanName = String(name || "").trim();
    let normArgs = {};
    if (typeof rawArgs === "string") {
      const trimmed = rawArgs.trim();
      if (trimmed) {
        try {
          const parsed = JSON.parse(trimmed);
          if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            normArgs = parsed;
          }
        } catch (_) {
          normArgs = { raw: rawArgs };
        }
      }
    } else if (rawArgs && typeof rawArgs === "object" && !Array.isArray(rawArgs)) {
      normArgs = rawArgs;
    }

    let out;
    if (cleanName === "get_current_time") {
      out = execLocalGetCurrentTime(normArgs);
    } else if (cleanName === "calculator") {
      out = execLocalCalculator(normArgs);
    } else {
      out = { error: "未知本地工具: " + cleanName };
    }

    const endMs = typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
    const durMs = Math.max(0, Math.round((endMs - startMs) * 100) / 100);
    return {
      name: cleanName,
      arguments: normArgs,
      result: out,
      ok: !out.error,
      duration_ms: durMs,
    };
  }

  // ==================== Slash & Workflow Commands ====================

  function filteredWorkflowCommands() {
    const val = el.chatInput ? el.chatInput.value.trim().toLowerCase() : "";
    if (!val.startsWith("/")) return WORKFLOW_COMMANDS;
    return WORKFLOW_COMMANDS.filter((c) => c.cmd.startsWith(val));
  }

  function renderQuickPopover(items) {
    if (!el.quickPopover) return;
    const list = items || WORKFLOW_COMMANDS;
    if (list.length === 0) {
      el.quickPopover.classList.add("hidden");
      return;
    }
    if (state.slashSelectedIdx >= list.length) state.slashSelectedIdx = 0;
    el.quickPopover.innerHTML = list
      .map((item, idx) =>
        '<button class="quick-item' + (idx === state.slashSelectedIdx ? " is-selected" : "") + '" type="button" data-cmd="' + escapeHtml(item.cmd) + '">' +
          '<span class="quick-cmd">' + escapeHtml(item.cmd) + "</span>" +
          '<span class="quick-desc">' + escapeHtml(item.desc) + "</span>" +
        "</button>"
      )
      .join("");
  }

  function insertSlashCommand(cmd) {
    const clean = String(cmd || "").trim();
    closeAllPopovers(null);
    if (!clean || !el.chatInput) return;
    el.chatInput.value = clean;
    el.chatInput.style.height = "auto";
    el.chatInput.style.height = Math.min(180, el.chatInput.scrollHeight) + "px";
    updateSendButtonState();
    updateContextMeter();
    el.chatInput.focus();
  }

  // ==================== Sidebar Session List ====================

  function isTodayMs(ts) {
    if (!ts) return true;
    const d = new Date(Number(ts));
    const now = new Date();
    return d.getFullYear() === now.getFullYear() && d.getMonth() === now.getMonth() && d.getDate() === now.getDate();
  }

  function renderSessionItemHtml(s) {
    const isActive = s.id === state.activeSessionId;
    return (
      '<div class="history-item' + (isActive ? " active" : "") + '" data-sid="' + escapeHtml(s.id) + '">' +
        '<span class="history-item-title">' + escapeHtml(s.title || "新建对话") + "</span>" +
        '<span class="history-item-actions">' +
          '<button class="history-item-btn" type="button" title="重命名" data-action="rename" data-sid="' + escapeHtml(s.id) + '">✎</button>' +
          '<button class="history-item-btn del" type="button" title="删除" data-action="delete" data-sid="' + escapeHtml(s.id) + '">×</button>' +
        "</span>" +
      "</div>"
    );
  }

  function renderHistoryList() {
    if (!el.historyList) return;
    const q = state.searchQuery.trim().toLowerCase();
    const list = state.sessions.filter((s) => !q || String(s.title || "").toLowerCase().includes(q));
    if (list.length === 0) {
      el.historyList.innerHTML = '<div class="history-empty">' + (q ? "没有匹配的对话" : "暂无短期对话") + "</div>";
      return;
    }

    const today = [];
    const recent = [];
    list.forEach((s) => {
      if (isTodayMs(s.updatedAt || s.createdAt)) today.push(s);
      else recent.push(s);
    });

    let html = "";
    if (today.length > 0) html += '<div class="history-group-label">今天</div>' + today.map(renderSessionItemHtml).join("");
    if (recent.length > 0) html += '<div class="history-group-label">近期</div>' + recent.map(renderSessionItemHtml).join("");
    el.historyList.innerHTML = html;
  }

  async function deleteSession(sid) {
    const stream = state.activeStreams.get(sid);
    if (stream && stream.abortController) {
      stream.abortController.abort();
      state.activeStreams.delete(sid);
    }
    state.sessions = state.sessions.filter((s) => s.id !== sid);
    if (state.activeSessionId === sid) state.activeSessionId = null;
    saveLocalSessions();
    renderHistoryList();
    renderChatView();
    try {
      await fetch("/api/sessions/" + encodeURIComponent(sid), { method: "DELETE" });
    } catch (_) {}
  }

  function closeRenameModal() {
    state.renameSessionId = null;
    if (el.renameModal) el.renameModal.classList.add("hidden");
  }

  function commitRenameSession() {
    const sid = state.renameSessionId;
    if (!sid) {
      closeRenameModal();
      return;
    }
    const sess = state.sessions.find((s) => s.id === sid);
    if (!sess) {
      closeRenameModal();
      return;
    }
    const trimmed = String(el.renameModalInput ? el.renameModalInput.value : "").trim().slice(0, 48);
    if (!trimmed) {
      if (el.renameModalInput) el.renameModalInput.focus();
      return;
    }
    sess.title = trimmed;
    sess.updatedAt = Date.now();
    saveLocalSessions();
    syncSessionToServer(sess);
    renderHistoryList();
    if (state.activeSessionId === sid && el.chatTitleBar) el.chatTitleBar.textContent = sess.title;
    closeRenameModal();
  }

  function renameSession(sid) {
    const sess = state.sessions.find((s) => s.id === sid);
    if (!sess || !el.renameModal || !el.renameModalInput) return;
    closeAllPopovers(null);
    state.renameSessionId = sid;
    el.renameModalInput.value = sess.title || "新建对话";
    el.renameModal.classList.remove("hidden");
    requestAnimationFrame(() => {
      el.renameModalInput.focus();
      el.renameModalInput.select();
    });
  }

  // ==================== Offline Markdown (marked + DOMPurify + KaTeX) & Live Preview ====================

  function isPreviewableLang(lang, code) {
    const l = String(lang || "").toLowerCase();
    if (l === "html" || l === "htm" || l === "svg") return true;
    if (l === "xml" && String(code || "").toLowerCase().includes("<svg")) return true;
    if (l === "js" || l === "javascript") return true;
    return false;
  }

  function buildSandboxedSrcdoc(lang, code) {
    const l = String(lang || "").toLowerCase();
    if (l === "svg" || (l === "xml" && String(code || "").toLowerCase().includes("<svg"))) {
      return '<!DOCTYPE html><html><body style="margin:0;display:grid;place-items:center;min-height:100vh;background:#f8fafc;">' + code + "</body></html>";
    }
    if (l === "js" || l === "javascript") {
      return '<!DOCTYPE html><html><head><meta charset="utf-8"><style>body{font-family:system-ui,sans-serif;padding:16px;margin:0;color:#0f172a;background:#fff}pre{background:#f1f5f9;padding:12px;border-radius:8px;overflow:auto}</style></head><body><div id="app"></div><pre id="console-out"></pre><script>(function(){const out=document.getElementById("console-out");const log=(...a)=>{out.textContent+=a.map(x=>typeof x==="object"?JSON.stringify(x,null,2):String(x)).join(" ")+"\\n";};console.log=log;console.info=log;console.warn=log;console.error=(...a)=>log("ERROR:",...a);try{\n' + code + "\n}catch(e){log('Runtime Error:', e && e.message ? e.message : e);}})();<\/script></body></html>";
    }
    return code;
  }

  function openPreviewDrawer(lang, code) {
    if (!el.previewDrawer || !el.previewIframe) return;
    state.previewLang = lang || "html";
    state.previewCode = code || "";
    if (el.previewLangLabel) el.previewLangLabel.textContent = state.previewLang;
    el.previewIframe.setAttribute("sandbox", "allow-scripts");
    el.previewIframe.srcdoc = buildSandboxedSrcdoc(state.previewLang, state.previewCode);
    el.previewDrawer.classList.remove("hidden");
  }

  function sanitizeSafeUrl(rawUrl) {
    const candidate = String(rawUrl || "").trim();
    if (!candidate) return "";
    try {
      const parsed = new URL(candidate);
      if (parsed.protocol === "https:" || parsed.protocol === "http:") {
        return parsed.href;
      }
    } catch (_) {}
    return "";
  }

  function renderCodeBlockHtml(lang, code, codeBlocks) {
    const cleanLang = (lang || "text").trim() || "text";
    const cleanCode = String(code || "").replace(/\n$/, "");
    const targetBlocks = Array.isArray(codeBlocks) ? codeBlocks : state.renderedCodeBlocks;
    const blockIdx = targetBlocks.length;
    targetBlocks.push({ lang: cleanLang, code: cleanCode });
    const canPreview = isPreviewableLang(cleanLang, cleanCode);
    return (
      '<div class="code-block">' +
        '<div class="code-block-header">' +
          "<span>" + escapeHtml(cleanLang) + "</span>" +
          '<div class="code-block-actions">' +
            (canPreview ? '<button class="code-action-btn preview" type="button" data-preview-idx="' + blockIdx + '">预览</button>' : "") +
            '<button class="code-action-btn copy" type="button" data-copy-idx="' + blockIdx + '">复制</button>' +
          "</div>" +
        "</div>" +
        "<pre><code>" + escapeHtml(cleanCode) + "</code></pre>" +
      "</div>"
    );
  }

  function findMatchingBackticks(str, fromIdx, targetLen) {
    for (let j = fromIdx; j < str.length; j++) {
      if (str[j] === "`") {
        let r = 1;
        while (j + r < str.length && str[j + r] === "`") r++;
        if (r === targetLen) return j;
        j += r - 1;
      }
    }
    return -1;
  }

  function protectCodeAndMath(rawText) {
    let tokPrefix = "TMTOK";
    while (rawText.includes(tokPrefix)) tokPrefix += "X";

    const fencedBlocks = [];
    const inlineCodes = [];
    const mathSpans = [];

    // 1. Protect fenced code blocks (``` or ~~~, including unclosed trailing fence mid-stream)
    const lines = rawText.split(/\r?\n/);
    const nonFenceSegments = [];
    let textBuf = [];
    let inFence = false;
    let fenceChar = "`";
    let fenceLen = 3;
    let fenceLang = "text";
    let codeBuf = [];

    const flushTextBuf = () => {
      if (textBuf.length > 0) {
        nonFenceSegments.push(textBuf.join("\n"));
        textBuf = [];
      }
    };

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (!inFence) {
        const openM = line.match(/^\s{0,3}(`{3,}|~{3,})(.*)$/);
        if (openM) {
          const marker = openM[1];
          const info = openM[2] || "";
          // Backtick info strings cannot contain backticks in CommonMark
          if (marker[0] === "`" && info.includes("`")) {
            textBuf.push(line);
            continue;
          }
          flushTextBuf();
          inFence = true;
          fenceChar = marker[0];
          fenceLen = marker.length;
          fenceLang = (info.trim().split(/\s+/)[0] || "text").trim() || "text";
          codeBuf = [];
          continue;
        }
        textBuf.push(line);
      } else {
        const closeMatch = line.match(/^\s{0,3}(`{3,}|~{3,})\s*$/);
        if (closeMatch && closeMatch[1][0] === fenceChar && closeMatch[1].length >= fenceLen) {
          const id = fencedBlocks.length;
          fencedBlocks.push({ lang: fenceLang, code: codeBuf.join("\n") });
          nonFenceSegments.push(tokPrefix + "CB" + id + "END");
          inFence = false;
          codeBuf = [];
          continue;
        }
        codeBuf.push(line);
      }
    }
    if (inFence) {
      const id = fencedBlocks.length;
      fencedBlocks.push({ lang: fenceLang, code: codeBuf.join("\n") });
      nonFenceSegments.push(tokPrefix + "CB" + id + "END");
    } else {
      flushTextBuf();
    }

    const codeProtectedText = nonFenceSegments.join("\n");

    // 2. Protect inline code spans (`...`) BEFORE math extraction
    let afterInlineCode = "";
    for (let i = 0; i < codeProtectedText.length; i++) {
      const ch = codeProtectedText[i];
      if (ch === "\\" && i + 1 < codeProtectedText.length && codeProtectedText[i + 1] === "`") {
        afterInlineCode += "\\`";
        i++;
        continue;
      }
      if (ch === "`") {
        let tickCount = 1;
        while (i + tickCount < codeProtectedText.length && codeProtectedText[i + tickCount] === "`") {
          tickCount++;
        }
        const closePos = findMatchingBackticks(codeProtectedText, i + tickCount, tickCount);
        if (closePos !== -1) {
          let inner = codeProtectedText.slice(i + tickCount, closePos);
          if (!inner.includes("\n\n")) {
            inner = inner.replace(/\r?\n/g, " ");
            if (inner.length >= 2 && inner.startsWith(" ") && inner.endsWith(" ") && inner.trim().length > 0) {
              inner = inner.slice(1, -1);
            }
            const id = inlineCodes.length;
            inlineCodes.push(inner);
            afterInlineCode += tokPrefix + "IC" + id + "END";
            i = closePos + tickCount - 1;
            continue;
          }
        }
        afterInlineCode += "`".repeat(tickCount);
        i += tickCount - 1;
        continue;
      }
      afterInlineCode += ch;
    }

    // 3. Extract math spans ($$...$$, \[...\], \(...\), and currency-guarded $...$)
    const findClosing = (src, startIdx, delim, allowNewlines) => {
      for (let k = startIdx; k <= src.length - delim.length; k++) {
        if (!allowNewlines && src[k] === "\n") return -1;
        if (src[k] === "\\" && k + 1 < src.length) {
          if (src[k + 1] === "\\") {
            k++;
            continue;
          }
          if (delim.startsWith("$") && src[k + 1] === "$") {
            k++;
            continue;
          }
        }
        if (src.startsWith(delim, k)) {
          if (delim === "$" && src[k + 1] === "$") continue;
          return k;
        }
        if (allowNewlines && src[k] === "\n" && src[k + 1] === "\n" && delim === "\\)") {
          return -1;
        }
      }
      return -1;
    };

    const findClosingSingleDollar = (src, startIdx) => {
      if (startIdx >= src.length) return -1;
      const firstChar = src[startIdx];
      // Opening $ followed by whitespace or newline is not inline math
      if (firstChar === " " || firstChar === "\t" || firstChar === "\n" || firstChar === "\r") return -1;
      for (let k = startIdx; k < src.length; k++) {
        const c = src[k];
        if (c === "\n" || c === "\r") return -1;
        if (c === "\\") {
          k++;
          continue;
        }
        if (c === "$") {
          if (k + 1 < src.length && src[k + 1] === "$") return -1;
          const prevChar = src[k - 1];
          // Closing $ preceded by whitespace is currency/literal (e.g. "$5 and $10")
          if (prevChar === " " || prevChar === "\t") return -1;
          // Closing $ followed immediately by digit is currency range/list (e.g. "$5-$10", "($5) ($10)")
          if (k + 1 < src.length && src[k + 1] >= "0" && src[k + 1] <= "9") return -1;
          const inner = src.slice(startIdx, k);
          if (!inner || !inner.trim()) return -1;
          return k;
        }
      }
      return -1;
    };

    let afterMath = "";
    for (let i = 0; i < afterInlineCode.length; i++) {
      const ch = afterInlineCode[i];
      if (ch === "\\" && i + 1 < afterInlineCode.length) {
        const nxt = afterInlineCode[i + 1];
        if (nxt === "\\" || nxt === "$") {
          afterMath += ch + nxt;
          i++;
          continue;
        }
        if (nxt === "[") {
          const closeIdx = findClosing(afterInlineCode, i + 2, "\\]", true);
          if (closeIdx !== -1) {
            const expr = afterInlineCode.slice(i + 2, closeIdx).trim();
            if (expr) {
              const id = mathSpans.length;
              mathSpans.push({ expr, displayMode: true });
              afterMath += tokPrefix + "MD" + id + "END";
              i = closeIdx + 1;
              continue;
            }
          }
        }
        if (nxt === "(") {
          const closeIdx = findClosing(afterInlineCode, i + 2, "\\)", false);
          if (closeIdx !== -1) {
            const expr = afterInlineCode.slice(i + 2, closeIdx).trim();
            if (expr) {
              const id = mathSpans.length;
              mathSpans.push({ expr, displayMode: false });
              afterMath += tokPrefix + "MI" + id + "END";
              i = closeIdx + 1;
              continue;
            }
          }
        }
      }

      if (ch === "$") {
        if (afterInlineCode[i + 1] === "$") {
          const closeIdx = findClosing(afterInlineCode, i + 2, "$$", true);
          if (closeIdx !== -1) {
            const expr = afterInlineCode.slice(i + 2, closeIdx).trim();
            if (expr) {
              const id = mathSpans.length;
              mathSpans.push({ expr, displayMode: true });
              afterMath += tokPrefix + "MD" + id + "END";
              i = closeIdx + 1;
              continue;
            }
          }
          // Unclosed $$ (e.g. streaming): keep literal
          afterMath += "$$";
          i++;
          continue;
        }
        const closeIdx = findClosingSingleDollar(afterInlineCode, i + 1);
        if (closeIdx !== -1) {
          const expr = afterInlineCode.slice(i + 1, closeIdx);
          const id = mathSpans.length;
          mathSpans.push({ expr, displayMode: false });
          afterMath += tokPrefix + "MI" + id + "END";
          i = closeIdx;
          continue;
        }
      }

      afterMath += ch;
    }

    return {
      tokPrefix,
      protectedText: afterMath,
      fencedBlocks,
      inlineCodes,
      mathSpans,
    };
  }

  let cachedMarkedInstance = null;
  function getMarkedParser() {
    if (cachedMarkedInstance) return cachedMarkedInstance;
    const mGlobal = typeof marked !== "undefined" ? marked : null;
    if (!mGlobal || !mGlobal.Marked) return null;
    const defaultRenderer = mGlobal.Renderer ? new mGlobal.Renderer() : null;
    const instance = new mGlobal.Marked({ gfm: true, breaks: true });
    instance.use({
      renderer: {
        link(token) {
          const inner = this.parser && this.parser.parseInline ? this.parser.parseInline(token.tokens || []) : escapeHtml(token.text || "");
          const safeHref = sanitizeSafeUrl(token.href);
          if (!safeHref) return inner;
          const titleAttr = token.title ? ' title="' + escapeHtml(token.title) + '"' : "";
          return '<a href="' + escapeHtml(safeHref) + '"' + titleAttr + ' target="_blank" rel="noopener noreferrer">' + inner + "</a>";
        },
        image(token) {
          const safeSrc = sanitizeSafeUrl(token.href);
          const alt = escapeHtml(token.text || "");
          if (!safeSrc) return alt;
          const titleAttr = token.title ? ' title="' + escapeHtml(token.title) + '"' : "";
          return '<img src="' + escapeHtml(safeSrc) + '" alt="' + alt + '"' + titleAttr + " />";
        },
        table(token) {
          if (defaultRenderer && typeof defaultRenderer.table === "function") {
            return '<div class="md-table-wrap">' + defaultRenderer.table.call(this, token) + "</div>";
          }
          return "";
        },
      },
    });
    cachedMarkedInstance = instance;
    return cachedMarkedInstance;
  }

  const SAFE_HTML_TAGS = new Set([
    "p", "br", "hr", "h1", "h2", "h3", "h4", "h5", "h6",
    "strong", "b", "em", "i", "del", "s", "code", "pre",
    "blockquote", "ul", "ol", "li", "input",
    "table", "thead", "tbody", "tr", "th", "td",
    "a", "div", "span", "img",
  ]);

  function fallbackSanitizeHtml(rawHtml) {
    let html = String(rawHtml || "");
    html = html.replace(/<(script|style|iframe|object|embed|form|svg|math)\b[\s\S]*?<\/\1>/gi, "");
    html = html.replace(/<(script|style|iframe|object|embed|form|svg|math)\b[^>]*\/?>/gi, "");

    return html.replace(/<(\/?)([a-zA-Z0-9-]+)([^>]*)>/g, (_, slash, tagRaw, attrsRaw) => {
      const tag = tagRaw.toLowerCase();
      if (!SAFE_HTML_TAGS.has(tag)) return "";
      if (slash) return "</" + tag + ">";

      const attrParts = [];
      const attrRe = /([a-zA-Z0-9_-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
      let m;
      let hasSafeImgSrc = false;
      while ((m = attrRe.exec(attrsRaw || "")) !== null) {
        const attrName = m[1].toLowerCase();
        const attrVal = m[2] != null ? m[2] : (m[3] != null ? m[3] : (m[4] != null ? m[4] : ""));
        if (attrName.startsWith("on") || attrName === "style" || attrName === "srcdoc") continue;
        if (tag === "a") {
          if (attrName === "href") {
            const safe = sanitizeSafeUrl(attrVal);
            if (safe) attrParts.push('href="' + escapeHtml(safe) + '"');
          } else if (attrName === "title") {
            attrParts.push('title="' + escapeHtml(attrVal) + '"');
          } else if (attrName === "target" && attrVal === "_blank") {
            attrParts.push('target="_blank"');
          } else if (attrName === "rel") {
            attrParts.push('rel="noopener noreferrer"');
          }
        } else if (tag === "img") {
          if (attrName === "src") {
            const safe = sanitizeSafeUrl(attrVal);
            if (safe) {
              hasSafeImgSrc = true;
              attrParts.push('src="' + escapeHtml(safe) + '"');
            }
          } else if (attrName === "alt" || attrName === "title") {
            attrParts.push(attrName + '="' + escapeHtml(attrVal) + '"');
          }
        } else if (tag === "input") {
          if (attrName === "type" && attrVal.toLowerCase() === "checkbox") {
            attrParts.push('type="checkbox"');
          } else if (attrName === "checked" || attrName === "disabled") {
            attrParts.push(attrName + '=""');
          }
        } else if (tag === "div" || tag === "span" || tag === "ul" || tag === "li") {
          if (attrName === "class" && /^[a-zA-Z0-9 _-]+$/.test(attrVal)) {
            attrParts.push('class="' + escapeHtml(attrVal) + '"');
          }
        } else if (tag === "th" || tag === "td") {
          if (attrName === "align" && (attrVal === "left" || attrVal === "center" || attrVal === "right")) {
            attrParts.push('align="' + attrVal + '"');
          }
        }
      }
      if (tag === "img" && !hasSafeImgSrc) return "";
      const selfClose = tag === "br" || tag === "hr" || tag === "img" || tag === "input";
      return "<" + tag + (attrParts.length ? " " + attrParts.join(" ") : "") + (selfClose ? " />" : ">");
    });
  }

  function sanitizeMarkdownHtml(rawHtml) {
    const dp = typeof DOMPurify !== "undefined" ? DOMPurify : null;
    if (dp && dp.isSupported && typeof dp.sanitize === "function") {
      return dp.sanitize(rawHtml, {
        ADD_ATTR: ["target", "rel"],
        FORBID_TAGS: ["script", "style", "iframe", "object", "embed", "form"],
        FORBID_ATTR: ["onerror", "onload", "onclick", "onmouseover", "onfocus", "onblur"],
      });
    }
    return fallbackSanitizeHtml(rawHtml);
  }

  function renderKatexFormula(expr, displayMode) {
    const k = typeof katex !== "undefined" ? katex : null;
    if (k && typeof k.renderToString === "function") {
      try {
        return k.renderToString(expr, {
          throwOnError: false,
          displayMode: Boolean(displayMode),
          trust: false,
          strict: false,
        });
      } catch (_) {}
    }
    return displayMode
      ? '<div class="katex-display"><code>' + escapeHtml(expr) + "</code></div>"
      : "<code>" + escapeHtml(expr) + "</code>";
  }

  function renderMarkdown(rawText, codeBlocks) {
    const text = String(rawText == null ? "" : rawText);
    if (!text.trim()) return "";

    const { tokPrefix, protectedText, fencedBlocks, inlineCodes, mathSpans } = protectCodeAndMath(text);

    const parser = getMarkedParser();
    let html = "";
    if (parser && typeof parser.parse === "function") {
      html = parser.parse(protectedText);
    } else if (typeof marked !== "undefined" && typeof marked.parse === "function") {
      html = marked.parse(protectedText, { gfm: true, breaks: true });
    } else {
      html = "<p>" + escapeHtml(protectedText).replace(/\r?\n/g, "<br />") + "</p>";
    }

    html = sanitizeMarkdownHtml(html);

    // Restore display math (unwrap enclosing <p>...</p> when sole child)
    const mdRe = new RegExp("(?:<p>\\s*)?" + tokPrefix + "MD(\\d+)END(?:\\s*</p>)?", "g");
    html = html.replace(mdRe, (_, idx) => {
      const item = mathSpans[Number(idx)];
      return item ? renderKatexFormula(item.expr, true) : "";
    });

    // Restore inline math
    const miRe = new RegExp(tokPrefix + "MI(\\d+)END", "g");
    html = html.replace(miRe, (_, idx) => {
      const item = mathSpans[Number(idx)];
      return item ? renderKatexFormula(item.expr, false) : "";
    });

    // Restore fenced code blocks (unwrap enclosing <p>...</p>)
    const cbRe = new RegExp("(?:<p>\\s*)?" + tokPrefix + "CB(\\d+)END(?:\\s*</p>)?", "g");
    html = html.replace(cbRe, (_, idx) => {
      const blk = fencedBlocks[Number(idx)];
      return blk ? renderCodeBlockHtml(blk.lang, blk.code, codeBlocks) : "";
    });

    // Restore inline code spans
    const icRe = new RegExp(tokPrefix + "IC(\\d+)END", "g");
    html = html.replace(icRe, (_, idx) => {
      const code = inlineCodes[Number(idx)];
      return code != null ? "<code>" + escapeHtml(code) + "</code>" : "";
    });

    return html;
  }

  // ==================== Trace & Message Rendering ====================

  function formatDurationSec(ms) {
    if (!ms || ms < 0) return "";
    return (ms / 1000).toFixed(1) + "s";
  }

  function renderTraceHtml(msg, isStreaming, hasAnswer) {
    const trace = msg && Array.isArray(msg.trace) ? msg.trace : [];
    if (trace.length === 0) return "";

    const thinkSteps = trace.filter((s) => s.type === "think" && String(s.text || "").trim());
    const narrationSteps = trace.filter((s) => s.type === "narration" && String(s.text || "").trim());
    const toolSteps = trace.filter((s) => s.type === "tool");
    const isLiveThink = isStreaming && trace.some((s) => s.type === "think" && !s.closed);
    const hasRunningTool = isStreaming && toolSteps.some((t) => t.status === "running");
    const hasErr = toolSteps.some((t) => t.status === "error");

    let elapsedLabel = "";
    if (msg.thinkElapsedMs) elapsedLabel = formatDurationSec(msg.thinkElapsedMs);
    else if (isLiveThink && msg.thinkStartedAt) elapsedLabel = formatDurationSec(Date.now() - msg.thinkStartedAt);

    let title = "已思考";
    if (hasRunningTool) {
      const activeTool = toolSteps.find((t) => t.status === "running") || toolSteps[toolSteps.length - 1];
      title = "调用 · " + (TOOL_LABELS[activeTool.name] || activeTool.name);
    } else if (isLiveThink) {
      title = "思考中..." + (elapsedLabel ? " " + elapsedLabel : "");
    } else if (thinkSteps.length > 0 && toolSteps.length > 0) {
      title = "已思考" + (elapsedLabel ? " (" + elapsedLabel + ")" : "") + " · " + toolSteps.length + " 个工具";
    } else if (toolSteps.length > 0) {
      title = "已调用 " + toolSteps.length + " 个工具";
    } else if (elapsedLabel) {
      title = "已思考 (" + elapsedLabel + ")";
    } else if (narrationSteps.length > 0) {
      title = "处理步骤";
    }

    const shouldOpen = isStreaming || hasErr || !hasAnswer;
    let inner = "";
    trace.forEach((step) => {
      if (step.type === "think") {
        const txt = String(step.text || "").trim();
        if (!txt && !isStreaming) return;
        inner += '<div class="trace-inline-think">' + escapeHtml(txt) + "</div>";
      } else if (step.type === "narration") {
        const txt = String(step.text || "").trim();
        if (!txt) return;
        inner += '<div class="trace-inline-narration">' + escapeHtml(txt) + "</div>";
      } else if (step.type === "tool") {
        const label = TOOL_LABELS[step.name] || step.name;
        const isRun = step.status === "running";
        const cls = "trace-inline-tool " + (isRun ? "is-running" : (step.status === "error" ? "is-err" : "is-ok"));
        const dur = !isRun && typeof step.duration_ms === "number" ? Math.round(step.duration_ms) + " ms" : (isRun ? "执行中" : "");
        let argsStr = "{}";
        try { argsStr = JSON.stringify(step.arguments || {}, null, 2); } catch (_) {}
        let resStr = "";
        if (step.result !== undefined) {
          try { resStr = JSON.stringify(step.result, null, 2); } catch (_) { resStr = String(step.result); }
        }
        inner +=
          '<details class="' + cls + '"' + (isRun || step.status === "error" ? " open" : "") + ">" +
            '<summary class="trace-inline-tool-summary">' +
              '<span class="trace-summary-left">' +
                '<span class="trace-chevron">▸</span>' +
                '<span class="trace-status-dot"></span>' +
                "<span>" + escapeHtml(label) + "</span>" +
              "</span>" +
              (dur ? '<span class="trace-meta">' + escapeHtml(dur) + "</span>" : "") +
            "</summary>" +
            '<div class="trace-inline-tool-body">' +
              '<div><div class="trace-tool-label">参数</div><pre class="trace-tool-pre">' + escapeHtml(argsStr) + "</pre></div>" +
              (resStr ? '<div><div class="trace-tool-label">结果</div><pre class="trace-tool-pre">' + escapeHtml(resStr) + "</pre></div>" : "") +
            "</div>" +
          "</details>";
      }
    });

    if (!inner) return "";
    return (
      '<div class="agent-trace">' +
        '<details class="trace-master' + (isStreaming ? " is-live" : "") + (hasErr ? " has-err" : "") + '"' + (shouldOpen ? " open" : "") + ">" +
          '<summary class="trace-master-summary">' +
            '<span class="trace-summary-left">' +
              '<span class="trace-chevron">▸</span>' +
              '<span class="trace-status-dot"></span>' +
              "<span>" + escapeHtml(title) + "</span>" +
            "</span>" +
            (elapsedLabel ? '<span class="trace-meta">' + escapeHtml(elapsedLabel) + "</span>" : "") +
          "</summary>" +
          '<div class="trace-master-body"><div class="trace-timeline">' + inner + "</div></div>" +
        "</details>" +
      "</div>"
    );
  }

  function stripThinkAndToolTags(raw) {
    return String(raw || "")
      .replace(/<think>[\s\S]*?<\/think>/g, "")
      .replace(/<think>[\s\S]*$/g, "")
      .replace(/<\/think>/g, "")
      .replace(/<tool_call>[\s\S]*?<\/tool_call>/g, "")
      .replace(/<tool_call>[\s\S]*$/g, "")
      .trim();
  }

  function getMessageCopyText(msg) {
    return stripThinkAndToolTags(msg && msg.content);
  }

  function updateTpsReadout() {
    if (!el.tpsReadout) return;
    if (state.lastTps != null && state.lastTps > 0) {
      el.tpsReadout.textContent = state.lastTps.toFixed(1) + " tok/s";
      el.tpsReadout.classList.remove("hidden");
    } else {
      el.tpsReadout.classList.add("hidden");
    }
  }

  function renderChatView() {
    if (!el.main || !el.chatMessages) return;
    const sess = getActiveSession();
    const isEmpty = !sess || !Array.isArray(sess.messages) || sess.messages.length === 0;
    el.main.classList.toggle("is-empty", isEmpty);
    if (el.chatTitleBar) el.chatTitleBar.textContent = sess && !isEmpty ? (sess.title || "新建对话") : "";
    updateContextMeter();
    updateTpsReadout();

    if (isEmpty) {
      el.chatMessages.innerHTML = "";
      return;
    }

    state.renderedCodeBlocks = [];
    let html = "";
    sess.messages.forEach((m, idx) => {
      if (m.role === "user") {
        html += '<div class="msg-row user"><div class="msg-user-bubble">' + escapeHtml(m.content) + "</div></div>";
      } else {
        const isStreaming = Boolean(m.pending);
        const visible = stripThinkAndToolTags(m.content);
        const traceHtml = renderTraceHtml(m, isStreaming, Boolean(visible));
        const mdHtml = visible ? renderMarkdown(visible) : "";
        const caret = isStreaming ? '<span class="streaming-caret"></span>' : "";
        const metaParts = [];
        if (m.meta && m.meta.latency_ms) metaParts.push(Math.round(m.meta.latency_ms) + " ms");

        html +=
          '<div class="msg-row assistant">' +
            '<div class="msg-assistant-wrap">' +
              '<div class="msg-avatar"><img src="/assets/tinkmind_icon.svg" alt="TinkMind" /></div>' +
              '<div class="msg-assistant-body">' +
                traceHtml +
                mdHtml +
                caret +
                (!isStreaming && visible
                  ? '<div class="msg-footer-meta">' +
                      '<button class="msg-copy-btn" type="button" data-copy-msg-idx="' + idx + '">复制</button>' +
                      metaParts.map((p) => "<span>" + escapeHtml(p) + "</span>").join("<span>·</span>") +
                    "</div>"
                  : "") +
              "</div>" +
            "</div>" +
          "</div>";
      }
    });

    el.chatMessages.innerHTML = html;
    if (el.chatScroll) el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
  }

  // ==================== Open Responses SSE Turn Processor ====================

  function updateSendButtonState() {
    if (!el.btnSend || !el.chatInput) return;
    const active = Boolean(state.activeSessionId && state.activeStreams.has(state.activeSessionId));
    const hasText = el.chatInput.value.trim().length > 0;
    el.btnSend.disabled = !active && !hasText;
    const arrow = el.btnSend.querySelector(".icon-send-arrow");
    const stopSq = el.btnSend.querySelector(".icon-stop-square");
    if (arrow) arrow.classList.toggle("hidden", active);
    if (stopSq) stopSq.classList.toggle("hidden", !active);
    el.btnSend.title = active ? "停止" : "发送 (Enter)";
  }

  function safeParseJsonObject(raw) {
    if (raw && typeof raw === "object" && !Array.isArray(raw)) return raw;
    if (typeof raw !== "string") return {};
    const trimmed = raw.trim();
    if (!trimmed) return {};
    try {
      const parsed = JSON.parse(trimmed);
      return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : { raw: parsed };
    } catch (_) {
      return {};
    }
  }

  function extractItemQuery(item) {
    if (!item || typeof item !== "object") return "";
    if (item.action && typeof item.action.query === "string" && item.action.query.trim()) {
      return item.action.query.trim();
    }
    if (Array.isArray(item.queries) && item.queries.length > 0 && typeof item.queries[0] === "string") {
      return item.queries[0].trim();
    }
    if (typeof item.query === "string") return item.query.trim();
    return "";
  }

  function extractReasoningItemText(item) {
    if (!item || typeof item !== "object") return "";
    const parts = [];
    if (Array.isArray(item.content)) {
      item.content.forEach((c) => {
        if (c && typeof c.text === "string" && c.text) parts.push(c.text);
      });
    }
    if (parts.length === 0 && Array.isArray(item.summary)) {
      item.summary.forEach((c) => {
        if (c && typeof c.text === "string" && c.text) parts.push(c.text);
      });
    }
    if (parts.length === 0 && typeof item.text === "string") parts.push(item.text);
    return parts.join("");
  }

  function createResponsesTurnProcessor(assistantMsg, streamStartMs) {
    let currentThinkStep = null;
    let activeMessageItemId = null;
    let lastCompletedResponse = null;
    let roundCounter = 0;
    const startMs = streamStartMs || Date.now();

    if (!Array.isArray(assistantMsg.trace)) assistantMsg.trace = [];
    if (!Array.isArray(assistantMsg.tokens)) assistantMsg.tokens = [];

    const recordTokenTps = (text, exitStep) => {
      if (text && text.trim()) {
        assistantMsg.tokens.push({ text, exit_step: exitStep || 1 });
      }
      const elapsedSec = Math.max(0.1, (Date.now() - startMs) / 1000);
      state.lastTps = assistantMsg.tokens.length / elapsedSec;
    };

    const closeOpenThink = () => {
      if (currentThinkStep && !currentThinkStep.closed) {
        currentThinkStep.closed = true;
      }
      currentThinkStep = null;
      if (assistantMsg.thinkStartedAt && !assistantMsg.thinkElapsedMs) {
        assistantMsg.thinkElapsedMs = Date.now() - assistantMsg.thinkStartedAt;
      }
    };

    const ensureOpenThink = (itemId) => {
      if (currentThinkStep && !currentThinkStep.closed && (!itemId || !currentThinkStep.item_id || currentThinkStep.item_id === itemId)) {
        if (itemId && !currentThinkStep.item_id) currentThinkStep.item_id = itemId;
        return currentThinkStep;
      }
      closeOpenThink();
      if (!assistantMsg.thinkStartedAt) assistantMsg.thinkStartedAt = Date.now();
      currentThinkStep = {
        type: "think",
        round: roundCounter,
        item_id: itemId || undefined,
        text: "",
        closed: false,
      };
      assistantMsg.trace.push(currentThinkStep);
      return currentThinkStep;
    };

    const demoteMessageToNarration = () => {
      const prior = String(assistantMsg.content || "").trim();
      if (prior) {
        assistantMsg.trace.push({
          type: "narration",
          round: roundCounter,
          text: prior,
        });
      }
      assistantMsg.content = "";
    };

    const findToolStep = (itemId, callId, name) => {
      for (let i = assistantMsg.trace.length - 1; i >= 0; i--) {
        const s = assistantMsg.trace[i];
        if (!s || s.type !== "tool") continue;
        if (itemId && s.item_id === itemId) return s;
        if (callId && s.call_id === callId) return s;
      }
      if (name) {
        for (let i = assistantMsg.trace.length - 1; i >= 0; i--) {
          const s = assistantMsg.trace[i];
          if (s && s.type === "tool" && s.name === name && s.status === "running") return s;
        }
      }
      return null;
    };

    const upsertToolStep = (itemId, callId, name, patch) => {
      let step = findToolStep(itemId, callId, name);
      if (!step) {
        step = {
          type: "tool",
          round: roundCounter,
          item_id: itemId || undefined,
          call_id: callId || itemId || undefined,
          name: name || "tool",
          arguments: {},
          _rawArgs: "",
          status: "running",
        };
        assistantMsg.trace.push(step);
      }
      if (patch && typeof patch === "object") {
        Object.assign(step, patch);
      }
      return step;
    };

    const handleEvent = (eventTypeOrObj, maybePayload) => {
      const ev = maybePayload && typeof maybePayload === "object"
        ? maybePayload
        : (eventTypeOrObj && typeof eventTypeOrObj === "object" ? eventTypeOrObj : null);
      if (!ev) return;
      const evType = typeof eventTypeOrObj === "string" && eventTypeOrObj
        ? eventTypeOrObj
        : String(ev.type || "");

      if (evType === "response.created" || evType === "response.in_progress") {
        return;
      }

      if (evType === "response.output_item.added") {
        const item = ev.item || {};
        if (item.type === "reasoning") {
          ensureOpenThink(item.id);
        } else if (item.type === "message") {
          if (activeMessageItemId !== null && activeMessageItemId !== item.id) {
            demoteMessageToNarration();
            roundCounter++;
          } else if (String(assistantMsg.content || "").trim() && activeMessageItemId === null) {
            demoteMessageToNarration();
          }
          activeMessageItemId = item.id || "msg";
        } else if (item.type === "web_search_call") {
          closeOpenThink();
          demoteMessageToNarration();
          activeMessageItemId = null;
          roundCounter++;
          const q = extractItemQuery(item);
          upsertToolStep(item.id, item.id, "web_search", {
            source: "server",
            arguments: q ? { query: q } : {},
            status: item.status === "failed" ? "error" : (item.status === "completed" ? "ok" : "running"),
          });
        } else if (item.type === "function_call") {
          closeOpenThink();
          demoteMessageToNarration();
          activeMessageItemId = null;
          roundCounter++;
          const rawArgs = typeof item.arguments === "string" ? item.arguments : "";
          const parsedArgs = rawArgs ? safeParseJsonObject(rawArgs) : (item.arguments && typeof item.arguments === "object" ? item.arguments : {});
          upsertToolStep(item.id, item.call_id || item.id, item.name || "tool", {
            source: isClientToolName(item.name) ? "local" : "server",
            arguments: parsedArgs,
            _rawArgs: rawArgs,
            status: "running",
          });
        }
        return;
      }

      if (evType === "response.reasoning_text.delta" || evType === "response.reasoning_summary_text.delta") {
        const d = String(ev.delta || "");
        const step = ensureOpenThink(ev.item_id);
        step.text += d;
        recordTokenTps(d, ev.exit_step);
        return;
      }

      if (evType === "response.reasoning_text.done" || evType === "response.reasoning_summary_text.done") {
        const step = ensureOpenThink(ev.item_id);
        if (!step.text && typeof ev.text === "string" && ev.text) {
          step.text = ev.text;
        }
        closeOpenThink();
        return;
      }

      if (evType === "response.output_text.delta") {
        closeOpenThink();
        if (ev.item_id && activeMessageItemId && ev.item_id !== activeMessageItemId) {
          demoteMessageToNarration();
          activeMessageItemId = ev.item_id;
          roundCounter++;
        } else if (ev.item_id && !activeMessageItemId) {
          activeMessageItemId = ev.item_id;
        }
        const d = String(ev.delta || "");
        assistantMsg.content += d;
        recordTokenTps(d, ev.exit_step);
        return;
      }

      if (evType === "response.output_text.done") {
        closeOpenThink();
        if (typeof ev.text === "string" && ev.text && !assistantMsg.content) {
          assistantMsg.content = ev.text;
        }
        return;
      }

      if (evType === "response.web_search_call.in_progress" || evType === "response.web_search_call.searching") {
        closeOpenThink();
        upsertToolStep(ev.item_id, ev.item_id, "web_search", {
          source: "server",
          status: "running",
        });
        return;
      }

      if (evType === "response.web_search_call.completed") {
        upsertToolStep(ev.item_id, ev.item_id, "web_search", {
          source: "server",
          status: "ok",
        });
        return;
      }

      if (evType === "response.function_call_arguments.delta") {
        const step = upsertToolStep(ev.item_id, ev.call_id, ev.name || "tool", {});
        step._rawArgs = String(step._rawArgs || "") + String(ev.delta || "");
        const parsed = safeParseJsonObject(step._rawArgs);
        if (Object.keys(parsed).length > 0) step.arguments = parsed;
        return;
      }

      if (evType === "response.function_call_arguments.done") {
        const step = upsertToolStep(ev.item_id, ev.call_id, ev.name || "tool", {});
        if (typeof ev.arguments === "string") step._rawArgs = ev.arguments;
        step.arguments = safeParseJsonObject(step._rawArgs || ev.arguments);
        return;
      }

      if (evType === "response.output_item.done") {
        const item = ev.item || {};
        if (item.type === "reasoning") {
          const step = ensureOpenThink(item.id);
          if (!step.text) {
            const txt = extractReasoningItemText(item);
            if (txt) step.text = txt;
          }
          closeOpenThink();
        } else if (item.type === "web_search_call") {
          const q = extractItemQuery(item);
          const isFailed = item.status === "failed" || item.ok === false;
          const patch = {
            source: "server",
            status: isFailed ? "error" : "ok",
          };
          if (q) patch.arguments = { query: q };
          if (item.results !== undefined) {
            patch.result = { source: item.source || "", results: item.results };
          } else if (item.error) {
            patch.result = { error: item.error };
          }
          if (typeof item.duration_ms === "number") patch.duration_ms = item.duration_ms;
          upsertToolStep(item.id, item.id, "web_search", patch);
        } else if (item.type === "function_call") {
          const rawArgs = typeof item.arguments === "string" ? item.arguments : "";
          const parsedArgs = rawArgs ? safeParseJsonObject(rawArgs) : (item.arguments && typeof item.arguments === "object" ? item.arguments : {});
          upsertToolStep(item.id, item.call_id || item.id, item.name || "tool", {
            source: isClientToolName(item.name) ? "local" : "server",
            arguments: parsedArgs,
            _rawArgs: rawArgs,
          });
        } else if (item.type === "message") {
          if (activeMessageItemId === null || activeMessageItemId === item.id) {
            const parts = Array.isArray(item.content) ? item.content : [];
            const msgTxt = parts.map((p) => (p && typeof p.text === "string" ? p.text : "")).join("");
            if (msgTxt && !assistantMsg.content) assistantMsg.content = msgTxt;
          }
        }
        return;
      }

      if (evType === "response.completed") {
        closeOpenThink();
        const resp = ev.response || ev;
        lastCompletedResponse = resp;
        const outputArr = Array.isArray(resp.output) ? resp.output : [];

        // If the completed step ended with tool calls and no trailing message, demote any pre-tool message text
        let lastToolIdx = -1;
        let lastMsgIdx = -1;
        outputArr.forEach((it, idx) => {
          if (!it) return;
          if (it.type === "function_call" || it.type === "web_search_call") lastToolIdx = idx;
          if (it.type === "message") lastMsgIdx = idx;
        });
        if (lastToolIdx > lastMsgIdx) {
          demoteMessageToNarration();
        } else if (typeof resp.output_text === "string" && resp.output_text.trim()) {
          assistantMsg.content = resp.output_text;
        }

        const usage = resp.usage || {};
        const outTok = Number(usage.output_tokens || usage.completion_tokens || 0);
        const tm = resp.tinkmind || {};
        const latMs = Number(tm.latency_ms || 0) || Math.max(1, Date.now() - startMs);
        if (outTok > 0 && latMs > 0) {
          state.lastTps = outTok / (latMs / 1000);
        }
        assistantMsg.meta = {
          latency_ms: latMs,
          output_tokens: outTok || undefined,
          avg_exit_steps: tm.avg_exit_steps,
        };
        return;
      }

      if (evType === "response.failed") {
        closeOpenThink();
        assistantMsg.error = true;
        const errObj = (ev.response && ev.response.error) || ev.error || {};
        const errMsg = typeof errObj === "string" ? errObj : (errObj.message || "请求失败");
        assistantMsg.content += (assistantMsg.content ? "\n\n" : "") + "**错误**：" + errMsg;
      }
    };

    const getLastResponse = () => lastCompletedResponse;
    const resetTurnForNextStep = () => {
      closeOpenThink();
      demoteMessageToNarration();
      activeMessageItemId = null;
      lastCompletedResponse = null;
    };

    return {
      handleEvent,
      getLastResponse,
      resetTurnForNextStep,
      findToolStep,
    };
  }

  // ==================== Send Message & Client Agent Tool Loop ====================

  function buildInitialWorkingInput(sess, userText) {
    const items = [];
    (sess.messages || []).forEach((m) => {
      if (!m || m.pending || m.error) return;
      const content = m.role === "assistant" ? stripThinkAndToolTags(m.content) : String(m.content || "");
      if (!content.trim()) return;
      items.push({
        type: "message",
        role: m.role === "assistant" ? "assistant" : "user",
        content,
      });
    });
    items.push({
      type: "message",
      role: "user",
      content: userText,
    });
    return items;
  }

  function formatOfflineLocalToolMessage(assistantMsg, toolName, args, resultObj) {
    const execRes = executeClientTool(toolName, args);
    assistantMsg.trace.push({
      type: "tool",
      round: 0,
      call_id: "local_" + Date.now().toString(36),
      name: toolName,
      source: "local",
      arguments: execRes.arguments,
      result: execRes.result,
      status: execRes.ok ? "ok" : "error",
      duration_ms: execRes.duration_ms,
    });
    if (execRes.ok) {
      if (toolName === "calculator") {
        assistantMsg.content = "`" + execRes.result.expression + "` = **" + execRes.result.result + "**";
      } else {
        assistantMsg.content = "当前时间：**" + execRes.result.datetime + "**（" + execRes.result.timezone + " · " + execRes.result.weekday + "）";
      }
    } else {
      assistantMsg.error = true;
      assistantMsg.content = "**错误**：" + (execRes.result && execRes.result.error ? execRes.result.error : "本地工具执行失败");
    }
    if (resultObj) Object.assign(resultObj, execRes);
  }

  async function readResponsesSseStream(res, processor, onFrame) {
    const ctype = (res.headers && res.headers.get ? String(res.headers.get("content-type") || "") : "").toLowerCase();
    if (ctype.includes("application/json")) {
      const jsonResp = await res.json();
      if (jsonResp && jsonResp.error) {
        processor.handleEvent("response.failed", { type: "response.failed", error: jsonResp.error });
      } else {
        processor.handleEvent("response.completed", { type: "response.completed", response: jsonResp });
      }
      if (onFrame) onFrame();
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let curEvent = "";
    let dataLines = [];

    const flushBlock = () => {
      if (dataLines.length === 0) {
        curEvent = "";
        return;
      }
      const rawData = dataLines.join("\n").trim();
      const evName = curEvent;
      curEvent = "";
      dataLines = [];
      if (!rawData || rawData === "[DONE]") return;
      try {
        const parsed = JSON.parse(rawData);
        processor.handleEvent(evName || (parsed && parsed.type) || "", parsed);
        if (onFrame) onFrame();
      } catch (_) {}
    };

    const processLines = (lines) => {
      for (let i = 0; i < lines.length; i++) {
        const rawLine = lines[i];
        const line = rawLine.replace(/\r$/, "");
        if (line === "") {
          flushBlock();
          continue;
        }
        if (line.startsWith(":")) continue;
        if (line.startsWith("event:")) {
          curEvent = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      processLines(lines);
    }
    if (buffer) {
      processLines([buffer, ""]);
    } else {
      flushBlock();
    }
  }

  async function sendMessage(overrideText) {
    const text = String(overrideText != null ? overrideText : (el.chatInput ? el.chatInput.value : "")).trim();
    if (!text) return;

    if (text === "/compact") {
      closeAllPopovers(null);
      if (overrideText == null && el.chatInput) {
        el.chatInput.value = "";
        el.chatInput.style.height = "auto";
        updateSendButtonState();
      }
      await compactActiveSession(false);
      return;
    }

    closeAllPopovers(null);
    const sess = ensureActiveSession(text);
    if (state.activeStreams.has(sess.id)) return;

    // Compact context if usage >= 90% of selected model's context window
    const preStats = estimateSessionTokens(true);
    if (preStats.ratio >= COMPACT_TRIGGER_RATIO && sess.messages.length >= 3) {
      await compactActiveSession(true);
    }

    if (overrideText == null && el.chatInput) {
      el.chatInput.value = "";
      el.chatInput.style.height = "auto";
    }

    const workingInput = buildInitialWorkingInput(sess, text);

    sess.messages.push({ role: "user", content: text, timestamp: Date.now() });
    const assistantMsg = {
      role: "assistant",
      content: "",
      trace: [],
      tokens: [],
      pending: true,
      timestamp: Date.now(),
      thinkStartedAt: null,
      thinkElapsedMs: 0,
    };
    sess.messages.push(assistantMsg);
    sess.updatedAt = Date.now();

    renderHistoryList();
    renderChatView();

    const abortController = new AbortController();
    const streamStart = Date.now();
    state.activeStreams.set(sess.id, { abortController, msg: assistantMsg });
    updateSendButtonState();

    if (state.thinkTimerHandle) clearInterval(state.thinkTimerHandle);
    state.thinkTimerHandle = setInterval(() => {
      if (assistantMsg.pending && assistantMsg.thinkStartedAt && !assistantMsg.thinkElapsedMs) {
        if (state.activeSessionId === sess.id) renderChatView();
      }
    }, 300);

    const stop = currentEffortStop();
    const toolsPayload = buildClientToolsPayload();
    const processor = createResponsesTurnProcessor(assistantMsg, streamStart);
    let prevBatchSignature = "";

    try {
      for (let round = 0; round < MAX_CLIENT_TOOL_ROUNDS; round++) {
        if (abortController.signal.aborted) break;

        const payload = {
          model: getSelectedModel().id,
          input: workingInput,
          reasoning: { effort: stop.key },
          enable_thinking: true,
          stream: true,
        };
        if (toolsPayload) {
          payload.tools = toolsPayload;
        }

        const res = await fetch("/v1/responses", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
          signal: abortController.signal,
        });

        if (!res.ok) {
          if (res.status === 503) {
            if (text.startsWith("/calc ")) {
              formatOfflineLocalToolMessage(assistantMsg, "calculator", { expression: text.slice(6).trim() });
              break;
            }
            if (text === "/time" || text.startsWith("/time ")) {
              formatOfflineLocalToolMessage(assistantMsg, "get_current_time", { timezone: text.slice(5).trim() });
              break;
            }
            assistantMsg.error = true;
            assistantMsg.content = "当前暂无可用模型，请稍后重试。";
            break;
          }
          let errMsg = "HTTP " + res.status;
          try {
            const errBody = await res.json();
            const d = errBody && errBody.error;
            if (d) errMsg = typeof d === "string" ? d : (d.message || errMsg);
          } catch (_) {}
          throw new Error(errMsg);
        }

        await readResponsesSseStream(res, processor, () => {
          if (state.activeSessionId === sess.id) renderChatView();
        });

        const completedResp = processor.getLastResponse();
        if (!completedResp || !Array.isArray(completedResp.output)) break;

        const clientCalls = completedResp.output.filter(
          (it) => it && it.type === "function_call" && it.name
        );
        if (clientCalls.length === 0) {
          break;
        }

        const batchSig = clientCalls
          .map((fc) => String(fc.name) + ":" + (typeof fc.arguments === "string" ? fc.arguments : JSON.stringify(fc.arguments || {})))
          .join("|");
        if (batchSig && batchSig === prevBatchSignature) {
          assistantMsg.content = (assistantMsg.content ? assistantMsg.content + "\n\n" : "") + "检测到重复工具调用，已停止继续执行。";
          break;
        }
        prevBatchSignature = batchSig;

        // Preserve reasoning + web_search_call + function_call items in chronological order
        completedResp.output.forEach((outItem) => {
          if (outItem && typeof outItem === "object") {
            workingInput.push(outItem);
          }
        });

        // Execute each client-side tool locally and append function_call_output
        for (let c = 0; c < clientCalls.length; c++) {
          const fc = clientCalls[c];
          const execRes = executeClientTool(fc.name, fc.arguments);
          const traceStep = processor.findToolStep(fc.id, fc.call_id, fc.name);
          if (traceStep) {
            traceStep.source = "local";
            traceStep.arguments = execRes.arguments;
            traceStep.result = execRes.result;
            traceStep.status = execRes.ok ? "ok" : "error";
            traceStep.duration_ms = execRes.duration_ms;
          } else {
            assistantMsg.trace.push({
              type: "tool",
              round,
              item_id: fc.id,
              call_id: fc.call_id || fc.id,
              name: fc.name,
              source: "local",
              arguments: execRes.arguments,
              result: execRes.result,
              status: execRes.ok ? "ok" : "error",
              duration_ms: execRes.duration_ms,
            });
          }

          workingInput.push({
            type: "function_call_output",
            call_id: fc.call_id || fc.id,
            output: JSON.stringify(execRes.result || {}),
          });
        }

        if (state.activeSessionId === sess.id) renderChatView();
        processor.resetTurnForNextStep();
      }
    } catch (err) {
      if (err && err.name !== "AbortError") {
        if (text.startsWith("/calc ")) {
          formatOfflineLocalToolMessage(assistantMsg, "calculator", { expression: text.slice(6).trim() });
        } else if (text === "/time" || text.startsWith("/time ")) {
          formatOfflineLocalToolMessage(assistantMsg, "get_current_time", { timezone: text.slice(5).trim() });
        } else {
          assistantMsg.error = true;
          const msg = err.message || String(err);
          assistantMsg.content += (assistantMsg.content ? "\n\n" : "") + "**连接中断**：" + msg;
        }
      }
    } finally {
      assistantMsg.pending = false;
      if (assistantMsg.thinkStartedAt && !assistantMsg.thinkElapsedMs) {
        assistantMsg.thinkElapsedMs = Date.now() - assistantMsg.thinkStartedAt;
      }
      state.activeStreams.delete(sess.id);
      if (state.thinkTimerHandle && state.activeStreams.size === 0) {
        clearInterval(state.thinkTimerHandle);
        state.thinkTimerHandle = null;
      }
      sess.updatedAt = Date.now();
      saveLocalSessions();
      syncSessionToServer(sess);
      updateSendButtonState();
      if (state.activeSessionId === sess.id) renderChatView();
    }
  }

  // ==================== Health & Tools Modal ====================

  async function refreshHealth() {
    state.lastHealthFetchAt = Date.now();
    try {
      const h = await apiJson("/api/health");
      state.health = h || {};
      state.models = Array.isArray(h && h.models) ? h.models : [];
      if (state.models.length > 0 && !state.models.some((m) => m.id === state.selectedModelId)) {
        state.selectedModelId = state.models[0].id;
        savePrefs();
      }
      syncToolbarAndEffortUI();
    } catch (_) {}
  }

  function buildMergedToolsList(serverTools) {
    const byName = new Map();
    LOCAL_TOOL_META.forEach((lt) => {
      byName.set(String(lt.name).toLowerCase(), { ...lt });
    });
    (Array.isArray(serverTools) ? serverTools : []).forEach((st) => {
      if (!st || !st.enabled || !st.name) return;
      const key = String(st.name).toLowerCase();
      if (byName.has(key)) return;
      byName.set(key, {
        name: st.name,
        label: st.label || TOOL_LABELS[st.name] || st.name,
        description: st.description || "",
        enabled: true,
        scope: "服务端执行",
      });
    });
    return Array.from(byName.values());
  }

  async function loadSandboxTools() {
    let serverTools = [];
    try {
      const data = await apiJson("/api/sandbox/tools");
      serverTools = Array.isArray(data && data.tools) ? data.tools : [];
      state.sandboxTools = serverTools;
    } catch (_) {
      serverTools = [
        { name: "web_search", label: "联网搜索", description: "实时联网检索新闻、百科与公开事实", enabled: true },
      ];
    }

    if (!el.toolsInfoList) return;
    const merged = buildMergedToolsList(serverTools);
    el.toolsInfoList.innerHTML = merged
      .map((t) =>
        '<div class="tool-info-row">' +
          '<span class="tool-info-icon">' + escapeHtml(TOOL_ICONS[t.name] || "⚙") + "</span>" +
          '<div class="tool-info-meta">' +
            '<div class="tool-info-head">' +
              '<span class="tool-info-name">' + escapeHtml(t.label || t.name) + "</span>" +
              '<span class="tool-info-scope">' + escapeHtml(t.scope || "服务端执行") + "</span>" +
            "</div>" +
            '<div class="tool-info-desc">' + escapeHtml(t.description || "") + "</div>" +
          "</div>" +
        "</div>"
      )
      .join("");
  }

  // ==================== Event Bindings ====================

  function bindEvents() {
    if (el.btnSidebarCollapse) {
      el.btnSidebarCollapse.addEventListener("click", () => {
        state.sidebarCollapsed = true;
        applySidebarState();
      });
    }
    if (el.btnSidebarExpand) {
      el.btnSidebarExpand.addEventListener("click", () => {
        state.sidebarCollapsed = false;
        applySidebarState();
      });
    }
    if (el.btnSearchToggle && el.searchWrap) {
      el.btnSearchToggle.addEventListener("click", () => {
        el.searchWrap.classList.toggle("hidden");
        if (!el.searchWrap.classList.contains("hidden") && el.searchInput) el.searchInput.focus();
      });
    }
    if (el.searchInput) {
      el.searchInput.addEventListener("input", () => {
        state.searchQuery = el.searchInput.value;
        renderHistoryList();
      });
    }

    const startNewChat = () => {
      state.activeSessionId = null;
      closeAllPopovers(null);
      renderHistoryList();
      renderChatView();
      if (el.chatInput) el.chatInput.focus();
    };
    if (el.btnNewChat) el.btnNewChat.addEventListener("click", startNewChat);
    if (el.brandHome) el.brandHome.addEventListener("click", startNewChat);

    if (el.historyList) {
      el.historyList.addEventListener("click", (e) => {
        const actionBtn = e.target.closest("[data-action]");
        if (actionBtn) {
          e.stopPropagation();
          const sid = actionBtn.dataset.sid;
          if (actionBtn.dataset.action === "delete") deleteSession(sid);
          else if (actionBtn.dataset.action === "rename") renameSession(sid);
          return;
        }
        const item = e.target.closest("[data-sid]");
        if (item) {
          state.activeSessionId = item.dataset.sid;
          renderHistoryList();
          renderChatView();
          updateSendButtonState();
        }
      });
    }

    if (el.btnPrefsToggle) {
      el.btnPrefsToggle.addEventListener("click", (e) => {
        e.stopPropagation();
        togglePopover(el.prefsPopover, el.btnPrefsToggle);
      });
    }
    if (el.btnToolsModal && el.toolsModal) {
      el.btnToolsModal.addEventListener("click", () => {
        closeAllPopovers(null);
        loadSandboxTools();
        el.toolsModal.classList.remove("hidden");
      });
    }
    if (el.btnCloseToolsModal && el.toolsModal) {
      el.btnCloseToolsModal.addEventListener("click", () => el.toolsModal.classList.add("hidden"));
      el.toolsModal.addEventListener("click", (e) => {
        if (e.target === el.toolsModal) el.toolsModal.classList.add("hidden");
      });
    }

    if (el.btnCloseRenameModal) el.btnCloseRenameModal.addEventListener("click", closeRenameModal);
    if (el.btnRenameCancel) el.btnRenameCancel.addEventListener("click", closeRenameModal);
    if (el.btnRenameSave) el.btnRenameSave.addEventListener("click", commitRenameSession);
    if (el.renameModal) {
      el.renameModal.addEventListener("click", (e) => {
        if (e.target === el.renameModal) closeRenameModal();
      });
    }
    if (el.renameModalInput) {
      el.renameModalInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.isComposing) {
          e.preventDefault();
          commitRenameSession();
        }
      });
    }

    if (el.btnEffortTrigger) {
      el.btnEffortTrigger.addEventListener("click", (e) => {
        e.stopPropagation();
        togglePopover(el.effortPopover, el.btnEffortTrigger);
      });
    }
    if (el.btnVialTrigger) {
      el.btnVialTrigger.addEventListener("click", (e) => {
        e.stopPropagation();
        updateContextMeter();
        togglePopover(el.vialPopover, el.btnVialTrigger);
      });
    }

    if (typeof document !== "undefined") {
      document.addEventListener("click", (e) => {
        if (!e.target.closest(".optical-popover")) {
          closeAllPopovers(null);
        }
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
          closeAllPopovers(null);
          if (el.toolsModal) el.toolsModal.classList.add("hidden");
          closeRenameModal();
        }
      });
      document.querySelectorAll("[data-theme-choice]").forEach((btn) => {
        btn.addEventListener("click", () => applyTheme(btn.dataset.themeChoice));
      });
      document.querySelectorAll(".effort-tick").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.effortIdx = Number(btn.dataset.effortIdx);
          savePrefs();
          syncToolbarAndEffortUI();
        });
      });
    }

    if (el.modelList) {
      el.modelList.addEventListener("click", (e) => {
        const opt = e.target.closest("[data-model-id]");
        if (!opt) return;
        state.selectedModelId = opt.dataset.modelId;
        savePrefs();
        syncToolbarAndEffortUI();
      });
    }

    if (el.effortSlider) {
      el.effortSlider.addEventListener("input", () => {
        state.effortIdx = Number(el.effortSlider.value);
        savePrefs();
        syncToolbarAndEffortUI();
      });
    }

    // Workflow command clicks & Vial compact button (insert-only on slash selection)
    if (el.quickPopover) {
      el.quickPopover.addEventListener("click", (e) => {
        const item = e.target.closest("[data-cmd]");
        if (!item) return;
        insertSlashCommand(item.dataset.cmd);
      });
    }
    if (el.btnCompactNow) {
      el.btnCompactNow.addEventListener("click", () => {
        closeAllPopovers(null);
        compactActiveSession(false);
      });
    }

    if (el.chatInput) {
      el.chatInput.addEventListener("input", () => {
        el.chatInput.style.height = "auto";
        el.chatInput.style.height = Math.min(180, el.chatInput.scrollHeight) + "px";
        updateSendButtonState();
        updateContextMeter();

        const val = el.chatInput.value.trim();
        if (val.startsWith("/") && !val.includes(" ") && !val.includes("\n")) {
          const matches = filteredWorkflowCommands();
          if (matches.length > 0) {
            state.slashSelectedIdx = 0;
            renderQuickPopover(matches);
            if (el.quickPopover) el.quickPopover.classList.remove("hidden");
          } else if (el.quickPopover) {
            el.quickPopover.classList.add("hidden");
          }
        } else if (el.quickPopover && !el.quickPopover.classList.contains("hidden")) {
          el.quickPopover.classList.add("hidden");
        }
      });

      el.chatInput.addEventListener("keydown", (e) => {
        const slashOpen = Boolean(el.quickPopover && !el.quickPopover.classList.contains("hidden"));
        const matches = slashOpen ? filteredWorkflowCommands() : [];
        if (slashOpen && matches.length > 0) {
          if (e.key === "ArrowDown") {
            e.preventDefault();
            state.slashSelectedIdx = (state.slashSelectedIdx + 1) % matches.length;
            renderQuickPopover(matches);
            return;
          }
          if (e.key === "ArrowUp") {
            e.preventDefault();
            state.slashSelectedIdx = (state.slashSelectedIdx - 1 + matches.length) % matches.length;
            renderQuickPopover(matches);
            return;
          }
          if (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey && !e.isComposing)) {
            e.preventDefault();
            const chosen = matches[state.slashSelectedIdx] || matches[0];
            if (chosen) insertSlashCommand(chosen.cmd);
            return;
          }
        }
        if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
          e.preventDefault();
          sendMessage();
        }
      });
    }

    if (el.btnSend) {
      el.btnSend.addEventListener("click", () => {
        const active = state.activeSessionId && state.activeStreams.get(state.activeSessionId);
        if (active && active.abortController) {
          active.abortController.abort();
        } else {
          sendMessage();
        }
      });
    }

    if (el.chatMessages) {
      el.chatMessages.addEventListener("click", (e) => {
        const copyCodeBtn = e.target.closest("[data-copy-idx]");
        if (copyCodeBtn) {
          const b = state.renderedCodeBlocks[Number(copyCodeBtn.dataset.copyIdx)];
          if (b) copyToClipboard(b.code);
          return;
        }
        const previewBtn = e.target.closest("[data-preview-idx]");
        if (previewBtn) {
          const b = state.renderedCodeBlocks[Number(previewBtn.dataset.previewIdx)];
          if (b) openPreviewDrawer(b.lang, b.code);
          return;
        }
        const copyMsgBtn = e.target.closest("[data-copy-msg-idx]");
        if (copyMsgBtn) {
          const sess = getActiveSession();
          const m = sess && sess.messages[Number(copyMsgBtn.dataset.copyMsgIdx)];
          if (m) copyToClipboard(getMessageCopyText(m));
        }
      });
    }

    if (el.btnPreviewClose && el.previewDrawer) {
      el.btnPreviewClose.addEventListener("click", () => el.previewDrawer.classList.add("hidden"));
    }
    if (el.btnPreviewRefresh) {
      el.btnPreviewRefresh.addEventListener("click", () => {
        if (state.previewCode) openPreviewDrawer(state.previewLang, state.previewCode);
      });
    }
    if (typeof window !== "undefined" && window.addEventListener) {
      window.addEventListener("focus", () => {
        if (Date.now() - state.lastHealthFetchAt >= 3000) {
          refreshHealth();
        }
      });
    }
  }

  // ==================== Init ====================

  function init() {
    if (!el.app || !el.chatInput) return;
    loadPrefs();
    applyTheme(state.theme);
    applySidebarState();
    syncToolbarAndEffortUI();
    loadLocalSessions();
    renderHistoryList();
    renderChatView();
    updateSendButtonState();
    bindEvents();
    refreshHealth();
    loadSandboxTools();
    hydrateServerSessions();
    setInterval(refreshHealth, 15000);
  }

  if (typeof globalThis !== "undefined") {
    globalThis.__tinkmindTestHooks = {
      renderMarkdown,
      renderCodeBlockHtml,
      renderTraceHtml,
      stripThinkAndToolTags,
      getMessageCopyText,
      createResponsesTurnProcessor,
      execLocalCalculator,
      execLocalGetCurrentTime,
      executeClientTool,
      buildLocalExtractiveSummary,
      buildClientToolsPayload,
      buildMergedToolsList,
      sanitizeSafeUrl,
      state,
      refreshHealth,
      getSelectedModel,
      renderModelSelector,
    };
  }

  init();
})();
