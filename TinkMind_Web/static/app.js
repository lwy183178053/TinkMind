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
  const NARROW_SIDEBAR_BREAKPOINT = 1200;
  const NARROW_SIDEBAR_QUERY = "(max-width: " + NARROW_SIDEBAR_BREAKPOINT + "px)";
  const SCROLL_BOTTOM_THRESHOLD = 48;
  const MAX_COMPOSER_TEXTAREA_HEIGHT = 200;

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
    desktopSidebarCollapsed: false,
    isNarrowViewport: false,
    narrowSidebarOpen: false,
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
    chatAutoFollow: true,
    smoothScrollingToBottom: false,
  };

  const $ = (id) => (typeof document !== "undefined" && document.getElementById ? document.getElementById(id) : null);

  const el = {
    app: $("app"),
    sidebar: $("sidebar"),
    sidebarBackdrop: $("sidebar-backdrop"),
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
    composerStage: $("composer-stage"),
    composerCard: $("composer-card"),
    btnScrollBottom: $("btn-scroll-bottom"),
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

  function detectNarrowViewport() {
    if (typeof window === "undefined") return false;
    if (typeof window.matchMedia === "function") {
      try {
        return Boolean(window.matchMedia(NARROW_SIDEBAR_QUERY).matches);
      } catch (_) {}
    }
    if (typeof window.innerWidth === "number" && Number.isFinite(window.innerWidth)) {
      return window.innerWidth <= NARROW_SIDEBAR_BREAKPOINT;
    }
    return false;
  }

  function withoutSidebarTransition(fn) {
    if (!el.app || !el.app.classList) {
      fn();
      return;
    }
    el.app.classList.add("sidebar-no-transition");
    try {
      fn();
      if (typeof el.app.offsetWidth === "number") {
        void el.app.offsetWidth;
      }
    } finally {
      el.app.classList.remove("sidebar-no-transition");
    }
  }

  function applySidebarState(persistDesktop) {
    if (
      state.sidebarCollapsed &&
      el.sidebar &&
      typeof el.sidebar.contains === "function" &&
      typeof document !== "undefined" &&
      document.activeElement &&
      el.sidebar.contains(document.activeElement) &&
      typeof document.activeElement.blur === "function"
    ) {
      document.activeElement.blur();
    }
    if (el.app) {
      el.app.classList.toggle("sidebar-collapsed", state.sidebarCollapsed);
      el.app.classList.toggle("sidebar-overlay", state.isNarrowViewport);
    }
    if (el.sidebar) {
      if (typeof el.sidebar.setAttribute === "function") {
        el.sidebar.setAttribute("aria-hidden", state.sidebarCollapsed ? "true" : "false");
      }
      if ("inert" in el.sidebar) {
        el.sidebar.inert = state.sidebarCollapsed;
      }
    }
    if (el.sidebarBackdrop && typeof el.sidebarBackdrop.setAttribute === "function") {
      el.sidebarBackdrop.setAttribute("aria-hidden", "true");
    }
    if (el.btnSidebarExpand && typeof el.btnSidebarExpand.setAttribute === "function") {
      el.btnSidebarExpand.setAttribute("aria-expanded", state.sidebarCollapsed ? "false" : "true");
    }
    if (persistDesktop) {
      try {
        localStorage.setItem(STORAGE_KEY_SIDEBAR, state.desktopSidebarCollapsed ? "1" : "0");
      } catch (_) {}
    }
  }

  function setSidebarCollapsed(collapsed) {
    const next = Boolean(collapsed);
    if (state.isNarrowViewport) {
      state.narrowSidebarOpen = !next;
      state.sidebarCollapsed = next;
      closeAllPopovers(null);
      applySidebarState(false);
    } else {
      state.desktopSidebarCollapsed = next;
      state.sidebarCollapsed = next;
      if (next) closeAllPopovers(null);
      applySidebarState(true);
    }
  }

  function closeNarrowSidebarIfOpen() {
    if (state.isNarrowViewport && !state.sidebarCollapsed) {
      setSidebarCollapsed(true);
    }
  }

  function syncViewportSidebarMode(isInitial) {
    const nextNarrow = detectNarrowViewport();
    const prevNarrow = Boolean(state.isNarrowViewport);
    state.isNarrowViewport = nextNarrow;

    if (isInitial) {
      state.narrowSidebarOpen = false;
      state.sidebarCollapsed = nextNarrow ? true : state.desktopSidebarCollapsed;
      withoutSidebarTransition(() => applySidebarState(false));
      return;
    }

    if (nextNarrow !== prevNarrow) {
      state.narrowSidebarOpen = false;
      closeAllPopovers(null);
      state.sidebarCollapsed = nextNarrow ? true : state.desktopSidebarCollapsed;
      withoutSidebarTransition(() => applySidebarState(false));
    }
  }

  function loadPrefs() {
    try {
      const savedTheme = localStorage.getItem(STORAGE_KEY_THEME);
      if (savedTheme === "dark" || savedTheme === "light") {
        state.theme = savedTheme;
      }
      state.desktopSidebarCollapsed = localStorage.getItem(STORAGE_KEY_SIDEBAR) === "1";
      state.sidebarCollapsed = state.desktopSidebarCollapsed;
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
        .map((m) => {
          const cleanTrace = Array.isArray(m.trace)
            ? m.trace
                .filter((t) => t && typeof t === "object")
                .map((t) => {
                  const cp = { ...t };
                  delete cp._startedAt;
                  delete cp._rawArgs;
                  return cp;
                })
            : undefined;
          const thinkMs = Number(m.thinkElapsedMs || 0);
          return {
            role: m.role,
            content: String(m.content || ""),
            trace: cleanTrace,
            meta: m.meta || undefined,
            thinkElapsedMs: Number.isFinite(thinkMs) && thinkMs > 0 ? Math.round(thinkMs) : undefined,
            timestamp: m.timestamp || Date.now(),
            error: Boolean(m.error),
          };
        });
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
      el.btnCompactNow.disabled =
        state.isCompacting ||
        !sess ||
        sess.messages.length < 3 ||
        state.activeStreams.has(sess.id);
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
    if (state.activeStreams.has(sess.id)) {
      if (!isThresholdTriggered) showToast("正在生成回复，请稍后再压缩");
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
    el.chatInput.style.height = Math.min(MAX_COMPOSER_TEXTAREA_HEIGHT, el.chatInput.scrollHeight) + "px";
    syncComposerLayoutMetrics();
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
    syncComposerLayoutMetrics();
    syncScrollBottomButton();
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
      '<div class="code-block" data-code-lang="' + escapeHtml(cleanLang) + '">' +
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

  const BARE_LATEX_MATH_ENVS = new Set([
    "equation", "equation*",
    "align", "align*",
    "alignat", "alignat*",
    "gather", "gather*",
    "aligned", "gathered",
    "cases",
    "matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix",
    "CD",
  ]);

  function matchFenceOpenLine(line, allowListIndent) {
    const bqM = line.match(/^(\s{0,3}(?:>\s*)+)(\s*)(`{3,}|~{3,})(.*)$/);
    if (bqM) {
      const marker = bqM[3];
      const info = bqM[4] || "";
      if (marker[0] === "`" && info.includes("`")) return null;
      const bqDepth = (bqM[1].match(/>/g) || []).length;
      return {
        prefix: bqM[1] + bqM[2],
        bqDepth,
        indentLen: bqM[2].length,
        marker,
        info,
        isTopLevel: false,
      };
    }
    const maxIndent = allowListIndent ? 8 : 3;
    const m = line.match(/^(\s*)(`{3,}|~{3,})(.*)$/);
    if (!m) return null;
    const indent = m[1];
    if (indent.includes("\t")) {
      if (!allowListIndent) return null;
    } else if (indent.length > maxIndent) {
      return null;
    }
    const marker = m[2];
    const info = m[3] || "";
    if (marker[0] === "`" && info.includes("`")) return null;
    return {
      prefix: indent,
      bqDepth: 0,
      indentLen: indent.length,
      marker,
      info,
      isTopLevel: !indent.includes("\t") && indent.length <= 3,
    };
  }

  function stripFenceLinePrefix(line, bqDepth, indentLen) {
    let s = line;
    for (let d = 0; d < bqDepth; d++) {
      const m = s.match(/^\s{0,3}>\s?(.*)$/);
      if (!m) break;
      s = m[1];
    }
    if (indentLen > 0) {
      let cut = 0;
      while (cut < indentLen && cut < s.length && (s[cut] === " " || s[cut] === "\t")) cut++;
      s = s.slice(cut);
    }
    return s;
  }

  function isFenceCloseLine(line, fenceChar, fenceLen, bqDepth, indentLen) {
    let s = line;
    if (bqDepth > 0) {
      for (let d = 0; d < bqDepth; d++) {
        const m = s.match(/^\s{0,3}>\s?(.*)$/);
        if (!m) return false;
        s = m[1];
      }
    }
    const cm = s.match(/^(\s*)(`{3,}|~{3,})\s*$/);
    if (!cm) return false;
    if (cm[1].length > indentLen + 3) return false;
    return cm[2][0] === fenceChar && cm[2].length >= fenceLen;
  }

  function findClosingLatexEnv(src, fromIdx, envName) {
    const openTag = "\\begin{" + envName + "}";
    const closeTag = "\\end{" + envName + "}";
    let depth = 1;
    let pos = fromIdx;
    while (pos < src.length) {
      const nextClose = src.indexOf(closeTag, pos);
      if (nextClose === -1) return -1;
      const nextOpen = src.indexOf(openTag, pos);
      if (nextOpen !== -1 && nextOpen < nextClose) {
        let bs = 0;
        for (let k = nextOpen - 1; k >= 0 && src.charCodeAt(k) === 92; k--) bs++;
        if (bs % 2 === 0) depth++;
        pos = nextOpen + openTag.length;
        continue;
      }
      let bs = 0;
      for (let k = nextClose - 1; k >= 0 && src.charCodeAt(k) === 92; k--) bs++;
      if (bs % 2 === 0) {
        depth--;
        if (depth === 0) return nextClose;
      }
      pos = nextClose + closeTag.length;
    }
    return -1;
  }

  function stripBlockquoteFromMath(src, openIdx, rawExpr) {
    if (!rawExpr.includes("\n")) return rawExpr.trim();
    const lineStart = src.lastIndexOf("\n", openIdx - 1) + 1;
    const beforeOnLine = src.slice(lineStart, openIdx);
    if (!/^\s{0,3}(?:>\s?)+$/.test(beforeOnLine)) return rawExpr.trim();
    return rawExpr
      .split("\n")
      .map((ln) => ln.replace(/^\s{0,3}(?:>\s?)+/, ""))
      .join("\n")
      .trim();
  }

  function protectCodeAndMath(rawText) {
    let tokPrefix = "TMTOK";
    while (rawText.includes(tokPrefix)) tokPrefix += "X";

    const fencedBlocks = [];
    const inlineCodes = [];
    const mathSpans = [];

    // 1. Protect fenced code blocks (``` or ~~~, including list-indented, blockquoted, and unclosed mid-stream)
    const lines = rawText.split(/\r?\n/);
    const nonFenceSegments = [];
    let textBuf = [];
    let inFence = false;
    let fenceChar = "`";
    let fenceLen = 3;
    let fenceLang = "text";
    let fencePrefix = "";
    let fenceBqDepth = 0;
    let fenceIndentLen = 0;
    let inListCtx = false;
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
        const open = matchFenceOpenLine(line, inListCtx);
        if (open) {
          flushTextBuf();
          inFence = true;
          fenceChar = open.marker[0];
          fenceLen = open.marker.length;
          fenceLang = (open.info.trim().split(/\s+/)[0] || "text").trim() || "text";
          fencePrefix = open.prefix;
          fenceBqDepth = open.bqDepth;
          fenceIndentLen = open.indentLen;
          codeBuf = [];
          continue;
        }
        const trimmed = line.trim();
        if (/^\s{0,3}(?:[-*+]|\d+[.)])\s+/.test(line) && !/^\s{0,3}(?:[-*]\s*){3,}$/.test(line)) {
          inListCtx = true;
        } else if (trimmed !== "" && !/^(?: {2,}|\t)/.test(line)) {
          inListCtx = false;
        }
        textBuf.push(line);
      } else {
        if (isFenceCloseLine(line, fenceChar, fenceLen, fenceBqDepth, fenceIndentLen)) {
          const id = fencedBlocks.length;
          fencedBlocks.push({ lang: fenceLang, code: codeBuf.join("\n") });
          nonFenceSegments.push(fencePrefix + tokPrefix + "CB" + id + "END");
          inFence = false;
          codeBuf = [];
          continue;
        }
        codeBuf.push(stripFenceLinePrefix(line, fenceBqDepth, fenceIndentLen));
      }
    }
    if (inFence) {
      const id = fencedBlocks.length;
      fencedBlocks.push({ lang: fenceLang, code: codeBuf.join("\n") });
      nonFenceSegments.push(fencePrefix + tokPrefix + "CB" + id + "END");
    } else {
      flushTextBuf();
    }

    const codeProtectedText = nonFenceSegments.join("\n");

    // 2. Protect inline code spans (`...`) BEFORE math extraction
    let afterInlineCode = codeProtectedText;
    if (codeProtectedText.indexOf("`") !== -1) {
      const icParts = [];
      let plainStart = 0;
      let noMoreSingleBacktick = false;
      for (let i = 0; i < codeProtectedText.length; i++) {
        const ch = codeProtectedText[i];
        if (ch === "\\" && i + 1 < codeProtectedText.length && codeProtectedText[i + 1] === "`") {
          i++;
          continue;
        }
        if (ch === "`") {
          let tickCount = 1;
          while (i + tickCount < codeProtectedText.length && codeProtectedText[i + tickCount] === "`") {
            tickCount++;
          }
          let closePos = -1;
          if (!(tickCount === 1 && noMoreSingleBacktick)) {
            closePos = findMatchingBackticks(codeProtectedText, i + tickCount, tickCount);
            if (closePos === -1 && tickCount === 1) noMoreSingleBacktick = true;
          }
          if (closePos !== -1) {
            let inner = codeProtectedText.slice(i + tickCount, closePos);
            if (!inner.includes("\n\n")) {
              inner = inner.replace(/\r?\n/g, " ");
              if (inner.length >= 2 && inner.startsWith(" ") && inner.endsWith(" ") && inner.trim().length > 0) {
                inner = inner.slice(1, -1);
              }
              if (i > plainStart) icParts.push(codeProtectedText.slice(plainStart, i));
              const id = inlineCodes.length;
              inlineCodes.push(inner);
              icParts.push(tokPrefix + "IC" + id + "END");
              i = closePos + tickCount - 1;
              plainStart = i + 1;
              continue;
            }
          }
          i += tickCount - 1;
        }
      }
      if (plainStart < codeProtectedText.length) {
        icParts.push(codeProtectedText.slice(plainStart));
      }
      afterInlineCode = icParts.join("");
    }

    // 3. Extract math spans ($$...$$, \[...\], \(...\), bare \begin{env}...\end{env}, and currency-guarded $...$)
    const findClosing = (src, startIdx, delim, allowNewlines) => {
      const d0 = delim.charCodeAt(0);
      const d1 = delim.length > 1 ? delim.charCodeAt(1) : -1;
      const isDollar = d0 === 36;
      const isCloseParen = delim === "\\)";
      const limit = src.length - delim.length;
      for (let k = startIdx; k <= limit; k++) {
        const code = src.charCodeAt(k);
        if (!allowNewlines && code === 10) return -1;
        if (code === 92 && k + 1 < src.length) {
          const nextCode = src.charCodeAt(k + 1);
          if (nextCode === 92) {
            k++;
            continue;
          }
          if (isDollar && nextCode === 36) {
            k++;
            continue;
          }
        }
        if (code === d0 && (d1 === -1 || src.charCodeAt(k + 1) === d1)) {
          if (delim === "$" && src.charCodeAt(k + 1) === 36) continue;
          return k;
        }
        if (allowNewlines && code === 10 && src.charCodeAt(k + 1) === 10 && isCloseParen) {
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

    let afterMath = afterInlineCode;
    if (afterInlineCode.indexOf("$") !== -1 || afterInlineCode.indexOf("\\") !== -1) {
      const mathParts = [];
      let plainStart = 0;
      let noMoreDoubleDollar = false;
      let noMoreCloseBracket = false;
      let noMoreCloseParen = false;
      const noMoreEndEnv = new Set();
      for (let i = 0; i < afterInlineCode.length; i++) {
        const ch = afterInlineCode[i];
        if (ch === "\\" && i + 1 < afterInlineCode.length) {
          const nxt = afterInlineCode[i + 1];
          if (nxt === "\\" || nxt === "$") {
            i++;
            continue;
          }
          if (nxt === "[" && !noMoreCloseBracket) {
            const closeIdx = findClosing(afterInlineCode, i + 2, "\\]", true);
            if (closeIdx !== -1) {
              const expr = stripBlockquoteFromMath(afterInlineCode, i, afterInlineCode.slice(i + 2, closeIdx));
              if (expr) {
                if (i > plainStart) mathParts.push(afterInlineCode.slice(plainStart, i));
                const id = mathSpans.length;
                mathSpans.push({ expr, displayMode: true });
                mathParts.push(tokPrefix + "MD" + id + "END");
                i = closeIdx + 1;
                plainStart = i + 1;
                continue;
              }
            } else {
              noMoreCloseBracket = true;
            }
          }
          if (nxt === "(" && !noMoreCloseParen) {
            const closeIdx = findClosing(afterInlineCode, i + 2, "\\)", true);
            if (closeIdx !== -1) {
              const expr = afterInlineCode.slice(i + 2, closeIdx).trim();
              if (expr) {
                if (i > plainStart) mathParts.push(afterInlineCode.slice(plainStart, i));
                const id = mathSpans.length;
                mathSpans.push({ expr, displayMode: false });
                mathParts.push(tokPrefix + "MI" + id + "END");
                i = closeIdx + 1;
                plainStart = i + 1;
                continue;
              }
            } else if (afterInlineCode.indexOf("\\)", i + 2) === -1) {
              noMoreCloseParen = true;
            }
          }
          if (nxt === "b" && afterInlineCode.startsWith("\\begin{", i)) {
            const envM = afterInlineCode.slice(i + 7, i + 32).match(/^([a-zA-Z]+\*?)\}/);
            if (envM && BARE_LATEX_MATH_ENVS.has(envM[1]) && !noMoreEndEnv.has(envM[1])) {
              const envName = envM[1];
              const openEnd = i + 7 + envName.length + 1;
              const closeIdx = findClosingLatexEnv(afterInlineCode, openEnd, envName);
              if (closeIdx !== -1) {
                const fullEnd = closeIdx + 5 + envName.length + 1; // "\end{" + envName + "}"
                const expr = stripBlockquoteFromMath(afterInlineCode, i, afterInlineCode.slice(i, fullEnd));
                if (expr) {
                  if (i > plainStart) mathParts.push(afterInlineCode.slice(plainStart, i));
                  const id = mathSpans.length;
                  mathSpans.push({ expr, displayMode: true });
                  mathParts.push(tokPrefix + "MD" + id + "END");
                  i = fullEnd - 1;
                  plainStart = i + 1;
                  continue;
                }
              } else {
                noMoreEndEnv.add(envName);
              }
            }
          }
        }

        if (ch === "$") {
          if (afterInlineCode[i + 1] === "$") {
            if (!noMoreDoubleDollar) {
              const closeIdx = findClosing(afterInlineCode, i + 2, "$$", true);
              if (closeIdx !== -1) {
                const expr = stripBlockquoteFromMath(afterInlineCode, i, afterInlineCode.slice(i + 2, closeIdx));
                if (expr) {
                  if (i > plainStart) mathParts.push(afterInlineCode.slice(plainStart, i));
                  const id = mathSpans.length;
                  mathSpans.push({ expr, displayMode: true });
                  mathParts.push(tokPrefix + "MD" + id + "END");
                  i = closeIdx + 1;
                  plainStart = i + 1;
                  continue;
                }
              } else {
                noMoreDoubleDollar = true;
              }
            }
            // Unclosed $$ (e.g. streaming): keep literal
            i++;
            continue;
          }
          const closeIdx = findClosingSingleDollar(afterInlineCode, i + 1);
          if (closeIdx !== -1) {
            const expr = afterInlineCode.slice(i + 1, closeIdx);
            if (i > plainStart) mathParts.push(afterInlineCode.slice(plainStart, i));
            const id = mathSpans.length;
            mathSpans.push({ expr, displayMode: false });
            mathParts.push(tokPrefix + "MI" + id + "END");
            i = closeIdx;
            plainStart = i + 1;
            continue;
          }
        }
      }
      if (plainStart < afterInlineCode.length) {
        mathParts.push(afterInlineCode.slice(plainStart));
      }
      afterMath = mathParts.join("");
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
        } else if (tag === "ol") {
          if (attrName === "start" && /^\d+$/.test(attrVal)) {
            attrParts.push('start="' + attrVal + '"');
          } else if (attrName === "class" && /^[a-zA-Z0-9 _-]+$/.test(attrVal)) {
            attrParts.push('class="' + escapeHtml(attrVal) + '"');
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
        ADD_ATTR: ["target", "rel", "start"],
        FORBID_TAGS: ["script", "style", "iframe", "object", "embed", "form"],
        FORBID_ATTR: ["onerror", "onload", "onclick", "onmouseover", "onfocus", "onblur"],
      });
    }
    return fallbackSanitizeHtml(rawHtml);
  }

  const KATEX_CACHE_MAX = 2000;
  const katexFormulaCache = new Map();

  function renderKatexFormula(expr, displayMode) {
    const k = typeof katex !== "undefined" ? katex : null;
    if (k && typeof k.renderToString === "function") {
      const cacheKey = (displayMode ? "D:" : "I:") + expr;
      const cached = katexFormulaCache.get(cacheKey);
      if (cached !== undefined) {
        katexFormulaCache.delete(cacheKey);
        katexFormulaCache.set(cacheKey, cached);
        return cached;
      }
      try {
        const rendered = k.renderToString(expr, {
          throwOnError: false,
          displayMode: Boolean(displayMode),
          trust: false,
          strict: false,
        });
        if (katexFormulaCache.size >= KATEX_CACHE_MAX) {
          const oldestKey = katexFormulaCache.keys().next().value;
          if (oldestKey !== undefined) katexFormulaCache.delete(oldestKey);
        }
        katexFormulaCache.set(cacheKey, rendered);
        return rendered;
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

    // Restore display math (unwrap enclosing <p>...</p> only when sole child)
    const mdRe = new RegExp("<p>\\s*" + tokPrefix + "MD(\\d+)END\\s*</p>|" + tokPrefix + "MD(\\d+)END", "g");
    html = html.replace(mdRe, (_, idx1, idx2) => {
      const item = mathSpans[Number(idx1 !== undefined ? idx1 : idx2)];
      return item ? renderKatexFormula(item.expr, true) : "";
    });

    // Restore inline math
    const miRe = new RegExp(tokPrefix + "MI(\\d+)END", "g");
    html = html.replace(miRe, (_, idx) => {
      const item = mathSpans[Number(idx)];
      return item ? renderKatexFormula(item.expr, false) : "";
    });

    // Restore fenced code blocks (unwrap enclosing <p>...</p> or <pre><code>...</code></pre> only when sole child)
    const cbRe = new RegExp(
      "<p>\\s*" + tokPrefix + "CB(\\d+)END\\s*</p>|<pre><code>\\s*" + tokPrefix + "CB(\\d+)END\\s*</code></pre>|" + tokPrefix + "CB(\\d+)END",
      "g"
    );
    html = html.replace(cbRe, (_, idx1, idx2, idx3) => {
      const idx = idx1 !== undefined ? idx1 : (idx2 !== undefined ? idx2 : idx3);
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

  function isGfmTableDelimiterLine(line) {
    if (!line || !line.includes("|") || !line.includes("-")) return false;
    return /^\s*\|?\s*:?-{1,}:?\s*(?:\|\s*:?-{1,}:?\s*)*\|?\s*$/.test(line);
  }

  function hasPipeOutsideCodeAndMath(line) {
    if (!line || line.indexOf("|") === -1) return false;
    for (let j = 0; j < line.length; j++) {
      const ch = line[j];
      if (ch === "\\" && j + 1 < line.length) {
        const nxt = line[j + 1];
        if (nxt === "(") {
          const end = line.indexOf("\\)", j + 2);
          if (end !== -1) { j = end + 1; continue; }
        } else if (nxt === "[") {
          const end = line.indexOf("\\]", j + 2);
          if (end !== -1) { j = end + 1; continue; }
        }
        j++;
        continue;
      }
      if (ch === "`") {
        let ticks = 1;
        while (j + ticks < line.length && line[j + ticks] === "`") ticks++;
        const closeTick = findMatchingBackticks(line, j + ticks, ticks);
        if (closeTick !== -1) {
          j = closeTick + ticks - 1;
          continue;
        }
        j += ticks - 1;
        continue;
      }
      if (ch === "$") {
        if (line[j + 1] === "$") {
          let end = -1;
          for (let k = j + 2; k < line.length - 1; k++) {
            if (line[k] === "\\" && k + 1 < line.length) { k++; continue; }
            if (line[k] === "$" && line[k + 1] === "$") { end = k; break; }
          }
          if (end !== -1) { j = end + 1; continue; }
          return false;
        }
        if (j + 1 < line.length && line[j + 1] !== " " && line[j + 1] !== "\t") {
          let end = -1;
          for (let k = j + 1; k < line.length; k++) {
            if (line[k] === "\\") { k++; continue; }
            if (line[k] === "$") {
              if (line[k + 1] === "$") break;
              if (line[k - 1] !== " " && line[k - 1] !== "\t" && !(k + 1 < line.length && line[k + 1] >= "0" && line[k + 1] <= "9")) {
                end = k;
              }
              break;
            }
          }
          if (end !== -1) { j = end; continue; }
        }
      }
      if (ch === "|") return true;
    }
    return false;
  }

  function isGfmTableStart(lines, idx) {
    if (idx + 1 >= lines.length) return false;
    return hasPipeOutsideCodeAndMath(lines[idx]) && isGfmTableDelimiterLine(lines[idx + 1]);
  }

  function lineHasMathMarker(line) {
    if (!line) return false;
    return (
      line.indexOf("$") !== -1 ||
      line.indexOf("\\(") !== -1 ||
      line.indexOf("\\[") !== -1 ||
      line.indexOf("\\begin{") !== -1
    );
  }

  function hasBalancedInlineDelimiters(chunk) {
    let boldStar = 0;
    let singleStar = 0;
    let boldUnder = 0;
    let strike = 0;
    let bracketDepth = 0;
    let openAngle = false;
    for (let j = 0; j < chunk.length; j++) {
      const ch = chunk[j];
      if (ch === "\\" && j + 1 < chunk.length) {
        const nxt = chunk[j + 1];
        if (nxt === "(") {
          const end = chunk.indexOf("\\)", j + 2);
          if (end !== -1) { j = end + 1; continue; }
          return false;
        }
        if (nxt === "[") {
          const end = chunk.indexOf("\\]", j + 2);
          if (end !== -1) { j = end + 1; continue; }
          return false;
        }
        j++;
        continue;
      }
      if (ch === "`") {
        let ticks = 1;
        while (j + ticks < chunk.length && chunk[j + ticks] === "`") ticks++;
        const closeTick = findMatchingBackticks(chunk, j + ticks, ticks);
        if (closeTick !== -1) {
          j = closeTick + ticks - 1;
          continue;
        }
        j += ticks - 1;
        continue;
      }
      if (ch === "$") {
        if (chunk[j + 1] === "$") {
          let end = -1;
          for (let k = j + 2; k < chunk.length - 1; k++) {
            if (chunk[k] === "\\" && k + 1 < chunk.length) { k++; continue; }
            if (chunk[k] === "$" && chunk[k + 1] === "$") { end = k; break; }
          }
          if (end !== -1) { j = end + 1; continue; }
          return false;
        }
        if (j + 1 < chunk.length && chunk[j + 1] !== " " && chunk[j + 1] !== "\t" && chunk[j + 1] !== "\n") {
          let end = -1;
          for (let k = j + 1; k < chunk.length; k++) {
            if (chunk[k] === "\n") break;
            if (chunk[k] === "\\") { k++; continue; }
            if (chunk[k] === "$") {
              if (chunk[k + 1] === "$") break;
              if (chunk[k - 1] !== " " && chunk[k - 1] !== "\t" && !(k + 1 < chunk.length && chunk[k + 1] >= "0" && chunk[k + 1] <= "9")) {
                end = k;
              }
              break;
            }
          }
          if (end !== -1) { j = end; continue; }
        }
      }
      if (ch === "*" && chunk[j + 1] === "*") { boldStar++; j++; continue; }
      if (ch === "*") { singleStar++; continue; }
      if (ch === "_" && chunk[j + 1] === "_") { boldUnder++; j++; continue; }
      if (ch === "~" && chunk[j + 1] === "~") { strike++; j++; continue; }
      if (ch === "[") { bracketDepth++; continue; }
      if (ch === "]" && bracketDepth > 0) { bracketDepth--; continue; }
      if (ch === "<" && j + 1 < chunk.length && /[a-zA-Z/]/.test(chunk[j + 1])) { openAngle = true; continue; }
      if (ch === ">" && openAngle) { openAngle = false; continue; }
    }
    return boldStar % 2 === 0 && singleStar % 2 === 0 && boldUnder % 2 === 0 && strike % 2 === 0 && bracketDepth === 0 && !openAngle;
  }

  function hasClosingBackticksBeforeBlank(lines, startLineIdx, startCol, targetLen) {
    if (findMatchingBackticks(lines[startLineIdx], startCol, targetLen) !== -1) return true;
    for (let k = startLineIdx + 1; k < lines.length; k++) {
      if (lines[k].trim() === "") return false;
      if (findMatchingBackticks(lines[k], 0, targetLen) !== -1) return true;
    }
    return false;
  }

  function hasClosingParenBeforeBlank(lines, startLineIdx, startCol) {
    if (lines[startLineIdx].indexOf("\\)", startCol) !== -1) return true;
    for (let k = startLineIdx + 1; k < lines.length; k++) {
      if (lines[k].trim() === "") return false;
      if (lines[k].indexOf("\\)") !== -1) return true;
    }
    return false;
  }

  function splitMarkdownStableBlockEntries(rawText) {
    const text = String(rawText == null ? "" : rawText);
    if (!text.trim()) return [];
    const lines = text.split(/\r?\n/);

    // Fall back to single block if reference-style link definitions appear outside fences
    let scanFence = false;
    let scanFenceChar = "`";
    let scanFenceLen = 3;
    let scanFenceBqDepth = 0;
    let scanFenceIndentLen = 0;
    let scanInListCtx = false;
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (!scanFence) {
        const open = matchFenceOpenLine(line, scanInListCtx);
        if (open) {
          scanFence = true;
          scanFenceChar = open.marker[0];
          scanFenceLen = open.marker.length;
          scanFenceBqDepth = open.bqDepth;
          scanFenceIndentLen = open.indentLen;
          continue;
        }
        if (/^\s{0,3}(?:[-*+]|\d+[.)])\s+/.test(line) && !/^\s{0,3}(?:[-*]\s*){3,}$/.test(line)) {
          scanInListCtx = true;
        } else if (line.trim() !== "" && !/^(?: {2,}|\t)/.test(line)) {
          scanInListCtx = false;
        }
        if (/^\s{0,3}\[[^\]]+\]:\s*\S/.test(line)) {
          return [{ text, tightAfter: "" }];
        }
      } else {
        if (isFenceCloseLine(line, scanFenceChar, scanFenceLen, scanFenceBqDepth, scanFenceIndentLen)) {
          scanFence = false;
        }
      }
    }

    const entries = [];
    let buf = [];
    let bufHasNonBlank = false;
    let bufStartsOrderedOne = false;
    let bufListKind = "";
    let bufOlNextNum = 0;
    let bufIsQuote = false;
    let inTable = false;
    let bufHasMath = false;
    let inFence = false;
    let fenceChar = "`";
    let fenceLen = 3;
    let fenceTopLevel = true;
    let fenceBqDepth = 0;
    let fenceIndentLen = 0;
    let inDisplayDollar = false;
    let inDisplayBracket = false;
    let inLatexEnv = "";
    let latexEnvDepth = 0;
    let inInlineCodeTicks = 0;
    let inInlineParen = false;

    const isTopUlItem = (ln) => /^[-*+]\s+/.test(ln) && !/^(?:[-*]\s*){3,}$/.test(ln);
    const matchTopOlItem = (ln) => ln.match(/^(\d+)[.)]\s+/);
    const isProtectedSpan = () =>
      inDisplayDollar || inDisplayBracket || Boolean(inLatexEnv) || inInlineCodeTicks > 0 || inInlineParen;
    const isListOrQuoteOrTable = () => Boolean(bufListKind) || bufIsQuote || inTable;

    const flushBlock = (tightAfter) => {
      if (bufHasNonBlank) {
        const chunk = buf.join("\n").trim();
        if (chunk) entries.push({ text: chunk, tightAfter: tightAfter || "" });
      }
      buf = [];
      bufHasNonBlank = false;
      bufStartsOrderedOne = false;
      bufListKind = "";
      bufOlNextNum = 0;
      bufIsQuote = false;
      inTable = false;
      bufHasMath = false;
    };

    const findNextNonBlankLine = (fromIdx) => {
      for (let k = fromIdx; k < lines.length; k++) {
        if (lines[k].trim() !== "") return lines[k];
      }
      return null;
    };

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const trimmed = line.trim();

      if (inFence) {
        buf.push(line);
        if (trimmed) bufHasNonBlank = true;
        if (isFenceCloseLine(line, fenceChar, fenceLen, fenceBqDepth, fenceIndentLen)) {
          inFence = false;
          if (fenceTopLevel && !isListOrQuoteOrTable()) {
            const nxt = findNextNonBlankLine(i + 1);
            if (nxt !== null && !/^(?: {2,}|\t)/.test(nxt)) {
              flushBlock("");
            }
          }
        }
        continue;
      }

      if (!isProtectedSpan()) {
        const open = matchFenceOpenLine(line, Boolean(bufListKind));
        if (open) {
          const isTopLevelFence = open.isTopLevel && !isListOrQuoteOrTable();
          if (bufHasNonBlank && (isTopLevelFence || inTable)) {
            flushBlock("");
          }
          inFence = true;
          fenceChar = open.marker[0];
          fenceLen = open.marker.length;
          fenceTopLevel = isTopLevelFence || (!open.bqDepth && open.isTopLevel && !Boolean(bufListKind) && !bufIsQuote);
          fenceBqDepth = open.bqDepth;
          fenceIndentLen = open.indentLen;
          buf.push(line);
          bufHasNonBlank = true;
          continue;
        }
      }

      if (trimmed === "" && !inDisplayDollar && !inDisplayBracket && !inLatexEnv) {
        inInlineCodeTicks = 0;
        inInlineParen = false;
        if (!bufHasNonBlank) continue;
        const nxt = findNextNonBlankLine(i + 1);
        if (nxt === null) continue;
        if (!inTable && /^(?: {2,}|\t)/.test(nxt)) {
          buf.push(line);
          continue;
        }
        if (bufStartsOrderedOne && /^\s{0,3}1[.)]\s+/.test(nxt)) {
          buf.push(line);
          continue;
        }
        flushBlock("");
        continue;
      }

      if (!isProtectedSpan() && /^#{1,6}(?:\s|$)/.test(line)) {
        if (bufHasNonBlank) flushBlock("");
        buf.push(line);
        bufHasNonBlank = true;
        flushBlock("");
        continue;
      }

      // Break out of a GFM table if a list item or blockquote starts directly after it
      if (inTable && !isProtectedSpan()) {
        if (/^\s{0,3}>/.test(line) || isTopUlItem(line) || Boolean(matchTopOlItem(line))) {
          flushBlock("");
        }
      }

      // Start a GFM table as its own block so header + delimiter sit at lines[0..1]
      if (!inTable && !isProtectedSpan() && !bufListKind && !bufIsQuote && isGfmTableStart(lines, i)) {
        if (bufHasNonBlank) flushBlock("");
        inTable = true;
      }

      // Split consecutive top-level list items so dense formula lists update incrementally
      if (!isProtectedSpan() && bufHasNonBlank) {
        if (bufListKind === "ul" && isTopUlItem(line)) {
          flushBlock("list");
        } else if (bufListKind === "ol") {
          const om = matchTopOlItem(line);
          if (om) {
            const num = Number(om[1]);
            if (num === bufOlNextNum) {
              flushBlock("list");
            } else {
              bufOlNextNum++;
            }
          }
        }
      }

      if (!bufHasNonBlank && trimmed !== "") {
        bufStartsOrderedOne = /^\s{0,3}1[.)]\s+/.test(line);
        if (isTopUlItem(line)) {
          bufListKind = "ul";
        } else {
          const om = matchTopOlItem(line);
          if (om) {
            bufListKind = "ol";
            bufOlNextNum = Number(om[1]) + 1;
          }
        }
        if (/^\s{0,3}>/.test(line)) {
          bufIsQuote = true;
        }
      } else if (!bufIsQuote && !inTable && trimmed !== "") {
        if (/^\s{0,3}>/.test(line)) {
          bufIsQuote = true;
        }
      }

      if (!bufHasMath && lineHasMathMarker(line)) {
        bufHasMath = true;
      }

      let closedStandaloneDisplayMath = false;
      let j = 0;
      while (j < line.length) {
        if (inInlineCodeTicks > 0) {
          const closeTick = findMatchingBackticks(line, j, inInlineCodeTicks);
          if (closeTick !== -1) {
            j = closeTick + inInlineCodeTicks;
            inInlineCodeTicks = 0;
            continue;
          }
          break;
        }
        if (inInlineParen) {
          const closeP = line.indexOf("\\)", j);
          if (closeP !== -1) {
            j = closeP + 2;
            inInlineParen = false;
            continue;
          }
          break;
        }
        if (inLatexEnv) {
          const openTag = "\\begin{" + inLatexEnv + "}";
          const closeTag = "\\end{" + inLatexEnv + "}";
          const nextClose = line.indexOf(closeTag, j);
          if (nextClose === -1) break;
          const nextOpen = line.indexOf(openTag, j);
          if (nextOpen !== -1 && nextOpen < nextClose) {
            let bs = 0;
            for (let k = nextOpen - 1; k >= 0 && line.charCodeAt(k) === 92; k--) bs++;
            if (bs % 2 === 0) latexEnvDepth++;
            j = nextOpen + openTag.length;
            continue;
          }
          let bs = 0;
          for (let k = nextClose - 1; k >= 0 && line.charCodeAt(k) === 92; k--) bs++;
          if (bs % 2 === 0) {
            latexEnvDepth--;
            if (latexEnvDepth <= 0) {
              inLatexEnv = "";
              latexEnvDepth = 0;
              closedStandaloneDisplayMath = true;
            }
          }
          j = nextClose + closeTag.length;
          continue;
        }

        const ch = line[j];
        if (ch === "\\" && j + 1 < line.length) {
          const nxt = line[j + 1];
          if (!inDisplayDollar) {
            if (nxt === "[" && !inDisplayBracket) {
              inDisplayBracket = true;
              j += 2;
              continue;
            }
            if (nxt === "]" && inDisplayBracket) {
              inDisplayBracket = false;
              closedStandaloneDisplayMath = true;
              j += 2;
              continue;
            }
            if (nxt === "(" && !inDisplayBracket) {
              const closeP = line.indexOf("\\)", j + 2);
              if (closeP !== -1) {
                j = closeP + 2;
                continue;
              }
              if (hasClosingParenBeforeBlank(lines, i, j + 2)) {
                inInlineParen = true;
                break;
              }
              j += 2;
              continue;
            }
            if (nxt === "b" && !inDisplayBracket && line.startsWith("\\begin{", j)) {
              const envM = line.slice(j + 7, j + 32).match(/^([a-zA-Z]+\*?)\}/);
              if (envM && BARE_LATEX_MATH_ENVS.has(envM[1])) {
                inLatexEnv = envM[1];
                latexEnvDepth = 1;
                j += 7 + envM[1].length + 1;
                continue;
              }
            }
          }
          j += 2;
          continue;
        }
        if (ch === "`" && !inDisplayDollar && !inDisplayBracket) {
          let ticks = 1;
          while (j + ticks < line.length && line[j + ticks] === "`") ticks++;
          const closeTick = findMatchingBackticks(line, j + ticks, ticks);
          if (closeTick !== -1) {
            j = closeTick + ticks;
            continue;
          }
          if (hasClosingBackticksBeforeBlank(lines, i, j + ticks, ticks)) {
            inInlineCodeTicks = ticks;
            break;
          }
          j += ticks;
          continue;
        }
        if (ch === "$" && j + 1 < line.length && line[j + 1] === "$" && !inDisplayBracket) {
          if (inDisplayDollar) {
            inDisplayDollar = false;
            closedStandaloneDisplayMath = true;
          } else {
            inDisplayDollar = true;
          }
          j += 2;
          continue;
        }
        j++;
      }

      buf.push(line);
      if (trimmed !== "") bufHasNonBlank = true;

      if (!isProtectedSpan() && !isListOrQuoteOrTable() && !/^(?: {2,}|\t)/.test(line)) {
        const nextRaw = i + 1 < lines.length ? lines[i + 1] : null;
        if (
          nextRaw !== null &&
          nextRaw.trim() !== "" &&
          !/^(?: {2,}|\t)/.test(nextRaw) &&
          !/^\s{0,3}(?:=+|-+)\s*$/.test(nextRaw) &&
          !isGfmTableDelimiterLine(nextRaw)
        ) {
          if (
            closedStandaloneDisplayMath &&
            (trimmed.endsWith("$$") || trimmed.endsWith("\\]") || /\\end\{[a-zA-Z]+\*?\}$/.test(trimmed))
          ) {
            flushBlock("");
          } else if (
            (bufHasMath || lineHasMathMarker(nextRaw)) &&
            hasBalancedInlineDelimiters(buf.join("\n"))
          ) {
            const nextStartsNewBlock =
              isTopUlItem(nextRaw) ||
              Boolean(matchTopOlItem(nextRaw)) ||
              /^\s{0,3}>/.test(nextRaw) ||
              /^#{1,6}(?:\s|$)/.test(nextRaw) ||
              Boolean(matchFenceOpenLine(nextRaw, false)) ||
              /^\s{0,3}(?:[-*_]\s*){3,}$/.test(nextRaw) ||
              isGfmTableStart(lines, i + 1);
            flushBlock(nextStartsNewBlock ? "" : "line");
          }
        }
      }
    }

    flushBlock("");
    return entries;
  }

  function splitMarkdownStableBlocks(rawText) {
    return splitMarkdownStableBlockEntries(rawText).map((e) => e.text);
  }

  // ==================== Trace & Message Rendering ====================

  function formatDuration(ms) {
    if (ms === null || ms === undefined || ms === "") return "";
    const val = Number(ms);
    if (!Number.isFinite(val) || val < 0) return "";
    const roundedMs = Math.round(val);
    if (roundedMs < 1000) {
      return roundedMs + " ms";
    }
    const tenths = Math.round(val / 100);
    if (tenths < 600) {
      return (tenths / 10).toFixed(1) + "秒";
    }
    const totalSec = Math.round(val / 1000);
    if (totalSec < 3600) {
      const mins = Math.floor(totalSec / 60);
      const secs = totalSec % 60;
      return mins + "分" + secs + "秒";
    }
    const totalMin = Math.floor(totalSec / 60);
    const hours = Math.floor(totalMin / 60);
    const mins = totalMin % 60;
    return hours + "小时" + mins + "分钟";
  }

  function formatToolDurationLabel(step) {
    if (!step) return "";
    const isRun = step.status === "running";
    if (isRun) {
      if (typeof step._startedAt === "number" && step._startedAt > 0) {
        const elapsed = Date.now() - step._startedAt;
        if (elapsed >= 1000) return "执行中 · " + formatDuration(elapsed);
      }
      return "执行中";
    }
    if (typeof step.duration_ms === "number" && Number.isFinite(step.duration_ms) && step.duration_ms >= 0) {
      return formatDuration(step.duration_ms);
    }
    return "";
  }

  function computeTraceState(msg, isStreaming, hasAnswer) {
    const trace = msg && Array.isArray(msg.trace) ? msg.trace : [];
    const thinkSteps = trace.filter((s) => s && s.type === "think" && String(s.text || "").trim());
    const narrationSteps = trace.filter((s) => s && s.type === "narration" && String(s.text || "").trim());
    const toolSteps = trace.filter((s) => s && s.type === "tool");
    const isLiveThink = Boolean(isStreaming && trace.some((s) => s && s.type === "think" && !s.closed));
    const hasRunningTool = Boolean(isStreaming && toolSteps.some((t) => t.status === "running"));
    const hasErr = toolSteps.some((t) => t.status === "error");

    const closedMs = Number((msg && msg.thinkElapsedMs) || (msg && msg.meta && msg.meta.think_elapsed_ms)) || 0;
    const liveMs = isLiveThink && msg && msg.thinkStartedAt ? Math.max(0, Date.now() - msg.thinkStartedAt) : 0;
    const totalThinkMs = closedMs + liveMs;
    const elapsedLabel = totalThinkMs > 0 ? formatDuration(totalThinkMs) : "";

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

    const visibleSteps = [];
    for (let i = 0; i < trace.length; i++) {
      const step = trace[i];
      if (!step) continue;
      if (step.type === "think") {
        const txt = String(step.text || "").trim();
        if (!txt && !isStreaming) continue;
        visibleSteps.push(step);
      } else if (step.type === "narration") {
        const txt = String(step.text || "").trim();
        if (!txt) continue;
        visibleSteps.push(step);
      } else if (step.type === "tool") {
        visibleSteps.push(step);
      }
    }

    return {
      trace,
      visibleSteps,
      isLiveThink,
      hasRunningTool,
      hasErr,
      elapsedLabel,
      title,
      shouldOpen: Boolean(isStreaming || hasErr || !hasAnswer),
    };
  }

  function renderTraceHtml(msg, isStreaming, hasAnswer, codeBlocks) {
    const ts = computeTraceState(msg, isStreaming, hasAnswer);
    if (ts.visibleSteps.length === 0) return "";

    let inner = "";
    ts.visibleSteps.forEach((step) => {
      if (step.type === "think") {
        const txt = String(step.text || "").trim();
        const bodyHtml = txt ? renderMarkdown(txt, codeBlocks) : "";
        inner += '<div class="trace-inline-think">' + bodyHtml + "</div>";
      } else if (step.type === "narration") {
        const txt = String(step.text || "").trim();
        inner += '<div class="trace-inline-narration">' + renderMarkdown(txt, codeBlocks) + "</div>";
      } else if (step.type === "tool") {
        const label = TOOL_LABELS[step.name] || step.name;
        const isRun = step.status === "running";
        const cls = "trace-inline-tool " + (isRun ? "is-running" : (step.status === "error" ? "is-err" : "is-ok"));
        const dur = formatToolDurationLabel(step);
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
        '<details class="trace-master' + (isStreaming ? " is-live" : "") + (ts.hasErr ? " has-err" : "") + '"' + (ts.shouldOpen ? " open" : "") + ">" +
          '<summary class="trace-master-summary">' +
            '<span class="trace-summary-left">' +
              '<span class="trace-chevron">▸</span>' +
              '<span class="trace-status-dot"></span>' +
              '<span class="trace-title-text">' + escapeHtml(ts.title) + "</span>" +
            "</span>" +
            (ts.elapsedLabel ? '<span class="trace-meta">' + escapeHtml(ts.elapsedLabel) + "</span>" : "") +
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

  let renderedSessionId = null;
  let renderedMessagesRef = null;
  let lastStreamContextMeterAt = 0;
  let smoothScrollRafId = null;
  let smoothScrollStartTop = 0;
  let smoothScrollStartTime = null;
  let smoothScrollStartedAt = 0;
  let smoothScrollDurationMs = 360;
  let lastProgrammaticScrollTop = null;
  let lastObservedScrollTop = 0;
  let lastUserUpwardIntentAt = 0;
  let lastComposerStageHeightPx = null;
  let lastChatScrollbarWidthPx = null;
  let lastChatScrollOffsetWidthPx = null;

  function canUseIncrementalDom(container) {
    return Boolean(
      container &&
      typeof document !== "undefined" &&
      typeof document.createElement === "function" &&
      typeof container.appendChild === "function" &&
      typeof container.removeChild === "function" &&
      container.children &&
      typeof container.children.length === "number"
    );
  }

  function prefersReducedMotion() {
    try {
      return Boolean(
        typeof window !== "undefined" &&
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches
      );
    } catch (_) {
      return false;
    }
  }

  function getChatMaxScrollTop() {
    if (!el.chatScroll) return 0;
    const sh = Number(el.chatScroll.scrollHeight || 0);
    const ch = Number(el.chatScroll.clientHeight || 0);
    if (!ch || sh <= ch) return 0;
    return Math.max(0, sh - ch);
  }

  function getChatDistanceFromBottom() {
    if (!el.chatScroll) return 0;
    const sh = Number(el.chatScroll.scrollHeight || 0);
    const st = Number(el.chatScroll.scrollTop || 0);
    const ch = Number(el.chatScroll.clientHeight || 0);
    if (!ch || sh <= ch) return 0;
    return Math.max(0, sh - st - ch);
  }

  function isChatNearBottom(threshold) {
    const limit = typeof threshold === "number" ? threshold : SCROLL_BOTTOM_THRESHOLD;
    return getChatDistanceFromBottom() <= limit;
  }

  function setChatScrollTopProgrammatic(nextTop) {
    if (!el.chatScroll) return;
    el.chatScroll.scrollTop = nextTop;
    const applied = Number(el.chatScroll.scrollTop || 0);
    lastProgrammaticScrollTop = applied;
    lastObservedScrollTop = applied;
  }

  function syncScrollBottomButton() {
    if (!el.btnScrollBottom) return;
    const isEmpty = Boolean(el.main && el.main.classList && el.main.classList.contains("is-empty"));
    const shouldShow = !isEmpty && Boolean(el.chatScroll) && !isChatNearBottom(SCROLL_BOTTOM_THRESHOLD);
    if (
      !shouldShow &&
      typeof document !== "undefined" &&
      document.activeElement === el.btnScrollBottom &&
      typeof el.btnScrollBottom.blur === "function"
    ) {
      el.btnScrollBottom.blur();
    }
    el.btnScrollBottom.classList.toggle("is-visible", shouldShow);
    if (typeof el.btnScrollBottom.setAttribute === "function") {
      el.btnScrollBottom.setAttribute("aria-hidden", shouldShow ? "false" : "true");
    }
    el.btnScrollBottom.tabIndex = shouldShow ? 0 : -1;
  }

  function syncComposerLayoutMetrics() {
    if (!el.main || !el.main.style || typeof el.main.style.setProperty !== "function") return;
    const isEmpty = Boolean(el.main.classList && el.main.classList.contains("is-empty"));
    if (isEmpty) {
      if (lastChatScrollbarWidthPx !== 0) {
        lastChatScrollbarWidthPx = 0;
        el.main.style.setProperty("--chat-scrollbar-width", "0px");
      }
      lastChatScrollOffsetWidthPx = null;
      return;
    }

    const wasAtBottom = state.chatAutoFollow && !state.smoothScrollingToBottom && isChatNearBottom(SCROLL_BOTTOM_THRESHOLD);
    let stageHeightChanged = false;
    if (el.composerStage) {
      const stageH = Math.ceil(Number(el.composerStage.offsetHeight || 0));
      if (stageH > 0 && stageH !== lastComposerStageHeightPx) {
        lastComposerStageHeightPx = stageH;
        el.main.style.setProperty("--composer-stage-height", stageH + "px");
        stageHeightChanged = true;
      }
    }

    if (el.chatScroll) {
      const ow = Number(el.chatScroll.offsetWidth || 0);
      const cw = Number(el.chatScroll.clientWidth || 0);
      const sbw = ow > 0 && cw > 0 ? Math.max(0, Math.round(ow - cw)) : 0;
      const containerWidthChanged = ow > 0 && lastChatScrollOffsetWidthPx != null && ow !== lastChatScrollOffsetWidthPx;
      if (ow > 0) {
        lastChatScrollOffsetWidthPx = ow;
      }
      if (sbw !== lastChatScrollbarWidthPx) {
        lastChatScrollbarWidthPx = sbw;
        el.main.style.setProperty("--chat-scrollbar-width", sbw + "px");
      }
      if (
        (stageHeightChanged && wasAtBottom) ||
        (containerWidthChanged && state.chatAutoFollow && !state.smoothScrollingToBottom)
      ) {
        setChatScrollTopProgrammatic(el.chatScroll.scrollHeight);
      }
    }
  }

  function cancelSmoothScrollToBottom() {
    state.smoothScrollingToBottom = false;
    if (smoothScrollRafId != null && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(smoothScrollRafId);
    }
    smoothScrollRafId = null;
    smoothScrollStartTime = null;
    smoothScrollStartedAt = 0;
    lastProgrammaticScrollTop = null;
  }

  function scrollChatToBottom(smooth) {
    if (!el.chatScroll) {
      syncScrollBottomButton();
      return;
    }
    state.chatAutoFollow = true;
    lastUserUpwardIntentAt = 0;
    const targetTop = getChatMaxScrollTop();
    const currentTop = Number(el.chatScroll.scrollTop || 0);
    const distance = Math.max(0, targetTop - currentTop);

    const canAnimate =
      Boolean(smooth) &&
      distance > 2 &&
      !prefersReducedMotion() &&
      typeof requestAnimationFrame === "function";

    if (!canAnimate) {
      cancelSmoothScrollToBottom();
      setChatScrollTopProgrammatic(el.chatScroll.scrollHeight);
      syncScrollBottomButton();
      return;
    }

    // Keep an already-running smooth scroll gliding smoothly toward the live bottom
    // without restarting its easing curve on every streaming chunk.
    if (state.smoothScrollingToBottom && smoothScrollRafId != null) {
      return;
    }

    cancelSmoothScrollToBottom();
    // Nudge 1px downward instantaneously to abort any in-flight native upward compositor
    // scroll (e.g. PageUp or smooth wheel inertia) before starting the rAF glide.
    const kickoffTop = Math.min(targetTop, currentTop + 1);
    try {
      if (typeof el.chatScroll.scrollTo === "function") {
        el.chatScroll.scrollTo({ top: kickoffTop, behavior: "instant" });
      } else {
        el.chatScroll.scrollTop = kickoffTop;
      }
    } catch (_) {
      el.chatScroll.scrollTop = kickoffTop;
    }
    const settledStartTop = Number(el.chatScroll.scrollTop || 0);
    state.smoothScrollingToBottom = true;
    smoothScrollStartedAt = Date.now();
    smoothScrollStartTop = settledStartTop;
    smoothScrollStartTime =
      typeof performance !== "undefined" && typeof performance.now === "function"
        ? performance.now()
        : null;
    smoothScrollDurationMs = Math.max(240, Math.min(480, Math.round(220 + Math.sqrt(Math.max(0, targetTop - settledStartTop)) * 3.5)));
    lastProgrammaticScrollTop = settledStartTop;
    lastObservedScrollTop = settledStartTop;

    const step = (nowTs) => {
      if (!state.smoothScrollingToBottom || !state.chatAutoFollow || !el.chatScroll) {
        cancelSmoothScrollToBottom();
        syncScrollBottomButton();
        return;
      }
      const cur = Number(el.chatScroll.scrollTop || 0);
      const inHandoffGrace = Date.now() - smoothScrollStartedAt < 120;
      if (!inHandoffGrace && lastProgrammaticScrollTop != null && cur < lastProgrammaticScrollTop - 4) {
        cancelSmoothScrollToBottom();
        state.chatAutoFollow = false;
        lastUserUpwardIntentAt = Date.now();
        lastObservedScrollTop = cur;
        syncScrollBottomButton();
        return;
      }

      const now =
        typeof nowTs === "number" && Number.isFinite(nowTs)
          ? nowTs
          : (typeof performance !== "undefined" && typeof performance.now === "function" ? performance.now() : Date.now());
      if (smoothScrollStartTime === null || Math.abs(now - smoothScrollStartTime) > 60000) {
        smoothScrollStartTime = now;
      }
      const elapsed = Math.max(0, now - smoothScrollStartTime);
      const progress = Math.min(1, elapsed / smoothScrollDurationMs);
      const eased = 1 - Math.pow(1 - progress, 3);
      const liveTarget = getChatMaxScrollTop();

      if (progress >= 1 || liveTarget - cur <= 1.5) {
        cancelSmoothScrollToBottom();
        setChatScrollTopProgrammatic(el.chatScroll.scrollHeight);
        syncScrollBottomButton();
        return;
      }

      const nextTop = smoothScrollStartTop + (liveTarget - smoothScrollStartTop) * eased;
      setChatScrollTopProgrammatic(Math.min(liveTarget, Math.max(cur, nextTop)));
      syncScrollBottomButton();
      smoothScrollRafId = requestAnimationFrame(step);
    };

    smoothScrollRafId = requestAnimationFrame(step);
    syncScrollBottomButton();
  }

  function onChatScroll() {
    if (!el.chatScroll) return;
    const curTop = Number(el.chatScroll.scrollTop || 0);

    if (
      lastProgrammaticScrollTop != null &&
      Math.abs(curTop - lastProgrammaticScrollTop) <= 1.5
    ) {
      lastObservedScrollTop = curTop;
      if (!state.smoothScrollingToBottom) {
        lastProgrammaticScrollTop = null;
      }
      syncScrollBottomButton();
      return;
    }

    const scrolledUp = curTop < lastObservedScrollTop - 1;
    const scrolledDown = curTop > lastObservedScrollTop + 1;
    lastObservedScrollTop = curTop;

    const maxScroll = getChatMaxScrollTop();
    if (maxScroll <= 3) {
      cancelSmoothScrollToBottom();
      state.chatAutoFollow = true;
      lastUserUpwardIntentAt = 0;
      syncScrollBottomButton();
      return;
    }

    const dist = getChatDistanceFromBottom();
    if (scrolledUp && (dist > 3 || !state.chatAutoFollow)) {
      if (state.smoothScrollingToBottom && Date.now() - smoothScrollStartedAt < 120) {
        syncScrollBottomButton();
        return;
      }
      cancelSmoothScrollToBottom();
      state.chatAutoFollow = false;
      lastUserUpwardIntentAt = Date.now();
      syncScrollBottomButton();
      return;
    }

    if (scrolledDown) {
      lastUserUpwardIntentAt = 0;
    }

    if (dist <= 3) {
      if (scrolledDown || Date.now() - lastUserUpwardIntentAt > 250) {
        cancelSmoothScrollToBottom();
        state.chatAutoFollow = true;
      }
    } else if (scrolledDown && dist <= SCROLL_BOTTOM_THRESHOLD) {
      state.chatAutoFollow = true;
    } else if (!state.smoothScrollingToBottom && dist > SCROLL_BOTTOM_THRESHOLD) {
      state.chatAutoFollow = false;
    }
    syncScrollBottomButton();
  }

  function normalizeWheelDeltaY(e, container) {
    if (!e || !e.deltaY) return 0;
    if (e.deltaMode === 1) return e.deltaY * 40;
    if (e.deltaMode === 2) return e.deltaY * (container ? (container.clientHeight || 400) : 400);
    return e.deltaY;
  }

  let tableScratchDiv = null;

  function parseGfmTableBlock(blkText) {
    if (!blkText || blkText.indexOf("|") === -1) return null;
    const lines = blkText.split("\n");
    if (lines.length < 2) return null;
    if (!hasPipeOutsideCodeAndMath(lines[0]) || !isGfmTableDelimiterLine(lines[1])) return null;
    const sepTrim = lines[1].trim().replace(/^\|/, "").replace(/\|$/, "");
    const cols = Math.max(1, sepTrim.split("|").length);
    const dummyHeader = "| " + Array(cols).fill("x").join(" | ") + " |";
    return {
      headerLine: lines[0],
      sepLine: lines[1],
      rows: lines.slice(2),
      dummyHeader,
    };
  }

  function syncTableBlockDOM(blockEl, tableInfo, localCodeBlocks) {
    if (
      !blockEl ||
      typeof blockEl.querySelector !== "function" ||
      typeof document === "undefined" ||
      typeof document.createElement !== "function"
    ) {
      return false;
    }
    if (!tableScratchDiv) {
      tableScratchDiv = document.createElement("div");
    }
    if (typeof tableScratchDiv.querySelector !== "function") {
      return false;
    }

    const headerKey = tableInfo.headerLine + "\n" + tableInfo.sepLine;
    if (blockEl.__tmTableHeader !== headerKey || !blockEl.__tmTbody) {
      const headerHtml = renderMarkdown(headerKey, localCodeBlocks);
      tableScratchDiv.innerHTML = headerHtml;
      if (!tableScratchDiv.querySelector("table")) {
        return false;
      }
      blockEl.innerHTML = headerHtml;
      const tableEl = blockEl.querySelector("table");
      if (!tableEl) return false;
      let tbody = tableEl.querySelector("tbody");
      if (!tbody) {
        tbody = document.createElement("tbody");
        tableEl.appendChild(tbody);
      }
      blockEl.__tmTableHeader = headerKey;
      blockEl.__tmTbody = tbody;
    }

    const tbody = blockEl.__tmTbody;
    const rows = tableInfo.rows;
    for (let r = 0; r < rows.length; r++) {
      const rowText = rows[r];
      const existingTr = tbody.children[r];
      if (existingTr && existingTr.__tmRawRow === rowText) {
        continue;
      }
      const oneRowHtml = renderMarkdown(
        tableInfo.dummyHeader + "\n" + tableInfo.sepLine + "\n" + rowText,
        localCodeBlocks
      );
      tableScratchDiv.innerHTML = oneRowHtml;
      const newTr = tableScratchDiv.querySelector("tbody tr");
      if (!newTr) {
        tableScratchDiv.innerHTML = "";
        blockEl.__tmTableHeader = null;
        blockEl.__tmTbody = null;
        return false;
      }
      newTr.__tmRawRow = rowText;
      if (existingTr && typeof tbody.replaceChild === "function") {
        tbody.replaceChild(newTr, existingTr);
      } else {
        if (existingTr) tbody.removeChild(existingTr);
        tbody.appendChild(newTr);
      }
      tableScratchDiv.innerHTML = "";
    }
    while (tbody.children.length > rows.length) {
      tbody.removeChild(tbody.children[tbody.children.length - 1]);
    }
    return true;
  }

  function syncMarkdownBlocksDOM(containerEl, rawText, codeBlocks) {
    const text = String(rawText == null ? "" : rawText);
    if (containerEl.__tmRawText === text) {
      return containerEl.__tmLastTailLen || 0;
    }
    containerEl.__tmRawText = text;
    if (!text.trim()) {
      while (containerEl.children.length > 0) {
        containerEl.removeChild(containerEl.children[containerEl.children.length - 1]);
      }
      containerEl.__tmLastTailLen = 0;
      return 0;
    }

    const entries = splitMarkdownStableBlockEntries(text);
    const localCodeBlocks = Array.isArray(codeBlocks) ? codeBlocks : [];
    let lastTailLen = 0;

    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i];
      const blkText = entry.text;
      const isTightList = entry.tightAfter === "list";
      const isTightLine = entry.tightAfter === "line";
      const existing = containerEl.children[i];
      if (existing && existing.__tmRawBlock === blkText) {
        if (existing.classList && typeof existing.classList.toggle === "function") {
          existing.classList.toggle("is-tight-list-item", isTightList);
          existing.classList.toggle("is-tight-line", isTightLine);
        }
        if (i === entries.length - 1) {
          lastTailLen = existing.__tmTableTbodyTailLen != null ? existing.__tmTableTbodyTailLen : blkText.length;
        }
        continue;
      }

      let targetEl = existing;
      if (!targetEl) {
        targetEl = document.createElement("div");
        targetEl.className = "md-block";
        containerEl.appendChild(targetEl);
      }
      if (targetEl.classList && typeof targetEl.classList.toggle === "function") {
        targetEl.classList.toggle("is-tight-list-item", isTightList);
        targetEl.classList.toggle("is-tight-line", isTightLine);
      }

      const tableInfo = parseGfmTableBlock(blkText);
      if (tableInfo && syncTableBlockDOM(targetEl, tableInfo, localCodeBlocks)) {
        targetEl.__tmRawBlock = blkText;
        const rowTailLen = tableInfo.rows.length > 0 ? tableInfo.rows[tableInfo.rows.length - 1].length : blkText.length;
        targetEl.__tmTableTbodyTailLen = rowTailLen;
        if (i === entries.length - 1) lastTailLen = rowTailLen;
        continue;
      }

      targetEl.__tmTableHeader = null;
      targetEl.__tmTbody = null;
      targetEl.__tmTableTbodyTailLen = null;
      targetEl.innerHTML = renderMarkdown(blkText, localCodeBlocks);
      targetEl.__tmRawBlock = blkText;
      if (i === entries.length - 1) lastTailLen = blkText.length;
    }

    while (containerEl.children.length > entries.length) {
      containerEl.removeChild(containerEl.children[containerEl.children.length - 1]);
    }
    containerEl.__tmLastTailLen = lastTailLen;
    return lastTailLen;
  }

  function ensureTraceMasterDOM(traceSlotEl) {
    if (traceSlotEl.__tmRefs) return traceSlotEl.__tmRefs;
    const wrap = document.createElement("div");
    wrap.className = "agent-trace";

    const details = document.createElement("details");
    details.className = "trace-master";

    const summary = document.createElement("summary");
    summary.className = "trace-master-summary";

    const left = document.createElement("span");
    left.className = "trace-summary-left";
    const chev = document.createElement("span");
    chev.className = "trace-chevron";
    chev.textContent = "▸";
    const dot = document.createElement("span");
    dot.className = "trace-status-dot";
    const titleSpan = document.createElement("span");
    titleSpan.className = "trace-title-text";
    left.appendChild(chev);
    left.appendChild(dot);
    left.appendChild(titleSpan);

    const metaSpan = document.createElement("span");
    metaSpan.className = "trace-meta hidden";

    summary.appendChild(left);
    summary.appendChild(metaSpan);

    const body = document.createElement("div");
    body.className = "trace-master-body";
    const timeline = document.createElement("div");
    timeline.className = "trace-timeline";
    body.appendChild(timeline);

    details.appendChild(summary);
    details.appendChild(body);
    wrap.appendChild(details);
    traceSlotEl.appendChild(wrap);

    traceSlotEl.__tmRefs = { wrap, details, titleSpan, metaSpan, timeline };
    return traceSlotEl.__tmRefs;
  }

  function createToolStepDOM() {
    const det = document.createElement("details");
    det.className = "trace-inline-tool";
    det.__tmStepType = "tool";

    const sum = document.createElement("summary");
    sum.className = "trace-inline-tool-summary";

    const left = document.createElement("span");
    left.className = "trace-summary-left";
    const chev = document.createElement("span");
    chev.className = "trace-chevron";
    chev.textContent = "▸";
    const dot = document.createElement("span");
    dot.className = "trace-status-dot";
    const labelSpan = document.createElement("span");
    left.appendChild(chev);
    left.appendChild(dot);
    left.appendChild(labelSpan);

    const metaSpan = document.createElement("span");
    metaSpan.className = "trace-meta hidden";

    sum.appendChild(left);
    sum.appendChild(metaSpan);

    const body = document.createElement("div");
    body.className = "trace-inline-tool-body";

    const argsWrap = document.createElement("div");
    const argsLbl = document.createElement("div");
    argsLbl.className = "trace-tool-label";
    argsLbl.textContent = "参数";
    const argsPre = document.createElement("pre");
    argsPre.className = "trace-tool-pre";
    argsWrap.appendChild(argsLbl);
    argsWrap.appendChild(argsPre);

    const resWrap = document.createElement("div");
    resWrap.className = "hidden";
    const resLbl = document.createElement("div");
    resLbl.className = "trace-tool-label";
    resLbl.textContent = "结果";
    const resPre = document.createElement("pre");
    resPre.className = "trace-tool-pre";
    resWrap.appendChild(resLbl);
    resWrap.appendChild(resPre);

    body.appendChild(argsWrap);
    body.appendChild(resWrap);

    det.appendChild(sum);
    det.appendChild(body);
    det.__tmToolRefs = { labelSpan, metaSpan, argsPre, resWrap, resPre };
    return det;
  }

  function syncToolStepDOM(det, step) {
    const refs = det.__tmToolRefs;
    const label = TOOL_LABELS[step.name] || step.name;
    const isRun = step.status === "running";
    const cls = "trace-inline-tool " + (isRun ? "is-running" : (step.status === "error" ? "is-err" : "is-ok"));
    if (det.className !== cls) det.className = cls;

    const shouldOpen = Boolean(isRun || step.status === "error");
    if (det.__tmPrevShouldOpen !== shouldOpen) {
      det.open = shouldOpen;
      det.__tmPrevShouldOpen = shouldOpen;
    }

    if (refs.labelSpan.textContent !== label) refs.labelSpan.textContent = label;

    const dur = formatToolDurationLabel(step);
    if (refs.metaSpan.textContent !== dur) refs.metaSpan.textContent = dur;
    refs.metaSpan.classList.toggle("hidden", !dur);

    if (det.__tmArgsRef !== step.arguments || det.__tmRawArgs !== step._rawArgs) {
      let argsStr = "{}";
      try { argsStr = JSON.stringify(step.arguments || {}, null, 2); } catch (_) {}
      refs.argsPre.textContent = argsStr;
      det.__tmArgsRef = step.arguments;
      det.__tmRawArgs = step._rawArgs;
    }

    if (det.__tmResRef !== step.result || det.__tmHasRes !== (step.result !== undefined)) {
      if (step.result !== undefined) {
        let resStr = "";
        try { resStr = JSON.stringify(step.result, null, 2); } catch (_) { resStr = String(step.result); }
        refs.resPre.textContent = resStr;
        refs.resWrap.classList.remove("hidden");
      } else {
        refs.resPre.textContent = "";
        refs.resWrap.classList.add("hidden");
      }
      det.__tmResRef = step.result;
      det.__tmHasRes = step.result !== undefined;
    }
    det.__tmStepRef = step;
  }

  function syncTraceSlotDOM(traceSlotEl, msg, isStreaming, hasAnswer) {
    const ts = computeTraceState(msg, isStreaming, hasAnswer);
    if (ts.visibleSteps.length === 0) {
      if (traceSlotEl.__tmRefs) {
        traceSlotEl.innerHTML = "";
        traceSlotEl.__tmRefs = null;
      }
      return 0;
    }

    const refs = ensureTraceMasterDOM(traceSlotEl);
    const masterCls = "trace-master" + (isStreaming ? " is-live" : "") + (ts.hasErr ? " has-err" : "");
    if (refs.details.className !== masterCls) refs.details.className = masterCls;
    if (refs.details.__tmPrevShouldOpen !== ts.shouldOpen) {
      refs.details.open = ts.shouldOpen;
      refs.details.__tmPrevShouldOpen = ts.shouldOpen;
    }
    if (refs.titleSpan.textContent !== ts.title) refs.titleSpan.textContent = ts.title;
    if (refs.metaSpan.textContent !== ts.elapsedLabel) refs.metaSpan.textContent = ts.elapsedLabel;
    refs.metaSpan.classList.toggle("hidden", !ts.elapsedLabel);

    const timeline = refs.timeline;
    let activeTailLen = 0;
    for (let i = 0; i < ts.visibleSteps.length; i++) {
      const step = ts.visibleSteps[i];
      let child = timeline.children[i];
      if (step.type === "think" || step.type === "narration") {
        const expectedCls = step.type === "think" ? "trace-inline-think" : "trace-inline-narration";
        if (!child || child.__tmStepType !== step.type) {
          const nextEl = document.createElement("div");
          nextEl.className = expectedCls;
          nextEl.__tmStepType = step.type;
          if (child && typeof timeline.replaceChild === "function") {
            timeline.replaceChild(nextEl, child);
          } else {
            if (child) timeline.removeChild(child);
            timeline.appendChild(nextEl);
          }
          child = nextEl;
        }
        const txt = String(step.text || "").trim();
        const tLen = syncMarkdownBlocksDOM(child, txt);
        if (step.type === "think" && !step.closed) activeTailLen = tLen;
      } else if (step.type === "tool") {
        if (!child || child.__tmStepType !== "tool") {
          const nextEl = createToolStepDOM();
          if (child && typeof timeline.replaceChild === "function") {
            timeline.replaceChild(nextEl, child);
          } else {
            if (child) timeline.removeChild(child);
            timeline.appendChild(nextEl);
          }
          child = nextEl;
        }
        syncToolStepDOM(child, step);
      }
    }
    while (timeline.children.length > ts.visibleSteps.length) {
      timeline.removeChild(timeline.children[timeline.children.length - 1]);
    }
    return activeTailLen;
  }

  function createUserRowDOM(msg) {
    const row = document.createElement("div");
    row.className = "msg-row user";
    const bubble = document.createElement("div");
    bubble.className = "msg-user-bubble";
    bubble.textContent = String(msg.content || "");
    row.appendChild(bubble);
    row.__tmRole = "user";
    row.__tmMsgRef = msg;
    row.__tmContent = bubble.textContent;
    return row;
  }

  function createAssistantRowDOM(msg, idx) {
    const row = document.createElement("div");
    row.className = "msg-row assistant";

    const wrap = document.createElement("div");
    wrap.className = "msg-assistant-wrap";

    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    const img = document.createElement("img");
    img.src = "/assets/tinkmind_icon.svg";
    img.alt = "TinkMind";
    avatar.appendChild(img);

    const body = document.createElement("div");
    body.className = "msg-assistant-body";

    const traceSlot = document.createElement("div");
    traceSlot.className = "msg-trace-slot";

    const contentSlot = document.createElement("div");
    contentSlot.className = "msg-content-slot";

    const caret = document.createElement("span");
    caret.className = "streaming-caret hidden";

    const footerSlot = document.createElement("div");
    footerSlot.className = "msg-footer-slot";

    body.appendChild(traceSlot);
    body.appendChild(contentSlot);
    body.appendChild(caret);
    body.appendChild(footerSlot);

    wrap.appendChild(avatar);
    wrap.appendChild(body);
    row.appendChild(wrap);

    row.__tmRole = "assistant";
    row.__tmSlots = { traceSlot, contentSlot, caret, footerSlot };
    syncAssistantRowDOM(row, msg, idx);
    return row;
  }

  function syncAssistantRowDOM(row, msg, idx) {
    const slots = row.__tmSlots;
    const isStreaming = Boolean(msg.pending);
    const visible = stripThinkAndToolTags(msg.content);

    const thinkTail = syncTraceSlotDOM(slots.traceSlot, msg, isStreaming, Boolean(visible));
    const contentTail = syncMarkdownBlocksDOM(slots.contentSlot, visible);
    slots.caret.classList.toggle("hidden", !isStreaming);

    if (!isStreaming && visible) {
      const metaParts = [];
      if (msg.meta && typeof msg.meta.latency_ms === "number" && msg.meta.latency_ms > 0) {
        const durText = formatDuration(msg.meta.latency_ms);
        if (durText) metaParts.push(durText);
      }
      const footerSig = idx + "|" + metaParts.join("|");
      if (slots.footerSlot.__tmFooterSig !== footerSig) {
        slots.footerSlot.innerHTML =
          '<div class="msg-footer-meta">' +
            '<button class="msg-copy-btn" type="button" data-copy-msg-idx="' + idx + '">复制</button>' +
            metaParts.map((p) => "<span>" + escapeHtml(p) + "</span>").join("<span>·</span>") +
          "</div>";
        slots.footerSlot.__tmFooterSig = footerSig;
      }
    } else if (slots.footerSlot.__tmFooterSig) {
      slots.footerSlot.innerHTML = "";
      slots.footerSlot.__tmFooterSig = "";
    }

    row.__tmMsgRef = msg;
    row.__tmWasPending = isStreaming;
    row.__tmLastTailLen = Math.max(thinkTail, contentTail);
    return row.__tmLastTailLen;
  }

  function updateLiveTimersDOM(sess, msgIdx) {
    if (!sess || state.activeSessionId !== sess.id) return;
    if (!canUseIncrementalDom(el.chatMessages)) return;
    if (renderedSessionId !== sess.id || renderedMessagesRef !== sess.messages) return;
    const row = el.chatMessages.children[msgIdx];
    const msg = sess.messages[msgIdx];
    if (!row || !msg || !row.__tmSlots) return;
    const traceRefs = row.__tmSlots.traceSlot.__tmRefs;
    if (!traceRefs) return;

    const visible = stripThinkAndToolTags(msg.content);
    const ts = computeTraceState(msg, Boolean(msg.pending), Boolean(visible));
    if (traceRefs.titleSpan.textContent !== ts.title) {
      traceRefs.titleSpan.textContent = ts.title;
    }
    if (traceRefs.metaSpan.textContent !== ts.elapsedLabel) {
      traceRefs.metaSpan.textContent = ts.elapsedLabel;
    }
    traceRefs.metaSpan.classList.toggle("hidden", !ts.elapsedLabel);

    const timeline = traceRefs.timeline;
    for (let i = 0; i < timeline.children.length; i++) {
      const child = timeline.children[i];
      if (child && child.__tmStepType === "tool" && child.__tmStepRef && child.__tmStepRef.status === "running") {
        const dur = formatToolDurationLabel(child.__tmStepRef);
        const mSpan = child.__tmToolRefs && child.__tmToolRefs.metaSpan;
        if (mSpan) {
          if (mSpan.textContent !== dur) mSpan.textContent = dur;
          mSpan.classList.toggle("hidden", !dur);
        }
      }
    }
  }

  function updateStreamingMessageDOM(sess, msgIdx) {
    if (!sess || state.activeSessionId !== sess.id) return;
    if (!el.chatMessages) return;

    if (!canUseIncrementalDom(el.chatMessages)) {
      renderChatView();
      return;
    }

    if (
      renderedSessionId !== sess.id ||
      renderedMessagesRef !== sess.messages ||
      !el.chatMessages.children[msgIdx]
    ) {
      renderChatView();
      return;
    }

    const stickToBottom = state.smoothScrollingToBottom
      ? state.chatAutoFollow
      : (state.chatAutoFollow && isChatNearBottom());
    const row = el.chatMessages.children[msgIdx];
    const msg = sess.messages[msgIdx];
    if (row && msg && row.__tmRole === "assistant" && row.__tmSlots) {
      syncAssistantRowDOM(row, msg, msgIdx);
    } else {
      renderChatView();
      return;
    }

    updateTpsReadout();
    const now = Date.now();
    if (now - lastStreamContextMeterAt >= 1000) {
      lastStreamContextMeterAt = now;
      updateContextMeter();
    }
    syncComposerLayoutMetrics();
    if (stickToBottom && el.chatScroll && !state.smoothScrollingToBottom) {
      setChatScrollTopProgrammatic(el.chatScroll.scrollHeight);
    }
    syncScrollBottomButton();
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
      renderedSessionId = null;
      renderedMessagesRef = null;
      cancelSmoothScrollToBottom();
      state.chatAutoFollow = true;
      syncComposerLayoutMetrics();
      syncScrollBottomButton();
      return;
    }

    if (canUseIncrementalDom(el.chatMessages)) {
      const canReuse =
        renderedSessionId === sess.id &&
        renderedMessagesRef === sess.messages &&
        el.chatMessages.children.length <= sess.messages.length;

      if (!canReuse) {
        el.chatMessages.innerHTML = "";
        state.renderedCodeBlocks = [];
        for (let idx = 0; idx < sess.messages.length; idx++) {
          const m = sess.messages[idx];
          el.chatMessages.appendChild(
            m.role === "user" ? createUserRowDOM(m) : createAssistantRowDOM(m, idx)
          );
        }
        renderedSessionId = sess.id;
        renderedMessagesRef = sess.messages;
      } else {
        const existingCount = el.chatMessages.children.length;
        for (let idx = 0; idx < existingCount; idx++) {
          const m = sess.messages[idx];
          const row = el.chatMessages.children[idx];
          if (m.role === "user") {
            if (row.__tmRole !== "user" || row.__tmContent !== String(m.content || "")) {
              const nextRow = createUserRowDOM(m);
              if (typeof el.chatMessages.replaceChild === "function") {
                el.chatMessages.replaceChild(nextRow, row);
              } else {
                el.chatMessages.removeChild(row);
                el.chatMessages.appendChild(nextRow);
              }
            }
          } else {
            if (row.__tmRole !== "assistant" || !row.__tmSlots) {
              const nextRow = createAssistantRowDOM(m, idx);
              if (typeof el.chatMessages.replaceChild === "function") {
                el.chatMessages.replaceChild(nextRow, row);
              } else {
                el.chatMessages.removeChild(row);
                el.chatMessages.appendChild(nextRow);
              }
            } else if (m.pending || row.__tmWasPending || row.__tmMsgRef !== m) {
              syncAssistantRowDOM(row, m, idx);
            }
          }
        }
        for (let idx = existingCount; idx < sess.messages.length; idx++) {
          const m = sess.messages[idx];
          el.chatMessages.appendChild(
            m.role === "user" ? createUserRowDOM(m) : createAssistantRowDOM(m, idx)
          );
        }
      }
      syncComposerLayoutMetrics();
      scrollChatToBottom(false);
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
        if (m.meta && typeof m.meta.latency_ms === "number" && m.meta.latency_ms > 0) {
          const durText = formatDuration(m.meta.latency_ms);
          if (durText) metaParts.push(durText);
        }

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
    syncComposerLayoutMetrics();
    scrollChatToBottom(false);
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
      if (assistantMsg.thinkStartedAt) {
        assistantMsg.thinkElapsedMs = (Number(assistantMsg.thinkElapsedMs) || 0) + Math.max(0, Date.now() - assistantMsg.thinkStartedAt);
        assistantMsg.thinkStartedAt = null;
      }
    };

    const findThinkStep = (itemId, fallbackText) => {
      if (itemId) {
        for (let i = assistantMsg.trace.length - 1; i >= 0; i--) {
          const s = assistantMsg.trace[i];
          if (!s) continue;
          if (s.type !== "think") break;
          if (s.round !== roundCounter) break;
          if (s.item_id === itemId) return s;
        }
      }
      if (currentThinkStep) return currentThinkStep;
      for (let i = assistantMsg.trace.length - 1; i >= 0; i--) {
        const s = assistantMsg.trace[i];
        if (!s) continue;
        if (s.type !== "think") break;
        if (s.round !== roundCounter) break;
        if (itemId && !s.item_id) {
          s.item_id = itemId;
          return s;
        }
        if (fallbackText && String(s.text || "").trim() === String(fallbackText).trim()) {
          return s;
        }
      }
      return null;
    };

    const ensureOpenThink = (itemId) => {
      if (currentThinkStep && !currentThinkStep.closed && (!itemId || !currentThinkStep.item_id || currentThinkStep.item_id === itemId)) {
        if (itemId && !currentThinkStep.item_id) currentThinkStep.item_id = itemId;
        return currentThinkStep;
      }
      if (itemId) {
        for (let i = assistantMsg.trace.length - 1; i >= 0; i--) {
          const s = assistantMsg.trace[i];
          if (!s) continue;
          if (s.type !== "think") break;
          if (s.round !== roundCounter) break;
          if (s.item_id === itemId) {
            if (s.closed) {
              s.closed = false;
              if (!assistantMsg.thinkStartedAt) assistantMsg.thinkStartedAt = Date.now();
            }
            currentThinkStep = s;
            return s;
          }
        }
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
          _startedAt: Date.now(),
          status: "running",
        };
        assistantMsg.trace.push(step);
      }
      if (patch && typeof patch === "object") {
        Object.assign(step, patch);
      }
      if (step.status !== "running") {
        if (typeof step.duration_ms !== "number" && typeof step._startedAt === "number") {
          step.duration_ms = Math.max(0, Date.now() - step._startedAt);
        }
        delete step._startedAt;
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
        const doneTxt = typeof ev.text === "string" ? ev.text : "";
        let step = findThinkStep(ev.item_id, doneTxt);
        if (!step && doneTxt) {
          step = ensureOpenThink(ev.item_id);
        }
        if (step && !step.text && doneTxt) {
          step.text = doneTxt;
        }
        if (step) step.closed = true;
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
          const doneTxt = extractReasoningItemText(item);
          let step = findThinkStep(item.id, doneTxt);
          if (!step && doneTxt) {
            step = ensureOpenThink(item.id);
          }
          if (step && !step.text && doneTxt) {
            step.text = doneTxt;
          }
          if (step) step.closed = true;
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
      roundCounter++;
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

    let hadFrameInChunk = false;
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
        hadFrameInChunk = true;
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
      hadFrameInChunk = false;
      processLines(lines);
      if (hadFrameInChunk && onFrame) onFrame();
    }
    hadFrameInChunk = false;
    if (buffer) {
      processLines([buffer, ""]);
    } else {
      flushBlock();
    }
    if (hadFrameInChunk && onFrame) onFrame();
  }

  function createStreamRenderScheduler(renderFn, getTailSizeFn) {
    let dirty = false;
    let timerId = null;
    let rafId = null;
    let rafPending = false;
    let lastRenderAt = 0;

    const hasRaf = typeof requestAnimationFrame === "function";
    const cancelRaf = typeof cancelAnimationFrame === "function" ? cancelAnimationFrame : null;

    const computeInterval = () => {
      const tailLen = typeof getTailSizeFn === "function" ? Number(getTailSizeFn() || 0) : 0;
      if (tailLen > 12000) return 260;
      if (tailLen > 5000) return 160;
      if (tailLen > 1500) return 90;
      return 50;
    };

    const runNow = () => {
      dirty = false;
      timerId = null;
      rafPending = false;
      rafId = null;
      lastRenderAt = Date.now();
      renderFn();
    };

    const triggerRafOrRun = () => {
      if (hasRaf) {
        rafPending = true;
        rafId = requestAnimationFrame(() => {
          rafPending = false;
          rafId = null;
          if (dirty) runNow();
        });
      } else {
        runNow();
      }
    };

    const schedule = () => {
      dirty = true;
      if (timerId !== null || rafPending) return;
      const elapsed = Date.now() - lastRenderAt;
      const interval = computeInterval();
      if (elapsed >= interval) {
        triggerRafOrRun();
      } else {
        timerId = setTimeout(() => {
          timerId = null;
          if (!dirty) return;
          triggerRafOrRun();
        }, Math.max(16, interval - elapsed));
      }
    };

    const flush = () => {
      if (timerId !== null) {
        clearTimeout(timerId);
        timerId = null;
      }
      if (rafPending && cancelRaf && rafId != null) {
        cancelRaf(rafId);
      }
      rafPending = false;
      rafId = null;
      runNow();
    };

    const cancel = () => {
      dirty = false;
      if (timerId !== null) {
        clearTimeout(timerId);
        timerId = null;
      }
      if (rafPending && cancelRaf && rafId != null) {
        cancelRaf(rafId);
      }
      rafPending = false;
      rafId = null;
    };

    return { schedule, flush, cancel };
  }

  async function sendMessage(overrideText) {
    const text = String(overrideText != null ? overrideText : (el.chatInput ? el.chatInput.value : "")).trim();
    if (!text) return;

    if (text === "/compact") {
      closeAllPopovers(null);
      if (overrideText == null && el.chatInput) {
        el.chatInput.value = "";
        el.chatInput.style.height = "auto";
        syncComposerLayoutMetrics();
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
      syncComposerLayoutMetrics();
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
    const assistantMsgIdx = sess.messages.length;
    sess.messages.push(assistantMsg);
    sess.updatedAt = Date.now();

    renderHistoryList();
    renderChatView();

    const abortController = new AbortController();
    const streamStart = Date.now();
    state.activeStreams.set(sess.id, { abortController, msg: assistantMsg, msgIdx: assistantMsgIdx, sess });
    updateSendButtonState();

    if (!state.thinkTimerHandle) {
      state.thinkTimerHandle = setInterval(() => {
        const active = state.activeSessionId ? state.activeStreams.get(state.activeSessionId) : null;
        if (active && active.msg && active.msg.pending) {
          updateLiveTimersDOM(active.sess, active.msgIdx);
        }
      }, 250);
    }

    const scheduler = createStreamRenderScheduler(
      () => {
        if (state.activeSessionId === sess.id) {
          updateStreamingMessageDOM(sess, assistantMsgIdx);
        }
      },
      () => {
        const row =
          canUseIncrementalDom(el.chatMessages) &&
          renderedSessionId === sess.id &&
          el.chatMessages.children[assistantMsgIdx];
        return row && typeof row.__tmLastTailLen === "number" ? row.__tmLastTailLen : 0;
      }
    );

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
          if (state.activeSessionId === sess.id) scheduler.schedule();
        });
        if (state.activeSessionId === sess.id) scheduler.flush();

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
            delete traceStep._startedAt;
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

        if (state.activeSessionId === sess.id) scheduler.flush();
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
      scheduler.cancel();
      assistantMsg.pending = false;
      const nowDone = Date.now();
      if (assistantMsg.thinkStartedAt) {
        assistantMsg.thinkElapsedMs = (Number(assistantMsg.thinkElapsedMs) || 0) + Math.max(0, nowDone - assistantMsg.thinkStartedAt);
        assistantMsg.thinkStartedAt = null;
      }
      if (Array.isArray(assistantMsg.trace)) {
        assistantMsg.trace.forEach((step) => {
          if (!step) return;
          if (step.type === "think" && !step.closed) {
            step.closed = true;
          } else if (step.type === "tool" && step.status === "running") {
            step.status = "error";
            if (typeof step.duration_ms !== "number" && typeof step._startedAt === "number") {
              step.duration_ms = Math.max(0, nowDone - step._startedAt);
            }
            if (step.result === undefined) {
              step.result = { error: abortController.signal.aborted ? "已停止" : "执行未完成" };
            }
            delete step._startedAt;
          }
        });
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
      if (state.activeSessionId === sess.id) {
        if (
          canUseIncrementalDom(el.chatMessages) &&
          renderedSessionId === sess.id &&
          renderedMessagesRef === sess.messages &&
          el.chatMessages.children[assistantMsgIdx]
        ) {
          const stickToBottom = state.smoothScrollingToBottom
            ? state.chatAutoFollow
            : (state.chatAutoFollow && isChatNearBottom());
          syncAssistantRowDOM(el.chatMessages.children[assistantMsgIdx], assistantMsg, assistantMsgIdx);
          updateContextMeter();
          updateTpsReadout();
          syncComposerLayoutMetrics();
          if (stickToBottom && el.chatScroll && !state.smoothScrollingToBottom) {
            setChatScrollTopProgrammatic(el.chatScroll.scrollHeight);
          }
          syncScrollBottomButton();
        } else {
          renderChatView();
        }
      }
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
        setSidebarCollapsed(true);
        if (el.btnSidebarExpand && typeof el.btnSidebarExpand.focus === "function") {
          el.btnSidebarExpand.focus({ preventScroll: true });
        }
      });
    }
    if (el.btnSidebarExpand) {
      el.btnSidebarExpand.addEventListener("click", () => {
        setSidebarCollapsed(false);
        if (el.btnSidebarCollapse && typeof el.btnSidebarCollapse.focus === "function") {
          el.btnSidebarCollapse.focus({ preventScroll: true });
        }
      });
    }
    if (el.sidebarBackdrop) {
      el.sidebarBackdrop.addEventListener("click", () => {
        setSidebarCollapsed(true);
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
      closeNarrowSidebarIfOpen();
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
          closeNarrowSidebarIfOpen();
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
        closeNarrowSidebarIfOpen();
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
          const hadModal =
            Boolean(el.toolsModal && !el.toolsModal.classList.contains("hidden")) ||
            Boolean(el.renameModal && !el.renameModal.classList.contains("hidden"));
          const hadPopover = popoverRegistry.some(({ pop }) => {
            const p = pop();
            return Boolean(p && !p.classList.contains("hidden"));
          });
          const hadSearchText = Boolean(
            el.searchInput &&
            document.activeElement === el.searchInput &&
            el.searchInput.value
          );
          closeAllPopovers(null);
          if (el.toolsModal) el.toolsModal.classList.add("hidden");
          closeRenameModal();
          if (!hadModal && !hadPopover && !hadSearchText && state.isNarrowViewport && state.narrowSidebarOpen) {
            setSidebarCollapsed(true);
            if (el.btnSidebarExpand && typeof el.btnSidebarExpand.focus === "function") {
              el.btnSidebarExpand.focus({ preventScroll: true });
            }
          }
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
        el.chatInput.style.height = Math.min(MAX_COMPOSER_TEXTAREA_HEIGHT, el.chatInput.scrollHeight) + "px";
        syncComposerLayoutMetrics();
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
          const codeBlk = copyCodeBtn.closest ? copyCodeBtn.closest(".code-block") : null;
          const codeEl = codeBlk && codeBlk.querySelector ? codeBlk.querySelector("pre code") : null;
          if (codeEl && typeof codeEl.textContent === "string") {
            copyToClipboard(codeEl.textContent);
            return;
          }
          const b = state.renderedCodeBlocks[Number(copyCodeBtn.dataset.copyIdx)];
          if (b) copyToClipboard(b.code);
          return;
        }
        const previewBtn = e.target.closest("[data-preview-idx]");
        if (previewBtn) {
          const codeBlk = previewBtn.closest ? previewBtn.closest(".code-block") : null;
          const codeEl = codeBlk && codeBlk.querySelector ? codeBlk.querySelector("pre code") : null;
          if (codeBlk && codeEl && typeof codeEl.textContent === "string") {
            const lang = (codeBlk.dataset && codeBlk.dataset.codeLang) || "html";
            openPreviewDrawer(lang, codeEl.textContent);
            return;
          }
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

    if (el.btnScrollBottom) {
      el.btnScrollBottom.addEventListener("click", () => {
        scrollChatToBottom(true);
      });
    }

    if (el.composerStage) {
      el.composerStage.addEventListener("wheel", (e) => {
        if (!e || !el.chatScroll) return;
        const isEmpty = Boolean(el.main && el.main.classList && el.main.classList.contains("is-empty"));
        if (isEmpty) return;
        const target = e.target;
        if (target && typeof target.closest === "function" && target.closest(".optical-popover")) {
          return;
        }
        const deltaPx = normalizeWheelDeltaY(e, el.chatScroll);
        if (!deltaPx) return;
        if (el.chatInput && (target === el.chatInput || (target && typeof target.closest === "function" && target.closest("#chat-input")))) {
          const canInputScroll = el.chatInput.scrollHeight > el.chatInput.clientHeight + 1;
          if (canInputScroll) {
            const atInputTop = el.chatInput.scrollTop <= 0;
            const atInputBottom = el.chatInput.scrollTop + el.chatInput.clientHeight >= el.chatInput.scrollHeight - 1;
            if ((deltaPx < 0 && !atInputTop) || (deltaPx > 0 && !atInputBottom)) {
              return;
            }
          }
        }
        if (deltaPx < 0) {
          cancelSmoothScrollToBottom();
          state.chatAutoFollow = false;
          lastUserUpwardIntentAt = Date.now();
        }
        el.chatScroll.scrollTop += deltaPx;
      }, { passive: true });
    }

    if (el.chatScroll) {
      el.chatScroll.addEventListener("scroll", onChatScroll, { passive: true });
      el.chatScroll.addEventListener("wheel", (e) => {
        if (e && e.deltaY < 0) {
          cancelSmoothScrollToBottom();
          state.chatAutoFollow = false;
          lastUserUpwardIntentAt = Date.now();
        }
      }, { passive: true });
      el.chatScroll.addEventListener("touchstart", () => {
        if (state.smoothScrollingToBottom) {
          cancelSmoothScrollToBottom();
          if (!isChatNearBottom(SCROLL_BOTTOM_THRESHOLD)) {
            state.chatAutoFollow = false;
            lastUserUpwardIntentAt = Date.now();
          }
          syncScrollBottomButton();
        }
      }, { passive: true });
      el.chatScroll.addEventListener("pointerdown", () => {
        if (state.smoothScrollingToBottom) {
          cancelSmoothScrollToBottom();
          if (!isChatNearBottom(SCROLL_BOTTOM_THRESHOLD)) {
            state.chatAutoFollow = false;
            lastUserUpwardIntentAt = Date.now();
          }
          syncScrollBottomButton();
        }
      }, { passive: true });
      el.chatScroll.addEventListener("keydown", (e) => {
        if (!e || e.ctrlKey || e.altKey || e.metaKey) return;
        const t = e.target;
        const tag = t && t.tagName ? String(t.tagName).toUpperCase() : "";
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (t && t.isContentEditable)) return;
        if (e.key === "ArrowUp" || e.key === "PageUp" || e.key === "Home") {
          cancelSmoothScrollToBottom();
          state.chatAutoFollow = false;
          lastUserUpwardIntentAt = Date.now();
          return;
        }
        if (e.key === "End" && !e.shiftKey) {
          e.preventDefault();
          scrollChatToBottom(true);
        }
      });
    }

    if (el.chatMessages) {
      el.chatMessages.addEventListener("toggle", () => {
        syncComposerLayoutMetrics();
        if (!state.smoothScrollingToBottom) {
          if (getChatDistanceFromBottom() <= 3) {
            state.chatAutoFollow = true;
          } else if (!isChatNearBottom(SCROLL_BOTTOM_THRESHOLD)) {
            state.chatAutoFollow = false;
          }
        }
        syncScrollBottomButton();
      }, true);
    }

    if (typeof ResizeObserver === "function") {
      try {
        const layoutRo = new ResizeObserver(() => {
          syncComposerLayoutMetrics();
          syncScrollBottomButton();
        });
        if (el.chatScroll) layoutRo.observe(el.chatScroll);
        if (el.chatMessages) layoutRo.observe(el.chatMessages);
        if (el.composerStage) layoutRo.observe(el.composerStage);
      } catch (_) {}
    }

    if (el.btnPreviewClose && el.previewDrawer) {
      el.btnPreviewClose.addEventListener("click", () => {
        el.previewDrawer.classList.add("hidden");
        syncComposerLayoutMetrics();
        syncScrollBottomButton();
      });
    }
    if (el.btnPreviewRefresh) {
      el.btnPreviewRefresh.addEventListener("click", () => {
        if (state.previewCode) openPreviewDrawer(state.previewLang, state.previewCode);
      });
    }
    if (typeof window !== "undefined") {
      const onViewportChange = () => {
        syncViewportSidebarMode(false);
        syncComposerLayoutMetrics();
        syncScrollBottomButton();
      };
      if (typeof window.matchMedia === "function") {
        try {
          const mql = window.matchMedia(NARROW_SIDEBAR_QUERY);
          if (mql) {
            if (typeof mql.addEventListener === "function") {
              mql.addEventListener("change", onViewportChange);
            } else if (typeof mql.addListener === "function") {
              mql.addListener(onViewportChange);
            }
          }
        } catch (_) {}
      }
      if (typeof window.addEventListener === "function") {
        window.addEventListener("resize", onViewportChange);
        window.addEventListener("focus", () => {
          if (Date.now() - state.lastHealthFetchAt >= 3000) {
            refreshHealth();
          }
        });
      }
    }
  }

  // ==================== Init ====================

  function init() {
    if (!el.app || !el.chatInput) return;
    loadPrefs();
    applyTheme(state.theme);
    syncViewportSidebarMode(true);
    syncToolbarAndEffortUI();
    loadLocalSessions();
    renderHistoryList();
    renderChatView();
    syncComposerLayoutMetrics();
    syncScrollBottomButton();
    updateSendButtonState();
    bindEvents();
    refreshHealth();
    loadSandboxTools();
    hydrateServerSessions();
    setInterval(refreshHealth, 15000);
  }

  if (typeof globalThis !== "undefined") {
    globalThis.__tinkmindTestHooks = {
      formatDuration,
      renderMarkdown,
      splitMarkdownStableBlocks,
      syncMarkdownBlocksDOM,
      katexFormulaCache,
      renderCodeBlockHtml,
      renderTraceHtml,
      renderChatView,
      updateStreamingMessageDOM,
      updateLiveTimersDOM,
      createStreamRenderScheduler,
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
      syncViewportSidebarMode,
      setSidebarCollapsed,
      NARROW_SIDEBAR_BREAKPOINT,
      SCROLL_BOTTOM_THRESHOLD,
      isChatNearBottom,
      syncScrollBottomButton,
      scrollChatToBottom,
      syncComposerLayoutMetrics,
    };
  }

  init();
})();
