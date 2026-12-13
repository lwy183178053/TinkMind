/* TinkMind Minimalist Flat Chat & Dynamic Context Client (Zero-CDN) */
(function () {
  "use strict";

  const STORAGE_KEY_SESSIONS = "tinkmind_sessions_v1";
  const STORAGE_KEY_THEME = "tinkmind_theme_v1";
  const STORAGE_KEY_SIDEBAR = "tinkmind_sidebar_v1";
  const STORAGE_KEY_PREFS = "tinkmind_prefs_v1";
  const MAX_SAVED_SESSIONS = 50;
  const DEFAULT_CONTEXT_LENGTH = 131072; // 128K
  const AUTO_COMPACT_RATIO = 0.90;
  const RING_CIRCUMFERENCE = 43.98;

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

  const $ = (id) => document.getElementById(id);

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
    const node = document.createElement("div");
    node.className = "toast" + (isError ? " error" : "");
    node.textContent = msg;
    el.toastContainer.appendChild(node);
    requestAnimationFrame(() => node.classList.add("show"));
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
      const detail = (data && (data.detail || data.error || data.message)) || ("HTTP " + res.status);
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return data;
  }

  async function copyToClipboard(text) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        showToast("已复制");
        return;
      }
    } catch (_) {}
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
    const found = state.models.find((m) => m.id === state.selectedModelId);
    return found || state.models[0] || {
      id: state.health.model_name || "TinkMind-1.3B",
      name: state.health.model_name || "TinkMind-1.3B",
      context_length: DEFAULT_CONTEXT_LENGTH,
    };
  }

  function applyTheme(theme) {
    state.theme = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", state.theme);
    const logoSrc = state.theme === "dark" ? "/assets/tinkmind_logo_dark.svg" : "/assets/tinkmind_logo_light.svg";
    if (el.sidebarLogoImg) el.sidebarLogoImg.src = logoSrc;
    if (el.welcomeLogoImg) el.welcomeLogoImg.src = logoSrc;
    document.querySelectorAll("[data-theme-choice]").forEach((b) => {
      b.classList.toggle("active", b.dataset.themeChoice === state.theme);
    });
    try {
      localStorage.setItem(STORAGE_KEY_THEME, state.theme);
    } catch (_) {}
  }

  function applySidebarState() {
    el.app.classList.toggle("sidebar-collapsed", state.sidebarCollapsed);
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
    el.effortTriggerLabel.textContent = (sel.name || sel.id) + " · " + stop.label;
    el.vialEngineName.textContent = sel.name || sel.id;
    el.effortSlider.value = String(state.effortIdx);
    el.effortSlider.style.setProperty("--effort-pct", effortPct);
    el.effortSliderVal.textContent = stop.label;
    document.querySelectorAll(".effort-tick").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.effortIdx) === state.effortIdx);
    });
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

  // ==================== Dynamic Context Meter & Auto-Compaction ====================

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
    const m = estimateSessionTokens(true);
    const pctNum = Math.min(100, Math.round(m.ratio * 1000) / 10);
    const pctLabel = pctNum < 1 && m.total > 0 ? "<1%" : Math.round(pctNum) + "%";

    const dashOffset = RING_CIRCUMFERENCE * (1 - m.ratio);
    el.ringProgress.style.strokeDashoffset = dashOffset.toFixed(2);
    el.contextRingPct.textContent = pctLabel;

    el.vialCapLabel.textContent = formatContextShort(m.maxLen, true);
    el.vialTick1.textContent = formatContextShort(m.maxLen * 0.25, false);
    el.vialTick2.textContent = formatContextShort(m.maxLen * 0.5, false);
    el.vialTick3.textContent = formatContextShort(m.maxLen * 0.75, false);

    el.vialPctText.textContent = pctNum.toFixed(1) + "%";
    el.vialLiquid.style.height = Math.max(6, Math.min(100, pctNum)).toFixed(1) + "%";
    el.vialTotalTokens.textContent = m.total.toLocaleString() + " / " + formatContextShort(m.maxLen, false);
    el.bkSystem.textContent = String(m.sysTokens);
    el.bkConv.textContent = m.convTokens.toLocaleString();
    el.bkTools.textContent = m.toolTokens.toLocaleString();

    const sess = getActiveSession();
    el.btnCompactNow.disabled = state.isCompacting || !sess || sess.messages.length < 3;
  }

  async function compactActiveSession(isAuto) {
    const sess = getActiveSession();
    if (!sess || sess.messages.length < 3) {
      if (!isAuto) showToast("对话轮次不足，无需压缩");
      return false;
    }
    if (state.isCompacting) return false;
    state.isCompacting = true;
    updateContextMeter();

    const beforeStats = estimateSessionTokens(false);
    const beforePct = Math.round(beforeStats.ratio * 100);

    try {
      const apiMsgs = sess.messages
        .filter((m) => m && !m.pending && !m.error)
        .map((m) => ({
          role: m.role,
          content: m.role === "assistant" ? stripThinkAndToolTags(m.content) : m.content,
        }))
        .filter((m) => m.content);

      const data = await apiJson("/api/context/compact", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: apiMsgs,
          model: getSelectedModel().id,
          target_ratio: 0.25,
        }),
      });

      const nextMsgs = Array.isArray(data && data.compacted_messages) ? data.compacted_messages : [];
      if (nextMsgs.length > 0) {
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
      }
      const afterStats = estimateSessionTokens(false);
      const afterPct = Math.round(afterStats.ratio * 100);
      const prefix = isAuto ? "上下文超 90% 已压缩 " : "已压缩上下文 ";
      showToast(prefix + beforePct + "% → " + afterPct + "%");
      return true;
    } catch (err) {
      if (!isAuto) showToast("压缩失败: " + err.message, true);
      return false;
    } finally {
      state.isCompacting = false;
      updateContextMeter();
    }
  }

  // ==================== Slash & Workflow Commands ====================

  function filteredWorkflowCommands() {
    const val = el.chatInput.value.trim().toLowerCase();
    if (!val.startsWith("/")) return WORKFLOW_COMMANDS;
    return WORKFLOW_COMMANDS.filter((c) => c.cmd.startsWith(val));
  }

  function renderQuickPopover(items) {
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
    if (!clean) return;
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
    if (state.activeSessionId === sid) el.chatTitleBar.textContent = sess.title;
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

  // ==================== Markdown & Live Sandboxed Preview ====================

  function isPreviewableLang(lang, code) {
    const l = String(lang || "").toLowerCase();
    if (l === "html" || l === "htm" || l === "svg") return true;
    if (l === "xml" && code.toLowerCase().includes("<svg")) return true;
    if (l === "js" || l === "javascript") return true;
    return false;
  }

  function buildSandboxedSrcdoc(lang, code) {
    const l = String(lang || "").toLowerCase();
    if (l === "svg" || (l === "xml" && code.toLowerCase().includes("<svg"))) {
      return '<!DOCTYPE html><html><body style="margin:0;display:grid;place-items:center;min-height:100vh;background:#f8fafc;">' + code + "</body></html>";
    }
    if (l === "js" || l === "javascript") {
      return '<!DOCTYPE html><html><head><meta charset="utf-8"><style>body{font-family:system-ui,sans-serif;padding:16px;margin:0;color:#0f172a;background:#fff}pre{background:#f1f5f9;padding:12px;border-radius:8px;overflow:auto}</style></head><body><div id="app"></div><pre id="console-out"></pre><script>(function(){const out=document.getElementById("console-out");const log=(...a)=>{out.textContent+=a.map(x=>typeof x==="object"?JSON.stringify(x,null,2):String(x)).join(" ")+"\\n";};console.log=log;console.info=log;console.warn=log;console.error=(...a)=>log("ERROR:",...a);try{\n' + code + "\n}catch(e){log('Runtime Error:', e && e.message ? e.message : e);}})();<\/script></body></html>";
    }
    return code;
  }

  function openPreviewDrawer(lang, code) {
    state.previewLang = lang || "html";
    state.previewCode = code || "";
    el.previewLangLabel.textContent = state.previewLang;
    el.previewIframe.setAttribute("sandbox", "allow-scripts");
    el.previewIframe.srcdoc = buildSandboxedSrcdoc(state.previewLang, state.previewCode);
    el.previewDrawer.classList.remove("hidden");
  }

  function formatInlineMarkdown(raw) {
    let s = escapeHtml(raw);
    const codeSpans = [];
    s = s.replace(/`([^`\n]+)`/g, (_, inner) => {
      const idx = codeSpans.length;
      codeSpans.push("<code>" + inner + "</code>");
      return "\x00CODE" + idx + "\x00";
    });
    s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
    s = s.replace(/\x00CODE(\d+)\x00/g, (_, idx) => codeSpans[Number(idx)] || "");
    return s;
  }

  function renderTextBlocks(text) {
    const lines = text.split(/\r?\n/);
    const out = [];
    let listType = null;
    let paraLines = [];

    function flushPara() {
      if (paraLines.length > 0) {
        out.push("<p>" + paraLines.map(formatInlineMarkdown).join("<br />") + "</p>");
        paraLines = [];
      }
    }
    function closeList() {
      if (listType) {
        out.push(listType === "ul" ? "</ul>" : "</ol>");
        listType = null;
      }
    }

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const trimmed = line.trim();
      if (!trimmed) {
        flushPara();
        closeList();
        continue;
      }
      if (trimmed.startsWith("> ")) {
        flushPara();
        closeList();
        out.push("<blockquote>" + formatInlineMarkdown(trimmed.slice(2)) + "</blockquote>");
        continue;
      }
      const h = trimmed.match(/^(#{1,3})\s+(.+)$/);
      if (h) {
        flushPara();
        closeList();
        out.push("<h" + h[1].length + ">" + formatInlineMarkdown(h[2]) + "</h" + h[1].length + ">");
        continue;
      }
      const ul = trimmed.match(/^[-*•]\s+(.+)$/);
      if (ul) {
        flushPara();
        if (listType !== "ul") {
          closeList();
          out.push("<ul>");
          listType = "ul";
        }
        out.push("<li>" + formatInlineMarkdown(ul[1]) + "</li>");
        continue;
      }
      const ol = trimmed.match(/^\d+[.)]\s+(.+)$/);
      if (ol) {
        flushPara();
        if (listType !== "ol") {
          closeList();
          out.push("<ol>");
          listType = "ol";
        }
        out.push("<li>" + formatInlineMarkdown(ol[1]) + "</li>");
        continue;
      }
      closeList();
      paraLines.push(line);
    }
    flushPara();
    closeList();
    return out.join("");
  }

  function renderMarkdown(rawText) {
    const text = String(rawText == null ? "" : rawText);
    if (!text.trim()) return "";
    const fenceRe = /```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g;
    let lastIndex = 0;
    let html = "";
    let match;
    while ((match = fenceRe.exec(text)) !== null) {
      if (match.index > lastIndex) {
        html += renderTextBlocks(text.slice(lastIndex, match.index));
      }
      const lang = (match[1] || "text").trim();
      const code = match[2].replace(/\n$/, "");
      const blockIdx = state.renderedCodeBlocks.length;
      state.renderedCodeBlocks.push({ lang, code });
      const canPreview = isPreviewableLang(lang, code);
      html +=
        '<div class="code-block">' +
          '<div class="code-block-header">' +
            "<span>" + escapeHtml(lang) + "</span>" +
            '<div class="code-block-actions">' +
              (canPreview ? '<button class="code-action-btn preview" type="button" data-preview-idx="' + blockIdx + '">预览</button>' : "") +
              '<button class="code-action-btn copy" type="button" data-copy-idx="' + blockIdx + '">复制</button>' +
            "</div>" +
          "</div>" +
          "<pre><code>" + escapeHtml(code) + "</code></pre>" +
        "</div>";
      lastIndex = fenceRe.lastIndex;
    }
    if (lastIndex < text.length) {
      html += renderTextBlocks(text.slice(lastIndex));
    }
    return html;
  }

  function formatDurationSec(ms) {
    if (!ms || ms < 0) return "";
    return (ms / 1000).toFixed(1) + "s";
  }

  function renderTraceHtml(msg, isStreaming, hasAnswer) {
    const trace = msg && Array.isArray(msg.trace) ? msg.trace : [];
    if (trace.length === 0) return "";

    const thinkSteps = trace.filter((s) => s.type === "think" && String(s.text || "").trim());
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
    }

    const shouldOpen = isStreaming || hasErr || !hasAnswer;
    let inner = "";
    trace.forEach((step) => {
      if (step.type === "think") {
        const txt = String(step.text || "").trim();
        if (!txt && !isStreaming) return;
        inner += '<div class="trace-inline-think">' + escapeHtml(txt) + "</div>";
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

  function updateTpsReadout() {
    if (state.lastTps != null && state.lastTps > 0) {
      el.tpsReadout.textContent = state.lastTps.toFixed(1) + " tok/s";
      el.tpsReadout.classList.remove("hidden");
    } else {
      el.tpsReadout.classList.add("hidden");
    }
  }

  function renderChatView() {
    const sess = getActiveSession();
    const isEmpty = !sess || !Array.isArray(sess.messages) || sess.messages.length === 0;
    el.main.classList.toggle("is-empty", isEmpty);
    el.chatTitleBar.textContent = sess && !isEmpty ? (sess.title || "新建对话") : "";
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
    el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
  }

  // ==================== Streaming Chat Request ====================

  function updateSendButtonState() {
    const active = state.activeSessionId && state.activeStreams.has(state.activeSessionId);
    const hasText = el.chatInput.value.trim().length > 0;
    el.btnSend.disabled = !active && !hasText;
    el.btnSend.querySelector(".icon-send-arrow").classList.toggle("hidden", active);
    el.btnSend.querySelector(".icon-stop-square").classList.toggle("hidden", !active);
    el.btnSend.title = active ? "停止" : "发送 (Enter)";
  }

  async function sendMessage(overrideText) {
    const text = String(overrideText != null ? overrideText : el.chatInput.value).trim();
    if (!text) return;

    if (text === "/compact") {
      closeAllPopovers(null);
      if (overrideText == null) {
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

    // Auto-compact at >= 90% of selected model's context_length
    const preStats = estimateSessionTokens(true);
    if (preStats.ratio >= AUTO_COMPACT_RATIO && sess.messages.length >= 3) {
      await compactActiveSession(true);
    }

    if (overrideText == null) {
      el.chatInput.value = "";
      el.chatInput.style.height = "auto";
    }

    const apiMessages = sess.messages
      .filter((m) => m && !m.pending && !m.error)
      .map((m) => ({
        role: m.role,
        content: m.role === "assistant" ? stripThinkAndToolTags(m.content) : m.content,
      }))
      .filter((m) => m.content);
    apiMessages.push({ role: "user", content: text });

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
    const payload = {
      model: getSelectedModel().id,
      messages: apiMessages,
      enable_thinking: true,
      enable_tools: state.enableTools,
      reasoning_effort: stop.key,
    };

    try {
      const res = await fetch("/api/agent/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: abortController.signal,
      });
      if (!res.ok) {
        throw new Error("HTTP " + res.status);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let inThink = false;
      let currentThinkStep = null;
      let thinkScanBuf = "";

      const processThinkChunk = (chunk) => {
        thinkScanBuf += chunk;
        while (thinkScanBuf.length > 0) {
          if (!inThink) {
            const openIdx = thinkScanBuf.indexOf("<think>");
            if (openIdx !== -1) {
              thinkScanBuf = thinkScanBuf.slice(openIdx + 7);
              inThink = true;
              if (!assistantMsg.thinkStartedAt) assistantMsg.thinkStartedAt = Date.now();
              currentThinkStep = { type: "think", text: "", closed: false };
              assistantMsg.trace.push(currentThinkStep);
              continue;
            }
            const lastLt = thinkScanBuf.lastIndexOf("<");
            if (lastLt !== -1 && "<think>".startsWith(thinkScanBuf.slice(lastLt))) {
              thinkScanBuf = thinkScanBuf.slice(lastLt);
            } else {
              thinkScanBuf = "";
            }
            break;
          } else {
            const closeIdx = thinkScanBuf.indexOf("</think>");
            if (closeIdx !== -1) {
              if (currentThinkStep) {
                currentThinkStep.text += thinkScanBuf.slice(0, closeIdx);
                currentThinkStep.closed = true;
              }
              thinkScanBuf = thinkScanBuf.slice(closeIdx + 8);
              inThink = false;
              if (assistantMsg.thinkStartedAt && !assistantMsg.thinkElapsedMs) {
                assistantMsg.thinkElapsedMs = Date.now() - assistantMsg.thinkStartedAt;
              }
              continue;
            }
            const lastLt = thinkScanBuf.lastIndexOf("<");
            if (lastLt !== -1 && "</think>".startsWith(thinkScanBuf.slice(lastLt))) {
              if (currentThinkStep) currentThinkStep.text += thinkScanBuf.slice(0, lastLt);
              thinkScanBuf = thinkScanBuf.slice(lastLt);
            } else {
              if (currentThinkStep) currentThinkStep.text += thinkScanBuf;
              thinkScanBuf = "";
            }
            break;
          }
        }
      };

      const handleEvent = (ev) => {
        if (!ev || typeof ev !== "object") return;
        if (ev.type === "delta") {
          const d = String(ev.delta || "");
          assistantMsg.content += d;
          if (d.trim()) {
            assistantMsg.tokens.push({ text: d, exit_step: ev.exit_step || 1 });
          }
          const elapsedSec = Math.max(0.1, (Date.now() - streamStart) / 1000);
          state.lastTps = assistantMsg.tokens.length / elapsedSec;
          processThinkChunk(d);
        } else if (ev.type === "tool_call") {
          assistantMsg.trace.push({
            type: "tool",
            call_id: ev.call_id,
            name: ev.name,
            arguments: ev.arguments || {},
            status: "running",
          });
        } else if (ev.type === "tool_result") {
          const item = assistantMsg.trace.find((s) => s.type === "tool" && s.call_id === ev.call_id)
            || assistantMsg.trace.slice().reverse().find((s) => s.type === "tool" && s.name === ev.name);
          if (item) {
            item.status = ev.ok ? "ok" : "error";
            item.result = ev.result;
            item.duration_ms = ev.duration_ms;
          }
        } else if (ev.type === "done") {
          if (inThink && thinkScanBuf && currentThinkStep) {
            currentThinkStep.text += thinkScanBuf;
            thinkScanBuf = "";
          }
          if (ev.raw_text && !assistantMsg.content) assistantMsg.content = ev.raw_text;
          if (currentThinkStep && !currentThinkStep.closed) currentThinkStep.closed = true;
          inThink = false;
          thinkScanBuf = "";
          if (assistantMsg.thinkStartedAt && !assistantMsg.thinkElapsedMs) {
            assistantMsg.thinkElapsedMs = Date.now() - assistantMsg.thinkStartedAt;
          }
          if (ev.completion_tokens && ev.latency_ms > 0) {
            state.lastTps = ev.completion_tokens / (ev.latency_ms / 1000);
          }
          assistantMsg.meta = {
            mode: ev.mode,
            avg_exit_steps: ev.avg_exit_steps,
            latency_ms: ev.latency_ms,
            completion_tokens: ev.completion_tokens,
          };
        } else if (ev.type === "error") {
          assistantMsg.error = true;
          assistantMsg.content += "\n\n**错误**：" + (ev.error || "未知错误");
        }
        if (state.activeSessionId === sess.id) renderChatView();
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() || "";
        for (let i = 0; i < lines.length; i++) {
          const line = lines[i].trim();
          if (!line.startsWith("data:")) continue;
          const jsonStr = line.slice(5).trim();
          if (!jsonStr || jsonStr === "[DONE]") continue;
          try {
            handleEvent(JSON.parse(jsonStr));
          } catch (_) {}
        }
      }
    } catch (err) {
      if (err && err.name !== "AbortError") {
        assistantMsg.error = true;
        assistantMsg.content += "\n\n**连接中断**：" + (err.message || String(err));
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
    try {
      const h = await apiJson("/api/health");
      state.health = h;
      if (Array.isArray(h.models) && h.models.length > 0) {
        state.models = h.models;
        if (!state.models.some((m) => m.id === state.selectedModelId)) {
          state.selectedModelId = state.models[0].id;
        }
      }
      syncToolbarAndEffortUI();
    } catch (_) {}
  }

  async function loadSandboxTools() {
    try {
      const data = await apiJson("/api/sandbox/tools");
      state.sandboxTools = Array.isArray(data && data.tools) ? data.tools : [];
      const enabled = state.sandboxTools.filter((t) => t.enabled);
      el.toolsInfoList.innerHTML = enabled
        .map((t) =>
          '<div class="tool-info-row">' +
            '<span class="tool-info-icon">' + escapeHtml(TOOL_ICONS[t.name] || "⚙") + "</span>" +
            '<div class="tool-info-meta">' +
              '<div class="tool-info-name">' + escapeHtml(t.label || t.name) + "</div>" +
              '<div class="tool-info-desc">' + escapeHtml(t.description || "") + "</div>" +
            "</div>" +
          "</div>"
        )
        .join("");
    } catch (_) {}
  }

  // ==================== Event Bindings ====================

  function bindEvents() {
    el.btnSidebarCollapse.addEventListener("click", () => {
      state.sidebarCollapsed = true;
      applySidebarState();
    });
    el.btnSidebarExpand.addEventListener("click", () => {
      state.sidebarCollapsed = false;
      applySidebarState();
    });
    el.btnSearchToggle.addEventListener("click", () => {
      el.searchWrap.classList.toggle("hidden");
      if (!el.searchWrap.classList.contains("hidden")) el.searchInput.focus();
    });
    el.searchInput.addEventListener("input", () => {
      state.searchQuery = el.searchInput.value;
      renderHistoryList();
    });

    const startNewChat = () => {
      state.activeSessionId = null;
      closeAllPopovers(null);
      renderHistoryList();
      renderChatView();
      el.chatInput.focus();
    };
    el.btnNewChat.addEventListener("click", startNewChat);
    el.brandHome.addEventListener("click", startNewChat);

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

    // Popovers & Tools Modal
    el.btnPrefsToggle.addEventListener("click", (e) => {
      e.stopPropagation();
      togglePopover(el.prefsPopover, el.btnPrefsToggle);
    });
    el.btnToolsModal.addEventListener("click", () => {
      closeAllPopovers(null);
      loadSandboxTools();
      el.toolsModal.classList.remove("hidden");
    });
    el.btnCloseToolsModal.addEventListener("click", () => el.toolsModal.classList.add("hidden"));
    el.toolsModal.addEventListener("click", (e) => {
      if (e.target === el.toolsModal) el.toolsModal.classList.add("hidden");
    });

    el.btnCloseRenameModal.addEventListener("click", closeRenameModal);
    el.btnRenameCancel.addEventListener("click", closeRenameModal);
    el.btnRenameSave.addEventListener("click", commitRenameSession);
    el.renameModal.addEventListener("click", (e) => {
      if (e.target === el.renameModal) closeRenameModal();
    });
    el.renameModalInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.isComposing) {
        e.preventDefault();
        commitRenameSession();
      }
    });

    el.btnEffortTrigger.addEventListener("click", (e) => {
      e.stopPropagation();
      togglePopover(el.effortPopover, el.btnEffortTrigger);
    });
    el.btnVialTrigger.addEventListener("click", (e) => {
      e.stopPropagation();
      updateContextMeter();
      togglePopover(el.vialPopover, el.btnVialTrigger);
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".optical-popover")) {
        closeAllPopovers(null);
      }
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeAllPopovers(null);
        el.toolsModal.classList.add("hidden");
        closeRenameModal();
      }
    });

    // Theme & Preferences
    document.querySelectorAll("[data-theme-choice]").forEach((btn) => {
      btn.addEventListener("click", () => applyTheme(btn.dataset.themeChoice));
    });

    // Model selector inside Effort Popover
    el.modelList.addEventListener("click", (e) => {
      const opt = e.target.closest("[data-model-id]");
      if (!opt) return;
      state.selectedModelId = opt.dataset.modelId;
      savePrefs();
      syncToolbarAndEffortUI();
    });

    // Effort slider
    el.effortSlider.addEventListener("input", () => {
      state.effortIdx = Number(el.effortSlider.value);
      savePrefs();
      syncToolbarAndEffortUI();
    });
    document.querySelectorAll(".effort-tick").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.effortIdx = Number(btn.dataset.effortIdx);
        savePrefs();
        syncToolbarAndEffortUI();
      });
    });

    // Workflow command clicks & Vial compact button (insert-only on slash selection)
    el.quickPopover.addEventListener("click", (e) => {
      const item = e.target.closest("[data-cmd]");
      if (!item) return;
      insertSlashCommand(item.dataset.cmd);
    });
    el.btnCompactNow.addEventListener("click", () => {
      closeAllPopovers(null);
      compactActiveSession(false);
    });

    // Slash `/` auto-menu while typing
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
          el.quickPopover.classList.remove("hidden");
        } else {
          el.quickPopover.classList.add("hidden");
        }
      } else if (!el.quickPopover.classList.contains("hidden")) {
        el.quickPopover.classList.add("hidden");
      }
    });

    el.chatInput.addEventListener("keydown", (e) => {
      const slashOpen = !el.quickPopover.classList.contains("hidden");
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

    el.btnSend.addEventListener("click", () => {
      const active = state.activeSessionId && state.activeStreams.get(state.activeSessionId);
      if (active && active.abortController) {
        active.abortController.abort();
      } else {
        sendMessage();
      }
    });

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
        if (m) copyToClipboard(stripThinkAndToolTags(m.content));
      }
    });

    el.btnPreviewClose.addEventListener("click", () => el.previewDrawer.classList.add("hidden"));
    el.btnPreviewRefresh.addEventListener("click", () => {
      if (state.previewCode) openPreviewDrawer(state.previewLang, state.previewCode);
    });
  }

  // ==================== Init ====================

  function init() {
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

  init();
})();
