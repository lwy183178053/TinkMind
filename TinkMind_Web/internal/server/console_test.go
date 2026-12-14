package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"tinkmind_web/internal/config"
	"tinkmind_web/internal/relay"
)

func TestStaticUIMinimalistFlatGuards(t *testing.T) {
	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	r := newTestRouter(t, cfg)

	fetch := func(route string) string {
		req := httptest.NewRequest(http.MethodGet, route, nil)
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("GET %s status=%d", route, rec.Code)
		}
		return rec.Body.String()
	}

	html := fetch("/")
	css := fetch("/styles.css")
	js := fetch("/app.js")
	consoleHTML := fetch(cfg.ConsolePath)

	// Public index.html guards
	for _, reqHTML := range []string{
		`data-theme="light"`,
		`<meta name="description"`,
		`property="og:description"`,
		`id="btn-theme-toggle"`,
		`theme-icon-sun`,
		`theme-icon-moon`,
		`/assets/tinkmind_logo_light.svg`,
		"/compact", "TinkMind-1.3B · Medium", "Low", "Medium", "High", "luminous-slider", "rename-modal", "重命名对话",
	} {
		if !strings.Contains(html, reqHTML) {
			t.Fatalf("index.html missing required UI element %q", reqHTML)
		}
	}
	for _, badHTML := range []string{
		"快速", "均衡", ">深度<", "深度 0.92", "· 深度", "自动", "0.55", "0.78", "0.92", "置顶",
		"节点", "nodes-modal", "/api/nodes", "/api/providers",
		"/new", "/clear", "64k",
		"relay", "online", "openai",
		"effort-engine-tag", "vial-ready-badge", "vial-state-label",
		"btn-quick-insert", `id="btn-tools"`, "btn-tools-modal", "tools-modal", "tools-info-list", "内置工具",
		"btn-prefs-toggle", "prefs-popover", "theme-segmented", "data-theme-choice", ">外观<",
		"btn-deep-think", "深度思考",
		"mode-capsule", "optical-aura",
		"json_format", "text_stats",
		"http://", "https://", "loopmind", "灵环",
	} {
		if strings.Contains(strings.ToLower(html), strings.ToLower(badHTML)) {
			t.Fatalf("index.html must not contain %q", badHTML)
		}
	}
	for _, badBadge := range []string{">SANDBOX<", ">RELAY<", ">ONLINE<", ">OPENAI<"} {
		if strings.Contains(html, badBadge) {
			t.Fatalf("index.html must not contain mode badge %q", badBadge)
		}
	}

	// Ensure #effort-popover and #vial-popover contain zero "sandbox" (case-insensitive)
	extractDivByID := func(doc, id string) string {
		marker := `id="` + id + `"`
		idx := strings.Index(doc, marker)
		if idx == -1 {
			t.Fatalf("index.html missing %s", marker)
		}
		start := strings.LastIndex(doc[:idx], "<div")
		if start == -1 {
			t.Fatalf("index.html missing opening <div for %s", id)
		}
		depth := 0
		pos := start
		for pos < len(doc) {
			nextOpen := strings.Index(doc[pos:], "<div")
			nextClose := strings.Index(doc[pos:], "</div>")
			if nextClose == -1 {
				t.Fatalf("index.html unclosed <div> for %s", id)
			}
			if nextOpen != -1 && nextOpen < nextClose {
				depth++
				pos += nextOpen + 4
			} else {
				depth--
				pos += nextClose + 6
				if depth == 0 {
					return doc[start:pos]
				}
			}
		}
		t.Fatalf("index.html unclosed <div> for %s", id)
		return ""
	}
	for _, popID := range []string{"effort-popover", "vial-popover"} {
		popHTML := extractDivByID(html, popID)
		if strings.Contains(strings.ToLower(popHTML), "sandbox") {
			t.Fatalf("index.html #%s must not contain sandbox, got:\n%s", popID, popHTML)
		}
	}
	// Ensure .effort-ticks stop labels use Low/Medium/High without legacy "深度"
	ticksStart := strings.Index(html, `class="effort-ticks"`)
	if ticksStart == -1 {
		t.Fatalf("index.html missing .effort-ticks")
	}
	ticksEnd := strings.Index(html[ticksStart:], "</div>")
	if ticksEnd == -1 {
		t.Fatalf("index.html unclosed .effort-ticks")
	}
	effortTicksHTML := html[ticksStart : ticksStart+ticksEnd]
	if strings.Contains(effortTicksHTML, "深度") {
		t.Fatalf("index.html .effort-ticks must not contain legacy effort label \"深度\":\n%s", effortTicksHTML)
	}

	// styles.css guards (flat page/sidebar/topbar/composer + strictly scoped optical signature widgets & history fade mask)
	for _, reqCSS := range []string{
		".luminous-slider",
		".vial-glass",
		".vial-liquid",
		".theme-toggle-btn",
		".theme-icon-sun",
		".theme-icon-moon",
		"scrollbar-width: none;",
		"mask-image:",
		"/* === SCOPED MASK: SIDEBAR HISTORY BOTTOM FADE === */",
		"/* === END SCOPED MASK === */",
		"/* === SIGNATURE WIDGET 1: LUMINOUS EFFORT SLIDER === */",
		"/* === END SIGNATURE WIDGET 1 === */",
		"/* === SIGNATURE WIDGET 2: 3D GLASS CONTEXT VIAL === */",
		"/* === END SIGNATURE WIDGET 2 === */",
	} {
		if !strings.Contains(css, reqCSS) {
			t.Fatalf("styles.css missing required widget selector/delimiter %q", reqCSS)
		}
	}
	stripScopedWidget := func(src, startMarker, endMarker string) string {
		s := strings.Index(src, startMarker)
		e := strings.Index(src, endMarker)
		if s == -1 || e == -1 || s >= e {
			t.Fatalf("styles.css invalid scoped widget delimiters %q .. %q", startMarker, endMarker)
		}
		return src[:s] + src[e+len(endMarker):]
	}
	strippedCSS := stripScopedWidget(css, "/* === SCOPED MASK: SIDEBAR HISTORY BOTTOM FADE === */", "/* === END SCOPED MASK === */")
	strippedCSS = stripScopedWidget(strippedCSS, "/* === SIGNATURE WIDGET 1: LUMINOUS EFFORT SLIDER === */", "/* === END SIGNATURE WIDGET 1 === */")
	strippedCSS = stripScopedWidget(strippedCSS, "/* === SIGNATURE WIDGET 2: 3D GLASS CONTEXT VIAL === */", "/* === END SIGNATURE WIDGET 2 === */")
	for _, badGrad := range []string{"linear-gradient", "radial-gradient"} {
		if strings.Contains(strings.ToLower(strippedCSS), badGrad) {
			t.Fatalf("styles.css outside the scoped signature widgets/history fade mask must not contain %q", badGrad)
		}
	}
	for _, badCSS := range []string{".optical-aura", ".mode-capsule", ".tools-modal-card", ".prefs-popover", "btn-deep-think", "深度思考", "64k", "http://", "https://", "loopmind", "灵环"} {
		if strings.Contains(strings.ToLower(css), strings.ToLower(badCSS)) {
			t.Fatalf("styles.css must not contain %q", badCSS)
		}
	}

	// app.js guards
	for _, reqJS := range []string{"EFFORT_STOPS", "insertSlashCommand", "/compact", `"Low"`, `"Medium"`, `"High"`, `theme: "light"`, `"btn-theme-toggle"`} {
		if !strings.Contains(js, reqJS) {
			t.Fatalf("app.js missing %q", reqJS)
		}
	}
	for _, badJS := range []string{
		"快速", "均衡", "深度", "自动", "0.55", "0.78", "0.92", "early_exit_threshold",
		"window.prompt", `data-action="pin"`, "置顶",
		"节点", "nodes-modal", "/api/nodes", "/api/providers",
		"/new", "/clear", "64k",
		`"btn-quick-insert"`, `"btn-tools"`, `"btn-tools-modal"`, `"tools-modal"`, `"btn-prefs-toggle"`, `"prefs-popover"`,
		"btn-deep-think", "深度思考",
		"json_format", "text_stats",
		"http://", "https://", "ws://", "wss://", "loopmind", "灵环",
	} {
		if strings.Contains(strings.ToLower(js), strings.ToLower(badJS)) {
			t.Fatalf("app.js must not contain %q", badJS)
		}
	}
	for _, badModeBadge := range []string{`"SANDBOX"`, `"RELAY"`, `"ONLINE"`, `"OPENAI"`, "modeBadges", "m.meta.mode"} {
		if strings.Contains(js, badModeBadge) {
			t.Fatalf("app.js must not contain mode badge token %q", badModeBadge)
		}
	}
	// Quick-popover click must call insertSlashCommand, not compactActiveSession directly
	qpIdx := strings.Index(js, "el.quickPopover.addEventListener")
	if qpIdx == -1 || !strings.Contains(js[qpIdx:qpIdx+180], "insertSlashCommand") || strings.Contains(js[qpIdx:qpIdx+180], "compactActiveSession") {
		t.Fatalf("quickPopover click handler must be insert-only via insertSlashCommand")
	}

	// console.html guards
	for _, reqCon := range []string{
		`data-theme="light"`,
		"/api/auth", "/api/keys", "/api/tools",
		"算力节点", "外部 OpenAI 模型", "API 密钥", "内置工具",
		"tinkmind_theme_v1", "apiKeySecretMap",
	} {
		if !strings.Contains(consoleHTML, reqCon) {
			t.Fatalf("console.html missing %q", reqCon)
		}
	}
	for _, badCon := range []string{"linear-gradient", "radial-gradient", "64k", "http://", "https://", "ws://", "wss://", "loopmind", "灵环"} {
		if strings.Contains(strings.ToLower(consoleHTML), strings.ToLower(badCon)) {
			t.Fatalf("console.html must not contain %q", badCon)
		}
	}
}

func TestConsoleSidebarTabsAndSingleActivePanel(t *testing.T) {
	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	r := newTestRouter(t, cfg)

	req := httptest.NewRequest(http.MethodGet, cfg.ConsolePath, nil)
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET %s status=%d", cfg.ConsolePath, rec.Code)
	}
	html := rec.Body.String()

	if !strings.Contains(html, `role="tablist"`) {
		t.Fatalf("console.html missing role=\"tablist\" sidebar navigation")
	}

	tabs := []string{"nodes", "providers", "keys", "prompt", "agent", "tools"}
	for _, tab := range tabs {
		wantTabAttrs := []string{
			`id="tab-` + tab + `"`,
			`role="tab"`,
			`aria-controls="panel-` + tab + `"`,
			`data-console-tab="` + tab + `"`,
		}
		for _, attr := range wantTabAttrs {
			if !strings.Contains(html, attr) {
				t.Fatalf("console.html missing tab marker %q", attr)
			}
		}

		wantPanelAttrs := []string{
			`id="panel-` + tab + `"`,
			`role="tabpanel"`,
			`aria-labelledby="tab-` + tab + `"`,
			`data-console-section="` + tab + `"`,
		}
		for _, attr := range wantPanelAttrs {
			if !strings.Contains(html, attr) {
				t.Fatalf("console.html missing panel marker %q", attr)
			}
		}
	}

	// Single active panel on initial render: "nodes" active/visible, others aria-selected="false" + .hidden
	if !strings.Contains(html, `id="tab-nodes" class="console-nav-btn active" role="tab" aria-selected="true"`) {
		t.Fatalf("console.html tab-nodes must be default active tab with aria-selected=\"true\"")
	}
	if !strings.Contains(html, `id="panel-nodes" class="panel" role="tabpanel"`) {
		t.Fatalf("console.html panel-nodes must be initially visible without .hidden")
	}
	for _, inactive := range []string{"providers", "keys", "prompt", "agent", "tools"} {
		if !strings.Contains(html, `id="tab-`+inactive+`" class="console-nav-btn" role="tab" aria-selected="false"`) {
			t.Fatalf("console.html tab-%s must be inactive with aria-selected=\"false\"", inactive)
		}
		if !strings.Contains(html, `id="panel-`+inactive+`" class="panel hidden" role="tabpanel"`) {
			t.Fatalf("console.html panel-%s must be initially hidden with class=\"panel hidden\"", inactive)
		}
	}

	// Verify K unit context input, API keys panel/DOM hygiene, tab persistence, and flat zero-gradient/zero-CDN/zero-64k guards
	for _, reqMarker := range []string{
		`id="prov-ctx-k"`,
		`<span class="input-unit-suffix">K</span>`,
		`ctxK * 1024`,
		`tinkmind_console_tab_v1`,
		`setActiveTab`,
		`sec.classList.toggle("hidden", !isMatch)`,
		`id="tab-keys"`,
		`id="keys-count-nav"`,
		`id="panel-keys"`,
		`id="keys-list"`,
		`id="key-form"`,
		`id="key-name"`,
		`id="key-status-msg"`,
		`id="btn-key-create"`,
		`id="tab-tools"`,
		`id="tools-count-nav"`,
		`id="panel-tools"`,
		`id="tools-list"`,
		`VALID_TABS = ["nodes", "providers", "keys", "prompt", "agent", "tools"]`,
		`apiKeySecretMap`,
		`loadKeys()`,
		`loadTools()`,
		`data-key-copy`,
		`data-key-del`,
		`data-prov-edit`,
		`id="provider-edit-modal"`,
		`id="provider-edit-form"`,
		`openProviderEditModal`,
	} {
		if !strings.Contains(html, reqMarker) {
			t.Fatalf("console.html missing required sidebar/K-unit/keys marker %q", reqMarker)
		}
	}
	for _, forbidden := range []string{"linear-gradient", "radial-gradient", "http://", "https://", "ws://", "wss://", "64k"} {
		if strings.Contains(strings.ToLower(html), forbidden) {
			t.Fatalf("console.html must not contain %q", forbidden)
		}
	}
}

func TestNormalizeConsolePathAndHiddenConsole404Probes(t *testing.T) {
	for _, bad := range []string{
		"", "   ", "/short", "/admin", "/admin/secret1234", "/manage/secret123",
		"/console/secret12", "/api/secret123456", "/v1/secret123456",
		"/ws/secret123456", "/assets/secret123", "/favicon/secret1", "/static/secret123",
		"/c-has?query=1234", "/c-has/../traversal", "no-leading-slash-12345",
	} {
		if got := config.NormalizeConsolePath(bad); got != "" {
			t.Fatalf("NormalizeConsolePath(%q) = %q, want empty", bad, got)
		}
	}
	if got := config.NormalizeConsolePath("  /c-testconsole999999999/  "); got != "/c-testconsole999999999" {
		t.Fatalf("NormalizeConsolePath valid path got %q", got)
	}

	probePaths := []string{
		"/admin",
		"/manage",
		"/console",
		"/api/nodes",
		"/api/providers",
		"/console.html",
		"/assets/console.html",
	}

	for _, consolePath := range []string{"", "/c-testconsole999999999"} {
		cfg := baseTestConfig()
		cfg.ConsolePath = consolePath
		cfg.AdminToken = "tok-probe"
		r := newTestRouter(t, cfg)

		for _, p := range probePaths {
			req := httptest.NewRequest(http.MethodGet, p, nil)
			rec := httptest.NewRecorder()
			r.ServeHTTP(rec, req)
			if rec.Code != http.StatusNotFound {
				t.Fatalf("ConsolePath=%q GET %s got %d, want 404", consolePath, p, rec.Code)
			}
		}
		if consolePath == "" {
			req := httptest.NewRequest(http.MethodGet, "/c-testconsole999999999", nil)
			rec := httptest.NewRecorder()
			r.ServeHTTP(rec, req)
			if rec.Code != http.StatusNotFound {
				t.Fatalf("disabled console GET /c-testconsole999999999 got %d, want 404", rec.Code)
			}
		}
	}
}

func TestHiddenConsoleAuthNodesAndProviders(t *testing.T) {
	var models404 bool
	var probeBody map[string]any
	mockExt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Path {
		case "/v1/models":
			if models404 {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"ext-model-1"}]}`))
		case "/v1/responses":
			_ = json.NewDecoder(req.Body).Decode(&probeBody)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"resp_1","object":"response","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockExt.Close()

	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	cfg.AdminToken = "console-secret-token-xyz"
	cfg.WorkerToken = "worker-tok-console"
	cfg.DataDir = t.TempDir()
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()

	// 1. GET <ConsolePath> -> 200 console.html
	pageResp, err := http.Get(srv.URL + cfg.ConsolePath)
	if err != nil {
		t.Fatal(err)
	}
	pageBytes, _ := io.ReadAll(pageResp.Body)
	pageResp.Body.Close()
	if pageResp.StatusCode != http.StatusOK || !strings.Contains(string(pageBytes), "TinkMind · 管理验证") {
		t.Fatalf("GET %s failed: %d", cfg.ConsolePath, pageResp.StatusCode)
	}

	// 2. Unauthenticated API calls -> 401
	for _, ep := range []struct{ method, path string }{
		{http.MethodGet, "/api/session"},
		{http.MethodGet, "/api/tools"},
		{http.MethodGet, "/api/nodes"},
		{http.MethodGet, "/api/providers"},
		{http.MethodPost, "/api/providers"},
	} {
		req, _ := http.NewRequest(ep.method, srv.URL+cfg.ConsolePath+ep.path, nil)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusUnauthorized {
			t.Fatalf("unauthenticated %s %s got %d, want 401", ep.method, ep.path, resp.StatusCode)
		}
	}

	// 3. Wrong token -> 403
	badAuth, err := http.Post(srv.URL+cfg.ConsolePath+"/api/auth", "application/json", strings.NewReader(`{"token":"wrong"}`))
	if err != nil {
		t.Fatal(err)
	}
	badAuth.Body.Close()
	if badAuth.StatusCode != http.StatusForbidden {
		t.Fatalf("wrong token /api/auth got %d, want 403", badAuth.StatusCode)
	}

	// 4. Valid token -> 200 + HttpOnly; SameSite=Strict cookie
	okAuth, err := http.Post(srv.URL+cfg.ConsolePath+"/api/auth", "application/json", strings.NewReader(`{"token":"`+cfg.AdminToken+`"}`))
	if err != nil {
		t.Fatal(err)
	}
	okAuth.Body.Close()
	if okAuth.StatusCode != http.StatusOK {
		t.Fatalf("valid /api/auth got %d, want 200", okAuth.StatusCode)
	}
	setCookie := okAuth.Header.Get("Set-Cookie")
	if !strings.Contains(setCookie, ConsoleCookieName+"=") || !strings.Contains(setCookie, "HttpOnly") || !strings.Contains(setCookie, "SameSite=Strict") {
		t.Fatalf("unexpected Set-Cookie header: %q", setCookie)
	}
	var authCookie *http.Cookie
	for _, ck := range okAuth.Cookies() {
		if ck.Name == ConsoleCookieName {
			authCookie = ck
		}
	}
	if authCookie == nil {
		t.Fatalf("missing %s cookie", ConsoleCookieName)
	}

	// 5. Authenticated requests via cookie (session, nodes, providers CRUD + test)
	doAuthed := func(method, subPath, body string) (*http.Response, []byte) {
		var rdr io.Reader
		if body != "" {
			rdr = strings.NewReader(body)
		}
		req, _ := http.NewRequest(method, srv.URL+cfg.ConsolePath+subPath, rdr)
		if body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		req.AddCookie(authCookie)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		return resp, raw
	}

	sessResp, _ := doAuthed(http.MethodGet, "/api/session", "")
	if sessResp.StatusCode != http.StatusOK {
		t.Fatalf("cookie /api/session got %d", sessResp.StatusCode)
	}

	toolsResp, toolsRaw := doAuthed(http.MethodGet, "/api/tools", "")
	if toolsResp.StatusCode != http.StatusOK || !strings.Contains(string(toolsRaw), `"web_search"`) || !strings.Contains(string(toolsRaw), `"python_eval"`) {
		t.Fatalf("console /api/tools got %d %s", toolsResp.StatusCode, string(toolsRaw))
	}
	var toolsObj struct {
		Tools []struct {
			Name    string `json:"name"`
			Enabled bool   `json:"enabled"`
		} `json:"tools"`
		MaxRounds int `json:"max_rounds"`
	}
	if err := json.Unmarshal(toolsRaw, &toolsObj); err != nil || toolsObj.MaxRounds <= 0 {
		t.Fatalf("console /api/tools invalid JSON or max_rounds: err=%v raw=%s", err, string(toolsRaw))
	}
	for _, tm := range toolsObj.Tools {
		if tm.Name == "python_eval" && tm.Enabled {
			t.Fatalf("expected python_eval disabled by default in console /api/tools, got %+v", tm)
		}
	}

	// Verify EnablePySandbox=true reflects enabled=true for python_eval on console /api/tools
	pyCfg := baseTestConfig()
	pyCfg.ConsolePath = cfg.ConsolePath
	pyCfg.AdminToken = cfg.AdminToken
	pyCfg.EnablePySandbox = true
	pyRouter := newTestRouter(t, pyCfg)
	pyReq := httptest.NewRequest(http.MethodGet, pyCfg.ConsolePath+"/api/tools", nil)
	pyReq.Header.Set("X-Admin-Token", pyCfg.AdminToken)
	pyRec := httptest.NewRecorder()
	pyRouter.ServeHTTP(pyRec, pyReq)
	if pyRec.Code != http.StatusOK {
		t.Fatalf("py-enabled console /api/tools got %d %s", pyRec.Code, pyRec.Body.String())
	}
	var pyToolsObj struct {
		Tools []struct {
			Name    string `json:"name"`
			Enabled bool   `json:"enabled"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(pyRec.Body.Bytes(), &pyToolsObj); err != nil {
		t.Fatalf("py-enabled /api/tools JSON err=%v", err)
	}
	pyEnabledSeen := false
	for _, tm := range pyToolsObj.Tools {
		if tm.Name == "python_eval" && tm.Enabled {
			pyEnabledSeen = true
		}
	}
	if !pyEnabledSeen {
		t.Fatalf("expected python_eval enabled=true when EnablePySandbox=true, got %+v", pyToolsObj.Tools)
	}

	// Connect worker & inspect via <ConsolePath>/api/nodes
	conn := dialTestRelayWorker(t, srv.URL, cfg.WorkerToken, relay.WorkerFrame{
		Type:   "register",
		NodeID: "console-node-1",
		Name:   "Console-Node",
		Models: []relay.WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
	})
	defer conn.Close()
	nodesResp, nodesRaw := doAuthed(http.MethodGet, "/api/nodes", "")
	if nodesResp.StatusCode != http.StatusOK || !strings.Contains(string(nodesRaw), `"online_count":1`) {
		t.Fatalf("console /api/nodes got %d %s", nodesResp.StatusCode, string(nodesRaw))
	}

	// Test provider endpoint against mockExt (/v1/models)
	testResp, testRaw := doAuthed(http.MethodPost, "/api/providers/test", `{"base_url":"`+mockExt.URL+`/v1","api_key":"sk-test99991234","model_id":"ext-model-1"}`)
	if testResp.StatusCode != http.StatusOK || !strings.Contains(string(testRaw), `"ok":true`) {
		t.Fatalf("/api/providers/test got %d %s", testResp.StatusCode, string(testRaw))
	}

	// Test provider endpoint fallback to POST /v1/responses when /v1/models returns 404
	models404 = true
	fbResp, fbRaw := doAuthed(http.MethodPost, "/api/providers/test", `{"base_url":"`+mockExt.URL+`/v1","api_key":"sk-test99991234","model_id":"ext-model-1"}`)
	if fbResp.StatusCode != http.StatusOK || !strings.Contains(string(fbRaw), `"ok":true`) || probeBody["max_output_tokens"] != float64(16) {
		t.Fatalf("/api/providers/test fallback got %d %s probeBody=%+v", fbResp.StatusCode, string(fbRaw), probeBody)
	}
	models404 = false

	// Create provider & verify raw api_key is masked and never returned
	addResp, addRaw := doAuthed(http.MethodPost, "/api/providers", `{"name":"ExtMock","base_url":"`+mockExt.URL+`/v1","api_key":"sk-supersecret9876","model_id":"ext-model-1","context_length":131072}`)
	if addResp.StatusCode != http.StatusOK || strings.Contains(string(addRaw), "sk-supersecret9876") || !strings.Contains(string(addRaw), `"api_key_masked":"sk-***9876"`) {
		t.Fatalf("/api/providers POST got %d %s", addResp.StatusCode, string(addRaw))
	}
	var addOut struct {
		Provider struct {
			ID string `json:"id"`
		} `json:"provider"`
	}
	_ = json.Unmarshal(addRaw, &addOut)

	listResp, listRaw := doAuthed(http.MethodGet, "/api/providers", "")
	if listResp.StatusCode != http.StatusOK || strings.Contains(string(listRaw), "sk-supersecret9876") || !strings.Contains(string(listRaw), `"api_key_masked":"sk-***9876"`) {
		t.Fatalf("/api/providers GET got %d %s", listResp.StatusCode, string(listRaw))
	}

	// Edit existing provider in-place without resending api_key -> preserves existing secret and updates name/models/context
	editResp, editRaw := doAuthed(http.MethodPost, "/api/providers", `{"id":"`+addOut.Provider.ID+`","name":"ExtMockEdited","base_url":"`+mockExt.URL+`/v1","model_id":"ext-model-2","models":["ext-model-2"],"context_length_k":200}`)
	if editResp.StatusCode != http.StatusOK || !strings.Contains(string(editRaw), `"name":"ExtMockEdited"`) || !strings.Contains(string(editRaw), `"api_key_masked":"sk-***9876"`) || !strings.Contains(string(editRaw), `"context_length":204800`) {
		t.Fatalf("/api/providers edit got %d %s", editResp.StatusCode, string(editRaw))
	}

	// Also verify X-Admin-Token header grants access
	hdrReq, _ := http.NewRequest(http.MethodGet, srv.URL+cfg.ConsolePath+"/api/session", nil)
	hdrReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	hdrResp, err := http.DefaultClient.Do(hdrReq)
	if err != nil {
		t.Fatal(err)
	}
	hdrResp.Body.Close()
	if hdrResp.StatusCode != http.StatusOK {
		t.Fatalf("X-Admin-Token /api/session got %d", hdrResp.StatusCode)
	}

	delResp, _ := doAuthed(http.MethodDelete, "/api/providers/"+addOut.Provider.ID, "")
	if delResp.StatusCode != http.StatusOK {
		t.Fatalf("DELETE /api/providers got %d", delResp.StatusCode)
	}

	// 6. Logout clears cookie
	logoutResp, _ := doAuthed(http.MethodPost, "/api/logout", "")
	if logoutResp.StatusCode != http.StatusOK || !strings.Contains(logoutResp.Header.Get("Set-Cookie"), "Max-Age=0") {
		t.Fatalf("/api/logout got %d Set-Cookie=%q", logoutResp.StatusCode, logoutResp.Header.Get("Set-Cookie"))
	}
}

func TestProviderTestDoesNotFollowRedirects(t *testing.T) {
	secretHits := 0
	redirSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.URL.Path == "/internal-secret" {
			secretHits++
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"leaked"}]}`))
			return
		}
		http.Redirect(w, req, "/internal-secret", http.StatusFound)
	}))
	defer redirSrv.Close()

	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	cfg.AdminToken = "admin-redir-tok"
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()

	req, _ := http.NewRequest(http.MethodPost, srv.URL+cfg.ConsolePath+"/api/providers/test", strings.NewReader(`{"base_url":"`+redirSrv.URL+`/v1","model_id":"m1"}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Admin-Token", cfg.AdminToken)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := io.ReadAll(resp.Body)
	resp.Body.Close()

	var out struct {
		OK bool `json:"ok"`
	}
	_ = json.Unmarshal(raw, &out)
	if resp.StatusCode != http.StatusOK || out.OK {
		t.Fatalf("expected ok=false when upstream returns 302 redirect, got status=%d body=%s", resp.StatusCode, string(raw))
	}
	if secretHits != 0 {
		t.Fatalf("provider test followed 302 redirect to /internal-secret (%d hits)", secretHits)
	}
}
