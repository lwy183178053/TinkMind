package server

import (
	"bytes"
	"encoding/json"
	"encoding/xml"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"

	"tinkmind_web/internal/config"
	"tinkmind_web/internal/proxy"
	"tinkmind_web/internal/relay"
	"tinkmind_web/internal/sandbox"
)

func newTestRouter(t *testing.T, cfg config.Config) http.Handler {
	t.Helper()
	if strings.TrimSpace(cfg.DataDir) == "" {
		cfg.DataDir = t.TempDir()
	}
	staticDir := filepath.Join("..", "..", "static")
	return NewRouter(cfg, os.DirFS(staticDir), sandbox.Options{
		EnablePySandbox: cfg.EnablePySandbox,
		HTTPClient:      sandbox.NewSafeHTTPClient(3 * time.Second),
	})
}

func baseTestConfig() config.Config {
	return config.Config{
		ListenAddr:           "127.0.0.1:0",
		ModelName:            "TinkMind-1.3B",
		OpenAIModel:          "TinkMind-1.3B",
		DefaultContextLength: config.DefaultContextLength,
		Models: []config.ModelSpec{
			{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: config.DefaultContextLength, Description: "128K"},
		},
		EnableModelAdmin: false,
		EnablePySandbox:  false,
		RateLimitRPS:     100,
		RateLimitBurst:   100,
		MaxBodyBytes:     1 << 20,
		SessionMaxCount:  500,
		SessionTTL:       24 * time.Hour,
		SessionMaxBytes:  64 * 1024,
	}
}

func TestEmbeddedStaticAssetsAndNoCDN(t *testing.T) {
	r := newTestRouter(t, baseTestConfig())

	// Index HTML
	req := httptest.NewRequest(http.MethodGet, "/", nil)
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET / status=%d", rec.Code)
	}
	htmlBody := rec.Body.String()
	if !strings.Contains(htmlBody, "TinkMind") || !strings.Contains(htmlBody, "/favicon.svg") || !strings.Contains(htmlBody, "/favicon.ico") {
		t.Fatalf("index.html missing TinkMind, /favicon.svg, or /favicon.ico")
	}
	if strings.Contains(htmlBody, "http://") || strings.Contains(htmlBody, "https://") {
		t.Fatalf("index.html must have zero external CDN URLs")
	}
	if !strings.Contains(htmlBody, `sandbox="allow-scripts"`) {
		t.Fatalf("index.html missing sandboxed preview iframe")
	}
	if strings.Contains(htmlBody, "allow-same-origin") {
		t.Fatalf("preview iframe must NOT grant allow-same-origin")
	}
	// Zero-clutter & workflow-only slash assertions
	for _, forbidden := range []string{"/calc", "/search", "/time", "/json", "/stats", "/new", "/clear", "隔离策略", "composer-footnote"} {
		if strings.Contains(htmlBody, forbidden) {
			t.Fatalf("index.html must not contain cluttered/removed item %q", forbidden)
		}
	}
	for _, required := range []string{"/compact", "128K"} {
		if !strings.Contains(htmlBody, required) {
			t.Fatalf("index.html missing workflow/128K item %q", required)
		}
	}

	// Favicon ICO
	icoReq := httptest.NewRequest(http.MethodGet, "/favicon.ico", nil)
	icoRec := httptest.NewRecorder()
	r.ServeHTTP(icoRec, icoReq)
	if icoRec.Code != http.StatusOK {
		t.Fatalf("GET /favicon.ico status=%d", icoRec.Code)
	}
	icoBytes := icoRec.Body.Bytes()
	if len(icoBytes) < 22 || icoBytes[0] != 0 || icoBytes[1] != 0 || icoBytes[2] != 1 || icoBytes[3] != 0 {
		t.Fatalf("GET /favicon.ico invalid ICO header")
	}

	// Favicon + Logo 01 SVGs
	svgRoutes := []string{
		"/favicon.svg",
		"/assets/tinkmind_logo_light.svg",
		"/assets/tinkmind_logo_dark.svg",
		"/assets/tinkmind_icon.svg",
		"/assets/tinkmind_favicon.svg",
	}
	for _, route := range svgRoutes {
		sreq := httptest.NewRequest(http.MethodGet, route, nil)
		srec := httptest.NewRecorder()
		r.ServeHTTP(srec, sreq)
		if srec.Code != http.StatusOK {
			t.Fatalf("GET %s status=%d", route, srec.Code)
		}
		body := srec.Body.String()
		if strings.Contains(body, "<script") || strings.Contains(body, "<foreignObject") {
			t.Fatalf("SVG %s contains unsafe tag", route)
		}
		if !strings.Contains(body, `fill-rule="evenodd"`) {
			t.Fatalf("SVG %s does not appear to be canonical Logo 01 Continuous Loop T", route)
		}
		if strings.Contains(body, "#2563EB") || strings.Contains(body, "#3B82F6") {
			t.Fatalf("SVG %s still contains Logo 02 blue spark color", route)
		}
		var v struct{}
		if err := xml.Unmarshal(srec.Body.Bytes(), &v); err != nil {
			t.Fatalf("SVG %s invalid XML: %v", route, err)
		}
	}
}

func TestHealthAndModelAdminGating(t *testing.T) {
	cfg := baseTestConfig()
	cfg.AdminToken = "secret-admin-token-123"
	r := newTestRouter(t, cfg)

	// Health in sandbox_demo mode
	hReq := httptest.NewRequest(http.MethodGet, "/api/health", nil)
	hRec := httptest.NewRecorder()
	r.ServeHTTP(hRec, hReq)
	if hRec.Code != http.StatusOK {
		t.Fatalf("GET /api/health status=%d", hRec.Code)
	}
	var h map[string]any
	if err := json.Unmarshal(hRec.Body.Bytes(), &h); err != nil {
		t.Fatal(err)
	}
	if h["brand"] != "TinkMind" || h["mode"] != "sandbox_demo" || h["model_admin_enabled"] != false {
		t.Fatalf("unexpected health payload: %v", h)
	}

	// Model admin endpoints MUST return 403 by default
	adminRoutes := []struct {
		method string
		path   string
	}{
		{http.MethodGet, "/api/model/status"},
		{http.MethodGet, "/api/checkpoints"},
		{http.MethodPost, "/api/model/load"},
		{http.MethodPost, "/api/model/unload"},
	}
	for _, ar := range adminRoutes {
		req := httptest.NewRequest(ar.method, ar.path, nil)
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("%s %s without token got %d, want 403", ar.method, ar.path, rec.Code)
		}

		// Wrong token -> 403
		reqBad := httptest.NewRequest(ar.method, ar.path, nil)
		reqBad.Header.Set("X-Admin-Token", "wrong-token")
		recBad := httptest.NewRecorder()
		r.ServeHTTP(recBad, reqBad)
		if recBad.Code != http.StatusForbidden {
			t.Fatalf("%s %s with wrong token got %d, want 403", ar.method, ar.path, recBad.Code)
		}
	}

	// With valid X-Admin-Token and mock backend, admin routes pass gate and proxy
	mockPy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Path {
		case "/api/checkpoints":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"checkpoints":[{"name":"step_100"}]}`))
			return
		case "/api/model/status":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"loaded":false,"checkpoint_path":null}`))
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer mockPy.Close()

	cfg.BackendURL = mockPy.URL
	rWithUp := newTestRouter(t, cfg)
	for _, p := range []string{"/api/checkpoints", "/api/model/status"} {
		reqAuth := httptest.NewRequest(http.MethodGet, p, nil)
		reqAuth.Header.Set("X-Admin-Token", "secret-admin-token-123")
		recAuth := httptest.NewRecorder()
		rWithUp.ServeHTTP(recAuth, reqAuth)
		if recAuth.Code != http.StatusOK {
			t.Fatalf("GET %s with valid X-Admin-Token got %d, want 200", p, recAuth.Code)
		}
	}
}

func TestSandboxToolsAndExecuteEndpoints(t *testing.T) {
	r := newTestRouter(t, baseTestConfig())

	tReq := httptest.NewRequest(http.MethodGet, "/api/sandbox/tools", nil)
	tRec := httptest.NewRecorder()
	r.ServeHTTP(tRec, tReq)
	if tRec.Code != http.StatusOK || !strings.Contains(tRec.Body.String(), "calculator") {
		t.Fatalf("unexpected /api/sandbox/tools response: %d %s", tRec.Code, tRec.Body.String())
	}

	execBody := `{"name":"calculator","arguments":{"expression":"(128*64)+sqrt(256)"}}`
	eReq := httptest.NewRequest(http.MethodPost, "/api/sandbox/execute", strings.NewReader(execBody))
	eReq.Header.Set("Content-Type", "application/json")
	eRec := httptest.NewRecorder()
	r.ServeHTTP(eRec, eReq)
	if eRec.Code != http.StatusOK {
		t.Fatalf("POST /api/sandbox/execute status=%d", eRec.Code)
	}
	var out map[string]any
	if err := json.Unmarshal(eRec.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if out["ok"] != true {
		t.Fatalf("expected ok=true, got %v", out)
	}
	resMap := out["result"].(map[string]any)
	if resMap["result"] != float64(8208) {
		t.Fatalf("expected 8208, got %v", resMap["result"])
	}

	// Regression: large finite calculator outputs (factorial(170), 2^1000, exp(700)) must return valid HTTP 200 JSON
	for _, bigExpr := range []string{"factorial(170)", "2^1000", "exp(700)"} {
		bPayload, _ := json.Marshal(map[string]any{
			"name":      "calculator",
			"arguments": map[string]any{"expression": bigExpr},
		})
		bReq := httptest.NewRequest(http.MethodPost, "/api/sandbox/execute", bytes.NewReader(bPayload))
		bReq.Header.Set("Content-Type", "application/json")
		bRec := httptest.NewRecorder()
		r.ServeHTTP(bRec, bReq)
		if bRec.Code != http.StatusOK {
			t.Fatalf("POST /api/sandbox/execute (%s) status=%d body=%q", bigExpr, bRec.Code, bRec.Body.String())
		}
		var bOut map[string]any
		if err := json.Unmarshal(bRec.Body.Bytes(), &bOut); err != nil {
			t.Fatalf("POST /api/sandbox/execute (%s) invalid JSON %q: %v", bigExpr, bRec.Body.String(), err)
		}
		if bOut["ok"] != true {
			t.Fatalf("POST /api/sandbox/execute (%s) expected ok=true, got %v", bigExpr, bOut)
		}
	}
}

func TestAgentChatStreamSandboxDemoMode(t *testing.T) {
	r := newTestRouter(t, baseTestConfig())

	body := `{"messages":[{"role":"user","content":"/calc (128*64)+sqrt(256)"}],"enable_thinking":true,"enable_tools":true}`
	req := httptest.NewRequest(http.MethodPost, "/api/agent/chat/stream", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}
	sse := rec.Body.String()
	for _, mustContain := range []string{
		`"type":"tool_call"`,
		`"type":"tool_result"`,
		`"type":"step_next"`,
		`"type":"delta"`,
		`"type":"done"`,
		`"mode":"sandbox_demo"`,
		`8208`,
		`data: [DONE]`,
	} {
		if !strings.Contains(sse, mustContain) {
			t.Fatalf("SSE output missing %q:\n%s", mustContain, sse)
		}
	}
	if strings.Contains(sse, "Sandbox Preview Mode") {
		t.Fatalf("unconnected tool output must not contain Sandbox Preview Mode banner:\n%s", sse)
	}
}

func TestAgentChatStreamMyLLMProxyMode(t *testing.T) {
	mockPy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Path {
		case "/api/health":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok","model_name":"TinkMind-1.3B","cuda_available":true,"model_loaded":true}`))
		case "/api/infer/chat/stream":
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"type\":\"delta\",\"delta\":\"你好\",\"round\":0,\"exit_step\":1}\n\n")
			_, _ = io.WriteString(w, "data: {\"type\":\"done\",\"text\":\"你好\",\"raw_text\":\"你好\"}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockPy.Close()

	cfg := baseTestConfig()
	cfg.BackendURL = mockPy.URL
	r := newTestRouter(t, cfg)

	// Verify /api/health reports myllm
	hRec := httptest.NewRecorder()
	r.ServeHTTP(hRec, httptest.NewRequest(http.MethodGet, "/api/health", nil))
	if !strings.Contains(hRec.Body.String(), `"mode":"myllm"`) {
		t.Fatalf("expected mode=myllm, got %s", hRec.Body.String())
	}

	req := httptest.NewRequest(http.MethodPost, "/api/agent/chat/stream", strings.NewReader(`{"messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)
	sse := rec.Body.String()
	if !strings.Contains(sse, `"delta":"你好"`) || !strings.Contains(sse, `"mode":"myllm"`) || !strings.Contains(sse, `data: [DONE]`) {
		t.Fatalf("unexpected myllm SSE stream:\n%s", sse)
	}
}

func TestAgentChatStreamOpenAIToolLoopMode(t *testing.T) {
	callCount := 0
	var seenModels []string
	mockOAI := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		var payload map[string]any
		_ = json.NewDecoder(req.Body).Decode(&payload)
		if m, ok := payload["model"].(string); ok {
			seenModels = append(seenModels, m)
		}
		callCount++
		w.Header().Set("Content-Type", "text/event-stream")
		if callCount == 1 {
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"calculator\",\"arguments\":\"{\\\"expression\\\":\\\"6*7\\\"}\"}}]}}]}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			return
		}
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"答案是 42。\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer mockOAI.Close()

	cfg := baseTestConfig()
	cfg.OpenAIBaseURL = mockOAI.URL
	cfg.OpenAIAPIKey = "test-key"
	r := newTestRouter(t, cfg)

	req := httptest.NewRequest(http.MethodPost, "/api/agent/chat/stream", strings.NewReader(`{"model":"custom-model-128k","messages":[{"role":"user","content":"6*7=?"}],"enable_tools":true}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)

	if len(seenModels) == 0 || seenModels[0] != "custom-model-128k" {
		t.Fatalf("expected selected model custom-model-128k forwarded to OpenAI upstream, got %v", seenModels)
	}

	sse := rec.Body.String()
	for _, must := range []string{
		`"type":"tool_call"`,
		`"name":"calculator"`,
		`"type":"tool_result"`,
		`"result":{"expression":"6*7","result":42}`,
		`"type":"step_next"`,
		`"round":1`,
		`"delta":"答案是 42。"`,
		`"mode":"openai"`,
		`data: [DONE]`,
	} {
		if !strings.Contains(sse, must) {
			t.Fatalf("openai SSE missing %q:\n%s", must, sse)
		}
	}
}

func TestModelsRegistryAndContextCompact(t *testing.T) {
	// Verify TINKMIND_MODELS_JSON override via config.Load()
	t.Setenv("TINKMIND_MODELS_JSON", `[{"id":"TinkMind-1.3B","name":"TinkMind-1.3B","context_length":131072},{"id":"TinkMind-Lite","name":"TinkMind-Lite","context_length":65536}]`)
	loadedCfg := config.Load()
	if len(loadedCfg.Models) != 2 || loadedCfg.Models[0].ContextLength != 131072 || loadedCfg.Models[1].ContextLength != 65536 {
		t.Fatalf("unexpected TINKMIND_MODELS_JSON config: %+v", loadedCfg.Models)
	}
	r := newTestRouter(t, loadedCfg)

	hRec := httptest.NewRecorder()
	r.ServeHTTP(hRec, httptest.NewRequest(http.MethodGet, "/api/health", nil))
	if hRec.Code != http.StatusOK {
		t.Fatalf("GET /api/health status=%d", hRec.Code)
	}
	var h map[string]any
	if err := json.Unmarshal(hRec.Body.Bytes(), &h); err != nil {
		t.Fatal(err)
	}
	if h["default_context_length"] != float64(131072) {
		t.Fatalf("expected default_context_length=131072, got %v", h["default_context_length"])
	}
	modelsSlice, _ := h["models"].([]any)
	if len(modelsSlice) != 2 {
		t.Fatalf("expected 2 models in /api/health, got %v", h["models"])
	}

	// Deterministic extractive compaction fallback
	pad := strings.Repeat("详细架构参数和循环推演步骤说明内容。", 12)
	longHistory := `{"model":"TinkMind-1.3B","target_ratio":0.25,"messages":[` +
		`{"role":"user","content":"第一轮问题：请详细介绍 TinkMind-1.3B 的 MGAH 循环架构、路由门控和参数规模。` + pad + `"},` +
		`{"role":"assistant","content":"第一轮回答：TinkMind-1.3B 拥有 1,302,395,957 参数，采用 MoE + 多粒自适应早停循环思考。` + pad + `"},` +
		`{"role":"user","content":"第二轮问题：支持多长的上下文窗口与 YaRN 扩展能力？` + pad + `"},` +
		`{"role":"assistant","content":"第二轮回答：原生 64K 上下文，通过 YaRN 外推支持 128K（131,072 tokens）。` + pad + `"},` +
		`{"role":"user","content":"第三轮问题：现在开始写代码。"},` +
		`{"role":"assistant","content":"好的，请描述具体需求。"}` +
		`]}`
	cReq := httptest.NewRequest(http.MethodPost, "/api/context/compact", strings.NewReader(longHistory))
	cReq.Header.Set("Content-Type", "application/json")
	cRec := httptest.NewRecorder()
	r.ServeHTTP(cRec, cReq)
	if cRec.Code != http.StatusOK {
		t.Fatalf("POST /api/context/compact status=%d body=%s", cRec.Code, cRec.Body.String())
	}
	var cOut struct {
		Summary           string        `json:"summary"`
		CompactedMessages []interface{} `json:"compacted_messages"`
		OriginalTokens    int           `json:"original_tokens"`
		CompactedTokens   int           `json:"compacted_tokens"`
		Mode              string        `json:"mode"`
	}
	if err := json.Unmarshal(cRec.Body.Bytes(), &cOut); err != nil {
		t.Fatal(err)
	}
	if cOut.Mode != "extractive" || cOut.Summary == "" || len(cOut.CompactedMessages) != 3 || cOut.CompactedTokens >= cOut.OriginalTokens {
		t.Fatalf("unexpected extractive compact result: %+v", cOut)
	}

	// Upstream LLM compaction (mock myllm backend)
	mockPy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch req.URL.Path {
		case "/api/health":
			_, _ = w.Write([]byte(`{"status":"ok","model_name":"TinkMind-1.3B","model_loaded":true}`))
		case "/api/infer/chat":
			_, _ = w.Write([]byte(`{"text":"摘要：讨论了 TinkMind-1.3B 架构及 128K 上下文。"}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockPy.Close()

	llmCfg := baseTestConfig()
	llmCfg.BackendURL = mockPy.URL
	rLLM := newTestRouter(t, llmCfg)
	lReq := httptest.NewRequest(http.MethodPost, "/api/context/compact", strings.NewReader(longHistory))
	lReq.Header.Set("Content-Type", "application/json")
	lRec := httptest.NewRecorder()
	rLLM.ServeHTTP(lRec, lReq)
	if lRec.Code != http.StatusOK {
		t.Fatalf("LLM compact status=%d", lRec.Code)
	}
	if !strings.Contains(lRec.Body.String(), `"mode":"myllm"`) || !strings.Contains(lRec.Body.String(), `讨论了 TinkMind-1.3B 架构`) {
		t.Fatalf("expected myllm summary mode, got %s", lRec.Body.String())
	}
}

func TestSessionsHTTPAndSecurityLimits(t *testing.T) {
	cfg := baseTestConfig()
	cfg.RateLimitRPS = 0.001
	cfg.RateLimitBurst = 3
	r := newTestRouter(t, cfg)

	// 1. Create session
	sReq := httptest.NewRequest(http.MethodPost, "/api/sessions", strings.NewReader(`{"id":"sess_1","title":"Test","messages":[{"role":"user","content":"hi"}]}`))
	sReq.Header.Set("Content-Type", "application/json")
	sReq.Header.Set("X-TinkMind-Session", "anon-client-1")
	sRec := httptest.NewRecorder()
	r.ServeHTTP(sRec, sReq)
	if sRec.Code != http.StatusOK {
		t.Fatalf("POST /api/sessions got %d", sRec.Code)
	}

	// 2. Get session
	gReq := httptest.NewRequest(http.MethodGet, "/api/sessions/sess_1", nil)
	gReq.Header.Set("X-TinkMind-Session", "anon-client-1")
	gRec := httptest.NewRecorder()
	r.ServeHTTP(gRec, gReq)
	if gRec.Code != http.StatusOK || !strings.Contains(gRec.Body.String(), `"title":"Test"`) {
		t.Fatalf("GET /api/sessions/sess_1 got %d %s", gRec.Code, gRec.Body.String())
	}

	// 3. Oversized 1 MiB body limit
	hugeBody := bytes.Repeat([]byte("a"), (1<<20)+100)
	bigReq := httptest.NewRequest(http.MethodPost, "/api/sandbox/execute", bytes.NewReader(hugeBody))
	bigReq.Header.Set("Content-Type", "application/json")
	bigRec := httptest.NewRecorder()
	r.ServeHTTP(bigRec, bigReq)
	if bigRec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected 413 for >1 MiB body, got %d", bigRec.Code)
	}

	// 4. Next request hits rate limiter (burst=3 consumed)
	rlReq := httptest.NewRequest(http.MethodGet, "/api/health", nil)
	rlRec := httptest.NewRecorder()
	r.ServeHTTP(rlRec, rlReq)
	if rlRec.Code != http.StatusTooManyRequests {
		t.Fatalf("expected 429 rate limit, got %d", rlRec.Code)
	}
}

func dialTestRelayWorker(t *testing.T, srvURL, token string, regFrame relay.WorkerFrame) *websocket.Conn {
	t.Helper()
	wsURL := "ws" + strings.TrimPrefix(srvURL, "http") + "/ws/worker"
	conn, resp, err := websocket.DefaultDialer.Dial(wsURL, http.Header{"X-Worker-Token": {token}})
	if err != nil {
		t.Fatalf("dial /ws/worker failed: %v (resp=%v)", err, resp)
	}
	if err := conn.WriteJSON(regFrame); err != nil {
		_ = conn.Close()
		t.Fatalf("send register failed: %v", err)
	}
	_ = conn.SetReadDeadline(time.Now().Add(3 * time.Second))
	var ack relay.HubFrame
	if err := conn.ReadJSON(&ack); err != nil {
		_ = conn.Close()
		t.Fatalf("read registered ack failed: %v", err)
	}
	if ack.Type != "registered" {
		_ = conn.Close()
		t.Fatalf("expected registered ack, got %+v", ack)
	}
	_ = conn.SetReadDeadline(time.Time{})
	return conn
}

func TestRelayNodesAndHealth(t *testing.T) {
	cfg := baseTestConfig()
	cfg.WorkerToken = "relay-test-tok"
	cfg.AdminToken = "admin-tok-nodes"
	cfg.ConsolePath = "/c-testconsole999999999"
	cfg.WorkerHeartbeatTimeout = 30 * time.Second
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()

	// Public /api/nodes must always return 404
	pubResp, err := http.Get(srv.URL + "/api/nodes")
	if err != nil {
		t.Fatal(err)
	}
	pubResp.Body.Close()
	if pubResp.StatusCode != http.StatusNotFound {
		t.Fatalf("public /api/nodes must return 404, got %d", pubResp.StatusCode)
	}

	getConsoleNodes := func() (int, []relay.NodeStatus) {
		req, _ := http.NewRequest(http.MethodGet, srv.URL+cfg.ConsolePath+"/api/nodes", nil)
		req.Header.Set("X-Admin-Token", cfg.AdminToken)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("console /api/nodes status=%d", resp.StatusCode)
		}
		var out struct {
			Nodes       []relay.NodeStatus `json:"nodes"`
			OnlineCount int                `json:"online_count"`
		}
		_ = json.NewDecoder(resp.Body).Decode(&out)
		return out.OnlineCount, out.Nodes
	}

	// 1. Offline: console /api/nodes empty
	cnt0, nodes0 := getConsoleNodes()
	if cnt0 != 0 || len(nodes0) != 0 {
		t.Fatalf("expected 0 online nodes initially, got %d %+v", cnt0, nodes0)
	}

	// 2. Worker connected with models: [] -> online_nodes=1, mode MUST NOT falsely be "relay"
	conn := dialTestRelayWorker(t, srv.URL, cfg.WorkerToken, relay.WorkerFrame{
		Type:        "register",
		NodeID:      "rtx5070-1",
		Name:        "Home-RTX5070",
		Models:      []relay.WorkerModel{},
		GPUName:     "NVIDIA GeForce RTX 5070",
		VRAMUsedMB:  512,
		VRAMTotalMB: 12288,
	})
	defer conn.Close()

	hResp, err := http.Get(srv.URL + "/api/health")
	if err != nil {
		t.Fatal(err)
	}
	var h1 map[string]any
	_ = json.NewDecoder(hResp.Body).Decode(&h1)
	hResp.Body.Close()
	if h1["online_nodes"] != float64(1) || h1["mode"] == "relay" {
		t.Fatalf("worker with models:[] should report online_nodes=1 and non-relay mode, got %+v", h1)
	}

	// 3. Worker loads model via heartbeat -> mode="relay", online_nodes=1, merged models
	if err := conn.WriteJSON(relay.WorkerFrame{
		Type:        "heartbeat",
		NodeID:      "rtx5070-1",
		Models:      []relay.WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
		GPUName:     "NVIDIA GeForce RTX 5070",
		VRAMUsedMB:  2560,
		VRAMTotalMB: 12288,
	}); err != nil {
		t.Fatal(err)
	}
	time.Sleep(25 * time.Millisecond)

	hResp2, err := http.Get(srv.URL + "/api/health")
	if err != nil {
		t.Fatal(err)
	}
	var h2 map[string]any
	_ = json.NewDecoder(hResp2.Body).Decode(&h2)
	hResp2.Body.Close()
	if h2["mode"] != "relay" || h2["online_nodes"] != float64(1) || h2["backend_online"] != true || h2["model_loaded"] != true || h2["cuda_available"] != true {
		t.Fatalf("expected relay health state, got %+v", h2)
	}

	cnt1, nodes1 := getConsoleNodes()
	if cnt1 != 1 || len(nodes1) != 1 || nodes1[0].GPUName != "NVIDIA GeForce RTX 5070" {
		t.Fatalf("unexpected console /api/nodes payload: %d %+v", cnt1, nodes1)
	}
}

func TestRelayOpenAIGateway(t *testing.T) {
	cfg := baseTestConfig()
	cfg.WorkerToken = "relay-oai-tok"
	cfg.WorkerHeartbeatTimeout = 30 * time.Second
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()

	// 1. Offline /v1/models fallback & /v1/chat/completions -> 503
	mOff, err := http.Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	var offModels map[string]any
	_ = json.NewDecoder(mOff.Body).Decode(&offModels)
	mOff.Body.Close()
	if mOff.StatusCode != http.StatusOK || offModels["object"] != "list" {
		t.Fatalf("unexpected offline /v1/models: %d %+v", mOff.StatusCode, offModels)
	}

	c503, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	body503, _ := io.ReadAll(c503.Body)
	c503.Body.Close()
	if c503.StatusCode != http.StatusServiceUnavailable || !strings.Contains(string(body503), "no_worker_available") {
		t.Fatalf("expected 503 no_worker_available, got %d %s", c503.StatusCode, string(body503))
	}

	// 2. Connect worker serving TinkMind-1.3B
	conn := dialTestRelayWorker(t, srv.URL, cfg.WorkerToken, relay.WorkerFrame{
		Type:   "register",
		NodeID: "oai-node",
		Name:   "OAI-Node",
		Models: []relay.WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
	})
	defer conn.Close()

	// Worker responder loop handling: (1) non-stream tool_calls, (2) stream SSE, (3) mid-stream chat_err
	doneWorker := make(chan struct{})
	go func() {
		defer close(doneWorker)
		for i := 0; i < 3; i++ {
			var req relay.HubFrame
			if err := conn.ReadJSON(&req); err != nil {
				return
			}
			if req.Type != "chat_req" {
				i--
				continue
			}
			tc := relay.ToolCall{
				Index: 0,
				ID:    "call_oai_1",
				Type:  "function",
				Function: relay.ToolCallFunction{
					Name:      "calculator",
					Arguments: `{"expression":"2+2"}`,
				},
			}
			switch i {
			case 0:
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "chat_chunk",
					RequestID: req.RequestID,
					ToolCalls: []relay.ToolCall{tc},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:         "chat_done",
					RequestID:    req.RequestID,
					ToolCalls:    []relay.ToolCall{tc},
					FinishReason: "tool_calls",
					Usage:        &relay.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
					TinkMind:     &relay.TinkMindMetrics{AvgExitSteps: 1.5},
				})
			case 1:
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:             "chat_chunk",
					RequestID:        req.RequestID,
					ReasoningContent: "thinking",
					ExitStep:         2,
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "chat_chunk",
					RequestID: req.RequestID,
					Delta:     "hello",
					ToolCalls: []relay.ToolCall{tc},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:         "chat_done",
					RequestID:    req.RequestID,
					Text:         "hello",
					ToolCalls:    []relay.ToolCall{tc},
					FinishReason: "tool_calls",
					Usage:        &relay.Usage{PromptTokens: 12, CompletionTokens: 6, TotalTokens: 18},
					TinkMind:     &relay.TinkMindMetrics{AvgExitSteps: 2.0},
				})
			case 2:
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "chat_chunk",
					RequestID: req.RequestID,
					Delta:     "partial",
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "chat_err",
					RequestID: req.RequestID,
					Error:     "oom on gpu",
					Code:      "inference_error",
					Status:    500,
				})
			}
		}
	}()

	// Live /v1/models
	mLive, err := http.Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	mLiveBytes, _ := io.ReadAll(mLive.Body)
	mLive.Body.Close()
	if mLive.StatusCode != http.StatusOK || !strings.Contains(string(mLiveBytes), `"workers":1`) || !strings.Contains(string(mLiveBytes), `"context_length":131072`) {
		t.Fatalf("unexpected live /v1/models: %s", string(mLiveBytes))
	}

	// Non-streaming JSON + deduplicated tool_calls
	syncResp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","messages":[{"role":"user","content":"2+2"}],"stream":false}`))
	if err != nil {
		t.Fatal(err)
	}
	var syncBody struct {
		Object  string `json:"object"`
		Choices []struct {
			Message struct {
				ToolCalls []relay.ToolCall `json:"tool_calls"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		TinkMind *relay.TinkMindMetrics `json:"tinkmind"`
	}
	_ = json.NewDecoder(syncResp.Body).Decode(&syncBody)
	syncResp.Body.Close()
	if syncResp.StatusCode != http.StatusOK || syncBody.Object != "chat.completion" || len(syncBody.Choices) != 1 || len(syncBody.Choices[0].Message.ToolCalls) != 1 || syncBody.TinkMind == nil {
		t.Fatalf("unexpected non-stream /v1/chat/completions: status=%d body=%+v", syncResp.StatusCode, syncBody)
	}

	// Streaming SSE + include_usage + no duplicate tool_calls
	sseResp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}`))
	if err != nil {
		t.Fatal(err)
	}
	sseBytes, _ := io.ReadAll(sseResp.Body)
	sseResp.Body.Close()
	sseText := string(sseBytes)
	if strings.Count(sseText, `"call_oai_1"`) != 1 {
		t.Fatalf("expected tool_call emitted once (not duplicated on chat_done), got:\n%s", sseText)
	}
	for _, must := range []string{`"reasoning_content":"thinking"`, `"content":"hello"`, `"usage":{"prompt_tokens":12`, `"avg_exit_steps":2`, `data: [DONE]`} {
		if !strings.Contains(sseText, must) {
			t.Fatalf("SSE missing %q:\n%s", must, sseText)
		}
	}

	// Streaming SSE mid-stream chat_err
	errResp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","messages":[{"role":"user","content":"fail"}],"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	errBytes, _ := io.ReadAll(errResp.Body)
	errResp.Body.Close()
	errText := string(errBytes)
	if !strings.Contains(errText, `"message":"oom on gpu"`) || !strings.Contains(errText, `data: [DONE]`) {
		t.Fatalf("expected SSE error chunk + [DONE], got:\n%s", errText)
	}

	<-doneWorker
}

func TestRelayAgentChatStreamAndCompact(t *testing.T) {
	cfg := baseTestConfig()
	cfg.WorkerToken = "relay-agent-tok"
	cfg.WorkerHeartbeatTimeout = 30 * time.Second
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()

	conn := dialTestRelayWorker(t, srv.URL, cfg.WorkerToken, relay.WorkerFrame{
		Type:   "register",
		NodeID: "agent-node",
		Name:   "Agent-Node",
		Models: []relay.WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
	})
	defer conn.Close()

	var capturedReqs []relay.HubFrame
	workerDone := make(chan struct{})
	go func() {
		defer close(workerDone)
		for i := 0; i < 3; i++ {
			var req relay.HubFrame
			if err := conn.ReadJSON(&req); err != nil {
				return
			}
			if req.Type != "chat_req" {
				i--
				continue
			}
			capturedReqs = append(capturedReqs, req)
			switch i {
			case 0:
				// Round 0: emit reasoning + calculator tool_call in BOTH chat_chunk and chat_done
				tc := relay.ToolCall{
					Index: 0,
					ID:    "tc_calc_1",
					Type:  "function",
					Function: relay.ToolCallFunction{
						Name:      "calculator",
						Arguments: `{"expression":"6*7"}`,
					},
				}
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:             "chat_chunk",
					RequestID:        req.RequestID,
					ReasoningContent: "先算 6*7",
					ToolCalls:        []relay.ToolCall{tc},
					ExitStep:         2,
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:         "chat_done",
					RequestID:    req.RequestID,
					ToolCalls:    []relay.ToolCall{tc},
					FinishReason: "tool_calls",
					TinkMind:     &relay.TinkMindMetrics{AvgExitSteps: 2.0},
				})
			case 1:
				// Round 1: final answer after tool_result
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "chat_chunk",
					RequestID: req.RequestID,
					Delta:     "结果是 42。",
					ExitStep:  1,
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "chat_done",
					RequestID: req.RequestID,
					Text:      "结果是 42。",
					TinkMind:  &relay.TinkMindMetrics{AvgExitSteps: 1.5},
				})
			case 2:
				// /compact summarization via relay
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "chat_done",
					RequestID: req.RequestID,
					Text:      "摘要：用户询问了 TinkMind 架构与 128K 上下文。",
				})
			}
		}
	}()

	// 1. Multi-round agent stream in relay mode
	agentReq := `{
		"model":"TinkMind-1.3B",
		"messages":[{"role":"user","content":"计算 6*7"}],
		"enable_thinking":true,
		"enable_tools":true,
		"reasoning_effort":"high"
	}`
	aResp, err := http.Post(srv.URL+"/api/agent/chat/stream", "application/json", strings.NewReader(agentReq))
	if err != nil {
		t.Fatal(err)
	}
	aBytes, _ := io.ReadAll(aResp.Body)
	aResp.Body.Close()
	aSSE := string(aBytes)
	for _, must := range []string{
		`"delta":"\u003cthink\u003e\n"`,
		`"delta":"先算 6*7"`,
		`"type":"tool_call"`,
		`"name":"calculator"`,
		`"type":"tool_result"`,
		`"result":{"expression":"6*7","result":42}`,
		`"type":"step_next"`,
		`"delta":"结果是 42。"`,
		`"mode":"relay"`,
		`data: [DONE]`,
	} {
		if !strings.Contains(aSSE, must) {
			t.Fatalf("relay agent SSE missing %q:\n%s", must, aSSE)
		}
	}
	if strings.Count(aSSE, `"type":"tool_call"`) != 1 {
		t.Fatalf("expected exactly 1 tool_call SSE event (no duplicate), got:\n%s", aSSE)
	}

	// 2. /compact with short history (<=2 turns): does NOT hit relay, strips /compact
	shortCompact := `{"model":"TinkMind-1.3B","messages":[{"role":"user","content":"你好"},{"role":"assistant","content":"你好！"},{"role":"user","content":"/compact"}]}`
	scResp, err := http.Post(srv.URL+"/api/agent/chat/stream", "application/json", strings.NewReader(shortCompact))
	if err != nil {
		t.Fatal(err)
	}
	scBytes, _ := io.ReadAll(scResp.Body)
	scResp.Body.Close()
	scSSE := string(scBytes)
	if !strings.Contains(scSSE, "对话轮次不足，无需压缩。") || strings.Contains(scSSE, `"/compact"`) {
		t.Fatalf("unexpected short /compact SSE:\n%s", scSSE)
	}

	// 3. /compact with long history (>2 turns): summarizes via relay and strips trailing /compact
	longCompact := `{"model":"TinkMind-1.3B","messages":[{"role":"user","content":"Q1 架构"},{"role":"assistant","content":"A1 MGAH"},{"role":"user","content":"Q2 上下文"},{"role":"assistant","content":"A2 128K"},{"role":"user","content":"Q3 下一步"},{"role":"assistant","content":"A3 测试"},{"role":"user","content":"/compact"}]}`
	lcResp, err := http.Post(srv.URL+"/api/agent/chat/stream", "application/json", strings.NewReader(longCompact))
	if err != nil {
		t.Fatal(err)
	}
	lcBytes, _ := io.ReadAll(lcResp.Body)
	lcResp.Body.Close()
	lcSSE := string(lcBytes)
	if !strings.Contains(lcSSE, `[上下文摘要]\n摘要：用户询问了 TinkMind 架构与 128K 上下文。`) || !strings.Contains(lcSSE, `"mode":"relay"`) || strings.Contains(lcSSE, `"/compact"`) {
		t.Fatalf("unexpected long /compact SSE:\n%s", lcSSE)
	}

	<-workerDone
	if len(capturedReqs) != 3 {
		t.Fatalf("expected 3 worker chat_reqs, got %d", len(capturedReqs))
	}
	r0 := capturedReqs[0]
	if r0.ReasoningEffort != "high" || r0.EarlyExitThreshold == nil || *r0.EarlyExitThreshold != 0.92 || r0.EnableThinking == nil || !*r0.EnableThinking || len(r0.Stop) != 1 || r0.Stop[0] != "<tool_response>" || len(r0.Tools) == 0 {
		t.Fatalf("expected TinkMind fields (including EarlyExitThreshold=0.92) & tools forwarded on round 0, got %+v", r0)
	}
	// Verify round 1 assistant message has exactly 1 tool_call (not duplicated)
	r1Msgs := capturedReqs[1].Messages
	var assistantToolCallCount int
	for _, m := range r1Msgs {
		if m["role"] == "assistant" {
			if tcs, ok := m["tool_calls"].([]any); ok {
				assistantToolCallCount = len(tcs)
			}
		}
	}
	if assistantToolCallCount != 1 {
		t.Fatalf("expected 1 assistant tool_call in round 1 history, got %d (%+v)", assistantToolCallCount, r1Msgs)
	}
}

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
	for _, reqHTML := range []string{"外观", "工具", "/compact", "TinkMind-1.3B · Medium", "Low", "Medium", "High", "luminous-slider", "rename-modal", "重命名对话"} {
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
		"btn-quick-insert", `id="btn-tools"`, "btn-deep-think", "深度思考",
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

	// styles.css guards (flat page/sidebar/topbar/composer + strictly scoped optical signature widgets)
	for _, reqCSS := range []string{
		".luminous-slider",
		".vial-glass",
		".vial-liquid",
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
	strippedCSS := stripScopedWidget(css, "/* === SIGNATURE WIDGET 1: LUMINOUS EFFORT SLIDER === */", "/* === END SIGNATURE WIDGET 1 === */")
	strippedCSS = stripScopedWidget(strippedCSS, "/* === SIGNATURE WIDGET 2: 3D GLASS CONTEXT VIAL === */", "/* === END SIGNATURE WIDGET 2 === */")
	for _, badGrad := range []string{"linear-gradient", "radial-gradient"} {
		if strings.Contains(strings.ToLower(strippedCSS), badGrad) {
			t.Fatalf("styles.css outside the two scoped signature widgets must not contain %q", badGrad)
		}
	}
	for _, badCSS := range []string{".optical-aura", ".mode-capsule", "btn-deep-think", "深度思考", "64k", "http://", "https://", "loopmind", "灵环"} {
		if strings.Contains(strings.ToLower(css), strings.ToLower(badCSS)) {
			t.Fatalf("styles.css must not contain %q", badCSS)
		}
	}

	// app.js guards
	for _, reqJS := range []string{"EFFORT_STOPS", "insertSlashCommand", "/compact", `"Low"`, `"Medium"`, `"High"`} {
		if !strings.Contains(js, reqJS) {
			t.Fatalf("app.js missing %q", reqJS)
		}
	}
	for _, badJS := range []string{
		"快速", "均衡", "深度", "自动", "0.55", "0.78", "0.92", "early_exit_threshold",
		"window.prompt", `data-action="pin"`, "置顶",
		"节点", "nodes-modal", "/api/nodes", "/api/providers",
		"/new", "/clear", "64k",
		`"btn-quick-insert"`, `"btn-tools"`, "btn-deep-think", "深度思考",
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
	for _, reqCon := range []string{"/api/auth", "算力节点", "外部 OpenAI 模型", "tinkmind_theme_v1"} {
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
	mockExt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"ext-model-1"}]}`))
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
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

	// Test provider endpoint against mockExt
	testResp, testRaw := doAuthed(http.MethodPost, "/api/providers/test", `{"base_url":"`+mockExt.URL+`/v1","api_key":"sk-test99991234","model_id":"ext-model-1"}`)
	if testResp.StatusCode != http.StatusOK || !strings.Contains(string(testRaw), `"ok":true`) {
		t.Fatalf("/api/providers/test got %d %s", testResp.StatusCode, string(testRaw))
	}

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

func TestUnifiedRouterProvidersHealthOpenAIAndAgent(t *testing.T) {
	var seenAuth string
	callRound := 0
	mockExt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		seenAuth = req.Header.Get("Authorization")
		var payload map[string]any
		_ = json.NewDecoder(req.Body).Decode(&payload)
		isStream, _ := payload["stream"].(bool)
		if !isStream {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"chatcmpl-ext","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ext-sync-ok"},"finish_reason":"stop"}]}`))
			return
		}
		callRound++
		w.Header().Set("Content-Type", "text/event-stream")
		if callRound == 1 {
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_ext_1\",\"type\":\"function\",\"function\":{\"name\":\"calculator\",\"arguments\":\"{\\\"expression\\\":\\\"6*7\\\"}\"}}]}}]}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			return
		}
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"计算结果为 42。\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer mockExt.Close()

	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	cfg.AdminToken = "admin-router-tok"
	cfg.WorkerToken = "worker-router-tok"
	cfg.DataDir = t.TempDir()
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()

	// 1. Unconnected (no worker, no provider): direct /calc works without Sandbox Preview Mode banner; non-tool emits 1-line notice
	calcResp, err := http.Post(srv.URL+"/api/agent/chat/stream", "application/json", strings.NewReader(`{"messages":[{"role":"user","content":"/calc 6*7"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	calcBytes, _ := io.ReadAll(calcResp.Body)
	calcResp.Body.Close()
	if !strings.Contains(string(calcBytes), "42") || strings.Contains(string(calcBytes), "Sandbox Preview Mode") {
		t.Fatalf("unexpected unconnected /calc SSE:\n%s", string(calcBytes))
	}

	noticeResp, err := http.Post(srv.URL+"/api/agent/chat/stream", "application/json", strings.NewReader(`{"messages":[{"role":"user","content":"你好"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	noticeBytes, _ := io.ReadAll(noticeResp.Body)
	noticeResp.Body.Close()
	if !strings.Contains(string(noticeBytes), "当前暂无可用算力节点或模型。") || strings.Contains(string(noticeBytes), cfg.ConsolePath) {
		t.Fatalf("unexpected unconnected notice SSE:\n%s", string(noticeBytes))
	}

	// 2. Add external provider via console + connect relay worker
	addReq, _ := http.NewRequest(http.MethodPost, srv.URL+cfg.ConsolePath+"/api/providers", strings.NewReader(`{"name":"ExtProv","base_url":"`+mockExt.URL+`/v1","api_key":"sk-privkey123456","model_id":"ext-gpt-4o","context_length":131072}`))
	addReq.Header.Set("Content-Type", "application/json")
	addReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	addResp, err := http.DefaultClient.Do(addReq)
	if err != nil {
		t.Fatal(err)
	}
	addResp.Body.Close()
	if addResp.StatusCode != http.StatusOK {
		t.Fatalf("add provider got %d", addResp.StatusCode)
	}

	conn := dialTestRelayWorker(t, srv.URL, cfg.WorkerToken, relay.WorkerFrame{
		Type:   "register",
		NodeID: "relay-router-node",
		Models: []relay.WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
	})
	defer conn.Close()

	// 3. Public /api/health & /v1/models merge relay + provider without leaking api_key or base_url
	for _, pubPath := range []string{"/api/health", "/v1/models"} {
		resp, err := http.Get(srv.URL + pubPath)
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		txt := string(raw)
		if !strings.Contains(txt, "TinkMind-1.3B") || !strings.Contains(txt, "ext-gpt-4o") {
			t.Fatalf("%s missing merged relay + provider models: %s", pubPath, txt)
		}
		if strings.Contains(txt, "sk-privkey123456") || strings.Contains(txt, mockExt.URL) {
			t.Fatalf("%s leaked private provider credentials/url: %s", pubPath, txt)
		}
	}

	// 4. POST /api/agent/chat/stream targeting ext-gpt-4o runs multi-round tool loop via provider
	aResp, err := http.Post(srv.URL+"/api/agent/chat/stream", "application/json", strings.NewReader(`{"model":"ext-gpt-4o","messages":[{"role":"user","content":"6*7=?"}],"enable_tools":true}`))
	if err != nil {
		t.Fatal(err)
	}
	aBytes, _ := io.ReadAll(aResp.Body)
	aResp.Body.Close()
	aSSE := string(aBytes)
	for _, must := range []string{`"type":"tool_call"`, `"name":"calculator"`, `"type":"tool_result"`, `"result":{"expression":"6*7","result":42}`, `"type":"step_next"`, `"delta":"计算结果为 42。"`, `"mode":"provider"`, `data: [DONE]`} {
		if !strings.Contains(aSSE, must) {
			t.Fatalf("provider agent SSE missing %q:\n%s", must, aSSE)
		}
	}
	if seenAuth != "Bearer sk-privkey123456" {
		t.Fatalf("expected provider Bearer key sent upstream, got %q", seenAuth)
	}

	// 5. POST /v1/chat/completions targeting ext-gpt-4o routes to provider cleanly
	oaiResp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"ext-gpt-4o","messages":[{"role":"user","content":"hi"}],"stream":false}`))
	if err != nil {
		t.Fatal(err)
	}
	oaiBytes, _ := io.ReadAll(oaiResp.Body)
	oaiResp.Body.Close()
	if oaiResp.StatusCode != http.StatusOK || !strings.Contains(string(oaiBytes), "ext-sync-ok") {
		t.Fatalf("provider /v1/chat/completions got %d %s", oaiResp.StatusCode, string(oaiBytes))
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

func TestRelayAgentDefaultsEnableThinkingTrue(t *testing.T) {
	cfg := baseTestConfig()
	cfg.WorkerToken = "relay-think-default-tok"
	cfg.WorkerHeartbeatTimeout = 30 * time.Second
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()

	conn := dialTestRelayWorker(t, srv.URL, cfg.WorkerToken, relay.WorkerFrame{
		Type:   "register",
		NodeID: "think-def-node",
		Models: []relay.WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
	})
	defer conn.Close()

	reqCh := make(chan relay.HubFrame, 1)
	go func() {
		for {
			var req relay.HubFrame
			if err := conn.ReadJSON(&req); err != nil {
				return
			}
			if req.Type != "chat_req" {
				continue
			}
			reqCh <- req
			_ = conn.WriteJSON(relay.WorkerFrame{
				Type:      "chat_done",
				RequestID: req.RequestID,
				Text:      "ok",
			})
			return
		}
	}()

	// Omit enable_thinking from JSON payload
	resp, err := http.Post(srv.URL+"/api/agent/chat/stream", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.ReadAll(resp.Body)
	resp.Body.Close()

	gotReq := <-reqCh
	if gotReq.EnableThinking == nil || !*gotReq.EnableThinking {
		t.Fatalf("expected EnableThinking defaulted to true when omitted, got %v", gotReq.EnableThinking)
	}
}

func TestOpenAIUpstreamReasoningEffortAndFallbackRetry(t *testing.T) {
	var seenEfforts []any
	rejectUnsupported := false
	mockExt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		var payload map[string]any
		_ = json.NewDecoder(req.Body).Decode(&payload)
		val, hasEffort := payload["reasoning_effort"]
		if hasEffort {
			seenEfforts = append(seenEfforts, val)
		} else {
			seenEfforts = append(seenEfforts, nil)
		}
		if rejectUnsupported && hasEffort {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"Unknown parameter: 'reasoning_effort' is unsupported"}}`))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"effort-ok\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer mockExt.Close()

	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	cfg.AdminToken = "admin-effort-tok"
	cfg.DataDir = t.TempDir()
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()

	addReq, _ := http.NewRequest(http.MethodPost, srv.URL+cfg.ConsolePath+"/api/providers", strings.NewReader(`{"name":"EffortProv","base_url":"`+mockExt.URL+`/v1","api_key":"sk-effort123456","model_id":"ext-effort","context_length":131072}`))
	addReq.Header.Set("Content-Type", "application/json")
	addReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	addResp, err := http.DefaultClient.Do(addReq)
	if err != nil {
		t.Fatal(err)
	}
	addResp.Body.Close()
	if addResp.StatusCode != http.StatusOK {
		t.Fatalf("add provider got %d", addResp.StatusCode)
	}

	// 1. Verify low / medium / high reasoning_effort values are forwarded
	for _, eff := range []string{"low", "medium", "high"} {
		resp, err := http.Post(srv.URL+"/api/agent/chat/stream", "application/json", strings.NewReader(`{"model":"ext-effort","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"`+eff+`"}`))
		if err != nil {
			t.Fatal(err)
		}
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), "effort-ok") {
			t.Fatalf("effort=%s failed: %d %s", eff, resp.StatusCode, string(body))
		}
	}
	if len(seenEfforts) != 3 || seenEfforts[0] != "low" || seenEfforts[1] != "medium" || seenEfforts[2] != "high" {
		t.Fatalf("expected [low medium high] forwarded, got %+v", seenEfforts)
	}

	// 2. Upstream rejects reasoning_effort with 400 -> transparent single retry without reasoning_effort returns 200 SSE cleanly
	seenEfforts = nil
	rejectUnsupported = true
	resp, err := http.Post(srv.URL+"/api/agent/chat/stream", "application/json", strings.NewReader(`{"model":"ext-effort","messages":[{"role":"user","content":"retry me"}],"reasoning_effort":"high"}`))
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	sse := string(body)
	if resp.StatusCode != http.StatusOK || !strings.Contains(sse, "effort-ok") || !strings.Contains(sse, "data: [DONE]") || strings.Contains(sse, `"type":"error"`) {
		t.Fatalf("expected clean 200 SSE after retry without reasoning_effort, got %d:\n%s", resp.StatusCode, sse)
	}
	if len(seenEfforts) != 2 || seenEfforts[0] != "high" || seenEfforts[1] != nil {
		t.Fatalf("expected [high, <omitted>] on fallback retry, got %+v", seenEfforts)
	}
}

func TestEarlyExitThresholdResolutionAndOpenAIIsolation(t *testing.T) {
	// 1. Unit tests for proxy.ResolveEarlyExitThreshold
	for _, tc := range []struct {
		effort   string
		explicit *float64
		wantNil  bool
		wantVal  float64
	}{
		{effort: "low", wantVal: 0.55},
		{effort: "medium", wantVal: 0.78},
		{effort: "high", wantVal: 0.92},
		{effort: "  HIGH  ", wantVal: 0.92},
		{effort: "Medium", wantVal: 0.78},
		{effort: "", wantNil: true},
		{effort: "unknown", wantNil: true},
	} {
		got := proxy.ResolveEarlyExitThreshold(tc.effort, tc.explicit)
		if tc.wantNil {
			if got != nil {
				t.Fatalf("ResolveEarlyExitThreshold(%q, nil) = %v, want nil", tc.effort, *got)
			}
			continue
		}
		if got == nil || *got != tc.wantVal {
			t.Fatalf("ResolveEarlyExitThreshold(%q, nil) = %v, want %v", tc.effort, got, tc.wantVal)
		}
	}
	override := 0.63
	gotOverride := proxy.ResolveEarlyExitThreshold("low", &override)
	if gotOverride == nil || *gotOverride != 0.63 {
		t.Fatalf("ResolveEarlyExitThreshold with explicit override = %v, want 0.63", gotOverride)
	}

	// 2. Relay agent + relay /v1/chat/completions resolve EarlyExitThreshold while external OpenAI never injects it
	var seenOpenAIPayloads []map[string]any
	mockExt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		var payload map[string]any
		_ = json.NewDecoder(req.Body).Decode(&payload)
		seenOpenAIPayloads = append(seenOpenAIPayloads, payload)
		if stream, _ := payload["stream"].(bool); !stream {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"chatcmpl-oai","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"oai-sync-ok"},"finish_reason":"stop"}]}`))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"oai-stream-ok\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer mockExt.Close()

	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	cfg.AdminToken = "admin-resolve-tok"
	cfg.WorkerToken = "worker-resolve-tok"
	cfg.WorkerHeartbeatTimeout = 30 * time.Second
	cfg.DataDir = t.TempDir()
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()

	// Register external provider
	addReq, _ := http.NewRequest(http.MethodPost, srv.URL+cfg.ConsolePath+"/api/providers", strings.NewReader(`{"name":"ExtProv","base_url":"`+mockExt.URL+`/v1","api_key":"sk-resolve123456","model_id":"ext-oai","context_length":131072}`))
	addReq.Header.Set("Content-Type", "application/json")
	addReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	addResp, err := http.DefaultClient.Do(addReq)
	if err != nil {
		t.Fatal(err)
	}
	addResp.Body.Close()
	if addResp.StatusCode != http.StatusOK {
		t.Fatalf("add provider got %d", addResp.StatusCode)
	}

	// Connect TinkMind relay worker
	conn := dialTestRelayWorker(t, srv.URL, cfg.WorkerToken, relay.WorkerFrame{
		Type:   "register",
		NodeID: "resolve-node-1",
		Models: []relay.WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
	})
	defer conn.Close()

	// Expect 7 relay requests: 3 agent (low/medium/high) + 1 agent explicit override + 3 /v1/chat/completions (low/medium/high)
	const totalRelayReqs = 7
	capturedRelay := make(chan relay.HubFrame, totalRelayReqs)
	go func() {
		for i := 0; i < totalRelayReqs; i++ {
			var req relay.HubFrame
			if err := conn.ReadJSON(&req); err != nil {
				return
			}
			if req.Type != "chat_req" {
				i--
				continue
			}
			capturedRelay <- req
			_ = conn.WriteJSON(relay.WorkerFrame{
				Type:      "chat_done",
				RequestID: req.RequestID,
				Text:      "relay-ok",
			})
		}
	}()

	cases := []struct {
		effort string
		want   float64
	}{
		{"low", 0.55},
		{"medium", 0.78},
		{"high", 0.92},
	}

	for _, tc := range cases {
		// Agent stream (omitting early_exit_threshold)
		resp, err := http.Post(srv.URL+"/api/agent/chat/stream", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"`+tc.effort+`"}`))
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.ReadAll(resp.Body)
		resp.Body.Close()

		// Relay /v1/chat/completions (omitting early_exit_threshold)
		oaiResp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"`+tc.effort+`","stream":false}`))
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.ReadAll(oaiResp.Body)
		oaiResp.Body.Close()

		// External OpenAI-compatible agent stream & /v1/chat/completions
		extAgentResp, err := http.Post(srv.URL+"/api/agent/chat/stream", "application/json", strings.NewReader(`{"model":"ext-oai","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"`+tc.effort+`"}`))
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.ReadAll(extAgentResp.Body)
		extAgentResp.Body.Close()

		extChatResp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"ext-oai","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"`+tc.effort+`","stream":false}`))
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.ReadAll(extChatResp.Body)
		extChatResp.Body.Close()
	}

	// Explicit override on relay agent
	ovResp, err := http.Post(srv.URL+"/api/agent/chat/stream", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low","early_exit_threshold":0.66}`))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.ReadAll(ovResp.Body)
	ovResp.Body.Close()

	// Verify all 7 relay frames
	gotRelay := make([]relay.HubFrame, 0, totalRelayReqs)
	for i := 0; i < totalRelayReqs; i++ {
		select {
		case f := <-capturedRelay:
			gotRelay = append(gotRelay, f)
		case <-time.After(3 * time.Second):
			t.Fatalf("timed out waiting for relay frame %d/%d", i+1, totalRelayReqs)
		}
	}
	wantThresholds := []float64{0.55, 0.55, 0.78, 0.78, 0.92, 0.92, 0.66}
	wantEfforts := []string{"low", "low", "medium", "medium", "high", "high", "low"}
	for i := range wantThresholds {
		if gotRelay[i].ReasoningEffort != wantEfforts[i] {
			t.Fatalf("relay frame[%d] ReasoningEffort = %q, want %q", i, gotRelay[i].ReasoningEffort, wantEfforts[i])
		}
		if gotRelay[i].EarlyExitThreshold == nil || *gotRelay[i].EarlyExitThreshold != wantThresholds[i] {
			t.Fatalf("relay frame[%d] EarlyExitThreshold = %v, want %v", i, gotRelay[i].EarlyExitThreshold, wantThresholds[i])
		}
	}

	// Verify all 6 external OpenAI requests had reasoning_effort ONLY and NO early_exit_threshold
	if len(seenOpenAIPayloads) != 6 {
		t.Fatalf("expected 6 OpenAI upstream payloads, got %d", len(seenOpenAIPayloads))
	}
	wantOAIEfforts := []string{"low", "low", "medium", "medium", "high", "high"}
	for i, p := range seenOpenAIPayloads {
		if p["reasoning_effort"] != wantOAIEfforts[i] {
			t.Fatalf("OpenAI payload[%d] reasoning_effort = %v, want %q", i, p["reasoning_effort"], wantOAIEfforts[i])
		}
		if _, has := p["early_exit_threshold"]; has {
			t.Fatalf("OpenAI payload[%d] must NEVER include early_exit_threshold, got %+v", i, p)
		}
	}

	// 3. MyLLM proxy mode injects early_exit_threshold when omitted and preserves explicit overrides
	var seenMyLLMPayloads []map[string]any
	mockPy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Path {
		case "/api/health":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok","model_name":"TinkMind-1.3B","model_loaded":true}`))
		case "/api/infer/chat/stream":
			var payload map[string]any
			_ = json.NewDecoder(req.Body).Decode(&payload)
			seenMyLLMPayloads = append(seenMyLLMPayloads, payload)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"type\":\"done\",\"text\":\"ok\",\"raw_text\":\"ok\"}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockPy.Close()

	myLLMCfg := baseTestConfig()
	myLLMCfg.BackendURL = mockPy.URL
	rMyLLM := newTestRouter(t, myLLMCfg)
	for _, body := range []string{
		`{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low"}`,
		`{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"medium"}`,
		`{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high"}`,
		`{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","early_exit_threshold":0.61}`,
	} {
		req := httptest.NewRequest(http.MethodPost, "/api/agent/chat/stream", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		rMyLLM.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("myllm status=%d body=%s", rec.Code, rec.Body.String())
		}
	}
	wantMyLLM := []float64{0.55, 0.78, 0.92, 0.61}
	if len(seenMyLLMPayloads) != len(wantMyLLM) {
		t.Fatalf("expected %d myllm payloads, got %d", len(wantMyLLM), len(seenMyLLMPayloads))
	}
	for i, wantVal := range wantMyLLM {
		gotVal, ok := seenMyLLMPayloads[i]["early_exit_threshold"].(float64)
		if !ok || gotVal != wantVal {
			t.Fatalf("myllm payload[%d] early_exit_threshold = %v, want %v", i, seenMyLLMPayloads[i]["early_exit_threshold"], wantVal)
		}
	}
}

func TestMyLLMNullAndEdgeReasoningEffort(t *testing.T) {
	var seenMyLLMPayloads []map[string]any
	mockPy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Path {
		case "/api/health":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok","model_name":"TinkMind-1.3B","model_loaded":true}`))
		case "/api/infer/chat/stream":
			var payload map[string]any
			_ = json.NewDecoder(req.Body).Decode(&payload)
			seenMyLLMPayloads = append(seenMyLLMPayloads, payload)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"type\":\"done\",\"text\":\"ok\",\"raw_text\":\"ok\"}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockPy.Close()

	cfg := baseTestConfig()
	cfg.BackendURL = mockPy.URL
	r := newTestRouter(t, cfg)

	cases := []struct {
		name     string
		body     string
		wantHas  bool
		wantVal  float64
	}{
		{
			name:    "null early_exit_threshold with medium effort",
			body:    `{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"medium","early_exit_threshold":null}`,
			wantHas: true,
			wantVal: 0.78,
		},
		{
			name:    "uppercase HIGH effort",
			body:    `{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"HIGH"}`,
			wantHas: true,
			wantVal: 0.92,
		},
		{
			name:    "invalid auto effort",
			body:    `{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"auto"}`,
			wantHas: false,
		},
		{
			name:    "invalid custom effort",
			body:    `{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"custom"}`,
			wantHas: false,
		},
	}

	for i, tc := range cases {
		req := httptest.NewRequest(http.MethodPost, "/api/agent/chat/stream", strings.NewReader(tc.body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s: status=%d body=%s", tc.name, rec.Code, rec.Body.String())
		}
		p := seenMyLLMPayloads[i]
		val, has := p["early_exit_threshold"]
		if tc.wantHas {
			f, ok := val.(float64)
			if !has || !ok || f != tc.wantVal {
				t.Fatalf("%s: early_exit_threshold = (%v, has=%v), want %v", tc.name, val, has, tc.wantVal)
			}
		} else if has && val != nil {
			t.Fatalf("%s: expected no early_exit_threshold, got %v", tc.name, val)
		}
	}
}

func TestExternalOpenAINeverReceivesClientEarlyExitThreshold(t *testing.T) {
	var captured []map[string]any
	mockExt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		var payload map[string]any
		_ = json.NewDecoder(req.Body).Decode(&payload)
		captured = append(captured, payload)
		if stream, _ := payload["stream"].(bool); stream {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer mockExt.Close()

	// 1. Registered external provider via providerStore
	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	cfg.AdminToken = "admin-strip-tok"
	cfg.DataDir = t.TempDir()
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()

	addReq, _ := http.NewRequest(http.MethodPost, srv.URL+cfg.ConsolePath+"/api/providers", strings.NewReader(`{"name":"ExtProv","base_url":"`+mockExt.URL+`/v1","api_key":"sk-strip123456","model_id":"ext-model","context_length":131072}`))
	addReq.Header.Set("Content-Type", "application/json")
	addReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	addResp, err := http.DefaultClient.Do(addReq)
	if err != nil {
		t.Fatal(err)
	}
	addResp.Body.Close()
	if addResp.StatusCode != http.StatusOK {
		t.Fatalf("add provider got %d", addResp.StatusCode)
	}

	reqBody := `{"model":"ext-model","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"medium","early_exit_threshold":0.78,"stream":false}`

	// /api/agent/chat/stream with explicit early_exit_threshold
	aResp, err := http.Post(srv.URL+"/api/agent/chat/stream", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.ReadAll(aResp.Body)
	aResp.Body.Close()

	// /v1/chat/completions with explicit early_exit_threshold targeting providerStore
	pResp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.ReadAll(pResp.Body)
	pResp.Body.Close()

	// 2. Fallback OpenAIBaseURL config (/v1/chat/completions with explicit early_exit_threshold)
	oaiCfg := baseTestConfig()
	oaiCfg.OpenAIBaseURL = mockExt.URL
	oaiCfg.OpenAIAPIKey = "sk-env123456"
	oaiCfg.OpenAIModel = "ext-env-model"
	rOAI := newTestRouter(t, oaiCfg)
	oaiReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"ext-env-model","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","early_exit_threshold":0.92,"stream":false}`))
	oaiReq.Header.Set("Content-Type", "application/json")
	oaiRec := httptest.NewRecorder()
	rOAI.ServeHTTP(oaiRec, oaiReq)

	if len(captured) != 3 {
		t.Fatalf("expected 3 upstream OpenAI calls, got %d", len(captured))
	}
	labels := []string{"/api/agent/chat/stream (providerStore)", "/v1/chat/completions (providerStore)", "/v1/chat/completions (OpenAIBaseURL)"}
	for i, p := range captured {
		if _, has := p["early_exit_threshold"]; has {
			t.Fatalf("%s forwarded early_exit_threshold to external OpenAI provider: %+v", labels[i], p)
		}
	}
}
