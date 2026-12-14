package server

import (
	"bytes"
	"encoding/json"
	"encoding/xml"
	"io"
	"net/http"
	"net/http/cookiejar"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"

	"tinkmind_web/internal/config"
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

func newTestWebSessionCookie(t *testing.T, r http.Handler) *http.Cookie {
	t.Helper()
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET / for test web session got %d", rec.Code)
	}
	for _, ck := range rec.Result().Cookies() {
		if ck.Name == WebSessionCookieName && ck.Value != "" {
			return ck
		}
	}
	t.Fatalf("GET / did not issue %s cookie", WebSessionCookieName)
	return nil
}

func attachTestWebSession(req *http.Request, ck *http.Cookie) *http.Request {
	req.AddCookie(ck)
	req.Header.Set("Sec-Fetch-Site", "same-origin")
	return req
}

type sameOriginRoundTripper struct {
	base http.RoundTripper
}

func (rt sameOriginRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	clone := req.Clone(req.Context())
	if clone.Header.Get("Sec-Fetch-Site") == "" {
		clone.Header.Set("Sec-Fetch-Site", "same-origin")
	}
	return rt.base.RoundTrip(clone)
}

func newTestWebClient(t *testing.T, srvURL string) *http.Client {
	t.Helper()
	jar, err := cookiejar.New(nil)
	if err != nil {
		t.Fatal(err)
	}
	client := &http.Client{
		Jar:       jar,
		Transport: sameOriginRoundTripper{base: http.DefaultTransport},
	}
	resp, err := client.Get(srvURL + "/")
	if err != nil {
		t.Fatalf("GET %s/ for test web client: %v", srvURL, err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET %s/ got %d", srvURL, resp.StatusCode)
	}
	return client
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

func TestVendorStaticAssetsAndTraversal(t *testing.T) {
	r := newTestRouter(t, baseTestConfig())

	validAssets := []struct {
		route string
		ct    string
	}{
		{"/vendor/marked.min.js", "application/javascript"},
		{"/vendor/purify.min.js", "application/javascript"},
		{"/vendor/katex.min.js", "application/javascript"},
		{"/vendor/katex.min.css", "text/css"},
		{"/vendor/fonts/KaTeX_Main-Regular.woff2", "font/woff2"},
	}
	for _, tc := range validAssets {
		req := httptest.NewRequest(http.MethodGet, tc.route, nil)
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK || rec.Body.Len() == 0 {
			t.Fatalf("GET %s failed: status=%d len=%d", tc.route, rec.Code, rec.Body.Len())
		}
		gotCT := rec.Header().Get("Content-Type")
		if !strings.Contains(gotCT, tc.ct) {
			t.Fatalf("GET %s Content-Type = %q, want substring %q", tc.route, gotCT, tc.ct)
		}
		if !strings.Contains(rec.Header().Get("Cache-Control"), "max-age=") {
			t.Fatalf("GET %s missing cache-control header: %q", tc.route, rec.Header().Get("Cache-Control"))
		}
	}

	// Reject path traversal & missing files
	for _, bad := range []string{
		"/vendor/",
		"/vendor/../app.js",
		"/vendor/..%2fapp.js",
		"/vendor/fonts/../../index.html",
		"/vendor/fonts\\KaTeX_Main-Regular.woff2",
		"/vendor/nonexistent.js",
	} {
		req := httptest.NewRequest(http.MethodGet, bad, nil)
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != http.StatusNotFound {
			t.Fatalf("GET %s got %d, want 404", bad, rec.Code)
		}
	}
}

func TestRemovedLegacyRoutesReturn404(t *testing.T) {
	r := newTestRouter(t, baseTestConfig())
	removed := []struct {
		method string
		path   string
		body   string
	}{
		{http.MethodPost, "/v1/chat/completions", `{"model":"TinkMind-1.3B","messages":[{"role":"user","content":"hi"}]}`},
		{http.MethodPost, "/v1/completions", `{"model":"TinkMind-1.3B","prompt":"hi"}`},
		{http.MethodPost, "/api/agent/chat/stream", `{"messages":[{"role":"user","content":"hi"}]}`},
		{http.MethodPost, "/api/context/compact", `{"messages":[{"role":"user","content":"hi"}]}`},
		{http.MethodPost, "/api/infer/chat", `{"messages":[{"role":"user","content":"hi"}]}`},
		{http.MethodPost, "/api/infer/chat/stream", `{"messages":[{"role":"user","content":"hi"}]}`},
	}
	for _, tc := range removed {
		req := httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != http.StatusNotFound {
			t.Fatalf("%s %s got %d, want 404 (body=%s)", tc.method, tc.path, rec.Code, rec.Body.String())
		}
	}
}

func TestOpenResponsesUnconnected503AndValidation400(t *testing.T) {
	r := newTestRouter(t, baseTestConfig())
	sid := newTestWebSessionCookie(t, r)

	req400 := attachTestWebSession(httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":""}`)), sid)
	req400.Header.Set("Content-Type", "application/json")
	rec400 := httptest.NewRecorder()
	r.ServeHTTP(rec400, req400)
	if rec400.Code != http.StatusBadRequest || !strings.Contains(rec400.Body.String(), "invalid_request") {
		t.Fatalf("empty input got %d %s, want 400", rec400.Code, rec400.Body.String())
	}

	req503 := attachTestWebSession(httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hello","stream":true}`)), sid)
	req503.Header.Set("Content-Type", "application/json")
	rec503 := httptest.NewRecorder()
	r.ServeHTTP(rec503, req503)
	if rec503.Code != http.StatusServiceUnavailable || !strings.Contains(rec503.Body.String(), "no_worker_available") {
		t.Fatalf("unconnected /v1/responses got %d %s, want 503", rec503.Code, rec503.Body.String())
	}
}

func TestOpenResponsesMyLLMProxyMode(t *testing.T) {
	mockPy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Path {
		case "/api/health":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok","model_name":"TinkMind-1.3B","cuda_available":true,"model_loaded":true}`))
		case "/v1/responses":
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_py\",\"object\":\"response\",\"status\":\"in_progress\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"msg_py\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[]}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_py\",\"output_index\":0,\"content_index\":0,\"delta\":\"你好\"}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"msg_py\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"你好\"}]}}\n\n")
			_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_py\",\"object\":\"response\",\"status\":\"completed\",\"output_text\":\"你好\",\"tinkmind\":{\"avg_exit_steps\":1.5}}}\n\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockPy.Close()

	cfg := baseTestConfig()
	cfg.BackendURL = mockPy.URL
	r := newTestRouter(t, cfg)
	sid := newTestWebSessionCookie(t, r)

	// Verify /api/health reports myllm
	hRec := httptest.NewRecorder()
	r.ServeHTTP(hRec, httptest.NewRequest(http.MethodGet, "/api/health", nil))
	if !strings.Contains(hRec.Body.String(), `"mode":"myllm"`) {
		t.Fatalf("expected mode=myllm, got %s", hRec.Body.String())
	}

	req := attachTestWebSession(httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi","stream":true}`)), sid)
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)
	sse := rec.Body.String()
	if rec.Code != http.StatusOK || !strings.Contains(sse, `"delta":"你好"`) || !strings.Contains(sse, `"avg_exit_steps":1.5`) || !strings.Contains(sse, "event: response.completed") {
		t.Fatalf("unexpected myllm /v1/responses SSE stream (code=%d):\n%s", rec.Code, sse)
	}
}

func TestOpenResponsesOpenAIClientToolPassthroughMode(t *testing.T) {
	var seenModels []string
	var seenPaths []string
	mockOAI := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		seenPaths = append(seenPaths, req.URL.Path)
		if req.URL.Path != "/responses" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		var payload map[string]any
		_ = json.NewDecoder(req.Body).Decode(&payload)
		if m, ok := payload["model"].(string); ok {
			seenModels = append(seenModels, m)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r_oai\",\"object\":\"response\",\"status\":\"in_progress\"}}\n\n")
		_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"calculator\"}}\n\n")
		_, _ = io.WriteString(w, "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":0,\"delta\":\"{\\\"expression\\\":\\\"6*7\\\"}\"}\n\n")
		_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"calculator\",\"arguments\":\"{\\\"expression\\\":\\\"6*7\\\"}\"}}\n\n")
		_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r_oai\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"calculator\",\"arguments\":\"{\\\"expression\\\":\\\"6*7\\\"}\"}]}}\n\n")
	}))
	defer mockOAI.Close()

	cfg := baseTestConfig()
	cfg.OpenAIBaseURL = mockOAI.URL
	cfg.OpenAIAPIKey = "test-key"
	r := newTestRouter(t, cfg)
	sid := newTestWebSessionCookie(t, r)

	req := attachTestWebSession(httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{
		"model":"custom-model-128k",
		"input":"6*7=?",
		"tools":[{"type":"function","name":"calculator","description":"calc","parameters":{"type":"object"}}],
		"stream":true
	}`)), sid)
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)

	if len(seenModels) == 0 || seenModels[0] != "custom-model-128k" {
		t.Fatalf("expected selected model custom-model-128k forwarded to OpenAI upstream, got %v (paths=%v)", seenModels, seenPaths)
	}

	sse := rec.Body.String()
	for _, must := range []string{
		`event: response.created`,
		`event: response.output_item.added`,
		`"name":"calculator"`,
		`event: response.function_call_arguments.delta`,
		`event: response.output_item.done`,
		`event: response.completed`,
	} {
		if !strings.Contains(sse, must) {
			t.Fatalf("openai /v1/responses SSE missing %q:\n%s", must, sse)
		}
	}
}

func TestModelsRegistryAndTinkMindModelsJSON(t *testing.T) {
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
