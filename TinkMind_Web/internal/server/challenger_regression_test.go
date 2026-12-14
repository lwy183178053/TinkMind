package server

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"unicode/utf8"

	"tinkmind_web/internal/providers"
)

func TestChallengerAuthBoundaryAndBypassProbes(t *testing.T) {
	mockUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/responses", "/responses":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"resp_ok","object":"response","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"pong"}]}]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockUpstream.Close()

	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-challenger99887766"
	cfg.AdminToken = "challenger-admin-tok"
	cfg.DataDir = t.TempDir()

	pStore, err := providers.NewStore(cfg.DataDir)
	if err != nil {
		t.Fatalf("providers.NewStore: %v", err)
	}
	if _, err := pStore.Upsert(providers.ProviderInput{
		Name:          "DeepSeekMock",
		BaseURL:       mockUpstream.URL + "/v1",
		APIKey:        "sk-upstream-secret-1234",
		ModelID:       "deepseek-flash",
		ContextLength: 204800,
	}); err != nil {
		t.Fatalf("providers.Upsert: %v", err)
	}

	r := newTestRouter(t, cfg)

	// Create 1 API key via console endpoint
	createReq := httptest.NewRequest(http.MethodPost, cfg.ConsolePath+"/api/keys", strings.NewReader(`{"name":"ProbeKey"}`))
	createReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	createReq.Header.Set("Content-Type", "application/json")
	createRec := httptest.NewRecorder()
	r.ServeHTTP(createRec, createReq)
	if createRec.Code != http.StatusOK {
		t.Fatalf("create key got %d: %s", createRec.Code, createRec.Body.String())
	}
	var created struct {
		Key struct {
			ID  string `json:"id"`
			Key string `json:"key"`
		} `json:"key"`
	}
	if err := json.Unmarshal(createRec.Body.Bytes(), &created); err != nil {
		t.Fatal(err)
	}
	validKey := created.Key.Key

	// Harvest valid tinkmind_sid from GET / behind Caddy TLS termination (c.Request.TLS == nil, X-Forwarded-Proto: https)
	homeReq := httptest.NewRequest(http.MethodGet, "/", nil)
	homeReq.Host = "www.tinkmind.com"
	homeReq.Header.Set("X-Forwarded-Proto", "https")
	homeRec := httptest.NewRecorder()
	r.ServeHTTP(homeRec, homeReq)
	if homeRec.Code != http.StatusOK {
		t.Fatalf("GET / got %d", homeRec.Code)
	}
	var sidCookie *http.Cookie
	for _, ck := range homeRec.Result().Cookies() {
		if ck.Name == WebSessionCookieName {
			sidCookie = ck
		}
	}
	if sidCookie == nil {
		t.Fatal("GET / did not emit tinkmind_sid cookie")
	}
	if !sidCookie.HttpOnly || !sidCookie.Secure {
		t.Fatalf("expected HttpOnly+Secure cookie under X-Forwarded-Proto=https, got %+v", sidCookie)
	}

	assertStatus := func(label string, req *http.Request, want int) {
		t.Helper()
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != want {
			t.Fatalf("%s: got status %d, want %d (body=%s)", label, rec.Code, want, rec.Body.String())
		}
		if want == http.StatusUnauthorized {
			if rec.Header().Get("WWW-Authenticate") != "Bearer" || !strings.Contains(rec.Body.String(), `"invalid_api_key"`) {
				t.Fatalf("%s: 401 missing WWW-Authenticate or invalid_api_key: hdr=%q body=%s", label, rec.Header().Get("WWW-Authenticate"), rec.Body.String())
			}
		}
	}

	newRespPost := func() *http.Request {
		req := httptest.NewRequest(http.MethodPost, "/responses", strings.NewReader(`{"model":"deepseek-flash","input":"hi"}`))
		req.Header.Set("Content-Type", "application/json")
		req.Host = "www.tinkmind.com"
		req.Header.Set("X-Forwarded-Proto", "https")
		return req
	}

	// 1. Authorization edge cases: "Bearer   ", "Bearer", "Basic xyz"
	rEmptyBearer := newRespPost()
	rEmptyBearer.Header.Set("Authorization", "Bearer   ")
	assertStatus("bearer-trailing-spaces", rEmptyBearer, http.StatusUnauthorized)

	rBareBearer := newRespPost()
	rBareBearer.Header.Set("Authorization", "Bearer")
	assertStatus("bare-bearer", rBareBearer, http.StatusUnauthorized)

	rBasic := newRespPost()
	rBasic.Header.Set("Authorization", "Basic xyz")
	assertStatus("basic-auth", rBasic, http.StatusUnauthorized)

	// 2. Dual-header & no-cookie-fallback checks
	rValidXKeyBadAuth := newRespPost()
	rValidXKeyBadAuth.Header.Set("X-API-Key", validKey)
	rValidXKeyBadAuth.Header.Set("Authorization", "Basic xyz")
	rValidXKeyBadAuth.Header.Set("Origin", "https://www.tinkmind.com")
	rValidXKeyBadAuth.AddCookie(sidCookie)
	assertStatus("valid-xkey-basic-auth-with-cookie", rValidXKeyBadAuth, http.StatusUnauthorized)

	rValidAuthBadXKey := newRespPost()
	rValidAuthBadXKey.Header.Set("Authorization", "Bearer "+validKey)
	rValidAuthBadXKey.Header.Set("X-API-Key", "sk-tm-garbage")
	rValidAuthBadXKey.Header.Set("Origin", "https://www.tinkmind.com")
	rValidAuthBadXKey.AddCookie(sidCookie)
	assertStatus("valid-auth-bad-xkey-with-cookie", rValidAuthBadXKey, http.StatusUnauthorized)

	rBasicWithCookie := newRespPost()
	rBasicWithCookie.Header.Set("Authorization", "Basic xyz")
	rBasicWithCookie.Header.Set("Origin", "https://www.tinkmind.com")
	rBasicWithCookie.AddCookie(sidCookie)
	assertStatus("basic-auth-must-not-fallback-to-cookie", rBasicWithCookie, http.StatusUnauthorized)

	rBadXKeyWithCookie := newRespPost()
	rBadXKeyWithCookie.Header.Set("X-API-Key", "sk-tm-wrong")
	rBadXKeyWithCookie.Header.Set("Origin", "https://www.tinkmind.com")
	rBadXKeyWithCookie.AddCookie(sidCookie)
	assertStatus("bad-xkey-must-not-fallback-to-cookie", rBadXKeyWithCookie, http.StatusUnauthorized)

	// 3. Same-origin cookie boundary probes (TLS==nil + X-Forwarded-Proto: https)
	rWebOK := newRespPost()
	rWebOK.Header.Set("Origin", "https://www.tinkmind.com")
	rWebOK.AddCookie(sidCookie)
	assertStatus("valid-cookie-matching-origin-caddy-https", rWebOK, http.StatusOK)

	rEvilOrigin := newRespPost()
	rEvilOrigin.Header.Set("Origin", "https://evil.com")
	rEvilOrigin.AddCookie(sidCookie)
	assertStatus("valid-cookie-evil-origin", rEvilOrigin, http.StatusUnauthorized)

	rSubdomainTrick := newRespPost()
	rSubdomainTrick.Header.Set("Origin", "https://www.tinkmind.com.evil.com")
	rSubdomainTrick.AddCookie(sidCookie)
	assertStatus("valid-cookie-lookalike-origin", rSubdomainTrick, http.StatusUnauthorized)

	rCrossSiteWithOrigin := newRespPost()
	rCrossSiteWithOrigin.Header.Set("Sec-Fetch-Site", "cross-site")
	rCrossSiteWithOrigin.Header.Set("Origin", "https://www.tinkmind.com")
	rCrossSiteWithOrigin.AddCookie(sidCookie)
	assertStatus("cross-site-sec-fetch-with-matching-origin", rCrossSiteWithOrigin, http.StatusUnauthorized)

	rSameSiteWithOrigin := newRespPost()
	rSameSiteWithOrigin.Header.Set("Sec-Fetch-Site", "same-site")
	rSameSiteWithOrigin.Header.Set("Origin", "https://www.tinkmind.com")
	rSameSiteWithOrigin.AddCookie(sidCookie)
	assertStatus("same-site-sec-fetch-with-matching-origin", rSameSiteWithOrigin, http.StatusUnauthorized)

	rSameOriginSecFetchEvilOrigin := newRespPost()
	rSameOriginSecFetchEvilOrigin.Header.Set("Sec-Fetch-Site", "same-origin")
	rSameOriginSecFetchEvilOrigin.Header.Set("Origin", "https://evil.com")
	rSameOriginSecFetchEvilOrigin.AddCookie(sidCookie)
	assertStatus("same-origin-sec-fetch-but-evil-origin", rSameOriginSecFetchEvilOrigin, http.StatusUnauthorized)

	// Omitted Sec-Fetch-Site AND omitted Origin on POST -> MUST reject 401 even with valid cookie
	rOmittedHeaders := newRespPost()
	rOmittedHeaders.AddCookie(sidCookie)
	assertStatus("valid-cookie-omitted-origin-and-sec-fetch-site-post", rOmittedHeaders, http.StatusUnauthorized)

	// Matching Origin + harvested tinkmind_sid without Sec-Fetch-Site -> 200 (intended web-session trade-off per SPEC §4.3.2)
	rCurlWithOrigin := newRespPost()
	rCurlWithOrigin.Header.Set("Origin", "https://www.tinkmind.com")
	rCurlWithOrigin.AddCookie(sidCookie)
	assertStatus("harvested-cookie-with-matching-origin-allowed-per-spec", rCurlWithOrigin, http.StatusOK)

	rOmittedHeadersGET := httptest.NewRequest(http.MethodGet, "/models", nil)
	rOmittedHeadersGET.Host = "www.tinkmind.com"
	rOmittedHeadersGET.Header.Set("X-Forwarded-Proto", "https")
	rOmittedHeadersGET.AddCookie(sidCookie)
	assertStatus("valid-cookie-omitted-origin-sec-fetch-referer-get", rOmittedHeadersGET, http.StatusUnauthorized)
}

func TestChallengerMalformedAPIKeysJSONObjectFailsClosed(t *testing.T) {
	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-challengerfail9988"
	cfg.AdminToken = "failclosed-tok"
	cfg.DataDir = t.TempDir()

	// Valid JSON syntax, wrong top-level type (object instead of array) -> MUST fail closed
	if err := os.WriteFile(filepath.Join(cfg.DataDir, "api_keys.json"), []byte(`{"unexpected":"object"}`), 0o600); err != nil {
		t.Fatal(err)
	}

	r := newTestRouter(t, cfg)

	for _, ep := range []struct {
		method string
		path   string
		body   string
	}{
		{http.MethodGet, "/models", ""},
		{http.MethodGet, "/v1/models", ""},
		{http.MethodPost, "/responses", `{"model":"TinkMind-1.3B","input":"hi"}`},
		{http.MethodPost, "/v1/responses", `{"model":"TinkMind-1.3B","input":"hi"}`},
	} {
		req := httptest.NewRequest(ep.method, ep.path, strings.NewReader(ep.body))
		if ep.body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("%s %s with object api_keys.json got %d, want 503: %s", ep.method, ep.path, rec.Code, rec.Body.String())
		}
	}

	conReq := httptest.NewRequest(http.MethodGet, cfg.ConsolePath+"/api/keys", nil)
	conReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	conRec := httptest.NewRecorder()
	r.ServeHTTP(conRec, conReq)
	if conRec.Code != http.StatusInternalServerError {
		t.Fatalf("console GET /api/keys with object api_keys.json got %d, want 500: %s", conRec.Code, conRec.Body.String())
	}
}

func TestChallengerGatewayCompatibilityProbes(t *testing.T) {
	var mu sync.Mutex
	var capturedPayloads []map[string]any
	var capturedPaths []string

	mockDeepSeek := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		capturedPaths = append(capturedPaths, r.URL.Path)
		mu.Unlock()

		if r.URL.Path != "/responses" && r.URL.Path != "/v1/responses" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		mu.Lock()
		capturedPayloads = append(capturedPayloads, body)
		mu.Unlock()

		stream, _ := body["stream"].(bool)
		if !stream {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"id": "resp_sync_1",
				"object": "response",
				"status": "completed",
				"output": [
					{"id": "rs_1", "type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "thinking"}]},
					{"id": "msg_1", "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "sync answer"}]}
				],
				"usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
			}`))
			return
		}

		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_st_1\",\"object\":\"response\",\"status\":\"in_progress\"}}\n\n")
		_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"rs_1\",\"type\":\"reasoning\"}}\n\n")
		_, _ = io.WriteString(w, "event: response.reasoning_text.delta\ndata: {\"type\":\"response.reasoning_text.delta\",\"item_id\":\"rs_1\",\"output_index\":0,\"delta\":\"step1\"}\n\n")
		_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"rs_1\",\"type\":\"reasoning\",\"content\":[{\"type\":\"reasoning_text\",\"text\":\"step1\"}]}}\n\n")
		_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[]}}\n\n")
		_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":1,\"content_index\":0,\"delta\":\"stream answer\"}\n\n")
		_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"stream answer\"}]}}\n\n")
		_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_st_1\",\"object\":\"response\",\"status\":\"completed\",\"usage\":{\"input_tokens\":12,\"output_tokens\":8,\"total_tokens\":20}}}\n\n")
	}))
	defer mockDeepSeek.Close()

	cfg := baseTestConfig()
	cfg.DataDir = t.TempDir()
	pStore, err := providers.NewStore(cfg.DataDir)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := pStore.Upsert(providers.ProviderInput{
		Name:          "DeepSeek",
		BaseURL:       mockDeepSeek.URL,
		APIKey:        "sk-ds-mock-1234",
		ModelID:       "deepseek-flash",
		ContextLength: 204800,
	}); err != nil {
		t.Fatal(err)
	}

	r := newTestRouter(t, cfg)
	sid := newTestWebSessionCookie(t, r)

	// 1. GET /models
	mRec := httptest.NewRecorder()
	r.ServeHTTP(mRec, attachTestWebSession(httptest.NewRequest(http.MethodGet, "/models", nil), sid))
	if mRec.Code != http.StatusOK || !strings.Contains(mRec.Body.String(), `"id":"deepseek-flash"`) {
		t.Fatalf("GET /models got %d: %s", mRec.Code, mRec.Body.String())
	}

	// 2. GET /models/deepseek-flash
	mOne := httptest.NewRecorder()
	r.ServeHTTP(mOne, attachTestWebSession(httptest.NewRequest(http.MethodGet, "/models/deepseek-flash", nil), sid))
	if mOne.Code != http.StatusOK || !strings.Contains(mOne.Body.String(), `"id":"deepseek-flash"`) {
		t.Fatalf("GET /models/deepseek-flash got %d: %s", mOne.Code, mOne.Body.String())
	}

	// 3. GET /models/nonexistent -> 404 model_not_found
	mMiss := httptest.NewRecorder()
	r.ServeHTTP(mMiss, attachTestWebSession(httptest.NewRequest(http.MethodGet, "/models/nonexistent", nil), sid))
	if mMiss.Code != http.StatusNotFound || !strings.Contains(mMiss.Body.String(), `"model_not_found"`) {
		t.Fatalf("GET /models/nonexistent got %d: %s", mMiss.Code, mMiss.Body.String())
	}

	// 4. OPTIONS /responses -> 204 CORS
	optRec := httptest.NewRecorder()
	r.ServeHTTP(optRec, httptest.NewRequest(http.MethodOptions, "/responses", nil))
	if optRec.Code != http.StatusNoContent || optRec.Header().Get("Access-Control-Allow-Origin") != "*" {
		t.Fatalf("OPTIONS /responses got %d hdr=%+v", optRec.Code, optRec.Header())
	}

	// 5. POST /v1/chat/completions and POST /chat/completions MUST return 404
	for _, legacyPath := range []string{"/v1/chat/completions", "/chat/completions"} {
		legReq := httptest.NewRequest(http.MethodPost, legacyPath, strings.NewReader(`{"model":"deepseek-flash","messages":[{"role":"user","content":"hi"}]}`))
		legReq.Header.Set("Content-Type", "application/json")
		legRec := httptest.NewRecorder()
		r.ServeHTTP(legRec, legReq)
		if legRec.Code != http.StatusNotFound {
			t.Fatalf("POST %s got %d, want 404", legacyPath, legRec.Code)
		}
	}

	// 6. POST /responses non-streaming with string input, tools, reasoning.effort=high, max_tokens
	syncBody := `{
		"model": "deepseek-flash",
		"input": "calculate 2+2",
		"tools": [{"type":"function","name":"calc","description":"math","parameters":{"type":"object"}}],
		"reasoning": {"effort": "high"},
		"max_tokens": 512,
		"stream": false
	}`
	syncReq := attachTestWebSession(httptest.NewRequest(http.MethodPost, "/responses", strings.NewReader(syncBody)), sid)
	syncReq.Header.Set("Content-Type", "application/json")
	syncRec := httptest.NewRecorder()
	r.ServeHTTP(syncRec, syncReq)
	if syncRec.Code != http.StatusOK || !strings.Contains(syncRec.Body.String(), `"output_text":"sync answer"`) {
		t.Fatalf("POST /responses sync got %d: %s", syncRec.Code, syncRec.Body.String())
	}

	// 7. POST /responses streaming with array input, nested tool, reasoning.effort=high, max_tokens
	streamBody := `{
		"model": "deepseek-flash",
		"input": [{"type":"message","role":"user","content":[{"type":"input_text","text":"hello array"}]}],
		"tools": [{"type":"function","function":{"name":"lookup","description":"find","parameters":{"type":"object"}}}],
		"reasoning": {"effort": "high"},
		"max_tokens": 256,
		"stream": true
	}`
	streamReq := attachTestWebSession(httptest.NewRequest(http.MethodPost, "/responses", strings.NewReader(streamBody)), sid)
	streamReq.Header.Set("Content-Type", "application/json")
	streamRec := httptest.NewRecorder()
	r.ServeHTTP(streamRec, streamReq)
	if streamRec.Code != http.StatusOK {
		t.Fatalf("POST /responses stream got %d: %s", streamRec.Code, streamRec.Body.String())
	}
	sse := streamRec.Body.String()
	for _, must := range []string{
		"event: response.created",
		"event: response.reasoning_text.delta",
		`"delta":"step1"`,
		"event: response.output_text.delta",
		`"delta":"stream answer"`,
		"event: response.completed",
		`"output_text":"stream answer"`,
	} {
		if !strings.Contains(sse, must) {
			t.Fatalf("POST /responses stream missing %q:\n%s", must, sse)
		}
	}

	// Verify forwarded payloads (reasoning, max_output_tokens, tools, no internal TinkMind fields)
	mu.Lock()
	defer mu.Unlock()
	if len(capturedPayloads) != 2 {
		t.Fatalf("expected 2 upstream payloads, got %d", len(capturedPayloads))
	}
	for i, p := range capturedPayloads {
		if p["max_output_tokens"] == nil {
			t.Fatalf("payload %d missing max_output_tokens: %+v", i, p)
		}
		reas, _ := p["reasoning"].(map[string]any)
		if reas == nil || reas["effort"] != "high" {
			t.Fatalf("payload %d missing reasoning.effort=high: %+v", i, p)
		}
		tools, _ := p["tools"].([]any)
		if len(tools) != 1 {
			t.Fatalf("payload %d missing flattened tools: %+v", i, p)
		}
		if _, leaked := p["enable_thinking"]; leaked {
			t.Fatalf("payload %d leaked internal enable_thinking to external provider", i)
		}
		if _, leaked := p["early_exit_threshold"]; leaked {
			t.Fatalf("payload %d leaked internal early_exit_threshold to external provider", i)
		}
	}
	if _, ok := capturedPayloads[1]["input"].([]any); !ok {
		t.Fatalf("expected array input preserved on second request, got %T", capturedPayloads[1]["input"])
	}
}

func TestChallengerConcurrencyAndConsoleInputProbes(t *testing.T) {
	mockUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"resp_conc","object":"response","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}]}`))
	}))
	defer mockUpstream.Close()

	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-concstress998877"
	cfg.AdminToken = "conc-admin-token"
	cfg.OpenAIBaseURL = mockUpstream.URL + "/v1"
	cfg.OpenAIModel = "TinkMind-1.3B"
	cfg.RateLimitRPS = 10000
	cfg.RateLimitBurst = 10000
	cfg.DataDir = t.TempDir()

	r := newTestRouter(t, cfg)

	// 1. Edge-case POST <ConsolePath>/api/keys payloads: empty body, >64-rune name, HTML/XSS chars
	emptyReq := httptest.NewRequest(http.MethodPost, cfg.ConsolePath+"/api/keys", nil)
	emptyReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	emptyRec := httptest.NewRecorder()
	r.ServeHTTP(emptyRec, emptyReq)
	if emptyRec.Code != http.StatusOK {
		t.Fatalf("empty POST /api/keys got %d: %s", emptyRec.Code, emptyRec.Body.String())
	}

	overBody, _ := json.Marshal(map[string]string{"name": "  " + strings.Repeat("测", 80) + "  "})
	overReq := httptest.NewRequest(http.MethodPost, cfg.ConsolePath+"/api/keys", strings.NewReader(string(overBody)))
	overReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	overReq.Header.Set("Content-Type", "application/json")
	overRec := httptest.NewRecorder()
	r.ServeHTTP(overRec, overReq)
	if overRec.Code != http.StatusOK {
		t.Fatalf("oversized name POST /api/keys got %d: %s", overRec.Code, overRec.Body.String())
	}
	var overOut struct {
		Key struct {
			ID   string `json:"id"`
			Name string `json:"name"`
		} `json:"key"`
	}
	_ = json.Unmarshal(overRec.Body.Bytes(), &overOut)
	if gotRunes := utf8.RuneCountInString(overOut.Key.Name); gotRunes != 64 {
		t.Fatalf("expected truncated 64 runes, got %d (%q)", gotRunes, overOut.Key.Name)
	}

	xssName := `<script>alert("xss")</script>&'`
	xssBody, _ := json.Marshal(map[string]string{"name": xssName})
	xssReq := httptest.NewRequest(http.MethodPost, cfg.ConsolePath+"/api/keys", strings.NewReader(string(xssBody)))
	xssReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	xssReq.Header.Set("Content-Type", "application/json")
	xssRec := httptest.NewRecorder()
	r.ServeHTTP(xssRec, xssReq)
	if xssRec.Code != http.StatusOK {
		t.Fatalf("xss name POST /api/keys got %d: %s", xssRec.Code, xssRec.Body.String())
	}

	// Verify console.html escapes title, createdStr, prefix, id through escapeHtml
	conHTMLRec := httptest.NewRecorder()
	r.ServeHTTP(conHTMLRec, httptest.NewRequest(http.MethodGet, cfg.ConsolePath, nil))
	conHTML := conHTMLRec.Body.String()
	for _, mustEscape := range []string{
		"escapeHtml(title)",
		"escapeHtml(createdStr)",
		"escapeHtml(prefix)",
		"escapeHtml(id)",
	} {
		if !strings.Contains(conHTML, mustEscape) {
			t.Fatalf("console.html missing XSS escaping %q", mustEscape)
		}
	}

	// Create a persistent anchor key so auth remains active throughout concurrent CRUD
	anchorReq := httptest.NewRequest(http.MethodPost, cfg.ConsolePath+"/api/keys", strings.NewReader(`{"name":"anchor"}`))
	anchorReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	anchorReq.Header.Set("Content-Type", "application/json")
	anchorRec := httptest.NewRecorder()
	r.ServeHTTP(anchorRec, anchorReq)
	var anchorOut struct {
		Key struct {
			Key string `json:"key"`
		} `json:"key"`
	}
	_ = json.Unmarshal(anchorRec.Body.Bytes(), &anchorOut)
	anchorSecret := anchorOut.Key.Key

	// 2. Concurrent HTTP stress: Create / List / Verify (via /models & /responses) / Delete
	const workers = 6
	const iters = 10
	var wg sync.WaitGroup
	var errCount int32
	errCh := make(chan string, workers*iters)

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(wid int) {
			defer wg.Done()
			for i := 0; i < iters; i++ {
				// Create key via HTTP
				cReq := httptest.NewRequest(http.MethodPost, cfg.ConsolePath+"/api/keys", strings.NewReader(fmt.Sprintf(`{"name":"w%d-%d"}`, wid, i)))
				cReq.Header.Set("X-Admin-Token", cfg.AdminToken)
				cReq.Header.Set("Content-Type", "application/json")
				cRec := httptest.NewRecorder()
				r.ServeHTTP(cRec, cReq)
				if cRec.Code != http.StatusOK {
					atomic.AddInt32(&errCount, 1)
					errCh <- fmt.Sprintf("create failed: %d %s", cRec.Code, cRec.Body.String())
					return
				}
				var kOut struct {
					Key struct {
						ID  string `json:"id"`
						Key string `json:"key"`
					} `json:"key"`
				}
				_ = json.Unmarshal(cRec.Body.Bytes(), &kOut)

				// Verify created key on POST /responses
				pReq := httptest.NewRequest(http.MethodPost, "/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"ping"}`))
				pReq.Header.Set("Content-Type", "application/json")
				pReq.Header.Set("Authorization", "Bearer "+kOut.Key.Key)
				pRec := httptest.NewRecorder()
				r.ServeHTTP(pRec, pReq)
				if pRec.Code != http.StatusOK {
					atomic.AddInt32(&errCount, 1)
					errCh <- fmt.Sprintf("post /responses with new key got %d: %s", pRec.Code, pRec.Body.String())
					return
				}

				// Verify anchor key on GET /models concurrently
				mReq := httptest.NewRequest(http.MethodGet, "/models", nil)
				mReq.Header.Set("X-API-Key", anchorSecret)
				mRec := httptest.NewRecorder()
				r.ServeHTTP(mRec, mReq)
				if mRec.Code != http.StatusOK {
					atomic.AddInt32(&errCount, 1)
					errCh <- fmt.Sprintf("get /models with anchor key got %d: %s", mRec.Code, mRec.Body.String())
					return
				}

				// List keys
				lReq := httptest.NewRequest(http.MethodGet, cfg.ConsolePath+"/api/keys", nil)
				lReq.Header.Set("X-Admin-Token", cfg.AdminToken)
				lRec := httptest.NewRecorder()
				r.ServeHTTP(lRec, lReq)
				if lRec.Code != http.StatusOK {
					atomic.AddInt32(&errCount, 1)
					errCh <- fmt.Sprintf("list keys got %d", lRec.Code)
					return
				}

				// Delete created key & verify immediate 401
				dReq := httptest.NewRequest(http.MethodDelete, cfg.ConsolePath+"/api/keys/"+kOut.Key.ID, nil)
				dReq.Header.Set("X-Admin-Token", cfg.AdminToken)
				dRec := httptest.NewRecorder()
				r.ServeHTTP(dRec, dReq)
				if dRec.Code != http.StatusOK {
					atomic.AddInt32(&errCount, 1)
					errCh <- fmt.Sprintf("delete key got %d: %s", dRec.Code, dRec.Body.String())
					return
				}

				revReq := httptest.NewRequest(http.MethodGet, "/models", nil)
				revReq.Header.Set("Authorization", "Bearer "+kOut.Key.Key)
				revRec := httptest.NewRecorder()
				r.ServeHTTP(revRec, revReq)
				if revRec.Code != http.StatusUnauthorized {
					atomic.AddInt32(&errCount, 1)
					errCh <- fmt.Sprintf("revoked key got %d, want 401", revRec.Code)
					return
				}
			}
		}(w)
	}

	wg.Wait()
	close(errCh)
	if atomic.LoadInt32(&errCount) > 0 {
		for msg := range errCh {
			t.Fatalf("concurrent probe error: %s", msg)
		}
	}
}
