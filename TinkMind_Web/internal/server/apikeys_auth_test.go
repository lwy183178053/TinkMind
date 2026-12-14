package server

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestOpenAICompatRoutesModelRetrieveAndMaxTokensFallback(t *testing.T) {
	var seenModelPaths []string
	var seenQueries []string
	var seenPayloads []map[string]any

	mockUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && (r.URL.Path == "/v1/models" || r.URL.Path == "/models"):
			seenModelPaths = append(seenModelPaths, r.URL.Path)
			seenQueries = append(seenQueries, r.URL.RawQuery)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"DeepSeek-Flash","object":"model","context_length":204800}]}`))
		case r.Method == http.MethodPost && r.URL.Path == "/v1/responses":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			seenPayloads = append(seenPayloads, body)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"resp_compat","object":"response","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockUpstream.Close()

	// 1. BackendURL parity: GET /models forwards as /v1/models, and /models/:model resolves case-insensitively
	cfgBackend := baseTestConfig()
	cfgBackend.BackendURL = mockUpstream.URL
	rBackend := newTestRouter(t, cfgBackend)
	sidBackend := newTestWebSessionCookie(t, rBackend)

	mReq := attachTestWebSession(httptest.NewRequest(http.MethodGet, "/models?limit=10", nil), sidBackend)
	mRec := httptest.NewRecorder()
	rBackend.ServeHTTP(mRec, mReq)
	if mRec.Code != http.StatusOK {
		t.Fatalf("GET /models with BackendURL got %d: %s", mRec.Code, mRec.Body.String())
	}
	if len(seenModelPaths) != 1 || seenModelPaths[0] != "/v1/models" || seenQueries[0] != "limit=10" {
		t.Fatalf("expected GET /models to forward to /v1/models?limit=10, got paths=%v queries=%v", seenModelPaths, seenQueries)
	}

	retReq := attachTestWebSession(httptest.NewRequest(http.MethodGet, "/models/deepseek-flash", nil), sidBackend)
	retRec := httptest.NewRecorder()
	rBackend.ServeHTTP(retRec, retReq)
	if retRec.Code != http.StatusOK || !strings.Contains(retRec.Body.String(), `"id":"DeepSeek-Flash"`) {
		t.Fatalf("GET /models/deepseek-flash got %d: %s", retRec.Code, retRec.Body.String())
	}

	missReq := attachTestWebSession(httptest.NewRequest(http.MethodGet, "/v1/models/no-such-model", nil), sidBackend)
	missRec := httptest.NewRecorder()
	rBackend.ServeHTTP(missRec, missReq)
	if missRec.Code != http.StatusNotFound {
		t.Fatalf("GET /v1/models/no-such-model got %d, want 404", missRec.Code)
	}
	var errResp struct {
		Error struct {
			Type  string `json:"type"`
			Param string `json:"param"`
			Code  string `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(missRec.Body.Bytes(), &errResp); err != nil {
		t.Fatal(err)
	}
	if errResp.Error.Type != "invalid_request_error" || errResp.Error.Param != "model" || errResp.Error.Code != "model_not_found" {
		t.Fatalf("unexpected model_not_found error JSON: %+v", errResp)
	}

	// 2. OpenAIBaseURL tier: /v1/models/:model + /models/:model + POST /responses + max_tokens fallback
	cfgOAI := baseTestConfig()
	cfgOAI.OpenAIBaseURL = mockUpstream.URL + "/v1"
	cfgOAI.OpenAIModel = "DeepSeek-Flash"
	rOAI := newTestRouter(t, cfgOAI)
	sidOAI := newTestWebSessionCookie(t, rOAI)

	for _, route := range []string{"/v1/models/deepseek-flash", "/models/DEEPSEEK-FLASH"} {
		req := attachTestWebSession(httptest.NewRequest(http.MethodGet, route, nil), sidOAI)
		rec := httptest.NewRecorder()
		rOAI.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("GET %s got %d: %s", route, rec.Code, rec.Body.String())
		}
		var mod map[string]any
		_ = json.Unmarshal(rec.Body.Bytes(), &mod)
		if mod["id"] != "DeepSeek-Flash" || mod["object"] != "model" || mod["owned_by"] != "tinkmind" || mod["source"] != "openai" {
			t.Fatalf("unexpected model retrieve payload for %s: %+v", route, mod)
		}
	}

	// max_tokens fallback populates max_output_tokens when max_output_tokens is nil
	resp1 := attachTestWebSession(httptest.NewRequest(http.MethodPost, "/responses", strings.NewReader(`{"model":"DeepSeek-Flash","input":"hi","max_tokens":321}`)), sidOAI)
	resp1.Header.Set("Content-Type", "application/json")
	rec1 := httptest.NewRecorder()
	rOAI.ServeHTTP(rec1, resp1)
	if rec1.Code != http.StatusOK {
		t.Fatalf("POST /responses with max_tokens got %d: %s", rec1.Code, rec1.Body.String())
	}
	if len(seenPayloads) != 1 || seenPayloads[0]["max_output_tokens"] != float64(321) {
		t.Fatalf("expected max_output_tokens=321 from max_tokens fallback, got %+v", seenPayloads)
	}

	// Explicit max_output_tokens takes precedence over max_tokens
	resp2 := attachTestWebSession(httptest.NewRequest(http.MethodPost, "/responses", strings.NewReader(`{"model":"DeepSeek-Flash","input":"hi","max_output_tokens":99,"max_tokens":321}`)), sidOAI)
	resp2.Header.Set("Content-Type", "application/json")
	rec2 := httptest.NewRecorder()
	rOAI.ServeHTTP(rec2, resp2)
	if rec2.Code != http.StatusOK || len(seenPayloads) != 2 || seenPayloads[1]["max_output_tokens"] != float64(99) {
		t.Fatalf("expected explicit max_output_tokens=99 to win, got %+v", seenPayloads)
	}
}

func TestFailClosedCorruptAPIKeyStore(t *testing.T) {
	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	cfg.AdminToken = "admin-corrupt-tok"
	cfg.DataDir = t.TempDir()

	if err := os.WriteFile(filepath.Join(cfg.DataDir, "api_keys.json"), []byte("{not-valid-json"), 0o600); err != nil {
		t.Fatal(err)
	}

	r := newTestRouter(t, cfg)

	for _, tc := range []struct {
		method string
		path   string
		body   string
	}{
		{http.MethodGet, "/v1/models", ""},
		{http.MethodGet, "/models", ""},
		{http.MethodGet, "/v1/models/TinkMind-1.3B", ""},
		{http.MethodGet, "/models/TinkMind-1.3B", ""},
		{http.MethodPost, "/v1/responses", `{"model":"TinkMind-1.3B","input":"hi"}`},
		{http.MethodPost, "/responses", `{"model":"TinkMind-1.3B","input":"hi"}`},
	} {
		req := httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body))
		if tc.body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("%s %s with corrupt api_keys.json got %d, want 503: %s", tc.method, tc.path, rec.Code, rec.Body.String())
		}
		if !strings.Contains(rec.Body.String(), `"api_key_store_unavailable"`) || !strings.Contains(rec.Body.String(), `"server_error"`) {
			t.Fatalf("unexpected 503 body: %s", rec.Body.String())
		}
	}

	for _, tc := range []struct {
		method string
		path   string
		body   string
	}{
		{http.MethodGet, cfg.ConsolePath + "/api/keys", ""},
		{http.MethodPost, cfg.ConsolePath + "/api/keys", `{"name":"x"}`},
		{http.MethodDelete, cfg.ConsolePath + "/api/keys/key_123", ""},
	} {
		req := httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body))
		req.Header.Set("X-Admin-Token", cfg.AdminToken)
		if tc.body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != http.StatusInternalServerError || !strings.Contains(rec.Body.String(), `"store_unavailable"`) {
			t.Fatalf("console %s %s with corrupt store got %d %s, want 500 store_unavailable", tc.method, tc.path, rec.Code, rec.Body.String())
		}
	}
}

func TestAPIKeyAuthCORSWebSessionAndRevocation(t *testing.T) {
	mockOAI := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/responses" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"resp_auth","object":"response","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"auth ok"}]}]}`))
	}))
	defer mockOAI.Close()

	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	cfg.AdminToken = "admin-auth-test-tok"
	cfg.OpenAIBaseURL = mockOAI.URL + "/v1"
	cfg.OpenAIModel = "TinkMind-1.3B"
	cfg.SessionTTL = 0 // Verify <= 0 defaults to 24h
	cfg.DataDir = t.TempDir()
	r := newTestRouter(t, cfg)

	// 1. 0 keys configured -> FAIL-CLOSED for ALL external requests (401 invalid_api_key),
	// while OPTIONS preflight (204) and same-origin signed web session (200) still work.
	for _, tc := range []struct {
		method string
		path   string
		body   string
	}{
		{http.MethodGet, "/models", ""},
		{http.MethodGet, "/v1/models", ""},
		{http.MethodGet, "/models/TinkMind-1.3B", ""},
		{http.MethodGet, "/v1/models/TinkMind-1.3B", ""},
		{http.MethodPost, "/responses", `{"model":"TinkMind-1.3B","input":"hi"}`},
		{http.MethodPost, "/v1/responses", `{"model":"TinkMind-1.3B","input":"hi"}`},
	} {
		req := httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body))
		if tc.body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != http.StatusUnauthorized || rec.Header().Get("WWW-Authenticate") != "Bearer" || !strings.Contains(rec.Body.String(), `"invalid_api_key"`) {
			t.Fatalf("0-key external %s %s got %d hdr=%q body=%s, want 401 invalid_api_key", tc.method, tc.path, rec.Code, rec.Header().Get("WWW-Authenticate"), rec.Body.String())
		}
	}
	fake0Bearer := httptest.NewRequest(http.MethodPost, "/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi"}`))
	fake0Bearer.Header.Set("Content-Type", "application/json")
	fake0Bearer.Header.Set("Authorization", "Bearer sk-tm-fake-when-zero-keys")
	fake0Rec := httptest.NewRecorder()
	r.ServeHTTP(fake0Rec, fake0Bearer)
	if fake0Rec.Code != http.StatusUnauthorized || !strings.Contains(fake0Rec.Body.String(), `"invalid_api_key"`) {
		t.Fatalf("0-key fake Bearer got %d: %s, want 401 invalid_api_key", fake0Rec.Code, fake0Rec.Body.String())
	}
	opt0Rec := httptest.NewRecorder()
	r.ServeHTTP(opt0Rec, httptest.NewRequest(http.MethodOptions, "/responses", nil))
	if opt0Rec.Code != http.StatusNoContent {
		t.Fatalf("0-key OPTIONS /responses got %d, want 204", opt0Rec.Code)
	}
	sid0 := newTestWebSessionCookie(t, r)
	web0Models := attachTestWebSession(httptest.NewRequest(http.MethodGet, "/v1/models", nil), sid0)
	web0ModelsRec := httptest.NewRecorder()
	r.ServeHTTP(web0ModelsRec, web0Models)
	if web0ModelsRec.Code != http.StatusOK {
		t.Fatalf("0-key same-origin web GET /v1/models got %d: %s", web0ModelsRec.Code, web0ModelsRec.Body.String())
	}
	web0Resp := attachTestWebSession(httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi"}`)), sid0)
	web0Resp.Header.Set("Content-Type", "application/json")
	web0RespRec := httptest.NewRecorder()
	r.ServeHTTP(web0RespRec, web0Resp)
	if web0RespRec.Code != http.StatusOK || !strings.Contains(web0RespRec.Body.String(), "auth ok") {
		t.Fatalf("0-key same-origin web POST /v1/responses got %d: %s", web0RespRec.Code, web0RespRec.Body.String())
	}

	// 2. Console /api/keys requires auth (401 missing, 403 bad)
	unauthKeys := httptest.NewRecorder()
	r.ServeHTTP(unauthKeys, httptest.NewRequest(http.MethodGet, cfg.ConsolePath+"/api/keys", nil))
	if unauthKeys.Code != http.StatusUnauthorized {
		t.Fatalf("unauthenticated console /api/keys got %d, want 401", unauthKeys.Code)
	}

	badKeys := httptest.NewRequest(http.MethodGet, cfg.ConsolePath+"/api/keys", nil)
	badKeys.Header.Set("X-Admin-Token", "wrong")
	badKeysRec := httptest.NewRecorder()
	r.ServeHTTP(badKeysRec, badKeys)
	if badKeysRec.Code != http.StatusForbidden {
		t.Fatalf("wrong token console /api/keys got %d, want 403", badKeysRec.Code)
	}

	// 3. Malformed JSON -> 400; empty body -> 200; named -> 200
	malReq := httptest.NewRequest(http.MethodPost, cfg.ConsolePath+"/api/keys", strings.NewReader("{bad"))
	malReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	malRec := httptest.NewRecorder()
	r.ServeHTTP(malRec, malReq)
	if malRec.Code != http.StatusBadRequest {
		t.Fatalf("malformed POST /api/keys got %d, want 400", malRec.Code)
	}

	createKey := func(body string) (string, string) {
		req := httptest.NewRequest(http.MethodPost, cfg.ConsolePath+"/api/keys", strings.NewReader(body))
		req.Header.Set("X-Admin-Token", cfg.AdminToken)
		if body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("POST /api/keys (%q) got %d: %s", body, rec.Code, rec.Body.String())
		}
		var out struct {
			Key struct {
				ID     string `json:"id"`
				Name   string `json:"name"`
				Key    string `json:"key"`
				Prefix string `json:"prefix"`
			} `json:"key"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
			t.Fatal(err)
		}
		if !strings.HasPrefix(out.Key.ID, "key_") || !strings.HasPrefix(out.Key.Key, "sk-tm-") {
			t.Fatalf("unexpected created key: %+v", out.Key)
		}
		return out.Key.ID, out.Key.Key
	}

	key1ID, key1Secret := createKey("")
	key2ID, key2Secret := createKey(`{"name":"WorkBuddy"}`)

	listReq := httptest.NewRequest(http.MethodGet, cfg.ConsolePath+"/api/keys", nil)
	listReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	listRec := httptest.NewRecorder()
	r.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK || !strings.Contains(listRec.Body.String(), key1ID) || !strings.Contains(listRec.Body.String(), `"name":"WorkBuddy"`) {
		t.Fatalf("GET /api/keys unexpected: %d %s", listRec.Code, listRec.Body.String())
	}

	// 4. OPTIONS preflight on all 6 OpenAI routes -> 204 with CORS headers even when >=1 keys exist
	for _, p := range []string{"/v1/models", "/models", "/v1/models/TinkMind-1.3B", "/models/TinkMind-1.3B", "/v1/responses", "/responses"} {
		optReq := httptest.NewRequest(http.MethodOptions, p, nil)
		optRec := httptest.NewRecorder()
		r.ServeHTTP(optRec, optReq)
		if optRec.Code != http.StatusNoContent {
			t.Fatalf("OPTIONS %s got %d, want 204", p, optRec.Code)
		}
		if optRec.Header().Get("Access-Control-Allow-Origin") != "*" ||
			!strings.Contains(optRec.Header().Get("Access-Control-Allow-Headers"), "X-API-Key") {
			t.Fatalf("OPTIONS %s missing CORS headers: %+v", p, optRec.Header())
		}
	}

	// 5. GET / issues valid signed tinkmind_sid cookie with Max-Age=86400 (SessionTTL <= 0 default)
	homeReq := httptest.NewRequest(http.MethodGet, "/", nil)
	homeReq.Header.Set("X-Forwarded-Proto", "https, http")
	homeRec := httptest.NewRecorder()
	r.ServeHTTP(homeRec, homeReq)
	if homeRec.Code != http.StatusOK {
		t.Fatalf("GET / status=%d", homeRec.Code)
	}
	var sidCookie *http.Cookie
	for _, ck := range homeRec.Result().Cookies() {
		if ck.Name == WebSessionCookieName {
			sidCookie = ck
		}
	}
	if sidCookie == nil || !sidCookie.HttpOnly || !sidCookie.Secure || sidCookie.MaxAge != 86400 || sidCookie.SameSite != http.SameSiteLaxMode {
		t.Fatalf("unexpected tinkmind_sid cookie on GET /: %+v", sidCookie)
	}
	secretSum := sha256.Sum256([]byte("tinkmind-sid-v1:" + cfg.AdminToken))
	if owner, ok := VerifyWebSessionCookie(sidCookie.Value, secretSum[:], time.Now().Add(23*time.Hour)); !ok || owner == "" {
		t.Fatalf("expected tinkmind_sid cookie to remain valid at +23h, got ok=%v owner=%q", ok, owner)
	}

	// Also verify /api/sessions emits signed tinkmind_sid cookie with 24h TTL when SessionTTL <= 0
	sessRec := httptest.NewRecorder()
	r.ServeHTTP(sessRec, httptest.NewRequest(http.MethodGet, "/api/sessions", nil))
	if sessRec.Code != http.StatusOK {
		t.Fatalf("GET /api/sessions got %d", sessRec.Code)
	}
	var apiSessCookie *http.Cookie
	for _, ck := range sessRec.Result().Cookies() {
		if ck.Name == WebSessionCookieName {
			apiSessCookie = ck
		}
	}
	if apiSessCookie == nil || apiSessCookie.MaxAge != 86400 || !apiSessCookie.HttpOnly {
		t.Fatalf("unexpected tinkmind_sid cookie on GET /api/sessions: %+v", apiSessCookie)
	}

	// 6. Reject missing, bad Bearer, non-Bearer, bad X-API-Key, dual-header mismatch, and spoofed cookie
	assert401 := func(label string, req *http.Request) {
		t.Helper()
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != http.StatusUnauthorized {
			t.Fatalf("%s got %d, want 401: %s", label, rec.Code, rec.Body.String())
		}
		if rec.Header().Get("WWW-Authenticate") != "Bearer" || !strings.Contains(rec.Body.String(), `"invalid_api_key"`) {
			t.Fatalf("%s missing WWW-Authenticate or invalid_api_key: hdr=%q body=%s", label, rec.Header().Get("WWW-Authenticate"), rec.Body.String())
		}
	}

	assert401("missing-auth-models", httptest.NewRequest(http.MethodGet, "/models", nil))
	assert401("missing-auth-responses", httptest.NewRequest(http.MethodPost, "/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi"}`)))

	badBearer := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	badBearer.Header.Set("Authorization", "Bearer sk-tm-wrong")
	assert401("bad-bearer", badBearer)

	basicHdr := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	basicHdr.Header.Set("Authorization", "Basic dXNlcjpwYXNz")
	assert401("non-bearer", basicHdr)

	badXKey := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	badXKey.Header.Set("X-API-Key", "sk-tm-wrong")
	assert401("bad-x-api-key", badXKey)

	// Dual-header mismatch (valid Authorization + invalid X-API-Key) + valid cookie -> MUST still 401
	dual1 := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi"}`))
	dual1.Header.Set("Authorization", "Bearer "+key1Secret)
	dual1.Header.Set("X-API-Key", "sk-tm-invalid")
	dual1.Header.Set("Origin", "https://www.tinkmind.com")
	dual1.Header.Set("X-Forwarded-Proto", "https")
	dual1.Host = "www.tinkmind.com"
	dual1.AddCookie(sidCookie)
	assert401("dual-valid-auth-bad-xkey", dual1)

	// Dual-header mismatch (invalid Authorization + valid X-API-Key) -> MUST 401
	dual2 := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi"}`))
	dual2.Header.Set("Authorization", "Bearer sk-tm-invalid")
	dual2.Header.Set("X-API-Key", key1Secret)
	assert401("dual-bad-auth-valid-xkey", dual2)

	// Spoofed cookie with valid Origin -> 401
	spoofReq := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi"}`))
	spoofReq.Host = "www.tinkmind.com"
	spoofReq.Header.Set("X-Forwarded-Proto", "https")
	spoofReq.Header.Set("Origin", "https://www.tinkmind.com")
	spoofReq.AddCookie(&http.Cookie{Name: WebSessionCookieName, Value: "v1.fakeowner.ffffffff.0000"})
	assert401("spoofed-cookie", spoofReq)

	// 7. Same-origin rules with valid signed tinkmind_sid cookie
	// Cross-site Sec-Fetch-Site -> 401 even if Origin matches
	crossSite := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi"}`))
	crossSite.Host = "www.tinkmind.com"
	crossSite.Header.Set("X-Forwarded-Proto", "https")
	crossSite.Header.Set("Sec-Fetch-Site", "cross-site")
	crossSite.Header.Set("Origin", "https://www.tinkmind.com")
	crossSite.AddCookie(sidCookie)
	assert401("cross-site-sec-fetch", crossSite)

	// Valid cookie alone without same-origin proof -> 401
	bareCookie := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi"}`))
	bareCookie.AddCookie(sidCookie)
	assert401("bare-cookie-no-origin", bareCookie)

	// POST with Referer ONLY (no Origin, no Sec-Fetch-Site) -> 401
	postRefOnly := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi"}`))
	postRefOnly.Host = "www.tinkmind.com"
	postRefOnly.Header.Set("X-Forwarded-Proto", "https")
	postRefOnly.Header.Set("Referer", "https://www.tinkmind.com/")
	postRefOnly.AddCookie(sidCookie)
	assert401("post-referer-only", postRefOnly)

	// GET with Referer scheme mismatch (http vs https) -> 401
	getRefSchemeMismatch := httptest.NewRequest(http.MethodGet, "/models", nil)
	getRefSchemeMismatch.Host = "www.tinkmind.com"
	getRefSchemeMismatch.Header.Set("X-Forwarded-Proto", "https")
	getRefSchemeMismatch.Header.Set("Referer", "http://www.tinkmind.com/")
	getRefSchemeMismatch.AddCookie(sidCookie)
	assert401("get-referer-scheme-mismatch", getRefSchemeMismatch)

	// GET with matching Referer scheme+host (via X-Forwarded-Host multi-value) -> 200
	getRefOK := httptest.NewRequest(http.MethodGet, "/models", nil)
	getRefOK.Host = "127.0.0.1:18090"
	getRefOK.Header.Set("X-Forwarded-Host", "www.tinkmind.com, proxy.internal")
	getRefOK.Header.Set("X-Forwarded-Proto", "https, http")
	getRefOK.Header.Set("Referer", "https://www.tinkmind.com/chat")
	getRefOK.AddCookie(sidCookie)
	getRefOKRec := httptest.NewRecorder()
	r.ServeHTTP(getRefOKRec, getRefOK)
	if getRefOKRec.Code != http.StatusOK {
		t.Fatalf("GET /models with same-origin Referer got %d: %s", getRefOKRec.Code, getRefOKRec.Body.String())
	}

	// Public web chat POST /v1/responses with signed tinkmind_sid + matching Origin (no API key) -> 200
	webChatReq := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hello"}`))
	webChatReq.Host = "www.tinkmind.com"
	webChatReq.Header.Set("Content-Type", "application/json")
	webChatReq.Header.Set("X-Forwarded-Proto", "https")
	webChatReq.Header.Set("Origin", "https://www.tinkmind.com")
	webChatReq.AddCookie(sidCookie)
	webChatRec := httptest.NewRecorder()
	r.ServeHTTP(webChatRec, webChatReq)
	if webChatRec.Code != http.StatusOK || !strings.Contains(webChatRec.Body.String(), "auth ok") {
		t.Fatalf("same-origin web chat POST /v1/responses got %d: %s", webChatRec.Code, webChatRec.Body.String())
	}

	// 8. Valid Bearer (case-insensitive) & X-API-Key -> 200
	okBearer := httptest.NewRequest(http.MethodPost, "/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi"}`))
	okBearer.Header.Set("Content-Type", "application/json")
	okBearer.Header.Set("Authorization", "bearer "+key1Secret)
	okBearerRec := httptest.NewRecorder()
	r.ServeHTTP(okBearerRec, okBearer)
	if okBearerRec.Code != http.StatusOK {
		t.Fatalf("valid Bearer POST /responses got %d: %s", okBearerRec.Code, okBearerRec.Body.String())
	}

	okXKey := httptest.NewRequest(http.MethodGet, "/models", nil)
	okXKey.Header.Set("X-API-Key", key2Secret)
	okXKeyRec := httptest.NewRecorder()
	r.ServeHTTP(okXKeyRec, okXKey)
	if okXKeyRec.Code != http.StatusOK {
		t.Fatalf("valid X-API-Key GET /models got %d: %s", okXKeyRec.Code, okXKeyRec.Body.String())
	}

	// 9. DELETE key1 -> immediate revocation (key2 remains active so auth stays enforced)
	delReq := httptest.NewRequest(http.MethodDelete, cfg.ConsolePath+"/api/keys/"+key1ID, nil)
	delReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	delRec := httptest.NewRecorder()
	r.ServeHTTP(delRec, delReq)
	if delRec.Code != http.StatusOK || !strings.Contains(delRec.Body.String(), `"deleted":true`) {
		t.Fatalf("DELETE /api/keys/%s got %d: %s", key1ID, delRec.Code, delRec.Body.String())
	}

	delAgain := httptest.NewRequest(http.MethodDelete, cfg.ConsolePath+"/api/keys/"+key1ID, nil)
	delAgain.Header.Set("X-Admin-Token", cfg.AdminToken)
	delAgainRec := httptest.NewRecorder()
	r.ServeHTTP(delAgainRec, delAgain)
	if delAgainRec.Code != http.StatusNotFound {
		t.Fatalf("second DELETE got %d, want 404", delAgainRec.Code)
	}

	revokedReq := httptest.NewRequest(http.MethodPost, "/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi"}`))
	revokedReq.Header.Set("Content-Type", "application/json")
	revokedReq.Header.Set("Authorization", "Bearer "+key1Secret)
	assert401("revoked-key1", revokedReq)

	// key2 still works
	stillOK := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	stillOK.Header.Set("Authorization", "Bearer "+key2Secret)
	stillOKRec := httptest.NewRecorder()
	r.ServeHTTP(stillOKRec, stillOK)
	if stillOKRec.Code != http.StatusOK {
		t.Fatalf("key2 after deleting key1 got %d", stillOKRec.Code)
	}

	// 10. Deleting last remaining key (count back to 0) MUST stay fail-closed for external callers,
	// while public same-origin web chat continues to work.
	delLastReq := httptest.NewRequest(http.MethodDelete, cfg.ConsolePath+"/api/keys/"+key2ID, nil)
	delLastReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	delLastRec := httptest.NewRecorder()
	r.ServeHTTP(delLastRec, delLastReq)
	if delLastRec.Code != http.StatusOK {
		t.Fatalf("DELETE last key got %d: %s", delLastRec.Code, delLastRec.Body.String())
	}

	assert401("zero-keys-again-no-auth", httptest.NewRequest(http.MethodGet, "/models", nil))
	revLastReq := httptest.NewRequest(http.MethodPost, "/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi"}`))
	revLastReq.Header.Set("Content-Type", "application/json")
	revLastReq.Header.Set("Authorization", "Bearer "+key2Secret)
	assert401("zero-keys-again-old-key2", revLastReq)

	webAfterDel := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"still web ok"}`))
	webAfterDel.Host = "www.tinkmind.com"
	webAfterDel.Header.Set("Content-Type", "application/json")
	webAfterDel.Header.Set("X-Forwarded-Proto", "https")
	webAfterDel.Header.Set("Origin", "https://www.tinkmind.com")
	webAfterDel.AddCookie(sidCookie)
	webAfterDelRec := httptest.NewRecorder()
	r.ServeHTTP(webAfterDelRec, webAfterDel)
	if webAfterDelRec.Code != http.StatusOK || !strings.Contains(webAfterDelRec.Body.String(), "auth ok") {
		t.Fatalf("web chat after deleting all keys got %d: %s", webAfterDelRec.Code, webAfterDelRec.Body.String())
	}
}

func TestSafeAPILoggerSkipsConsolePathAndRedactsSecrets(t *testing.T) {
	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-secretconsole998877"
	cfg.AdminToken = "super-secret-admin-tok"
	cfg.DataDir = t.TempDir()
	r := newTestRouter(t, cfg)

	var logBuf bytes.Buffer
	origOut := log.Writer()
	log.SetOutput(&logBuf)
	t.Cleanup(func() {
		log.SetOutput(origOut)
	})

	// 1. Console requests (HTML & API) must NOT be logged
	c1 := httptest.NewRequest(http.MethodGet, cfg.ConsolePath+"/", nil)
	r.ServeHTTP(httptest.NewRecorder(), c1)

	c2 := httptest.NewRequest(http.MethodGet, cfg.ConsolePath+"/api/keys?leak=console_query_secret", nil)
	c2.Header.Set("X-Admin-Token", cfg.AdminToken)
	r.ServeHTTP(httptest.NewRecorder(), c2)

	// 2. Public API request with sensitive query string, headers, and cookie -> rejected (401) and logs ONLY method, path, status, latency
	pubReq := httptest.NewRequest(http.MethodGet, "/v1/models?api_key=sk-tm-querystringsecret", nil)
	pubReq.Header.Set("Authorization", "Bearer sk-tm-headersecret")
	pubReq.Header.Set("X-API-Key", "sk-tm-xapikeysecret")
	pubReq.AddCookie(&http.Cookie{Name: WebSessionCookieName, Value: "v1.cookie_secret_val"})
	pubRec := httptest.NewRecorder()
	r.ServeHTTP(pubRec, pubReq)
	if pubRec.Code != http.StatusUnauthorized {
		t.Fatalf("GET /v1/models with invalid key status=%d, want 401", pubRec.Code)
	}

	// Also verify authenticated 200 request logs cleanly without leaking real key
	ckReq := httptest.NewRequest(http.MethodPost, cfg.ConsolePath+"/api/keys", strings.NewReader(`{"name":"logtest"}`))
	ckReq.Header.Set("Content-Type", "application/json")
	ckReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	ckRec := httptest.NewRecorder()
	r.ServeHTTP(ckRec, ckReq)
	var ckOut struct {
		Key struct {
			Key string `json:"key"`
		} `json:"key"`
	}
	_ = json.Unmarshal(ckRec.Body.Bytes(), &ckOut)

	okReq := httptest.NewRequest(http.MethodGet, "/v1/models?api_key=sk-tm-querystringsecret", nil)
	okReq.Header.Set("Authorization", "Bearer "+ckOut.Key.Key)
	okRec := httptest.NewRecorder()
	r.ServeHTTP(okRec, okReq)
	if okRec.Code != http.StatusOK {
		t.Fatalf("authenticated GET /v1/models status=%d", okRec.Code)
	}

	logged := logBuf.String()
	if !strings.Contains(logged, "GET /v1/models 401") || !strings.Contains(logged, "GET /v1/models 200") {
		t.Fatalf("expected sanitized public API log lines (401 & 200), got:\n%s", logged)
	}
	for _, forbidden := range []string{
		cfg.ConsolePath,
		"c-secretconsole998877",
		"console_query_secret",
		"sk-tm-querystringsecret",
		"api_key=",
		"sk-tm-headersecret",
		"sk-tm-xapikeysecret",
		"cookie_secret_val",
		ckOut.Key.Key,
		cfg.AdminToken,
	} {
		if strings.Contains(logged, forbidden) {
			t.Fatalf("safe API logger leaked %q in logs:\n%s", forbidden, logged)
		}
	}
}

func TestDedicatedAPIHostIsolation(t *testing.T) {
	mockOAI := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/responses" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"resp_host","object":"response","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"host ok"}]}]}`))
	}))
	defer mockOAI.Close()

	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-hostiso99887766"
	cfg.AdminToken = "host-iso-admin-tok"
	cfg.APIHost = "https://api.tinkmind.com/"
	cfg.OpenAIBaseURL = mockOAI.URL + "/v1"
	cfg.OpenAIModel = "TinkMind-1.3B"
	cfg.DataDir = t.TempDir()
	r := newTestRouter(t, cfg)

	// Create 1 valid API key
	ckReq := httptest.NewRequest(http.MethodPost, cfg.ConsolePath+"/api/keys", strings.NewReader(`{"name":"HostIso"}`))
	ckReq.Header.Set("Content-Type", "application/json")
	ckReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	ckRec := httptest.NewRecorder()
	r.ServeHTTP(ckRec, ckReq)
	if ckRec.Code != http.StatusOK {
		t.Fatalf("create key got %d: %s", ckRec.Code, ckRec.Body.String())
	}
	var ckOut struct {
		Key struct {
			Key string `json:"key"`
		} `json:"key"`
	}
	_ = json.Unmarshal(ckRec.Body.Bytes(), &ckOut)
	validKey := ckOut.Key.Key

	// Harvest valid tinkmind_sid on www.tinkmind.com
	homeReq := httptest.NewRequest(http.MethodGet, "/", nil)
	homeReq.Host = "www.tinkmind.com"
	homeReq.Header.Set("X-Forwarded-Proto", "https")
	homeRec := httptest.NewRecorder()
	r.ServeHTTP(homeRec, homeReq)
	var sidCookie *http.Cookie
	for _, ck := range homeRec.Result().Cookies() {
		if ck.Name == WebSessionCookieName {
			sidCookie = ck
		}
	}
	if sidCookie == nil {
		t.Fatal("expected tinkmind_sid cookie on GET /")
	}

	// 1. On www.tinkmind.com: ALL external API calls (even with valid API key!) -> 404 api_host_required
	for _, tc := range []struct {
		method string
		path   string
		body   string
		auth   string
	}{
		{http.MethodGet, "/v1/models", "", "Bearer " + validKey},
		{http.MethodGet, "/models", "", "Bearer " + validKey},
		{http.MethodGet, "/v1/models/TinkMind-1.3B", "", "Bearer " + validKey},
		{http.MethodPost, "/responses", `{"model":"TinkMind-1.3B","input":"hi"}`, "Bearer " + validKey},
		{http.MethodPost, "/v1/responses", `{"model":"TinkMind-1.3B","input":"hi"}`, "Bearer " + validKey},
		{http.MethodPost, "/v1/responses", `{"model":"TinkMind-1.3B","input":"hi"}`, ""},
		{http.MethodOptions, "/v1/responses", "", ""},
		{http.MethodGet, "/ws/worker", "", ""},
	} {
		req := httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body))
		req.Host = "www.tinkmind.com"
		req.Header.Set("X-Forwarded-Proto", "https")
		if tc.body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		if tc.auth != "" {
			req.Header.Set("Authorization", tc.auth)
		}
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != http.StatusNotFound || !strings.Contains(rec.Body.String(), `"api_host_required"`) {
			t.Fatalf("www.tinkmind.com %s %s (auth=%v) got %d %s, want 404 api_host_required", tc.method, tc.path, tc.auth != "", rec.Code, rec.Body.String())
		}
	}

	// 2. On www.tinkmind.com: same-origin browser web chat POST /v1/responses (no Authorization, valid tinkmind_sid) -> 200
	webReq := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"web chat"}`))
	webReq.Host = "www.tinkmind.com"
	webReq.Header.Set("Content-Type", "application/json")
	webReq.Header.Set("X-Forwarded-Proto", "https")
	webReq.Header.Set("Origin", "https://www.tinkmind.com")
	webReq.AddCookie(sidCookie)
	webRec := httptest.NewRecorder()
	r.ServeHTTP(webRec, webReq)
	if webRec.Code != http.StatusOK || !strings.Contains(webRec.Body.String(), "host ok") {
		t.Fatalf("www.tinkmind.com same-origin web chat got %d: %s", webRec.Code, webRec.Body.String())
	}

	// 3. On www.tinkmind.com: even with valid tinkmind_sid cookie, GET /v1/models and POST /responses -> 404 api_host_required
	for _, tc := range []struct {
		method string
		path   string
		body   string
	}{
		{http.MethodGet, "/v1/models", ""},
		{http.MethodPost, "/responses", `{"model":"TinkMind-1.3B","input":"hi"}`},
	} {
		req := httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body))
		req.Host = "www.tinkmind.com"
		req.Header.Set("X-Forwarded-Proto", "https")
		req.Header.Set("Sec-Fetch-Site", "same-origin")
		req.AddCookie(sidCookie)
		rec := httptest.NewRecorder()
		r.ServeHTTP(rec, req)
		if rec.Code != http.StatusNotFound || !strings.Contains(rec.Body.String(), `"api_host_required"`) {
			t.Fatalf("www.tinkmind.com cookie %s %s got %d %s, want 404 api_host_required", tc.method, tc.path, rec.Code, rec.Body.String())
		}
	}

	// 4. On api.tinkmind.com: valid API key -> 200; OPTIONS -> 204 CORS; missing key or web cookie -> 401 invalid_api_key
	apiOK := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"from api host"}`))
	apiOK.Host = "api.tinkmind.com"
	apiOK.Header.Set("Content-Type", "application/json")
	apiOK.Header.Set("Authorization", "Bearer "+validKey)
	apiOKRec := httptest.NewRecorder()
	r.ServeHTTP(apiOKRec, apiOK)
	if apiOKRec.Code != http.StatusOK || !strings.Contains(apiOKRec.Body.String(), "host ok") {
		t.Fatalf("api.tinkmind.com valid key POST /v1/responses got %d: %s", apiOKRec.Code, apiOKRec.Body.String())
	}

	apiMod := httptest.NewRequest(http.MethodGet, "/models", nil)
	apiMod.Host = "api.tinkmind.com"
	apiMod.Header.Set("X-API-Key", validKey)
	apiModRec := httptest.NewRecorder()
	r.ServeHTTP(apiModRec, apiMod)
	if apiModRec.Code != http.StatusOK {
		t.Fatalf("api.tinkmind.com valid X-API-Key GET /models got %d: %s", apiModRec.Code, apiModRec.Body.String())
	}

	apiOpt := httptest.NewRequest(http.MethodOptions, "/v1/responses", nil)
	apiOpt.Host = "api.tinkmind.com"
	apiOptRec := httptest.NewRecorder()
	r.ServeHTTP(apiOptRec, apiOpt)
	if apiOptRec.Code != http.StatusNoContent || apiOptRec.Header().Get("Access-Control-Allow-Origin") != "*" {
		t.Fatalf("api.tinkmind.com OPTIONS got %d hdr=%+v", apiOptRec.Code, apiOptRec.Header())
	}

	// Web cookie MUST NOT grant access on api.tinkmind.com
	apiCookie := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"cookie on api"}`))
	apiCookie.Host = "api.tinkmind.com"
	apiCookie.Header.Set("Content-Type", "application/json")
	apiCookie.Header.Set("X-Forwarded-Proto", "https")
	apiCookie.Header.Set("Origin", "https://api.tinkmind.com")
	apiCookie.Header.Set("Sec-Fetch-Site", "same-origin")
	apiCookie.AddCookie(sidCookie)
	apiCookieRec := httptest.NewRecorder()
	r.ServeHTTP(apiCookieRec, apiCookie)
	if apiCookieRec.Code != http.StatusUnauthorized || !strings.Contains(apiCookieRec.Body.String(), `"invalid_api_key"`) {
		t.Fatalf("api.tinkmind.com web cookie got %d %s, want 401 invalid_api_key", apiCookieRec.Code, apiCookieRec.Body.String())
	}

	// 5. Multi-domain parity: root & .cn web domains behave identically to www.tinkmind.com
	for _, webHost := range []string{"tinkmind.com", "www.tinkmind.com", "tinkmind.cn", "www.tinkmind.cn"} {
		hReq := httptest.NewRequest(http.MethodGet, "/", nil)
		hReq.Host = webHost
		hReq.Header.Set("X-Forwarded-Proto", "https")
		hRec := httptest.NewRecorder()
		r.ServeHTTP(hRec, hReq)
		if hRec.Code != http.StatusOK || !strings.Contains(hRec.Body.String(), `<meta name="description"`) {
			t.Fatalf("%s GET / got %d", webHost, hRec.Code)
		}
		var hostSid *http.Cookie
		for _, ck := range hRec.Result().Cookies() {
			if ck.Name == WebSessionCookieName {
				hostSid = ck
			}
		}
		if hostSid == nil || hostSid.Domain != "" {
			t.Fatalf("%s expected host-only %s cookie, got %+v", webHost, WebSessionCookieName, hostSid)
		}

		// Same-origin web chat succeeds on each domain
		chatReq := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"multi-domain"}`))
		chatReq.Host = webHost
		chatReq.Header.Set("Content-Type", "application/json")
		chatReq.Header.Set("X-Forwarded-Proto", "https")
		chatReq.Header.Set("Origin", "https://"+webHost)
		chatReq.AddCookie(hostSid)
		chatRec := httptest.NewRecorder()
		r.ServeHTTP(chatRec, chatReq)
		if chatRec.Code != http.StatusOK || !strings.Contains(chatRec.Body.String(), "host ok") {
			t.Fatalf("%s same-origin POST /v1/responses got %d: %s", webHost, chatRec.Code, chatRec.Body.String())
		}

		// External API key call on web domain is still rejected in favor of api.tinkmind.com
		extReq := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
		extReq.Host = webHost
		extReq.Header.Set("Authorization", "Bearer "+validKey)
		extRec := httptest.NewRecorder()
		r.ServeHTTP(extRec, extReq)
		if extRec.Code != http.StatusNotFound || !strings.Contains(extRec.Body.String(), `"api_host_required"`) {
			t.Fatalf("%s external API GET /v1/models got %d %s, want 404 api_host_required", webHost, extRec.Code, extRec.Body.String())
		}

		// Cross-domain Origin between .com and .cn MUST be rejected
		otherOrigin := "https://tinkmind.cn"
		if webHost == "tinkmind.cn" {
			otherOrigin = "https://www.tinkmind.com"
		}
		crossReq := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"cross-domain"}`))
		crossReq.Host = webHost
		crossReq.Header.Set("Content-Type", "application/json")
		crossReq.Header.Set("X-Forwarded-Proto", "https")
		crossReq.Header.Set("Origin", otherOrigin)
		crossReq.AddCookie(hostSid)
		crossRec := httptest.NewRecorder()
		r.ServeHTTP(crossRec, crossReq)
		if crossRec.Code != http.StatusNotFound || !strings.Contains(crossRec.Body.String(), `"api_host_required"`) {
			t.Fatalf("%s cross-domain Origin=%s got %d %s, want 404 api_host_required", webHost, otherOrigin, crossRec.Code, crossRec.Body.String())
		}

		// Hidden console auth + /api/tools works identically with host-only console cookie
		cAuthReq := httptest.NewRequest(http.MethodPost, cfg.ConsolePath+"/api/auth", strings.NewReader(`{"token":"`+cfg.AdminToken+`"}`))
		cAuthReq.Host = webHost
		cAuthReq.Header.Set("Content-Type", "application/json")
		cAuthReq.Header.Set("X-Forwarded-Proto", "https")
		cAuthRec := httptest.NewRecorder()
		r.ServeHTTP(cAuthRec, cAuthReq)
		if cAuthRec.Code != http.StatusOK {
			t.Fatalf("%s console auth got %d: %s", webHost, cAuthRec.Code, cAuthRec.Body.String())
		}
		var consoleCk *http.Cookie
		for _, ck := range cAuthRec.Result().Cookies() {
			if ck.Name == ConsoleCookieName {
				consoleCk = ck
			}
		}
		if consoleCk == nil || consoleCk.Domain != "" || !consoleCk.Secure || !consoleCk.HttpOnly {
			t.Fatalf("%s expected host-only Secure HttpOnly %s cookie, got %+v", webHost, ConsoleCookieName, consoleCk)
		}
		cToolsReq := httptest.NewRequest(http.MethodGet, cfg.ConsolePath+"/api/tools", nil)
		cToolsReq.Host = webHost
		cToolsReq.Header.Set("X-Forwarded-Proto", "https")
		cToolsReq.AddCookie(consoleCk)
		cToolsRec := httptest.NewRecorder()
		r.ServeHTTP(cToolsRec, cToolsReq)
		if cToolsRec.Code != http.StatusOK || !strings.Contains(cToolsRec.Body.String(), `"web_search"`) {
			t.Fatalf("%s console /api/tools got %d: %s", webHost, cToolsRec.Code, cToolsRec.Body.String())
		}
	}
}
