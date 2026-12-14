package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/cookiejar"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

func TestWorkBuddyAcceptanceAndPublicWebChatCoexistence(t *testing.T) {
	var (
		mu              sync.Mutex
		upstreamPayload map[string]any
	)

	mockUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"deepseek-flash","object":"model","context_length":204800}]}`))
		case r.Method == http.MethodPost && r.URL.Path == "/v1/responses":
			var body map[string]any
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			mu.Lock()
			upstreamPayload = body
			mu.Unlock()

			if stream, _ := body["stream"].(bool); stream {
				w.Header().Set("Content-Type", "text/event-stream")
				w.WriteHeader(http.StatusOK)
				events := []string{
					"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_up\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"deepseek-flash\"}}\n\n",
					"event: response.reasoning_text.delta\ndata: {\"type\":\"response.reasoning_text.delta\",\"item_id\":\"rs_1\",\"output_index\":0,\"delta\":\"thinking...\"}\n\n",
					"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":1,\"delta\":\"hello from deepseek-flash\"}\n\n",
					"event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"hello from deepseek-flash\"}]}}\n\n",
					"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_up\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"deepseek-flash\",\"output\":[{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"hello from deepseek-flash\"}]}],\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15}}}\n\n",
					"data: [DONE]\n\n",
				}
				for _, ev := range events {
					_, _ = io.WriteString(w, ev)
				}
				return
			}

			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"resp_web","object":"response","status":"completed","model":"deepseek-flash","output":[{"id":"msg_web","type":"message","role":"assistant","content":[{"type":"output_text","text":"web chat ok"}]}],"usage":{"input_tokens":4,"output_tokens":3,"total_tokens":7}}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockUpstream.Close()

	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-workbuddygate9876543"
	cfg.AdminToken = "gate-admin-token-check"
	cfg.DataDir = t.TempDir()
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()

	// 1. Admin logs into hidden console, configures deepseek-flash provider, and creates two API keys.
	adminJar, _ := cookiejar.New(nil)
	adminClient := &http.Client{Jar: adminJar}

	authResp, err := adminClient.Post(srv.URL+cfg.ConsolePath+"/api/auth", "application/json", strings.NewReader(`{"token":"`+cfg.AdminToken+`"}`))
	if err != nil {
		t.Fatal(err)
	}
	authResp.Body.Close()
	if authResp.StatusCode != http.StatusOK {
		t.Fatalf("console auth status=%d, want 200", authResp.StatusCode)
	}

	provBody := `{"name":"DeepSeek","base_url":"` + mockUpstream.URL + `/v1","api_key":"sk-upstream-secret","model_id":"deepseek-flash","context_length":204800}`
	provResp, err := adminClient.Post(srv.URL+cfg.ConsolePath+"/api/providers", "application/json", strings.NewReader(provBody))
	if err != nil {
		t.Fatal(err)
	}
	provResp.Body.Close()
	if provResp.StatusCode != http.StatusOK {
		t.Fatalf("create provider status=%d, want 200", provResp.StatusCode)
	}

	createKey := func(name string) (string, string) {
		t.Helper()
		resp, err := adminClient.Post(srv.URL+cfg.ConsolePath+"/api/keys", "application/json", strings.NewReader(`{"name":"`+name+`"}`))
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("create key %q status=%d body=%s", name, resp.StatusCode, string(raw))
		}
		var out struct {
			Key struct {
				ID  string `json:"id"`
				Key string `json:"key"`
			} `json:"key"`
		}
		if err := json.Unmarshal(raw, &out); err != nil {
			t.Fatal(err)
		}
		return out.Key.ID, out.Key.Key
	}

	// 1b. BEFORE creating any API key (0 keys configured): external WorkBuddy client MUST still be rejected (401),
	// while public web chat (GET / -> tinkmind_sid + Origin) MUST succeed (200).
	extClient := &http.Client{}
	for _, tc := range []struct {
		method string
		path   string
		body   string
		auth   string
	}{
		{http.MethodGet, "/models", "", ""},
		{http.MethodGet, "/v1/models", "", "Bearer sk-tm-nonexistent"},
		{http.MethodPost, "/responses", `{"model":"deepseek-flash","input":"ping","stream":true}`, ""},
		{http.MethodPost, "/v1/responses", `{"model":"deepseek-flash","input":"ping","stream":false}`, "Bearer sk-tm-nonexistent"},
	} {
		var rdr io.Reader
		if tc.body != "" {
			rdr = strings.NewReader(tc.body)
		}
		req, _ := http.NewRequest(tc.method, srv.URL+tc.path, rdr)
		if tc.body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		if tc.auth != "" {
			req.Header.Set("Authorization", tc.auth)
		}
		resp, err := extClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusUnauthorized || !strings.Contains(string(raw), `"invalid_api_key"`) {
			t.Fatalf("0-key external %s %s got %d %s, want 401 invalid_api_key", tc.method, tc.path, resp.StatusCode, string(raw))
		}
	}
	zeroKeyBrowserJar, _ := cookiejar.New(nil)
	zeroKeyBrowser := &http.Client{Jar: zeroKeyBrowserJar}
	zHome, err := zeroKeyBrowser.Get(srv.URL + "/")
	if err != nil {
		t.Fatal(err)
	}
	zHome.Body.Close()
	zWebReq, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/responses", strings.NewReader(`{"model":"deepseek-flash","input":"hi zero key web"}`))
	zWebReq.Header.Set("Content-Type", "application/json")
	zWebReq.Header.Set("Origin", srv.URL)
	zWebResp, err := zeroKeyBrowser.Do(zWebReq)
	if err != nil {
		t.Fatal(err)
	}
	zWebRaw, _ := io.ReadAll(zWebResp.Body)
	zWebResp.Body.Close()
	if zWebResp.StatusCode != http.StatusOK || !strings.Contains(string(zWebRaw), "web chat ok") {
		t.Fatalf("0-key public web chat POST /v1/responses got %d: %s", zWebResp.StatusCode, string(zWebRaw))
	}

	wbKeyID, wbKeySecret := createKey("WorkBuddy")
	backupKeyID, backupKeySecret := createKey("Backup")

	// 2. External WorkBuddy client (base URL without /v1) WITHOUT API key -> 401 invalid_api_key.
	for _, tc := range []struct {
		method string
		path   string
		body   string
	}{
		{http.MethodGet, "/models", ""},
		{http.MethodGet, "/models/deepseek-flash", ""},
		{http.MethodPost, "/responses", `{"model":"deepseek-flash","input":"ping","stream":true}`},
	} {
		var rdr io.Reader
		if tc.body != "" {
			rdr = strings.NewReader(tc.body)
		}
		req, _ := http.NewRequest(tc.method, srv.URL+tc.path, rdr)
		if tc.body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		resp, err := extClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusUnauthorized || !strings.Contains(string(raw), `"invalid_api_key"`) {
			t.Fatalf("unauthenticated %s %s got %d %s, want 401 invalid_api_key", tc.method, tc.path, resp.StatusCode, string(raw))
		}
	}

	// 3. External WorkBuddy flow WITH Bearer sk-tm-... key.
	// 3a. GET /models
	modelsReq, _ := http.NewRequest(http.MethodGet, srv.URL+"/models", nil)
	modelsReq.Header.Set("Authorization", "Bearer "+wbKeySecret)
	modelsResp, err := extClient.Do(modelsReq)
	if err != nil {
		t.Fatal(err)
	}
	modelsRaw, _ := io.ReadAll(modelsResp.Body)
	modelsResp.Body.Close()
	if modelsResp.StatusCode != http.StatusOK || !strings.Contains(string(modelsRaw), `"deepseek-flash"`) {
		t.Fatalf("GET /models with Bearer got %d %s", modelsResp.StatusCode, string(modelsRaw))
	}

	// 3b. GET /models/deepseek-flash
	modelGetReq, _ := http.NewRequest(http.MethodGet, srv.URL+"/models/deepseek-flash", nil)
	modelGetReq.Header.Set("Authorization", "Bearer "+wbKeySecret)
	modelGetResp, err := extClient.Do(modelGetReq)
	if err != nil {
		t.Fatal(err)
	}
	modelGetRaw, _ := io.ReadAll(modelGetResp.Body)
	modelGetResp.Body.Close()
	if modelGetResp.StatusCode != http.StatusOK || !strings.Contains(string(modelGetRaw), `"id":"deepseek-flash"`) {
		t.Fatalf("GET /models/deepseek-flash got %d %s", modelGetResp.StatusCode, string(modelGetRaw))
	}

	// 3c. POST /responses with stream: true, reasoning.effort: "high", max_tokens, and tools.
	wbPayload := `{
		"model": "deepseek-flash",
		"input": "check weather",
		"stream": true,
		"reasoning": {"effort": "high"},
		"max_tokens": 512,
		"tools": [{
			"type": "function",
			"name": "get_weather",
			"description": "Get weather",
			"parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
		}]
	}`
	respReq, _ := http.NewRequest(http.MethodPost, srv.URL+"/responses", strings.NewReader(wbPayload))
	respReq.Header.Set("Authorization", "Bearer "+wbKeySecret)
	respReq.Header.Set("Content-Type", "application/json")
	respReq.Header.Set("Accept", "text/event-stream")
	streamResp, err := extClient.Do(respReq)
	if err != nil {
		t.Fatal(err)
	}
	streamBytes, _ := io.ReadAll(streamResp.Body)
	streamResp.Body.Close()
	streamText := string(streamBytes)
	if streamResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /responses stream got %d: %s", streamResp.StatusCode, streamText)
	}
	if !strings.Contains(streamResp.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("expected text/event-stream Content-Type, got %q", streamResp.Header.Get("Content-Type"))
	}
	for _, wantSSE := range []string{
		"response.created",
		"response.reasoning_text.delta",
		"response.output_text.delta",
		"hello from deepseek-flash",
		"response.completed",
	} {
		if !strings.Contains(streamText, wantSSE) {
			t.Fatalf("WorkBuddy SSE stream missing %q:\n%s", wantSSE, streamText)
		}
	}

	mu.Lock()
	gotUp := upstreamPayload
	mu.Unlock()
	if gotUp == nil {
		t.Fatalf("expected upstream payload to be recorded")
	}
	if gotUp["max_output_tokens"] != float64(512) {
		t.Fatalf("expected max_output_tokens=512 from max_tokens, got %v", gotUp["max_output_tokens"])
	}
	if reas, _ := gotUp["reasoning"].(map[string]any); reas == nil || reas["effort"] != "high" {
		t.Fatalf("expected upstream reasoning.effort=high, got %#v", gotUp["reasoning"])
	}
	if tools, _ := gotUp["tools"].([]any); len(tools) != 1 {
		t.Fatalf("expected 1 tool forwarded to upstream, got %#v", gotUp["tools"])
	}

	// 4. Public web chat user WITHOUT API key: GET / -> tinkmind_sid cookie -> POST /v1/responses -> 200.
	browserJar, _ := cookiejar.New(nil)
	browserClient := &http.Client{Jar: browserJar}

	homeResp, err := browserClient.Get(srv.URL + "/")
	if err != nil {
		t.Fatal(err)
	}
	homeResp.Body.Close()
	if homeResp.StatusCode != http.StatusOK {
		t.Fatalf("GET / got %d", homeResp.StatusCode)
	}
	var hasSID bool
	for _, ck := range homeResp.Cookies() {
		if ck.Name == WebSessionCookieName && ck.HttpOnly && ck.Value != "" {
			hasSID = true
		}
	}
	if !hasSID {
		t.Fatalf("GET / did not issue HttpOnly %s cookie", WebSessionCookieName)
	}

	webReq, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/responses", strings.NewReader(`{"model":"deepseek-flash","input":"hi web"}`))
	webReq.Header.Set("Content-Type", "application/json")
	webReq.Header.Set("Origin", srv.URL)
	webResp, err := browserClient.Do(webReq)
	if err != nil {
		t.Fatal(err)
	}
	webRaw, _ := io.ReadAll(webResp.Body)
	webResp.Body.Close()
	if webResp.StatusCode != http.StatusOK || !strings.Contains(string(webRaw), "web chat ok") {
		t.Fatalf("public web chat POST /v1/responses got %d: %s", webResp.StatusCode, string(webRaw))
	}

	// 5. Delete WorkBuddy key -> immediate revocation (401), while Backup key continues working (200).
	delReq, _ := http.NewRequest(http.MethodDelete, srv.URL+cfg.ConsolePath+"/api/keys/"+wbKeyID, nil)
	delResp, err := adminClient.Do(delReq)
	if err != nil {
		t.Fatal(err)
	}
	delResp.Body.Close()
	if delResp.StatusCode != http.StatusOK {
		t.Fatalf("DELETE /api/keys/%s got %d", wbKeyID, delResp.StatusCode)
	}

	revokedReq, _ := http.NewRequest(http.MethodGet, srv.URL+"/models", nil)
	revokedReq.Header.Set("Authorization", "Bearer "+wbKeySecret)
	revokedResp, err := extClient.Do(revokedReq)
	if err != nil {
		t.Fatal(err)
	}
	revokedResp.Body.Close()
	if revokedResp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("deleted WorkBuddy key got %d, want 401", revokedResp.StatusCode)
	}

	backupReq, _ := http.NewRequest(http.MethodGet, srv.URL+"/models", nil)
	backupReq.Header.Set("Authorization", "Bearer "+backupKeySecret)
	backupResp, err := extClient.Do(backupReq)
	if err != nil {
		t.Fatal(err)
	}
	backupResp.Body.Close()
	if backupResp.StatusCode != http.StatusOK {
		t.Fatalf("remaining Backup key got %d, want 200", backupResp.StatusCode)
	}

	// 6. Delete Backup key too (back to 0 keys) -> external calls MUST remain 401 while public web chat still works.
	delBackupReq, _ := http.NewRequest(http.MethodDelete, srv.URL+cfg.ConsolePath+"/api/keys/"+backupKeyID, nil)
	delBackupResp, err := adminClient.Do(delBackupReq)
	if err != nil {
		t.Fatal(err)
	}
	delBackupResp.Body.Close()
	if delBackupResp.StatusCode != http.StatusOK {
		t.Fatalf("DELETE backup key got %d", delBackupResp.StatusCode)
	}

	afterZeroReq, _ := http.NewRequest(http.MethodGet, srv.URL+"/models", nil)
	afterZeroResp, err := extClient.Do(afterZeroReq)
	if err != nil {
		t.Fatal(err)
	}
	afterZeroResp.Body.Close()
	if afterZeroResp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("external GET /models after deleting all keys got %d, want 401", afterZeroResp.StatusCode)
	}

	webAfterZeroReq, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/responses", strings.NewReader(`{"model":"deepseek-flash","input":"still ok"}`))
	webAfterZeroReq.Header.Set("Content-Type", "application/json")
	webAfterZeroReq.Header.Set("Origin", srv.URL)
	webAfterZeroResp, err := browserClient.Do(webAfterZeroReq)
	if err != nil {
		t.Fatal(err)
	}
	webAfterZeroResp.Body.Close()
	if webAfterZeroResp.StatusCode != http.StatusOK {
		t.Fatalf("public web chat after deleting all keys got %d, want 200", webAfterZeroResp.StatusCode)
	}
}
