package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"tinkmind_web/internal/proxy"
	"tinkmind_web/internal/relay"
)

func TestRelayResponsesDefaultsEnableThinkingTrue(t *testing.T) {
	cfg := baseTestConfig()
	cfg.WorkerToken = "relay-think-default-tok"
	cfg.WorkerHeartbeatTimeout = 30 * time.Second
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()
	webClient := newTestWebClient(t, srv.URL)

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
			if req.Type != "responses_req" {
				continue
			}
			reqCh <- req
			_ = conn.WriteJSON(relay.WorkerFrame{
				Type:      "responses_done",
				RequestID: req.RequestID,
				Response:  map[string]any{"id": "resp_ok", "object": "response", "status": "completed", "output_text": "ok"},
			})
			return
		}
	}()

	// Omit enable_thinking from JSON payload
	resp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi","stream":true}`))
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

func TestOpenResponsesUpstreamReasoningAndFallbackRetry(t *testing.T) {
	var seenEfforts []any
	rejectUnsupported := false
	mockExt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.URL.Path != "/v1/responses" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		var payload map[string]any
		_ = json.NewDecoder(req.Body).Decode(&payload)
		if rMap, ok := payload["reasoning"].(map[string]any); ok && rMap != nil {
			seenEfforts = append(seenEfforts, rMap["effort"])
		} else {
			seenEfforts = append(seenEfforts, nil)
		}
		if rejectUnsupported && payload["reasoning"] != nil {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"Unknown parameter: 'reasoning' is unsupported"}}`))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"delta\":\"effort-ok\"}\n\n")
		_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"status\":\"completed\",\"output_text\":\"effort-ok\"}}\n\n")
	}))
	defer mockExt.Close()

	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	cfg.AdminToken = "admin-effort-tok"
	cfg.DataDir = t.TempDir()
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()
	webClient := newTestWebClient(t, srv.URL)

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

	// 1. Verify low / medium / high reasoning.effort values are forwarded
	for _, eff := range []string{"low", "medium", "high"} {
		resp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"ext-effort","input":"hi","reasoning":{"effort":"`+eff+`"},"stream":true}`))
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

	// 2. Upstream rejects reasoning with 400 -> transparent single retry without reasoning returns 200 SSE cleanly
	seenEfforts = nil
	rejectUnsupported = true
	resp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"ext-effort","input":"retry me","reasoning":{"effort":"high"},"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	sse := string(body)
	if resp.StatusCode != http.StatusOK || !strings.Contains(sse, "effort-ok") || !strings.Contains(sse, "event: response.completed") || strings.Contains(sse, "response.failed") {
		t.Fatalf("expected clean 200 SSE after retry without reasoning, got %d:\n%s", resp.StatusCode, sse)
	}
	if len(seenEfforts) != 2 || seenEfforts[0] != "high" || seenEfforts[1] != nil {
		t.Fatalf("expected [high, <omitted>] on fallback retry, got %+v", seenEfforts)
	}
}

func TestEarlyExitThresholdResolutionAndExternalIsolation(t *testing.T) {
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

	// 2. Relay /v1/responses resolves EarlyExitThreshold while external OpenAI never receives internal MyLLM fields
	var seenOpenAIPayloads []map[string]any
	mockExt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.URL.Path != "/v1/responses" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		var payload map[string]any
		_ = json.NewDecoder(req.Body).Decode(&payload)
		seenOpenAIPayloads = append(seenOpenAIPayloads, payload)
		if stream, _ := payload["stream"].(bool); !stream {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"resp_oai","object":"response","status":"completed","output_text":"oai-sync-ok"}`))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m1\",\"output_index\":0,\"delta\":\"oai-stream-ok\"}\n\n")
		_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r_oai\",\"object\":\"response\",\"status\":\"completed\"}}\n\n")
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
	webClient := newTestWebClient(t, srv.URL)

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

	const totalRelayReqs = 7
	capturedRelay := make(chan relay.HubFrame, totalRelayReqs)
	go func() {
		for i := 0; i < totalRelayReqs; i++ {
			var req relay.HubFrame
			if err := conn.ReadJSON(&req); err != nil {
				return
			}
			if req.Type != "responses_req" {
				i--
				continue
			}
			capturedRelay <- req
			_ = conn.WriteJSON(relay.WorkerFrame{
				Type:      "responses_done",
				RequestID: req.RequestID,
				Response:  map[string]any{"id": "resp_r", "object": "response", "status": "completed", "output_text": "relay-ok"},
			})
		}
	}()

	cases := []struct {
		effort string
	}{
		{"low"},
		{"medium"},
		{"high"},
	}

	for _, tc := range cases {
		// Relay stream
		resp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi","reasoning":{"effort":"`+tc.effort+`"},"stream":true}`))
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.ReadAll(resp.Body)
		resp.Body.Close()

		// Relay non-stream
		oaiResp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi","reasoning":{"effort":"`+tc.effort+`"},"stream":false}`))
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.ReadAll(oaiResp.Body)
		oaiResp.Body.Close()

		// External provider stream & sync (including internal fields that MUST be stripped)
		extStreamResp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"ext-oai","input":"hi","reasoning":{"effort":"`+tc.effort+`"},"enable_thinking":true,"early_exit_threshold":0.92,"repetition_penalty":1.1,"top_k":20,"no_repeat_ngram_size":3,"frequency_penalty":0.4,"stream":true}`))
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.ReadAll(extStreamResp.Body)
		extStreamResp.Body.Close()

		extSyncResp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"ext-oai","input":"hi","reasoning":{"effort":"`+tc.effort+`"},"enable_thinking":false,"early_exit_threshold":0.78,"repetition_penalty":1.1,"top_k":20,"no_repeat_ngram_size":3,"frequency_penalty":0.4,"stream":false}`))
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.ReadAll(extSyncResp.Body)
		extSyncResp.Body.Close()
	}

	// Explicit override on relay
	ovResp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi","reasoning":{"effort":"low"},"early_exit_threshold":0.66,"stream":true}`))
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

	// Verify all 6 external OpenAI requests had reasoning.effort ONLY and NO internal MyLLM fields
	if len(seenOpenAIPayloads) != 6 {
		t.Fatalf("expected 6 OpenAI upstream payloads, got %d", len(seenOpenAIPayloads))
	}
	wantOAIEfforts := []string{"low", "low", "medium", "medium", "high", "high"}
	for i, p := range seenOpenAIPayloads {
		rMap, _ := p["reasoning"].(map[string]any)
		if rMap == nil || rMap["effort"] != wantOAIEfforts[i] {
			t.Fatalf("OpenAI payload[%d] reasoning = %v, want effort %q", i, p["reasoning"], wantOAIEfforts[i])
		}
		for _, forbidden := range []string{"early_exit_threshold", "enable_thinking", "repetition_penalty", "top_k", "no_repeat_ngram_size", "frequency_penalty"} {
			if _, has := p[forbidden]; has {
				t.Fatalf("OpenAI payload[%d] must NEVER include %q, got %+v", i, forbidden, p)
			}
		}
	}

	// 3. MyLLM proxy mode injects early_exit_threshold when omitted and preserves explicit overrides
	var seenMyLLMPayloads []map[string]any
	mockPy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Path {
		case "/api/health":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok","model_name":"TinkMind-1.3B","model_loaded":true}`))
		case "/v1/responses":
			var payload map[string]any
			_ = json.NewDecoder(req.Body).Decode(&payload)
			seenMyLLMPayloads = append(seenMyLLMPayloads, payload)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r_py\",\"object\":\"response\",\"status\":\"completed\",\"output_text\":\"ok\"}}\n\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockPy.Close()

	myLLMCfg := baseTestConfig()
	myLLMCfg.BackendURL = mockPy.URL
	rMyLLM := newTestRouter(t, myLLMCfg)
	sidMyLLM := newTestWebSessionCookie(t, rMyLLM)
	for _, body := range []string{
		`{"input":"hi","reasoning":{"effort":"low"},"stream":true}`,
		`{"input":"hi","reasoning":{"effort":"medium"},"stream":true}`,
		`{"input":"hi","reasoning":{"effort":"high"},"stream":true}`,
		`{"input":"hi","reasoning":{"effort":"high"},"early_exit_threshold":0.61,"stream":true}`,
	} {
		req := attachTestWebSession(httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body)), sidMyLLM)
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
		case "/v1/responses":
			var payload map[string]any
			_ = json.NewDecoder(req.Body).Decode(&payload)
			seenMyLLMPayloads = append(seenMyLLMPayloads, payload)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r_py\",\"object\":\"response\",\"status\":\"completed\",\"output_text\":\"ok\"}}\n\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockPy.Close()

	cfg := baseTestConfig()
	cfg.BackendURL = mockPy.URL
	r := newTestRouter(t, cfg)
	sid := newTestWebSessionCookie(t, r)

	cases := []struct {
		name    string
		body    string
		wantHas bool
		wantVal float64
	}{
		{
			name:    "null early_exit_threshold with medium effort",
			body:    `{"input":"hi","reasoning":{"effort":"medium"},"early_exit_threshold":null,"stream":true}`,
			wantHas: true,
			wantVal: 0.78,
		},
		{
			name:    "uppercase HIGH effort",
			body:    `{"input":"hi","reasoning":{"effort":"HIGH"},"stream":true}`,
			wantHas: true,
			wantVal: 0.92,
		},
		{
			name:    "invalid auto effort",
			body:    `{"input":"hi","reasoning":{"effort":"auto"},"stream":true}`,
			wantHas: false,
		},
		{
			name:    "invalid custom effort",
			body:    `{"input":"hi","reasoning":{"effort":"custom"},"stream":true}`,
			wantHas: false,
		},
	}

	for i, tc := range cases {
		req := attachTestWebSession(httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(tc.body)), sid)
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
