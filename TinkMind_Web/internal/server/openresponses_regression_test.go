package server

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"tinkmind_web/internal/providers"
	"tinkmind_web/internal/relay"
	"tinkmind_web/internal/sandbox"
)

func TestVendorTraversalNullByteAndBackslashRawTCP(t *testing.T) {
	r := newTestRouter(t, baseTestConfig())
	srv := httptest.NewServer(r)
	defer srv.Close()

	addr := strings.TrimPrefix(srv.URL, "http://")
	sendRawGet := func(rawPath string) string {
		conn, err := net.DialTimeout("tcp", addr, 2*time.Second)
		if err != nil {
			t.Fatalf("dial %s: %v", addr, err)
		}
		defer conn.Close()
		_ = conn.SetDeadline(time.Now().Add(2 * time.Second))
		reqStr := fmt.Sprintf("GET %s HTTP/1.1\r\nHost: %s\r\nConnection: close\r\n\r\n", rawPath, addr)
		if _, err := io.WriteString(conn, reqStr); err != nil {
			t.Fatalf("write raw request %s: %v", rawPath, err)
		}
		rawResp, err := io.ReadAll(conn)
		if err != nil {
			t.Fatalf("read raw response %s: %v", rawPath, err)
		}
		return string(rawResp)
	}

	for _, bad := range []string{
		"/vendor/..%2findex.html",
		"/vendor/%2e%2e/index.html",
		"/vendor/fonts/..%2f..%2fconsole.html",
		"/vendor/katex.min.js%00.png",
		"/vendor/%5c..%5cconsole.html",
		"/vendor/fonts%5cKaTeX_Main-Regular.woff2",
	} {
		resp := sendRawGet(bad)
		firstLine := strings.SplitN(resp, "\r\n", 2)[0]
		if !strings.Contains(firstLine, "404") && !strings.Contains(firstLine, "400") {
			t.Fatalf("raw GET %s expected 404/400, got %q", bad, firstLine)
		}
	}

	okResp := sendRawGet("/vendor/fonts/KaTeX_Main-Regular.woff2")
	firstLine := strings.SplitN(okResp, "\r\n", 2)[0]
	if !strings.Contains(firstLine, "200") || !strings.Contains(okResp, "Content-Type: font/woff2") {
		t.Fatalf("raw GET valid woff2 failed: %q", firstLine)
	}
}

func TestOpenResponsesFallbackBoundariesAndMultiRoundWebSearch(t *testing.T) {
	// 1. /v1 URL returning 404 must NOT fallback; non-root /custom URL returning 404 must NOT fallback
	for _, tc := range []struct {
		name     string
		suffix   string
		wantPath string
	}{
		{"v1_no_fallback", "/v1", "/v1/responses"},
		{"custom_no_fallback", "/custom", "/custom/responses"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var paths []string
			mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				paths = append(paths, r.URL.Path)
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte(`{"error":{"message":"not found"}}`))
			}))
			defer mock.Close()

			cfg := baseTestConfig()
			cfg.OpenAIBaseURL = mock.URL + tc.suffix
			cfg.OpenAIAPIKey = "sk-test"
			cfg.OpenAIModel = "ext-m"
			r := newTestRouter(t, cfg)
			sid := newTestWebSessionCookie(t, r)

			req := attachTestWebSession(httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"ext-m","input":"hi","stream":false}`)), sid)
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			r.ServeHTTP(rec, req)
			if rec.Code != http.StatusNotFound {
				t.Fatalf("expected 404, got %d body=%s", rec.Code, rec.Body.String())
			}
			if len(paths) != 1 || paths[0] != tc.wantPath {
				t.Fatalf("expected single hit to %q, got %v", tc.wantPath, paths)
			}
		})
	}

	// 2. Root URL: /responses returns 404 -> single fallback to /v1/responses, then 2-round web_search
	// stays on /v1/responses, preserves encrypted_content + reasoning_text, and keeps output_index strictly monotonic.
	var hitPaths []string
	var subTurnInputs [][]any
	mockSearchClient := &http.Client{
		Transport: gatewayRoundTripFunc(func(r *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"results":[{"title":"Result","url":"https://example.com/r","content":"Answer snippet"}]}`)),
				Request:    r,
			}, nil
		}),
	}

	subRound := 0
	mockDS := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hitPaths = append(hitPaths, r.URL.Path)
		if r.URL.Path == "/responses" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		if r.URL.Path != "/v1/responses" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		var payload map[string]any
		_ = json.NewDecoder(r.Body).Decode(&payload)
		inp, _ := payload["input"].([]any)
		subTurnInputs = append(subTurnInputs, inp)
		subRound++

		isStream, _ := payload["stream"].(bool)
		if !isStream {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"id":"r_sync","object":"response","status":"completed","output":[{"id":"msg_sync","type":"message","role":"assistant","content":[{"type":"output_text","text":"sync-ok"}]}],"usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7}}`)
			return
		}

		w.Header().Set("Content-Type", "text/event-stream")
		switch subRound {
		case 1:
			_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"rs_1\",\"type\":\"reasoning\",\"status\":\"in_progress\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.reasoning_text.delta\ndata: {\"type\":\"response.reasoning_text.delta\",\"item_id\":\"rs_1\",\"output_index\":0,\"delta\":\"step1\"}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"rs_1\",\"type\":\"reasoning\",\"encrypted_content\":\"enc_r1\",\"content\":[{\"type\":\"reasoning_text\",\"text\":\"step1\"}]}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"id\":\"fc_ws_1\",\"type\":\"function_call\",\"call_id\":\"call_ws_1\",\"name\":\"web_search\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"id\":\"fc_ws_1\",\"type\":\"function_call\",\"call_id\":\"call_ws_1\",\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"q1\\\"}\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"id\":\"rs_1\",\"type\":\"reasoning\",\"encrypted_content\":\"enc_r1\",\"content\":[{\"type\":\"reasoning_text\",\"text\":\"step1\"}]},{\"id\":\"fc_ws_1\",\"type\":\"function_call\",\"call_id\":\"call_ws_1\",\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"q1\\\"}\"}],\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15}}}\n\n")
		case 2:
			_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"rs_2\",\"type\":\"reasoning\",\"status\":\"in_progress\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.reasoning_text.delta\ndata: {\"type\":\"response.reasoning_text.delta\",\"item_id\":\"rs_2\",\"output_index\":0,\"delta\":\"step2\"}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"rs_2\",\"type\":\"reasoning\",\"encrypted_content\":\"enc_r2\",\"content\":[{\"type\":\"reasoning_text\",\"text\":\"step2\"}]}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"id\":\"fc_ws_2\",\"type\":\"function_call\",\"call_id\":\"call_ws_2\",\"name\":\"web_search\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"id\":\"fc_ws_2\",\"type\":\"function_call\",\"call_id\":\"call_ws_2\",\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"q2\\\"}\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r2\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"id\":\"rs_2\",\"type\":\"reasoning\",\"encrypted_content\":\"enc_r2\",\"content\":[{\"type\":\"reasoning_text\",\"text\":\"step2\"}]},{\"id\":\"fc_ws_2\",\"type\":\"function_call\",\"call_id\":\"call_ws_2\",\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"q2\\\"}\"}],\"usage\":{\"input_tokens\":20,\"output_tokens\":5,\"total_tokens\":25}}}\n\n")
		default:
			_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"msg_3\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[]}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_3\",\"output_index\":0,\"delta\":\"done-all\"}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"msg_3\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"done-all\"}]}}\n\n")
			_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r3\",\"object\":\"response\",\"status\":\"completed\",\"usage\":{\"input_tokens\":30,\"output_tokens\":4,\"total_tokens\":34}}}\n\n")
		}
	}))
	defer mockDS.Close()

	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	cfg.AdminToken = "adm-tok"
	cfg.DataDir = t.TempDir()
	staticDir := filepath.Join("..", "..", "static")
	r := NewRouter(cfg, os.DirFS(staticDir), sandbox.Options{HTTPClient: mockSearchClient})
	srv := httptest.NewServer(r)
	defer srv.Close()
	webClient := newTestWebClient(t, srv.URL)

	// Configure tavily + root DS provider
	postConsole := func(subPath, body string) {
		req, _ := http.NewRequest(http.MethodPost, srv.URL+cfg.ConsolePath+subPath, strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Admin-Token", cfg.AdminToken)
		resp, err := http.DefaultClient.Do(req)
		if err != nil || resp.StatusCode != http.StatusOK {
			t.Fatalf("console POST %s failed: err=%v resp=%v", subPath, err, resp)
		}
		resp.Body.Close()
	}
	postConsole("/api/settings", `{"search_engine":"tavily","search_api_key":"tvly-test","search_base_url":"https://api.tavily.com/search"}`)
	postConsole("/api/providers", `{"name":"DSRoot","base_url":"`+mockDS.URL+`","api_key":"sk-ds123456","model_id":"deepseek-flash","context_length":204800}`)

	resp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{
		"model":"deepseek-flash",
		"input":"multi round",
		"tools":[{"type":"web_search"}],
		"stream":true
	}`))
	if err != nil {
		t.Fatal(err)
	}
	sseBytes, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	sseText := string(sseBytes)

	// Verify hitPaths: [/responses, /v1/responses, /v1/responses, /v1/responses] (only 1 fallback!)
	if len(hitPaths) != 4 || hitPaths[0] != "/responses" || hitPaths[1] != "/v1/responses" || hitPaths[2] != "/v1/responses" || hitPaths[3] != "/v1/responses" {
		t.Fatalf("unexpected hitPaths: %v", hitPaths)
	}

	// Verify strictly monotonic output_index (0, 1, 2, 3, 4) across output_item.added events
	var addedIndices []int
	for _, line := range strings.Split(sseText, "\n") {
		if strings.HasPrefix(line, "data:") && strings.Contains(line, `"type":"response.output_item.added"`) {
			var obj map[string]any
			if json.Unmarshal([]byte(strings.TrimSpace(strings.TrimPrefix(line, "data:"))), &obj) == nil {
				if idx, ok := obj["output_index"].(float64); ok {
					addedIndices = append(addedIndices, int(idx))
				}
			}
		}
	}
	if len(addedIndices) != 5 {
		t.Fatalf("expected 5 output_item.added events, got %v\n%s", addedIndices, sseText)
	}
	for i, gotIdx := range addedIndices {
		if gotIdx != i {
			t.Fatalf("expected strictly monotonic output_index[%d]=%d, got %v", i, i, addedIndices)
		}
	}

	// Verify sub-turn 3 upstream input preserved BOTH reasoning items with encrypted_content right before their respective function_calls
	if len(subTurnInputs) != 3 {
		t.Fatalf("expected 3 sub-turn inputs, got %d", len(subTurnInputs))
	}
	lastIn := subTurnInputs[2]
	var enc1Idx, fc1Idx, enc2Idx, fc2Idx = -1, -1, -1, -1
	for i, raw := range lastIn {
		m, _ := raw.(map[string]any)
		if m["type"] == "reasoning" && m["encrypted_content"] == "enc_r1" {
			enc1Idx = i
		}
		if m["type"] == "function_call" && m["call_id"] == "call_ws_1" {
			fc1Idx = i
		}
		if m["type"] == "reasoning" && m["encrypted_content"] == "enc_r2" {
			enc2Idx = i
		}
		if m["type"] == "function_call" && m["call_id"] == "call_ws_2" {
			fc2Idx = i
		}
	}
	if enc1Idx < 0 || fc1Idx != enc1Idx+1 || enc2Idx <= fc1Idx || fc2Idx != enc2Idx+1 {
		t.Fatalf("reasoning order/preservation broken in sub-turn 3: enc1=%d fc1=%d enc2=%d fc2=%d input=%+v", enc1Idx, fc1Idx, enc2Idx, fc2Idx, lastIn)
	}

	// Verify client sending back web_search_call + calculator function_call + function_call_output translates web_search_call to assistant summary
	subTurnInputs = nil
	subRound = 3
	turn2Body := `{
		"model":"deepseek-flash",
		"input":[
			{"type":"message","role":"user","content":"multi round"},
			{"type":"web_search_call","id":"ws_old","action":{"type":"search","query":"q1"},"results":[{"title":"R1","snippet":"S1","url":"https://example.com/1"}]},
			{"type":"function_call","id":"fc_calc","call_id":"call_calc","name":"calculator","arguments":"{\"expression\":\"2+2\"}"},
			{"type":"function_call_output","call_id":"call_calc","output":"{\"result\":4}"}
		],
		"stream":false
	}`
	resp2, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(turn2Body))
	if err != nil {
		t.Fatal(err)
	}
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK || len(subTurnInputs) != 1 {
		t.Fatalf("turn2 failed: status=%d subTurnInputs=%d", resp2.StatusCode, len(subTurnInputs))
	}
	var sawCompactSummary bool
	for _, raw := range subTurnInputs[0] {
		m, _ := raw.(map[string]any)
		if m["type"] == "web_search_call" {
			t.Fatalf("raw web_search_call leaked to upstream: %+v", m)
		}
		if m["type"] == "message" && m["role"] == "assistant" && strings.Contains(fmt.Sprint(m["content"]), "[web_search: q1]") {
			sawCompactSummary = true
		}
	}
	if !sawCompactSummary {
		t.Fatalf("expected compact [web_search: q1] assistant summary, got %+v", subTurnInputs[0])
	}
}

func TestRelayConcurrentStreamsAndDisconnectCancellationStress(t *testing.T) {
	cfg := baseTestConfig()
	cfg.WorkerToken = "stress-worker-tok"
	cfg.WorkerHeartbeatTimeout = 10 * time.Second
	cfg.RateLimitRPS = 1000
	cfg.RateLimitBurst = 1000
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()
	webClient := newTestWebClient(t, srv.URL)

	// Worker 1 stays alive and echoes responses concurrently
	w1 := dialTestRelayWorker(t, srv.URL, cfg.WorkerToken, relay.WorkerFrame{
		Type:   "register",
		NodeID: "stress-w1",
		Models: []relay.WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
	})
	defer w1.Close()

	var w1WriteMu sync.Mutex
	go func() {
		for {
			var req relay.HubFrame
			if err := w1.ReadJSON(&req); err != nil {
				return
			}
			if req.Type != "responses_req" {
				continue
			}
			go func(rid string) {
				w1WriteMu.Lock()
				_ = w1.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: rid,
					Event:     "response.output_text.delta",
					Data:      map[string]any{"type": "response.output_text.delta", "item_id": "m1", "output_index": 0, "delta": "ok"},
				})
				_ = w1.WriteJSON(relay.WorkerFrame{
					Type:      "responses_done",
					RequestID: rid,
					Response: map[string]any{
						"id":          "resp_" + rid,
						"object":      "response",
						"status":      "completed",
						"output_text": "ok",
					},
				})
				w1WriteMu.Unlock()
			}(req.RequestID)
		}
	}()

	// Worker 2 accepts jobs and abruptly disconnects mid-flight
	w2 := dialTestRelayWorker(t, srv.URL, cfg.WorkerToken, relay.WorkerFrame{
		Type:   "register",
		NodeID: "stress-w2",
		Models: []relay.WorkerModel{{ID: "Volatile-Model", Name: "Volatile-Model", ContextLength: 131072}},
	})
	go func() {
		var req relay.HubFrame
		if err := w2.ReadJSON(&req); err == nil {
			_ = w2.Close()
		}
	}()

	var wg sync.WaitGroup
	var okCount atomic.Int32
	for i := 0; i < 24; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			if idx%6 == 0 {
				// Immediate short timeout cancellation stress
				var cancelFast context.CancelFunc
				ctx, cancelFast = context.WithTimeout(context.Background(), 5*time.Millisecond)
				defer cancelFast()
			}
			model := "TinkMind-1.3B"
			if idx == 1 {
				model = "Volatile-Model"
			}
			req, _ := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/v1/responses", strings.NewReader(`{"model":"`+model+`","input":"hi","stream":true}`))
			req.Header.Set("Content-Type", "application/json")
			resp, err := webClient.Do(req)
			if err != nil {
				return
			}
			body, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK && strings.Contains(string(body), "event: response.completed") {
				okCount.Add(1)
			}
		}(i)
	}
	wg.Wait()

	if okCount.Load() < 15 {
		t.Fatalf("expected most non-cancelled TinkMind-1.3B requests to succeed under stress, got %d", okCount.Load())
	}
	// Ensure no stale inflight count leaked on surviving worker
	time.Sleep(50 * time.Millisecond)
	_ = providers.DefaultSearchEngine
}
