package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"tinkmind_web/internal/relay"
	"tinkmind_web/internal/sandbox"
)

type gatewayRoundTripFunc func(*http.Request) (*http.Response, error)

func (f gatewayRoundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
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

func TestRelayOpenResponsesGateway(t *testing.T) {
	cfg := baseTestConfig()
	cfg.WorkerToken = "relay-oai-tok"
	cfg.WorkerHeartbeatTimeout = 30 * time.Second
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()
	webClient := newTestWebClient(t, srv.URL)

	// 1. Offline /v1/models fallback & /v1/responses -> 503
	mOff, err := webClient.Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	var offModels map[string]any
	_ = json.NewDecoder(mOff.Body).Decode(&offModels)
	mOff.Body.Close()
	if mOff.StatusCode != http.StatusOK || offModels["object"] != "list" {
		t.Fatalf("unexpected offline /v1/models: %d %+v", mOff.StatusCode, offModels)
	}

	c503, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi"}`))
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

	// Worker responder loop handling: (1) non-stream function_call, (2) stream SSE, (3) mid-stream responses_err
	doneWorker := make(chan struct{})
	go func() {
		defer close(doneWorker)
		for i := 0; i < 3; i++ {
			var req relay.HubFrame
			if err := conn.ReadJSON(&req); err != nil {
				return
			}
			if req.Type != "responses_req" {
				i--
				continue
			}
			switch i {
			case 0:
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_done",
					RequestID: req.RequestID,
					Response: map[string]any{
						"id":     "resp_sync_0",
						"object": "response",
						"status": "completed",
						"output": []any{
							map[string]any{
								"id":        "fc_oai_1",
								"type":      "function_call",
								"status":    "completed",
								"call_id":   "call_oai_1",
								"name":      "calculator",
								"arguments": `{"expression":"2+2"}`,
							},
						},
						"output_text": "",
						"usage":       map[string]any{"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
						"tinkmind":    map[string]any{"avg_exit_steps": 1.5},
					},
				})
			case 1:
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_item.added",
					Data:      map[string]any{"type": "response.output_item.added", "output_index": 0, "item": map[string]any{"id": "rs_1", "type": "reasoning", "status": "in_progress"}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.reasoning_summary_text.delta",
					Data:      map[string]any{"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "output_index": 0, "delta": "thinking"},
					ExitStep:  2,
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_item.done",
					Data:      map[string]any{"type": "response.output_item.done", "output_index": 0, "item": map[string]any{"id": "rs_1", "type": "reasoning", "status": "completed", "summary": []any{map[string]any{"type": "summary_text", "text": "thinking"}}}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_item.added",
					Data:      map[string]any{"type": "response.output_item.added", "output_index": 1, "item": map[string]any{"id": "msg_1", "type": "message", "role": "assistant", "status": "in_progress", "content": []any{}}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_text.delta",
					Data:      map[string]any{"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 1, "content_index": 0, "delta": "hello"},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_item.done",
					Data:      map[string]any{"type": "response.output_item.done", "output_index": 1, "item": map[string]any{"id": "msg_1", "type": "message", "role": "assistant", "status": "completed", "content": []any{map[string]any{"type": "output_text", "text": "hello"}}}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_done",
					RequestID: req.RequestID,
					Response: map[string]any{
						"id":          "resp_stream_1",
						"object":      "response",
						"status":      "completed",
						"output_text": "hello",
						"usage":       map[string]any{"input_tokens": 12, "output_tokens": 6, "total_tokens": 18},
						"tinkmind":    map[string]any{"avg_exit_steps": 2.0},
					},
				})
			case 2:
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_text.delta",
					Data:      map[string]any{"type": "response.output_text.delta", "item_id": "msg_p", "output_index": 0, "delta": "partial"},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_err",
					RequestID: req.RequestID,
					Error:     "oom on gpu",
					Code:      "inference_error",
					Status:    500,
				})
			}
		}
	}()

	// Live /v1/models
	mLive, err := webClient.Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	mLiveBytes, _ := io.ReadAll(mLive.Body)
	mLive.Body.Close()
	if mLive.StatusCode != http.StatusOK || !strings.Contains(string(mLiveBytes), `"workers":1`) || !strings.Contains(string(mLiveBytes), `"context_length":131072`) {
		t.Fatalf("unexpected live /v1/models: %s", string(mLiveBytes))
	}

	// Non-streaming JSON + function_call + tinkmind
	syncResp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","input":"2+2","tools":[{"type":"function","name":"calculator","parameters":{"type":"object"}}],"stream":false}`))
	if err != nil {
		t.Fatal(err)
	}
	var syncBody struct {
		Object   string           `json:"object"`
		Status   string           `json:"status"`
		Output   []map[string]any `json:"output"`
		TinkMind map[string]any   `json:"tinkmind"`
	}
	_ = json.NewDecoder(syncResp.Body).Decode(&syncBody)
	syncResp.Body.Close()
	if syncResp.StatusCode != http.StatusOK || syncBody.Object != "response" || syncBody.Status != "completed" || len(syncBody.Output) != 1 || syncBody.Output[0]["call_id"] != "call_oai_1" || syncBody.TinkMind == nil {
		t.Fatalf("unexpected non-stream /v1/responses: status=%d body=%+v", syncResp.StatusCode, syncBody)
	}

	// Streaming SSE + normalized reasoning_text.delta + usage + tinkmind
	sseResp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","input":"hi","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	sseBytes, _ := io.ReadAll(sseResp.Body)
	sseResp.Body.Close()
	sseText := string(sseBytes)
	for _, must := range []string{
		`event: response.created`,
		`event: response.reasoning_text.delta`,
		`"delta":"thinking"`,
		`event: response.output_text.delta`,
		`"delta":"hello"`,
		`"input_tokens":12`,
		`"avg_exit_steps":2`,
		`event: response.completed`,
	} {
		if !strings.Contains(sseText, must) {
			t.Fatalf("SSE missing %q:\n%s", must, sseText)
		}
	}

	// Streaming SSE mid-stream responses_err -> response.failed
	errResp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","input":"fail","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	errBytes, _ := io.ReadAll(errResp.Body)
	errResp.Body.Close()
	errText := string(errBytes)
	if !strings.Contains(errText, `event: response.failed`) || !strings.Contains(errText, `"message":"oom on gpu"`) {
		t.Fatalf("expected SSE response.failed, got:\n%s", errText)
	}

	<-doneWorker
}

func TestRelayOpenResponsesWebSearchAndClientTools(t *testing.T) {
	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	cfg.AdminToken = "admin-relay-ws-tok"
	cfg.WorkerToken = "relay-agent-tok"
	cfg.WorkerHeartbeatTimeout = 30 * time.Second
	cfg.DataDir = t.TempDir()

	mockSearchClient := &http.Client{
		Transport: gatewayRoundTripFunc(func(r *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"results":[{"title":"TinkMind News","url":"https://tinkmind.example/news","content":"Open Responses shipped"}]}`)),
				Request:    r,
			}, nil
		}),
	}
	staticDir := filepath.Join("..", "..", "static")
	r := NewRouter(cfg, os.DirFS(staticDir), sandbox.Options{
		EnablePySandbox: cfg.EnablePySandbox,
		HTTPClient:      mockSearchClient,
	})
	srv := httptest.NewServer(r)
	defer srv.Close()
	webClient := newTestWebClient(t, srv.URL)

	// Configure tavily via hidden console so mockSearchClient intercepts https://api.tavily.com/search
	setReq, _ := http.NewRequest(http.MethodPost, srv.URL+cfg.ConsolePath+"/api/settings", strings.NewReader(`{"search_engine":"tavily","search_api_key":"tvly-test","search_base_url":"https://api.tavily.com/search"}`))
	setReq.Header.Set("Content-Type", "application/json")
	setReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	setResp, err := http.DefaultClient.Do(setReq)
	if err != nil {
		t.Fatal(err)
	}
	setResp.Body.Close()
	if setResp.StatusCode != http.StatusOK {
		t.Fatalf("update settings status=%d", setResp.StatusCode)
	}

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
		for i := 0; i < 2; i++ {
			var req relay.HubFrame
			if err := conn.ReadJSON(&req); err != nil {
				return
			}
			if req.Type != "responses_req" {
				i--
				continue
			}
			capturedReqs = append(capturedReqs, req)
			if i == 0 {
				// Sub-turn 0: reasoning + server web_search call
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_item.added",
					Data:      map[string]any{"type": "response.output_item.added", "output_index": 0, "item": map[string]any{"id": "rs_0", "type": "reasoning", "status": "in_progress"}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.reasoning_summary_text.delta",
					Data:      map[string]any{"type": "response.reasoning_summary_text.delta", "item_id": "rs_0", "output_index": 0, "delta": "先联网查一下"},
					ExitStep:  2,
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_item.done",
					Data:      map[string]any{"type": "response.output_item.done", "output_index": 0, "item": map[string]any{"id": "rs_0", "type": "reasoning", "status": "completed", "summary": []any{map[string]any{"type": "summary_text", "text": "先联网查一下"}}}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_item.added",
					Data:      map[string]any{"type": "response.output_item.added", "output_index": 1, "item": map[string]any{"id": "fc_ws_0", "type": "function_call", "call_id": "call_ws_0", "name": "web_search"}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_item.done",
					Data:      map[string]any{"type": "response.output_item.done", "output_index": 1, "item": map[string]any{"id": "fc_ws_0", "type": "function_call", "call_id": "call_ws_0", "name": "web_search", "arguments": `{"query":"TinkMind"}`}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_done",
					RequestID: req.RequestID,
					Response: map[string]any{
						"id":       "resp_sub0",
						"object":   "response",
						"status":   "completed",
						"usage":    map[string]any{"input_tokens": 15, "output_tokens": 6, "total_tokens": 21},
						"tinkmind": map[string]any{"avg_exit_steps": 2.0},
					},
				})
			} else {
				// Sub-turn 1: final answer after web_search
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_item.added",
					Data:      map[string]any{"type": "response.output_item.added", "output_index": 0, "item": map[string]any{"id": "msg_1", "type": "message", "role": "assistant", "status": "in_progress", "content": []any{}}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_text.delta",
					Data:      map[string]any{"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "delta": "已检索到 Open Responses。"},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_item.done",
					Data:      map[string]any{"type": "response.output_item.done", "output_index": 0, "item": map[string]any{"id": "msg_1", "type": "message", "role": "assistant", "status": "completed", "content": []any{map[string]any{"type": "output_text", "text": "已检索到 Open Responses。"}}}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_done",
					RequestID: req.RequestID,
					Response: map[string]any{
						"id":          "resp_sub1",
						"object":      "response",
						"status":      "completed",
						"output_text": "已检索到 Open Responses。",
						"usage":       map[string]any{"input_tokens": 30, "output_tokens": 9, "total_tokens": 39},
						"tinkmind":    map[string]any{"avg_exit_steps": 1.5},
					},
				})
			}
		}
	}()

	reqPayload := `{
		"model":"TinkMind-1.3B",
		"input":"查一下 TinkMind",
		"tools":[{"type":"web_search"},{"type":"function","name":"calculator","description":"calc","parameters":{"type":"object"}}],
		"enable_thinking":true,
		"reasoning":{"effort":"high"},
		"stream":true
	}`
	aResp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(reqPayload))
	if err != nil {
		t.Fatal(err)
	}
	aBytes, _ := io.ReadAll(aResp.Body)
	aResp.Body.Close()
	aSSE := string(aBytes)
	for _, must := range []string{
		`event: response.reasoning_text.delta`,
		`"delta":"先联网查一下"`,
		`event: response.web_search_call.in_progress`,
		`event: response.web_search_call.searching`,
		`event: response.web_search_call.completed`,
		`"type":"web_search_call"`,
		`"status":"completed"`,
		`"delta":"已检索到 Open Responses。"`,
		`"input_tokens":45`,
		`"total_tokens":60`,
		`event: response.completed`,
	} {
		if !strings.Contains(aSSE, must) {
			t.Fatalf("relay /v1/responses SSE missing %q:\n%s", must, aSSE)
		}
	}

	<-workerDone
	if len(capturedReqs) != 2 {
		t.Fatalf("expected 2 worker responses_reqs, got %d", len(capturedReqs))
	}
	r0 := capturedReqs[0]
	if r0.ReasoningEffort != "high" || r0.EarlyExitThreshold == nil || *r0.EarlyExitThreshold != 0.92 || r0.EnableThinking == nil || !*r0.EnableThinking || len(r0.Tools) != 2 {
		t.Fatalf("expected TinkMind fields (EarlyExitThreshold=0.92) & 2 tools on sub-turn 0, got %+v", r0)
	}
	// Sub-turn 1 input must contain preserved reasoning + web_search function_call + function_call_output
	r1Inp, _ := r1InputSlice(capturedReqs[1].Input)
	var hasReas, hasFC, hasFCO bool
	for _, it := range r1Inp {
		switch it["type"] {
		case "reasoning":
			hasReas = true
		case "function_call":
			if it["call_id"] == "call_ws_0" {
				hasFC = true
			}
		case "function_call_output":
			if it["call_id"] == "call_ws_0" && strings.Contains(it["output"].(string), "Open Responses shipped") {
				hasFCO = true
			}
		}
	}
	if !hasReas || !hasFC || !hasFCO {
		t.Fatalf("sub-turn 1 missing preserved items: reas=%v fc=%v fco=%v input=%+v", hasReas, hasFC, hasFCO, r1Inp)
	}
}

func r1InputSlice(v any) ([]map[string]any, bool) {
	arr, ok := v.([]any)
	if !ok {
		return nil, false
	}
	out := make([]map[string]any, 0, len(arr))
	for _, raw := range arr {
		if m, ok := raw.(map[string]any); ok {
			out = append(out, m)
		}
	}
	return out, true
}
