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

func TestUnifiedHealthAndModelsOmitPhantomDefaultsAndTrackHeartbeat(t *testing.T) {
	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	cfg.AdminToken = "admin-catalog-tok"
	cfg.WorkerToken = "worker-catalog-tok"
	cfg.WorkerHeartbeatTimeout = 30 * time.Second
	cfg.DataDir = t.TempDir()
	r := newTestRouter(t, cfg)
	srv := httptest.NewServer(r)
	defer srv.Close()
	webClient := newTestWebClient(t, srv.URL)

	type catalogModel struct {
		ID            string `json:"id"`
		ContextLength int    `json:"context_length"`
		Source        string `json:"source"`
		Workers       int    `json:"workers"`
	}
	fetchHealthAndModels := func() (string, int, []catalogModel, []catalogModel) {
		hResp, err := http.Get(srv.URL + "/api/health")
		if err != nil {
			t.Fatal(err)
		}
		var health struct {
			Mode        string         `json:"mode"`
			OnlineNodes int            `json:"online_nodes"`
			Models      []catalogModel `json:"models"`
		}
		if err := json.NewDecoder(hResp.Body).Decode(&health); err != nil {
			hResp.Body.Close()
			t.Fatal(err)
		}
		hResp.Body.Close()

		mResp, err := webClient.Get(srv.URL + "/v1/models")
		if err != nil {
			t.Fatal(err)
		}
		var v1 struct {
			Data []catalogModel `json:"data"`
		}
		if err := json.NewDecoder(mResp.Body).Decode(&v1); err != nil {
			mResp.Body.Close()
			t.Fatal(err)
		}
		mResp.Body.Close()

		if len(health.Models) != len(v1.Data) {
			t.Fatalf("/api/health models (%+v) != /v1/models (%+v)", health.Models, v1.Data)
		}
		for i := range health.Models {
			if health.Models[i].ID != v1.Data[i].ID || health.Models[i].ContextLength != v1.Data[i].ContextLength {
				t.Fatalf("mismatch at index %d: health=%+v v1=%+v", i, health.Models[i], v1.Data[i])
			}
		}
		return health.Mode, health.OnlineNodes, health.Models, v1.Data
	}

	assertOnlyIDs := func(label string, models []catalogModel, wantIDs ...string) {
		t.Helper()
		if len(models) != len(wantIDs) {
			t.Fatalf("%s: got %d models %+v, want %v", label, len(models), models, wantIDs)
		}
		for i, id := range wantIDs {
			if models[i].ID != id {
				t.Fatalf("%s: model[%d].ID = %q, want %q (%+v)", label, i, models[i].ID, id, models)
			}
		}
	}

	// 1. Add external provider ONLY -> no phantom TinkMind-1.3B
	addReq, _ := http.NewRequest(http.MethodPost, srv.URL+cfg.ConsolePath+"/api/providers", strings.NewReader(`{"name":"DeepSeek","base_url":"https://api.example.invalid/v1","api_key":"sk-cat123456","model_id":"ext-deepseek","context_length":65536}`))
	addReq.Header.Set("Content-Type", "application/json")
	addReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	addResp, err := http.DefaultClient.Do(addReq)
	if err != nil {
		t.Fatal(err)
	}
	var addOut struct {
		Provider struct {
			ID string `json:"id"`
		} `json:"provider"`
	}
	_ = json.NewDecoder(addResp.Body).Decode(&addOut)
	addResp.Body.Close()
	if addResp.StatusCode != http.StatusOK || addOut.Provider.ID == "" {
		t.Fatalf("add provider failed: %d", addResp.StatusCode)
	}

	mode1, nodes1, hMods1, vMods1 := fetchHealthAndModels()
	if mode1 != "provider" || nodes1 != 0 {
		t.Fatalf("provider-only health got mode=%q online_nodes=%d", mode1, nodes1)
	}
	assertOnlyIDs("provider-only", hMods1, "ext-deepseek")
	if hMods1[0].ContextLength != 65536 || vMods1[0].Workers != 1 || vMods1[0].Source != "provider" {
		t.Fatalf("unexpected provider catalog metadata: health=%+v v1=%+v", hMods1[0], vMods1[0])
	}

	// 2. Worker registers non-default model TinkMind-Lite (32K) -> omits phantom TinkMind-1.3B
	conn := dialTestRelayWorker(t, srv.URL, cfg.WorkerToken, relay.WorkerFrame{
		Type:   "register",
		NodeID: "cat-worker-1",
		Models: []relay.WorkerModel{{ID: "TinkMind-Lite", Name: "TinkMind-Lite", ContextLength: 32768}},
	})
	defer conn.Close()

	mode2, nodes2, hMods2, vMods2 := fetchHealthAndModels()
	if mode2 != "relay" || nodes2 != 1 {
		t.Fatalf("relay+provider health got mode=%q online_nodes=%d", mode2, nodes2)
	}
	assertOnlyIDs("relay+provider", hMods2, "TinkMind-Lite", "ext-deepseek")
	if hMods2[0].ContextLength != 32768 || vMods2[0].Workers != 1 || vMods2[0].Source != "relay" {
		t.Fatalf("unexpected relay model metadata: health=%+v v1=%+v", hMods2[0], vMods2[0])
	}

	// 3. Worker unloads via heartbeat (explicit "models": [] JSON) -> TinkMind-Lite disappears immediately
	if err := conn.WriteJSON(map[string]any{
		"type":    "heartbeat",
		"node_id": "cat-worker-1",
		"models":  []any{},
	}); err != nil {
		t.Fatal(err)
	}
	time.Sleep(30 * time.Millisecond)

	mode3, nodes3, hMods3, _ := fetchHealthAndModels()
	if mode3 != "provider" || nodes3 != 1 {
		t.Fatalf("after worker unload got mode=%q online_nodes=%d", mode3, nodes3)
	}
	assertOnlyIDs("after-unload-with-provider", hMods3, "ext-deepseek")

	// 4. Delete external provider while worker unloaded -> falls back to static config TinkMind-1.3B (workers=0)
	delReq, _ := http.NewRequest(http.MethodDelete, srv.URL+cfg.ConsolePath+"/api/providers/"+addOut.Provider.ID, nil)
	delReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	delResp, err := http.DefaultClient.Do(delReq)
	if err != nil {
		t.Fatal(err)
	}
	delResp.Body.Close()

	mode4, nodes4, hMods4, vMods4 := fetchHealthAndModels()
	if mode4 != "sandbox_demo" || nodes4 != 1 {
		t.Fatalf("after delete provider got mode=%q online_nodes=%d", mode4, nodes4)
	}
	assertOnlyIDs("empty-fallback", hMods4, "TinkMind-1.3B")
	if vMods4[0].Workers != 0 || vMods4[0].Source != "config" {
		t.Fatalf("expected config fallback workers=0 source=config, got %+v", vMods4[0])
	}

	// 5. Worker reloads new model via heartbeat -> omits phantom default again
	if err := conn.WriteJSON(relay.WorkerFrame{
		Type:   "heartbeat",
		NodeID: "cat-worker-1",
		Models: []relay.WorkerModel{{ID: "TinkMind-7B-Exp", Name: "TinkMind-7B-Exp", ContextLength: 131072}},
	}); err != nil {
		t.Fatal(err)
	}
	time.Sleep(30 * time.Millisecond)

	mode5, nodes5, hMods5, vMods5 := fetchHealthAndModels()
	if mode5 != "relay" || nodes5 != 1 {
		t.Fatalf("after worker reload got mode=%q online_nodes=%d", mode5, nodes5)
	}
	assertOnlyIDs("after-reload", hMods5, "TinkMind-7B-Exp")
	if vMods5[0].Workers != 1 || vMods5[0].Source != "relay" {
		t.Fatalf("expected relay workers=1, got %+v", vMods5[0])
	}
}

func TestMultiRoundSSERoundMetadataAndNarrationExclusion(t *testing.T) {
	type sseItem struct {
		event string
		data  map[string]any
	}
	parseSSEEvents := func(raw string) []sseItem {
		var out []sseItem
		curEv := ""
		var dataLines []string
		flush := func() {
			if len(dataLines) == 0 {
				curEv = ""
				return
			}
			js := strings.TrimSpace(strings.Join(dataLines, "\n"))
			evName := curEv
			curEv = ""
			dataLines = nil
			if js == "" || js == "[DONE]" {
				return
			}
			var m map[string]any
			if err := json.Unmarshal([]byte(js), &m); err != nil {
				t.Fatalf("invalid SSE JSON %q: %v", js, err)
			}
			if evName == "" {
				evName, _ = m["type"].(string)
			}
			out = append(out, sseItem{event: evName, data: m})
		}
		for _, line := range strings.Split(raw, "\n") {
			line = strings.TrimRight(line, "\r")
			if line == "" {
				flush()
				continue
			}
			if strings.HasPrefix(line, "event:") {
				curEv = strings.TrimSpace(strings.TrimPrefix(line, "event:"))
			} else if strings.HasPrefix(line, "data:") {
				dataLines = append(dataLines, strings.TrimSpace(strings.TrimPrefix(line, "data:")))
			}
		}
		flush()
		return out
	}

	assertMultiRoundTrace := func(label, sse string) {
		t.Helper()
		events := parseSSEEvents(sse)
		sawReasoning := false
		sawNarration := false
		wsSearchingIdx := -1
		msg1Idx := -1
		var outIdxs []int
		var completedResp map[string]any

		for idx, ev := range events {
			switch ev.event {
			case "response.reasoning_text.delta":
				if d, _ := ev.data["delta"].(string); strings.Contains(d, "先搜索资料") {
					sawReasoning = true
				}
			case "response.output_text.delta":
				d, _ := ev.data["delta"].(string)
				if strings.Contains(d, "我来帮你查一下") {
					sawNarration = true
				}
				if strings.Contains(d, "最终答案：42。") {
					msg1Idx = idx
				}
			case "response.web_search_call.searching":
				wsSearchingIdx = idx
			case "response.output_item.added":
				if oi, ok := ev.data["output_index"].(float64); ok {
					outIdxs = append(outIdxs, int(oi))
				}
			case "response.completed":
				completedResp, _ = ev.data["response"].(map[string]any)
			}
		}

		if !sawReasoning || !sawNarration || wsSearchingIdx == -1 || msg1Idx == -1 || wsSearchingIdx >= msg1Idx || completedResp == nil {
			t.Fatalf("%s: missing/misordered events (reason=%v narr=%v wsIdx=%d msg1Idx=%d completed=%v)\n%s",
				label, sawReasoning, sawNarration, wsSearchingIdx, msg1Idx, completedResp != nil, sse)
		}
		for i := 1; i < len(outIdxs); i++ {
			if outIdxs[i] <= outIdxs[i-1] {
				t.Fatalf("%s: output_index not strictly monotonic: %v", label, outIdxs)
			}
		}
		outText, _ := completedResp["output_text"].(string)
		if outText != "最终答案：42。" {
			t.Fatalf("%s: completed.output_text = %q, want ONLY final round %q", label, outText, "最终答案：42。")
		}
		if strings.Contains(outText, "我来帮你查一下") {
			t.Fatalf("%s: completed.output_text must exclude pre-tool narration, got %q", label, outText)
		}
		usageMap, _ := completedResp["usage"].(map[string]any)
		if usageMap["total_tokens"] != float64(45) {
			t.Fatalf("%s: expected accumulated total_tokens=45 across sub-turns, got %+v", label, usageMap)
		}
	}

	mockSearchClient := &http.Client{
		Transport: gatewayRoundTripFunc(func(r *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"results":[{"title":"Answer","url":"https://example.com/42","content":"42"}]}`)),
				Request:    r,
			}, nil
		}),
	}

	// 1. External Open Responses provider multi-round reasoning -> narration -> web_search -> final answer
	oaiRound := 0
	mockExt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		oaiRound++
		w.Header().Set("Content-Type", "text/event-stream")
		if oaiRound == 1 {
			_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"rs_e0\",\"type\":\"reasoning\",\"status\":\"in_progress\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.reasoning_text.delta\ndata: {\"type\":\"response.reasoning_text.delta\",\"item_id\":\"rs_e0\",\"output_index\":0,\"delta\":\"先搜索资料\"}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"rs_e0\",\"type\":\"reasoning\",\"status\":\"completed\",\"content\":[{\"type\":\"reasoning_text\",\"text\":\"先搜索资料\"}]}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"id\":\"msg_e0\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_e0\",\"output_index\":1,\"delta\":\"我来帮你查一下最新结果，请稍候...\"}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"id\":\"msg_e0\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"我来帮你查一下最新结果，请稍候...\"}]}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":2,\"item\":{\"id\":\"fc_e0\",\"type\":\"function_call\",\"call_id\":\"call_e0\",\"name\":\"web_search\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":2,\"item\":{\"id\":\"fc_e0\",\"type\":\"function_call\",\"call_id\":\"call_e0\",\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"42\\\"}\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r_e1\",\"object\":\"response\",\"status\":\"completed\",\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15}}}\n\n")
			return
		}
		_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"msg_e1\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\"}}\n\n")
		_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_e1\",\"output_index\":0,\"delta\":\"最终答案：42。\"}\n\n")
		_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"msg_e1\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"最终答案：42。\"}]}}\n\n")
		_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r_e2\",\"object\":\"response\",\"status\":\"completed\",\"usage\":{\"input_tokens\":20,\"output_tokens\":10,\"total_tokens\":30}}}\n\n")
	}))
	defer mockExt.Close()

	cfg := baseTestConfig()
	cfg.ConsolePath = "/c-testconsole999999999"
	cfg.AdminToken = "admin-nar-tok"
	cfg.WorkerToken = "worker-nar-tok"
	cfg.WorkerHeartbeatTimeout = 30 * time.Second
	cfg.DataDir = t.TempDir()
	staticDir := filepath.Join("..", "..", "static")
	r := NewRouter(cfg, os.DirFS(staticDir), sandbox.Options{
		EnablePySandbox: cfg.EnablePySandbox,
		HTTPClient:      mockSearchClient,
	})
	srv := httptest.NewServer(r)
	defer srv.Close()
	webClient := newTestWebClient(t, srv.URL)

	setReq, _ := http.NewRequest(http.MethodPost, srv.URL+cfg.ConsolePath+"/api/settings", strings.NewReader(`{"search_engine":"tavily","search_api_key":"tvly-cat","search_base_url":"https://api.tavily.com/search"}`))
	setReq.Header.Set("Content-Type", "application/json")
	setReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	setResp, err := http.DefaultClient.Do(setReq)
	if err != nil {
		t.Fatal(err)
	}
	setResp.Body.Close()

	addReq, _ := http.NewRequest(http.MethodPost, srv.URL+cfg.ConsolePath+"/api/providers", strings.NewReader(`{"name":"ExtNar","base_url":"`+mockExt.URL+`/v1","api_key":"sk-nar123456","model_id":"ext-nar","context_length":131072}`))
	addReq.Header.Set("Content-Type", "application/json")
	addReq.Header.Set("X-Admin-Token", cfg.AdminToken)
	addResp, err := http.DefaultClient.Do(addReq)
	if err != nil {
		t.Fatal(err)
	}
	addResp.Body.Close()

	extResp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"ext-nar","input":"查一下42","tools":[{"type":"web_search"}],"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	extBytes, _ := io.ReadAll(extResp.Body)
	extResp.Body.Close()
	assertMultiRoundTrace("openai-provider", string(extBytes))

	// 2. Relay WS worker multi-round narration -> web_search -> final answer
	conn := dialTestRelayWorker(t, srv.URL, cfg.WorkerToken, relay.WorkerFrame{
		Type:   "register",
		NodeID: "nar-relay-node",
		Models: []relay.WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
	})
	defer conn.Close()

	relayDone := make(chan struct{})
	go func() {
		defer close(relayDone)
		for i := 0; i < 2; i++ {
			var req relay.HubFrame
			if err := conn.ReadJSON(&req); err != nil {
				return
			}
			if req.Type != "responses_req" {
				i--
				continue
			}
			if i == 0 {
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type: "responses_event", RequestID: req.RequestID, Event: "response.output_item.added",
					Data: map[string]any{"type": "response.output_item.added", "output_index": 0, "item": map[string]any{"id": "rs_r0", "type": "reasoning"}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type: "responses_event", RequestID: req.RequestID, Event: "response.reasoning_summary_text.delta",
					Data: map[string]any{"type": "response.reasoning_summary_text.delta", "item_id": "rs_r0", "output_index": 0, "delta": "先搜索资料"},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type: "responses_event", RequestID: req.RequestID, Event: "response.output_item.done",
					Data: map[string]any{"type": "response.output_item.done", "output_index": 0, "item": map[string]any{"id": "rs_r0", "type": "reasoning", "summary": []any{map[string]any{"type": "summary_text", "text": "先搜索资料"}}}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type: "responses_event", RequestID: req.RequestID, Event: "response.output_item.added",
					Data: map[string]any{"type": "response.output_item.added", "output_index": 1, "item": map[string]any{"id": "msg_r0", "type": "message", "role": "assistant"}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type: "responses_event", RequestID: req.RequestID, Event: "response.output_text.delta",
					Data: map[string]any{"type": "response.output_text.delta", "item_id": "msg_r0", "output_index": 1, "delta": "我来帮你查一下最新结果，请稍候..."},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type: "responses_event", RequestID: req.RequestID, Event: "response.output_item.done",
					Data: map[string]any{"type": "response.output_item.done", "output_index": 1, "item": map[string]any{"id": "msg_r0", "type": "message", "role": "assistant", "content": []any{map[string]any{"type": "output_text", "text": "我来帮你查一下最新结果，请稍候..."}}}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type: "responses_event", RequestID: req.RequestID, Event: "response.output_item.added",
					Data: map[string]any{"type": "response.output_item.added", "output_index": 2, "item": map[string]any{"id": "fc_r0", "type": "function_call", "call_id": "call_r0", "name": "web_search"}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type: "responses_event", RequestID: req.RequestID, Event: "response.output_item.done",
					Data: map[string]any{"type": "response.output_item.done", "output_index": 2, "item": map[string]any{"id": "fc_r0", "type": "function_call", "call_id": "call_r0", "name": "web_search", "arguments": `{"query":"42"}`}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type: "responses_done", RequestID: req.RequestID,
					Response: map[string]any{"id": "r_r1", "object": "response", "status": "completed", "usage": map[string]any{"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}},
				})
			} else {
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type: "responses_event", RequestID: req.RequestID, Event: "response.output_item.added",
					Data: map[string]any{"type": "response.output_item.added", "output_index": 0, "item": map[string]any{"id": "msg_r1", "type": "message", "role": "assistant"}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type: "responses_event", RequestID: req.RequestID, Event: "response.output_text.delta",
					Data: map[string]any{"type": "response.output_text.delta", "item_id": "msg_r1", "output_index": 0, "delta": "最终答案：42。"},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type: "responses_event", RequestID: req.RequestID, Event: "response.output_item.done",
					Data: map[string]any{"type": "response.output_item.done", "output_index": 0, "item": map[string]any{"id": "msg_r1", "type": "message", "role": "assistant", "content": []any{map[string]any{"type": "output_text", "text": "最终答案：42。"}}}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type: "responses_done", RequestID: req.RequestID,
					Response: map[string]any{"id": "r_r2", "object": "response", "status": "completed", "output_text": "最终答案：42。", "usage": map[string]any{"input_tokens": 20, "output_tokens": 10, "total_tokens": 30}},
				})
			}
		}
	}()

	relResp, err := webClient.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"model":"TinkMind-1.3B","input":"查一下42","tools":[{"type":"web_search"}],"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	relBytes, _ := io.ReadAll(relResp.Body)
	relResp.Body.Close()
	<-relayDone
	assertMultiRoundTrace("relay-worker", string(relBytes))

	// 3. MyLLM direct proxy mode (/v1/responses multi-subturn)
	pyRound := 0
	mockPy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Path {
		case "/api/health":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok","model_name":"TinkMind-1.3B","model_loaded":true}`))
		case "/v1/responses":
			pyRound++
			w.Header().Set("Content-Type", "text/event-stream")
			if pyRound == 1 {
				_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"rs_p0\",\"type\":\"reasoning\"}}\n\n")
				_, _ = io.WriteString(w, "event: response.reasoning_summary_text.delta\ndata: {\"type\":\"response.reasoning_summary_text.delta\",\"item_id\":\"rs_p0\",\"output_index\":0,\"delta\":\"先搜索资料\"}\n\n")
				_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"rs_p0\",\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"先搜索资料\"}]}}\n\n")
				_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"id\":\"msg_p0\",\"type\":\"message\",\"role\":\"assistant\"}}\n\n")
				_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_p0\",\"output_index\":1,\"delta\":\"我来帮你查一下最新结果，请稍候...\"}\n\n")
				_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"id\":\"msg_p0\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"我来帮你查一下最新结果，请稍候...\"}]}}\n\n")
				_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":2,\"item\":{\"id\":\"fc_p0\",\"type\":\"function_call\",\"call_id\":\"call_p0\",\"name\":\"web_search\"}}\n\n")
				_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":2,\"item\":{\"id\":\"fc_p0\",\"type\":\"function_call\",\"call_id\":\"call_p0\",\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"42\\\"}\"}}\n\n")
				_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r_p1\",\"object\":\"response\",\"status\":\"completed\",\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15}}}\n\n")
				return
			}
			_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"msg_p1\",\"type\":\"message\",\"role\":\"assistant\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_p1\",\"output_index\":0,\"delta\":\"最终答案：42。\"}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"msg_p1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"最终答案：42。\"}]}}\n\n")
			_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r_p2\",\"object\":\"response\",\"status\":\"completed\",\"usage\":{\"input_tokens\":20,\"output_tokens\":10,\"total_tokens\":30}}}\n\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockPy.Close()

	myLLMCfg := baseTestConfig()
	myLLMCfg.BackendURL = mockPy.URL
	myLLMCfg.ConsolePath = "/c-testconsole999999999"
	myLLMCfg.AdminToken = "admin-myllm-tok"
	myLLMCfg.DataDir = t.TempDir()
	rMyLLM := NewRouter(myLLMCfg, os.DirFS(staticDir), sandbox.Options{
		EnablePySandbox: myLLMCfg.EnablePySandbox,
		HTTPClient:      mockSearchClient,
	})
	setPyReq := httptest.NewRequest(http.MethodPost, myLLMCfg.ConsolePath+"/api/settings", strings.NewReader(`{"search_engine":"tavily","search_api_key":"tvly-py","search_base_url":"https://api.tavily.com/search"}`))
	setPyReq.Header.Set("Content-Type", "application/json")
	setPyReq.Header.Set("X-Admin-Token", myLLMCfg.AdminToken)
	setPyRec := httptest.NewRecorder()
	rMyLLM.ServeHTTP(setPyRec, setPyReq)

	sidMyLLM := newTestWebSessionCookie(t, rMyLLM)
	myReq := attachTestWebSession(httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"TinkMind-1.3B","input":"查一下42","tools":[{"type":"web_search"}],"stream":true}`)), sidMyLLM)
	myReq.Header.Set("Content-Type", "application/json")
	myRec := httptest.NewRecorder()
	rMyLLM.ServeHTTP(myRec, myReq)
	if myRec.Code != http.StatusOK {
		t.Fatalf("myllm stream status=%d body=%s", myRec.Code, myRec.Body.String())
	}
	assertMultiRoundTrace("myllm", myRec.Body.String())
}
