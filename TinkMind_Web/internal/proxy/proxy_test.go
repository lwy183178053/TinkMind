package proxy

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"

	"tinkmind_web/internal/config"
	"tinkmind_web/internal/providers"
	"tinkmind_web/internal/relay"
	"tinkmind_web/internal/sandbox"
)

func dialProxyTestRelayWorker(t *testing.T, hub *relay.Hub, token string, reg relay.WorkerFrame) *websocket.Conn {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(hub.HandleWorkerWS))
	t.Cleanup(srv.Close)

	wsURL := "ws" + strings.TrimPrefix(srv.URL, "http")
	conn, _, err := websocket.DefaultDialer.Dial(wsURL, http.Header{"X-Worker-Token": {token}})
	if err != nil {
		t.Fatalf("dial relay failed: %v", err)
	}
	t.Cleanup(func() { _ = conn.Close() })

	if err := conn.WriteJSON(reg); err != nil {
		t.Fatalf("write register failed: %v", err)
	}
	var ack relay.HubFrame
	if err := conn.ReadJSON(&ack); err != nil || ack.Type != "registered" {
		t.Fatalf("unexpected register ack: %+v err=%v", ack, err)
	}
	return conn
}

type parsedOpenSSE struct {
	event string
	data  map[string]any
}

func parseOpenResponsesSSE(t *testing.T, sse string) []parsedOpenSSE {
	t.Helper()
	var out []parsedOpenSSE
	curEv := ""
	var dataLines []string
	flush := func() {
		if len(dataLines) == 0 {
			curEv = ""
			return
		}
		raw := strings.TrimSpace(strings.Join(dataLines, "\n"))
		evName := curEv
		curEv = ""
		dataLines = nil
		if raw == "" || raw == "[DONE]" {
			return
		}
		var m map[string]any
		if err := json.Unmarshal([]byte(raw), &m); err != nil {
			t.Fatalf("invalid SSE JSON %q: %v", raw, err)
		}
		if evName == "" {
			evName = asString(m["type"])
		}
		out = append(out, parsedOpenSSE{event: evName, data: m})
	}
	for _, line := range strings.Split(sse, "\n") {
		line = strings.TrimRight(line, "\r")
		if line == "" {
			flush()
			continue
		}
		if strings.HasPrefix(line, ":") {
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

func TestResolveUsableModelsAndNoPhantomFallback(t *testing.T) {
	dir := t.TempDir()
	store, err := providers.NewStore(dir)
	if err != nil {
		t.Fatalf("NewStore failed: %v", err)
	}

	// 1. Only external provider configured -> phantom TinkMind-1.3B must NOT appear in CheckHealth or /v1/models
	if _, err := store.Upsert(providers.ProviderInput{
		Name:          "Ext",
		BaseURL:       "https://api.example.com/v1",
		APIKey:        "sk-test12345678",
		ModelID:       "ext-gpt-4o",
		ContextLength: 65536,
	}); err != nil {
		t.Fatalf("Upsert failed: %v", err)
	}

	cfg := config.Config{
		ModelName:            "TinkMind-1.3B",
		DefaultContextLength: config.DefaultContextLength,
		Models: []config.ModelSpec{
			{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: config.DefaultContextLength, Description: "128K"},
		},
	}
	svc := NewService(cfg, sandbox.Options{}, nil, store)

	health := svc.CheckHealth(context.Background())
	if health.Mode != "provider" || len(health.Models) != 1 || health.Models[0].ID != "ext-gpt-4o" || health.Models[0].Source != "provider" {
		t.Fatalf("expected only ext-gpt-4o without phantom fallback, got %+v", health)
	}

	rec := httptest.NewRecorder()
	svc.HandleOpenAIModels(rec, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if rec.Code != http.StatusOK || strings.Contains(rec.Body.String(), "TinkMind-1.3B") || !strings.Contains(rec.Body.String(), `"ext-gpt-4o"`) {
		t.Fatalf("/v1/models mismatch: %s", rec.Body.String())
	}

	// 2. Relay worker active AND BackendURL configured -> BackendURL must NOT be probed when len(relayModels) > 0
	var backendHits atomic.Int32
	mockPy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		backendHits.Add(1)
		switch r.URL.Path {
		case "/api/health":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok","model_name":"LoopMind-1.3B","model_loaded":true}`))
		case "/v1/responses":
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_py\",\"object\":\"response\",\"status\":\"in_progress\",\"output\":[]}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"msg_py\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[]}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_py\",\"output_index\":0,\"content_index\":0,\"delta\":\"from-direct-myllm\"}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"msg_py\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"from-direct-myllm\"}]}}\n\n")
			_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_py\",\"object\":\"response\",\"status\":\"completed\",\"output_text\":\"from-direct-myllm\",\"tinkmind\":{\"avg_exit_steps\":1.2}}}\n\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockPy.Close()

	hub := relay.NewHub("tok-1", 30*time.Second)
	_ = dialProxyTestRelayWorker(t, hub, "tok-1", relay.WorkerFrame{
		Type:   "register",
		NodeID: "n1",
		Models: []relay.WorkerModel{{ID: "TinkMind-Lite", Name: "TinkMind-Lite", ContextLength: 65536}},
	})

	cfgWithBackend := cfg
	cfgWithBackend.BackendURL = mockPy.URL
	svc2 := NewService(cfgWithBackend, sandbox.Options{}, hub, store)

	h2 := svc2.CheckHealth(context.Background())
	if h2.Mode != "relay" || len(h2.Models) != 2 || backendHits.Load() != 0 {
		t.Fatalf("expected relay+provider without BackendURL probe, hits=%d health=%+v", backendHits.Load(), h2)
	}
	mRec := httptest.NewRecorder()
	svc2.HandleOpenAIModels(mRec, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if backendHits.Load() != 0 || !strings.Contains(mRec.Body.String(), `"TinkMind-Lite"`) || !strings.Contains(mRec.Body.String(), `"ext-gpt-4o"`) || strings.Contains(mRec.Body.String(), `"TinkMind-1.3B"`) {
		t.Fatalf("unexpected /v1/models with relay+provider, hits=%d body=%s", backendHits.Load(), mRec.Body.String())
	}

	// 3. HandleOpenResponses targeting TinkMind-1.3B (misses relay & provider) probes BackendURL /v1/responses directly
	respReq := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	respRec := httptest.NewRecorder()
	svc2.HandleOpenResponses(respRec, respReq, []byte(`{"model":"TinkMind-1.3B","input":"hi","stream":true}`))
	if backendHits.Load() == 0 || !strings.Contains(respRec.Body.String(), "from-direct-myllm") || !strings.Contains(respRec.Body.String(), `"avg_exit_steps":1.2`) {
		t.Fatalf("expected HandleOpenResponses to probe BackendURL directly when relay & provider miss, hits=%d body=%s", backendHits.Load(), respRec.Body.String())
	}
}

func TestOpenResponsesEndpointResolutionAndFallback(t *testing.T) {
	if got := openAIResponsesEndpointFor("https://api.deepseek.com"); got != "https://api.deepseek.com/responses" {
		t.Fatalf("root base URL endpoint = %q, want /responses", got)
	}
	if got := openAIResponsesEndpointFor("https://api.example.com/v1/"); got != "https://api.example.com/v1/responses" {
		t.Fatalf("/v1 base URL endpoint = %q, want /v1/responses", got)
	}
	if got := openAIResponsesEndpointFor("https://api.example.com/custom/responses"); got != "https://api.example.com/custom/responses" {
		t.Fatalf("/responses suffix endpoint = %q", got)
	}
	if fb := openAIResponsesFallbackFor("https://api.example.com"); fb != "https://api.example.com/v1/responses" {
		t.Fatalf("root fallback = %q, want /v1/responses", fb)
	}
	if fb := openAIResponsesFallbackFor("https://api.example.com/v1"); fb != "" {
		t.Fatalf("/v1 fallback = %q, want empty", fb)
	}

	// Root URL hits /responses first, and falls back once to /v1/responses on 404
	var seenPaths []string
	mockFallback := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenPaths = append(seenPaths, r.URL.Path)
		if r.URL.Path == "/responses" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		if r.URL.Path == "/v1/responses" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"resp_fb","object":"response","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"fallback-ok"}]}]}`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer mockFallback.Close()

	svc := NewService(config.Config{
		OpenAIBaseURL: mockFallback.URL,
		OpenAIAPIKey:  "sk-fb",
		OpenAIModel:   "fb-model",
	}, sandbox.Options{}, nil, nil)
	rec := httptest.NewRecorder()
	svc.HandleOpenResponses(rec, httptest.NewRequest(http.MethodPost, "/v1/responses", nil), []byte(`{"model":"fb-model","input":"hi","stream":false}`))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "fallback-ok") {
		t.Fatalf("fallback failed: code=%d body=%s", rec.Code, rec.Body.String())
	}
	if len(seenPaths) != 2 || seenPaths[0] != "/responses" || seenPaths[1] != "/v1/responses" {
		t.Fatalf("expected [/responses, /v1/responses], got %v", seenPaths)
	}
}

func TestOpenResponsesPayloadsIsolationAndReasoningRetry(t *testing.T) {
	var seenPayloads []map[string]any
	rejectReasoning := true
	mockExt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/responses" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		var payload map[string]any
		_ = json.NewDecoder(r.Body).Decode(&payload)
		seenPayloads = append(seenPayloads, payload)

		if rejectReasoning {
			if _, hasReas := payload["reasoning"]; hasReas {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				_, _ = w.Write([]byte(`{"error":{"message":"Unsupported parameter: reasoning"}}`))
				return
			}
		}

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"id":"resp_ext",
			"object":"response",
			"status":"completed",
			"output":[{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"ext-ok"}]}],
			"tinkmind":{"avg_exit_steps":9.9}
		}`))
	}))
	defer mockExt.Close()

	store, err := providers.NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.Upsert(providers.ProviderInput{
		Name:          "ExtIso",
		BaseURL:       mockExt.URL + "/v1",
		APIKey:        "sk-iso123456",
		ModelID:       "ext-iso",
		ContextLength: 131072,
	}); err != nil {
		t.Fatal(err)
	}

	svc := NewService(config.Config{ModelName: "TinkMind-1.3B"}, sandbox.Options{}, nil, store)
	reqBody := `{
		"model":"ext-iso",
		"input":[
			{"type":"reasoning","id":"rs_prev","summary":[{"type":"summary_text","text":"prior think"}]},
			{"type":"web_search_call","id":"ws_prev","action":{"type":"search","query":"Go 1.24"},"results":[{"title":"Go Release","snippet":"Faster maps","url":"https://go.dev"}]},
			{"type":"web_search_call","id":"ws_empty"},
			{"type":"function_call","id":"fc_orphan_ws","call_id":"call_orphan_ws","name":"web_search","arguments":"{\"query\":\"x\"}"},
			{"type":"function_call","id":"fc_calc","call_id":"call_calc","name":"calculator","arguments":"{\"expression\":\"1+1\"}"},
			{"type":"function_call_output","call_id":"call_calc","output":"{\"result\":2}"},
			{"type":"message","role":"user","content":"continue"}
		],
		"reasoning":{"effort":"high"},
		"enable_thinking":true,
		"early_exit_threshold":0.92,
		"repetition_penalty":1.15,
		"top_k":40,
		"no_repeat_ngram_size":3,
		"frequency_penalty":0.5,
		"stream":false
	}`
	rec := httptest.NewRecorder()
	svc.HandleOpenResponses(rec, httptest.NewRequest(http.MethodPost, "/v1/responses", nil), []byte(reqBody))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 after reasoning retry, got %d body=%s", rec.Code, rec.Body.String())
	}

	var out map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if out["output_text"] != "ext-ok" {
		t.Fatalf("unexpected output_text: %+v", out)
	}
	if _, hasTM := out["tinkmind"]; hasTM {
		t.Fatalf("external response must strip tinkmind metrics, got %+v", out["tinkmind"])
	}

	if len(seenPayloads) != 2 {
		t.Fatalf("expected 2 attempts (initial with reasoning + retry without), got %d", len(seenPayloads))
	}
	if _, has := seenPayloads[0]["reasoning"]; !has {
		t.Fatalf("first attempt should include reasoning")
	}
	if _, has := seenPayloads[1]["reasoning"]; has {
		t.Fatalf("retry attempt must omit reasoning")
	}

	for i, p := range seenPayloads {
		for _, forbidden := range []string{"early_exit_threshold", "enable_thinking", "repetition_penalty", "top_k", "no_repeat_ngram_size", "frequency_penalty"} {
			if _, exists := p[forbidden]; exists {
				t.Fatalf("payload[%d] leaked internal field %q: %+v", i, forbidden, p)
			}
		}
	}

	// Verify prepareUpstreamInput translated web_search_call, dropped empty ws & orphan web_search fc, and preserved reasoning + paired fc/fco
	sentInput, _ := seenPayloads[1]["input"].([]any)
	var sawReasoning, sawWSSummary, sawOrphanWS, sawCalcFC bool
	for _, itRaw := range sentInput {
		it, _ := itRaw.(map[string]any)
		switch it["type"] {
		case "reasoning":
			sawReasoning = true
		case "web_search_call":
			t.Fatalf("raw web_search_call must not be sent upstream: %+v", it)
		case "message":
			if c, _ := it["content"].(string); strings.Contains(c, "[web_search: Go 1.24]") && strings.Contains(c, "Faster maps") {
				sawWSSummary = true
			}
		case "function_call":
			if it["call_id"] == "call_orphan_ws" {
				sawOrphanWS = true
			}
			if it["call_id"] == "call_calc" {
				sawCalcFC = true
			}
		}
	}
	if !sawReasoning || !sawWSSummary || sawOrphanWS || !sawCalcFC {
		t.Fatalf("unexpected sanitized input: reasoning=%v wsSummary=%v orphanWS=%v calcFC=%v input=%+v", sawReasoning, sawWSSummary, sawOrphanWS, sawCalcFC, sentInput)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func TestOpenResponsesServerWebSearchLoopAndOverride(t *testing.T) {
	mockSearchClient := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"results":[{"title":"Go 1.24","url":"https://go.dev/doc/go1.24","content":"Generic type aliases"}]}`)),
				Request:    r,
			}, nil
		}),
	}

	store, err := providers.NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	se := "tavily"
	sak := "tvly-test-key"
	surl := "https://api.tavily.com/search"
	if _, err := store.UpdateSettings(providers.SettingsInput{
		SearchEngine:  &se,
		SearchAPIKey:  &sak,
		SearchBaseURL: &surl,
	}); err != nil {
		t.Fatal(err)
	}

	// 1. Streaming server web_search loop with DeepSeek-style reasoning preservation & monotonic output_index
	var subTurnInputs [][]any
	var subTurnTools [][]any
	streamRound := 0
	mockDS := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		_ = json.NewDecoder(r.Body).Decode(&payload)
		inp, _ := payload["input"].([]any)
		subTurnInputs = append(subTurnInputs, inp)
		tls, _ := payload["tools"].([]any)
		subTurnTools = append(subTurnTools, tls)

		isStream, _ := payload["stream"].(bool)
		if !isStream {
			streamRound++
			w.Header().Set("Content-Type", "application/json")
			if streamRound == 1 {
				_, _ = w.Write([]byte(`{
					"id":"resp_sync_1","object":"response","status":"completed",
					"output":[
						{"id":"rs_sync_0","type":"reasoning","encrypted_content":"enc_abc","summary":[{"type":"summary_text","text":"need search"}]},
						{"id":"fc_sync_0","type":"function_call","call_id":"call_ws_sync","name":"web_search","arguments":"{\"query\":\"Go 1.24\"}"}
					],
					"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15}
				}`))
				return
			}
			_, _ = w.Write([]byte(`{
				"id":"resp_sync_2","object":"response","status":"completed",
				"output":[{"id":"msg_sync_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"Go 1.24 supports generic type aliases."}]}],
				"usage":{"input_tokens":20,"output_tokens":8,"total_tokens":28}
			}`))
			return
		}

		streamRound++
		w.Header().Set("Content-Type", "text/event-stream")
		if streamRound == 1 {
			_, _ = io.WriteString(w, "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"status\":\"in_progress\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"rs_1\",\"type\":\"reasoning\",\"status\":\"in_progress\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.reasoning_text.delta\ndata: {\"type\":\"response.reasoning_text.delta\",\"item_id\":\"rs_1\",\"output_index\":0,\"delta\":\"先查一下\"}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"rs_1\",\"type\":\"reasoning\",\"status\":\"completed\",\"encrypted_content\":\"enc_stream_1\",\"content\":[{\"type\":\"reasoning_text\",\"text\":\"先查一下\"}]}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"id\":\"fc_ws_1\",\"type\":\"function_call\",\"call_id\":\"call_ws_1\",\"name\":\"web_search\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_ws_1\",\"output_index\":1,\"delta\":\"{\\\"query\\\":\\\"Go 1.24\\\"}\"}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"id\":\"fc_ws_1\",\"type\":\"function_call\",\"call_id\":\"call_ws_1\",\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"Go 1.24\\\"}\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"id\":\"rs_1\",\"type\":\"reasoning\",\"encrypted_content\":\"enc_stream_1\",\"content\":[{\"type\":\"reasoning_text\",\"text\":\"先查一下\"}]},{\"id\":\"fc_ws_1\",\"type\":\"function_call\",\"call_id\":\"call_ws_1\",\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"Go 1.24\\\"}\"}],\"usage\":{\"input_tokens\":10,\"output_tokens\":4,\"total_tokens\":14}}}\n\n")
			return
		}
		_, _ = io.WriteString(w, "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r2\",\"object\":\"response\",\"status\":\"in_progress\"}}\n\n")
		_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"msg_2\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[]}}\n\n")
		_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_2\",\"output_index\":0,\"content_index\":0,\"delta\":\"已查到 Go 1.24。\"}\n\n")
		_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"msg_2\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"已查到 Go 1.24。\"}]}}\n\n")
		_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r2\",\"object\":\"response\",\"status\":\"completed\",\"usage\":{\"input_tokens\":25,\"output_tokens\":7,\"total_tokens\":32}}}\n\n")
	}))
	defer mockDS.Close()

	if _, err := store.Upsert(providers.ProviderInput{
		Name:          "DS",
		BaseURL:       mockDS.URL,
		APIKey:        "sk-ds123456",
		ModelID:       "deepseek-flash",
		ContextLength: 204800,
	}); err != nil {
		t.Fatal(err)
	}

	svc := NewService(config.Config{}, sandbox.Options{
		HTTPClient: mockSearchClient,
		SearchConfigFn: func() sandbox.SearchConfig {
			st := store.GetSettings()
			return sandbox.SearchConfig{Engine: st.SearchEngine, APIKey: st.SearchAPIKey, BaseURL: st.SearchBaseURL}
		},
	}, nil, store)

	// Streaming check
	streamRec := httptest.NewRecorder()
	svc.HandleOpenResponses(streamRec, httptest.NewRequest(http.MethodPost, "/v1/responses", nil), []byte(`{
		"model":"deepseek-flash",
		"input":"查一下 Go 1.24",
		"tools":[{"type":"web_search"},{"type":"function","name":"calculator","description":"calc","parameters":{"type":"object"}}],
		"stream":true
	}`))
	events := parseOpenResponsesSSE(t, streamRec.Body.String())

	var createdCnt, completedCnt int
	var wsEvents []string
	var outIdxs []int
	var completedResp map[string]any
	for _, ev := range events {
		switch ev.event {
		case "response.created":
			createdCnt++
		case "response.completed":
			completedCnt++
			completedResp, _ = ev.data["response"].(map[string]any)
		case "response.web_search_call.in_progress", "response.web_search_call.searching", "response.web_search_call.completed":
			wsEvents = append(wsEvents, ev.event)
		case "response.output_item.added":
			item, _ := ev.data["item"].(map[string]any)
			if asString(item["type"]) == "function_call" && asString(item["name"]) == "web_search" {
				t.Fatalf("server web_search function_call must NOT be emitted to client")
			}
			if idx, ok := asInt(ev.data["output_index"]); ok {
				outIdxs = append(outIdxs, idx)
			}
		}
	}
	if createdCnt != 1 || completedCnt != 1 {
		t.Fatalf("expected single response.created & response.completed, got created=%d completed=%d", createdCnt, completedCnt)
	}
	if len(wsEvents) != 3 || wsEvents[0] != "response.web_search_call.in_progress" || wsEvents[1] != "response.web_search_call.searching" || wsEvents[2] != "response.web_search_call.completed" {
		t.Fatalf("unexpected web_search_call lifecycle: %v", wsEvents)
	}
	// output_index across sub-turns must be strictly monotonic: 0 (reasoning), 1 (web_search_call), 2 (message)
	if len(outIdxs) != 3 || outIdxs[0] != 0 || outIdxs[1] != 1 || outIdxs[2] != 2 {
		t.Fatalf("expected monotonic output_index [0 1 2], got %v", outIdxs)
	}
	if completedResp == nil || completedResp["output_text"] != "已查到 Go 1.24。" {
		t.Fatalf("unexpected completed response: %+v", completedResp)
	}
	usageMap, _ := completedResp["usage"].(map[string]any)
	if usageMap["input_tokens"] != float64(35) || usageMap["output_tokens"] != float64(11) || usageMap["total_tokens"] != float64(46) {
		t.Fatalf("expected accumulated usage 35/11/46, got %+v", usageMap)
	}

	// Verify DeepSeek-style reasoning item with encrypted_content was preserved in sub-turn 2 upstream input
	if len(subTurnInputs) != 2 {
		t.Fatalf("expected 2 upstream sub-turns, got %d", len(subTurnInputs))
	}
	var preservedReasoning, preservedWSFC, preservedWSOut bool
	for _, itRaw := range subTurnInputs[1] {
		it, _ := itRaw.(map[string]any)
		if it["type"] == "reasoning" && it["encrypted_content"] == "enc_stream_1" {
			preservedReasoning = true
		}
		if it["type"] == "function_call" && it["call_id"] == "call_ws_1" {
			preservedWSFC = true
		}
		if it["type"] == "function_call_output" && it["call_id"] == "call_ws_1" && strings.Contains(asString(it["output"]), "Generic type aliases") {
			preservedWSOut = true
		}
	}
	if !preservedReasoning || !preservedWSFC || !preservedWSOut {
		t.Fatalf("sub-turn 2 missing preserved reasoning/fc/fco: reas=%v fc=%v fco=%v input=%+v", preservedReasoning, preservedWSFC, preservedWSOut, subTurnInputs[1])
	}

	// Non-stream server web_search loop check
	streamRound = 0
	subTurnInputs = nil
	syncRec := httptest.NewRecorder()
	svc.HandleOpenResponses(syncRec, httptest.NewRequest(http.MethodPost, "/v1/responses", nil), []byte(`{
		"model":"deepseek-flash",
		"input":"查一下 Go 1.24",
		"tools":[{"type":"web_search"}],
		"stream":false
	}`))
	if syncRec.Code != http.StatusOK {
		t.Fatalf("sync web_search status=%d body=%s", syncRec.Code, syncRec.Body.String())
	}
	var syncOut map[string]any
	_ = json.Unmarshal(syncRec.Body.Bytes(), &syncOut)
	if syncOut["output_text"] != "Go 1.24 supports generic type aliases." {
		t.Fatalf("sync web_search output_text=%v", syncOut["output_text"])
	}
	syncUsage, _ := syncOut["usage"].(map[string]any)
	if syncUsage["total_tokens"] != float64(43) {
		t.Fatalf("expected sync accumulated usage total=43, got %+v", syncUsage)
	}
	// Verify reasoning encrypted_content preserved in sync sub-turn 2
	if len(subTurnInputs) != 2 || subTurnInputs[1][1].(map[string]any)["encrypted_content"] != "enc_abc" {
		t.Fatalf("sync sub-turn 2 missing encrypted_content reasoning: %+v", subTurnInputs)
	}

	// 2. Same-name client override: {"type":"function","name":"web_search"} suppresses server execution & deduplicates tools
	subTurnTools = nil
	mockOverride := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		_ = json.NewDecoder(r.Body).Decode(&payload)
		tls, _ := payload["tools"].([]any)
		subTurnTools = append(subTurnTools, tls)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"id":"resp_ov","object":"response","status":"completed",
			"output":[{"id":"fc_ov","type":"function_call","call_id":"call_ov","name":"web_search","arguments":"{\"query\":\"client override\"}"}]
		}`))
	}))
	defer mockOverride.Close()
	if _, err := store.Upsert(providers.ProviderInput{
		Name:          "DSOv",
		BaseURL:       mockOverride.URL,
		APIKey:        "sk-ov123456",
		ModelID:       "ov-model",
		ContextLength: 131072,
	}); err != nil {
		t.Fatal(err)
	}
	ovRec := httptest.NewRecorder()
	svc.HandleOpenResponses(ovRec, httptest.NewRequest(http.MethodPost, "/v1/responses", nil), []byte(`{
		"model":"ov-model",
		"input":"test override",
		"tools":[
			{"type":"web_search"},
			{"type":"function","name":"web_search","description":"client web search","parameters":{"type":"object"}}
		],
		"stream":false
	}`))
	if ovRec.Code != http.StatusOK {
		t.Fatalf("override status=%d body=%s", ovRec.Code, ovRec.Body.String())
	}
	if len(subTurnTools) != 1 || len(subTurnTools[0]) != 1 || subTurnTools[0][0].(map[string]any)["description"] != "client web search" {
		t.Fatalf("expected single deduplicated client web_search tool, got %+v", subTurnTools)
	}
	var ovOut map[string]any
	_ = json.Unmarshal(ovRec.Body.Bytes(), &ovOut)
	ovOutput, _ := ovOut["output"].([]any)
	if len(ovOutput) != 1 || ovOutput[0].(map[string]any)["type"] != "function_call" {
		t.Fatalf("expected client function_call returned directly, got %+v", ovOutput)
	}

	// 3. Server web_search failure recovery -> status:"failed", ok:false, stream continues cleanly
	failRound := 0
	mockFailWS := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		failRound++
		w.Header().Set("Content-Type", "text/event-stream")
		if failRound == 1 {
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"fc_bad\",\"type\":\"function_call\",\"call_id\":\"call_bad\",\"name\":\"web_search\",\"arguments\":\"{}\"}}\n\n")
			_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r_bad1\",\"object\":\"response\"}}\n\n")
			return
		}
		_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_ok\",\"output_index\":0,\"delta\":\"搜索失败但已恢复。\"}\n\n")
		_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r_bad2\",\"object\":\"response\"}}\n\n")
	}))
	defer mockFailWS.Close()
	if _, err := store.Upsert(providers.ProviderInput{
		Name:          "DSFail",
		BaseURL:       mockFailWS.URL,
		APIKey:        "sk-fail123456",
		ModelID:       "fail-ws-model",
		ContextLength: 131072,
	}); err != nil {
		t.Fatal(err)
	}
	failRec := httptest.NewRecorder()
	svc.HandleOpenResponses(failRec, httptest.NewRequest(http.MethodPost, "/v1/responses", nil), []byte(`{
		"model":"fail-ws-model",
		"input":"empty query search",
		"tools":[{"type":"web_search"}],
		"stream":true
	}`))
	failEvents := parseOpenResponsesSSE(t, failRec.Body.String())
	var sawFailedWS, sawRecoveredCompleted bool
	for _, ev := range failEvents {
		if ev.event == "response.output_item.done" {
			it, _ := ev.data["item"].(map[string]any)
			if it["type"] == "web_search_call" && it["status"] == "failed" && it["ok"] == false {
				sawFailedWS = true
			}
		}
		if ev.event == "response.completed" && ev.data["response"].(map[string]any)["output_text"] == "搜索失败但已恢复。" {
			sawRecoveredCompleted = true
		}
	}
	if !sawFailedWS || !sawRecoveredCompleted {
		t.Fatalf("expected failed web_search_call recovery, sawFailed=%v sawCompleted=%v body=%s", sawFailedWS, sawRecoveredCompleted, failRec.Body.String())
	}
}

func TestOpenResponsesTiersErrorsAndProviderProbe(t *testing.T) {
	// 1. Unconnected -> 503; Empty input -> 400
	svcOff := NewService(config.Config{ModelName: "TinkMind-1.3B"}, sandbox.Options{}, nil, nil)

	rec400 := httptest.NewRecorder()
	svcOff.HandleOpenResponses(rec400, httptest.NewRequest(http.MethodPost, "/v1/responses", nil), []byte(`{"model":"TinkMind-1.3B","input":""}`))
	if rec400.Code != http.StatusBadRequest || !strings.Contains(rec400.Body.String(), "invalid_request") {
		t.Fatalf("expected 400 invalid_request, got %d %s", rec400.Code, rec400.Body.String())
	}

	rec503 := httptest.NewRecorder()
	svcOff.HandleOpenResponses(rec503, httptest.NewRequest(http.MethodPost, "/v1/responses", nil), []byte(`{"model":"TinkMind-1.3B","input":"hi"}`))
	if rec503.Code != http.StatusServiceUnavailable || !strings.Contains(rec503.Body.String(), "no_worker_available") {
		t.Fatalf("expected 503 no_worker_available, got %d %s", rec503.Code, rec503.Body.String())
	}

	// 2. Relay tier: client function_call passthrough + mid-stream response.failed
	hub := relay.NewHub("tok-r2", 30*time.Second)
	conn := dialProxyTestRelayWorker(t, hub, "tok-r2", relay.WorkerFrame{
		Type:   "register",
		NodeID: "n-r2",
		Models: []relay.WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
	})
	go func() {
		for round := 0; round < 2; round++ {
			var req relay.HubFrame
			for {
				if err := conn.ReadJSON(&req); err != nil {
					return
				}
				if req.Type == "responses_req" {
					break
				}
			}
			if round == 0 {
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_item.added",
					Data:      map[string]any{"type": "response.output_item.added", "output_index": 0, "item": map[string]any{"id": "fc_c1", "type": "function_call", "call_id": "call_c1", "name": "calculator"}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_event",
					RequestID: req.RequestID,
					Event:     "response.output_item.done",
					Data:      map[string]any{"type": "response.output_item.done", "output_index": 0, "item": map[string]any{"id": "fc_c1", "type": "function_call", "call_id": "call_c1", "name": "calculator", "arguments": `{"expression":"6*7"}`}},
				})
				_ = conn.WriteJSON(relay.WorkerFrame{
					Type:      "responses_done",
					RequestID: req.RequestID,
					Response: map[string]any{
						"id":     "resp_r1",
						"object": "response",
						"status": "completed",
						"output": []any{map[string]any{"id": "fc_c1", "type": "function_call", "call_id": "call_c1", "name": "calculator", "arguments": `{"expression":"6*7"}`}},
						"tinkmind": map[string]any{"avg_exit_steps": 1.8},
					},
				})
			} else {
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

	svcRelay := NewService(config.Config{ModelName: "TinkMind-1.3B"}, sandbox.Options{}, hub, nil)
	r1 := httptest.NewRecorder()
	svcRelay.HandleOpenResponses(r1, httptest.NewRequest(http.MethodPost, "/v1/responses", nil), []byte(`{
		"model":"TinkMind-1.3B",
		"input":"6*7",
		"tools":[{"type":"function","name":"calculator","parameters":{"type":"object"}}],
		"stream":true
	}`))
	evs1 := parseOpenResponsesSSE(t, r1.Body.String())
	lastEv1 := evs1[len(evs1)-1]
	if lastEv1.event != "response.completed" {
		t.Fatalf("expected response.completed, got %+v", lastEv1)
	}
	compResp1 := lastEv1.data["response"].(map[string]any)
	if compResp1["tinkmind"].(map[string]any)["avg_exit_steps"] != 1.8 {
		t.Fatalf("missing tinkmind metrics in relay response: %+v", compResp1)
	}
	if len(compResp1["output"].([]any)) != 1 || compResp1["output"].([]any)[0].(map[string]any)["name"] != "calculator" {
		t.Fatalf("expected calculator function_call passthrough, got %+v", compResp1["output"])
	}

	r2 := httptest.NewRecorder()
	svcRelay.HandleOpenResponses(r2, httptest.NewRequest(http.MethodPost, "/v1/responses", nil), []byte(`{"model":"TinkMind-1.3B","input":"fail","stream":true}`))
	evs2 := parseOpenResponsesSSE(t, r2.Body.String())
	lastEv2 := evs2[len(evs2)-1]
	if lastEv2.event != "response.failed" || lastEv2.data["response"].(map[string]any)["error"].(map[string]any)["message"] != "oom on gpu" {
		t.Fatalf("expected response.failed with oom on gpu, got %+v", lastEv2)
	}

	// 3. TestProvider falls back to POST /responses with max_output_tokens >= 16 when /models returns 404
	var probeBody map[string]any
	var probePath string
	mockProbe := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		probePath = r.URL.Path
		_ = json.NewDecoder(r.Body).Decode(&probeBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"resp_probe","object":"response","status":"completed"}`))
	}))
	defer mockProbe.Close()

	res := svcOff.TestProvider(context.Background(), ProviderTestRequest{
		BaseURL: mockProbe.URL,
		APIKey:  "sk-probe",
		ModelID: "deepseek-flash",
	})
	if !res.OK || probePath != "/responses" || probeBody["max_output_tokens"] != float64(16) || probeBody["input"] != "hi" {
		t.Fatalf("TestProvider probe mismatch: res=%+v path=%q body=%+v", res, probePath, probeBody)
	}
}

func TestParallelWebSearchGroupingAndToolFailureContinuation(t *testing.T) {
	// 1. History passback error mentioning reasoning_text must NOT trigger omitReasoning fallback.
	if isUnsupportedReasoningErr(http.StatusBadRequest, `{"error":{"message":"The `+"`reasoning_text`"+` in the thinking mode must be passed back to the API."}}`) {
		t.Fatalf("reasoning_text passback error must not be treated as unsupported reasoning param")
	}

	// 2. Mock search: first query returns 1 hit, second returns HTTP 202 rate-limit (DDG) + empty others.
	mockSearchClient := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			u := r.URL.String()
			if strings.Contains(u, "duckduckgo.com") && strings.Contains(u, "second") {
				return &http.Response{
					StatusCode: http.StatusAccepted,
					Header:     http.Header{"Content-Type": {"text/html"}},
					Body:       io.NopCloser(strings.NewReader(`<html>challenge</html>`)),
					Request:    r,
				}, nil
			}
			if strings.Contains(u, "duckduckgo.com") {
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"text/html"}},
					Body:       io.NopCloser(strings.NewReader(`<a class='result-link' href='https://www.tinkmind.com'>TinkMind</a><td class='result-snippet'>TinkMind official site</td>`)),
					Request:    r,
				}, nil
			}
			if strings.Contains(u, "news.google.com") {
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"application/xml"}},
					Body:       io.NopCloser(strings.NewReader(`<rss><channel></channel></rss>`)),
					Request:    r,
				}, nil
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"query":{"search":[]}}`)),
				Request:    r,
			}, nil
		}),
	}

	// Strict DeepSeek-like upstream: rejects if any function_call follows a function_call_output without a reasoning item in between.
	validateThinkingGrouping := func(inp []any) error {
		hasReasoningSinceOutput := false
		for i, raw := range inp {
			m, _ := raw.(map[string]any)
			switch asString(m["type"]) {
			case "reasoning":
				hasReasoningSinceOutput = true
			case "function_call":
				if !hasReasoningSinceOutput {
					return fmt.Errorf("item[%d] function_call lacks preceding reasoning (interleaved parallel tool calls): %+v", i, inp)
				}
			case "function_call_output":
				hasReasoningSinceOutput = false
			}
		}
		return nil
	}

	var capturedInputs [][]any
	round := 0
	mockDS := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		_ = json.NewDecoder(r.Body).Decode(&payload)
		inp, _ := payload["input"].([]any)
		capturedInputs = append(capturedInputs, inp)
		round++
		isStream, _ := payload["stream"].(bool)

		if round == 1 {
			if isStream {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"rs_par\",\"type\":\"reasoning\",\"status\":\"in_progress\"}}\n\n")
				_, _ = io.WriteString(w, "event: response.reasoning_text.delta\ndata: {\"type\":\"response.reasoning_text.delta\",\"item_id\":\"rs_par\",\"output_index\":0,\"delta\":\"Let me run two searches.\"}\n\n")
				_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"rs_par\",\"type\":\"reasoning\",\"status\":\"completed\",\"content\":[{\"type\":\"reasoning_text\",\"text\":\"Let me run two searches.\"}],\"encrypted_content\":\"enc_par\"}}\n\n")
				_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"web_search\"}}\n\n")
				_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"first\\\"}\"}}\n\n")
				_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":2,\"item\":{\"id\":\"fc_2\",\"type\":\"function_call\",\"call_id\":\"call_2\",\"name\":\"web_search\"}}\n\n")
				_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":2,\"item\":{\"id\":\"fc_2\",\"type\":\"function_call\",\"call_id\":\"call_2\",\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"second\\\"}\"}}\n\n")
				_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r_par_1\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"id\":\"rs_par\",\"type\":\"reasoning\",\"content\":[{\"type\":\"reasoning_text\",\"text\":\"Let me run two searches.\"}],\"encrypted_content\":\"enc_par\"},{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"first\\\"}\"},{\"id\":\"fc_2\",\"type\":\"function_call\",\"call_id\":\"call_2\",\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"second\\\"}\"}],\"usage\":{\"input_tokens\":10,\"output_tokens\":8,\"total_tokens\":18}}}\n\n")
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"id":"r_par_s1","object":"response","status":"completed","output":[{"id":"rs_par","type":"reasoning","content":[{"type":"reasoning_text","text":"two searches"}],"encrypted_content":"enc_par"},{"id":"fc_1","type":"function_call","call_id":"call_1","name":"web_search","arguments":"{\"query\":\"first\"}"},{"id":"fc_2","type":"function_call","call_id":"call_2","name":"web_search","arguments":"{\"query\":\"second\"}"}],"usage":{"input_tokens":10,"output_tokens":8,"total_tokens":18}}`)
			return
		}

		if err := validateThinkingGrouping(inp); err != nil {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(w, `{"error":{"message":"The `+"`reasoning_text`"+` in the thinking mode must be passed back to the API.","type":"invalid_request_error"}}`)
			return
		}

		if isStream {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"msg_ok\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[]}}\n\n")
			_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_ok\",\"output_index\":0,\"delta\":\"第一条查到了，第二条受限已跳过。\"}\n\n")
			_, _ = io.WriteString(w, "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"msg_ok\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"第一条查到了，第二条受限已跳过。\"}]}}\n\n")
			_, _ = io.WriteString(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r_par_2\",\"object\":\"response\",\"status\":\"completed\",\"usage\":{\"input_tokens\":20,\"output_tokens\":6,\"total_tokens\":26}}}\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"r_par_s2","object":"response","status":"completed","output":[{"id":"msg_ok","type":"message","role":"assistant","content":[{"type":"output_text","text":"sync-continued-ok"}]}],"usage":{"input_tokens":20,"output_tokens":6,"total_tokens":26}}`)
	}))
	defer mockDS.Close()

	store, err := providers.NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.Upsert(providers.ProviderInput{
		Name:          "DSParallel",
		BaseURL:       mockDS.URL,
		APIKey:        "sk-par123456",
		ModelID:       "deepseek-flash",
		ContextLength: 262144,
	}); err != nil {
		t.Fatal(err)
	}
	svc := NewService(config.Config{}, sandbox.Options{HTTPClient: mockSearchClient}, nil, store)

	// Streaming mode
	rec := httptest.NewRecorder()
	svc.HandleOpenResponses(rec, httptest.NewRequest(http.MethodPost, "/v1/responses", nil), []byte(`{
		"model":"deepseek-flash",
		"input":"parallel search test",
		"tools":[{"type":"web_search"}],
		"reasoning":{"effort":"medium"},
		"stream":true
	}`))
	if rec.Code != http.StatusOK {
		t.Fatalf("parallel stream status=%d body=%s", rec.Code, rec.Body.String())
	}
	evs := parseOpenResponsesSSE(t, rec.Body.String())
	var sawCompleted bool
	var sawRateLimitMsg bool
	for _, ev := range evs {
		if ev.event == "response.failed" {
			t.Fatalf("unexpected response.failed: %+v", ev.data)
		}
		if ev.event == "response.output_item.done" {
			if it, ok := ev.data["item"].(map[string]any); ok && asString(it["type"]) == "web_search_call" {
				if strings.Contains(asString(it["message"]), "202") {
					sawRateLimitMsg = true
				}
			}
		}
		if ev.event == "response.completed" {
			sawCompleted = true
			respMap, _ := ev.data["response"].(map[string]any)
			if asString(respMap["output_text"]) != "第一条查到了，第二条受限已跳过。" {
				t.Fatalf("unexpected output_text: %v", respMap["output_text"])
			}
		}
	}
	if !sawCompleted || !sawRateLimitMsg {
		t.Fatalf("expected completed=%v and rate-limit message in web_search_call=%v\nSSE:\n%s", sawCompleted, sawRateLimitMsg, rec.Body.String())
	}
	if len(capturedInputs) != 2 {
		t.Fatalf("expected 2 sub-turns, got %d", len(capturedInputs))
	}
	// Verify exact item type order in sub-turn 2: [message(user), reasoning, function_call, function_call, function_call_output, function_call_output]
	wantOrder := []string{"message", "reasoning", "function_call", "function_call", "function_call_output", "function_call_output"}
	if len(capturedInputs[1]) != len(wantOrder) {
		t.Fatalf("sub-turn 2 len=%d want=%d input=%+v", len(capturedInputs[1]), len(wantOrder), capturedInputs[1])
	}
	for i, wantType := range wantOrder {
		gotType := asString(capturedInputs[1][i].(map[string]any)["type"])
		if gotType != wantType {
			t.Fatalf("sub-turn 2 item[%d] type=%q want=%q full=%+v", i, gotType, wantType, capturedInputs[1])
		}
	}
	// Verify second tool's rate-limit message was handed back to model in function_call_output so model could continue
	fco2 := capturedInputs[1][5].(map[string]any)
	if !strings.Contains(asString(fco2["output"]), "202") {
		t.Fatalf("expected second function_call_output to report 202 rate-limit to model, got %+v", fco2)
	}

	// Sync mode
	round = 0
	capturedInputs = nil
	syncRec := httptest.NewRecorder()
	svc.HandleOpenResponses(syncRec, httptest.NewRequest(http.MethodPost, "/v1/responses", nil), []byte(`{
		"model":"deepseek-flash",
		"input":"parallel search sync",
		"tools":[{"type":"web_search"}],
		"reasoning":{"effort":"medium"},
		"stream":false
	}`))
	if syncRec.Code != http.StatusOK {
		t.Fatalf("parallel sync status=%d body=%s", syncRec.Code, syncRec.Body.String())
	}
	if !strings.Contains(syncRec.Body.String(), "sync-continued-ok") {
		t.Fatalf("unexpected sync response: %s", syncRec.Body.String())
	}
}
