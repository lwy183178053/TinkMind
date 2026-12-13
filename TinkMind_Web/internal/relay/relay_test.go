package relay

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

func wsURLFromHTTP(httpURL string, suffix string) string {
	return "ws" + strings.TrimPrefix(httpURL, "http") + suffix
}

func dialWorkerWS(t *testing.T, url string, headers http.Header) (*websocket.Conn, *http.Response, error) {
	t.Helper()
	dialer := websocket.Dialer{HandshakeTimeout: 3 * time.Second}
	return dialer.Dial(url, headers)
}

func TestWorkerWSFailClosedAuth(t *testing.T) {
	// 1. Empty WorkerToken -> fail closed 401
	disabledHub := NewHub("", 45*time.Second)
	disabledSrv := httptest.NewServer(http.HandlerFunc(disabledHub.HandleWorkerWS))
	defer disabledSrv.Close()

	h := http.Header{"X-Worker-Token": {"anything"}}
	conn, resp, err := dialWorkerWS(t, wsURLFromHTTP(disabledSrv.URL, ""), h)
	if err == nil {
		_ = conn.Close()
		t.Fatalf("expected handshake error when WorkerToken is empty")
	}
	if resp == nil || resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected HTTP 401 when WorkerToken empty, got %v", resp)
	}

	// 2. Configured WorkerToken: missing -> 401, wrong -> 403, valid header or query -> 101
	hub := NewHub("super-secret-worker-token", 45*time.Second)
	srv := httptest.NewServer(http.HandlerFunc(hub.HandleWorkerWS))
	defer srv.Close()

	// Missing token -> 401
	conn, resp, err = dialWorkerWS(t, wsURLFromHTTP(srv.URL, ""), nil)
	if err == nil {
		_ = conn.Close()
		t.Fatalf("expected 401 on missing token")
	}
	if resp == nil || resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected HTTP 401 on missing token, got %v", resp)
	}

	// Wrong token -> 403
	conn, resp, err = dialWorkerWS(t, wsURLFromHTTP(srv.URL, ""), http.Header{"X-Worker-Token": {"wrong-token"}})
	if err == nil {
		_ = conn.Close()
		t.Fatalf("expected 403 on wrong header token")
	}
	if resp == nil || resp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected HTTP 403 on wrong header token, got %v", resp)
	}

	conn, resp, err = dialWorkerWS(t, wsURLFromHTTP(srv.URL, "?token=wrong-token"), nil)
	if err == nil {
		_ = conn.Close()
		t.Fatalf("expected 403 on wrong query token")
	}
	if resp == nil || resp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected HTTP 403 on wrong query token, got %v", resp)
	}

	// Valid header -> 101
	conn1, resp1, err := dialWorkerWS(t, wsURLFromHTTP(srv.URL, ""), http.Header{"X-Worker-Token": {"super-secret-worker-token"}})
	if err != nil {
		t.Fatalf("valid header dial failed: %v (resp=%v)", err, resp1)
	}
	if resp1.StatusCode != http.StatusSwitchingProtocols {
		t.Fatalf("expected 101 Switching Protocols, got %d", resp1.StatusCode)
	}
	_ = conn1.Close()

	// Valid ?token= -> 101
	conn2, resp2, err := dialWorkerWS(t, wsURLFromHTTP(srv.URL, "?token=super-secret-worker-token"), nil)
	if err != nil {
		t.Fatalf("valid query token dial failed: %v (resp=%v)", err, resp2)
	}
	if resp2.StatusCode != http.StatusSwitchingProtocols {
		t.Fatalf("expected 101 Switching Protocols, got %d", resp2.StatusCode)
	}
	_ = conn2.Close()
}

func readHubFrame(t *testing.T, conn *websocket.Conn) HubFrame {
	t.Helper()
	_ = conn.SetReadDeadline(time.Now().Add(3 * time.Second))
	_, raw, err := conn.ReadMessage()
	if err != nil {
		t.Fatalf("read hub frame failed: %v", err)
	}
	var f HubFrame
	if err := json.Unmarshal(raw, &f); err != nil {
		t.Fatalf("unmarshal hub frame failed: %v", err)
	}
	return f
}

func sendWorkerFrame(t *testing.T, conn *websocket.Conn, f WorkerFrame) {
	t.Helper()
	_ = conn.SetWriteDeadline(time.Now().Add(3 * time.Second))
	if err := conn.WriteJSON(f); err != nil {
		t.Fatalf("write worker frame failed: %v", err)
	}
}

func TestRegisterHeartbeatPruneAndReconnectRace(t *testing.T) {
	hub := NewHub("tok-1", 80*time.Millisecond)
	srv := httptest.NewServer(http.HandlerFunc(hub.HandleWorkerWS))
	defer srv.Close()

	hdr := http.Header{"X-Worker-Token": {"tok-1"}}
	conn1, _, err := dialWorkerWS(t, wsURLFromHTTP(srv.URL, ""), hdr)
	if err != nil {
		t.Fatalf("dial1 failed: %v", err)
	}
	defer conn1.Close()

	sendWorkerFrame(t, conn1, WorkerFrame{
		Type:        "register",
		NodeID:      "node-alpha",
		Name:        "Alpha-GPU",
		Models:      []WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
		GPUName:     "RTX 5070",
		VRAMUsedMB:  2048,
		VRAMTotalMB: 12288,
		GPUUtilPct:  10,
		ActiveJobs:  0,
	})
	ack1 := readHubFrame(t, conn1)
	if ack1.Type != "registered" || ack1.NodeID != "node-alpha" {
		t.Fatalf("unexpected registered ack: %+v", ack1)
	}

	nodes := hub.ListNodes()
	if len(nodes) != 1 || nodes[0].NodeID != "node-alpha" || nodes[0].VRAMUsedMB != 2048 {
		t.Fatalf("unexpected ListNodes after register: %+v", nodes)
	}
	models := hub.ListModels()
	if len(models) != 1 || models[0].ID != "TinkMind-1.3B" || models[0].ContextLength != 131072 || models[0].Workers != 1 {
		t.Fatalf("unexpected ListModels after register: %+v", models)
	}

	// Heartbeat refreshes state and keeps worker alive past 80ms
	time.Sleep(50 * time.Millisecond)
	sendWorkerFrame(t, conn1, WorkerFrame{
		Type:        "heartbeat",
		NodeID:      "node-alpha",
		VRAMUsedMB:  4096,
		VRAMTotalMB: 12288,
		GPUUtilPct:  55,
		ActiveJobs:  2,
	})
	time.Sleep(45 * time.Millisecond)
	nodes = hub.ListNodes()
	if len(nodes) != 1 || nodes[0].VRAMUsedMB != 4096 || nodes[0].ActiveJobs != 2 {
		t.Fatalf("heartbeat failed to refresh node: %+v", nodes)
	}

	// Reconnect with same node_id replaces conn1 without conn1's deferred cleanup deleting conn2
	conn2, _, err := dialWorkerWS(t, wsURLFromHTTP(srv.URL, ""), hdr)
	if err != nil {
		t.Fatalf("dial2 failed: %v", err)
	}
	defer conn2.Close()

	sendWorkerFrame(t, conn2, WorkerFrame{
		Type:        "register",
		NodeID:      "node-alpha",
		Name:        "Alpha-GPU-New",
		Models:      []WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
		VRAMTotalMB: 12288,
	})
	ack2 := readHubFrame(t, conn2)
	if ack2.Type != "registered" || ack2.NodeID != "node-alpha" {
		t.Fatalf("unexpected ack2: %+v", ack2)
	}

	// Wait briefly for conn1 reader goroutine cleanup to run
	time.Sleep(30 * time.Millisecond)
	nodes = hub.ListNodes()
	if len(nodes) != 1 || nodes[0].Name != "Alpha-GPU-New" {
		t.Fatalf("reconnect replacement race deleted new conn: %+v", nodes)
	}

	// Stale pruning after > 80ms with no heartbeat
	time.Sleep(110 * time.Millisecond)
	nodes = hub.ListNodes()
	if len(nodes) != 0 {
		t.Fatalf("expected stale worker pruned, got %+v", nodes)
	}
	if hub.HasOnlineWorkers() {
		t.Fatalf("expected HasOnlineWorkers() == false after prune")
	}
}

func TestLeastActiveJobsRoutingAndContextCancel(t *testing.T) {
	hub := NewHub("tok-route", 10*time.Second)
	srv := httptest.NewServer(http.HandlerFunc(hub.HandleWorkerWS))
	defer srv.Close()

	hdr := http.Header{"X-Worker-Token": {"tok-route"}}
	connA, _, err := dialWorkerWS(t, wsURLFromHTTP(srv.URL, ""), hdr)
	if err != nil {
		t.Fatalf("dial A failed: %v", err)
	}
	defer connA.Close()
	connB, _, err := dialWorkerWS(t, wsURLFromHTTP(srv.URL, ""), hdr)
	if err != nil {
		t.Fatalf("dial B failed: %v", err)
	}
	defer connB.Close()
	connEmpty, _, err := dialWorkerWS(t, wsURLFromHTTP(srv.URL, ""), hdr)
	if err != nil {
		t.Fatalf("dial Empty failed: %v", err)
	}
	defer connEmpty.Close()

	sendWorkerFrame(t, connA, WorkerFrame{
		Type:       "register",
		NodeID:     "worker-a",
		Models:     []WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
		ActiveJobs: 3,
	})
	_ = readHubFrame(t, connA)

	sendWorkerFrame(t, connB, WorkerFrame{
		Type:       "register",
		NodeID:     "worker-b",
		Models:     []WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
		ActiveJobs: 0,
	})
	_ = readHubFrame(t, connB)

	sendWorkerFrame(t, connEmpty, WorkerFrame{
		Type:       "register",
		NodeID:     "worker-empty",
		Models:     []WorkerModel{},
		ActiveJobs: 0,
	})
	_ = readHubFrame(t, connEmpty)

	// Should pick worker-b (active_jobs=0 < worker-a active_jobs=3, ignoring worker-empty with models=[])
	chosen, err := hub.SelectWorker("TinkMind-1.3B")
	if err != nil {
		t.Fatalf("SelectWorker failed: %v", err)
	}
	if chosen.nodeID != "worker-b" {
		t.Fatalf("expected worker-b (least active_jobs), got %s", chosen.nodeID)
	}

	// Lower worker-a to active_jobs=1, dispatch first request -> goes to worker-b (inflight becomes 1, score=1)
	// Dispatch second request while first is inflight -> worker-a (score=1+0=1, "worker-a" < "worker-b" tie break)
	sendWorkerFrame(t, connA, WorkerFrame{
		Type:       "heartbeat",
		NodeID:     "worker-a",
		ActiveJobs: 1,
	})
	time.Sleep(20 * time.Millisecond)

	ctx1, cancel1 := context.WithCancel(context.Background())
	ch1, cancelFn1, err := hub.DispatchChat(ctx1, ChatDispatchRequest{
		Model:    "TinkMind-1.3B",
		Messages: []map[string]any{{"role": "user", "content": "job 1"}},
		Stream:   true,
	})
	if err != nil {
		t.Fatalf("DispatchChat 1 failed: %v", err)
	}
	req1 := readHubFrame(t, connB)
	if req1.Type != "chat_req" || req1.RequestID == "" {
		t.Fatalf("expected chat_req on worker-b, got %+v", req1)
	}

	// Second dispatch should go to worker-a because worker-b now has inflight=1 and "worker-a" < "worker-b"
	ctx2, cancel2 := context.WithCancel(context.Background())
	defer cancel2()
	ch2, cancelFn2, err := hub.DispatchChat(ctx2, ChatDispatchRequest{
		Model:    "TinkMind-1.3B",
		Messages: []map[string]any{{"role": "user", "content": "job 2"}},
		Stream:   true,
	})
	if err != nil {
		t.Fatalf("DispatchChat 2 failed: %v", err)
	}
	defer cancelFn2()
	req2 := readHubFrame(t, connA)
	if req2.Type != "chat_req" || req2.RequestID == "" {
		t.Fatalf("expected chat_req on worker-a, got %+v", req2)
	}

	// Cancel ctx1 -> worker-b must receive cancel frame and inflight decrements exact-once
	var wg sync.WaitGroup
	wg.Add(1)
	var cancelFrame HubFrame
	go func() {
		defer wg.Done()
		cancelFrame = readHubFrame(t, connB)
	}()
	cancel1()
	wg.Wait()
	if cancelFrame.Type != "cancel" || cancelFrame.RequestID != req1.RequestID {
		t.Fatalf("expected cancel frame for %s, got %+v", req1.RequestID, cancelFrame)
	}
	// Calling cancelFn1 again must NOT decrement inflight a second time
	cancelFn1()
	_ = ch1

	// Finish req2 cleanly on worker-a
	sendWorkerFrame(t, connA, WorkerFrame{
		Type:      "chat_done",
		RequestID: req2.RequestID,
		Text:      "done",
	})
	ev := <-ch2
	if ev.Type != "chat_done" || ev.Text != "done" {
		t.Fatalf("expected chat_done, got %+v", ev)
	}

	time.Sleep(20 * time.Millisecond)
	for _, n := range hub.ListNodes() {
		if n.Inflight != 0 {
			t.Fatalf("expected inflight=0 for %s, got %d", n.NodeID, n.Inflight)
		}
	}
}

func TestSlowConsumerHeadOfLineIsolation(t *testing.T) {
	hub := NewHub("tok-hol", 10*time.Second)
	srv := httptest.NewServer(http.HandlerFunc(hub.HandleWorkerWS))
	defer srv.Close()

	conn, _, err := dialWorkerWS(t, wsURLFromHTTP(srv.URL, ""), http.Header{"X-Worker-Token": {"tok-hol"}})
	if err != nil {
		t.Fatalf("dial failed: %v", err)
	}
	defer conn.Close()

	sendWorkerFrame(t, conn, WorkerFrame{
		Type:   "register",
		NodeID: "worker-hol",
		Models: []WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
	})
	_ = readHubFrame(t, conn)

	// Client 1 opens DispatchChat and intentionally reads nothing while ctx1 stays alive
	ctx1, cancel1 := context.WithCancel(context.Background())
	defer cancel1()
	ch1, cancelFn1, err := hub.DispatchChat(ctx1, ChatDispatchRequest{
		Model:    "TinkMind-1.3B",
		Messages: []map[string]any{{"role": "user", "content": "slow"}},
		Stream:   true,
	})
	if err != nil {
		t.Fatalf("DispatchChat client1 failed: %v", err)
	}
	defer cancelFn1()
	req1 := readHubFrame(t, conn)
	if req1.Type != "chat_req" {
		t.Fatalf("expected chat_req for client1, got %+v", req1)
	}

	// Client 2 dispatches concurrently on the SAME worker
	ctx2, cancel2 := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel2()
	ch2, cancelFn2, err := hub.DispatchChat(ctx2, ChatDispatchRequest{
		Model:    "TinkMind-1.3B",
		Messages: []map[string]any{{"role": "user", "content": "fast"}},
		Stream:   true,
	})
	if err != nil {
		t.Fatalf("DispatchChat client2 failed: %v", err)
	}
	defer cancelFn2()
	req2 := readHubFrame(t, conn)
	if req2.Type != "chat_req" {
		t.Fatalf("expected chat_req for client2, got %+v", req2)
	}

	// Worker floods >64 chunks for slow Client 1 (never drained), then sends Client 2 response
	for i := 0; i < pendingEventBufCap+20; i++ {
		sendWorkerFrame(t, conn, WorkerFrame{
			Type:      "chat_chunk",
			RequestID: req1.RequestID,
			Delta:     "flood ",
		})
	}
	sendWorkerFrame(t, conn, WorkerFrame{
		Type:      "chat_chunk",
		RequestID: req2.RequestID,
		Delta:     "fast-ok",
	})
	sendWorkerFrame(t, conn, WorkerFrame{
		Type:      "chat_done",
		RequestID: req2.RequestID,
		Text:      "fast-ok",
	})

	// Client 2 must receive its events promptly without head-of-line blocking
	var gotChunk, gotDone bool
	deadline := time.After(2 * time.Second)
	for !gotDone {
		select {
		case ev, ok := <-ch2:
			if !ok {
				t.Fatalf("client2 channel closed before chat_done")
			}
			if ev.Type == "chat_chunk" && ev.Delta == "fast-ok" {
				gotChunk = true
			}
			if ev.Type == "chat_done" && ev.Text == "fast-ok" {
				gotDone = true
			}
		case <-deadline:
			t.Fatalf("timed out waiting for client2: slow client1 blocked worker reader")
		}
	}
	if !gotChunk {
		t.Fatalf("client2 missed chat_chunk")
	}

	// Slow client1 should have been aborted cleanly (channel eventually closed) and inflight cleaned up
	_ = ch1
	cancelFn1()
	time.Sleep(30 * time.Millisecond)
	nodes := hub.ListNodes()
	if len(nodes) != 1 || nodes[0].Inflight != 0 {
		t.Fatalf("expected inflight=0 after slow abort & client2 done, got %+v", nodes)
	}
}

func TestMultiWorkerModelAggregationAndDynamicHeartbeatModels(t *testing.T) {
	hub := NewHub("tok-agg", 10*time.Second)
	srv := httptest.NewServer(http.HandlerFunc(hub.HandleWorkerWS))
	defer srv.Close()

	hdr := http.Header{"X-Worker-Token": {"tok-agg"}}
	conn1, _, err := dialWorkerWS(t, wsURLFromHTTP(srv.URL, ""), hdr)
	if err != nil {
		t.Fatalf("dial1 failed: %v", err)
	}
	defer conn1.Close()

	conn2, _, err := dialWorkerWS(t, wsURLFromHTTP(srv.URL, ""), hdr)
	if err != nil {
		t.Fatalf("dial2 failed: %v", err)
	}
	defer conn2.Close()

	// Worker 1 registers TinkMind-1.3B (64K) and tiny-ctx model (64)
	sendWorkerFrame(t, conn1, WorkerFrame{
		Type:   "register",
		NodeID: "agg-1",
		Models: []WorkerModel{
			{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 65536},
			{ID: "Tiny-Test", Name: "Tiny-Test", ContextLength: 64},
		},
	})
	_ = readHubFrame(t, conn1)

	// Worker 2 registers case-variant tinkmind-1.3b (128K) and zero-ctx model (falls back to 131072)
	sendWorkerFrame(t, conn2, WorkerFrame{
		Type:   "register",
		NodeID: "agg-2",
		Models: []WorkerModel{
			{ID: "tinkmind-1.3b", Name: "TinkMind-1.3B", ContextLength: 131072},
			{ID: "Zero-Ctx", Name: "Zero-Ctx", ContextLength: 0},
		},
	})
	_ = readHubFrame(t, conn2)

	models := hub.ListModels()
	if len(models) != 3 {
		t.Fatalf("expected 3 aggregated models, got %+v", models)
	}
	byID := make(map[string]ModelAggregate, len(models))
	for _, m := range models {
		byID[strings.ToLower(m.ID)] = m
	}
	if tm := byID["tinkmind-1.3b"]; tm.Workers != 2 || tm.ContextLength != 131072 {
		t.Fatalf("expected 2 workers & max context 131072 for TinkMind-1.3B, got %+v", tm)
	}
	if tiny := byID["tiny-test"]; tiny.Workers != 1 || tiny.ContextLength != 64 {
		t.Fatalf("expected tiny context 64 preserved, got %+v", tiny)
	}
	if z := byID["zero-ctx"]; z.Workers != 1 || z.ContextLength != 131072 {
		t.Fatalf("expected <=0 context fallback to 131072, got %+v", z)
	}

	// Heartbeat omitting models preserves worker 1's registered models
	sendWorkerFrame(t, conn1, WorkerFrame{
		Type:       "heartbeat",
		NodeID:     "agg-1",
		ActiveJobs: 1,
	})
	time.Sleep(20 * time.Millisecond)
	if !hub.HasWorkerForModel("Tiny-Test") {
		t.Fatalf("expected Tiny-Test preserved after heartbeat omitting models")
	}

	// Heartbeat with explicit JSON "models": [] clears worker 1's models immediately
	if err := conn1.WriteJSON(map[string]any{
		"type":    "heartbeat",
		"node_id": "agg-1",
		"models":  []any{},
	}); err != nil {
		t.Fatalf("write empty models heartbeat failed: %v", err)
	}
	time.Sleep(20 * time.Millisecond)
	if hub.HasWorkerForModel("Tiny-Test") {
		t.Fatalf("expected Tiny-Test cleared after heartbeat with models:[]")
	}
	for _, m := range hub.ListModels() {
		if strings.EqualFold(m.ID, "TinkMind-1.3B") && m.Workers != 1 {
			t.Fatalf("expected TinkMind-1.3B workers=1 after agg-1 unloaded, got %+v", m)
		}
	}
}

func TestDispatchResponsesLifecycleErrorsAndCancel(t *testing.T) {
	hub := NewHub("tok-resp", 10*time.Second)
	srv := httptest.NewServer(http.HandlerFunc(hub.HandleWorkerWS))
	defer srv.Close()

	hdr := http.Header{"X-Worker-Token": {"tok-resp"}}
	conn, _, err := dialWorkerWS(t, wsURLFromHTTP(srv.URL, ""), hdr)
	if err != nil {
		t.Fatalf("dial failed: %v", err)
	}
	defer conn.Close()

	sendWorkerFrame(t, conn, WorkerFrame{
		Type:   "register",
		NodeID: "worker-resp",
		Models: []WorkerModel{{ID: "TinkMind-1.3B", Name: "TinkMind-1.3B", ContextLength: 131072}},
	})
	_ = readHubFrame(t, conn)

	// 1. Successful responses_req -> responses_event (with exit_step) -> responses_done
	enableThink := true
	earlyExit := 0.78
	maxOut := 256
	ctx1, cancel1 := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel1()

	ch1, cancelFn1, err := hub.DispatchResponses(ctx1, ResponsesDispatchRequest{
		Model:              "TinkMind-1.3B",
		Input:              []any{map[string]any{"type": "message", "role": "user", "content": "hi"}},
		Instructions:       "Be concise",
		Tools:              []map[string]any{{"type": "function", "name": "calculator"}},
		Reasoning:          map[string]any{"effort": "medium"},
		ReasoningEffort:    "medium",
		EnableThinking:     &enableThink,
		EarlyExitThreshold: &earlyExit,
		MaxOutputTokens:    &maxOut,
		Stream:             true,
	})
	if err != nil {
		t.Fatalf("DispatchResponses 1 failed: %v", err)
	}
	defer cancelFn1()

	req1 := readHubFrame(t, conn)
	if req1.Type != "responses_req" || req1.RequestID == "" || req1.Instructions != "Be concise" ||
		req1.ReasoningEffort != "medium" || req1.EarlyExitThreshold == nil || *req1.EarlyExitThreshold != 0.78 ||
		req1.MaxOutputTokens == nil || *req1.MaxOutputTokens != 256 || len(req1.Tools) != 1 {
		t.Fatalf("unexpected responses_req frame: %+v", req1)
	}

	sendWorkerFrame(t, conn, WorkerFrame{
		Type:      "responses_event",
		RequestID: req1.RequestID,
		Event:     "response.output_text.delta",
		Data:      map[string]any{"type": "response.output_text.delta", "delta": "hello"},
		ExitStep:  2,
	})
	sendWorkerFrame(t, conn, WorkerFrame{
		Type:      "responses_done",
		RequestID: req1.RequestID,
		Response: map[string]any{
			"id":          "resp_1",
			"object":      "response",
			"status":      "completed",
			"output_text": "hello",
			"tinkmind":    map[string]any{"avg_exit_steps": 2.0},
		},
	})

	ev1 := <-ch1
	if ev1.Type != "responses_event" || ev1.Event != "response.output_text.delta" || ev1.ExitStep != 2 || ev1.Data["delta"] != "hello" {
		t.Fatalf("unexpected responses_event: %+v", ev1)
	}
	ev2 := <-ch1
	if ev2.Type != "responses_done" || ev2.Response["output_text"] != "hello" {
		t.Fatalf("unexpected responses_done: %+v", ev2)
	}
	if _, ok := <-ch1; ok {
		t.Fatalf("expected channel closed after responses_done")
	}

	// 2. Worker responses_err propagates cleanly
	ctx2, cancel2 := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel2()
	ch2, cancelFn2, err := hub.DispatchResponses(ctx2, ResponsesDispatchRequest{
		Model:  "TinkMind-1.3B",
		Input:  "fail please",
		Stream: false,
	})
	if err != nil {
		t.Fatalf("DispatchResponses 2 failed: %v", err)
	}
	defer cancelFn2()

	req2 := readHubFrame(t, conn)
	sendWorkerFrame(t, conn, WorkerFrame{
		Type:      "responses_err",
		RequestID: req2.RequestID,
		Error:     "bad input",
		Code:      "invalid_request",
		Status:    400,
	})
	errEv := <-ch2
	if errEv.Type != "responses_err" || errEv.Error != "bad input" || errEv.Code != "invalid_request" || errEv.Status != 400 {
		t.Fatalf("unexpected responses_err event: %+v", errEv)
	}

	// 3. Context cancel emits cancel frame and decrements inflight exact-once
	ctx3, cancel3 := context.WithCancel(context.Background())
	ch3, cancelFn3, err := hub.DispatchResponses(ctx3, ResponsesDispatchRequest{
		Model:  "TinkMind-1.3B",
		Input:  "cancel me",
		Stream: true,
	})
	if err != nil {
		t.Fatalf("DispatchResponses 3 failed: %v", err)
	}
	req3 := readHubFrame(t, conn)

	var wg sync.WaitGroup
	wg.Add(1)
	var cancelFrame HubFrame
	go func() {
		defer wg.Done()
		cancelFrame = readHubFrame(t, conn)
	}()
	cancel3()
	wg.Wait()
	if cancelFrame.Type != "cancel" || cancelFrame.RequestID != req3.RequestID {
		t.Fatalf("expected cancel frame for %s, got %+v", req3.RequestID, cancelFrame)
	}
	cancelFn3()
	_ = ch3

	// 4. Worker disconnect mid-flight emits worker_disconnected responses_err
	ctx4, cancel4 := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel4()
	ch4, cancelFn4, err := hub.DispatchResponses(ctx4, ResponsesDispatchRequest{
		Model:  "TinkMind-1.3B",
		Input:  "drop mid-flight",
		Stream: true,
	})
	if err != nil {
		t.Fatalf("DispatchResponses 4 failed: %v", err)
	}
	defer cancelFn4()
	_ = readHubFrame(t, conn)
	_ = conn.Close()

	discEv := <-ch4
	if discEv.Type != "responses_err" || discEv.Code != "worker_disconnected" {
		t.Fatalf("expected worker_disconnected responses_err, got %+v", discEv)
	}
}
