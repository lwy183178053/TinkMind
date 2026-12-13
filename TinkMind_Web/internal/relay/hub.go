package relay

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gorilla/websocket"
)

const (
	defaultHeartbeatTimeout = 45 * time.Second
	workerSendQueueCap      = 128
	pendingEventBufCap      = 64
	respEventBufCap         = 256
	maxWSMessageBytes       = 16 * 1024 * 1024
	wsWriteTimeout          = 15 * time.Second
)

var wsUpgrader = websocket.Upgrader{
	CheckOrigin: func(r *http.Request) bool { return true },
}

type workerConn struct {
	hub         *Hub
	conn        *websocket.Conn
	sendCh      chan []byte
	closedCh    chan struct{}
	closeOnce   sync.Once
	inflight    atomic.Int64
	nodeID      string
	name        string
	models      []WorkerModel
	gpuName     string
	vramUsedMB  float64
	vramTotalMB float64
	gpuUtilPct  float64
	activeJobs  int
	lastSeen    time.Time
}

func (wc *workerConn) close() {
	wc.closeOnce.Do(func() {
		close(wc.closedCh)
		_ = wc.conn.Close()
	})
}

func (wc *workerConn) trySend(payload []byte) bool {
	select {
	case <-wc.closedCh:
		return false
	default:
	}
	select {
	case wc.sendCh <- payload:
		return true
	case <-wc.closedCh:
		return false
	default:
		return false
	}
}

func (wc *workerConn) writer() {
	defer wc.close()
	for {
		select {
		case <-wc.closedCh:
			return
		case msg := <-wc.sendCh:
			_ = wc.conn.SetWriteDeadline(time.Now().Add(wsWriteTimeout))
			if err := wc.conn.WriteMessage(websocket.TextMessage, msg); err != nil {
				return
			}
		}
	}
}

type pendingReq struct {
	id          string
	ch          chan RelayEvent
	respCh      chan ResponsesEvent
	done        chan struct{}
	doneOnce    sync.Once
	releaseOnce sync.Once
	worker      *workerConn
	hub         *Hub
}

func (r *pendingReq) closeDone() {
	r.doneOnce.Do(func() {
		close(r.done)
	})
}

func (r *pendingReq) release() bool {
	released := false
	r.releaseOnce.Do(func() {
		released = true
		r.hub.mu.Lock()
		if cur, ok := r.hub.pending[r.id]; ok && cur == r {
			delete(r.hub.pending, r.id)
		}
		r.hub.mu.Unlock()
		r.worker.inflight.Add(-1)
	})
	return released
}

type Hub struct {
	mu               sync.RWMutex
	workerToken      string
	heartbeatTimeout time.Duration
	workers          map[string]*workerConn
	pending          map[string]*pendingReq
	reqSeq           atomic.Uint64
}

func NewHub(workerToken string, heartbeatTimeout time.Duration) *Hub {
	if heartbeatTimeout <= 0 {
		heartbeatTimeout = defaultHeartbeatTimeout
	}
	return &Hub{
		workerToken:      strings.TrimSpace(workerToken),
		heartbeatTimeout: heartbeatTimeout,
		workers:          make(map[string]*workerConn),
		pending:          make(map[string]*pendingReq),
	}
}

func writeAuthError(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": msg})
}

func (h *Hub) HandleWorkerWS(w http.ResponseWriter, r *http.Request) {
	if h.workerToken == "" {
		writeAuthError(w, http.StatusUnauthorized, "worker relay disabled: TINKMIND_WORKER_TOKEN not set")
		return
	}

	token := strings.TrimSpace(r.Header.Get("X-Worker-Token"))
	if token == "" {
		token = strings.TrimSpace(r.URL.Query().Get("token"))
	}
	if token == "" {
		writeAuthError(w, http.StatusUnauthorized, "missing worker token")
		return
	}
	if len(token) != len(h.workerToken) || subtle.ConstantTimeCompare([]byte(token), []byte(h.workerToken)) != 1 {
		writeAuthError(w, http.StatusForbidden, "invalid worker token")
		return
	}

	conn, err := wsUpgrader.Upgrade(w, r, nil)
	if err != nil {
		return
	}
	conn.SetReadLimit(maxWSMessageBytes)

	wc := &workerConn{
		hub:      h,
		conn:     conn,
		sendCh:   make(chan []byte, workerSendQueueCap),
		closedCh: make(chan struct{}),
		lastSeen: time.Now(),
	}

	go wc.writer()
	h.reader(wc)
}

func (h *Hub) abortSlowPending(wc *workerConn, req *pendingReq) {
	req.closeDone()
	if req.release() {
		if req.ch != nil {
			close(req.ch)
		}
		if req.respCh != nil {
			close(req.respCh)
		}
		cancelPayload, _ := json.Marshal(HubFrame{
			Type:      "cancel",
			RequestID: req.id,
		})
		wc.trySend(cancelPayload)
	}
}

func (h *Hub) reader(wc *workerConn) {
	defer func() {
		wc.close()

		var orphaned []*pendingReq
		h.mu.Lock()
		if wc.nodeID != "" && h.workers[wc.nodeID] == wc {
			delete(h.workers, wc.nodeID)
		}
		for _, req := range h.pending {
			if req.worker == wc {
				orphaned = append(orphaned, req)
			}
		}
		h.mu.Unlock()

		for _, req := range orphaned {
			if req.release() {
				if req.respCh != nil {
					ev := ResponsesEvent{
						Type:      "responses_err",
						RequestID: req.id,
						Error:     ErrWorkerDisconnected.Error(),
						Code:      "worker_disconnected",
						Status:    http.StatusBadGateway,
						Err:       ErrWorkerDisconnected,
					}
					select {
					case req.respCh <- ev:
					case <-req.done:
					default:
					}
					close(req.respCh)
				} else if req.ch != nil {
					ev := RelayEvent{
						Type:      "chat_err",
						RequestID: req.id,
						Error:     ErrWorkerDisconnected.Error(),
						Code:      "worker_disconnected",
						Status:    http.StatusBadGateway,
						Err:       ErrWorkerDisconnected,
					}
					select {
					case req.ch <- ev:
					case <-req.done:
					default:
					}
					close(req.ch)
				}
				req.closeDone()
			}
		}
	}()

	for {
		msgType, raw, err := wc.conn.ReadMessage()
		if err != nil {
			return
		}
		if msgType != websocket.TextMessage && msgType != websocket.BinaryMessage {
			continue
		}
		var frame WorkerFrame
		if err := json.Unmarshal(raw, &frame); err != nil {
			continue
		}

		now := time.Now()
		switch frame.Type {
		case "register":
			nodeID := strings.TrimSpace(frame.NodeID)
			if nodeID == "" {
				nodeID = fmt.Sprintf("worker-%s", randomHex(4))
			}
			var oldConn *workerConn
			h.mu.Lock()
			if existing, ok := h.workers[nodeID]; ok && existing != wc {
				oldConn = existing
			}
			applyWorkerSnapshotLocked(wc, nodeID, frame, now)
			h.workers[nodeID] = wc
			h.mu.Unlock()

			if oldConn != nil {
				oldConn.close()
			}

			ackBytes, _ := json.Marshal(HubFrame{
				Type:                 "registered",
				NodeID:               nodeID,
				HeartbeatIntervalSec: 15,
				HeartbeatTimeoutSec:  int(h.heartbeatTimeout.Seconds()),
			})
			wc.trySend(ackBytes)

		case "heartbeat":
			h.mu.Lock()
			wc.lastSeen = now
			if wc.nodeID == "" && strings.TrimSpace(frame.NodeID) != "" {
				nodeID := strings.TrimSpace(frame.NodeID)
				var oldConn *workerConn
				if existing, ok := h.workers[nodeID]; ok && existing != wc {
					oldConn = existing
				}
				applyWorkerSnapshotLocked(wc, nodeID, frame, now)
				h.workers[nodeID] = wc
				h.mu.Unlock()
				if oldConn != nil {
					oldConn.close()
				}
			} else {
				updateWorkerHeartbeatLocked(wc, frame, now)
				h.mu.Unlock()
			}

		case "chat_chunk":
			h.mu.RLock()
			req := h.pending[frame.RequestID]
			h.mu.RUnlock()
			h.touchWorker(wc, now)
			if req == nil || req.ch == nil {
				continue
			}
			select {
			case <-req.done:
				continue
			default:
			}
			ev := RelayEvent{
				Type:             "chat_chunk",
				RequestID:        frame.RequestID,
				Delta:            frame.Delta,
				ReasoningContent: frame.ReasoningContent,
				ToolCalls:        copyToolCalls(frame.ToolCalls),
				ExitStep:         frame.ExitStep,
			}
			select {
			case req.ch <- ev:
			case <-req.done:
			default:
				h.abortSlowPending(wc, req)
			}

		case "chat_done", "chat_err":
			h.mu.RLock()
			req := h.pending[frame.RequestID]
			h.mu.RUnlock()
			h.touchWorker(wc, now)
			if req == nil || req.ch == nil {
				continue
			}
			ev := RelayEvent{
				Type:             frame.Type,
				RequestID:        frame.RequestID,
				Text:             frame.Text,
				ReasoningContent: frame.ReasoningContent,
				RawText:          frame.RawText,
				ToolCalls:        copyToolCalls(frame.ToolCalls),
				FinishReason:     frame.FinishReason,
				Usage:            frame.Usage,
				TinkMind:         frame.TinkMind,
				Error:            frame.Error,
				Code:             frame.Code,
				Status:           frame.Status,
			}
			if req.release() {
				select {
				case req.ch <- ev:
				case <-req.done:
				default:
				}
				close(req.ch)
				req.closeDone()
			}

		case "responses_event":
			h.mu.RLock()
			req := h.pending[frame.RequestID]
			h.mu.RUnlock()
			h.touchWorker(wc, now)
			if req == nil || req.respCh == nil {
				continue
			}
			select {
			case <-req.done:
				continue
			default:
			}
			ev := ResponsesEvent{
				Type:      "responses_event",
				RequestID: frame.RequestID,
				Event:     frame.Event,
				Data:      frame.Data,
				ExitStep:  frame.ExitStep,
			}
			select {
			case req.respCh <- ev:
			case <-req.done:
			default:
				h.abortSlowPending(wc, req)
			}

		case "responses_done", "responses_err":
			h.mu.RLock()
			req := h.pending[frame.RequestID]
			h.mu.RUnlock()
			h.touchWorker(wc, now)
			if req == nil || req.respCh == nil {
				continue
			}
			ev := ResponsesEvent{
				Type:      frame.Type,
				RequestID: frame.RequestID,
				Response:  frame.Response,
				Error:     frame.Error,
				Code:      frame.Code,
				Status:    frame.Status,
			}
			if req.release() {
				select {
				case req.respCh <- ev:
				case <-req.done:
				default:
				}
				close(req.respCh)
				req.closeDone()
			}

		default:
			h.touchWorker(wc, now)
		}
	}
}

func (h *Hub) touchWorker(wc *workerConn, now time.Time) {
	h.mu.Lock()
	wc.lastSeen = now
	h.mu.Unlock()
}

func applyWorkerSnapshotLocked(wc *workerConn, nodeID string, frame WorkerFrame, now time.Time) {
	wc.nodeID = nodeID
	name := strings.TrimSpace(frame.Name)
	if name == "" {
		name = nodeID
	}
	wc.name = name
	wc.models = copyModels(frame.Models)
	wc.gpuName = strings.TrimSpace(frame.GPUName)
	wc.vramUsedMB = frame.VRAMUsedMB
	wc.vramTotalMB = frame.VRAMTotalMB
	wc.gpuUtilPct = frame.GPUUtilPct
	wc.activeJobs = frame.ActiveJobs
	wc.lastSeen = now
}

func updateWorkerHeartbeatLocked(wc *workerConn, frame WorkerFrame, now time.Time) {
	wc.lastSeen = now
	if name := strings.TrimSpace(frame.Name); name != "" {
		wc.name = name
	}
	if frame.Models != nil {
		wc.models = copyModels(frame.Models)
	}
	if gpu := strings.TrimSpace(frame.GPUName); gpu != "" {
		wc.gpuName = gpu
	}
	wc.vramUsedMB = frame.VRAMUsedMB
	wc.vramTotalMB = frame.VRAMTotalMB
	wc.gpuUtilPct = frame.GPUUtilPct
	wc.activeJobs = frame.ActiveJobs
}

func copyModels(src []WorkerModel) []WorkerModel {
	if len(src) == 0 {
		return []WorkerModel{}
	}
	out := make([]WorkerModel, 0, len(src))
	for _, m := range src {
		id := strings.TrimSpace(m.ID)
		if id == "" {
			id = strings.TrimSpace(m.Name)
		}
		if id == "" {
			continue
		}
		name := strings.TrimSpace(m.Name)
		if name == "" {
			name = id
		}
		ctxLen := m.ContextLength
		if ctxLen <= 0 {
			ctxLen = 131072
		}
		out = append(out, WorkerModel{
			ID:            id,
			Name:          name,
			ContextLength: ctxLen,
		})
	}
	return out
}

func copyToolCalls(src []ToolCall) []ToolCall {
	if len(src) == 0 {
		return nil
	}
	out := make([]ToolCall, len(src))
	copy(out, src)
	return out
}

func (h *Hub) PruneStale(now time.Time) {
	var evicted []*workerConn
	h.mu.Lock()
	for id, w := range h.workers {
		if now.Sub(w.lastSeen) > h.heartbeatTimeout {
			evicted = append(evicted, w)
			delete(h.workers, id)
		}
	}
	h.mu.Unlock()

	for _, w := range evicted {
		w.close()
	}
}

func (h *Hub) ListNodes() []NodeStatus {
	now := time.Now()
	h.PruneStale(now)

	h.mu.RLock()
	out := make([]NodeStatus, 0, len(h.workers))
	for _, w := range h.workers {
		lastSec := int(now.Sub(w.lastSeen).Seconds())
		if lastSec < 0 {
			lastSec = 0
		}
		models := make([]WorkerModel, len(w.models))
		copy(models, w.models)
		out = append(out, NodeStatus{
			NodeID:      w.nodeID,
			Name:        w.name,
			Online:      true,
			Models:      models,
			GPUName:     w.gpuName,
			VRAMUsedMB:  w.vramUsedMB,
			VRAMTotalMB: w.vramTotalMB,
			GPUUtilPct:  w.gpuUtilPct,
			ActiveJobs:  w.activeJobs,
			Inflight:    int(w.inflight.Load()),
			LastSeenSec: lastSec,
			LastSeen:    w.lastSeen.UTC().Format(time.RFC3339),
		})
	}
	h.mu.RUnlock()

	sort.Slice(out, func(i, j int) bool {
		return out[i].NodeID < out[j].NodeID
	})
	return out
}

func (h *Hub) ListModels() []ModelAggregate {
	h.PruneStale(time.Now())

	type agg struct {
		item    ModelAggregate
		workers map[string]struct{}
	}
	byID := make(map[string]*agg)

	h.mu.RLock()
	for _, w := range h.workers {
		for _, m := range w.models {
			key := strings.ToLower(m.ID)
			entry, ok := byID[key]
			if !ok {
				entry = &agg{
					item: ModelAggregate{
						ID:            m.ID,
						Name:          m.Name,
						ContextLength: m.ContextLength,
					},
					workers: make(map[string]struct{}),
				}
				byID[key] = entry
			}
			if m.ContextLength > entry.item.ContextLength {
				entry.item.ContextLength = m.ContextLength
			}
			entry.workers[w.nodeID] = struct{}{}
		}
	}
	h.mu.RUnlock()

	out := make([]ModelAggregate, 0, len(byID))
	for _, entry := range byID {
		entry.item.Workers = len(entry.workers)
		out = append(out, entry.item)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].ID < out[j].ID
	})
	return out
}

func (h *Hub) HasOnlineWorkers() bool {
	h.PruneStale(time.Now())
	h.mu.RLock()
	n := len(h.workers)
	h.mu.RUnlock()
	return n > 0
}

func (h *Hub) HasWorkerForModel(model string) bool {
	_, err := h.selectWorker(model)
	return err == nil
}

func (h *Hub) SelectWorker(model string) (*workerConn, error) {
	return h.selectWorker(model)
}

func (h *Hub) selectWorker(model string) (*workerConn, error) {
	h.PruneStale(time.Now())
	target := strings.TrimSpace(model)

	h.mu.RLock()
	defer h.mu.RUnlock()

	var best *workerConn
	bestScore := 0
	for _, w := range h.workers {
		if !workerServesModelLocked(w, target) {
			continue
		}
		score := w.activeJobs + int(w.inflight.Load())
		if best == nil || score < bestScore || (score == bestScore && w.nodeID < best.nodeID) {
			best = w
			bestScore = score
		}
	}
	if best == nil {
		return nil, ErrNoWorkerForModel
	}
	return best, nil
}

func workerServesModelLocked(w *workerConn, target string) bool {
	if len(w.models) == 0 {
		return false
	}
	if target == "" {
		return true
	}
	for _, m := range w.models {
		if strings.EqualFold(m.ID, target) || strings.EqualFold(m.Name, target) {
			return true
		}
	}
	return false
}

func (h *Hub) DispatchChat(ctx context.Context, req ChatDispatchRequest) (<-chan RelayEvent, func(), error) {
	if h == nil {
		return nil, nil, ErrRelayDisabled
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}

	w, err := h.selectWorker(req.Model)
	if err != nil {
		return nil, nil, err
	}

	modelToSend := strings.TrimSpace(req.Model)
	if modelToSend == "" {
		h.mu.RLock()
		if len(w.models) > 0 {
			modelToSend = w.models[0].ID
		}
		h.mu.RUnlock()
	}

	reqID := fmt.Sprintf("req_%d_%s", h.reqSeq.Add(1), randomHex(4))
	pr := &pendingReq{
		id:     reqID,
		ch:     make(chan RelayEvent, pendingEventBufCap),
		done:   make(chan struct{}),
		worker: w,
		hub:    h,
	}

	w.inflight.Add(1)
	h.mu.Lock()
	h.pending[reqID] = pr
	h.mu.Unlock()

	streamVal := req.Stream
	frame := HubFrame{
		Type:               "chat_req",
		RequestID:          reqID,
		Model:              modelToSend,
		Messages:           req.Messages,
		Tools:              req.Tools,
		Temperature:        req.Temperature,
		TopP:               req.TopP,
		MaxTokens:          req.MaxTokens,
		ReasoningEffort:    req.ReasoningEffort,
		EarlyExitThreshold: req.EarlyExitThreshold,
		EnableThinking:     req.EnableThinking,
		Stop:               req.Stop,
		Seed:               req.Seed,
		RepetitionPenalty:  req.RepetitionPenalty,
		TopK:               req.TopK,
		NoRepeatNgramSize:  req.NoRepeatNgramSize,
		FrequencyPenalty:   req.FrequencyPenalty,
		Stream:             &streamVal,
	}
	payload, err := json.Marshal(frame)
	if err != nil {
		pr.release()
		pr.closeDone()
		return nil, nil, err
	}

	if !w.trySend(payload) {
		pr.release()
		pr.closeDone()
		return nil, nil, ErrWorkerDisconnected
	}

	cancelFn := func() {
		pr.closeDone()
		if pr.release() {
			cancelPayload, _ := json.Marshal(HubFrame{
				Type:      "cancel",
				RequestID: reqID,
			})
			w.trySend(cancelPayload)
		}
	}

	go func() {
		select {
		case <-ctx.Done():
			cancelFn()
		case <-pr.done:
		}
	}()

	return pr.ch, cancelFn, nil
}

func (h *Hub) DispatchResponses(ctx context.Context, req ResponsesDispatchRequest) (<-chan ResponsesEvent, func(), error) {
	if h == nil {
		return nil, nil, ErrRelayDisabled
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}

	w, err := h.selectWorker(req.Model)
	if err != nil {
		return nil, nil, err
	}

	modelToSend := strings.TrimSpace(req.Model)
	if modelToSend == "" {
		h.mu.RLock()
		if len(w.models) > 0 {
			modelToSend = w.models[0].ID
		}
		h.mu.RUnlock()
	}

	reqID := fmt.Sprintf("resp_req_%d_%s", h.reqSeq.Add(1), randomHex(4))
	pr := &pendingReq{
		id:     reqID,
		respCh: make(chan ResponsesEvent, respEventBufCap),
		done:   make(chan struct{}),
		worker: w,
		hub:    h,
	}

	w.inflight.Add(1)
	h.mu.Lock()
	h.pending[reqID] = pr
	h.mu.Unlock()

	streamVal := req.Stream
	frame := HubFrame{
		Type:               "responses_req",
		RequestID:          reqID,
		Model:              modelToSend,
		Input:              req.Input,
		Instructions:       req.Instructions,
		Tools:              req.Tools,
		ToolChoice:         req.ToolChoice,
		Reasoning:          req.Reasoning,
		ReasoningEffort:    req.ReasoningEffort,
		EarlyExitThreshold: req.EarlyExitThreshold,
		EnableThinking:     req.EnableThinking,
		MaxOutputTokens:    req.MaxOutputTokens,
		Temperature:        req.Temperature,
		TopP:               req.TopP,
		Stop:               req.Stop,
		Seed:               req.Seed,
		RepetitionPenalty:  req.RepetitionPenalty,
		TopK:               req.TopK,
		NoRepeatNgramSize:  req.NoRepeatNgramSize,
		FrequencyPenalty:   req.FrequencyPenalty,
		Stream:             &streamVal,
	}
	payload, err := json.Marshal(frame)
	if err != nil {
		pr.release()
		pr.closeDone()
		return nil, nil, err
	}

	if !w.trySend(payload) {
		pr.release()
		pr.closeDone()
		return nil, nil, ErrWorkerDisconnected
	}

	cancelFn := func() {
		pr.closeDone()
		if pr.release() {
			cancelPayload, _ := json.Marshal(HubFrame{
				Type:      "cancel",
				RequestID: reqID,
			})
			w.trySend(cancelPayload)
		}
	}

	go func() {
		select {
		case <-ctx.Done():
			cancelFn()
		case <-pr.done:
		}
	}()

	return pr.respCh, cancelFn, nil
}

func randomHex(nBytes int) string {
	b := make([]byte, nBytes)
	if _, err := rand.Read(b); err != nil {
		return fmt.Sprintf("%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(b)
}
