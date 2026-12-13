package proxy

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"regexp"
	"strings"
	"time"

	"tinkmind_web/internal/config"
	"tinkmind_web/internal/providers"
	"tinkmind_web/internal/relay"
	"tinkmind_web/internal/sandbox"
	"unicode"
)

const MaxToolRounds = 20

func (s *Service) ResolveMaxToolRounds() int {
	if s.providerStore != nil {
		r := s.providerStore.GetSettings().MaxToolRounds
		if r == 0 {
			return providers.MaxToolRoundsSoftCap
		}
		if r > 0 {
			return r
		}
	}
	return MaxToolRounds
}

func toolBatchSignature(calls []*openAIToolCall) string {
	var b strings.Builder
	for _, tc := range calls {
		b.WriteString(strings.TrimSpace(tc.Function.Name))
		b.WriteByte(':')
		b.WriteString(strings.TrimSpace(tc.Function.Arguments))
		b.WriteByte('|')
	}
	return b.String()
}

type HealthResponse struct {
	Status                 string             `json:"status"`
	Brand                  string             `json:"brand"`
	ModelName              string             `json:"model_name"`
	DefaultContextLength   int                `json:"default_context_length"`
	Models                 []config.ModelSpec `json:"models"`
	BackendOnline          bool               `json:"backend_online"`
	ModelLoaded            bool               `json:"model_loaded"`
	CudaAvailable          bool               `json:"cuda_available"`
	Mode                   string             `json:"mode"`
	OnlineNodes            int                `json:"online_nodes"`
	ModelAdminEnabled      bool               `json:"model_admin_enabled"`
	PySandboxEnabled       bool               `json:"py_sandbox_enabled"`
	PresetProfileKey       string             `json:"preset_profile_key,omitempty"`
	ReasoningEffortPresets map[string]float64 `json:"reasoning_effort_presets"`
}

type ChatMessage struct {
	Role       string           `json:"role"`
	Content    string           `json:"content"`
	ToolCalls  []openAIToolCall `json:"tool_calls,omitempty"`
	ToolCallID string           `json:"tool_call_id,omitempty"`
}

type ChatRequest struct {
	Model              string        `json:"model,omitempty"`
	Messages           []ChatMessage `json:"messages"`
	SystemPrompt       string        `json:"system_prompt,omitempty"`
	ReasoningEffort    string        `json:"reasoning_effort,omitempty"`
	EnableThinking     *bool         `json:"enable_thinking,omitempty"`
	EnableTools        *bool         `json:"enable_tools,omitempty"`
	EarlyExitThreshold *float64      `json:"early_exit_threshold,omitempty"`
	MaxNewTokens       *int          `json:"max_new_tokens,omitempty"`
	Temperature        *float64      `json:"temperature,omitempty"`
	TopP               *float64      `json:"top_p,omitempty"`
	RepetitionPenalty  *float64      `json:"repetition_penalty,omitempty"`
	TopK               *int          `json:"top_k,omitempty"`
	NoRepeatNgramSize  *int          `json:"no_repeat_ngram_size,omitempty"`
	FrequencyPenalty   *float64      `json:"frequency_penalty,omitempty"`
}

type CompactRequest struct {
	Messages    []ChatMessage `json:"messages"`
	Model       string        `json:"model,omitempty"`
	TargetRatio float64       `json:"target_ratio,omitempty"`
}

type CompactResponse struct {
	Summary           string        `json:"summary"`
	CompactedMessages []ChatMessage `json:"compacted_messages"`
	OriginalTokens    int           `json:"original_tokens"`
	CompactedTokens   int           `json:"compacted_tokens"`
	Mode              string        `json:"mode"`
}

type Service struct {
	cfg            config.Config
	probeClient    *http.Client
	streamClient   *http.Client
	providerClient *http.Client
	sandboxOpts    sandbox.Options
	relayHub       *relay.Hub
	providerStore  *providers.Store
}

func NewService(cfg config.Config, sandboxOpts sandbox.Options, relayHub *relay.Hub, providerStore *providers.Store) *Service {
	dialer := &net.Dialer{
		Timeout:   4 * time.Second,
		KeepAlive: 30 * time.Second,
	}
	streamTransport := &http.Transport{
		DialContext:           dialer.DialContext,
		ResponseHeaderTimeout: 30 * time.Second,
		MaxIdleConns:          32,
		IdleConnTimeout:       90 * time.Second,
	}
	return &Service{
		cfg: cfg,
		probeClient: &http.Client{
			Timeout: 1500 * time.Millisecond,
		},
		streamClient: &http.Client{
			Transport: streamTransport,
		},
		providerClient: &http.Client{
			Transport: streamTransport,
			CheckRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
		sandboxOpts:   sandboxOpts,
		relayHub:      relayHub,
		providerStore: providerStore,
	}
}

func defaultPresets() map[string]float64 {
	return map[string]float64{
		"low":    0.55,
		"medium": 0.78,
		"high":   0.92,
	}
}

// ResolveEarlyExitThreshold maps standardized reasoning_effort ("low"|"medium"|"high")
// to internal TinkMind early_exit_threshold presets when no explicit override is provided.
func ResolveEarlyExitThreshold(reasoningEffort string, explicit *float64) *float64 {
	if explicit != nil {
		v := *explicit
		return &v
	}
	key := strings.ToLower(strings.TrimSpace(reasoningEffort))
	if key == "" {
		return nil
	}
	if val, ok := defaultPresets()[key]; ok {
		v := val
		return &v
	}
	return nil
}

func (s *Service) CheckHealth(ctx context.Context) HealthResponse {
	defCtx := s.cfg.DefaultContextLength
	if defCtx <= 0 {
		defCtx = config.DefaultContextLength
	}

	var onlineNodes []relay.NodeStatus
	var relayModels []relay.ModelAggregate
	if s.relayHub != nil {
		onlineNodes = s.relayHub.ListNodes()
		relayModels = s.relayHub.ListModels()
	}

	var providerModels []providers.ProviderModelSpec
	if s.providerStore != nil {
		providerModels = s.providerStore.ListModels()
	}

	// Unified public model catalog: relay > provider > config (deduplicated case-insensitively)
	seen := make(map[string]struct{})
	models := make([]config.ModelSpec, 0, len(relayModels)+len(providerModels)+len(s.cfg.Models))
	addModel := func(spec config.ModelSpec) {
		key := strings.ToLower(strings.TrimSpace(spec.ID))
		if key == "" {
			return
		}
		if _, ok := seen[key]; ok {
			return
		}
		seen[key] = struct{}{}
		if spec.ContextLength <= 0 {
			spec.ContextLength = defCtx
		}
		if strings.TrimSpace(spec.Name) == "" {
			spec.Name = spec.ID
		}
		models = append(models, spec)
	}

	for _, rm := range relayModels {
		addModel(config.ModelSpec{
			ID:            rm.ID,
			Name:          rm.Name,
			ContextLength: rm.ContextLength,
			Source:        "relay",
		})
	}
	for _, pm := range providerModels {
		addModel(config.ModelSpec{
			ID:            pm.ID,
			Name:          pm.Name,
			ContextLength: pm.ContextLength,
			Source:        "provider",
		})
	}
	cfgModels := s.cfg.Models
	if len(cfgModels) == 0 {
		cfgModels = []config.ModelSpec{{
			ID:            s.cfg.ModelName,
			Name:          s.cfg.ModelName,
			ContextLength: defCtx,
			Description:   "128K",
		}}
	}
	for _, cm := range cfgModels {
		cm.Source = "config"
		addModel(cm)
	}

	resp := HealthResponse{
		Status:                 "ok",
		Brand:                  "TinkMind",
		ModelName:              s.cfg.ModelName,
		DefaultContextLength:   defCtx,
		Models:                 models,
		BackendOnline:          false,
		ModelLoaded:            false,
		CudaAvailable:          false,
		Mode:                   "sandbox_demo",
		OnlineNodes:            len(onlineNodes),
		ModelAdminEnabled:      s.cfg.EnableModelAdmin,
		PySandboxEnabled:       s.cfg.EnablePySandbox,
		ReasoningEffortPresets: defaultPresets(),
	}

	if len(relayModels) > 0 {
		resp.Mode = "relay"
		resp.BackendOnline = true
		resp.ModelLoaded = true
		for _, n := range onlineNodes {
			if n.VRAMTotalMB > 0 {
				resp.CudaAvailable = true
				break
			}
		}
		if strings.TrimSpace(resp.ModelName) == "" || resp.ModelName == s.cfg.ModelName {
			resp.ModelName = relayModels[0].ID
		}
		return resp
	}

	if s.cfg.BackendURL != "" {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.cfg.BackendURL+"/api/health", nil)
		if err == nil {
			upResp, uerr := s.probeClient.Do(req)
			if uerr == nil {
				defer upResp.Body.Close()
				if upResp.StatusCode == http.StatusOK {
					resp.BackendOnline = true
					var up struct {
						ModelName              string             `json:"model_name"`
						CudaAvailable          bool               `json:"cuda_available"`
						ModelLoaded            bool               `json:"model_loaded"`
						PresetProfileKey       string             `json:"preset_profile_key"`
						ReasoningEffortPresets map[string]float64 `json:"reasoning_effort_presets"`
					}
					if derr := json.NewDecoder(io.LimitReader(upResp.Body, 1<<20)).Decode(&up); derr == nil {
						if strings.TrimSpace(up.ModelName) != "" {
							resp.ModelName = normalizeBrandName(up.ModelName)
						}
						resp.CudaAvailable = up.CudaAvailable
						resp.ModelLoaded = up.ModelLoaded
						resp.PresetProfileKey = up.PresetProfileKey
						if len(up.ReasoningEffortPresets) > 0 {
							resp.ReasoningEffortPresets = up.ReasoningEffortPresets
						}
					}
				}
			}
		}
	}

	if resp.BackendOnline && resp.ModelLoaded {
		resp.Mode = "myllm"
	} else if len(providerModels) > 0 {
		resp.Mode = "provider"
		resp.BackendOnline = true
		resp.ModelLoaded = true
		if strings.TrimSpace(resp.ModelName) == "" || resp.ModelName == s.cfg.ModelName {
			resp.ModelName = providerModels[0].ID
		}
	} else if s.cfg.OpenAIBaseURL != "" {
		resp.Mode = "openai"
		if resp.ModelName == "" {
			resp.ModelName = s.cfg.OpenAIModel
		}
	} else {
		resp.Mode = "sandbox_demo"
	}
	return resp
}

func normalizeBrandName(name string) string {
	n := strings.TrimSpace(name)
	if strings.EqualFold(n, "LoopMind-1.3B") {
		return "TinkMind-1.3B"
	}
	return n
}

// ForwardHTTP performs a zero-buffer streaming or JSON proxy to TINKMIND_BACKEND_URL.
func (s *Service) ForwardHTTP(w http.ResponseWriter, r *http.Request, body []byte) {
	if s.cfg.BackendURL == "" {
		writeJSONError(w, http.StatusServiceUnavailable, "Python inference backend is not configured.")
		return
	}
	target := s.cfg.BackendURL + r.URL.Path
	if r.URL.RawQuery != "" {
		target += "?" + r.URL.RawQuery
	}

	var bodyReader io.Reader
	if body != nil {
		bodyReader = bytes.NewReader(body)
	}
	upReq, err := http.NewRequestWithContext(r.Context(), r.Method, target, bodyReader)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, err.Error())
		return
	}
	for _, h := range []string{"Content-Type", "Accept", "Authorization"} {
		if val := r.Header.Get(h); val != "" {
			upReq.Header.Set(h, val)
		}
	}

	upResp, err := s.streamClient.Do(upReq)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, fmt.Sprintf("backend unreachable: %v", err))
		return
	}
	defer upResp.Body.Close()

	ct := upResp.Header.Get("Content-Type")
	if ct != "" {
		w.Header().Set("Content-Type", ct)
	}
	isSSE := strings.Contains(strings.ToLower(ct), "text/event-stream")
	if isSSE {
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		w.Header().Set("X-Accel-Buffering", "no")
	}
	w.WriteHeader(upResp.StatusCode)

	flusher, canFlush := w.(http.Flusher)
	if !isSSE {
		buf := make([]byte, 16*1024)
		for {
			n, rerr := upResp.Body.Read(buf)
			if n > 0 {
				if _, werr := w.Write(buf[:n]); werr != nil {
					return
				}
				if canFlush {
					flusher.Flush()
				}
			}
			if rerr != nil {
				return
			}
		}
	}

	reader := bufio.NewReaderSize(upResp.Body, 4096)
	for {
		line, rerr := reader.ReadBytes('\n')
		if len(line) > 0 {
			if _, werr := w.Write(line); werr != nil {
				return
			}
			if canFlush {
				flusher.Flush()
			}
		}
		if rerr != nil {
			return
		}
	}
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{"detail": msg, "error": msg})
}

func setSSEHeaders(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
}

func emitSSE(w http.ResponseWriter, flusher http.Flusher, payload any) error {
	raw, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "data: %s\n\n", raw); err != nil {
		return err
	}
	if flusher != nil {
		flusher.Flush()
	}
	return nil
}

func emitSSEDone(w http.ResponseWriter, flusher http.Flusher) {
	_, _ = io.WriteString(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}

// StreamAgentChat handles POST /api/agent/chat/stream across relay, myllm, openai, and sandbox_demo modes.
func (s *Service) StreamAgentChat(w http.ResponseWriter, r *http.Request, rawBody []byte) {
	var req ChatRequest
	if err := json.Unmarshal(rawBody, &req); err != nil || len(req.Messages) == 0 {
		writeJSONError(w, http.StatusBadRequest, "invalid chat request: messages must be non-empty")
		return
	}

	// Handle /compact workflow command directly in Go Agent
	lastMsg := req.Messages[len(req.Messages)-1]
	if strings.EqualFold(lastMsg.Role, "user") && strings.EqualFold(strings.TrimSpace(lastMsg.Content), "/compact") {
		trimmedMsgs := append([]ChatMessage(nil), req.Messages[:len(req.Messages)-1]...)
		res := s.CompactContext(r.Context(), CompactRequest{
			Messages: trimmedMsgs,
			Model:    req.Model,
		})
		replyText := "对话轮次不足，无需压缩。"
		if strings.TrimSpace(res.Summary) != "" {
			replyText = "[上下文摘要]\n" + res.Summary
		}
		setSSEHeaders(w)
		flusher, _ := w.(http.Flusher)
		_ = emitSSE(w, flusher, map[string]any{
			"type":  "delta",
			"delta": replyText,
			"round": 0,
		})
		_ = emitSSE(w, flusher, map[string]any{
			"type":               "done",
			"text":               replyText,
			"raw_text":           replyText,
			"mode":               res.Mode,
			"compacted_messages": res.CompactedMessages,
			"original_tokens":    res.OriginalTokens,
			"compacted_tokens":   res.CompactedTokens,
		})
		emitSSEDone(w, flusher)
		return
	}

	if s.relayHub != nil && (s.relayHub.HasWorkerForModel(req.Model) || (strings.TrimSpace(req.Model) == "" && s.relayHub.HasOnlineWorkers() && len(s.relayHub.ListModels()) > 0)) {
		s.streamRelayAgentMode(w, r, req)
		return
	}

	if s.providerStore != nil {
		if prov, targetModel, ok := s.providerStore.FindForModel(req.Model); ok {
			validBase, err := providers.ValidateBaseURL(prov.BaseURL)
			if err != nil {
				writeJSONError(w, http.StatusBadGateway, err.Error())
				return
			}
			s.streamOpenAIUpstream(w, r, req, openAIChatEndpointFor(validBase), prov.APIKey, targetModel, "provider")
			return
		}
	}

	health := s.CheckHealth(r.Context())
	if health.Mode == "myllm" {
		s.streamMyLLMMode(w, r, rawBody)
		return
	}
	if s.cfg.OpenAIBaseURL != "" {
		selectedModel := strings.TrimSpace(req.Model)
		if selectedModel == "" {
			selectedModel = s.cfg.OpenAIModel
		}
		s.streamOpenAIUpstream(w, r, req, s.openAIChatEndpoint(), s.cfg.OpenAIAPIKey, selectedModel, "openai")
		return
	}
	s.streamUnconnectedToolOrNotice(w, r, req)
}

func (s *Service) resolveSystemPrompt(explicit string) string {
	if cleaned := strings.TrimSpace(explicit); cleaned != "" {
		return cleaned
	}
	if s.providerStore != nil {
		if sp := strings.TrimSpace(s.providerStore.GetSystemPrompt()); sp != "" {
			return sp
		}
	}
	return providers.DefaultSystemPrompt
}

func enrichMyLLMChatBody(rawBody []byte, defaultSystemPrompt string) []byte {
	var payload map[string]any
	if err := json.Unmarshal(rawBody, &payload); err != nil || payload == nil {
		return rawBody
	}
	changed := false
	if existing, ok := payload["system_prompt"].(string); (!ok || strings.TrimSpace(existing) == "") && strings.TrimSpace(defaultSystemPrompt) != "" {
		payload["system_prompt"] = strings.TrimSpace(defaultSystemPrompt)
		changed = true
	}
	if existing, ok := payload["early_exit_threshold"]; !ok || existing == nil {
		effort, _ := payload["reasoning_effort"].(string)
		if resolved := ResolveEarlyExitThreshold(effort, nil); resolved != nil {
			payload["early_exit_threshold"] = *resolved
			changed = true
		}
	}
	if !changed {
		return rawBody
	}
	enriched, err := json.Marshal(payload)
	if err != nil {
		return rawBody
	}
	return enriched
}

func (s *Service) streamMyLLMMode(w http.ResponseWriter, r *http.Request, rawBody []byte) {
	forwardBody := enrichMyLLMChatBody(rawBody, s.resolveSystemPrompt(""))
	upReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, s.cfg.BackendURL+"/api/infer/chat/stream", bytes.NewReader(forwardBody))
	if err != nil {
		setSSEHeaders(w)
		flusher, _ := w.(http.Flusher)
		_ = emitSSE(w, flusher, map[string]any{"type": "error", "error": err.Error()})
		emitSSEDone(w, flusher)
		return
	}
	upReq.Header.Set("Content-Type", "application/json")
	upReq.Header.Set("Accept", "text/event-stream")

	upResp, err := s.streamClient.Do(upReq)
	if err != nil {
		setSSEHeaders(w)
		flusher, _ := w.(http.Flusher)
		_ = emitSSE(w, flusher, map[string]any{"type": "error", "error": fmt.Sprintf("backend stream error: %v", err)})
		emitSSEDone(w, flusher)
		return
	}
	defer upResp.Body.Close()

	if upResp.StatusCode != http.StatusOK {
		errBytes, _ := io.ReadAll(io.LimitReader(upResp.Body, 8192))
		setSSEHeaders(w)
		flusher, _ := w.(http.Flusher)
		_ = emitSSE(w, flusher, map[string]any{"type": "error", "error": fmt.Sprintf("backend returned HTTP %d: %s", upResp.StatusCode, strings.TrimSpace(string(errBytes)))})
		emitSSEDone(w, flusher)
		return
	}

	setSSEHeaders(w)
	flusher, _ := w.(http.Flusher)
	reader := bufio.NewReaderSize(upResp.Body, 4096)
	sawDoneMarker := false
	for {
		line, rerr := reader.ReadString('\n')
		if line != "" {
			trimmed := strings.TrimSpace(line)
			if trimmed == "data: [DONE]" {
				sawDoneMarker = true
				emitSSEDone(w, flusher)
				return
			}
			if strings.HasPrefix(trimmed, "data:") {
				jsonPart := strings.TrimSpace(strings.TrimPrefix(trimmed, "data:"))
				var ev map[string]any
				if jsonPart != "" && json.Unmarshal([]byte(jsonPart), &ev) == nil {
					if ev["type"] == "done" {
						if _, ok := ev["mode"]; !ok {
							ev["mode"] = "myllm"
						}
					}
					_ = emitSSE(w, flusher, ev)
				} else {
					_, _ = io.WriteString(w, line)
					if flusher != nil {
						flusher.Flush()
					}
				}
			} else if trimmed == "" {
				// handled by emitSSE
			}
		}
		if rerr != nil {
			if !sawDoneMarker {
				emitSSEDone(w, flusher)
			}
			return
		}
	}
}

// ==================== OpenAI-Compatible Mode ====================

type openAIToolCall struct {
	Index    int    `json:"index,omitempty"`
	ID       string `json:"id,omitempty"`
	Type     string `json:"type,omitempty"`
	Function struct {
		Name      string `json:"name,omitempty"`
		Arguments string `json:"arguments,omitempty"`
	} `json:"function"`
}

func openAIChatEndpointFor(baseURL string) string {
	base := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if strings.HasSuffix(base, "/chat/completions") {
		return base
	}
	if strings.HasSuffix(base, "/v1") {
		return base + "/chat/completions"
	}
	return base + "/v1/chat/completions"
}

func openAIModelsEndpointFor(baseURL string) string {
	base := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if strings.HasSuffix(base, "/chat/completions") {
		base = strings.TrimSuffix(base, "/chat/completions")
	}
	if strings.HasSuffix(base, "/models") {
		return base
	}
	if strings.HasSuffix(base, "/v1") {
		return base + "/models"
	}
	return base + "/v1/models"
}

func (s *Service) openAIChatEndpoint() string {
	return openAIChatEndpointFor(s.cfg.OpenAIBaseURL)
}

func isUnsupportedReasoningEffortErr(status int, body string) bool {
	if status != http.StatusBadRequest && status != http.StatusUnprocessableEntity {
		return false
	}
	low := strings.ToLower(body)
	return strings.Contains(low, "reasoning_effort") ||
		strings.Contains(low, "unknown") ||
		strings.Contains(low, "unrecognized") ||
		strings.Contains(low, "unsupported") ||
		strings.Contains(low, "extra_forbidden")
}

func (s *Service) streamOpenAIUpstream(w http.ResponseWriter, r *http.Request, req ChatRequest, endpoint, apiKey, selectedModel, modeLabel string) {
	setSSEHeaders(w)
	flusher, _ := w.(http.Flusher)
	startAll := time.Now()

	enableTools := req.EnableTools == nil || *req.EnableTools
	workingMsgs := make([]map[string]any, 0, len(req.Messages)+2)
	workingMsgs = append(workingMsgs, map[string]any{
		"role":    "system",
		"content": s.resolveSystemPrompt(req.SystemPrompt),
	})
	for _, m := range req.Messages {
		msgMap := map[string]any{
			"role":    m.Role,
			"content": m.Content,
		}
		if len(m.ToolCalls) > 0 {
			msgMap["tool_calls"] = m.ToolCalls
		}
		if m.ToolCallID != "" {
			msgMap["tool_call_id"] = m.ToolCallID
		}
		workingMsgs = append(workingMsgs, msgMap)
	}

	var openAITools []map[string]any
	if enableTools {
		for _, sch := range sandbox.BuiltinSchemas(s.cfg.EnablePySandbox) {
			openAITools = append(openAITools, map[string]any{
				"type": "function",
				"function": map[string]any{
					"name":        sch.Name,
					"description": sch.Description,
					"parameters":  sch.Parameters,
				},
			})
		}
	}

	var fullRaw strings.Builder
	var lastVisible strings.Builder
	totalTokens := 0
	omitReasoningEffort := false
	maxRounds := s.ResolveMaxToolRounds()
	prevToolSig := ""
	forceFinalAnswer := false

	for roundIdx := 0; roundIdx <= maxRounds; roundIdx++ {
		if roundIdx > 0 {
			_ = emitSSE(w, flusher, map[string]any{"type": "step_next", "round": roundIdx})
		}

		payload := map[string]any{
			"model":    selectedModel,
			"messages": workingMsgs,
			"stream":   true,
		}
		if req.Temperature != nil {
			payload["temperature"] = *req.Temperature
		}
		if req.TopP != nil {
			payload["top_p"] = *req.TopP
		}
		if req.MaxNewTokens != nil {
			payload["max_tokens"] = *req.MaxNewTokens
		}
		if len(openAITools) > 0 && roundIdx < maxRounds && !forceFinalAnswer {
			payload["tools"] = openAITools
		}
		effort := strings.TrimSpace(req.ReasoningEffort)
		if effort != "" && !omitReasoningEffort {
			payload["reasoning_effort"] = effort
		}

		doOpenAIReq := func(p map[string]any) (*http.Response, error) {
			bodyBytes, _ := json.Marshal(p)
			upReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
			if err != nil {
				return nil, err
			}
			upReq.Header.Set("Content-Type", "application/json")
			upReq.Header.Set("Accept", "text/event-stream")
			if strings.TrimSpace(apiKey) != "" {
				upReq.Header.Set("Authorization", "Bearer "+strings.TrimSpace(apiKey))
			}
			return s.providerClient.Do(upReq)
		}

		upResp, err := doOpenAIReq(payload)
		if err != nil {
			_ = emitSSE(w, flusher, map[string]any{"type": "error", "error": err.Error()})
			emitSSEDone(w, flusher)
			return
		}

		if upResp.StatusCode != http.StatusOK {
			errBody, _ := io.ReadAll(io.LimitReader(upResp.Body, 4096))
			upResp.Body.Close()
			if effort != "" && !omitReasoningEffort && isUnsupportedReasoningEffortErr(upResp.StatusCode, string(errBody)) {
				omitReasoningEffort = true
				delete(payload, "reasoning_effort")
				upResp, err = doOpenAIReq(payload)
				if err != nil {
					_ = emitSSE(w, flusher, map[string]any{"type": "error", "error": err.Error()})
					emitSSEDone(w, flusher)
					return
				}
				if upResp.StatusCode != http.StatusOK {
					retryErrBody, _ := io.ReadAll(io.LimitReader(upResp.Body, 4096))
					upResp.Body.Close()
					_ = emitSSE(w, flusher, map[string]any{"type": "error", "error": fmt.Sprintf("OpenAI upstream HTTP %d: %s", upResp.StatusCode, strings.TrimSpace(string(retryErrBody)))})
					emitSSEDone(w, flusher)
					return
				}
			} else {
				_ = emitSSE(w, flusher, map[string]any{"type": "error", "error": fmt.Sprintf("OpenAI upstream HTTP %d: %s", upResp.StatusCode, strings.TrimSpace(string(errBody)))})
				emitSSEDone(w, flusher)
				return
			}
		}

		var roundText strings.Builder
		var roundReason strings.Builder
		inThink := false
		toolCallMap := make(map[int]*openAIToolCall)

		reader := bufio.NewReaderSize(upResp.Body, 4096)
		for {
			line, rerr := reader.ReadString('\n')
			trimmed := strings.TrimSpace(line)
			if strings.HasPrefix(trimmed, "data:") {
				dataStr := strings.TrimSpace(strings.TrimPrefix(trimmed, "data:"))
				if dataStr == "[DONE]" {
					break
				}
				var chunk struct {
					Choices []struct {
						Delta struct {
							Content          string           `json:"content"`
							ReasoningContent string           `json:"reasoning_content"`
							ToolCalls        []openAIToolCall `json:"tool_calls"`
						} `json:"delta"`
					} `json:"choices"`
				}
				if json.Unmarshal([]byte(dataStr), &chunk) == nil && len(chunk.Choices) > 0 {
					d := chunk.Choices[0].Delta
					if d.ReasoningContent != "" {
						if !inThink {
							inThink = true
							_ = emitSSE(w, flusher, map[string]any{"type": "delta", "delta": "<think>\n", "round": roundIdx, "synthetic": true})
							fullRaw.WriteString("<think>\n")
						}
						roundReason.WriteString(d.ReasoningContent)
						fullRaw.WriteString(d.ReasoningContent)
						totalTokens++
						_ = emitSSE(w, flusher, map[string]any{"type": "delta", "delta": d.ReasoningContent, "round": roundIdx})
					}
					if d.Content != "" {
						if inThink {
							inThink = false
							_ = emitSSE(w, flusher, map[string]any{"type": "delta", "delta": "\n</think>\n", "round": roundIdx, "synthetic": true})
							fullRaw.WriteString("\n</think>\n")
						}
						roundText.WriteString(d.Content)
						fullRaw.WriteString(d.Content)
						lastVisible.WriteString(d.Content)
						totalTokens++
						_ = emitSSE(w, flusher, map[string]any{"type": "delta", "delta": d.Content, "round": roundIdx})
					}
					for _, tc := range d.ToolCalls {
						entry, ok := toolCallMap[tc.Index]
						if !ok {
							entry = &openAIToolCall{Index: tc.Index, Type: "function"}
							toolCallMap[tc.Index] = entry
						}
						if tc.ID != "" {
							entry.ID = tc.ID
						}
						if tc.Function.Name != "" {
							entry.Function.Name += tc.Function.Name
						}
						if tc.Function.Arguments != "" {
							entry.Function.Arguments += tc.Function.Arguments
						}
					}
				}
			}
			if rerr != nil {
				break
			}
		}
		upResp.Body.Close()

		if inThink {
			_ = emitSSE(w, flusher, map[string]any{"type": "delta", "delta": "\n</think>\n", "round": roundIdx, "synthetic": true})
			fullRaw.WriteString("\n</think>\n")
		}

		if len(toolCallMap) == 0 || !enableTools || roundIdx >= maxRounds || forceFinalAnswer {
			break
		}

		// Execute tool calls in index order
		ordered := make([]*openAIToolCall, 0, len(toolCallMap))
		for idx := 0; idx < len(toolCallMap)+8; idx++ {
			if tc, ok := toolCallMap[idx]; ok {
				ordered = append(ordered, tc)
			}
		}
		if len(ordered) == 0 {
			break
		}
		curSig := toolBatchSignature(ordered)
		if curSig != "" && curSig == prevToolSig {
			forceFinalAnswer = true
		}
		prevToolSig = curSig

		assistantToolCalls := make([]openAIToolCall, 0, len(ordered))
		toolMsgs := make([]map[string]any, 0, len(ordered))
		for i, tc := range ordered {
			callID := tc.ID
			if callID == "" {
				callID = fmt.Sprintf("tc_%d_%d", roundIdx, i)
			}
			argsMap := map[string]any{}
			if strings.TrimSpace(tc.Function.Arguments) != "" {
				if json.Unmarshal([]byte(tc.Function.Arguments), &argsMap) != nil {
					argsMap = map[string]any{"raw": tc.Function.Arguments}
				}
			}
			_ = emitSSE(w, flusher, map[string]any{
				"type":      "tool_call",
				"call_id":   callID,
				"round":     roundIdx,
				"name":      tc.Function.Name,
				"arguments": argsMap,
			})
			execOut := sandbox.ExecuteTool(r.Context(), s.sandboxOpts, tc.Function.Name, argsMap)
			_ = emitSSE(w, flusher, map[string]any{
				"type":        "tool_result",
				"call_id":     callID,
				"round":       roundIdx,
				"name":        execOut.Name,
				"arguments":   execOut.Arguments,
				"result":      execOut.Result,
				"ok":          execOut.OK,
				"duration_ms": execOut.DurationMs,
			})
			tc.ID = callID
			tc.Type = "function"
			assistantToolCalls = append(assistantToolCalls, *tc)
			resJSON, _ := json.Marshal(execOut.Result)
			toolMsgs = append(toolMsgs, map[string]any{
				"role":         "tool",
				"tool_call_id": callID,
				"content":      string(resJSON),
			})
		}
		lastVisible.Reset()
		workingMsgs = append(workingMsgs, map[string]any{
			"role":       "assistant",
			"content":    roundText.String(),
			"tool_calls": assistantToolCalls,
		})
		workingMsgs = append(workingMsgs, toolMsgs...)
	}

	latMs := float64(time.Since(startAll).Microseconds()) / 1000.0
	_ = emitSSE(w, flusher, map[string]any{
		"type":              "done",
		"text":              strings.TrimSpace(lastVisible.String()),
		"raw_text":          fullRaw.String(),
		"mode":              modeLabel,
		"completion_tokens": totalTokens,
		"latency_ms":        float64(int64(latMs*100)) / 100,
	})
	emitSSEDone(w, flusher)
}

// ==================== Unconnected Direct Tool & Notice ====================

var (
	rePureMathExpr = regexp.MustCompile(`^[0-9\s\+\-\*/%\^\.\(\)（）×÷π,a-zA-Z_]+$`)
	reInlineMath   = regexp.MustCompile(`([0-9\.\(\)（）]+(?:\s*[\+\-\*/%\^×÷]\s*[0-9\.\(\)（）]+)+|(?:sqrt|sin|cos|tan|log|log10|log2|exp|factorial|pow|abs)\s*\([^\)]+\))`)
)

type demoAction struct {
	toolName string
	args     map[string]any
}

func detectSandboxToolAction(prompt string, enableTools bool) *demoAction {
	trimmed := strings.TrimSpace(prompt)
	low := strings.ToLower(trimmed)

	if strings.HasPrefix(low, "/calc ") {
		return &demoAction{
			toolName: "calculator",
			args:     map[string]any{"expression": strings.TrimSpace(trimmed[6:])},
		}
	}
	if low == "/time" || strings.HasPrefix(low, "/time ") {
		tz := strings.TrimSpace(trimmed[5:])
		if tz == "" {
			tz = "Asia/Shanghai"
		}
		return &demoAction{
			toolName: "get_current_time",
			args:     map[string]any{"timezone": tz},
		}
	}
	if strings.HasPrefix(low, "/search ") {
		return &demoAction{
			toolName: "web_search",
			args:     map[string]any{"query": strings.TrimSpace(trimmed[8:]), "top_k": 3},
		}
	}
	if strings.HasPrefix(low, "/py ") {
		return &demoAction{
			toolName: "python_eval",
			args:     map[string]any{"code": strings.TrimSpace(trimmed[4:])},
		}
	}

	if !enableTools {
		return nil
	}

	if strings.Contains(low, "几点") || strings.Contains(low, "星期几") || strings.Contains(low, "现在时间") ||
		strings.Contains(low, "当前时间") || strings.Contains(low, "今天日期") || strings.Contains(low, "current time") ||
		strings.Contains(low, "what time") {
		tz := "Asia/Shanghai"
		if strings.Contains(low, "utc") {
			tz = "UTC"
		} else if strings.Contains(low, "tokyo") || strings.Contains(low, "东京") {
			tz = "Asia/Tokyo"
		} else if strings.Contains(low, "new york") || strings.Contains(low, "纽约") {
			tz = "America/New_York"
		} else if strings.Contains(low, "london") || strings.Contains(low, "伦敦") {
			tz = "Europe/London"
		}
		return &demoAction{
			toolName: "get_current_time",
			args:     map[string]any{"timezone": tz},
		}
	}

	if rePureMathExpr.MatchString(trimmed) && (strings.ContainsAny(trimmed, "+-*/%^×÷()") || strings.Contains(low, "sqrt") || strings.Contains(low, "factorial")) {
		res := sandbox.EvalCalculator(trimmed)
		if _, err := res["error"]; !err {
			return &demoAction{
				toolName: "calculator",
				args:     map[string]any{"expression": trimmed},
			}
		}
	}
	if strings.Contains(low, "计算") || strings.Contains(low, "等于多少") || strings.Contains(low, "多少") || strings.Contains(low, "calc") {
		if m := reInlineMath.FindString(trimmed); m != "" {
			return &demoAction{
				toolName: "calculator",
				args:     map[string]any{"expression": m},
			}
		}
	}

	if strings.HasPrefix(low, "搜索") || strings.HasPrefix(low, "查一下") || strings.HasPrefix(low, "查询") ||
		strings.HasPrefix(low, "search ") || strings.Contains(low, "天气") || strings.Contains(low, "最新") {
		q := trimmed
		for _, prefix := range []string{"搜索：", "搜索:", "搜索", "查一下", "查询", "search "} {
			if strings.HasPrefix(low, prefix) {
				q = strings.TrimSpace(trimmed[len(prefix):])
				break
			}
		}
		if q == "" {
			q = trimmed
		}
		return &demoAction{
			toolName: "web_search",
			args:     map[string]any{"query": q, "top_k": 3},
		}
	}

	return nil
}

func (s *Service) streamUnconnectedToolOrNotice(w http.ResponseWriter, r *http.Request, req ChatRequest) {
	setSSEHeaders(w)
	flusher, _ := w.(http.Flusher)
	start := time.Now()

	lastUserPrompt := ""
	for i := len(req.Messages) - 1; i >= 0; i-- {
		if req.Messages[i].Role == "user" {
			lastUserPrompt = req.Messages[i].Content
			break
		}
	}

	enableTools := req.EnableTools == nil || *req.EnableTools
	action := detectSandboxToolAction(lastUserPrompt, enableTools)

	var rawBuf strings.Builder
	var visibleBuf strings.Builder
	tokenCount := 0

	emitDelta := func(round int, text string) {
		rawBuf.WriteString(text)
		tokenCount++
		_ = emitSSE(w, flusher, map[string]any{
			"type":  "delta",
			"delta": text,
			"round": round,
		})
	}

	emitChunkedAnswer := func(round int, answer string) {
		visibleBuf.WriteString(answer)
		runes := []rune(answer)
		chunkSize := 12
		for i := 0; i < len(runes); i += chunkSize {
			end := i + chunkSize
			if end > len(runes) {
				end = len(runes)
			}
			emitDelta(round, string(runes[i:end]))
		}
	}

	if action != nil {
		callID := "tc_0_0"
		_ = emitSSE(w, flusher, map[string]any{
			"type":      "tool_call",
			"call_id":   callID,
			"round":     0,
			"name":      action.toolName,
			"arguments": action.args,
		})
		execOut := sandbox.ExecuteTool(r.Context(), s.sandboxOpts, action.toolName, action.args)
		_ = emitSSE(w, flusher, map[string]any{
			"type":        "tool_result",
			"call_id":     callID,
			"round":       0,
			"name":        execOut.Name,
			"arguments":   execOut.Arguments,
			"result":      execOut.Result,
			"ok":          execOut.OK,
			"duration_ms": execOut.DurationMs,
		})
		_ = emitSSE(w, flusher, map[string]any{"type": "step_next", "round": 1})

		answer := formatSandboxAnswer(action.toolName, execOut)
		emitChunkedAnswer(1, answer)
	} else {
		emitChunkedAnswer(0, "当前暂无可用算力节点或模型。")
	}

	latMs := float64(time.Since(start).Microseconds()) / 1000.0
	_ = emitSSE(w, flusher, map[string]any{
		"type":              "done",
		"text":              strings.TrimSpace(visibleBuf.String()),
		"raw_text":          rawBuf.String(),
		"mode":              "sandbox_demo",
		"completion_tokens": tokenCount,
		"latency_ms":        float64(int64(latMs*100)) / 100,
	})
	emitSSEDone(w, flusher)
}

func formatSandboxAnswer(toolName string, out sandbox.ExecResult) string {
	var sb strings.Builder
	if !out.OK {
		sb.WriteString(fmt.Sprintf("工具 `%s` 执行返回错误：`%v`\n", toolName, out.Result["error"]))
		return sb.String()
	}
	switch toolName {
	case "calculator":
		sb.WriteString(fmt.Sprintf("**计算表达式**：`%v`\n\n**结果**：`%v`\n", out.Result["expression"], out.Result["result"]))
	case "get_current_time":
		sb.WriteString(fmt.Sprintf("**时区**：%v\n\n- **日期时间**：`%v`\n- **星期**：%v\n- **Unix 时间戳**：`%v`\n",
			out.Result["timezone"], out.Result["datetime"], out.Result["weekday"], out.Result["unix_timestamp"]))
	case "web_search":
		hits, _ := out.Result["results"].([]sandbox.SearchHit)
		if len(hits) == 0 {
			sb.WriteString(fmt.Sprintf("检索 `%v` 未找到结果（%v）。\n", out.Result["query"], out.Result["message"]))
		} else {
			sb.WriteString(fmt.Sprintf("已通过 `%v` 检索 **`%v`**（耗时 %.1f ms）：\n\n", out.Result["source"], out.Result["query"], out.DurationMs))
			for i, h := range hits {
				sb.WriteString(fmt.Sprintf("%d. **%s**\n   %s\n   `%s`\n\n", i+1, h.Title, h.Snippet, h.URL))
			}
		}
	default:
		pretty, _ := json.MarshalIndent(out.Result, "", "  ")
		sb.WriteString(fmt.Sprintf("```json\n%s\n```\n", string(pretty)))
	}
	return sb.String()
}

// ==================== Context Compaction ====================

func EstimateMessageTokens(content string) int {
	cjk := 0
	nonCJK := 0
	for _, r := range content {
		if unicode.IsSpace(r) {
			continue
		}
		if unicode.Is(unicode.Han, r) {
			cjk++
		} else {
			nonCJK++
		}
	}
	est := int(float64(cjk)*1.25 + float64(nonCJK)*0.35 + 4.5)
	return est
}

func EstimateMessagesTokens(msgs []ChatMessage) int {
	total := 0
	for _, m := range msgs {
		total += EstimateMessageTokens(m.Content)
	}
	return total
}

func (s *Service) CompactContext(ctx context.Context, req CompactRequest) CompactResponse {
	origTokens := EstimateMessagesTokens(req.Messages)
	ratio := req.TargetRatio
	if ratio <= 0 || ratio > 0.9 {
		ratio = 0.25
	}
	if len(req.Messages) == 0 {
		return CompactResponse{
			Summary:           "",
			CompactedMessages: []ChatMessage{},
			OriginalTokens:    0,
			CompactedTokens:   0,
			Mode:              "extractive",
		}
	}

	// Separate leading system messages and conversation turns
	sysEnd := 0
	for sysEnd < len(req.Messages) && req.Messages[sysEnd].Role == "system" {
		sysEnd++
	}
	leadingSys := append([]ChatMessage(nil), req.Messages[:sysEnd]...)
	turns := req.Messages[sysEnd:]

	// Keep 2..4 most recent turns verbatim depending on target budget
	keepCount := 2
	if len(turns) <= keepCount {
		return CompactResponse{
			Summary:           "",
			CompactedMessages: append([]ChatMessage(nil), req.Messages...),
			OriginalTokens:    origTokens,
			CompactedTokens:   origTokens,
			Mode:              "extractive",
		}
	}

	targetBudget := int(float64(origTokens) * ratio)
	if len(turns) >= 4 {
		fourTailTokens := EstimateMessagesTokens(turns[len(turns)-4:])
		if fourTailTokens <= targetBudget {
			keepCount = 4
		}
	}
	splitIdx := len(turns) - keepCount
	older := turns[:splitIdx]
	recent := turns[splitIdx:]

	mode := "extractive"
	var summary string

	if s.relayHub != nil && (s.relayHub.HasWorkerForModel(req.Model) || (strings.TrimSpace(req.Model) == "" && s.relayHub.HasOnlineWorkers() && len(s.relayHub.ListModels()) > 0)) {
		if llmSum, ok := s.summarizeOlderTurnsViaLLM(ctx, "relay", req.Model, older); ok {
			summary = llmSum
			mode = "relay"
		}
	} else if s.providerStore != nil {
		if _, _, ok := s.providerStore.FindForModel(req.Model); ok {
			if llmSum, ok := s.summarizeOlderTurnsViaLLM(ctx, "provider", req.Model, older); ok {
				summary = llmSum
				mode = "provider"
			}
		}
	}
	if summary == "" {
		health := s.CheckHealth(ctx)
		if health.Mode == "myllm" || health.Mode == "openai" {
			if llmSum, ok := s.summarizeOlderTurnsViaLLM(ctx, health.Mode, req.Model, older); ok {
				summary = llmSum
				mode = health.Mode
			}
		}
	}
	if summary == "" {
		summary = buildExtractiveSummary(older, targetBudget-EstimateMessagesTokens(recent)-EstimateMessagesTokens(leadingSys))
		mode = "extractive"
	}

	compacted := make([]ChatMessage, 0, len(leadingSys)+1+len(recent))
	compacted = append(compacted, leadingSys...)
	compacted = append(compacted, ChatMessage{
		Role:    "assistant",
		Content: "[上下文摘要]\n" + summary,
	})
	compacted = append(compacted, recent...)

	compTokens := EstimateMessagesTokens(compacted)
	return CompactResponse{
		Summary:           summary,
		CompactedMessages: compacted,
		OriginalTokens:    origTokens,
		CompactedTokens:   compTokens,
		Mode:              mode,
	}
}

func buildExtractiveSummary(older []ChatMessage, maxSummaryTokens int) string {
	if maxSummaryTokens < 32 {
		maxSummaryTokens = 64
	}
	var sb strings.Builder
	maxLines := 8
	perLineRunes := 64
	if len(older) > 0 && maxSummaryTokens/len(older) < 40 {
		perLineRunes = 40
	}
	count := 0
	for _, m := range older {
		txt := strings.TrimSpace(m.Content)
		if txt == "" {
			continue
		}
		txt = strings.ReplaceAll(txt, "\r\n", " ")
		txt = strings.ReplaceAll(txt, "\n", " ")
		runes := []rune(txt)
		if len(runes) > perLineRunes {
			txt = string(runes[:perLineRunes]) + "…"
		}
		roleTag := "U"
		if m.Role == "assistant" {
			roleTag = "A"
		}
		line := "- " + roleTag + ": " + txt + "\n"
		if count > 0 && EstimateMessageTokens(sb.String()+line) > maxSummaryTokens {
			sb.WriteString(fmt.Sprintf("- （另有 %d 条早期消息已折叠）\n", len(older)-count))
			break
		}
		sb.WriteString(line)
		count++
		if count >= maxLines && len(older) > maxLines {
			sb.WriteString(fmt.Sprintf("- （另有 %d 条早期消息已折叠）\n", len(older)-count))
			break
		}
	}
	if sb.Len() == 0 {
		return "早期对话已压缩。"
	}
	return strings.TrimSpace(sb.String())
}

func (s *Service) summarizeOlderTurnsViaLLM(ctx context.Context, mode, model string, older []ChatMessage) (string, bool) {
	var transcript strings.Builder
	for _, m := range older {
		txt := strings.TrimSpace(m.Content)
		if txt == "" {
			continue
		}
		runes := []rune(txt)
		if len(runes) > 400 {
			txt = string(runes[:400]) + "…"
		}
		transcript.WriteString(m.Role)
		transcript.WriteString(": ")
		transcript.WriteString(txt)
		transcript.WriteByte('\n')
	}
	prompt := "请将以下历史对话压缩为简洁的中文要点摘要（保留关键事实、参数、决策与未完成事项，不超过 240 字）：\n\n" + transcript.String()

	callCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()

	if mode == "relay" && s.relayHub != nil {
		if sum, ok := s.summarizeOlderTurnsViaRelay(callCtx, model, prompt); ok {
			return sum, true
		}
		return "", false
	}

	if mode == "provider" && s.providerStore != nil {
		if prov, targetModel, ok := s.providerStore.FindForModel(model); ok {
			validBase, err := providers.ValidateBaseURL(prov.BaseURL)
			if err != nil {
				return "", false
			}
			return s.summarizeOlderTurnsViaOpenAI(callCtx, openAIChatEndpointFor(validBase), prov.APIKey, targetModel, prompt)
		}
		return "", false
	}

	if mode == "myllm" && s.cfg.BackendURL != "" {
		body, _ := json.Marshal(map[string]any{
			"messages":       []map[string]string{{"role": "user", "content": prompt}},
			"max_new_tokens": 320,
			"temperature":    0.2,
		})
		req, err := http.NewRequestWithContext(callCtx, http.MethodPost, s.cfg.BackendURL+"/api/infer/chat", bytes.NewReader(body))
		if err != nil {
			return "", false
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := s.providerClient.Do(req)
		if err != nil {
			return "", false
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return "", false
		}
		var out struct {
			Text string `json:"text"`
		}
		if json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&out) == nil && strings.TrimSpace(out.Text) != "" {
			return strings.TrimSpace(out.Text), true
		}
		return "", false
	}

	if mode == "openai" && s.cfg.OpenAIBaseURL != "" {
		selModel := strings.TrimSpace(model)
		if selModel == "" {
			selModel = s.cfg.OpenAIModel
		}
		return s.summarizeOlderTurnsViaOpenAI(callCtx, s.openAIChatEndpoint(), s.cfg.OpenAIAPIKey, selModel, prompt)
	}
	return "", false
}

func (s *Service) summarizeOlderTurnsViaOpenAI(ctx context.Context, endpoint, apiKey, selModel, prompt string) (string, bool) {
	body, _ := json.Marshal(map[string]any{
		"model": selModel,
		"messages": []map[string]string{
			{"role": "system", "content": "你是一个精准的对话上下文摘要器，仅输出简洁摘要要点。"},
			{"role": "user", "content": prompt},
		},
		"max_tokens":  320,
		"temperature": 0.2,
		"stream":      false,
	})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", false
	}
	req.Header.Set("Content-Type", "application/json")
	if strings.TrimSpace(apiKey) != "" {
		req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(apiKey))
	}
	resp, err := s.providerClient.Do(req)
	if err != nil {
		return "", false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", false
	}
	var out struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&out) == nil && len(out.Choices) > 0 {
		txt := strings.TrimSpace(out.Choices[0].Message.Content)
		if txt != "" {
			return txt, true
		}
	}
	return "", false
}
