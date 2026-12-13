package proxy

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"

	"tinkmind_web/internal/providers"
	"tinkmind_web/internal/relay"
	"tinkmind_web/internal/sandbox"
)

type openAIChatReq struct {
	Model         string           `json:"model"`
	Messages      []map[string]any `json:"messages"`
	Tools         []map[string]any `json:"tools,omitempty"`
	Stream        bool             `json:"stream,omitempty"`
	StreamOptions *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options,omitempty"`
	Temperature         *float64 `json:"temperature,omitempty"`
	TopP                *float64 `json:"top_p,omitempty"`
	MaxTokens           *int     `json:"max_tokens,omitempty"`
	MaxCompletionTokens *int     `json:"max_completion_tokens,omitempty"`
	ReasoningEffort     string   `json:"reasoning_effort,omitempty"`
	EarlyExitThreshold  *float64 `json:"early_exit_threshold,omitempty"`
	EnableThinking      *bool    `json:"enable_thinking,omitempty"`
	Stop                any      `json:"stop,omitempty"`
	Seed                *int     `json:"seed,omitempty"`
	RepetitionPenalty   *float64 `json:"repetition_penalty,omitempty"`
	TopK                *int     `json:"top_k,omitempty"`
	NoRepeatNgramSize   *int     `json:"no_repeat_ngram_size,omitempty"`
	FrequencyPenalty    *float64 `json:"frequency_penalty,omitempty"`
}

func writeOpenAIError(w http.ResponseWriter, status int, msg, errType, code string) {
	if errType == "" {
		errType = "server_error"
	}
	errObj := map[string]any{
		"message": msg,
		"type":    errType,
	}
	if code != "" {
		errObj["code"] = code
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": errObj})
}

func normalizeStopSeqs(raw any) []string {
	if raw == nil {
		return nil
	}
	switch v := raw.(type) {
	case string:
		if v == "" {
			return nil
		}
		return []string{v}
	case []string:
		out := make([]string, 0, len(v))
		for _, item := range v {
			if item != "" {
				out = append(out, item)
			}
		}
		return out
	case []any:
		out := make([]string, 0, len(v))
		for _, item := range v {
			if s, ok := item.(string); ok && s != "" {
				out = append(out, s)
			}
		}
		return out
	default:
		return nil
	}
}

func sortedToolCallsFromMap(m map[int]relay.ToolCall) []relay.ToolCall {
	if len(m) == 0 {
		return nil
	}
	keys := make([]int, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Ints(keys)
	out := make([]relay.ToolCall, 0, len(keys))
	for _, k := range keys {
		tc := m[k]
		if tc.Type == "" {
			tc.Type = "function"
		}
		out = append(out, tc)
	}
	return out
}

// HandleOpenAIModels handles GET /v1/models across relay, providers, backend proxy, and static config models.
func (s *Service) HandleOpenAIModels(w http.ResponseWriter, r *http.Request) {
	now := time.Now().Unix()
	seen := make(map[string]struct{})
	data := make([]map[string]any, 0)

	appendModel := func(id string, ctxLen int, workers int, source string) {
		key := strings.ToLower(strings.TrimSpace(id))
		if key == "" {
			return
		}
		if _, ok := seen[key]; ok {
			return
		}
		seen[key] = struct{}{}
		if ctxLen <= 0 {
			ctxLen = s.cfg.DefaultContextLength
		}
		if ctxLen <= 0 {
			ctxLen = 131072
		}
		data = append(data, map[string]any{
			"id":             id,
			"object":         "model",
			"created":        now,
			"owned_by":       "tinkmind",
			"context_length": ctxLen,
			"workers":        workers,
			"source":         source,
		})
	}

	if s.relayHub != nil {
		for _, m := range s.relayHub.ListModels() {
			appendModel(m.ID, m.ContextLength, m.Workers, "relay")
		}
	}
	if s.providerStore != nil {
		for _, m := range s.providerStore.ListModels() {
			appendModel(m.ID, m.ContextLength, 1, "provider")
		}
	}

	if len(data) > 0 {
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"object": "list",
			"data":   data,
		})
		return
	}

	if s.cfg.BackendURL != "" {
		s.ForwardHTTP(w, r, nil)
		return
	}

	if len(s.cfg.Models) == 0 {
		appendModel(s.cfg.ModelName, s.cfg.DefaultContextLength, 0, "config")
	} else {
		for _, m := range s.cfg.Models {
			appendModel(m.ID, m.ContextLength, 0, "config")
		}
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data":   data,
	})
}

// HandleOpenAIChatCompletions handles POST /v1/chat/completions across relay, provider, myllm, openai, or 503.
func (s *Service) HandleOpenAIChatCompletions(w http.ResponseWriter, r *http.Request, rawBody []byte) {
	var req openAIChatReq
	if len(rawBody) == 0 || json.Unmarshal(rawBody, &req) != nil || len(req.Messages) == 0 {
		writeOpenAIError(w, http.StatusBadRequest, "invalid request: messages must be non-empty", "invalid_request_error", "invalid_request")
		return
	}

	if s.relayHub != nil && (s.relayHub.HasWorkerForModel(req.Model) || (strings.TrimSpace(req.Model) == "" && len(s.relayHub.ListModels()) > 0)) {
		s.handleRelayOpenAIChat(w, r, req)
		return
	}

	if s.providerStore != nil {
		if prov, targetModel, ok := s.providerStore.FindForModel(req.Model); ok {
			validBase, err := providers.ValidateBaseURL(prov.BaseURL)
			if err != nil {
				writeOpenAIError(w, http.StatusBadGateway, err.Error(), "server_error", "invalid_provider_url")
				return
			}
			forwardBody := prepareExternalOpenAIBody(rawBody, targetModel)
			s.forwardOpenAIChatEndpoint(w, r, openAIChatEndpointFor(validBase), prov.APIKey, forwardBody)
			return
		}
	}

	if s.cfg.BackendURL != "" {
		s.ForwardHTTP(w, r, rawBody)
		return
	}

	if s.cfg.OpenAIBaseURL != "" {
		forwardBody := prepareExternalOpenAIBody(rawBody, "")
		s.forwardOpenAIChatEndpoint(w, r, s.openAIChatEndpoint(), s.cfg.OpenAIAPIKey, forwardBody)
		return
	}

	writeOpenAIError(w, http.StatusServiceUnavailable, "no online worker or backend available", "service_unavailable", "no_worker_available")
}

func prepareExternalOpenAIBody(rawBody []byte, targetModel string) []byte {
	var obj map[string]any
	if json.Unmarshal(rawBody, &obj) != nil || obj == nil {
		return rawBody
	}
	changed := false
	if _, hasEarlyExit := obj["early_exit_threshold"]; hasEarlyExit {
		delete(obj, "early_exit_threshold")
		changed = true
	}
	if trimmedModel := strings.TrimSpace(targetModel); trimmedModel != "" {
		if cur, _ := obj["model"].(string); cur != trimmedModel {
			obj["model"] = trimmedModel
			changed = true
		}
	}
	if !changed {
		return rawBody
	}
	out, err := json.Marshal(obj)
	if err != nil {
		return rawBody
	}
	return out
}

func (s *Service) forwardOpenAIChatEndpoint(w http.ResponseWriter, r *http.Request, endpoint, apiKey string, rawBody []byte) {
	upReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, endpoint, bytes.NewReader(rawBody))
	if err != nil {
		writeOpenAIError(w, http.StatusBadGateway, err.Error(), "server_error", "upstream_error")
		return
	}
	upReq.Header.Set("Content-Type", "application/json")
	if acc := r.Header.Get("Accept"); acc != "" {
		upReq.Header.Set("Accept", acc)
	}
	if strings.TrimSpace(apiKey) != "" {
		upReq.Header.Set("Authorization", "Bearer "+strings.TrimSpace(apiKey))
	} else if auth := r.Header.Get("Authorization"); auth != "" {
		upReq.Header.Set("Authorization", auth)
	}

	upResp, err := s.providerClient.Do(upReq)
	if err != nil {
		writeOpenAIError(w, http.StatusBadGateway, fmt.Sprintf("openai upstream unreachable: %v", err), "server_error", "upstream_error")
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
		_, _ = io.Copy(w, upResp.Body)
		return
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

func (s *Service) handleRelayOpenAIChat(w http.ResponseWriter, r *http.Request, req openAIChatReq) {
	maxTok := req.MaxTokens
	if maxTok == nil {
		maxTok = req.MaxCompletionTokens
	}
	earlyExit := ResolveEarlyExitThreshold(req.ReasoningEffort, req.EarlyExitThreshold)
	dispatchReq := relay.ChatDispatchRequest{
		Model:              strings.TrimSpace(req.Model),
		Messages:           req.Messages,
		Tools:              req.Tools,
		Temperature:        req.Temperature,
		TopP:               req.TopP,
		MaxTokens:          maxTok,
		ReasoningEffort:    req.ReasoningEffort,
		EarlyExitThreshold: earlyExit,
		EnableThinking:     req.EnableThinking,
		Stop:               normalizeStopSeqs(req.Stop),
		Seed:               req.Seed,
		RepetitionPenalty:  req.RepetitionPenalty,
		TopK:               req.TopK,
		NoRepeatNgramSize:  req.NoRepeatNgramSize,
		FrequencyPenalty:   req.FrequencyPenalty,
		Stream:             req.Stream,
	}

	eventCh, cancelFn, err := s.relayHub.DispatchChat(r.Context(), dispatchReq)
	if err != nil {
		writeOpenAIError(w, http.StatusServiceUnavailable, err.Error(), "service_unavailable", "no_worker_available")
		return
	}
	defer cancelFn()

	modelID := strings.TrimSpace(req.Model)
	if modelID == "" {
		if ms := s.relayHub.ListModels(); len(ms) > 0 {
			modelID = ms[0].ID
		} else {
			modelID = s.cfg.ModelName
		}
	}
	completionID := fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano())
	created := time.Now().Unix()

	if !req.Stream {
		var textBuf strings.Builder
		var reasonBuf strings.Builder
		toolCallMap := make(map[int]relay.ToolCall)

		for {
			select {
			case <-r.Context().Done():
				writeOpenAIError(w, http.StatusRequestTimeout, "request cancelled", "server_error", "cancelled")
				return
			case ev, ok := <-eventCh:
				if !ok {
					writeOpenAIError(w, http.StatusBadGateway, "relay stream ended unexpectedly", "server_error", "worker_disconnected")
					return
				}
				switch ev.Type {
				case "chat_chunk":
					if ev.Delta != "" {
						textBuf.WriteString(ev.Delta)
					}
					if ev.ReasoningContent != "" {
						reasonBuf.WriteString(ev.ReasoningContent)
					}
					for _, tc := range ev.ToolCalls {
						toolCallMap[tc.Index] = tc
					}
				case "chat_err":
					status := ev.Status
					if status < 400 || status >= 600 {
						status = http.StatusBadGateway
					}
					errType := "server_error"
					if status == http.StatusBadRequest {
						errType = "invalid_request_error"
					}
					writeOpenAIError(w, status, ev.Error, errType, ev.Code)
					return
				case "chat_done":
					finalText := ev.Text
					if finalText == "" {
						finalText = textBuf.String()
					}
					finalReason := ev.ReasoningContent
					if finalReason == "" {
						finalReason = reasonBuf.String()
					}
					if len(ev.ToolCalls) > 0 {
						toolCallMap = make(map[int]relay.ToolCall, len(ev.ToolCalls))
						for _, tc := range ev.ToolCalls {
							toolCallMap[tc.Index] = tc
						}
					}
					finalToolCalls := sortedToolCallsFromMap(toolCallMap)

					finishReason := ev.FinishReason
					if finishReason == "" {
						if len(finalToolCalls) > 0 {
							finishReason = "tool_calls"
						} else {
							finishReason = "stop"
						}
					}

					var contentVal any = finalText
					if finalText == "" && len(finalToolCalls) > 0 {
						contentVal = nil
					}
					msgObj := map[string]any{
						"role":    "assistant",
						"content": contentVal,
					}
					if finalReason != "" {
						msgObj["reasoning_content"] = finalReason
					}
					if len(finalToolCalls) > 0 {
						msgObj["tool_calls"] = finalToolCalls
					}

					usage := relay.Usage{}
					if ev.Usage != nil {
						usage = *ev.Usage
					}
					resp := map[string]any{
						"id":      completionID,
						"object":  "chat.completion",
						"created": created,
						"model":   modelID,
						"choices": []map[string]any{{
							"index":         0,
							"message":       msgObj,
							"logprobs":      nil,
							"finish_reason": finishReason,
						}},
						"usage": usage,
					}
					if ev.TinkMind != nil {
						resp["tinkmind"] = ev.TinkMind
					}
					w.Header().Set("Content-Type", "application/json; charset=utf-8")
					w.WriteHeader(http.StatusOK)
					_ = json.NewEncoder(w).Encode(resp)
					return
				}
			}
		}
	}

	// Streaming SSE mode
	setSSEHeaders(w)
	flusher, _ := w.(http.Flusher)

	_ = emitSSE(w, flusher, map[string]any{
		"id":      completionID,
		"object":  "chat.completion.chunk",
		"created": created,
		"model":   modelID,
		"choices": []map[string]any{{
			"index":         0,
			"delta":         map[string]any{"role": "assistant", "content": ""},
			"finish_reason": nil,
		}},
	})

	sentToolIndices := make(map[int]bool)
	includeUsage := req.StreamOptions != nil && req.StreamOptions.IncludeUsage

	for {
		select {
		case <-r.Context().Done():
			return
		case ev, ok := <-eventCh:
			if !ok {
				_ = emitSSE(w, flusher, map[string]any{
					"error": map[string]any{
						"message": "relay stream ended unexpectedly",
						"type":    "server_error",
					},
				})
				emitSSEDone(w, flusher)
				return
			}
			switch ev.Type {
			case "chat_chunk":
				deltaObj := map[string]any{}
				if ev.ReasoningContent != "" {
					deltaObj["reasoning_content"] = ev.ReasoningContent
				}
				if ev.Delta != "" {
					deltaObj["content"] = ev.Delta
				}
				if len(ev.ToolCalls) > 0 {
					newTCs := make([]relay.ToolCall, 0, len(ev.ToolCalls))
					for _, tc := range ev.ToolCalls {
						if !sentToolIndices[tc.Index] {
							sentToolIndices[tc.Index] = true
							if tc.Type == "" {
								tc.Type = "function"
							}
							newTCs = append(newTCs, tc)
						}
					}
					if len(newTCs) > 0 {
						deltaObj["tool_calls"] = newTCs
					}
				}
				if len(deltaObj) > 0 {
					chunk := map[string]any{
						"id":      completionID,
						"object":  "chat.completion.chunk",
						"created": created,
						"model":   modelID,
						"choices": []map[string]any{{
							"index":         0,
							"delta":         deltaObj,
							"finish_reason": nil,
						}},
					}
					if ev.ExitStep > 0 {
						chunk["tinkmind"] = map[string]any{"exit_step": ev.ExitStep}
					}
					_ = emitSSE(w, flusher, chunk)
				}
			case "chat_done":
				if len(ev.ToolCalls) > 0 {
					missing := make([]relay.ToolCall, 0, len(ev.ToolCalls))
					for _, tc := range ev.ToolCalls {
						if !sentToolIndices[tc.Index] {
							sentToolIndices[tc.Index] = true
							if tc.Type == "" {
								tc.Type = "function"
							}
							missing = append(missing, tc)
						}
					}
					if len(missing) > 0 {
						_ = emitSSE(w, flusher, map[string]any{
							"id":      completionID,
							"object":  "chat.completion.chunk",
							"created": created,
							"model":   modelID,
							"choices": []map[string]any{{
								"index":         0,
								"delta":         map[string]any{"tool_calls": missing},
								"finish_reason": nil,
							}},
						})
					}
				}

				finishReason := ev.FinishReason
				if finishReason == "" {
					if len(sentToolIndices) > 0 {
						finishReason = "tool_calls"
					} else {
						finishReason = "stop"
					}
				}
				finalChunk := map[string]any{
					"id":      completionID,
					"object":  "chat.completion.chunk",
					"created": created,
					"model":   modelID,
					"choices": []map[string]any{{
						"index":         0,
						"delta":         map[string]any{},
						"finish_reason": finishReason,
					}},
				}
				if includeUsage && ev.Usage != nil {
					finalChunk["usage"] = ev.Usage
				}
				if ev.TinkMind != nil {
					finalChunk["tinkmind"] = ev.TinkMind
				}
				_ = emitSSE(w, flusher, finalChunk)
				emitSSEDone(w, flusher)
				return
			case "chat_err":
				_ = emitSSE(w, flusher, map[string]any{
					"error": map[string]any{
						"message": ev.Error,
						"type":    "server_error",
					},
				})
				emitSSEDone(w, flusher)
				return
			}
		}
	}
}

func (s *Service) streamRelayAgentMode(w http.ResponseWriter, r *http.Request, req ChatRequest) {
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
	exitStepSum := 0
	exitStepCount := 0
	var lastReportedAvgExit float64

	enableThinking := req.EnableThinking
	if enableThinking == nil {
		defaultThink := true
		enableThinking = &defaultThink
	}

	earlyExit := ResolveEarlyExitThreshold(req.ReasoningEffort, req.EarlyExitThreshold)
	maxRounds := s.ResolveMaxToolRounds()
	prevToolSig := ""
	forceFinalAnswer := false
	for roundIdx := 0; roundIdx <= maxRounds; roundIdx++ {
		if roundIdx > 0 {
			_ = emitSSE(w, flusher, map[string]any{"type": "step_next", "round": roundIdx})
		}

		var roundTools []map[string]any
		if roundIdx < maxRounds && !forceFinalAnswer {
			roundTools = openAITools
		}
		dispatchReq := relay.ChatDispatchRequest{
			Model:              strings.TrimSpace(req.Model),
			Messages:           workingMsgs,
			Tools:              roundTools,
			Temperature:        req.Temperature,
			TopP:               req.TopP,
			MaxTokens:          req.MaxNewTokens,
			ReasoningEffort:    req.ReasoningEffort,
			EarlyExitThreshold: earlyExit,
			EnableThinking:     enableThinking,
			Stop:               []string{"<tool_response>"},
			RepetitionPenalty:  req.RepetitionPenalty,
			TopK:               req.TopK,
			NoRepeatNgramSize:  req.NoRepeatNgramSize,
			FrequencyPenalty:   req.FrequencyPenalty,
			Stream:             true,
		}

		eventCh, cancelFn, err := s.relayHub.DispatchChat(r.Context(), dispatchReq)
		if err != nil {
			_ = emitSSE(w, flusher, map[string]any{"type": "error", "error": err.Error()})
			emitSSEDone(w, flusher)
			return
		}

		var roundText strings.Builder
		inThink := false
		toolCallMap := make(map[int]relay.ToolCall)
		roundFailed := false

	roundLoop:
		for {
			select {
			case <-r.Context().Done():
				cancelFn()
				return
			case ev, ok := <-eventCh:
				if !ok {
					roundFailed = true
					if inThink {
						inThink = false
						_ = emitSSE(w, flusher, map[string]any{"type": "delta", "delta": "\n</think>\n", "round": roundIdx, "synthetic": true})
						fullRaw.WriteString("\n</think>\n")
					}
					_ = emitSSE(w, flusher, map[string]any{"type": "error", "error": "relay stream interrupted"})
					emitSSEDone(w, flusher)
					break roundLoop
				}
				switch ev.Type {
				case "chat_chunk":
					if ev.ReasoningContent != "" {
						if !inThink {
							inThink = true
							_ = emitSSE(w, flusher, map[string]any{"type": "delta", "delta": "<think>\n", "round": roundIdx, "synthetic": true})
							fullRaw.WriteString("<think>\n")
						}
						fullRaw.WriteString(ev.ReasoningContent)
						totalTokens++
						deltaEv := map[string]any{"type": "delta", "delta": ev.ReasoningContent, "round": roundIdx}
						if ev.ExitStep > 0 {
							deltaEv["exit_step"] = ev.ExitStep
							exitStepSum += ev.ExitStep
							exitStepCount++
						}
						_ = emitSSE(w, flusher, deltaEv)
					}
					if ev.Delta != "" {
						if inThink {
							inThink = false
							_ = emitSSE(w, flusher, map[string]any{"type": "delta", "delta": "\n</think>\n", "round": roundIdx, "synthetic": true})
							fullRaw.WriteString("\n</think>\n")
						}
						roundText.WriteString(ev.Delta)
						fullRaw.WriteString(ev.Delta)
						lastVisible.WriteString(ev.Delta)
						totalTokens++
						deltaEv := map[string]any{"type": "delta", "delta": ev.Delta, "round": roundIdx}
						if ev.ExitStep > 0 {
							deltaEv["exit_step"] = ev.ExitStep
							exitStepSum += ev.ExitStep
							exitStepCount++
						}
						_ = emitSSE(w, flusher, deltaEv)
					}
					for _, tc := range ev.ToolCalls {
						toolCallMap[tc.Index] = tc
					}
				case "chat_err":
					roundFailed = true
					if inThink {
						inThink = false
						_ = emitSSE(w, flusher, map[string]any{"type": "delta", "delta": "\n</think>\n", "round": roundIdx, "synthetic": true})
						fullRaw.WriteString("\n</think>\n")
					}
					_ = emitSSE(w, flusher, map[string]any{"type": "error", "error": ev.Error})
					emitSSEDone(w, flusher)
					break roundLoop
				case "chat_done":
					if len(ev.ToolCalls) > 0 {
						toolCallMap = make(map[int]relay.ToolCall, len(ev.ToolCalls))
						for _, tc := range ev.ToolCalls {
							toolCallMap[tc.Index] = tc
						}
					}
					if roundText.Len() == 0 && ev.Text != "" && len(toolCallMap) == 0 {
						if inThink {
							inThink = false
							_ = emitSSE(w, flusher, map[string]any{"type": "delta", "delta": "\n</think>\n", "round": roundIdx, "synthetic": true})
							fullRaw.WriteString("\n</think>\n")
						}
						roundText.WriteString(ev.Text)
						fullRaw.WriteString(ev.Text)
						lastVisible.WriteString(ev.Text)
						_ = emitSSE(w, flusher, map[string]any{"type": "delta", "delta": ev.Text, "round": roundIdx})
					}
					if ev.Usage != nil && ev.Usage.CompletionTokens > 0 && totalTokens == 0 {
						totalTokens += ev.Usage.CompletionTokens
					}
					if ev.TinkMind != nil && ev.TinkMind.AvgExitSteps > 0 {
						lastReportedAvgExit = ev.TinkMind.AvgExitSteps
					}
					break roundLoop
				}
			}
		}
		cancelFn()
		if roundFailed {
			return
		}

		if inThink {
			_ = emitSSE(w, flusher, map[string]any{"type": "delta", "delta": "\n</think>\n", "round": roundIdx, "synthetic": true})
			fullRaw.WriteString("\n</think>\n")
		}

		if len(toolCallMap) == 0 || !enableTools || roundIdx >= maxRounds || forceFinalAnswer {
			break
		}

		ordered := sortedToolCallsFromMap(toolCallMap)
		if len(ordered) == 0 {
			break
		}
		var sigB strings.Builder
		for _, tc := range ordered {
			sigB.WriteString(strings.TrimSpace(tc.Function.Name))
			sigB.WriteByte(':')
			sigB.WriteString(strings.TrimSpace(tc.Function.Arguments))
			sigB.WriteByte('|')
		}
		curSig := sigB.String()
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

			var oaTC openAIToolCall
			oaTC.Index = tc.Index
			oaTC.ID = callID
			oaTC.Type = "function"
			oaTC.Function.Name = tc.Function.Name
			oaTC.Function.Arguments = tc.Function.Arguments
			assistantToolCalls = append(assistantToolCalls, oaTC)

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

	avgExit := lastReportedAvgExit
	if avgExit == 0 && exitStepCount > 0 {
		avgExit = float64(int64((float64(exitStepSum)/float64(exitStepCount))*1000)) / 1000
	}
	latMs := float64(time.Since(startAll).Microseconds()) / 1000.0
	donePayload := map[string]any{
		"type":              "done",
		"text":              strings.TrimSpace(lastVisible.String()),
		"raw_text":          fullRaw.String(),
		"mode":              "relay",
		"completion_tokens": totalTokens,
		"latency_ms":        float64(int64(latMs*100)) / 100,
	}
	if avgExit > 0 {
		donePayload["avg_exit_steps"] = avgExit
	}
	_ = emitSSE(w, flusher, donePayload)
	emitSSEDone(w, flusher)
}

func (s *Service) summarizeOlderTurnsViaRelay(ctx context.Context, model string, prompt string) (string, bool) {
	if s.relayHub == nil {
		return "", false
	}
	maxTok := 320
	temp := 0.2
	think := false
	eventCh, cancelFn, err := s.relayHub.DispatchChat(ctx, relay.ChatDispatchRequest{
		Model: strings.TrimSpace(model),
		Messages: []map[string]any{
			{"role": "system", "content": "你是一个精准的对话上下文摘要器，仅输出简洁摘要要点。"},
			{"role": "user", "content": prompt},
		},
		MaxTokens:      &maxTok,
		Temperature:    &temp,
		EnableThinking: &think,
		Stream:         false,
	})
	if err != nil {
		return "", false
	}
	defer cancelFn()

	var textBuf strings.Builder
	for {
		select {
		case <-ctx.Done():
			return "", false
		case ev, ok := <-eventCh:
			if !ok {
				txt := strings.TrimSpace(textBuf.String())
				if txt != "" {
					return txt, true
				}
				return "", false
			}
			switch ev.Type {
			case "chat_chunk":
				textBuf.WriteString(ev.Delta)
			case "chat_err":
				return "", false
			case "chat_done":
				txt := strings.TrimSpace(ev.Text)
				if txt == "" {
					txt = strings.TrimSpace(textBuf.String())
				}
				if txt != "" {
					return txt, true
				}
				return "", false
			}
		}
	}
}

type ProviderTestRequest struct {
	ID      string `json:"id,omitempty"`
	BaseURL string `json:"base_url,omitempty"`
	APIKey  string `json:"api_key,omitempty"`
	ModelID string `json:"model_id,omitempty"`
}

type ProviderTestResult struct {
	OK        bool     `json:"ok"`
	LatencyMs float64  `json:"latency_ms"`
	Error     string   `json:"error,omitempty"`
	Models    []string `json:"models,omitempty"`
}

func (s *Service) TestProvider(ctx context.Context, req ProviderTestRequest) ProviderTestResult {
	baseURL := strings.TrimSpace(req.BaseURL)
	apiKey := strings.TrimSpace(req.APIKey)
	modelID := strings.TrimSpace(req.ModelID)

	if strings.TrimSpace(req.ID) != "" && s.providerStore != nil {
		if prov, ok := s.providerStore.GetByID(req.ID); ok {
			if baseURL == "" {
				baseURL = prov.BaseURL
			}
			if apiKey == "" {
				apiKey = prov.APIKey
			}
			if modelID == "" && len(prov.Models) > 0 {
				modelID = prov.Models[0]
			}
		} else if baseURL == "" {
			return ProviderTestResult{OK: false, Error: "provider not found"}
		}
	}

	validBase, err := providers.ValidateBaseURL(baseURL)
	if err != nil {
		return ProviderTestResult{OK: false, Error: err.Error()}
	}

	testCtx, cancel := context.WithTimeout(ctx, 8*time.Second)
	defer cancel()

	client := &http.Client{
		Timeout: 8 * time.Second,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
	start := time.Now()

	// Step 1: Probe GET <base_url>/models
	modelsURL := openAIModelsEndpointFor(validBase)
	mReq, err := http.NewRequestWithContext(testCtx, http.MethodGet, modelsURL, nil)
	if err != nil {
		return ProviderTestResult{OK: false, Error: err.Error()}
	}
	if apiKey != "" {
		mReq.Header.Set("Authorization", "Bearer "+apiKey)
	}
	mResp, mErr := client.Do(mReq)
	if mErr == nil {
		raw, _ := io.ReadAll(io.LimitReader(mResp.Body, 512*1024))
		mResp.Body.Close()
		latMs := float64(int64(float64(time.Since(start).Microseconds())/10.0)) / 100.0
		if mResp.StatusCode == http.StatusOK {
			var parsed struct {
				Data []struct {
					ID string `json:"id"`
				} `json:"data"`
			}
			var modelIDs []string
			if json.Unmarshal(raw, &parsed) == nil {
				for _, item := range parsed.Data {
					if id := strings.TrimSpace(item.ID); id != "" {
						modelIDs = append(modelIDs, id)
						if len(modelIDs) >= 50 {
							break
						}
					}
				}
			}
			return ProviderTestResult{
				OK:        true,
				LatencyMs: latMs,
				Models:    modelIDs,
			}
		}
		if modelID == "" {
			return ProviderTestResult{
				OK:        false,
				LatencyMs: latMs,
				Error:     fmt.Sprintf("HTTP %d from %s", mResp.StatusCode, modelsURL),
			}
		}
	} else if modelID == "" {
		latMs := float64(int64(float64(time.Since(start).Microseconds())/10.0)) / 100.0
		return ProviderTestResult{
			OK:        false,
			LatencyMs: latMs,
			Error:     mErr.Error(),
		}
	}

	// Step 2: Fallback minimal POST <base_url>/chat/completions (max_tokens: 1)
	chatURL := openAIChatEndpointFor(validBase)
	payload, _ := json.Marshal(map[string]any{
		"model":      modelID,
		"messages":   []map[string]string{{"role": "user", "content": "hi"}},
		"max_tokens": 1,
		"stream":     false,
	})
	cReq, err := http.NewRequestWithContext(testCtx, http.MethodPost, chatURL, bytes.NewReader(payload))
	if err != nil {
		return ProviderTestResult{OK: false, Error: err.Error()}
	}
	cReq.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		cReq.Header.Set("Authorization", "Bearer "+apiKey)
	}
	cResp, cErr := client.Do(cReq)
	latMs := float64(int64(float64(time.Since(start).Microseconds())/10.0)) / 100.0
	if cErr != nil {
		return ProviderTestResult{OK: false, LatencyMs: latMs, Error: cErr.Error()}
	}
	errBody, _ := io.ReadAll(io.LimitReader(cResp.Body, 4096))
	cResp.Body.Close()
	if cResp.StatusCode >= 200 && cResp.StatusCode < 300 {
		return ProviderTestResult{OK: true, LatencyMs: latMs}
	}
	msg := strings.TrimSpace(string(errBody))
	if len(msg) > 200 {
		msg = msg[:200]
	}
	if msg == "" {
		msg = fmt.Sprintf("HTTP %d", cResp.StatusCode)
	}
	return ProviderTestResult{
		OK:        false,
		LatencyMs: latMs,
		Error:     fmt.Sprintf("HTTP %d: %s", cResp.StatusCode, msg),
	}
}
