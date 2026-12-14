package proxy

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"

	"tinkmind_web/internal/providers"
	"tinkmind_web/internal/relay"
	"tinkmind_web/internal/sandbox"
)

type openResponsesReq struct {
	Model              string         `json:"model,omitempty"`
	Input              any            `json:"input"`
	Instructions       string         `json:"instructions,omitempty"`
	Tools              []any          `json:"tools,omitempty"`
	ToolChoice         any            `json:"tool_choice,omitempty"`
	Reasoning          map[string]any `json:"reasoning,omitempty"`
	ReasoningEffort    string         `json:"reasoning_effort,omitempty"`
	EnableThinking     *bool          `json:"enable_thinking,omitempty"`
	EarlyExitThreshold *float64       `json:"early_exit_threshold,omitempty"`
	Stream             bool           `json:"stream,omitempty"`
	Temperature        *float64       `json:"temperature,omitempty"`
	TopP               *float64       `json:"top_p,omitempty"`
	MaxOutputTokens    *int           `json:"max_output_tokens,omitempty"`
	MaxTokens          *int           `json:"max_tokens,omitempty"`
	Stop               any            `json:"stop,omitempty"`
	Seed               *int           `json:"seed,omitempty"`
	RepetitionPenalty  *float64       `json:"repetition_penalty,omitempty"`
	TopK               *int           `json:"top_k,omitempty"`
	NoRepeatNgramSize  *int           `json:"no_repeat_ngram_size,omitempty"`
	FrequencyPenalty   *float64       `json:"frequency_penalty,omitempty"`
}

func openAIResponsesEndpointFor(baseURL string) string {
	base := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if strings.HasSuffix(base, "/responses") {
		return base
	}
	if strings.HasSuffix(base, "/v1") {
		return base + "/responses"
	}
	return base + "/responses"
}

func openAIResponsesFallbackFor(baseURL string) string {
	base := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if base == "" || strings.HasSuffix(base, "/responses") || strings.HasSuffix(base, "/v1") {
		return ""
	}
	u, err := url.Parse(base)
	if err != nil {
		return ""
	}
	if u.Path == "" || u.Path == "/" {
		return base + "/v1/responses"
	}
	return ""
}

func openAIModelsEndpointFor(baseURL string) string {
	base := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if strings.HasSuffix(base, "/chat/completions") {
		base = strings.TrimSuffix(base, "/chat/completions")
	}
	if strings.HasSuffix(base, "/responses") {
		base = strings.TrimSuffix(base, "/responses")
	}
	if strings.HasSuffix(base, "/models") {
		return base
	}
	if strings.HasSuffix(base, "/v1") {
		return base + "/models"
	}
	return base + "/v1/models"
}

func writeOpenAIError(w http.ResponseWriter, status int, msg, errType, code string) {
	writeOpenAIParamError(w, status, msg, errType, "", code)
}

func writeOpenAIParamError(w http.ResponseWriter, status int, msg, errType, param, code string) {
	if errType == "" {
		errType = "server_error"
	}
	errObj := map[string]any{
		"message": msg,
		"type":    errType,
	}
	if param != "" {
		errObj["param"] = param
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

func randomGatewayHex(nBytes int) string {
	b := make([]byte, nBytes)
	if _, err := rand.Read(b); err != nil {
		return fmt.Sprintf("%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(b)
}

// HandleOpenAIModels handles GET /v1/models using the unified ResolveUsableModels catalog.
func (s *Service) HandleOpenAIModels(w http.ResponseWriter, r *http.Request) {
	var relayModels []relay.ModelAggregate
	if s.relayHub != nil {
		relayModels = s.relayHub.ListModels()
	}
	var providerModels []providers.ProviderModelSpec
	if s.providerStore != nil {
		providerModels = s.providerStore.ListModels()
	}

	if len(relayModels) == 0 && len(providerModels) == 0 && s.cfg.BackendURL != "" {
		fwdReq := r
		if r.URL != nil && r.URL.Path == "/models" {
			fwdReq = r.Clone(r.Context())
			fwdReq.URL.Path = "/v1/models"
			fwdReq.URL.RawPath = ""
		}
		s.ForwardHTTP(w, fwdReq, nil)
		return
	}

	usable := s.resolveUsableModels(r.Context(), relayModels, providerModels, nil)
	now := time.Now().Unix()
	data := make([]map[string]any, 0, len(usable))
	for _, um := range usable {
		data = append(data, modelObjectMap(um, now))
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data":   data,
	})
}

func modelObjectMap(um UsableModel, created int64) map[string]any {
	return map[string]any{
		"id":             um.Spec.ID,
		"object":         "model",
		"created":        created,
		"owned_by":       "tinkmind",
		"context_length": um.Spec.ContextLength,
		"workers":        um.Workers,
		"source":         um.Spec.Source,
	}
}

func (s *Service) probeBackendModelsList(ctx context.Context) ([]map[string]any, bool) {
	if s.cfg.BackendURL == "" {
		return nil, false
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.cfg.BackendURL+"/v1/models", nil)
	if err != nil {
		return nil, false
	}
	resp, err := s.probeClient.Do(req)
	if err != nil {
		return nil, false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, false
	}
	var payload struct {
		Data []map[string]any `json:"data"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 2<<20)).Decode(&payload); err != nil {
		return nil, false
	}
	return payload.Data, true
}

// HandleOpenAIModelRetrieve handles GET /v1/models/:model and GET /models/:model.
func (s *Service) HandleOpenAIModelRetrieve(w http.ResponseWriter, r *http.Request, modelID string) {
	target := strings.TrimSpace(modelID)
	if target == "" {
		writeOpenAIParamError(w, http.StatusNotFound, "The model '' does not exist", "invalid_request_error", "model", "model_not_found")
		return
	}

	var relayModels []relay.ModelAggregate
	if s.relayHub != nil {
		relayModels = s.relayHub.ListModels()
	}
	var providerModels []providers.ProviderModelSpec
	if s.providerStore != nil {
		providerModels = s.providerStore.ListModels()
	}

	now := time.Now().Unix()
	if len(relayModels) == 0 && len(providerModels) == 0 && s.cfg.BackendURL != "" {
		if list, ok := s.probeBackendModelsList(r.Context()); ok {
			for _, item := range list {
				id := strings.TrimSpace(asString(item["id"]))
				if id != "" && strings.EqualFold(id, target) {
					out := cloneMap(item)
					out["id"] = id
					out["object"] = "model"
					if out["created"] == nil {
						out["created"] = now
					}
					if strings.TrimSpace(asString(out["owned_by"])) == "" {
						out["owned_by"] = "tinkmind"
					}
					if _, hasCtx := asInt(out["context_length"]); !hasCtx {
						out["context_length"] = s.defaultCtxLen()
					}
					if _, hasWorkers := asInt(out["workers"]); !hasWorkers {
						out["workers"] = 1
					}
					if strings.TrimSpace(asString(out["source"])) == "" {
						out["source"] = "myllm"
					}
					w.Header().Set("Content-Type", "application/json; charset=utf-8")
					w.WriteHeader(http.StatusOK)
					_ = json.NewEncoder(w).Encode(out)
					return
				}
			}
			writeOpenAIParamError(w, http.StatusNotFound, fmt.Sprintf("The model '%s' does not exist", target), "invalid_request_error", "model", "model_not_found")
			return
		}
	}

	usable := s.resolveUsableModels(r.Context(), relayModels, providerModels, nil)
	for _, um := range usable {
		if strings.EqualFold(um.Spec.ID, target) {
			w.Header().Set("Content-Type", "application/json; charset=utf-8")
			w.WriteHeader(http.StatusOK)
			_ = json.NewEncoder(w).Encode(modelObjectMap(um, now))
			return
		}
	}

	writeOpenAIParamError(w, http.StatusNotFound, fmt.Sprintf("The model '%s' does not exist", target), "invalid_request_error", "model", "model_not_found")
}

func validateResponsesInput(input any) bool {
	if input == nil {
		return false
	}
	switch v := input.(type) {
	case string:
		return strings.TrimSpace(v) != ""
	case []any:
		return len(v) > 0
	default:
		return false
	}
}

func resolveResponsesEffort(req openResponsesReq) string {
	if req.Reasoning != nil {
		if eff, ok := req.Reasoning["effort"].(string); ok && strings.TrimSpace(eff) != "" {
			return strings.TrimSpace(eff)
		}
	}
	return strings.TrimSpace(req.ReasoningEffort)
}

func cloneJSONValue(v any) any {
	if v == nil {
		return nil
	}
	raw, err := json.Marshal(v)
	if err != nil {
		return v
	}
	var out any
	if err := json.Unmarshal(raw, &out); err != nil {
		return v
	}
	return out
}

func cloneMap(m map[string]any) map[string]any {
	if m == nil {
		return nil
	}
	out, _ := cloneJSONValue(m).(map[string]any)
	return out
}

func (s *Service) partitionResponsesTools(rawTools []any, rawToolChoice any) ([]map[string]any, any, bool) {
	clientToolNames := make(map[string]bool)
	seenNames := make(map[string]bool)
	upstreamTools := make([]map[string]any, 0, len(rawTools)+1)
	wantsWebSearch := false

	for _, item := range rawTools {
		m, ok := item.(map[string]any)
		if !ok || m == nil {
			continue
		}
		tType := strings.ToLower(strings.TrimSpace(asString(m["type"])))
		switch tType {
		case "web_search", "web_search_preview":
			wantsWebSearch = true
		case "function":
			flat := map[string]any{"type": "function"}
			var fnName string
			if fnMap, ok := m["function"].(map[string]any); ok && fnMap != nil {
				fnName = strings.TrimSpace(asString(fnMap["name"]))
				if fnName != "" {
					flat["name"] = fnName
				}
				if desc := asString(fnMap["description"]); desc != "" {
					flat["description"] = desc
				}
				if params, exists := fnMap["parameters"]; exists && params != nil {
					flat["parameters"] = cloneJSONValue(params)
				}
				if strict, exists := fnMap["strict"]; exists {
					flat["strict"] = strict
				}
			} else {
				fnName = strings.TrimSpace(asString(m["name"]))
				if fnName != "" {
					flat["name"] = fnName
				}
				if desc := asString(m["description"]); desc != "" {
					flat["description"] = desc
				}
				if params, exists := m["parameters"]; exists && params != nil {
					flat["parameters"] = cloneJSONValue(params)
				}
				if strict, exists := m["strict"]; exists {
					flat["strict"] = strict
				}
			}
			if fnName == "" {
				continue
			}
			key := strings.ToLower(fnName)
			clientToolNames[key] = true
			if seenNames[key] {
				continue
			}
			seenNames[key] = true
			upstreamTools = append(upstreamTools, flat)
		}
	}

	serverWebSearchActive := false
	if wantsWebSearch && !clientToolNames["web_search"] {
		serverWebSearchActive = true
		for _, sch := range sandbox.BuiltinSchemas(s.cfg.EnablePySandbox) {
			if sch.Name == "web_search" {
				if !seenNames["web_search"] {
					seenNames["web_search"] = true
					upstreamTools = append(upstreamTools, map[string]any{
						"type":        "function",
						"name":        sch.Name,
						"description": sch.Description,
						"parameters":  cloneJSONValue(sch.Parameters),
					})
				}
				break
			}
		}
	}

	toolChoice := rawToolChoice
	if tcMap, ok := rawToolChoice.(map[string]any); ok && tcMap != nil {
		tcType := strings.ToLower(strings.TrimSpace(asString(tcMap["type"])))
		if (tcType == "web_search" || tcType == "web_search_preview") && serverWebSearchActive {
			toolChoice = map[string]any{
				"type": "function",
				"name": "web_search",
			}
		}
	}

	return upstreamTools, toolChoice, serverWebSearchActive
}

func formatWebSearchSummaryItem(m map[string]any) (map[string]any, bool) {
	query := strings.TrimSpace(asString(m["query"]))
	if query == "" {
		if act, ok := m["action"].(map[string]any); ok && act != nil {
			query = strings.TrimSpace(asString(act["query"]))
		}
	}
	if query == "" {
		if qs, ok := m["queries"].([]any); ok && len(qs) > 0 {
			query = strings.TrimSpace(asString(qs[0]))
		}
	}

	resultsRaw := m["results"]
	var resultParts []string
	switch rv := resultsRaw.(type) {
	case []any:
		limit := len(rv)
		if limit > 5 {
			limit = 5
		}
		for i := 0; i < limit; i++ {
			if hit, ok := rv[i].(map[string]any); ok && hit != nil {
				title := strings.TrimSpace(asString(hit["title"]))
				snippet := strings.TrimSpace(asString(hit["snippet"]))
				if snippet == "" {
					snippet = strings.TrimSpace(asString(hit["content"]))
				}
				u := strings.TrimSpace(asString(hit["url"]))
				var seg []string
				if title != "" {
					seg = append(seg, title)
				}
				if snippet != "" {
					seg = append(seg, snippet)
				}
				if u != "" {
					seg = append(seg, "("+u+")")
				}
				if len(seg) > 0 {
					resultParts = append(resultParts, strings.Join(seg, " - "))
				}
			} else if s := strings.TrimSpace(asString(rv[i])); s != "" {
				resultParts = append(resultParts, s)
			}
		}
	case string:
		if s := strings.TrimSpace(rv); s != "" {
			resultParts = append(resultParts, s)
		}
	case map[string]any:
		if raw, err := json.Marshal(rv); err == nil && string(raw) != "{}" {
			resultParts = append(resultParts, string(raw))
		}
	}

	if query == "" && len(resultParts) == 0 {
		return nil, false
	}

	header := "[web_search]"
	if query != "" {
		header = "[web_search: " + query + "]"
	}
	content := header
	if len(resultParts) > 0 {
		content += " " + strings.Join(resultParts, " | ")
	}
	return map[string]any{
		"type":    "message",
		"role":    "assistant",
		"content": content,
	}, true
}

func prepareUpstreamInput(input any) any {
	arr, ok := input.([]any)
	if !ok {
		return input
	}

	pairedCallIDs := make(map[string]bool)
	for _, rawItem := range arr {
		m, ok := rawItem.(map[string]any)
		if !ok || m == nil {
			continue
		}
		if strings.EqualFold(strings.TrimSpace(asString(m["type"])), "function_call_output") {
			if cid := strings.TrimSpace(asString(m["call_id"])); cid != "" {
				pairedCallIDs[cid] = true
			}
		}
	}

	out := make([]any, 0, len(arr))
	for _, rawItem := range arr {
		m, ok := rawItem.(map[string]any)
		if !ok || m == nil {
			out = append(out, rawItem)
			continue
		}
		itemType := strings.ToLower(strings.TrimSpace(asString(m["type"])))
		switch itemType {
		case "web_search_call":
			if msgItem, keep := formatWebSearchSummaryItem(m); keep {
				out = append(out, msgItem)
			}
		case "function_call":
			name := strings.ToLower(strings.TrimSpace(asString(m["name"])))
			cid := strings.TrimSpace(asString(m["call_id"]))
			if name == "web_search" && (cid == "" || !pairedCallIDs[cid]) {
				continue
			}
			out = append(out, cloneMap(m))
		default:
			out = append(out, cloneMap(m))
		}
	}
	return out
}

func ensureInputArray(input any) []any {
	if arr, ok := input.([]any); ok {
		out := make([]any, len(arr))
		copy(out, arr)
		return out
	}
	if s, ok := input.(string); ok {
		return []any{
			map[string]any{
				"type":    "message",
				"role":    "user",
				"content": s,
			},
		}
	}
	return []any{}
}

func asString(v any) string {
	if v == nil {
		return ""
	}
	if s, ok := v.(string); ok {
		return s
	}
	return ""
}

func asInt(v any) (int, bool) {
	switch n := v.(type) {
	case int:
		return n, true
	case int64:
		return int(n), true
	case float64:
		return int(n), true
	case json.Number:
		if iv, err := n.Int64(); err == nil {
			return int(iv), true
		}
	}
	return 0, false
}

func isUnsupportedReasoningErr(status int, body string) bool {
	if status != http.StatusBadRequest && status != http.StatusUnprocessableEntity {
		return false
	}
	low := strings.ToLower(body)
	return strings.Contains(low, "reasoning") ||
		strings.Contains(low, "unknown") ||
		strings.Contains(low, "unrecognized") ||
		strings.Contains(low, "unsupported") ||
		strings.Contains(low, "extra_forbidden")
}

type gatewayTier string

const (
	tierRelay    gatewayTier = "relay"
	tierProvider gatewayTier = "provider"
	tierMyLLM    gatewayTier = "myllm"
	tierOpenAI   gatewayTier = "openai"
)

type resolvedTarget struct {
	tier         gatewayTier
	endpoint     string
	fallbackURL  string
	apiKey       string
	upstreamMod  string
	displayMod   string
	isExternal   bool
	allowTinkMnd bool
}

func (s *Service) resolveResponsesTarget(ctx context.Context, requestedModel string) (resolvedTarget, error) {
	reqMod := strings.TrimSpace(requestedModel)

	if s.relayHub != nil && (s.relayHub.HasWorkerForModel(reqMod) || (reqMod == "" && s.relayHub.HasOnlineWorkers() && len(s.relayHub.ListModels()) > 0)) {
		disp := reqMod
		if disp == "" {
			if ms := s.relayHub.ListModels(); len(ms) > 0 {
				disp = ms[0].ID
			} else {
				disp = s.cfg.ModelName
			}
		}
		return resolvedTarget{
			tier:         tierRelay,
			upstreamMod:  reqMod,
			displayMod:   disp,
			isExternal:   false,
			allowTinkMnd: true,
		}, nil
	}

	if s.providerStore != nil {
		if prov, targetModel, ok := s.providerStore.FindForModel(reqMod); ok {
			validBase, err := providers.ValidateBaseURL(prov.BaseURL)
			if err != nil {
				return resolvedTarget{tier: tierProvider}, err
			}
			return resolvedTarget{
				tier:         tierProvider,
				endpoint:     openAIResponsesEndpointFor(validBase),
				fallbackURL:  openAIResponsesFallbackFor(validBase),
				apiKey:       prov.APIKey,
				upstreamMod:  targetModel,
				displayMod:   targetModel,
				isExternal:   true,
				allowTinkMnd: false,
			}, nil
		}
	}

	if s.cfg.BackendURL != "" && s.isMyLLMBackendLoaded(ctx) {
		disp := reqMod
		if disp == "" {
			disp = s.cfg.ModelName
		}
		return resolvedTarget{
			tier:         tierMyLLM,
			endpoint:     strings.TrimRight(s.cfg.BackendURL, "/") + "/v1/responses",
			upstreamMod:  reqMod,
			displayMod:   disp,
			isExternal:   false,
			allowTinkMnd: true,
		}, nil
	}

	if s.cfg.OpenAIBaseURL != "" {
		selModel := reqMod
		if selModel == "" {
			selModel = strings.TrimSpace(s.cfg.OpenAIModel)
		}
		return resolvedTarget{
			tier:         tierOpenAI,
			endpoint:     openAIResponsesEndpointFor(s.cfg.OpenAIBaseURL),
			fallbackURL:  openAIResponsesFallbackFor(s.cfg.OpenAIBaseURL),
			apiKey:       s.cfg.OpenAIAPIKey,
			upstreamMod:  selModel,
			displayMod:   selModel,
			isExternal:   true,
			allowTinkMnd: false,
		}, nil
	}

	return resolvedTarget{}, relay.ErrNoWorkerForModel
}

func buildHTTPResponsesPayload(
	req openResponsesReq,
	target resolvedTarget,
	sanitizedInput any,
	instructions string,
	roundTools []map[string]any,
	toolChoice any,
	effort string,
	enableThinking bool,
	earlyExit *float64,
	omitReasoning bool,
	stream bool,
) map[string]any {
	payload := map[string]any{
		"model":  target.upstreamMod,
		"input":  sanitizedInput,
		"stream": stream,
	}
	if instructions != "" {
		payload["instructions"] = instructions
	}
	if len(roundTools) > 0 {
		payload["tools"] = roundTools
		if toolChoice != nil {
			payload["tool_choice"] = toolChoice
		}
	}
	if effort != "" && !omitReasoning {
		payload["reasoning"] = map[string]any{"effort": effort}
	}
	if req.Temperature != nil {
		payload["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		payload["top_p"] = *req.TopP
	}
	if req.MaxOutputTokens != nil {
		payload["max_output_tokens"] = *req.MaxOutputTokens
	}
	if stops := normalizeStopSeqs(req.Stop); len(stops) > 0 {
		payload["stop"] = stops
	}
	if req.Seed != nil {
		payload["seed"] = *req.Seed
	}

	// Internal MyLLM parameters are NEVER sent to external providers.
	if !target.isExternal {
		payload["enable_thinking"] = enableThinking
		if earlyExit != nil {
			payload["early_exit_threshold"] = *earlyExit
		}
		if req.RepetitionPenalty != nil {
			payload["repetition_penalty"] = *req.RepetitionPenalty
		}
		if req.TopK != nil {
			payload["top_k"] = *req.TopK
		}
		if req.NoRepeatNgramSize != nil {
			payload["no_repeat_ngram_size"] = *req.NoRepeatNgramSize
		}
		if req.FrequencyPenalty != nil {
			payload["frequency_penalty"] = *req.FrequencyPenalty
		}
	}
	return payload
}

// HandleOpenResponses handles POST /v1/responses as the sole unified protocol across relay, provider, myllm, and openai tiers.
func (s *Service) HandleOpenResponses(w http.ResponseWriter, r *http.Request, rawBody []byte) {
	var req openResponsesReq
	if len(rawBody) == 0 || json.Unmarshal(rawBody, &req) != nil || !validateResponsesInput(req.Input) {
		writeOpenAIParamError(w, http.StatusBadRequest, "invalid request: input must be a non-empty string or array", "invalid_request_error", "input", "invalid_request")
		return
	}
	if req.MaxOutputTokens == nil && req.MaxTokens != nil && *req.MaxTokens > 0 {
		v := *req.MaxTokens
		req.MaxOutputTokens = &v
	}

	target, err := s.resolveResponsesTarget(r.Context(), req.Model)
	if err != nil {
		if target.tier == tierProvider {
			writeOpenAIError(w, http.StatusBadGateway, err.Error(), "server_error", "invalid_provider_url")
			return
		}
		writeOpenAIError(w, http.StatusServiceUnavailable, "no online worker or backend available", "service_unavailable", "no_worker_available")
		return
	}

	instructions := s.resolveSystemPrompt(req.Instructions)
	effort := resolveResponsesEffort(req)
	enableThinking := true
	if req.EnableThinking != nil {
		enableThinking = *req.EnableThinking
	}
	earlyExit := ResolveEarlyExitThreshold(effort, req.EarlyExitThreshold)

	upstreamTools, toolChoice, serverWebSearchActive := s.partitionResponsesTools(req.Tools, req.ToolChoice)
	workingInput := cloneJSONValue(req.Input)

	if !req.Stream {
		s.handleOpenResponsesSync(w, r, req, &target, workingInput, instructions, upstreamTools, toolChoice, serverWebSearchActive, effort, enableThinking, earlyExit)
		return
	}
	s.handleOpenResponsesStream(w, r, req, &target, workingInput, instructions, upstreamTools, toolChoice, serverWebSearchActive, effort, enableThinking, earlyExit)
}

type usageTotals struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
	TotalTokens  int `json:"total_tokens"`
}

func (u *usageTotals) addFromMap(raw any) {
	m, ok := raw.(map[string]any)
	if !ok || m == nil {
		return
	}
	inTok, _ := asInt(m["input_tokens"])
	outTok, _ := asInt(m["output_tokens"])
	totTok, hasTot := asInt(m["total_tokens"])
	if !hasTot {
		totTok = inTok + outTok
	}
	u.InputTokens += inTok
	u.OutputTokens += outTok
	u.TotalTokens += totTok
}

func extractMessageOutputText(items []any) string {
	var sb strings.Builder
	for _, raw := range items {
		m, ok := raw.(map[string]any)
		if !ok || m == nil {
			continue
		}
		if !strings.EqualFold(strings.TrimSpace(asString(m["type"])), "message") {
			continue
		}
		switch c := m["content"].(type) {
		case string:
			sb.WriteString(c)
		case []any:
			for _, partRaw := range c {
				part, ok := partRaw.(map[string]any)
				if !ok || part == nil {
					continue
				}
				pt := strings.ToLower(strings.TrimSpace(asString(part["type"])))
				if pt == "output_text" || pt == "text" {
					sb.WriteString(asString(part["text"]))
				}
			}
		}
	}
	return sb.String()
}

type executedWebSearch struct {
	callID     string
	fcItem     map[string]any
	wsItem     map[string]any
	resultJSON string
	argsSig    string
}

func executeServerWebSearch(ctx context.Context, opts sandbox.Options, fcItem map[string]any, fallbackArgs string) executedWebSearch {
	callID := strings.TrimSpace(asString(fcItem["call_id"]))
	if callID == "" {
		callID = strings.TrimSpace(asString(fcItem["id"]))
	}
	if callID == "" {
		callID = "call_" + randomGatewayHex(6)
	}
	argsStr := asString(fcItem["arguments"])
	if strings.TrimSpace(argsStr) == "" {
		argsStr = fallbackArgs
	}
	argsMap := map[string]any{}
	if strings.TrimSpace(argsStr) != "" {
		if json.Unmarshal([]byte(argsStr), &argsMap) != nil {
			argsMap = map[string]any{"query": strings.TrimSpace(argsStr)}
		}
	}
	query := strings.TrimSpace(asString(argsMap["query"]))

	execOut := sandbox.ExecuteTool(ctx, opts, "web_search", argsMap)
	resBytes, _ := json.Marshal(execOut.Result)
	status := "completed"
	if !execOut.OK {
		status = "failed"
	}
	wsID := "ws_" + randomGatewayHex(8)
	wsItem := map[string]any{
		"id":          wsID,
		"type":        "web_search_call",
		"status":      status,
		"action":      map[string]any{"type": "search", "query": query},
		"queries":     []string{query},
		"results":     execOut.Result["results"],
		"source":      execOut.Result["source"],
		"duration_ms": execOut.DurationMs,
		"ok":          execOut.OK,
	}
	if !execOut.OK {
		if errVal, exists := execOut.Result["error"]; exists {
			wsItem["error"] = errVal
		}
	}

	fcClone := cloneMap(fcItem)
	if fcClone == nil {
		fcClone = map[string]any{}
	}
	fcClone["type"] = "function_call"
	fcClone["call_id"] = callID
	fcClone["name"] = "web_search"
	if asString(fcClone["arguments"]) == "" {
		fcClone["arguments"] = argsStr
	}

	return executedWebSearch{
		callID:     callID,
		fcItem:     fcClone,
		wsItem:     wsItem,
		resultJSON: string(resBytes),
		argsSig:    "web_search:" + strings.TrimSpace(argsStr),
	}
}

func (s *Service) doHTTPResponsesRequest(
	ctx context.Context,
	r *http.Request,
	target *resolvedTarget,
	req openResponsesReq,
	sanitizedInput any,
	instructions string,
	roundTools []map[string]any,
	toolChoice any,
	effort string,
	enableThinking bool,
	earlyExit *float64,
	omitReasoning *bool,
	stream bool,
) (*http.Response, int, []byte, error) {
	doPost := func(endpoint string, omitReas bool) (*http.Response, error) {
		payload := buildHTTPResponsesPayload(req, *target, sanitizedInput, instructions, roundTools, toolChoice, effort, enableThinking, earlyExit, omitReas, stream)
		bodyBytes, err := json.Marshal(payload)
		if err != nil {
			return nil, err
		}
		upReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
		if err != nil {
			return nil, err
		}
		upReq.Header.Set("Content-Type", "application/json")
		if stream {
			upReq.Header.Set("Accept", "text/event-stream")
		} else {
			upReq.Header.Set("Accept", "application/json")
		}
		if strings.TrimSpace(target.apiKey) != "" {
			upReq.Header.Set("Authorization", "Bearer "+strings.TrimSpace(target.apiKey))
		} else if !target.isExternal {
			if auth := r.Header.Get("Authorization"); auth != "" {
				upReq.Header.Set("Authorization", auth)
			}
		}
		return s.providerClient.Do(upReq)
	}

	upResp, err := doPost(target.endpoint, *omitReasoning)
	if err != nil {
		return nil, http.StatusBadGateway, nil, err
	}

	if upResp.StatusCode == http.StatusNotFound && target.fallbackURL != "" {
		_, _ = io.Copy(io.Discard, io.LimitReader(upResp.Body, 4096))
		upResp.Body.Close()
		target.endpoint = target.fallbackURL
		target.fallbackURL = ""
		upResp, err = doPost(target.endpoint, *omitReasoning)
		if err != nil {
			return nil, http.StatusBadGateway, nil, err
		}
	}

	if upResp.StatusCode != http.StatusOK {
		errBody, _ := io.ReadAll(io.LimitReader(upResp.Body, 64*1024))
		status := upResp.StatusCode
		upResp.Body.Close()

		if target.isExternal && effort != "" && !*omitReasoning && isUnsupportedReasoningErr(status, string(errBody)) {
			*omitReasoning = true
			upResp, err = doPost(target.endpoint, true)
			if err != nil {
				return nil, http.StatusBadGateway, nil, err
			}
			if upResp.StatusCode == http.StatusOK {
				return upResp, http.StatusOK, nil, nil
			}
			errBody, _ = io.ReadAll(io.LimitReader(upResp.Body, 64*1024))
			status = upResp.StatusCode
			upResp.Body.Close()
		}
		return nil, status, errBody, nil
	}

	return upResp, http.StatusOK, nil, nil
}

func extractUpstreamErrorMsg(status int, errBody []byte) (string, string) {
	var parsed struct {
		Error struct {
			Message string `json:"message"`
			Code    string `json:"code"`
		} `json:"error"`
		Detail string `json:"detail"`
	}
	if json.Unmarshal(errBody, &parsed) == nil {
		if strings.TrimSpace(parsed.Error.Message) != "" {
			return strings.TrimSpace(parsed.Error.Message), strings.TrimSpace(parsed.Error.Code)
		}
		if strings.TrimSpace(parsed.Detail) != "" {
			return strings.TrimSpace(parsed.Detail), "upstream_error"
		}
	}
	msg := strings.TrimSpace(string(errBody))
	if len(msg) > 300 {
		msg = msg[:300]
	}
	if msg == "" {
		msg = fmt.Sprintf("upstream returned HTTP %d", status)
	}
	return msg, "upstream_error"
}

func (s *Service) handleOpenResponsesSync(
	w http.ResponseWriter,
	r *http.Request,
	req openResponsesReq,
	target *resolvedTarget,
	workingInput any,
	instructions string,
	upstreamTools []map[string]any,
	toolChoice any,
	serverWebSearchActive bool,
	effort string,
	enableThinking bool,
	earlyExit *float64,
) {
	maxRounds := s.ResolveMaxToolRounds()
	omitReasoning := false
	forceFinalAnswer := false
	prevToolSig := ""

	var accumulatedOutput []any
	var accUsage usageTotals
	var lastTinkMind any

	for roundIdx := 0; roundIdx <= maxRounds; roundIdx++ {
		var roundTools []map[string]any
		if len(upstreamTools) > 0 && roundIdx < maxRounds && !forceFinalAnswer {
			roundTools = upstreamTools
		}
		sanitizedInput := prepareUpstreamInput(workingInput)

		var respObj map[string]any
		if target.tier == tierRelay {
			var err error
			var errStatus int
			var errCode string
			respObj, errStatus, errCode, err = s.dispatchRelayResponsesSync(
				r.Context(), *target, req, sanitizedInput, instructions, roundTools, toolChoice, effort, enableThinking, earlyExit,
			)
			if err != nil {
				if errStatus < 400 || errStatus >= 600 {
					errStatus = http.StatusBadGateway
				}
				errType := "server_error"
				if errStatus == http.StatusBadRequest {
					errType = "invalid_request_error"
				} else if errStatus == http.StatusServiceUnavailable {
					errType = "service_unavailable"
				}
				writeOpenAIError(w, errStatus, err.Error(), errType, errCode)
				return
			}
		} else {
			upResp, status, errBody, err := s.doHTTPResponsesRequest(
				r.Context(), r, target, req, sanitizedInput, instructions, roundTools, toolChoice, effort, enableThinking, earlyExit, &omitReasoning, false,
			)
			if err != nil {
				writeOpenAIError(w, status, fmt.Sprintf("upstream unreachable: %v", err), "server_error", "upstream_error")
				return
			}
			if status != http.StatusOK {
				var parsed map[string]any
				if json.Unmarshal(errBody, &parsed) == nil && parsed["error"] != nil {
					w.Header().Set("Content-Type", "application/json; charset=utf-8")
					w.WriteHeader(status)
					_, _ = w.Write(errBody)
					return
				}
				msg, code := extractUpstreamErrorMsg(status, errBody)
				errType := "server_error"
				if status >= 400 && status < 500 {
					errType = "invalid_request_error"
				}
				writeOpenAIError(w, status, msg, errType, code)
				return
			}
			rawResp, rerr := io.ReadAll(io.LimitReader(upResp.Body, 16*1024*1024))
			upResp.Body.Close()
			if rerr != nil {
				writeOpenAIError(w, http.StatusBadGateway, rerr.Error(), "server_error", "upstream_error")
				return
			}
			if json.Unmarshal(rawResp, &respObj) != nil || respObj == nil {
				writeOpenAIError(w, http.StatusBadGateway, "invalid JSON response from upstream", "server_error", "upstream_error")
				return
			}
		}

		accUsage.addFromMap(respObj["usage"])
		if target.allowTinkMnd && respObj["tinkmind"] != nil {
			lastTinkMind = respObj["tinkmind"]
		}

		rawOutput, _ := respObj["output"].([]any)
		var reasoningItems []any
		var wsCalls []map[string]any
		var clientCalls []map[string]any

		for _, rawItem := range rawOutput {
			m, ok := rawItem.(map[string]any)
			if !ok || m == nil {
				continue
			}
			it := strings.ToLower(strings.TrimSpace(asString(m["type"])))
			switch it {
			case "reasoning":
				reasoningItems = append(reasoningItems, cloneMap(m))
			case "function_call":
				name := strings.ToLower(strings.TrimSpace(asString(m["name"])))
				if serverWebSearchActive && name == "web_search" {
					wsCalls = append(wsCalls, m)
				} else {
					clientCalls = append(clientCalls, m)
				}
			}
		}

		if !serverWebSearchActive || len(wsCalls) == 0 {
			finalOutput := make([]any, 0, len(accumulatedOutput)+len(rawOutput))
			finalOutput = append(finalOutput, accumulatedOutput...)
			finalOutput = append(finalOutput, rawOutput...)

			outText := extractMessageOutputText(rawOutput)
			if outText == "" {
				outText = asString(respObj["output_text"])
			}

			respObj["object"] = "response"
			if asString(respObj["id"]) == "" {
				respObj["id"] = "resp_" + randomGatewayHex(12)
			}
			if respObj["created_at"] == nil {
				respObj["created_at"] = time.Now().Unix()
			}
			respObj["status"] = "completed"
			if target.displayMod != "" {
				respObj["model"] = target.displayMod
			}
			respObj["output"] = finalOutput
			respObj["output_text"] = outText
			respObj["usage"] = map[string]any{
				"input_tokens":  accUsage.InputTokens,
				"output_tokens": accUsage.OutputTokens,
				"total_tokens":  accUsage.TotalTokens,
			}
			if target.allowTinkMnd && lastTinkMind != nil {
				respObj["tinkmind"] = lastTinkMind
			} else {
				delete(respObj, "tinkmind")
			}

			w.Header().Set("Content-Type", "application/json; charset=utf-8")
			w.WriteHeader(http.StatusOK)
			_ = json.NewEncoder(w).Encode(respObj)
			return
		}

		// Execute server web_search calls
		executedList := make([]executedWebSearch, 0, len(wsCalls))
		var sigParts []string
		for _, fc := range wsCalls {
			ex := executeServerWebSearch(r.Context(), s.sandboxOpts, fc, "")
			executedList = append(executedList, ex)
			sigParts = append(sigParts, ex.argsSig)
		}
		curSig := strings.Join(sigParts, "|")
		if curSig != "" && curSig == prevToolSig {
			forceFinalAnswer = true
		}
		prevToolSig = curSig

		// Append chronological items from this sub-turn, replacing web_search function_calls with web_search_call items
		exIdx := 0
		for _, rawItem := range rawOutput {
			m, ok := rawItem.(map[string]any)
			if !ok || m == nil {
				accumulatedOutput = append(accumulatedOutput, rawItem)
				continue
			}
			it := strings.ToLower(strings.TrimSpace(asString(m["type"])))
			name := strings.ToLower(strings.TrimSpace(asString(m["name"])))
			if it == "function_call" && name == "web_search" && exIdx < len(executedList) {
				accumulatedOutput = append(accumulatedOutput, executedList[exIdx].wsItem)
				exIdx++
			} else {
				accumulatedOutput = append(accumulatedOutput, cloneMap(m))
			}
		}

		if len(clientCalls) > 0 || roundIdx >= maxRounds {
			// Mixed batch or max rounds reached: yield control to client harness cleanly
			respObj["object"] = "response"
			if asString(respObj["id"]) == "" {
				respObj["id"] = "resp_" + randomGatewayHex(12)
			}
			if respObj["created_at"] == nil {
				respObj["created_at"] = time.Now().Unix()
			}
			respObj["status"] = "completed"
			if target.displayMod != "" {
				respObj["model"] = target.displayMod
			}
			respObj["output"] = accumulatedOutput
			respObj["output_text"] = extractMessageOutputText(rawOutput)
			respObj["usage"] = map[string]any{
				"input_tokens":  accUsage.InputTokens,
				"output_tokens": accUsage.OutputTokens,
				"total_tokens":  accUsage.TotalTokens,
			}
			if target.allowTinkMnd && lastTinkMind != nil {
				respObj["tinkmind"] = lastTinkMind
			} else {
				delete(respObj, "tinkmind")
			}

			w.Header().Set("Content-Type", "application/json; charset=utf-8")
			w.WriteHeader(http.StatusOK)
			_ = json.NewEncoder(w).Encode(respObj)
			return
		}

		// Continue server web_search loop: preserve exact reasoning items + function_call + function_call_output
		nextInput := ensureInputArray(workingInput)
		nextInput = append(nextInput, reasoningItems...)
		for _, ex := range executedList {
			nextInput = append(nextInput, ex.fcItem, map[string]any{
				"type":    "function_call_output",
				"call_id": ex.callID,
				"output":  ex.resultJSON,
			})
		}
		workingInput = nextInput
	}

	writeOpenAIError(w, http.StatusBadGateway, "exceeded maximum tool rounds", "server_error", "max_tool_rounds")
}

func (s *Service) dispatchRelayResponsesSync(
	ctx context.Context,
	target resolvedTarget,
	req openResponsesReq,
	sanitizedInput any,
	instructions string,
	roundTools []map[string]any,
	toolChoice any,
	effort string,
	enableThinking bool,
	earlyExit *float64,
) (map[string]any, int, string, error) {
	var reasoningObj map[string]any
	if effort != "" {
		reasoningObj = map[string]any{"effort": effort}
	}
	dispatchReq := relay.ResponsesDispatchRequest{
		Model:              target.upstreamMod,
		Input:              sanitizedInput,
		Instructions:       instructions,
		Tools:              roundTools,
		ToolChoice:         toolChoice,
		Reasoning:          reasoningObj,
		ReasoningEffort:    effort,
		EnableThinking:     &enableThinking,
		EarlyExitThreshold: earlyExit,
		MaxOutputTokens:    req.MaxOutputTokens,
		Temperature:        req.Temperature,
		TopP:               req.TopP,
		Stop:               normalizeStopSeqs(req.Stop),
		Seed:               req.Seed,
		RepetitionPenalty:  req.RepetitionPenalty,
		TopK:               req.TopK,
		NoRepeatNgramSize:  req.NoRepeatNgramSize,
		FrequencyPenalty:   req.FrequencyPenalty,
		Stream:             false,
	}

	eventCh, cancelFn, err := s.relayHub.DispatchResponses(ctx, dispatchReq)
	if err != nil {
		return nil, http.StatusServiceUnavailable, "no_worker_available", err
	}
	defer cancelFn()

	for {
		select {
		case <-ctx.Done():
			return nil, http.StatusRequestTimeout, "cancelled", ctx.Err()
		case ev, ok := <-eventCh:
			if !ok {
				return nil, http.StatusBadGateway, "worker_disconnected", fmt.Errorf("relay stream ended unexpectedly")
			}
			switch ev.Type {
			case "responses_err":
				st := ev.Status
				if st < 400 || st >= 600 {
					st = http.StatusBadGateway
				}
				return nil, st, ev.Code, fmt.Errorf("%s", ev.Error)
			case "responses_done":
				if ev.Response == nil {
					return nil, http.StatusBadGateway, "invalid_response", fmt.Errorf("empty relay response")
				}
				return cloneMap(ev.Response), http.StatusOK, "", nil
			}
		}
	}
}

type sseFrame struct {
	event  string
	data   string
	isDone bool
}

func readNextSSEFrame(reader *bufio.Reader) (sseFrame, error) {
	var evName string
	var dataLines []string
	sawField := false

	for {
		line, err := reader.ReadString('\n')
		trimmed := strings.TrimRight(line, "\r\n")

		if trimmed == "" {
			if sawField {
				dataStr := strings.Join(dataLines, "\n")
				return sseFrame{
					event:  evName,
					data:   dataStr,
					isDone: strings.TrimSpace(dataStr) == "[DONE]",
				}, nil
			}
			if err != nil {
				return sseFrame{}, err
			}
			continue
		}

		if strings.HasPrefix(trimmed, ":") {
			if err != nil {
				if sawField {
					dataStr := strings.Join(dataLines, "\n")
					return sseFrame{
						event:  evName,
						data:   dataStr,
						isDone: strings.TrimSpace(dataStr) == "[DONE]",
					}, nil
				}
				return sseFrame{}, err
			}
			continue
		}

		sawField = true
		if strings.HasPrefix(trimmed, "event:") {
			evName = strings.TrimSpace(strings.TrimPrefix(trimmed, "event:"))
		} else if strings.HasPrefix(trimmed, "data:") {
			val := strings.TrimPrefix(trimmed, "data:")
			if strings.HasPrefix(val, " ") {
				val = val[1:]
			}
			dataLines = append(dataLines, val)
		}

		if err != nil {
			dataStr := strings.Join(dataLines, "\n")
			return sseFrame{
				event:  evName,
				data:   dataStr,
				isDone: strings.TrimSpace(dataStr) == "[DONE]",
			}, nil
		}
	}
}

type responsesStreamAggregator struct {
	w                     http.ResponseWriter
	flusher               http.Flusher
	respID                string
	createdAt             int64
	displayModel          string
	allowTinkMind         bool
	serverWebSearchActive bool

	headersSent       bool
	nextOutIdx        int
	accumulatedOutput []any
	accUsage          usageTotals
	lastTinkMind      any

	// Per sub-turn state
	upIdxToGW             map[int]int
	upIDToGW              map[string]int
	suppressedWSIDs       map[string]bool
	suppressedWSIdxs      map[int]bool
	pendingWSArgs         map[string]*strings.Builder
	pendingWSDoneArgs     map[string]string
	seenDoneKeys          map[string]bool
	subTurnReasoningItems []any
	subTurnExecutedWS     []executedWebSearch
	subTurnClientCalls    []map[string]any
	subTurnFinalMsgItems  []any
	subTurnMsgText        strings.Builder
	subTurnCompletedSeen  bool
	subTurnErr            string
	subTurnErrCode        string
}

func newResponsesStreamAggregator(w http.ResponseWriter, displayModel string, allowTinkMind, serverWebSearchActive bool) *responsesStreamAggregator {
	flusher, _ := w.(http.Flusher)
	agg := &responsesStreamAggregator{
		w:                     w,
		flusher:               flusher,
		respID:                "resp_" + randomGatewayHex(12),
		createdAt:             time.Now().Unix(),
		displayModel:          displayModel,
		allowTinkMind:         allowTinkMind,
		serverWebSearchActive: serverWebSearchActive,
	}
	agg.resetSubTurn()
	return agg
}

func (a *responsesStreamAggregator) resetSubTurn() {
	a.upIdxToGW = make(map[int]int)
	a.upIDToGW = make(map[string]int)
	a.suppressedWSIDs = make(map[string]bool)
	a.suppressedWSIdxs = make(map[int]bool)
	a.pendingWSArgs = make(map[string]*strings.Builder)
	a.pendingWSDoneArgs = make(map[string]string)
	a.seenDoneKeys = make(map[string]bool)
	a.subTurnReasoningItems = nil
	a.subTurnExecutedWS = nil
	a.subTurnClientCalls = nil
	a.subTurnFinalMsgItems = nil
	a.subTurnMsgText.Reset()
	a.subTurnCompletedSeen = false
	a.subTurnErr = ""
	a.subTurnErrCode = ""
}

func (a *responsesStreamAggregator) ensureStarted() {
	if a.headersSent {
		return
	}
	setSSEHeaders(a.w)
	a.headersSent = true
	baseResp := map[string]any{
		"id":         a.respID,
		"object":     "response",
		"created_at": a.createdAt,
		"status":     "in_progress",
		"model":      a.displayModel,
		"output":     []any{},
	}
	_ = emitOpenResponsesSSE(a.w, a.flusher, "response.created", map[string]any{
		"type":     "response.created",
		"response": baseResp,
	})
	_ = emitOpenResponsesSSE(a.w, a.flusher, "response.in_progress", map[string]any{
		"type":     "response.in_progress",
		"response": baseResp,
	})
}

func (a *responsesStreamAggregator) emitFailed(msg, code string) {
	a.ensureStarted()
	if code == "" {
		code = "upstream_error"
	}
	if msg == "" {
		msg = "stream failed"
	}
	_ = emitOpenResponsesSSE(a.w, a.flusher, "response.failed", map[string]any{
		"type": "response.failed",
		"response": map[string]any{
			"id":     a.respID,
			"object": "response",
			"status": "failed",
			"error": map[string]any{
				"message": msg,
				"code":    code,
			},
		},
	})
}

func (a *responsesStreamAggregator) emitCompleted() {
	a.ensureStarted()
	outText := extractMessageOutputText(a.subTurnFinalMsgItems)
	if outText == "" && len(a.subTurnClientCalls) == 0 {
		outText = a.subTurnMsgText.String()
	}
	output := a.accumulatedOutput
	if output == nil {
		output = []any{}
	}
	resp := map[string]any{
		"id":          a.respID,
		"object":      "response",
		"created_at":  a.createdAt,
		"status":      "completed",
		"model":       a.displayModel,
		"output":      output,
		"output_text": outText,
		"usage": map[string]any{
			"input_tokens":  a.accUsage.InputTokens,
			"output_tokens": a.accUsage.OutputTokens,
			"total_tokens":  a.accUsage.TotalTokens,
		},
	}
	if a.allowTinkMind && a.lastTinkMind != nil {
		resp["tinkmind"] = a.lastTinkMind
	}
	_ = emitOpenResponsesSSE(a.w, a.flusher, "response.completed", map[string]any{
		"type":     "response.completed",
		"response": resp,
	})
}

func (a *responsesStreamAggregator) resolveGWIndex(payload map[string]any) int {
	itemID := strings.TrimSpace(asString(payload["item_id"]))
	if itemID != "" {
		if idx, ok := a.upIDToGW[itemID]; ok {
			return idx
		}
	}
	if upIdx, hasUp := asInt(payload["output_index"]); hasUp {
		if idx, ok := a.upIdxToGW[upIdx]; ok {
			if itemID != "" {
				a.upIDToGW[itemID] = idx
			}
			return idx
		}
		gwIdx := a.nextOutIdx
		a.nextOutIdx++
		a.upIdxToGW[upIdx] = gwIdx
		if itemID != "" {
			a.upIDToGW[itemID] = gwIdx
		}
		return gwIdx
	}
	gwIdx := a.nextOutIdx
	a.nextOutIdx++
	if itemID != "" {
		a.upIDToGW[itemID] = gwIdx
	}
	return gwIdx
}

func (a *responsesStreamAggregator) isSuppressed(payload map[string]any) bool {
	itemID := strings.TrimSpace(asString(payload["item_id"]))
	if itemID != "" && a.suppressedWSIDs[itemID] {
		return true
	}
	if upIdx, hasUp := asInt(payload["output_index"]); hasUp && a.suppressedWSIdxs[upIdx] {
		return true
	}
	return false
}

func (a *responsesStreamAggregator) runWebSearchAndEmit(ctx context.Context, opts sandbox.Options, fcItem map[string]any, fallbackArgs string) {
	wsOutIdx := a.nextOutIdx
	a.nextOutIdx++

	argsStr := asString(fcItem["arguments"])
	if strings.TrimSpace(argsStr) == "" {
		argsStr = fallbackArgs
	}
	var parsedArgs map[string]any
	_ = json.Unmarshal([]byte(argsStr), &parsedArgs)
	query := strings.TrimSpace(asString(parsedArgs["query"]))

	wsID := "ws_" + randomGatewayHex(8)
	_ = emitOpenResponsesSSE(a.w, a.flusher, "response.output_item.added", map[string]any{
		"type":         "response.output_item.added",
		"output_index": wsOutIdx,
		"item": map[string]any{
			"id":      wsID,
			"type":    "web_search_call",
			"status":  "in_progress",
			"action":  map[string]any{"type": "search", "query": query},
			"queries": []string{query},
		},
	})
	_ = emitOpenResponsesSSE(a.w, a.flusher, "response.web_search_call.in_progress", map[string]any{
		"type":         "response.web_search_call.in_progress",
		"item_id":      wsID,
		"output_index": wsOutIdx,
	})
	_ = emitOpenResponsesSSE(a.w, a.flusher, "response.web_search_call.searching", map[string]any{
		"type":         "response.web_search_call.searching",
		"item_id":      wsID,
		"output_index": wsOutIdx,
	})

	ex := executeServerWebSearch(ctx, opts, fcItem, fallbackArgs)
	ex.wsItem["id"] = wsID

	_ = emitOpenResponsesSSE(a.w, a.flusher, "response.web_search_call.completed", map[string]any{
		"type":         "response.web_search_call.completed",
		"item_id":      wsID,
		"output_index": wsOutIdx,
	})
	_ = emitOpenResponsesSSE(a.w, a.flusher, "response.output_item.done", map[string]any{
		"type":         "response.output_item.done",
		"output_index": wsOutIdx,
		"item":         ex.wsItem,
	})

	a.accumulatedOutput = append(a.accumulatedOutput, ex.wsItem)
	a.subTurnExecutedWS = append(a.subTurnExecutedWS, ex)
}

func (a *responsesStreamAggregator) handleEvent(ctx context.Context, opts sandbox.Options, evName string, payload map[string]any) {
	if payload == nil {
		return
	}
	a.ensureStarted()

	evType := strings.TrimSpace(evName)
	if evType == "" {
		evType = strings.TrimSpace(asString(payload["type"]))
	}
	if evType == "" {
		return
	}

	outPayload := cloneMap(payload)
	outPayload["type"] = evType

	switch evType {
	case "response.created", "response.in_progress":
		return

	case "response.completed":
		if a.subTurnCompletedSeen {
			return
		}
		a.subTurnCompletedSeen = true
		respMap, _ := outPayload["response"].(map[string]any)
		if respMap == nil {
			return
		}
		a.accUsage.addFromMap(respMap["usage"])
		if a.allowTinkMind && respMap["tinkmind"] != nil {
			a.lastTinkMind = respMap["tinkmind"]
		}
		if outSlice, ok := respMap["output"].([]any); ok {
			// Reconcile reasoning items with response.completed.response.output for verbatim encrypted_content/content
			var completedReasonings []any
			for _, rawItem := range outSlice {
				m, ok := rawItem.(map[string]any)
				if !ok || m == nil {
					continue
				}
				it := strings.ToLower(strings.TrimSpace(asString(m["type"])))
				if it == "reasoning" {
					cloned := cloneMap(m)
					completedReasonings = append(completedReasonings, cloned)
					id := strings.TrimSpace(asString(m["id"]))
					if len(a.seenDoneKeys) == 0 || (id != "" && !a.seenDoneKeys[id]) {
						a.accumulatedOutput = append(a.accumulatedOutput, cloned)
						if id != "" {
							a.seenDoneKeys[id] = true
						}
					}
				} else if it == "function_call" && a.serverWebSearchActive && strings.EqualFold(strings.TrimSpace(asString(m["name"])), "web_search") {
					id := strings.TrimSpace(asString(m["id"]))
					cid := strings.TrimSpace(asString(m["call_id"]))
					alreadyRan := false
					for _, ex := range a.subTurnExecutedWS {
						if (cid != "" && ex.callID == cid) || (id != "" && asString(ex.fcItem["id"]) == id) {
							alreadyRan = true
							break
						}
					}
					if !alreadyRan {
						a.runWebSearchAndEmit(ctx, opts, m, "")
					}
				} else {
					id := strings.TrimSpace(asString(m["id"]))
					if id != "" && !a.seenDoneKeys[id] && len(a.seenDoneKeys) == 0 {
						cloned := cloneMap(m)
						a.accumulatedOutput = append(a.accumulatedOutput, cloned)
						if it == "function_call" {
							a.subTurnClientCalls = append(a.subTurnClientCalls, cloned)
						} else if it == "message" {
							a.subTurnFinalMsgItems = append(a.subTurnFinalMsgItems, cloned)
						}
					}
				}
			}
			if len(completedReasonings) > 0 {
				a.subTurnReasoningItems = completedReasonings
			}
		}
		return

	case "response.failed":
		respMap, _ := outPayload["response"].(map[string]any)
		if respMap != nil {
			if errMap, ok := respMap["error"].(map[string]any); ok && errMap != nil {
				a.subTurnErr = asString(errMap["message"])
				a.subTurnErrCode = asString(errMap["code"])
			}
		}
		if a.subTurnErr == "" {
			a.subTurnErr = "upstream response failed"
		}
		return

	case "error":
		if errMap, ok := outPayload["error"].(map[string]any); ok && errMap != nil {
			a.subTurnErr = asString(errMap["message"])
			a.subTurnErrCode = asString(errMap["code"])
		} else {
			a.subTurnErr = asString(outPayload["message"])
			a.subTurnErrCode = asString(outPayload["code"])
		}
		if a.subTurnErr == "" {
			a.subTurnErr = "upstream stream error"
		}
		return

	case "response.output_item.added":
		item, _ := outPayload["item"].(map[string]any)
		if item == nil {
			return
		}
		itemType := strings.ToLower(strings.TrimSpace(asString(item["type"])))
		itemID := strings.TrimSpace(asString(item["id"]))
		upIdx, hasUpIdx := asInt(outPayload["output_index"])
		if a.serverWebSearchActive && itemType == "function_call" && strings.EqualFold(strings.TrimSpace(asString(item["name"])), "web_search") {
			if itemID != "" {
				a.suppressedWSIDs[itemID] = true
			}
			if hasUpIdx {
				a.suppressedWSIdxs[upIdx] = true
			}
			return
		}
		gwIdx := a.nextOutIdx
		a.nextOutIdx++
		if hasUpIdx {
			a.upIdxToGW[upIdx] = gwIdx
		}
		if itemID != "" {
			a.upIDToGW[itemID] = gwIdx
		}
		outPayload["output_index"] = gwIdx
		_ = emitOpenResponsesSSE(a.w, a.flusher, evType, outPayload)
		return

	case "response.output_item.done":
		item, _ := outPayload["item"].(map[string]any)
		if item == nil {
			return
		}
		itemType := strings.ToLower(strings.TrimSpace(asString(item["type"])))
		itemID := strings.TrimSpace(asString(item["id"]))
		upIdx, hasUpIdx := asInt(outPayload["output_index"])
		if (itemID != "" && a.suppressedWSIDs[itemID]) || (hasUpIdx && a.suppressedWSIdxs[upIdx]) ||
			(a.serverWebSearchActive && itemType == "function_call" && strings.EqualFold(strings.TrimSpace(asString(item["name"])), "web_search")) {
			fallbackArgs := a.pendingWSDoneArgs[itemID]
			if fallbackArgs == "" {
				if sb := a.pendingWSArgs[itemID]; sb != nil {
					fallbackArgs = sb.String()
				}
			}
			a.runWebSearchAndEmit(ctx, opts, item, fallbackArgs)
			return
		}

		var gwIdx int
		if itemID != "" {
			if idx, ok := a.upIDToGW[itemID]; ok {
				gwIdx = idx
			} else if hasUpIdx {
				if idx, ok := a.upIdxToGW[upIdx]; ok {
					gwIdx = idx
				} else {
					gwIdx = a.resolveGWIndex(outPayload)
				}
			} else {
				gwIdx = a.resolveGWIndex(outPayload)
			}
		} else {
			gwIdx = a.resolveGWIndex(outPayload)
		}
		outPayload["output_index"] = gwIdx
		_ = emitOpenResponsesSSE(a.w, a.flusher, evType, outPayload)

		doneKey := itemID
		if doneKey == "" {
			doneKey = fmt.Sprintf("gw_%d", gwIdx)
		}
		if !a.seenDoneKeys[doneKey] {
			a.seenDoneKeys[doneKey] = true
			cloned := cloneMap(item)
			a.accumulatedOutput = append(a.accumulatedOutput, cloned)
			switch itemType {
			case "reasoning":
				a.subTurnReasoningItems = append(a.subTurnReasoningItems, cloned)
			case "function_call":
				a.subTurnClientCalls = append(a.subTurnClientCalls, cloned)
			case "message":
				a.subTurnFinalMsgItems = append(a.subTurnFinalMsgItems, cloned)
			}
		}
		return

	case "response.function_call_arguments.delta":
		if a.isSuppressed(outPayload) {
			itemID := strings.TrimSpace(asString(outPayload["item_id"]))
			if itemID != "" {
				sb := a.pendingWSArgs[itemID]
				if sb == nil {
					sb = &strings.Builder{}
					a.pendingWSArgs[itemID] = sb
				}
				sb.WriteString(asString(outPayload["delta"]))
			}
			return
		}
		outPayload["output_index"] = a.resolveGWIndex(outPayload)
		_ = emitOpenResponsesSSE(a.w, a.flusher, evType, outPayload)
		return

	case "response.function_call_arguments.done":
		if a.isSuppressed(outPayload) {
			itemID := strings.TrimSpace(asString(outPayload["item_id"]))
			if itemID != "" {
				if args := asString(outPayload["arguments"]); args != "" {
					a.pendingWSDoneArgs[itemID] = args
				}
			}
			return
		}
		outPayload["output_index"] = a.resolveGWIndex(outPayload)
		_ = emitOpenResponsesSSE(a.w, a.flusher, evType, outPayload)
		return

	case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
		if a.isSuppressed(outPayload) {
			return
		}
		outPayload["type"] = "response.reasoning_text.delta"
		outPayload["output_index"] = a.resolveGWIndex(outPayload)
		_ = emitOpenResponsesSSE(a.w, a.flusher, "response.reasoning_text.delta", outPayload)
		return

	case "response.reasoning_summary_text.done", "response.reasoning_text.done":
		if a.isSuppressed(outPayload) {
			return
		}
		outPayload["type"] = "response.reasoning_text.done"
		outPayload["output_index"] = a.resolveGWIndex(outPayload)
		_ = emitOpenResponsesSSE(a.w, a.flusher, "response.reasoning_text.done", outPayload)
		return

	case "response.output_text.delta":
		if a.isSuppressed(outPayload) {
			return
		}
		a.subTurnMsgText.WriteString(asString(outPayload["delta"]))
		outPayload["output_index"] = a.resolveGWIndex(outPayload)
		_ = emitOpenResponsesSSE(a.w, a.flusher, evType, outPayload)
		return

	default:
		if a.isSuppressed(outPayload) {
			return
		}
		if _, hasOutIdx := outPayload["output_index"]; hasOutIdx || asString(outPayload["item_id"]) != "" {
			outPayload["output_index"] = a.resolveGWIndex(outPayload)
		}
		_ = emitOpenResponsesSSE(a.w, a.flusher, evType, outPayload)
		return
	}
}

func (s *Service) handleOpenResponsesStream(
	w http.ResponseWriter,
	r *http.Request,
	req openResponsesReq,
	target *resolvedTarget,
	workingInput any,
	instructions string,
	upstreamTools []map[string]any,
	toolChoice any,
	serverWebSearchActive bool,
	effort string,
	enableThinking bool,
	earlyExit *float64,
) {
	maxRounds := s.ResolveMaxToolRounds()
	omitReasoning := false
	forceFinalAnswer := false
	prevToolSig := ""

	agg := newResponsesStreamAggregator(w, target.displayMod, target.allowTinkMnd, serverWebSearchActive)

	for roundIdx := 0; roundIdx <= maxRounds; roundIdx++ {
		agg.resetSubTurn()
		var roundTools []map[string]any
		if len(upstreamTools) > 0 && roundIdx < maxRounds && !forceFinalAnswer {
			roundTools = upstreamTools
		}
		sanitizedInput := prepareUpstreamInput(workingInput)

		if target.tier == tierRelay {
			errMsg, errCode, preStreamStatus, preStreamErr := s.runRelayStreamSubTurn(
				r.Context(), *target, req, sanitizedInput, instructions, roundTools, toolChoice, effort, enableThinking, earlyExit, agg,
			)
			if preStreamErr != nil {
				if !agg.headersSent {
					writeOpenAIError(w, preStreamStatus, preStreamErr.Error(), "service_unavailable", errCode)
					return
				}
				agg.emitFailed(preStreamErr.Error(), errCode)
				return
			}
			if errMsg != "" {
				agg.emitFailed(errMsg, errCode)
				return
			}
		} else {
			upResp, status, errBody, err := s.doHTTPResponsesRequest(
				r.Context(), r, target, req, sanitizedInput, instructions, roundTools, toolChoice, effort, enableThinking, earlyExit, &omitReasoning, true,
			)
			if err != nil {
				if !agg.headersSent {
					writeOpenAIError(w, status, fmt.Sprintf("upstream unreachable: %v", err), "server_error", "upstream_error")
					return
				}
				agg.emitFailed(fmt.Sprintf("upstream unreachable: %v", err), "upstream_error")
				return
			}
			if status != http.StatusOK {
				msg, code := extractUpstreamErrorMsg(status, errBody)
				if !agg.headersSent {
					var parsed map[string]any
					if json.Unmarshal(errBody, &parsed) == nil && parsed["error"] != nil {
						w.Header().Set("Content-Type", "application/json; charset=utf-8")
						w.WriteHeader(status)
						_, _ = w.Write(errBody)
						return
					}
					errType := "server_error"
					if status >= 400 && status < 500 {
						errType = "invalid_request_error"
					}
					writeOpenAIError(w, status, msg, errType, code)
					return
				}
				agg.emitFailed(msg, code)
				return
			}

			agg.ensureStarted()
			reader := bufio.NewReaderSize(upResp.Body, 4096)
			for {
				frame, rerr := readNextSSEFrame(reader)
				if frame.data != "" && !frame.isDone {
					var payload map[string]any
					if json.Unmarshal([]byte(frame.data), &payload) == nil && payload != nil {
						agg.handleEvent(r.Context(), s.sandboxOpts, frame.event, payload)
					}
				}
				if agg.subTurnErr != "" {
					break
				}
				if frame.isDone || rerr != nil {
					if rerr != nil && rerr != io.EOF && r.Context().Err() == nil && !agg.subTurnCompletedSeen {
						agg.subTurnErr = fmt.Sprintf("upstream stream interrupted: %v", rerr)
						agg.subTurnErrCode = "upstream_interrupted"
					}
					break
				}
			}
			upResp.Body.Close()
		}

		if r.Context().Err() != nil {
			return
		}
		if agg.subTurnErr != "" {
			agg.emitFailed(agg.subTurnErr, agg.subTurnErrCode)
			return
		}

		if !serverWebSearchActive || len(agg.subTurnExecutedWS) == 0 || len(agg.subTurnClientCalls) > 0 || roundIdx >= maxRounds {
			agg.emitCompleted()
			return
		}

		var sigParts []string
		for _, ex := range agg.subTurnExecutedWS {
			sigParts = append(sigParts, ex.argsSig)
		}
		curSig := strings.Join(sigParts, "|")
		if curSig != "" && curSig == prevToolSig {
			forceFinalAnswer = true
		}
		prevToolSig = curSig

		nextInput := ensureInputArray(workingInput)
		nextInput = append(nextInput, agg.subTurnReasoningItems...)
		for _, ex := range agg.subTurnExecutedWS {
			nextInput = append(nextInput, ex.fcItem, map[string]any{
				"type":    "function_call_output",
				"call_id": ex.callID,
				"output":  ex.resultJSON,
			})
		}
		workingInput = nextInput
	}

	agg.emitFailed("exceeded maximum tool rounds", "max_tool_rounds")
}

func (s *Service) runRelayStreamSubTurn(
	ctx context.Context,
	target resolvedTarget,
	req openResponsesReq,
	sanitizedInput any,
	instructions string,
	roundTools []map[string]any,
	toolChoice any,
	effort string,
	enableThinking bool,
	earlyExit *float64,
	agg *responsesStreamAggregator,
) (errMsg string, errCode string, preStreamStatus int, preStreamErr error) {
	var reasoningObj map[string]any
	if effort != "" {
		reasoningObj = map[string]any{"effort": effort}
	}
	dispatchReq := relay.ResponsesDispatchRequest{
		Model:              target.upstreamMod,
		Input:              sanitizedInput,
		Instructions:       instructions,
		Tools:              roundTools,
		ToolChoice:         toolChoice,
		Reasoning:          reasoningObj,
		ReasoningEffort:    effort,
		EnableThinking:     &enableThinking,
		EarlyExitThreshold: earlyExit,
		MaxOutputTokens:    req.MaxOutputTokens,
		Temperature:        req.Temperature,
		TopP:               req.TopP,
		Stop:               normalizeStopSeqs(req.Stop),
		Seed:               req.Seed,
		RepetitionPenalty:  req.RepetitionPenalty,
		TopK:               req.TopK,
		NoRepeatNgramSize:  req.NoRepeatNgramSize,
		FrequencyPenalty:   req.FrequencyPenalty,
		Stream:             true,
	}

	eventCh, cancelFn, err := s.relayHub.DispatchResponses(ctx, dispatchReq)
	if err != nil {
		return "", "no_worker_available", http.StatusServiceUnavailable, err
	}
	defer cancelFn()

	agg.ensureStarted()

	for {
		select {
		case <-ctx.Done():
			return "", "", 0, nil
		case ev, ok := <-eventCh:
			if !ok {
				if agg.subTurnCompletedSeen {
					return "", "", 0, nil
				}
				return "relay stream ended unexpectedly", "worker_disconnected", 0, nil
			}
			switch ev.Type {
			case "responses_event":
				if ev.Data != nil {
					agg.handleEvent(ctx, s.sandboxOpts, ev.Event, ev.Data)
					if agg.subTurnErr != "" {
						return agg.subTurnErr, agg.subTurnErrCode, 0, nil
					}
				}
			case "responses_err":
				code := ev.Code
				if code == "" {
					code = "worker_error"
				}
				return ev.Error, code, 0, nil
			case "responses_done":
				if ev.Response != nil && !agg.subTurnCompletedSeen {
					agg.handleEvent(ctx, s.sandboxOpts, "response.completed", map[string]any{
						"type":     "response.completed",
						"response": ev.Response,
					})
				}
				return "", "", 0, nil
			}
		}
	}
}
