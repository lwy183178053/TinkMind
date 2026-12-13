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
	"strings"
	"time"

	"tinkmind_web/internal/config"
	"tinkmind_web/internal/providers"
	"tinkmind_web/internal/relay"
	"tinkmind_web/internal/sandbox"
)

const MaxToolRounds = 20

type UsableModel struct {
	Spec    config.ModelSpec
	Workers int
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

type backendHealthSnapshot struct {
	Online                 bool
	ModelName              string
	CudaAvailable          bool
	ModelLoaded            bool
	PresetProfileKey       string
	ReasoningEffortPresets map[string]float64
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

func (s *Service) defaultCtxLen() int {
	if s.cfg.DefaultContextLength > 0 {
		return s.cfg.DefaultContextLength
	}
	return config.DefaultContextLength
}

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

func (s *Service) probeMyLLMBackend(ctx context.Context) backendHealthSnapshot {
	var snap backendHealthSnapshot
	if s.cfg.BackendURL == "" {
		return snap
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.cfg.BackendURL+"/api/health", nil)
	if err != nil {
		return snap
	}
	upResp, err := s.probeClient.Do(req)
	if err != nil {
		return snap
	}
	defer upResp.Body.Close()
	if upResp.StatusCode != http.StatusOK {
		return snap
	}
	snap.Online = true
	var up struct {
		ModelName              string             `json:"model_name"`
		CudaAvailable          bool               `json:"cuda_available"`
		ModelLoaded            bool               `json:"model_loaded"`
		PresetProfileKey       string             `json:"preset_profile_key"`
		ReasoningEffortPresets map[string]float64 `json:"reasoning_effort_presets"`
	}
	if json.NewDecoder(io.LimitReader(upResp.Body, 1<<20)).Decode(&up) == nil {
		snap.ModelName = up.ModelName
		snap.CudaAvailable = up.CudaAvailable
		snap.ModelLoaded = up.ModelLoaded
		snap.PresetProfileKey = up.PresetProfileKey
		snap.ReasoningEffortPresets = up.ReasoningEffortPresets
	}
	return snap
}

func (s *Service) isMyLLMBackendLoaded(ctx context.Context) bool {
	snap := s.probeMyLLMBackend(ctx)
	return snap.Online && snap.ModelLoaded
}

func (s *Service) ResolveUsableModels(ctx context.Context, probe *backendHealthSnapshot) []UsableModel {
	var relayModels []relay.ModelAggregate
	if s.relayHub != nil {
		relayModels = s.relayHub.ListModels()
	}
	var providerModels []providers.ProviderModelSpec
	if s.providerStore != nil {
		providerModels = s.providerStore.ListModels()
	}
	return s.resolveUsableModels(ctx, relayModels, providerModels, probe)
}

func (s *Service) resolveUsableModels(
	ctx context.Context,
	relayModels []relay.ModelAggregate,
	providerModels []providers.ProviderModelSpec,
	probe *backendHealthSnapshot,
) []UsableModel {
	defCtx := s.defaultCtxLen()
	seen := make(map[string]struct{})
	out := make([]UsableModel, 0, len(relayModels)+len(providerModels)+2)

	addModel := func(spec config.ModelSpec, workers int) {
		id := strings.TrimSpace(spec.ID)
		key := strings.ToLower(id)
		if key == "" {
			return
		}
		if _, ok := seen[key]; ok {
			return
		}
		seen[key] = struct{}{}
		spec.ID = id
		if spec.ContextLength <= 0 {
			spec.ContextLength = defCtx
		}
		if strings.TrimSpace(spec.Name) == "" {
			spec.Name = id
		}
		out = append(out, UsableModel{Spec: spec, Workers: workers})
	}

	// 1. Live online WS workers
	for _, rm := range relayModels {
		addModel(config.ModelSpec{
			ID:            rm.ID,
			Name:          rm.Name,
			ContextLength: rm.ContextLength,
			Source:        "relay",
		}, rm.Workers)
	}

	// 2. Enabled external OpenAI providers
	for _, pm := range providerModels {
		addModel(config.ModelSpec{
			ID:            pm.ID,
			Name:          pm.Name,
			ContextLength: pm.ContextLength,
			Source:        "provider",
		}, 1)
	}

	// 3. Configured direct Python backend (probed ONLY when len(relayModels) == 0)
	if len(relayModels) == 0 && s.cfg.BackendURL != "" {
		snap := probe
		if snap == nil {
			probed := s.probeMyLLMBackend(ctx)
			snap = &probed
		}
		if snap.Online && snap.ModelLoaded {
			mID := normalizeBrandName(snap.ModelName)
			if mID == "" {
				mID = strings.TrimSpace(s.cfg.ModelName)
			}
			addModel(config.ModelSpec{
				ID:            mID,
				Name:          mID,
				ContextLength: defCtx,
				Source:        "myllm",
			}, 1)
		}
	}

	// 4. Configured direct OpenAI fallback
	if s.cfg.OpenAIBaseURL != "" && strings.TrimSpace(s.cfg.OpenAIModel) != "" {
		mID := strings.TrimSpace(s.cfg.OpenAIModel)
		addModel(config.ModelSpec{
			ID:            mID,
			Name:          mID,
			ContextLength: defCtx,
			Source:        "openai",
		}, 1)
	}

	// 5. Static fallback ONLY when Sources 1-4 are ALL empty
	if len(out) == 0 {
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
			addModel(cm, 0)
		}
	}

	return out
}

func (s *Service) CheckHealth(ctx context.Context) HealthResponse {
	defCtx := s.defaultCtxLen()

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

	var probePtr *backendHealthSnapshot
	if len(relayModels) == 0 && s.cfg.BackendURL != "" {
		probed := s.probeMyLLMBackend(ctx)
		probePtr = &probed
	}

	usable := s.resolveUsableModels(ctx, relayModels, providerModels, probePtr)
	models := make([]config.ModelSpec, len(usable))
	for i, um := range usable {
		models[i] = um.Spec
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

	if probePtr != nil && probePtr.Online {
		resp.BackendOnline = true
		if strings.TrimSpace(probePtr.ModelName) != "" {
			resp.ModelName = normalizeBrandName(probePtr.ModelName)
		}
		resp.CudaAvailable = probePtr.CudaAvailable
		resp.ModelLoaded = probePtr.ModelLoaded
		resp.PresetProfileKey = probePtr.PresetProfileKey
		if len(probePtr.ReasoningEffortPresets) > 0 {
			resp.ReasoningEffortPresets = probePtr.ReasoningEffortPresets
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
		resp.BackendOnline = true
		if (strings.TrimSpace(resp.ModelName) == "" || resp.ModelName == s.cfg.ModelName) && strings.TrimSpace(s.cfg.OpenAIModel) != "" {
			resp.ModelName = strings.TrimSpace(s.cfg.OpenAIModel)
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

	pipeHTTPResponse(w, upResp)
}

func pipeHTTPResponse(w http.ResponseWriter, upResp *http.Response) {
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

func setSSEHeaders(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
}

func emitOpenResponsesSSE(w http.ResponseWriter, flusher http.Flusher, eventType string, payload any) error {
	raw, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", eventType, raw); err != nil {
		return err
	}
	if flusher != nil {
		flusher.Flush()
	}
	return nil
}
