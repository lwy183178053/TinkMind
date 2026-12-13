package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"tinkmind_web/internal/providers"
)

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

	// Step 2: Fallback minimal POST <base_url>/responses (max_output_tokens: 16)
	respURL := openAIResponsesEndpointFor(validBase)
	fallbackURL := openAIResponsesFallbackFor(validBase)
	payload, _ := json.Marshal(map[string]any{
		"model":             modelID,
		"input":             "hi",
		"max_output_tokens": 16,
		"stream":            false,
	})
	doProbePost := func(targetURL string) (*http.Response, error) {
		cReq, err := http.NewRequestWithContext(testCtx, http.MethodPost, targetURL, bytes.NewReader(payload))
		if err != nil {
			return nil, err
		}
		cReq.Header.Set("Content-Type", "application/json")
		if apiKey != "" {
			cReq.Header.Set("Authorization", "Bearer "+apiKey)
		}
		return client.Do(cReq)
	}
	cResp, cErr := doProbePost(respURL)
	if cErr == nil && cResp.StatusCode == http.StatusNotFound && fallbackURL != "" {
		_, _ = io.Copy(io.Discard, io.LimitReader(cResp.Body, 4096))
		cResp.Body.Close()
		cResp, cErr = doProbePost(fallbackURL)
	}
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
