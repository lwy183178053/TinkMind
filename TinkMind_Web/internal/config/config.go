package config

import (
	"encoding/json"
	"os"
	"strconv"
	"strings"
	"time"
)

const DefaultContextLength = 131072 // 128K context

type ModelSpec struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	ContextLength int    `json:"context_length"`
	Description   string `json:"description,omitempty"`
	Source        string `json:"source,omitempty"`
}

type Config struct {
	ListenAddr           string
	BackendURL           string
	OpenAIBaseURL        string
	OpenAIAPIKey         string
	OpenAIModel          string
	ModelName            string
	DefaultContextLength int
	Models               []ModelSpec
	EnableModelAdmin       bool
	AdminToken             string
	WorkerToken            string
	WorkerHeartbeatTimeout time.Duration
	DataDir                string
	ConsolePath            string
	APIHost                string
	EnablePySandbox        bool
	PythonBin            string
	RateLimitRPS         float64
	RateLimitBurst       int
	MaxBodyBytes         int64
	SessionMaxCount      int
	SessionTTL           time.Duration
	SessionMaxBytes      int
}

func Load() Config {
	modelName := envOrDefault("TINKMIND_MODEL_NAME", "TinkMind-1.3B")
	openAIModel := envOrDefault("TINKMIND_OPENAI_MODEL", "TinkMind-1.3B")
	openAIBaseURL := strings.TrimRight(strings.TrimSpace(os.Getenv("TINKMIND_OPENAI_BASE_URL")), "/")

	models := loadModelsRegistry(modelName, openAIModel, openAIBaseURL)
	defCtx := DefaultContextLength
	if len(models) > 0 && models[0].ContextLength > 0 {
		defCtx = models[0].ContextLength
	}

	cfg := Config{
		ListenAddr:           envOrDefault("TINKMIND_LISTEN", "127.0.0.1:18080"),
		BackendURL:           strings.TrimRight(strings.TrimSpace(os.Getenv("TINKMIND_BACKEND_URL")), "/"),
		OpenAIBaseURL:        openAIBaseURL,
		OpenAIAPIKey:         strings.TrimSpace(os.Getenv("TINKMIND_OPENAI_API_KEY")),
		OpenAIModel:          openAIModel,
		ModelName:            modelName,
		DefaultContextLength: defCtx,
		Models:               models,
		EnableModelAdmin:       envBool("TINKMIND_ENABLE_MODEL_ADMIN", false),
		AdminToken:             strings.TrimSpace(os.Getenv("TINKMIND_ADMIN_TOKEN")),
		WorkerToken:            strings.TrimSpace(os.Getenv("TINKMIND_WORKER_TOKEN")),
		WorkerHeartbeatTimeout: time.Duration(envInt("TINKMIND_WORKER_HEARTBEAT_TIMEOUT_SEC", 45)) * time.Second,
		DataDir:                envOrDefault("TINKMIND_DATA_DIR", "./data"),
		ConsolePath:            NormalizeConsolePath(os.Getenv("TINKMIND_CONSOLE_PATH")),
		APIHost:                NormalizeHost(os.Getenv("TINKMIND_API_HOST")),
		EnablePySandbox:        envBool("TINKMIND_ENABLE_PY_SANDBOX", false),
		PythonBin:            envOrDefault("TINKMIND_PYTHON_BIN", "python3"),
		RateLimitRPS:         envFloat("TINKMIND_RATE_LIMIT_RPS", 20.0),
		RateLimitBurst:       envInt("TINKMIND_RATE_LIMIT_BURST", 40),
		MaxBodyBytes:         1 << 20, // 1 MiB
		SessionMaxCount:      500,
		SessionTTL:           24 * time.Hour,
		SessionMaxBytes:      64 * 1024, // 64 KiB
	}
	return cfg
}

var reservedConsolePrefixes = []string{
	"/admin",
	"/manage",
	"/console",
	"/api",
	"/v1",
	"/ws",
	"/assets",
	"/favicon",
	"/static",
}

func NormalizeConsolePath(raw string) string {
	p := strings.TrimSpace(raw)
	p = strings.TrimRight(p, "/")
	if p == "" || !strings.HasPrefix(p, "/") || len(p) < 12 {
		return ""
	}
	if strings.ContainsAny(p, " \t\r\n?#\\") || strings.Contains(p, "..") || strings.Contains(p, "//") {
		return ""
	}
	low := strings.ToLower(p)
	for _, prefix := range reservedConsolePrefixes {
		if low == prefix || strings.HasPrefix(low, prefix) {
			return ""
		}
	}
	return p
}

func NormalizeHost(raw string) string {
	h := strings.TrimSpace(raw)
	if h == "" {
		return ""
	}
	low := strings.ToLower(h)
	low = strings.TrimPrefix(low, "https://")
	low = strings.TrimPrefix(low, "http://")
	if idx := strings.IndexByte(low, '/'); idx >= 0 {
		low = low[:idx]
	}
	return strings.TrimSpace(low)
}

func loadModelsRegistry(defaultModel, openAIModel, openAIBaseURL string) []ModelSpec {
	var parsed []ModelSpec
	if raw := strings.TrimSpace(os.Getenv("TINKMIND_MODELS_JSON")); raw != "" {
		var cand []ModelSpec
		if json.Unmarshal([]byte(raw), &cand) == nil {
			for _, m := range cand {
				id := strings.TrimSpace(m.ID)
				name := strings.TrimSpace(m.Name)
				if id == "" && name == "" {
					continue
				}
				if id == "" {
					id = name
				}
				if name == "" {
					name = id
				}
				ctxLen := m.ContextLength
				if ctxLen <= 0 {
					ctxLen = DefaultContextLength
				}
				parsed = append(parsed, ModelSpec{
					ID:            id,
					Name:          name,
					ContextLength: ctxLen,
					Description:   strings.TrimSpace(m.Description),
				})
			}
		}
	}

	if len(parsed) == 0 {
		parsed = []ModelSpec{
			{
				ID:            defaultModel,
				Name:          defaultModel,
				ContextLength: DefaultContextLength,
				Description:   "128K",
			},
		}
	}

	if openAIBaseURL != "" && strings.TrimSpace(openAIModel) != "" {
		exists := false
		for _, m := range parsed {
			if strings.EqualFold(m.ID, openAIModel) {
				exists = true
				break
			}
		}
		if !exists {
			parsed = append(parsed, ModelSpec{
				ID:            openAIModel,
				Name:          openAIModel,
				ContextLength: DefaultContextLength,
				Description:   "OpenAI 兼容",
			})
		}
	}
	return parsed
}

func envOrDefault(key, fallback string) string {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return fallback
	}
	return v
}

func envBool(key string, fallback bool) bool {
	v := strings.ToLower(strings.TrimSpace(os.Getenv(key)))
	switch v {
	case "1", "true", "yes", "on":
		return true
	case "0", "false", "no", "off":
		return false
	default:
		return fallback
	}
}

func envInt(key string, fallback int) int {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return fallback
	}
	n, err := strconv.Atoi(v)
	if err != nil || n <= 0 {
		return fallback
	}
	return n
}

func envFloat(key string, fallback float64) float64 {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return fallback
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil || f <= 0 {
		return fallback
	}
	return f
}
