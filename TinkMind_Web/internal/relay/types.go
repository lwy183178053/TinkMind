package relay

import "errors"

var (
	ErrRelayDisabled      = errors.New("worker relay disabled")
	ErrNoWorkerForModel   = errors.New("no online worker available for model")
	ErrWorkerDisconnected = errors.New("worker disconnected")
)

type WorkerModel struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	ContextLength int    `json:"context_length"`
}

type ToolCallFunction struct {
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
}

type ToolCall struct {
	Index    int              `json:"index"`
	ID       string           `json:"id,omitempty"`
	Type     string           `json:"type,omitempty"`
	Function ToolCallFunction `json:"function"`
}

type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type TinkMindMetrics struct {
	AvgExitSteps       float64   `json:"avg_exit_steps,omitempty"`
	ExitDistribution   []float64 `json:"exit_distribution,omitempty"`
	LatencyMs          float64   `json:"latency_ms,omitempty"`
	TokensPerSec       float64   `json:"tokens_per_sec,omitempty"`
	EarlyExitThreshold float64   `json:"early_exit_threshold,omitempty"`
	ReasoningEffort    string    `json:"reasoning_effort,omitempty"`
	EnableThinking     *bool     `json:"enable_thinking,omitempty"`
}

type WorkerFrame struct {
	Type             string           `json:"type"`
	NodeID           string           `json:"node_id,omitempty"`
	Name             string           `json:"name,omitempty"`
	Models           []WorkerModel    `json:"models,omitempty"`
	GPUName          string           `json:"gpu_name,omitempty"`
	VRAMUsedMB       float64          `json:"vram_used_mb,omitempty"`
	VRAMTotalMB      float64          `json:"vram_total_mb,omitempty"`
	GPUUtilPct       float64          `json:"gpu_util_pct,omitempty"`
	ActiveJobs       int              `json:"active_jobs,omitempty"`
	RequestID        string           `json:"request_id,omitempty"`
	Delta            string           `json:"delta,omitempty"`
	ReasoningContent string           `json:"reasoning_content,omitempty"`
	ToolCalls        []ToolCall       `json:"tool_calls,omitempty"`
	ExitStep         int              `json:"exit_step,omitempty"`
	Text             string           `json:"text,omitempty"`
	RawText          string           `json:"raw_text,omitempty"`
	FinishReason     string           `json:"finish_reason,omitempty"`
	Usage            *Usage           `json:"usage,omitempty"`
	TinkMind         *TinkMindMetrics `json:"tinkmind,omitempty"`
	Error            string           `json:"error,omitempty"`
	Code             string           `json:"code,omitempty"`
	Status           int              `json:"status,omitempty"`
	Event            string           `json:"event,omitempty"`
	Data             map[string]any   `json:"data,omitempty"`
	Response         map[string]any   `json:"response,omitempty"`
}

type HubFrame struct {
	Type                 string           `json:"type"`
	NodeID               string           `json:"node_id,omitempty"`
	HeartbeatIntervalSec int              `json:"heartbeat_interval_sec,omitempty"`
	HeartbeatTimeoutSec  int              `json:"heartbeat_timeout_sec,omitempty"`
	RequestID            string           `json:"request_id,omitempty"`
	Model                string           `json:"model,omitempty"`
	Messages             []map[string]any `json:"messages,omitempty"`
	Input                any              `json:"input,omitempty"`
	Instructions         string           `json:"instructions,omitempty"`
	Tools                []map[string]any `json:"tools,omitempty"`
	ToolChoice           any              `json:"tool_choice,omitempty"`
	Reasoning            map[string]any   `json:"reasoning,omitempty"`
	Temperature          *float64         `json:"temperature,omitempty"`
	TopP                 *float64         `json:"top_p,omitempty"`
	MaxTokens            *int             `json:"max_tokens,omitempty"`
	MaxOutputTokens      *int             `json:"max_output_tokens,omitempty"`
	ReasoningEffort      string           `json:"reasoning_effort,omitempty"`
	EarlyExitThreshold   *float64         `json:"early_exit_threshold,omitempty"`
	EnableThinking       *bool            `json:"enable_thinking,omitempty"`
	Stop                 []string         `json:"stop,omitempty"`
	Seed                 *int             `json:"seed,omitempty"`
	RepetitionPenalty    *float64         `json:"repetition_penalty,omitempty"`
	TopK                 *int             `json:"top_k,omitempty"`
	NoRepeatNgramSize    *int             `json:"no_repeat_ngram_size,omitempty"`
	FrequencyPenalty     *float64         `json:"frequency_penalty,omitempty"`
	Stream               *bool            `json:"stream,omitempty"`
}

type NodeStatus struct {
	NodeID      string        `json:"node_id"`
	Name        string        `json:"name"`
	Online      bool          `json:"online"`
	Models      []WorkerModel `json:"models"`
	GPUName     string        `json:"gpu_name"`
	VRAMUsedMB  float64       `json:"vram_used_mb"`
	VRAMTotalMB float64       `json:"vram_total_mb"`
	GPUUtilPct  float64       `json:"gpu_util_pct"`
	ActiveJobs  int           `json:"active_jobs"`
	Inflight    int           `json:"inflight"`
	LastSeenSec int           `json:"last_seen_sec"`
	LastSeen    string        `json:"last_seen"`
}

type ModelAggregate struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	ContextLength int    `json:"context_length"`
	Workers       int    `json:"workers"`
}

type ChatDispatchRequest struct {
	Model              string
	Messages           []map[string]any
	Tools              []map[string]any
	Temperature        *float64
	TopP               *float64
	MaxTokens          *int
	ReasoningEffort    string
	EarlyExitThreshold *float64
	EnableThinking     *bool
	Stop               []string
	Seed               *int
	RepetitionPenalty  *float64
	TopK               *int
	NoRepeatNgramSize  *int
	FrequencyPenalty   *float64
	Stream             bool
}

type RelayEvent struct {
	Type             string
	RequestID        string
	Delta            string
	ReasoningContent string
	ToolCalls        []ToolCall
	ExitStep         int
	Text             string
	RawText          string
	FinishReason     string
	Usage            *Usage
	TinkMind         *TinkMindMetrics
	Error            string
	Code             string
	Status           int
	Err              error
}

type ResponsesDispatchRequest struct {
	Model              string
	Input              any
	Instructions       string
	Tools              []map[string]any
	ToolChoice         any
	Reasoning          map[string]any
	ReasoningEffort    string
	EnableThinking     *bool
	EarlyExitThreshold *float64
	MaxOutputTokens    *int
	Temperature        *float64
	TopP               *float64
	Stop               []string
	Seed               *int
	RepetitionPenalty  *float64
	TopK               *int
	NoRepeatNgramSize  *int
	FrequencyPenalty   *float64
	Stream             bool
}

type ResponsesEvent struct {
	Type      string
	RequestID string
	Event     string
	Data      map[string]any
	Response  map[string]any
	ExitStep  int
	Error     string
	Code      string
	Status    int
	Err       error
}
