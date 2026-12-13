package providers

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const (
	DefaultContextLength = 131072
	DefaultSystemPrompt  = "你是 TinkMind，严谨、诚实且善于使用工具的智能助手。确定常识与编程直接回答；遇到实时信息、时间日期或复杂计算先调用工具再作答。"
	DefaultSearchEngine  = "builtin"
	DefaultMaxToolRounds = 20
	MaxToolRoundsSoftCap = 50
)

type Settings struct {
	SystemPrompt  string `json:"system_prompt"`
	SearchEngine  string `json:"search_engine"`
	SearchAPIKey  string `json:"search_api_key,omitempty"`
	SearchBaseURL string `json:"search_base_url,omitempty"`
	MaxToolRounds int    `json:"max_tool_rounds"`
}

type SettingsPublic struct {
	SystemPrompt        string `json:"system_prompt"`
	DefaultSystemPrompt string `json:"default_system_prompt"`
	SearchEngine        string `json:"search_engine"`
	SearchAPIKeyMasked  string `json:"search_api_key_masked"`
	SearchBaseURL       string `json:"search_base_url"`
	MaxToolRounds       int    `json:"max_tool_rounds"`
}

type SettingsInput struct {
	SystemPrompt   *string `json:"system_prompt,omitempty"`
	Reset          bool    `json:"reset,omitempty"`
	SearchEngine   *string `json:"search_engine,omitempty"`
	SearchAPIKey   *string `json:"search_api_key,omitempty"`
	ClearSearchKey bool    `json:"clear_search_key,omitempty"`
	SearchBaseURL  *string `json:"search_base_url,omitempty"`
	MaxToolRounds  *int    `json:"max_tool_rounds,omitempty"`
}

func normalizeSearchEngine(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "tavily", "bocha", "serper", "brave", "searxng":
		return strings.ToLower(strings.TrimSpace(raw))
	default:
		return DefaultSearchEngine
	}
}

func defaultSettings() Settings {
	return Settings{
		SystemPrompt:  DefaultSystemPrompt,
		SearchEngine:  DefaultSearchEngine,
		MaxToolRounds: DefaultMaxToolRounds,
	}
}

type Provider struct {
	ID            string   `json:"id"`
	Name          string   `json:"name"`
	BaseURL       string   `json:"base_url"`
	APIKey        string   `json:"api_key"`
	Models        []string `json:"models"`
	ContextLength int      `json:"context_length"`
	Enabled       bool     `json:"enabled"`
	CreatedAt     int64    `json:"created_at"`
}

type ProviderPublic struct {
	ID            string   `json:"id"`
	Name          string   `json:"name"`
	BaseURL       string   `json:"base_url"`
	APIKeyMasked  string   `json:"api_key_masked"`
	Models        []string `json:"models"`
	ContextLength int      `json:"context_length"`
	Enabled       bool     `json:"enabled"`
	CreatedAt     int64    `json:"created_at"`
}

type ProviderInput struct {
	ID             string   `json:"id,omitempty"`
	Name           string   `json:"name"`
	BaseURL        string   `json:"base_url"`
	APIKey         string   `json:"api_key,omitempty"`
	ModelID        string   `json:"model_id,omitempty"`
	Models         []string `json:"models,omitempty"`
	ContextLength  int      `json:"context_length,omitempty"`
	ContextLengthK int      `json:"context_length_k,omitempty"`
	Enabled        *bool    `json:"enabled,omitempty"`
}

type ProviderModelSpec struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	ContextLength int    `json:"context_length"`
	ProviderID    string `json:"provider_id"`
	ProviderName  string `json:"provider_name"`
}

type Store struct {
	mu           sync.RWMutex
	dir          string
	filePath     string
	settingsPath string
	providers    []Provider
	settings     Settings
}

func NewStore(dataDir string) (*Store, error) {
	dir := strings.TrimSpace(dataDir)
	if dir == "" {
		dir = "./data"
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	filePath := filepath.Join(dir, "providers.json")
	settingsPath := filepath.Join(dir, "settings.json")
	s := &Store{
		dir:          dir,
		filePath:     filePath,
		settingsPath: settingsPath,
		providers:    []Provider{},
		settings:     defaultSettings(),
	}
	if rawSet, serr := os.ReadFile(settingsPath); serr == nil && len(strings.TrimSpace(string(rawSet))) > 0 {
		var loadedSet struct {
			SystemPrompt  string `json:"system_prompt"`
			SearchEngine  string `json:"search_engine"`
			SearchAPIKey  string `json:"search_api_key"`
			SearchBaseURL string `json:"search_base_url"`
			MaxToolRounds *int   `json:"max_tool_rounds"`
		}
		if json.Unmarshal(rawSet, &loadedSet) == nil {
			if strings.TrimSpace(loadedSet.SystemPrompt) != "" {
				s.settings.SystemPrompt = strings.TrimSpace(loadedSet.SystemPrompt)
			}
			s.settings.SearchEngine = normalizeSearchEngine(loadedSet.SearchEngine)
			s.settings.SearchAPIKey = strings.TrimSpace(loadedSet.SearchAPIKey)
			s.settings.SearchBaseURL = strings.TrimRight(strings.TrimSpace(loadedSet.SearchBaseURL), "/")
			if loadedSet.MaxToolRounds != nil {
				r := *loadedSet.MaxToolRounds
				if r < 0 {
					r = DefaultMaxToolRounds
				} else if r > MaxToolRoundsSoftCap {
					r = MaxToolRoundsSoftCap
				}
				s.settings.MaxToolRounds = r
			}
		}
	}
	raw, err := os.ReadFile(filePath)
	if err != nil {
		if os.IsNotExist(err) {
			return s, nil
		}
		return nil, err
	}
	if len(strings.TrimSpace(string(raw))) == 0 {
		return s, nil
	}
	var loaded []Provider
	if err := json.Unmarshal(raw, &loaded); err != nil {
		return nil, err
	}
	for i := range loaded {
		if loaded[i].ContextLength <= 0 {
			loaded[i].ContextLength = DefaultContextLength
		}
		if loaded[i].Models == nil {
			loaded[i].Models = []string{}
		}
	}
	s.providers = loaded
	return s, nil
}

func ValidateBaseURL(raw string) (string, error) {
	trimmed := strings.TrimRight(strings.TrimSpace(raw), "/")
	if trimmed == "" {
		return "", errors.New("base_url is required")
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return "", fmt.Errorf("invalid base_url: %w", err)
	}
	if u.User != nil {
		return "", errors.New("base_url must not contain userinfo credentials")
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" {
		return "", errors.New("base_url must use http:// or https://")
	}
	host := strings.ToLower(strings.TrimSpace(u.Hostname()))
	if host == "" || strings.TrimSpace(u.Host) == "" {
		return "", errors.New("base_url must include host")
	}
	if host == "metadata.google.internal" || strings.HasSuffix(host, ".metadata.google.internal") || host == "metadata.goog" {
		return "", errors.New("base_url metadata host is not allowed")
	}
	if ip := net.ParseIP(host); ip != nil {
		if v4 := ip.To4(); v4 != nil {
			ip = v4
		}
		if !ip.IsLoopback() && (ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() || ip.IsUnspecified()) {
			return "", errors.New("base_url link-local or unspecified IP is not allowed")
		}
	}
	u.Scheme = scheme
	return strings.TrimRight(u.String(), "/"), nil
}

func MaskAPIKey(key string) string {
	k := strings.TrimSpace(key)
	if k == "" {
		return ""
	}
	if len(k) < 8 {
		return "***"
	}
	return k[:3] + "***" + k[len(k)-4:]
}

func parseModels(input ProviderInput) []string {
	seen := make(map[string]struct{})
	out := make([]string, 0, len(input.Models)+1)
	addCandidate := func(s string) {
		for _, part := range strings.Split(s, ",") {
			m := strings.TrimSpace(part)
			if m == "" {
				continue
			}
			key := strings.ToLower(m)
			if _, ok := seen[key]; ok {
				continue
			}
			seen[key] = struct{}{}
			out = append(out, m)
		}
	}
	for _, m := range input.Models {
		addCandidate(m)
	}
	if strings.TrimSpace(input.ModelID) != "" {
		addCandidate(input.ModelID)
	}
	return out
}

func toPublic(p Provider) ProviderPublic {
	models := make([]string, len(p.Models))
	copy(models, p.Models)
	return ProviderPublic{
		ID:            p.ID,
		Name:          p.Name,
		BaseURL:       p.BaseURL,
		APIKeyMasked:  MaskAPIKey(p.APIKey),
		Models:        models,
		ContextLength: p.ContextLength,
		Enabled:       p.Enabled,
		CreatedAt:     p.CreatedAt,
	}
}

func copyProvider(p Provider) Provider {
	models := make([]string, len(p.Models))
	copy(models, p.Models)
	p.Models = models
	return p
}

func (s *Store) persistLocked() error {
	if err := os.MkdirAll(s.dir, 0o700); err != nil {
		return err
	}
	data, err := json.MarshalIndent(s.providers, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(s.dir, "providers-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmpName, 0o600); err != nil {
		return err
	}
	if err := os.Rename(tmpName, s.filePath); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func (s *Store) ListMasked() []ProviderPublic {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]ProviderPublic, 0, len(s.providers))
	for _, p := range s.providers {
		out = append(out, toPublic(p))
	}
	return out
}

func (s *Store) ListModels() []ProviderModelSpec {
	s.mu.RLock()
	defer s.mu.RUnlock()
	seen := make(map[string]struct{})
	out := make([]ProviderModelSpec, 0)
	for _, p := range s.providers {
		if !p.Enabled {
			continue
		}
		ctxLen := p.ContextLength
		if ctxLen <= 0 {
			ctxLen = DefaultContextLength
		}
		for _, m := range p.Models {
			key := strings.ToLower(m)
			if _, ok := seen[key]; ok {
				continue
			}
			seen[key] = struct{}{}
			out = append(out, ProviderModelSpec{
				ID:            m,
				Name:          m,
				ContextLength: ctxLen,
				ProviderID:    p.ID,
				ProviderName:  p.Name,
			})
		}
	}
	return out
}

func (s *Store) FindForModel(modelID string) (Provider, string, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	target := strings.TrimSpace(modelID)
	if target == "" {
		for _, p := range s.providers {
			if p.Enabled && len(p.Models) > 0 {
				return copyProvider(p), p.Models[0], true
			}
		}
		return Provider{}, "", false
	}
	for _, p := range s.providers {
		if !p.Enabled {
			continue
		}
		for _, m := range p.Models {
			if strings.EqualFold(m, target) {
				return copyProvider(p), m, true
			}
		}
	}
	return Provider{}, "", false
}

func (s *Store) GetByID(id string) (Provider, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	target := strings.TrimSpace(id)
	for _, p := range s.providers {
		if p.ID == target {
			return copyProvider(p), true
		}
	}
	return Provider{}, false
}

func (s *Store) Upsert(input ProviderInput) (ProviderPublic, error) {
	baseURL, err := ValidateBaseURL(input.BaseURL)
	if err != nil {
		return ProviderPublic{}, err
	}
	models := parseModels(input)
	if len(models) == 0 {
		return ProviderPublic{}, errors.New("at least one model id is required")
	}
	ctxLen := input.ContextLength
	if ctxLen <= 0 && input.ContextLengthK > 0 {
		ctxLen = input.ContextLengthK * 1024
	}
	if ctxLen <= 0 {
		ctxLen = DefaultContextLength
	}
	name := strings.TrimSpace(input.Name)
	if name == "" {
		name = models[0]
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	id := strings.TrimSpace(input.ID)
	if id != "" {
		for i := range s.providers {
			if s.providers[i].ID == id {
				apiKey := strings.TrimSpace(input.APIKey)
				if apiKey == "" {
					apiKey = s.providers[i].APIKey
				}
				enabled := s.providers[i].Enabled
				if input.Enabled != nil {
					enabled = *input.Enabled
				}
				updated := Provider{
					ID:            id,
					Name:          name,
					BaseURL:       baseURL,
					APIKey:        apiKey,
					Models:        models,
					ContextLength: ctxLen,
					Enabled:       enabled,
					CreatedAt:     s.providers[i].CreatedAt,
				}
				prev := s.providers[i]
				s.providers[i] = updated
				if err := s.persistLocked(); err != nil {
					s.providers[i] = prev
					return ProviderPublic{}, err
				}
				return toPublic(updated), nil
			}
		}
	} else {
		id = "prov_" + randomHex(6)
	}

	enabled := true
	if input.Enabled != nil {
		enabled = *input.Enabled
	}
	created := Provider{
		ID:            id,
		Name:          name,
		BaseURL:       baseURL,
		APIKey:        strings.TrimSpace(input.APIKey),
		Models:        models,
		ContextLength: ctxLen,
		Enabled:       enabled,
		CreatedAt:     time.Now().Unix(),
	}
	s.providers = append(s.providers, created)
	if err := s.persistLocked(); err != nil {
		s.providers = s.providers[:len(s.providers)-1]
		return ProviderPublic{}, err
	}
	return toPublic(created), nil
}

func (s *Store) Delete(id string) bool {
	target := strings.TrimSpace(id)
	if target == "" {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.providers {
		if s.providers[i].ID == target {
			prev := make([]Provider, len(s.providers))
			copy(prev, s.providers)
			s.providers = append(s.providers[:i], s.providers[i+1:]...)
			if err := s.persistLocked(); err != nil {
				s.providers = prev
				return false
			}
			return true
		}
	}
	return false
}

func (s *Store) persistSettingsLocked() error {
	if err := os.MkdirAll(s.dir, 0o700); err != nil {
		return err
	}
	data, err := json.MarshalIndent(s.settings, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(s.dir, "settings-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmpName, 0o600); err != nil {
		return err
	}
	if err := os.Rename(tmpName, s.settingsPath); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func (s *Store) GetSettings() Settings {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := s.settings
	if strings.TrimSpace(out.SystemPrompt) == "" {
		out.SystemPrompt = DefaultSystemPrompt
	}
	out.SearchEngine = normalizeSearchEngine(out.SearchEngine)
	if out.MaxToolRounds < 0 {
		out.MaxToolRounds = DefaultMaxToolRounds
	} else if out.MaxToolRounds > MaxToolRoundsSoftCap {
		out.MaxToolRounds = MaxToolRoundsSoftCap
	}
	return out
}

func (s *Store) GetSettingsPublic() SettingsPublic {
	cur := s.GetSettings()
	return SettingsPublic{
		SystemPrompt:        cur.SystemPrompt,
		DefaultSystemPrompt: DefaultSystemPrompt,
		SearchEngine:        cur.SearchEngine,
		SearchAPIKeyMasked:  MaskAPIKey(cur.SearchAPIKey),
		SearchBaseURL:       cur.SearchBaseURL,
		MaxToolRounds:       cur.MaxToolRounds,
	}
}

func (s *Store) GetSystemPrompt() string {
	return s.GetSettings().SystemPrompt
}

func (s *Store) UpdateSystemPrompt(prompt string) (Settings, error) {
	p := prompt
	if _, err := s.UpdateSettings(SettingsInput{SystemPrompt: &p, Reset: strings.TrimSpace(prompt) == ""}); err != nil {
		return Settings{}, err
	}
	return s.GetSettings(), nil
}

func (s *Store) UpdateSettings(input SettingsInput) (SettingsPublic, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	next := s.settings
	if strings.TrimSpace(next.SystemPrompt) == "" {
		next.SystemPrompt = DefaultSystemPrompt
	}
	if input.Reset {
		next.SystemPrompt = DefaultSystemPrompt
	} else if input.SystemPrompt != nil {
		cleaned := strings.TrimSpace(*input.SystemPrompt)
		if cleaned == "" {
			cleaned = DefaultSystemPrompt
		}
		if len(cleaned) > 16000 {
			return SettingsPublic{}, errors.New("system_prompt exceeds 16000 characters")
		}
		next.SystemPrompt = cleaned
	}

	if input.SearchEngine != nil {
		next.SearchEngine = normalizeSearchEngine(*input.SearchEngine)
	}
	if input.ClearSearchKey {
		next.SearchAPIKey = ""
	} else if input.SearchAPIKey != nil {
		if k := strings.TrimSpace(*input.SearchAPIKey); k != "" {
			next.SearchAPIKey = k
		}
	}
	if input.SearchBaseURL != nil {
		rawURL := strings.TrimSpace(*input.SearchBaseURL)
		if rawURL == "" {
			next.SearchBaseURL = ""
		} else {
			validURL, err := ValidateBaseURL(rawURL)
			if err != nil {
				return SettingsPublic{}, fmt.Errorf("invalid search_base_url: %w", err)
			}
			next.SearchBaseURL = validURL
		}
	}
	if input.MaxToolRounds != nil {
		r := *input.MaxToolRounds
		if r < 0 {
			r = DefaultMaxToolRounds
		} else if r > MaxToolRoundsSoftCap {
			r = MaxToolRoundsSoftCap
		}
		next.MaxToolRounds = r
	}

	prev := s.settings
	s.settings = next
	if err := s.persistSettingsLocked(); err != nil {
		s.settings = prev
		return SettingsPublic{}, err
	}
	return SettingsPublic{
		SystemPrompt:        next.SystemPrompt,
		DefaultSystemPrompt: DefaultSystemPrompt,
		SearchEngine:        next.SearchEngine,
		SearchAPIKeyMasked:  MaskAPIKey(next.SearchAPIKey),
		SearchBaseURL:       next.SearchBaseURL,
		MaxToolRounds:       next.MaxToolRounds,
	}, nil
}

func randomHex(nBytes int) string {
	b := make([]byte, nBytes)
	if _, err := rand.Read(b); err != nil {
		return fmt.Sprintf("%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(b)
}
