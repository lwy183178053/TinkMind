package providers

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestMaskAPIKeyAndValidateBaseURL(t *testing.T) {
	if got := MaskAPIKey(""); got != "" {
		t.Fatalf("MaskAPIKey empty got %q", got)
	}
	if got := MaskAPIKey("short"); got != "***" {
		t.Fatalf("MaskAPIKey short got %q, want ***", got)
	}
	if got := MaskAPIKey("sk-abcdef1234"); got != "sk-***1234" {
		t.Fatalf("MaskAPIKey got %q, want sk-***1234", got)
	}

	validCases := []struct {
		in   string
		want string
	}{
		{"https://api.openai.com/v1/", "https://api.openai.com/v1"},
		{"http://127.0.0.1:8000/v1", "http://127.0.0.1:8000/v1"},
	}
	for _, tc := range validCases {
		got, err := ValidateBaseURL(tc.in)
		if err != nil || got != tc.want {
			t.Fatalf("ValidateBaseURL(%q) = (%q, %v), want (%q, nil)", tc.in, got, err, tc.want)
		}
	}

	for _, bad := range []string{
		"",
		"   ",
		"ftp://example.com/v1",
		"file:///etc/passwd",
		"https://",
		"http://user:pass@example.com/v1",
		"http://169.254.169.254/latest",
		"http://metadata.google.internal/v1",
		"http://[::]/v1",
	} {
		if _, err := ValidateBaseURL(bad); err == nil {
			t.Fatalf("ValidateBaseURL(%q) expected error", bad)
		}
	}
}

func TestStorePersistenceMaskingAndLookup(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(dir)
	if err != nil {
		t.Fatalf("NewStore failed: %v", err)
	}

	// Create enabled provider with comma-separated models
	pub, err := store.Upsert(ProviderInput{
		Name:          "OpenAI-Compat",
		BaseURL:       "https://api.example.com/v1/",
		APIKey:        "sk-secretkey98761234",
		ModelID:       "GPT-4o-Mini, DeepSeek-R1",
		ContextLength: 131072,
	})
	if err != nil {
		t.Fatalf("Upsert failed: %v", err)
	}
	if pub.APIKeyMasked != "sk-***1234" {
		t.Fatalf("expected masked key sk-***1234, got %q", pub.APIKeyMasked)
	}
	if pub.BaseURL != "https://api.example.com/v1" || len(pub.Models) != 2 || !pub.Enabled {
		t.Fatalf("unexpected created provider: %+v", pub)
	}

	// Verify file exists and 0600 permissions on POSIX
	jsonPath := filepath.Join(dir, "providers.json")
	info, err := os.Stat(jsonPath)
	if err != nil {
		t.Fatalf("providers.json missing: %v", err)
	}
	if runtime.GOOS != "windows" {
		if perm := info.Mode().Perm(); perm != 0o600 {
			t.Fatalf("expected 0600 perms on providers.json, got %o", perm)
		}
	}

	// Case-insensitive lookup on enabled provider
	prov, matchedModel, ok := store.FindForModel("gpt-4o-mini")
	if !ok || matchedModel != "GPT-4o-Mini" || prov.APIKey != "sk-secretkey98761234" {
		t.Fatalf("FindForModel failed: ok=%v model=%q prov=%+v", ok, matchedModel, prov)
	}

	// Upsert with same ID and empty APIKey preserves existing key
	updated, err := store.Upsert(ProviderInput{
		ID:      pub.ID,
		Name:    "OpenAI-Updated",
		BaseURL: "https://api.example.com/v1",
		ModelID: "DeepSeek-R1",
	})
	if err != nil {
		t.Fatalf("Upsert update failed: %v", err)
	}
	if updated.APIKeyMasked != "sk-***1234" {
		t.Fatalf("expected preserved key mask sk-***1234, got %q", updated.APIKeyMasked)
	}
	gotFull, ok := store.GetByID(pub.ID)
	if !ok || gotFull.APIKey != "sk-secretkey98761234" || gotFull.Name != "OpenAI-Updated" {
		t.Fatalf("GetByID after update mismatch: %+v", gotFull)
	}

	// Disabled provider excluded from ListModels and FindForModel
	disabled := false
	if _, err := store.Upsert(ProviderInput{
		Name:    "DisabledProv",
		BaseURL: "https://disabled.example.com/v1",
		APIKey:  "sk-disabled1234",
		ModelID: "Disabled-Model",
		Enabled: &disabled,
	}); err != nil {
		t.Fatalf("Upsert disabled failed: %v", err)
	}
	if _, _, ok := store.FindForModel("Disabled-Model"); ok {
		t.Fatalf("disabled provider should not match FindForModel")
	}
	for _, m := range store.ListModels() {
		if m.ID == "Disabled-Model" {
			t.Fatalf("disabled provider model leaked into ListModels")
		}
	}

	// Re-load from disk and verify round-trip
	reloaded, err := NewStore(dir)
	if err != nil {
		t.Fatalf("reload NewStore failed: %v", err)
	}
	if len(reloaded.ListMasked()) != 2 {
		t.Fatalf("expected 2 persisted providers, got %d", len(reloaded.ListMasked()))
	}
	if _, _, ok := reloaded.FindForModel("deepseek-r1"); !ok {
		t.Fatalf("reloaded store missing DeepSeek-R1")
	}

	// Delete
	if !reloaded.Delete(pub.ID) {
		t.Fatalf("Delete(%q) returned false", pub.ID)
	}
	if reloaded.Delete("nonexistent") {
		t.Fatalf("Delete(nonexistent) should return false")
	}
	if _, ok := reloaded.GetByID(pub.ID); ok {
		t.Fatalf("deleted provider still present")
	}
}

func TestSettingsPersistenceAndContextLengthK(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(dir)
	if err != nil {
		t.Fatalf("NewStore failed: %v", err)
	}
	if store.GetSystemPrompt() != DefaultSystemPrompt {
		t.Fatalf("expected default system prompt, got %q", store.GetSystemPrompt())
	}

	custom := "You are a concise engineering assistant."
	saved, err := store.UpdateSystemPrompt(custom)
	if err != nil || saved.SystemPrompt != custom {
		t.Fatalf("UpdateSystemPrompt failed: %v, %+v", err, saved)
	}

	reloaded, err := NewStore(dir)
	if err != nil {
		t.Fatalf("reload NewStore failed: %v", err)
	}
	if reloaded.GetSystemPrompt() != custom {
		t.Fatalf("reloaded system prompt mismatch: got %q, want %q", reloaded.GetSystemPrompt(), custom)
	}

	reset, err := reloaded.UpdateSystemPrompt("")
	if err != nil || reset.SystemPrompt != DefaultSystemPrompt {
		t.Fatalf("reset system prompt failed: %v, %+v", err, reset)
	}

	pub, err := reloaded.Upsert(ProviderInput{
		Name:           "KUnitTest",
		BaseURL:        "https://api.example.com/v1",
		APIKey:         "sk-kunit12345678",
		ModelID:        "deepseek-chat",
		ContextLengthK: 64,
	})
	if err != nil {
		t.Fatalf("Upsert with ContextLengthK failed: %v", err)
	}
	if pub.ContextLength != 65536 {
		t.Fatalf("expected 64K=65536, got %d", pub.ContextLength)
	}
}
