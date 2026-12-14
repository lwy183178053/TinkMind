package apikeys

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"sync"
	"testing"
	"unicode/utf8"
)

var (
	idPattern  = regexp.MustCompile(`^key_[0-9a-f]{12}$`)
	keyPattern = regexp.MustCompile(`^sk-tm-[0-9a-f]{48}$`)
)

func TestNewStoreEmptyAndCorruptAndFilter(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(dir)
	if err != nil {
		t.Fatalf("NewStore on empty dir failed: %v", err)
	}
	if store.Count() != 0 {
		t.Fatalf("expected count 0, got %d", store.Count())
	}
	if got := store.List(); len(got) != 0 {
		t.Fatalf("expected empty list, got %v", got)
	}

	// Corrupt JSON must fail closed with error.
	corruptDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(corruptDir, "api_keys.json"), []byte("{not valid json"), 0o600); err != nil {
		t.Fatalf("write corrupt file: %v", err)
	}
	if s, err := NewStore(corruptDir); err == nil || s != nil {
		t.Fatalf("expected NewStore on corrupt JSON to return (nil, err), got (%v, %v)", s, err)
	}

	// Empty file (invalid JSON) must also fail closed.
	emptyFileDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(emptyFileDir, "api_keys.json"), []byte(""), 0o600); err != nil {
		t.Fatalf("write empty file: %v", err)
	}
	if s, err := NewStore(emptyFileDir); err == nil || s != nil {
		t.Fatalf("expected NewStore on empty file to return (nil, err), got (%v, %v)", s, err)
	}

	// Directory in place of api_keys.json -> read error -> fail closed.
	badPathDir := t.TempDir()
	if err := os.Mkdir(filepath.Join(badPathDir, "api_keys.json"), 0o700); err != nil {
		t.Fatalf("mkdir api_keys.json: %v", err)
	}
	if s, err := NewStore(badPathDir); err == nil || s != nil {
		t.Fatalf("expected NewStore when api_keys.json is a directory to return (nil, err), got (%v, %v)", s, err)
	}

	// Filter invalid entries (empty ID or Key) and backfill missing Prefix.
	filterDir := t.TempDir()
	seed := []APIKey{
		{ID: "", Name: "no-id", Key: "sk-tm-" + strings.Repeat("a", 48)},
		{ID: "key_112233445566", Name: "no-key", Key: ""},
		{ID: "key_aabbccddeeff", Name: "valid-no-prefix", Key: "sk-tm-1234" + strings.Repeat("b", 40) + "9876", CreatedAt: 1700000000},
	}
	raw, err := json.Marshal(seed)
	if err != nil {
		t.Fatalf("marshal seed: %v", err)
	}
	if err := os.WriteFile(filepath.Join(filterDir, "api_keys.json"), raw, 0o600); err != nil {
		t.Fatalf("write seed: %v", err)
	}
	filteredStore, err := NewStore(filterDir)
	if err != nil {
		t.Fatalf("NewStore filter failed: %v", err)
	}
	if filteredStore.Count() != 1 {
		t.Fatalf("expected 1 valid key after filtering, got %d", filteredStore.Count())
	}
	list := filteredStore.List()
	if list[0].ID != "key_aabbccddeeff" {
		t.Fatalf("unexpected key id: %q", list[0].ID)
	}
	if list[0].Prefix != "sk-tm-1234...9876" {
		t.Fatalf("expected backfilled prefix sk-tm-1234...9876, got %q", list[0].Prefix)
	}
}

func TestCreateFormatTruncationPermsAndRoundTrip(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(dir)
	if err != nil {
		t.Fatalf("NewStore failed: %v", err)
	}

	// Multi-byte UTF-8 rune truncation (70 Chinese runes -> 64 runes, trimmed).
	longName := "  " + strings.Repeat("密", 70) + "  "
	k1, err := store.Create(longName)
	if err != nil {
		t.Fatalf("Create k1 failed: %v", err)
	}
	if !idPattern.MatchString(k1.ID) {
		t.Fatalf("invalid key ID format: %q", k1.ID)
	}
	if !keyPattern.MatchString(k1.Key) {
		t.Fatalf("invalid secret key format: %q", k1.Key)
	}
	expectedPrefix := k1.Key[:10] + "..." + k1.Key[len(k1.Key)-4:]
	if k1.Prefix != expectedPrefix {
		t.Fatalf("expected prefix %q, got %q", expectedPrefix, k1.Prefix)
	}
	if k1.CreatedAt <= 0 {
		t.Fatalf("expected positive CreatedAt, got %d", k1.CreatedAt)
	}
	if gotRunes := utf8.RuneCountInString(k1.Name); gotRunes != 64 {
		t.Fatalf("expected 64 runes after truncation, got %d (%q)", gotRunes, k1.Name)
	}

	k2, err := store.Create("  WorkBuddy  ")
	if err != nil {
		t.Fatalf("Create k2 failed: %v", err)
	}
	if k2.Name != "WorkBuddy" {
		t.Fatalf("expected trimmed name WorkBuddy, got %q", k2.Name)
	}
	if k2.ID == k1.ID || k2.Key == k1.Key {
		t.Fatalf("expected unique IDs and keys")
	}

	// Newest-first ordering.
	list := store.List()
	if len(list) != 2 || list[0].ID != k2.ID || list[1].ID != k1.ID {
		t.Fatalf("expected newest-first order [k2, k1], got %+v", list)
	}

	// Defensive copy check on List().
	list[0].Name = "mutated"
	if store.List()[0].Name != "WorkBuddy" {
		t.Fatalf("List() did not return a defensive copy")
	}

	// File permissions check on non-Windows.
	filePath := filepath.Join(dir, "api_keys.json")
	info, err := os.Stat(filePath)
	if err != nil {
		t.Fatalf("stat api_keys.json: %v", err)
	}
	if runtime.GOOS != "windows" {
		if perm := info.Mode().Perm(); perm != 0o600 {
			t.Fatalf("expected file mode 0600, got %04o", perm)
		}
	}

	// Persistence round-trip.
	reloaded, err := NewStore(dir)
	if err != nil {
		t.Fatalf("reload NewStore failed: %v", err)
	}
	if reloaded.Count() != 2 {
		t.Fatalf("expected 2 keys after reload, got %d", reloaded.Count())
	}
	reloadedList := reloaded.List()
	if reloadedList[0] != k2 || reloadedList[1] != k1 {
		t.Fatalf("reloaded keys mismatch: got %+v, want [%+v, %+v]", reloadedList, k2, k1)
	}
}

func TestVerifyAndDeleteImmediateRevocation(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(dir)
	if err != nil {
		t.Fatalf("NewStore failed: %v", err)
	}

	k1, err := store.Create("first")
	if err != nil {
		t.Fatalf("Create k1: %v", err)
	}
	k2, err := store.Create("second")
	if err != nil {
		t.Fatalf("Create k2: %v", err)
	}

	if _, ok := store.Verify(""); ok {
		t.Fatalf("empty candidate must not verify")
	}
	if _, ok := store.Verify("   "); ok {
		t.Fatalf("whitespace candidate must not verify")
	}
	if _, ok := store.Verify("sk-tm-" + strings.Repeat("0", 48)); ok {
		t.Fatalf("wrong equal-length key must not verify")
	}
	if _, ok := store.Verify("sk-tm-short"); ok {
		t.Fatalf("wrong short key must not verify")
	}

	got1, ok := store.Verify("  " + k1.Key + "\n")
	if !ok || got1.ID != k1.ID {
		t.Fatalf("expected k1 to verify with whitespace trimming, got (%+v, %v)", got1, ok)
	}
	got2, ok := store.Verify(k2.Key)
	if !ok || got2.ID != k2.ID {
		t.Fatalf("expected k2 to verify, got (%+v, %v)", got2, ok)
	}

	// Delete missing or empty ID.
	if store.Delete("") {
		t.Fatalf("Delete empty id should return false")
	}
	if store.Delete("key_doesnotexist") {
		t.Fatalf("Delete unknown id should return false")
	}

	// Delete k1 -> immediate revocation.
	if !store.Delete(" " + k1.ID + " ") {
		t.Fatalf("Delete k1 failed")
	}
	if store.Count() != 1 {
		t.Fatalf("expected count 1 after delete, got %d", store.Count())
	}
	if _, ok := store.Verify(k1.Key); ok {
		t.Fatalf("deleted key k1 must immediately fail verification")
	}
	if _, ok := store.Verify(k2.Key); !ok {
		t.Fatalf("remaining key k2 must still verify")
	}
	if store.Delete(k1.ID) {
		t.Fatalf("deleting k1 second time should return false")
	}

	// Confirm deletion persisted.
	reloaded, err := NewStore(dir)
	if err != nil {
		t.Fatalf("reload NewStore: %v", err)
	}
	if reloaded.Count() != 1 {
		t.Fatalf("expected count 1 after reload, got %d", reloaded.Count())
	}
	if _, ok := reloaded.Verify(k1.Key); ok {
		t.Fatalf("deleted key k1 must stay revoked after reload")
	}
}

func TestPersistFailureRollsBackInMemoryState(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(dir)
	if err != nil {
		t.Fatalf("NewStore failed: %v", err)
	}
	k1, err := store.Create("initial")
	if err != nil {
		t.Fatalf("Create k1 failed: %v", err)
	}

	// Force os.Rename(tmpFile, filePath) to fail on both Windows and Unix by replacing
	// api_keys.json with a non-empty directory.
	targetPath := filepath.Join(dir, "api_keys.json")
	if err := os.Remove(targetPath); err != nil {
		t.Fatalf("remove api_keys.json: %v", err)
	}
	if err := os.MkdirAll(filepath.Join(targetPath, "nested"), 0o700); err != nil {
		t.Fatalf("mkdir nested blocker: %v", err)
	}
	if err := os.WriteFile(filepath.Join(targetPath, "nested", "keep"), []byte("x"), 0o600); err != nil {
		t.Fatalf("write blocker file: %v", err)
	}

	if _, err := store.Create("should-rollback"); err == nil {
		t.Fatalf("expected Create to fail when target path is a non-empty directory")
	}
	if store.Count() != 1 || store.List()[0].ID != k1.ID {
		t.Fatalf("expected Create rollback to preserve [k1], got %+v", store.List())
	}

	if store.Delete(k1.ID) {
		t.Fatalf("expected Delete to return false when persist fails")
	}
	if store.Count() != 1 || store.List()[0].ID != k1.ID {
		t.Fatalf("expected Delete rollback to preserve [k1], got %+v", store.List())
	}
	if _, ok := store.Verify(k1.Key); !ok {
		t.Fatalf("expected k1 to remain valid after Delete persist failure rollback")
	}
}

func TestConcurrentCreateListVerifyDelete(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(dir)
	if err != nil {
		t.Fatalf("NewStore failed: %v", err)
	}

	seed, err := store.Create("seed")
	if err != nil {
		t.Fatalf("Create seed failed: %v", err)
	}

	const workers = 8
	const iters = 15

	var wg sync.WaitGroup
	errCh := make(chan error, workers*iters)

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			for i := 0; i < iters; i++ {
				created, err := store.Create(fmt.Sprintf("w%d-i%d", workerID, i))
				if err != nil {
					errCh <- err
					return
				}
				if got, ok := store.Verify(created.Key); !ok || got.ID != created.ID {
					errCh <- fmt.Errorf("verify newly created key failed: got=%+v ok=%v", got, ok)
					return
				}
				_ = store.List()
				_ = store.Count()
				_, _ = store.Verify(seed.Key)
				if i%2 == 0 {
					if !store.Delete(created.ID) {
						errCh <- fmt.Errorf("delete created key %s failed", created.ID)
						return
					}
					if _, ok := store.Verify(created.Key); ok {
						errCh <- fmt.Errorf("deleted key %s still verified", created.ID)
						return
					}
				}
			}
		}(w)
	}

	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent operation error: %v", err)
	}

	// Expected remaining: 1 seed + workers * (iters / 2) = 1 + 8 * 7 = 57.
	expectedCount := 1 + workers*(iters/2)
	if got := store.Count(); got != expectedCount {
		t.Fatalf("expected final count %d, got %d", expectedCount, got)
	}

	reloaded, err := NewStore(dir)
	if err != nil {
		t.Fatalf("reload after concurrent test failed: %v", err)
	}
	if reloaded.Count() != expectedCount {
		t.Fatalf("expected reloaded count %d, got %d", expectedCount, reloaded.Count())
	}
}
