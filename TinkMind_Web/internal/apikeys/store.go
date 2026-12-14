package apikeys

import (
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const (
	keyIDPrefix    = "key_"
	secretPrefix   = "sk-tm-"
	maxNameRunes   = 64
	idRandomBytes  = 6
	keyRandomBytes = 24
)

type APIKey struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	Key       string `json:"key"`
	Prefix    string `json:"prefix"`
	CreatedAt int64  `json:"created_at"`
}

type Store struct {
	mu       sync.RWMutex
	dir      string
	filePath string
	keys     []APIKey
}

func NewStore(dataDir string) (*Store, error) {
	dir := strings.TrimSpace(dataDir)
	if dir == "" {
		dir = "./data"
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	filePath := filepath.Join(dir, "api_keys.json")
	s := &Store{
		dir:      dir,
		filePath: filePath,
		keys:     []APIKey{},
	}

	raw, err := os.ReadFile(filePath)
	if err != nil {
		if os.IsNotExist(err) {
			return s, nil
		}
		return nil, err
	}

	var loaded []APIKey
	if err := json.Unmarshal(raw, &loaded); err != nil {
		return nil, err
	}

	filtered := make([]APIKey, 0, len(loaded))
	for _, entry := range loaded {
		if strings.TrimSpace(entry.ID) == "" || strings.TrimSpace(entry.Key) == "" {
			continue
		}
		if strings.TrimSpace(entry.Prefix) == "" {
			entry.Prefix = formatPrefix(entry.Key)
		}
		filtered = append(filtered, entry)
	}
	s.keys = filtered
	return s, nil
}

func (s *Store) Create(name string) (APIKey, error) {
	idHex, err := randomHexStrict(idRandomBytes)
	if err != nil {
		return APIKey{}, fmt.Errorf("generate api key id: %w", err)
	}
	secretHex, err := randomHexStrict(keyRandomBytes)
	if err != nil {
		return APIKey{}, fmt.Errorf("generate api key secret: %w", err)
	}

	secret := secretPrefix + secretHex
	created := APIKey{
		ID:        keyIDPrefix + idHex,
		Name:      sanitizeName(name),
		Key:       secret,
		Prefix:    formatPrefix(secret),
		CreatedAt: time.Now().Unix(),
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	prev := make([]APIKey, len(s.keys))
	copy(prev, s.keys)

	next := make([]APIKey, 0, len(s.keys)+1)
	next = append(next, created)
	next = append(next, s.keys...)
	s.keys = next

	if err := s.persistLocked(); err != nil {
		s.keys = prev
		return APIKey{}, err
	}
	return created, nil
}

func (s *Store) List() []APIKey {
	s.mu.RLock()
	defer s.mu.RUnlock()

	out := make([]APIKey, len(s.keys))
	copy(out, s.keys)
	return out
}

func (s *Store) Delete(id string) bool {
	target := strings.TrimSpace(id)
	if target == "" {
		return false
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	for i := range s.keys {
		if s.keys[i].ID == target {
			prev := make([]APIKey, len(s.keys))
			copy(prev, s.keys)

			s.keys = append(s.keys[:i], s.keys[i+1:]...)
			if err := s.persistLocked(); err != nil {
				s.keys = prev
				return false
			}
			return true
		}
	}
	return false
}

func (s *Store) Count() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.keys)
}

func (s *Store) Verify(candidate string) (APIKey, bool) {
	cand := strings.TrimSpace(candidate)
	if cand == "" {
		return APIKey{}, false
	}
	candBytes := []byte(cand)

	s.mu.RLock()
	defer s.mu.RUnlock()

	var matched APIKey
	found := false
	for _, k := range s.keys {
		if len(candBytes) == len(k.Key) && subtle.ConstantTimeCompare(candBytes, []byte(k.Key)) == 1 {
			matched = k
			found = true
		}
	}
	return matched, found
}

func (s *Store) persistLocked() error {
	return writeJSONAtomic(s.dir, "api_keys-*.tmp", s.filePath, s.keys)
}

func sanitizeName(name string) string {
	trimmed := strings.TrimSpace(name)
	runes := []rune(trimmed)
	if len(runes) > maxNameRunes {
		return string(runes[:maxNameRunes])
	}
	return trimmed
}

func formatPrefix(key string) string {
	if len(key) < 14 {
		return key
	}
	return key[:10] + "..." + key[len(key)-4:]
}

func randomHexStrict(nBytes int) (string, error) {
	b := make([]byte, nBytes)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	return hex.EncodeToString(b), nil
}

func writeJSONAtomic(dir, tempPattern, dstPath string, payload any) error {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	data, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, tempPattern)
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
	if err := os.Rename(tmpName, dstPath); err != nil {
		return err
	}
	cleanup = false
	return nil
}
