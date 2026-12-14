package session

import (
	"container/list"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"time"
)

var (
	ErrSessionTooLarge = errors.New("session payload exceeds 64 KiB limit")
	ErrSessionNotFound = errors.New("session not found")
	ErrInvalidSession  = errors.New("invalid session id")
)

type Message struct {
	Role           string          `json:"role"`
	Content        string          `json:"content"`
	Trace          json.RawMessage `json:"trace,omitempty"`
	Tokens         json.RawMessage `json:"tokens,omitempty"`
	Meta           json.RawMessage `json:"meta,omitempty"`
	ThinkElapsedMs float64         `json:"thinkElapsedMs,omitempty"`
	Timestamp      int64           `json:"timestamp,omitempty"`
	Error          bool            `json:"error,omitempty"`
}

type Session struct {
	ID        string    `json:"id"`
	Title     string    `json:"title"`
	CreatedAt int64     `json:"createdAt"`
	UpdatedAt int64     `json:"updatedAt"`
	Messages  []Message `json:"messages"`
}

type entry struct {
	compositeKey string
	ownerID      string
	session      Session
	sizeBytes    int
	expiresAt    time.Time
	element      *list.Element
}

type Store struct {
	mu          sync.RWMutex
	maxSessions int
	ttl         time.Duration
	maxBytes    int
	nowFn       func() time.Time
	items       map[string]*entry
	lru         *list.List // front = most recently used
}

func NewStore(maxSessions int, ttl time.Duration, maxBytes int) *Store {
	if maxSessions <= 0 {
		maxSessions = 500
	}
	if ttl <= 0 {
		ttl = 24 * time.Hour
	}
	if maxBytes <= 0 {
		maxBytes = 64 * 1024
	}
	return &Store{
		maxSessions: maxSessions,
		ttl:         ttl,
		maxBytes:    maxBytes,
		nowFn:       time.Now,
		items:       make(map[string]*entry),
		lru:         list.New(),
	}
}

func (s *Store) SetClock(fn func() time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if fn != nil {
		s.nowFn = fn
	}
}

func NewAnonymousID() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "anon_" + hex.EncodeToString([]byte(time.Now().Format("20060102150405.000")))
	}
	return hex.EncodeToString(b[:])
}

func keyFor(ownerID, sessionID string) string {
	return ownerID + "\x00" + sessionID
}

func cloneSession(src Session) Session {
	cp := src
	if src.Messages != nil {
		cp.Messages = make([]Message, len(src.Messages))
		copy(cp.Messages, src.Messages)
	} else {
		cp.Messages = []Message{}
	}
	return cp
}

func (s *Store) evictExpiredLocked(now time.Time) {
	// Walk from back (oldest) and also scan if needed; TTL expiration checks all entries
	var next *list.Element
	for elem := s.lru.Back(); elem != nil; elem = next {
		next = elem.Prev()
		e := elem.Value.(*entry)
		if !now.Before(e.expiresAt) {
			s.lru.Remove(elem)
			delete(s.items, e.compositeKey)
		}
	}
}

func (s *Store) Upsert(ownerID string, sess Session) (Session, error) {
	ownerID = strings.TrimSpace(ownerID)
	sess.ID = strings.TrimSpace(sess.ID)
	if ownerID == "" || sess.ID == "" || len(sess.ID) > 128 {
		return Session{}, ErrInvalidSession
	}
	if sess.Messages == nil {
		sess.Messages = []Message{}
	}
	if strings.TrimSpace(sess.Title) == "" {
		sess.Title = "新对话"
	}
	now := s.nowFn()
	nowMs := now.UnixMilli()
	if sess.CreatedAt <= 0 {
		sess.CreatedAt = nowMs
	}
	sess.UpdatedAt = nowMs

	encoded, err := json.Marshal(sess)
	if err != nil {
		return Session{}, err
	}
	if len(encoded) > s.maxBytes {
		return Session{}, ErrSessionTooLarge
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.evictExpiredLocked(now)

	ck := keyFor(ownerID, sess.ID)
	if existing, ok := s.items[ck]; ok {
		existing.session = cloneSession(sess)
		existing.sizeBytes = len(encoded)
		existing.expiresAt = now.Add(s.ttl)
		s.lru.MoveToFront(existing.element)
		return cloneSession(existing.session), nil
	}

	for len(s.items) >= s.maxSessions {
		oldest := s.lru.Back()
		if oldest == nil {
			break
		}
		oe := oldest.Value.(*entry)
		s.lru.Remove(oldest)
		delete(s.items, oe.compositeKey)
	}

	e := &entry{
		compositeKey: ck,
		ownerID:      ownerID,
		session:      cloneSession(sess),
		sizeBytes:    len(encoded),
		expiresAt:    now.Add(s.ttl),
	}
	e.element = s.lru.PushFront(e)
	s.items[ck] = e
	return cloneSession(e.session), nil
}

func (s *Store) Get(ownerID, sessionID string) (Session, error) {
	ownerID = strings.TrimSpace(ownerID)
	sessionID = strings.TrimSpace(sessionID)
	if ownerID == "" || sessionID == "" {
		return Session{}, ErrInvalidSession
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.nowFn()
	ck := keyFor(ownerID, sessionID)
	e, ok := s.items[ck]
	if !ok {
		return Session{}, ErrSessionNotFound
	}
	if !now.Before(e.expiresAt) {
		s.lru.Remove(e.element)
		delete(s.items, ck)
		return Session{}, ErrSessionNotFound
	}
	e.expiresAt = now.Add(s.ttl)
	s.lru.MoveToFront(e.element)
	return cloneSession(e.session), nil
}

func (s *Store) List(ownerID string) []Session {
	ownerID = strings.TrimSpace(ownerID)
	if ownerID == "" {
		return []Session{}
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.nowFn()
	s.evictExpiredLocked(now)

	out := make([]Session, 0)
	for elem := s.lru.Front(); elem != nil; elem = elem.Next() {
		e := elem.Value.(*entry)
		if e.ownerID == ownerID {
			out = append(out, cloneSession(e.session))
		}
	}
	return out
}

func (s *Store) Delete(ownerID, sessionID string) bool {
	ownerID = strings.TrimSpace(ownerID)
	sessionID = strings.TrimSpace(sessionID)
	if ownerID == "" || sessionID == "" {
		return false
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	ck := keyFor(ownerID, sessionID)
	e, ok := s.items[ck]
	if !ok {
		return false
	}
	s.lru.Remove(e.element)
	delete(s.items, ck)
	return true
}

func (s *Store) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.items)
}
