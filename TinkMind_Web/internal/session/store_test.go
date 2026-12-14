package session

import (
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"
)

func TestStoreLRUEvictionTTLAndSizeCap(t *testing.T) {
	now := time.Unix(1700000000, 0)
	store := NewStore(3, 24*time.Hour, 64*1024)
	store.SetClock(func() time.Time { return now })

	// Owner isolation
	if _, err := store.Upsert("ownerA", Session{ID: "s1", Title: "A1"}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Get("ownerB", "s1"); !errors.Is(err, ErrSessionNotFound) {
		t.Fatalf("expected owner isolation ErrSessionNotFound, got %v", err)
	}

	// LRU eviction when maxSessions=3
	if _, err := store.Upsert("ownerA", Session{ID: "s2", Title: "A2"}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Upsert("ownerA", Session{ID: "s3", Title: "A3"}); err != nil {
		t.Fatal(err)
	}
	// Touch s1 so s2 becomes least recently used
	if _, err := store.Get("ownerA", "s1"); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Upsert("ownerA", Session{ID: "s4", Title: "A4"}); err != nil {
		t.Fatal(err)
	}

	if _, err := store.Get("ownerA", "s2"); !errors.Is(err, ErrSessionNotFound) {
		t.Fatalf("expected s2 to be evicted by LRU, got %v", err)
	}
	if _, err := store.Get("ownerA", "s1"); err != nil {
		t.Fatalf("expected s1 to remain after LRU touch, got %v", err)
	}

	// 64 KiB cap
	huge := strings.Repeat("x", 65*1024)
	_, err := store.Upsert("ownerA", Session{
		ID:       "s_big",
		Title:    "Big",
		Messages: []Message{{Role: "user", Content: huge}},
	})
	if !errors.Is(err, ErrSessionTooLarge) {
		t.Fatalf("expected ErrSessionTooLarge, got %v", err)
	}

	// TTL expiration after 24h
	now = now.Add(24*time.Hour + time.Second)
	if list := store.List("ownerA"); len(list) != 0 {
		t.Fatalf("expected all sessions expired after 24h, got %d", len(list))
	}
	if store.Len() != 0 {
		t.Fatalf("expected empty store after expiration, got %d", store.Len())
	}

	// Delete check
	if _, err := store.Upsert("ownerA", Session{ID: fmt.Sprintf("s_del"), Title: "Del"}); err != nil {
		t.Fatal(err)
	}
	if !store.Delete("ownerA", "s_del") {
		t.Fatalf("expected Delete to return true")
	}
	if store.Delete("ownerA", "s_del") {
		t.Fatalf("expected second Delete to return false")
	}

	// ThinkElapsedMs persistence check
	saved, err := store.Upsert("ownerA", Session{
		ID:    "s_think",
		Title: "ThinkDur",
		Messages: []Message{
			{Role: "assistant", Content: "ok", ThinkElapsedMs: 5566},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(saved.Messages) != 1 || saved.Messages[0].ThinkElapsedMs != 5566 {
		t.Fatalf("expected ThinkElapsedMs=5566 preserved, got %+v", saved.Messages)
	}
	fetched, err := store.Get("ownerA", "s_think")
	if err != nil {
		t.Fatal(err)
	}
	if len(fetched.Messages) != 1 || fetched.Messages[0].ThinkElapsedMs != 5566 {
		t.Fatalf("expected fetched ThinkElapsedMs=5566, got %+v", fetched.Messages)
	}
}
