package main

import (
	"context"
	"embed"
	"errors"
	"io/fs"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"tinkmind_web/internal/config"
	"tinkmind_web/internal/sandbox"
	"tinkmind_web/internal/server"
)

//go:embed static/*
var embeddedStatic embed.FS

func main() {
	cfg := config.Load()

	staticSub, err := fs.Sub(embeddedStatic, "static")
	if err != nil {
		log.Fatalf("failed to load embedded static assets: %v", err)
	}

	sandboxOpts := sandbox.Options{
		EnablePySandbox: cfg.EnablePySandbox,
		PythonBin:       cfg.PythonBin,
		HTTPClient:      sandbox.NewSafeHTTPClient(7 * time.Second),
	}

	router := server.NewRouter(cfg, staticSub, sandboxOpts)

	srv := &http.Server{
		Addr:              cfg.ListenAddr,
		Handler:           router,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	go func() {
		log.Printf("TinkMind_Web listening on http://%s (model=%s, model_admin=%v, py_sandbox=%v)",
			cfg.ListenAddr, cfg.ModelName, cfg.EnableModelAdmin, cfg.EnablePySandbox)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatalf("http server error: %v", err)
		}
	}()

	stopCh := make(chan os.Signal, 1)
	signal.Notify(stopCh, os.Interrupt, syscall.SIGTERM)
	<-stopCh

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
}
