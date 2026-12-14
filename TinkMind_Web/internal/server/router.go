package server

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"log"
	"net/http"
	"path"
	"strings"
	"time"

	"github.com/gin-gonic/gin"

	"tinkmind_web/internal/apikeys"
	"tinkmind_web/internal/config"
	"tinkmind_web/internal/providers"
	"tinkmind_web/internal/proxy"
	"tinkmind_web/internal/relay"
	"tinkmind_web/internal/sandbox"
	"tinkmind_web/internal/session"
)

type SandboxExecRequest struct {
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

func NewRouter(cfg config.Config, staticFS fs.FS, sandboxOpts sandbox.Options) *gin.Engine {
	gin.SetMode(gin.ReleaseMode)
	r := gin.New()
	r.Use(gin.Recovery())
	r.Use(SecurityHeadersMiddleware())

	store := session.NewStore(cfg.SessionMaxCount, cfg.SessionTTL, cfg.SessionMaxBytes)
	relayHub := relay.NewHub(cfg.WorkerToken, cfg.WorkerHeartbeatTimeout)
	providerStore, _ := providers.NewStore(cfg.DataDir)
	apiKeyStore, apiKeyErr := apikeys.NewStore(cfg.DataDir)
	if apiKeyErr != nil {
		log.Printf("failed to initialize api key store: %v", apiKeyErr)
		apiKeyStore = nil
	}

	var sessionSecret []byte
	if cfg.AdminToken != "" {
		sum := sha256.Sum256([]byte("tinkmind-sid-v1:" + cfg.AdminToken))
		sessionSecret = sum[:]
	} else {
		sessionSecret = make([]byte, 32)
		if _, err := rand.Read(sessionSecret); err != nil {
			sum := sha256.Sum256([]byte("tinkmind-sid-ephemeral:" + session.NewAnonymousID()))
			sessionSecret = sum[:]
		}
	}
	sessionTTL := cfg.SessionTTL
	if sessionTTL <= 0 {
		sessionTTL = 24 * time.Hour
	}

	isSecureRequest := func(c *gin.Context) bool {
		return c.Request.TLS != nil || strings.EqualFold(firstCommaToken(c.GetHeader("X-Forwarded-Proto")), "https")
	}
	issueWebSessionCookie := func(c *gin.Context, ownerID string) {
		signed := SignWebSessionCookie(ownerID, sessionSecret, sessionTTL, time.Now())
		http.SetCookie(c.Writer, &http.Cookie{
			Name:     WebSessionCookieName,
			Value:    signed,
			Path:     "/",
			MaxAge:   int(sessionTTL.Seconds()),
			HttpOnly: true,
			Secure:   isSecureRequest(c),
			SameSite: http.SameSiteLaxMode,
		})
	}
	if sandboxOpts.SearchConfigFn == nil && providerStore != nil {
		sandboxOpts.SearchConfigFn = func() sandbox.SearchConfig {
			st := providerStore.GetSettings()
			return sandbox.SearchConfig{
				Engine:  st.SearchEngine,
				APIKey:  st.SearchAPIKey,
				BaseURL: st.SearchBaseURL,
			}
		}
	}
	proxySvc := proxy.NewService(cfg, sandboxOpts, relayHub, providerStore)
	rl := NewRateLimiter(cfg.RateLimitRPS, cfg.RateLimitBurst)

	// ==================== Outbound Worker WebSocket Relay ====================
	apiHost := config.NormalizeHost(cfg.APIHost)
	r.GET("/ws/worker", func(c *gin.Context) {
		if apiHost != "" && !isDedicatedAPIHost(c, apiHost) {
			abortAPIHostRequired(c, apiHost)
			return
		}
		relayHub.HandleWorkerWS(c.Writer, c.Request)
	})

	// ==================== Embedded Static Assets ====================
	serveEmbedded := func(c *gin.Context, filename string, contentType string, noCache bool) {
		clean := path.Base(strings.TrimSpace(filename))
		if clean == "" || clean == "." || clean == ".." {
			c.Status(http.StatusNotFound)
			return
		}
		data, err := fs.ReadFile(staticFS, clean)
		if err != nil {
			c.Status(http.StatusNotFound)
			return
		}
		if noCache {
			c.Header("Cache-Control", "no-cache, no-store, must-revalidate")
		} else {
			c.Header("Cache-Control", "public, max-age=3600")
		}
		c.Data(http.StatusOK, contentType, data)
	}

	r.GET("/", func(c *gin.Context) {
		if ck, err := c.Cookie(WebSessionCookieName); err != nil {
			issueWebSessionCookie(c, session.NewAnonymousID())
		} else if _, ok := VerifyWebSessionCookie(ck, sessionSecret, time.Now()); !ok {
			issueWebSessionCookie(c, session.NewAnonymousID())
		}
		serveEmbedded(c, "index.html", "text/html; charset=utf-8", true)
	})
	r.GET("/styles.css", func(c *gin.Context) {
		serveEmbedded(c, "styles.css", "text/css; charset=utf-8", true)
	})
	r.GET("/app.js", func(c *gin.Context) {
		serveEmbedded(c, "app.js", "application/javascript; charset=utf-8", true)
	})
	r.GET("/favicon.svg", func(c *gin.Context) {
		serveEmbedded(c, "tinkmind_favicon.svg", "image/svg+xml; charset=utf-8", false)
	})
	r.GET("/favicon.ico", func(c *gin.Context) {
		serveEmbedded(c, "tinkmind_favicon.ico", "image/x-icon", false)
	})
	r.GET("/assets/:name", func(c *gin.Context) {
		name := path.Base(c.Param("name"))
		if strings.EqualFold(name, "console.html") {
			c.Status(http.StatusNotFound)
			return
		}
		ct := "application/octet-stream"
		switch {
		case strings.HasSuffix(name, ".svg"):
			ct = "image/svg+xml; charset=utf-8"
		case strings.HasSuffix(name, ".ico"):
			ct = "image/x-icon"
		case strings.HasSuffix(name, ".css"):
			ct = "text/css; charset=utf-8"
		case strings.HasSuffix(name, ".js"):
			ct = "application/javascript; charset=utf-8"
		case strings.HasSuffix(name, ".html"):
			ct = "text/html; charset=utf-8"
		case strings.HasSuffix(name, ".json"):
			ct = "application/json; charset=utf-8"
		}
		serveEmbedded(c, name, ct, false)
	})

	r.GET("/vendor/*filepath", func(c *gin.Context) {
		raw := c.Param("filepath")
		if raw == "" || strings.Contains(raw, "\\") || strings.ContainsRune(raw, 0) || strings.Contains(raw, "..") {
			c.Status(http.StatusNotFound)
			return
		}
		cleaned := path.Clean("/" + raw)
		sub := strings.TrimPrefix(cleaned, "/")
		if sub == "" || sub == "." || strings.HasPrefix(sub, "..") {
			c.Status(http.StatusNotFound)
			return
		}
		embedPath := "vendor/" + sub
		data, err := fs.ReadFile(staticFS, embedPath)
		if err != nil {
			c.Status(http.StatusNotFound)
			return
		}
		ct := "application/octet-stream"
		switch strings.ToLower(path.Ext(sub)) {
		case ".js":
			ct = "application/javascript; charset=utf-8"
		case ".css":
			ct = "text/css; charset=utf-8"
		case ".woff2":
			ct = "font/woff2"
		case ".svg":
			ct = "image/svg+xml; charset=utf-8"
		case ".json":
			ct = "application/json; charset=utf-8"
		}
		c.Header("Cache-Control", "public, max-age=86400")
		c.Data(http.StatusOK, ct, data)
	})

	// ==================== API & Sandbox Routes ====================
	consolePath := config.NormalizeConsolePath(cfg.ConsolePath)
	safeAPILogger := SafeAPILoggerMiddleware(consolePath)

	api := r.Group("/")
	api.Use(rl.Middleware())
	api.Use(MaxBodyMiddleware(cfg.MaxBodyBytes))

	publicAPI := api.Group("/")
	publicAPI.Use(safeAPILogger)

	publicAPI.GET("/api/health", func(c *gin.Context) {
		h := proxySvc.CheckHealth(c.Request.Context())
		c.JSON(http.StatusOK, h)
	})

	toolsPayload := func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{
			"tools":      sandbox.BuiltinMeta(cfg.EnablePySandbox),
			"schemas":    sandbox.BuiltinSchemas(cfg.EnablePySandbox),
			"max_rounds": proxySvc.ResolveMaxToolRounds(),
		})
	}
	publicAPI.GET("/api/tools", toolsPayload)
	publicAPI.GET("/api/sandbox/tools", toolsPayload)

	publicAPI.POST("/api/sandbox/execute", func(c *gin.Context) {
		raw, err := readBoundedBody(c)
		if err != nil {
			handleBodyReadErr(c, err)
			return
		}
		var req SandboxExecRequest
		if len(raw) == 0 || !bindJSONBytes(raw, &req) || strings.TrimSpace(req.Name) == "" {
			c.JSON(http.StatusBadRequest, gin.H{"detail": "name is required"})
			return
		}
		res := sandbox.ExecuteTool(c.Request.Context(), sandboxOpts, req.Name, req.Arguments)
		c.JSON(http.StatusOK, res)
	})

	// ==================== Anonymous Short-Term Sessions ====================
	resolveOwner := func(c *gin.Context, createIfMissing bool) string {
		if hdrOwner := strings.TrimSpace(c.GetHeader("X-TinkMind-Session")); hdrOwner != "" {
			return hdrOwner
		}
		if ck, err := c.Cookie(WebSessionCookieName); err == nil {
			if owner, ok := VerifyWebSessionCookie(ck, sessionSecret, time.Now()); ok {
				return owner
			}
		}
		if createIfMissing {
			owner := session.NewAnonymousID()
			issueWebSessionCookie(c, owner)
			return owner
		}
		return ""
	}

	publicAPI.GET("/api/sessions", func(c *gin.Context) {
		owner := resolveOwner(c, true)
		c.JSON(http.StatusOK, gin.H{"sessions": store.List(owner)})
	})

	publicAPI.POST("/api/sessions", func(c *gin.Context) {
		owner := resolveOwner(c, true)
		raw, err := readBoundedBody(c)
		if err != nil {
			handleBodyReadErr(c, err)
			return
		}
		var sess session.Session
		if !bindJSONBytes(raw, &sess) {
			c.JSON(http.StatusBadRequest, gin.H{"detail": "invalid session JSON"})
			return
		}
		saved, serr := store.Upsert(owner, sess)
		if serr != nil {
			if errors.Is(serr, session.ErrSessionTooLarge) {
				c.JSON(http.StatusRequestEntityTooLarge, gin.H{"detail": serr.Error()})
				return
			}
			c.JSON(http.StatusBadRequest, gin.H{"detail": serr.Error()})
			return
		}
		c.JSON(http.StatusOK, gin.H{"session": saved})
	})

	publicAPI.GET("/api/sessions/:id", func(c *gin.Context) {
		owner := resolveOwner(c, false)
		sess, err := store.Get(owner, c.Param("id"))
		if err != nil {
			c.JSON(http.StatusNotFound, gin.H{"detail": "session not found"})
			return
		}
		c.JSON(http.StatusOK, gin.H{"session": sess})
	})

	publicAPI.DELETE("/api/sessions/:id", func(c *gin.Context) {
		owner := resolveOwner(c, false)
		deleted := store.Delete(owner, c.Param("id"))
		c.JSON(http.StatusOK, gin.H{"deleted": deleted})
	})

	// ==================== Python Backend Proxy Routes ====================
	proxyHandler := func(c *gin.Context) {
		var raw []byte
		if c.Request.Body != nil && (c.Request.Method == http.MethodPost || c.Request.Method == http.MethodPut || c.Request.Method == http.MethodPatch) {
			var err error
			raw, err = readBoundedBody(c)
			if err != nil {
				handleBodyReadErr(c, err)
				return
			}
		}
		proxySvc.ForwardHTTP(c.Writer, c.Request, raw)
	}

	publicAPI.GET("/api/system/vram", proxyHandler)
	publicAPI.POST("/api/infer/context", proxyHandler)
	publicAPI.POST("/api/infer/generate", proxyHandler)
	publicAPI.POST("/api/infer/generate/stream", proxyHandler)

	// Sole unified chat/inference/agent protocol: Open Responses
	openAI := api.Group("/")
	openAI.Use(safeAPILogger)
	openAI.Use(OpenAICORSMiddleware(apiHost))
	optionsNoContent := func(c *gin.Context) {
		c.Status(http.StatusNoContent)
	}
	openAI.OPTIONS("/v1/models", optionsNoContent)
	openAI.OPTIONS("/models", optionsNoContent)
	openAI.OPTIONS("/v1/models/:model", optionsNoContent)
	openAI.OPTIONS("/models/:model", optionsNoContent)
	openAI.OPTIONS("/v1/responses", optionsNoContent)
	openAI.OPTIONS("/responses", optionsNoContent)

	openAIAuthed := openAI.Group("/")
	openAIAuthed.Use(OpenAIKeyAuthMiddleware(apiKeyStore, sessionSecret, apiHost))

	modelsHandler := func(c *gin.Context) {
		proxySvc.HandleOpenAIModels(c.Writer, c.Request)
	}
	modelRetrieveHandler := func(c *gin.Context) {
		proxySvc.HandleOpenAIModelRetrieve(c.Writer, c.Request, c.Param("model"))
	}
	responsesHandler := func(c *gin.Context) {
		raw, err := readBoundedBody(c)
		if err != nil {
			handleBodyReadErr(c, err)
			return
		}
		proxySvc.HandleOpenResponses(c.Writer, c.Request, raw)
	}
	openAIAuthed.GET("/v1/models", modelsHandler)
	openAIAuthed.GET("/models", modelsHandler)
	openAIAuthed.GET("/v1/models/:model", modelRetrieveHandler)
	openAIAuthed.GET("/models/:model", modelRetrieveHandler)
	openAIAuthed.POST("/v1/responses", responsesHandler)
	openAIAuthed.POST("/responses", responsesHandler)

	// Gated Model-Admin endpoints (default 403 unless TINKMIND_ENABLE_MODEL_ADMIN=true or valid X-Admin-Token)
	admin := publicAPI.Group("/")
	admin.Use(ModelAdminGateMiddleware(cfg))
	admin.GET("/api/model/status", proxyHandler)
	admin.GET("/api/checkpoints", proxyHandler)
	admin.POST("/api/model/load", proxyHandler)
	admin.POST("/api/model/unload", proxyHandler)

	// Hidden High-Entropy Management Console (mounted ONLY when TINKMIND_CONSOLE_PATH is valid)
	if consolePath != "" {
		consoleGroup := api.Group(consolePath)
		serveConsoleHTML := func(c *gin.Context) {
			serveEmbedded(c, "console.html", "text/html; charset=utf-8", true)
		}
		consoleGroup.GET("", serveConsoleHTML)
		consoleGroup.GET("/", serveConsoleHTML)

		consoleGroup.POST("/api/auth", func(c *gin.Context) {
			expected := strings.TrimSpace(cfg.AdminToken)
			if expected == "" {
				c.JSON(http.StatusUnauthorized, gin.H{"detail": "admin token not configured", "error": "unauthorized"})
				return
			}
			raw, err := readBoundedBody(c)
			if err != nil {
				handleBodyReadErr(c, err)
				return
			}
			var body struct {
				Token string `json:"token"`
			}
			if !bindJSONBytes(raw, &body) || strings.TrimSpace(body.Token) == "" {
				c.JSON(http.StatusUnauthorized, gin.H{"detail": "token is required", "error": "unauthorized"})
				return
			}
			provided := strings.TrimSpace(body.Token)
			if len(provided) != len(expected) || subtle.ConstantTimeCompare([]byte(provided), []byte(expected)) != 1 {
				c.JSON(http.StatusForbidden, gin.H{"detail": "invalid admin token", "error": "forbidden"})
				return
			}
			isSecure := c.Request.TLS != nil || strings.EqualFold(c.GetHeader("X-Forwarded-Proto"), "https")
			http.SetCookie(c.Writer, &http.Cookie{
				Name:     ConsoleCookieName,
				Value:    SignConsoleCookie(expected, time.Now()),
				Path:     consolePath,
				MaxAge:   86400,
				HttpOnly: true,
				Secure:   isSecure,
				SameSite: http.SameSiteStrictMode,
			})
			c.JSON(http.StatusOK, gin.H{"authenticated": true})
		})

		consoleGroup.POST("/api/logout", func(c *gin.Context) {
			isSecure := c.Request.TLS != nil || strings.EqualFold(c.GetHeader("X-Forwarded-Proto"), "https")
			http.SetCookie(c.Writer, &http.Cookie{
				Name:     ConsoleCookieName,
				Value:    "",
				Path:     consolePath,
				MaxAge:   -1,
				HttpOnly: true,
				Secure:   isSecure,
				SameSite: http.SameSiteStrictMode,
			})
			c.JSON(http.StatusOK, gin.H{"authenticated": false})
		})

		consoleAuthed := consoleGroup.Group("/api")
		consoleAuthed.Use(ConsoleAuthMiddleware(cfg))
		consoleAuthed.GET("/session", func(c *gin.Context) {
			c.JSON(http.StatusOK, gin.H{"authenticated": true})
		})
		consoleAuthed.GET("/nodes", func(c *gin.Context) {
			nodes := relayHub.ListNodes()
			c.JSON(http.StatusOK, gin.H{
				"nodes":        nodes,
				"online_count": len(nodes),
			})
		})
		consoleAuthed.GET("/providers", func(c *gin.Context) {
			if providerStore == nil {
				c.JSON(http.StatusOK, gin.H{"providers": []providers.ProviderPublic{}})
				return
			}
			c.JSON(http.StatusOK, gin.H{"providers": providerStore.ListMasked()})
		})
		consoleAuthed.POST("/providers", func(c *gin.Context) {
			if providerStore == nil {
				c.JSON(http.StatusInternalServerError, gin.H{"detail": "provider store unavailable", "error": "store_unavailable"})
				return
			}
			raw, err := readBoundedBody(c)
			if err != nil {
				handleBodyReadErr(c, err)
				return
			}
			var input providers.ProviderInput
			if !bindJSONBytes(raw, &input) {
				c.JSON(http.StatusBadRequest, gin.H{"detail": "invalid provider JSON", "error": "invalid_request"})
				return
			}
			pub, uerr := providerStore.Upsert(input)
			if uerr != nil {
				c.JSON(http.StatusBadRequest, gin.H{"detail": uerr.Error(), "error": uerr.Error()})
				return
			}
			c.JSON(http.StatusOK, gin.H{"provider": pub})
		})
		consoleAuthed.DELETE("/providers/:id", func(c *gin.Context) {
			if providerStore == nil || !providerStore.Delete(c.Param("id")) {
				c.JSON(http.StatusNotFound, gin.H{"detail": "provider not found", "error": "not_found"})
				return
			}
			c.JSON(http.StatusOK, gin.H{"deleted": true})
		})
		consoleAuthed.POST("/providers/test", func(c *gin.Context) {
			raw, err := readBoundedBody(c)
			if err != nil {
				handleBodyReadErr(c, err)
				return
			}
			var req proxy.ProviderTestRequest
			if !bindJSONBytes(raw, &req) {
				c.JSON(http.StatusBadRequest, gin.H{"detail": "invalid provider test JSON", "error": "invalid_request"})
				return
			}
			res := proxySvc.TestProvider(c.Request.Context(), req)
			c.JSON(http.StatusOK, res)
		})
		consoleAuthed.GET("/settings", func(c *gin.Context) {
			if providerStore == nil {
				c.JSON(http.StatusOK, providers.SettingsPublic{
					SystemPrompt:        providers.DefaultSystemPrompt,
					DefaultSystemPrompt: providers.DefaultSystemPrompt,
					SearchEngine:        providers.DefaultSearchEngine,
					MaxToolRounds:       providers.DefaultMaxToolRounds,
				})
				return
			}
			c.JSON(http.StatusOK, providerStore.GetSettingsPublic())
		})
		consoleAuthed.POST("/settings", func(c *gin.Context) {
			if providerStore == nil {
				c.JSON(http.StatusInternalServerError, gin.H{"detail": "settings store unavailable", "error": "store_unavailable"})
				return
			}
			raw, err := readBoundedBody(c)
			if err != nil {
				handleBodyReadErr(c, err)
				return
			}
			var input providers.SettingsInput
			if !bindJSONBytes(raw, &input) {
				c.JSON(http.StatusBadRequest, gin.H{"detail": "invalid settings JSON", "error": "invalid_request"})
				return
			}
			saved, uerr := providerStore.UpdateSettings(input)
			if uerr != nil {
				c.JSON(http.StatusBadRequest, gin.H{"detail": uerr.Error(), "error": uerr.Error()})
				return
			}
			c.JSON(http.StatusOK, saved)
		})
		consoleAuthed.POST("/search/test", func(c *gin.Context) {
			raw, err := readBoundedBody(c)
			if err != nil {
				handleBodyReadErr(c, err)
				return
			}
			var body struct {
				Query string `json:"query"`
			}
			_ = bindJSONBytes(raw, &body)
			q := strings.TrimSpace(body.Query)
			if q == "" {
				q = "今日热点新闻"
			}
			res := sandbox.ExecuteTool(c.Request.Context(), sandboxOpts, "web_search", map[string]any{
				"query": q,
				"top_k": 3,
			})
			c.JSON(http.StatusOK, res)
		})

		consoleAuthed.GET("/keys", func(c *gin.Context) {
			if apiKeyStore == nil {
				c.JSON(http.StatusInternalServerError, gin.H{"detail": "api key store unavailable", "error": "store_unavailable"})
				return
			}
			c.JSON(http.StatusOK, gin.H{"keys": apiKeyStore.List()})
		})
		consoleAuthed.POST("/keys", func(c *gin.Context) {
			if apiKeyStore == nil {
				c.JSON(http.StatusInternalServerError, gin.H{"detail": "api key store unavailable", "error": "store_unavailable"})
				return
			}
			raw, err := readBoundedBody(c)
			if err != nil {
				handleBodyReadErr(c, err)
				return
			}
			var body struct {
				Name string `json:"name"`
			}
			if trimmed := bytes.TrimSpace(raw); len(trimmed) > 0 {
				if !bindJSONBytes(trimmed, &body) {
					c.JSON(http.StatusBadRequest, gin.H{"detail": "invalid api key JSON", "error": "invalid_request"})
					return
				}
			}
			created, cerr := apiKeyStore.Create(body.Name)
			if cerr != nil {
				c.JSON(http.StatusInternalServerError, gin.H{"detail": cerr.Error(), "error": "create_failed"})
				return
			}
			c.JSON(http.StatusOK, gin.H{"key": created})
		})
		consoleAuthed.DELETE("/keys/:id", func(c *gin.Context) {
			if apiKeyStore == nil {
				c.JSON(http.StatusInternalServerError, gin.H{"detail": "api key store unavailable", "error": "store_unavailable"})
				return
			}
			if !apiKeyStore.Delete(c.Param("id")) {
				c.JSON(http.StatusNotFound, gin.H{"detail": "api key not found", "error": "not_found"})
				return
			}
			c.JSON(http.StatusOK, gin.H{"deleted": true})
		})
	}

	return r
}

func readBoundedBody(c *gin.Context) ([]byte, error) {
	if c.Request.Body == nil {
		return nil, nil
	}
	return io.ReadAll(c.Request.Body)
}

func handleBodyReadErr(c *gin.Context, err error) {
	var maxErr *http.MaxBytesError
	if errors.As(err, &maxErr) {
		c.JSON(http.StatusRequestEntityTooLarge, gin.H{"detail": "request body exceeds 1 MiB limit"})
		return
	}
	c.JSON(http.StatusBadRequest, gin.H{"detail": err.Error()})
}

func bindJSONBytes(raw []byte, dst any) bool {
	if len(raw) == 0 {
		return false
	}
	return json.Unmarshal(raw, dst) == nil
}
