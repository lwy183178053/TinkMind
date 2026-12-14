package server

import (
	"crypto/hmac"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"log"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/gin-gonic/gin"

	"tinkmind_web/internal/apikeys"
	"tinkmind_web/internal/config"
)

func SecurityHeadersMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		c.Header("X-Content-Type-Options", "nosniff")
		c.Header("X-Frame-Options", "DENY")
		c.Header("Referrer-Policy", "strict-origin-when-cross-origin")
		c.Header("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
		c.Next()
	}
}

func MaxBodyMiddleware(maxBytes int64) gin.HandlerFunc {
	return func(c *gin.Context) {
		if c.Request.Body != nil && (c.Request.Method == http.MethodPost || c.Request.Method == http.MethodPut || c.Request.Method == http.MethodPatch) {
			c.Request.Body = http.MaxBytesReader(c.Writer, c.Request.Body, maxBytes)
		}
		c.Next()
	}
}

type bucket struct {
	tokens     float64
	lastRefill time.Time
}

type RateLimiter struct {
	mu      sync.Mutex
	rps     float64
	burst   float64
	maxIPs  int
	buckets map[string]*bucket
}

func NewRateLimiter(rps float64, burst int) *RateLimiter {
	if rps <= 0 {
		rps = 20
	}
	if burst <= 0 {
		burst = 40
	}
	return &RateLimiter{
		rps:     rps,
		burst:   float64(burst),
		maxIPs:  4096,
		buckets: make(map[string]*bucket),
	}
}

func (rl *RateLimiter) Allow(ip string, now time.Time) bool {
	rl.mu.Lock()
	defer rl.mu.Unlock()

	b, ok := rl.buckets[ip]
	if !ok {
		if len(rl.buckets) >= rl.maxIPs {
			for k, v := range rl.buckets {
				if now.Sub(v.lastRefill) > 5*time.Minute {
					delete(rl.buckets, k)
				}
			}
			if len(rl.buckets) >= rl.maxIPs {
				for k := range rl.buckets {
					delete(rl.buckets, k)
					break
				}
			}
		}
		rl.buckets[ip] = &bucket{
			tokens:     rl.burst - 1,
			lastRefill: now,
		}
		return true
	}

	elapsed := now.Sub(b.lastRefill).Seconds()
	if elapsed > 0 {
		b.tokens += elapsed * rl.rps
		if b.tokens > rl.burst {
			b.tokens = rl.burst
		}
		b.lastRefill = now
	}
	if b.tokens < 1.0 {
		return false
	}
	b.tokens -= 1.0
	return true
}

func (rl *RateLimiter) Middleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		ip := c.ClientIP()
		if !rl.Allow(ip, time.Now()) {
			c.AbortWithStatusJSON(http.StatusTooManyRequests, gin.H{
				"detail": "rate limit exceeded, please slow down",
				"error":  "rate limit exceeded",
			})
			return
		}
		c.Next()
	}
}

func ModelAdminGateMiddleware(cfg config.Config) gin.HandlerFunc {
	return func(c *gin.Context) {
		if cfg.EnableModelAdmin {
			c.Next()
			return
		}
		provided := c.GetHeader("X-Admin-Token")
		if cfg.AdminToken != "" && provided != "" &&
			len(provided) == len(cfg.AdminToken) &&
			subtle.ConstantTimeCompare([]byte(provided), []byte(cfg.AdminToken)) == 1 {
			c.Next()
			return
		}
		c.AbortWithStatusJSON(http.StatusForbidden, gin.H{
			"detail": "model admin endpoints are disabled in public mode",
			"error":  "forbidden",
		})
	}
}

const (
	ConsoleCookieName = "tinkmind_console"
	consoleCookieTTL  = 24 * time.Hour
)

func consoleCookieKey(adminToken string) []byte {
	sum := sha256.Sum256([]byte("tinkmind-console-v1:" + adminToken))
	return sum[:]
}

func SignConsoleCookie(adminToken string, now time.Time) string {
	token := strings.TrimSpace(adminToken)
	if token == "" {
		return ""
	}
	exp := now.Add(consoleCookieTTL).Unix()
	payload := "v1." + strconv.FormatInt(exp, 16)
	mac := hmac.New(sha256.New, consoleCookieKey(token))
	_, _ = mac.Write([]byte(payload))
	return payload + "." + hex.EncodeToString(mac.Sum(nil))
}

func VerifyConsoleCookie(adminToken, cookieVal string, now time.Time) bool {
	token := strings.TrimSpace(adminToken)
	val := strings.TrimSpace(cookieVal)
	if token == "" || val == "" {
		return false
	}
	parts := strings.Split(val, ".")
	if len(parts) != 3 || parts[0] != "v1" {
		return false
	}
	exp, err := strconv.ParseInt(parts[1], 16, 64)
	if err != nil || now.Unix() > exp {
		return false
	}
	gotSig, err := hex.DecodeString(parts[2])
	if err != nil || len(gotSig) != sha256.Size {
		return false
	}
	payload := parts[0] + "." + parts[1]
	mac := hmac.New(sha256.New, consoleCookieKey(token))
	_, _ = mac.Write([]byte(payload))
	expectedSig := mac.Sum(nil)
	return hmac.Equal(gotSig, expectedSig)
}

func ConsoleAuthMiddleware(cfg config.Config) gin.HandlerFunc {
	return func(c *gin.Context) {
		expected := strings.TrimSpace(cfg.AdminToken)
		if expected == "" {
			c.AbortWithStatusJSON(http.StatusUnauthorized, gin.H{
				"detail": "admin token not configured",
				"error":  "unauthorized",
			})
			return
		}

		hdr := strings.TrimSpace(c.GetHeader("X-Admin-Token"))
		cookieVal, _ := c.Cookie(ConsoleCookieName)
		cookieVal = strings.TrimSpace(cookieVal)

		if hdr == "" && cookieVal == "" {
			c.AbortWithStatusJSON(http.StatusUnauthorized, gin.H{
				"detail": "authentication required",
				"error":  "unauthorized",
			})
			return
		}

		if hdr != "" && len(hdr) == len(expected) && subtle.ConstantTimeCompare([]byte(hdr), []byte(expected)) == 1 {
			c.Next()
			return
		}
		if cookieVal != "" && VerifyConsoleCookie(expected, cookieVal, time.Now()) {
			c.Next()
			return
		}

		c.AbortWithStatusJSON(http.StatusForbidden, gin.H{
			"detail": "invalid credentials",
			"error":  "forbidden",
		})
	}
}

const WebSessionCookieName = "tinkmind_sid"

func firstCommaToken(raw string) string {
	s := strings.TrimSpace(raw)
	if idx := strings.IndexByte(s, ','); idx >= 0 {
		s = s[:idx]
	}
	return strings.TrimSpace(s)
}

func SignWebSessionCookie(ownerID string, secret []byte, ttl time.Duration, now time.Time) string {
	owner := strings.TrimSpace(ownerID)
	if owner == "" || strings.Contains(owner, ".") || len(secret) == 0 {
		return ""
	}
	if ttl <= 0 {
		ttl = 24 * time.Hour
	}
	exp := now.Add(ttl).Unix()
	payload := "v1." + owner + "." + strconv.FormatInt(exp, 16)
	mac := hmac.New(sha256.New, secret)
	_, _ = mac.Write([]byte(payload))
	return payload + "." + hex.EncodeToString(mac.Sum(nil))
}

func VerifyWebSessionCookie(cookieVal string, secret []byte, now time.Time) (string, bool) {
	val := strings.TrimSpace(cookieVal)
	if val == "" || len(secret) == 0 {
		return "", false
	}
	parts := strings.Split(val, ".")
	if len(parts) != 4 || parts[0] != "v1" {
		return "", false
	}
	ownerID := strings.TrimSpace(parts[1])
	if ownerID == "" {
		return "", false
	}
	exp, err := strconv.ParseInt(parts[2], 16, 64)
	if err != nil || now.Unix() > exp {
		return "", false
	}
	gotSig, err := hex.DecodeString(parts[3])
	if err != nil || len(gotSig) != sha256.Size {
		return "", false
	}
	payload := parts[0] + "." + parts[1] + "." + parts[2]
	mac := hmac.New(sha256.New, secret)
	_, _ = mac.Write([]byte(payload))
	expectedSig := mac.Sum(nil)
	if !hmac.Equal(gotSig, expectedSig) {
		return "", false
	}
	return ownerID, true
}

func stripHostPort(h string) string {
	h = strings.TrimSpace(strings.ToLower(h))
	if h == "" {
		return ""
	}
	if hostOnly, _, err := net.SplitHostPort(h); err == nil {
		return strings.TrimSpace(strings.ToLower(hostOnly))
	}
	return h
}

func resolveRequestHost(c *gin.Context) string {
	host := firstCommaToken(c.GetHeader("X-Forwarded-Host"))
	if host == "" && c.Request != nil {
		host = strings.TrimSpace(c.Request.Host)
	}
	return host
}

func isDedicatedAPIHost(c *gin.Context, apiHost string) bool {
	norm := stripHostPort(apiHost)
	if norm == "" {
		return true
	}
	return stripHostPort(resolveRequestHost(c)) == norm
}

func abortAPIHostRequired(c *gin.Context, apiHost string) {
	norm := stripHostPort(apiHost)
	writeGatewayOpenAIError(
		c.Writer,
		http.StatusNotFound,
		"External API access is only available on https://"+norm,
		"invalid_request_error",
		"api_host_required",
	)
	c.Abort()
}

func OpenAICORSMiddleware(apiHost string) gin.HandlerFunc {
	normAPIHost := stripHostPort(apiHost)
	return func(c *gin.Context) {
		if normAPIHost != "" && !isDedicatedAPIHost(c, normAPIHost) {
			if c.Request.Method == http.MethodOptions {
				abortAPIHostRequired(c, normAPIHost)
				return
			}
			c.Next()
			return
		}
		c.Header("Access-Control-Allow-Origin", "*")
		c.Header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		c.Header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key, OpenAI-Beta, Accept")
		c.Header("Access-Control-Max-Age", "86400")
		if c.Request.Method == http.MethodOptions {
			c.AbortWithStatus(http.StatusNoContent)
			return
		}
		c.Next()
	}
}

func SafeAPILoggerMiddleware(consolePath string) gin.HandlerFunc {
	cleanConsole := strings.TrimRight(strings.TrimSpace(consolePath), "/")
	return func(c *gin.Context) {
		reqPath := ""
		if c.Request != nil && c.Request.URL != nil {
			reqPath = c.Request.URL.Path
		}
		if cleanConsole != "" && (reqPath == cleanConsole || strings.HasPrefix(reqPath, cleanConsole+"/")) {
			c.Next()
			return
		}
		start := time.Now()
		c.Next()
		latency := time.Since(start).Round(time.Microsecond)
		log.Printf("[api] %s %s %d %s", c.Request.Method, reqPath, c.Writer.Status(), latency)
	}
}

func writeGatewayOpenAIError(w http.ResponseWriter, status int, msg, errType, code string) {
	if errType == "" {
		errType = "server_error"
	}
	errObj := map[string]any{
		"message": msg,
		"type":    errType,
	}
	if code != "" {
		errObj["code"] = code
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": errObj})
}

func abortOpenAIUnauthorized(c *gin.Context, msg string) {
	c.Header("WWW-Authenticate", "Bearer")
	writeGatewayOpenAIError(c.Writer, http.StatusUnauthorized, msg, "invalid_request_error", "invalid_api_key")
	c.Abort()
}

func matchesOriginSchemeHost(rawURL, expectedScheme, expectedHost string) bool {
	if strings.TrimSpace(rawURL) == "" || expectedHost == "" {
		return false
	}
	u, err := url.Parse(strings.TrimSpace(rawURL))
	if err != nil || u.Scheme == "" || u.Host == "" {
		return false
	}
	return strings.EqualFold(u.Scheme, expectedScheme) && strings.EqualFold(u.Host, expectedHost)
}

func verifySameOriginWebSession(c *gin.Context, sessionSecret []byte) (bool, string) {
	sidCookie, err := c.Cookie(WebSessionCookieName)
	if err != nil {
		return false, "API key required"
	}
	if _, ok := VerifyWebSessionCookie(sidCookie, sessionSecret, time.Now()); !ok {
		return false, "invalid web session"
	}

	secFetchSite := strings.TrimSpace(c.GetHeader("Sec-Fetch-Site"))
	if secFetchSite != "" && !strings.EqualFold(secFetchSite, "same-origin") {
		return false, "cross-site web session rejected"
	}

	expectedHost := resolveRequestHost(c)
	expectedScheme := "http"
	if c.Request.TLS != nil || strings.EqualFold(firstCommaToken(c.GetHeader("X-Forwarded-Proto")), "https") {
		expectedScheme = "https"
	}

	origin := strings.TrimSpace(c.GetHeader("Origin"))
	if origin != "" && !matchesOriginSchemeHost(origin, expectedScheme, expectedHost) {
		return false, "cross-origin web session rejected"
	}

	sameOrigin := strings.EqualFold(secFetchSite, "same-origin") ||
		(origin != "" && matchesOriginSchemeHost(origin, expectedScheme, expectedHost))
	if !sameOrigin && c.Request.Method == http.MethodGet {
		ref := strings.TrimSpace(c.GetHeader("Referer"))
		if matchesOriginSchemeHost(ref, expectedScheme, expectedHost) {
			sameOrigin = true
		}
	}
	if sameOrigin {
		return true, ""
	}
	return false, "API key required"
}

func OpenAIKeyAuthMiddleware(apiKeyStore *apikeys.Store, sessionSecret []byte, apiHost string) gin.HandlerFunc {
	normAPIHost := stripHostPort(apiHost)
	return func(c *gin.Context) {
		if apiKeyStore == nil {
			writeGatewayOpenAIError(c.Writer, http.StatusServiceUnavailable, "API key store is unavailable", "server_error", "api_key_store_unavailable")
			c.Abort()
			return
		}

		authHdr := strings.TrimSpace(c.GetHeader("Authorization"))
		xAPIKey := strings.TrimSpace(c.GetHeader("X-API-Key"))

		// When a dedicated API host (e.g. api.tinkmind.com) is configured:
		// - Non-API hosts (e.g. www.tinkmind.com) reject ALL external API calls (even with valid keys)
		//   and ONLY allow same-origin browser web chat POST /v1/responses via signed HttpOnly cookie.
		// - The dedicated API host ONLY accepts valid API keys (never web session cookies).
		if normAPIHost != "" {
			if !isDedicatedAPIHost(c, normAPIHost) {
				if authHdr == "" && xAPIKey == "" && c.Request.Method == http.MethodPost && c.Request.URL.Path == "/v1/responses" {
					if ok, _ := verifySameOriginWebSession(c, sessionSecret); ok {
						c.Next()
						return
					}
				}
				abortAPIHostRequired(c, normAPIHost)
				return
			}
			if authHdr == "" && xAPIKey == "" {
				abortOpenAIUnauthorized(c, "API key required")
				return
			}
		}

		if authHdr != "" {
			if len(authHdr) < 7 || !strings.EqualFold(authHdr[:7], "Bearer ") {
				abortOpenAIUnauthorized(c, "invalid authorization header")
				return
			}
			token := strings.TrimSpace(authHdr[7:])
			if _, ok := apiKeyStore.Verify(token); !ok {
				abortOpenAIUnauthorized(c, "invalid API key")
				return
			}
		}

		if xAPIKey != "" {
			if _, ok := apiKeyStore.Verify(xAPIKey); !ok {
				abortOpenAIUnauthorized(c, "invalid API key")
				return
			}
		}

		if authHdr != "" || xAPIKey != "" {
			c.Next()
			return
		}

		if ok, reason := verifySameOriginWebSession(c, sessionSecret); ok {
			c.Next()
			return
		} else {
			abortOpenAIUnauthorized(c, reason)
			return
		}
	}
}
