package server

import (
	"crypto/hmac"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/gin-gonic/gin"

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

func AdminTokenGateMiddleware(cfg config.Config) gin.HandlerFunc {
	return func(c *gin.Context) {
		expected := strings.TrimSpace(cfg.AdminToken)
		provided := strings.TrimSpace(c.GetHeader("X-Admin-Token"))
		if expected == "" || provided == "" {
			c.AbortWithStatusJSON(http.StatusUnauthorized, gin.H{
				"detail": "admin token required",
				"error":  "unauthorized",
			})
			return
		}
		if len(provided) != len(expected) || subtle.ConstantTimeCompare([]byte(provided), []byte(expected)) != 1 {
			c.AbortWithStatusJSON(http.StatusForbidden, gin.H{
				"detail": "invalid admin token",
				"error":  "forbidden",
			})
			return
		}
		c.Next()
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
