package sandbox

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"
)

func TestCalculatorAST(t *testing.T) {
	cases := []struct {
		expr    string
		want    any
		wantErr bool
	}{
		{"(128*64)+sqrt(256)", int64(8208), false},
		{"2 ^ 10", int64(1024), false},
		{"2 ** 3 ** 2", int64(512), false},
		{"17 // 5 + 17 % 5", int64(5), false},
		{"（3 × 4） ÷ 2", int64(6), false},
		{"factorial(5)", int64(120), false},
		{"factorial(0)", int64(1), false},
		{"min(10, 3, 7) + max(2, 9)", int64(12), false},
		{"pow(2, 5) - abs(-12)", int64(20), false},
		{"round(3.14159, 2)", 3.14, false},
		{"log10(1000) + log2(16)", int64(7), false},
		{"sin(0) + cos(0)", int64(1), false},
		{"", nil, true},
		{"2 ** 1001", nil, true},
		{"factorial(171)", nil, true},
		{"1 / 0", nil, true},
		{"__import__('os').system('id')", nil, true},
		{strings.Repeat("1+", 130) + "1", nil, true},
	}

	for _, tc := range cases {
		res := EvalCalculator(tc.expr)
		_, hasErr := res["error"]
		if tc.wantErr {
			if !hasErr {
				t.Fatalf("expr %q expected error, got %v", tc.expr, res)
			}
			continue
		}
		if hasErr {
			t.Fatalf("expr %q unexpected error: %v", tc.expr, res["error"])
		}
		if res["result"] != tc.want {
			t.Fatalf("expr %q got %v (%T), want %v (%T)", tc.expr, res["result"], res["result"], tc.want, tc.want)
		}
	}

	// Large finite results (>= 1e15) must not overflow to +Inf and must marshal cleanly to JSON
	for _, bigExpr := range []string{"factorial(170)", "2^1000", "exp(700)"} {
		res := EvalCalculator(bigExpr)
		if _, hasErr := res["error"]; hasErr {
			t.Fatalf("expr %q unexpected error: %v", bigExpr, res["error"])
		}
		v, ok := res["result"].(float64)
		if !ok || math.IsInf(v, 0) || math.IsNaN(v) {
			t.Fatalf("expr %q expected finite float64, got %v (%T)", bigExpr, res["result"], res["result"])
		}
		if _, err := json.Marshal(res); err != nil {
			t.Fatalf("expr %q JSON marshal failed: %v", bigExpr, err)
		}
	}
}

func TestCurrentTime(t *testing.T) {
	res := ToolCurrentTime("")
	if _, err := res["error"]; err {
		t.Fatalf("unexpected error: %v", res)
	}
	if !strings.Contains(res["timezone"].(string), "Asia/Shanghai") {
		t.Fatalf("unexpected timezone: %v", res["timezone"])
	}
	utc := ToolCurrentTime("UTC")
	if utc["timezone"] != "UTC" {
		t.Fatalf("expected UTC, got %v", utc["timezone"])
	}
	bad := ToolCurrentTime("Mars/Olympus_Mons")
	if _, err := bad["error"]; !err {
		t.Fatalf("expected invalid timezone error")
	}
}

func TestBuiltinToolsPruned(t *testing.T) {
	meta := BuiltinMeta(false)
	seenMeta := make(map[string]bool, len(meta))
	for _, m := range meta {
		seenMeta[m.Name] = m.Enabled
		if m.Name == "json_format" || m.Name == "text_stats" {
			t.Fatalf("pruned tool %q must not appear in BuiltinMeta", m.Name)
		}
	}
	for _, req := range []string{"web_search", "get_current_time", "calculator"} {
		if !seenMeta[req] {
			t.Fatalf("BuiltinMeta missing enabled tool %q", req)
		}
	}

	schemas := BuiltinSchemas(false)
	if len(schemas) != 3 {
		t.Fatalf("expected 3 schemas when EnablePySandbox=false, got %d (%+v)", len(schemas), schemas)
	}
	for _, s := range schemas {
		if s.Name == "json_format" || s.Name == "text_stats" {
			t.Fatalf("pruned tool %q must not appear in BuiltinSchemas", s.Name)
		}
	}

	for _, removed := range []string{"json_format", "text_stats"} {
		res := ExecuteTool(context.Background(), Options{}, removed, map[string]any{"text": "hi"})
		if res.OK {
			t.Fatalf("removed tool %q must fail ExecuteTool", removed)
		}
		errMsg, _ := res.Result["error"].(string)
		if !strings.Contains(errMsg, "未知工具") {
			t.Fatalf("removed tool %q expected unsupported error, got %v", removed, res.Result)
		}
	}
}

func TestSSRFControlAndRedirects(t *testing.T) {
	blockedTargets := []string{
		"127.0.0.1:80",
		"127.0.1.1:443",
		"169.254.169.254:80",
		"10.0.0.1:443",
		"172.16.5.4:8080",
		"192.168.1.10:80",
		"100.64.0.1:80",
		"0.0.0.0:80",
		"224.0.0.1:80",
		"[::1]:443",
		"[fe80::1]:80",
		"[fd12:3456:789a::1]:443",
		"[::ffff:127.0.0.1]:80",
		"[::ffff:169.254.169.254]:80",
	}
	for _, addr := range blockedTargets {
		err := SafeDialControl("tcp4", addr, nil)
		if !errors.Is(err, ErrSSRFBlocked) {
			t.Fatalf("expected ErrSSRFBlocked for %s, got %v", addr, err)
		}
	}

	if err := SafeDialControl("tcp4", "93.184.216.34:443", nil); err != nil {
		t.Fatalf("public IP should be allowed, got %v", err)
	}

	// Verify real TLS server on 127.0.0.1 is blocked by NewSafeHTTPClient
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	client := NewSafeHTTPClient(3 * time.Second)
	_, err := client.Get(srv.URL)
	if err == nil || !errors.Is(err, ErrSSRFBlocked) {
		t.Fatalf("expected ErrSSRFBlocked dialing loopback TLS server, got %v", err)
	}

	// Verify CheckRedirect blocks unsafe targets & redirect count > 3
	unsafeURLs := []string{
		"http://example.com/a",
		"https://127.0.0.1/admin",
		"https://169.254.169.254/latest/meta-data/",
		"https://10.0.0.1/",
		"https://[::1]/",
		"https://localhost/secret",
		"https://metadata.google.internal/",
	}
	for _, u := range unsafeURLs {
		req, _ := http.NewRequest(http.MethodGet, u, nil)
		if rerr := SafeCheckRedirect(req, []*http.Request{{}}); rerr == nil {
			t.Fatalf("expected CheckRedirect to block %s", u)
		}
	}

	pubReq, _ := http.NewRequest(http.MethodGet, "https://example.com/next", nil)
	if rerr := SafeCheckRedirect(pubReq, []*http.Request{{}, {}, {}}); !errors.Is(rerr, ErrTooManyRedirects) {
		t.Fatalf("expected ErrTooManyRedirects on 4th hop, got %v", rerr)
	}
}

func TestPythonSandboxDisabledAndASTGuard(t *testing.T) {
	res := ExecuteTool(context.Background(), Options{EnablePySandbox: false}, "python_eval", map[string]any{"code": "print(1+1)"})
	if res.OK {
		t.Fatalf("python_eval should fail when disabled by default")
	}

	badSnippets := []string{
		"import os",
		"from sys import exit",
		"open('/etc/passwd')",
		"eval('1+1')",
		"exec('x=1')",
		"x = ().__class__",
		"x._private()",
	}
	for _, code := range badSnippets {
		if err := ValidatePythonSandboxCode(code); err == nil {
			t.Fatalf("expected ValidatePythonSandboxCode to reject %q", code)
		}
	}
	if err := ValidatePythonSandboxCode("print(sum([i*i for i in range(10)]))"); err != nil {
		t.Fatalf("safe python code rejected: %v", err)
	}
}

func resolveTestPythonBin(t *testing.T) string {
	t.Helper()
	for _, cand := range []string{
		`D:\ProgramData\anaconda3\envs\mybase\python.exe`,
		"python3",
		"python",
	} {
		if strings.Contains(cand, `\`) || strings.Contains(cand, "/") {
			if _, err := os.Stat(cand); err == nil {
				return cand
			}
			continue
		}
		if p, err := exec.LookPath(cand); err == nil {
			return p
		}
	}
	t.Skip("python interpreter not available on PATH")
	return ""
}

func TestPythonSandboxMemoryLimit(t *testing.T) {
	pyBin := resolveTestPythonBin(t)
	opts := Options{EnablePySandbox: true, PythonBin: pyBin}

	okRes := ExecuteTool(context.Background(), opts, "python_eval", map[string]any{"code": "print(1 + 2)"})
	if !okRes.OK {
		t.Fatalf("expected python_eval print(1 + 2) to succeed, got %v", okRes.Result)
	}
	if stdout, _ := okRes.Result["stdout"].(string); strings.TrimSpace(stdout) != "3" {
		t.Fatalf("expected stdout '3', got %q", stdout)
	}

	memRes := ExecuteTool(context.Background(), opts, "python_eval", map[string]any{"code": "x = [0] * (50 * 1024 * 1024)\nprint(len(x))"})
	if memRes.OK {
		t.Fatalf("expected large allocation to fail 64 MiB memory limit, got %v", memRes.Result)
	}
}

func TestDDGLiteUnwrapAndParsing(t *testing.T) {
	got := unwrapDDGURL("//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.sohu.com%2Fa%2F123&amp;rut=abc")
	if got != "https://www.sohu.com/a/123" {
		t.Fatalf("unexpected unwrapped URL: %q", got)
	}
	if d := formatPubDateShort("Tue, 22 Sep 2026 07:00:00 GMT"); d != "2026-09-22" {
		t.Fatalf("unexpected pubdate: %q", d)
	}
	sampleHTML := `<a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fnews" class='result-link'>测试新闻标题</a><td class='result-snippet'>这是摘要内容</td>`
	links := reDDGLiteAnchor.FindAllStringSubmatch(sampleHTML, 5)
	snips := reDDGLiteSnip.FindAllStringSubmatch(sampleHTML, 5)
	if len(links) != 1 || len(snips) != 1 {
		t.Fatalf("expected 1 link and 1 snip, got %d / %d", len(links), len(snips))
	}
	hm := reHrefAttr.FindStringSubmatch(links[0][1])
	if len(hm) < 2 || unwrapDDGURL(hm[1]) != "https://example.com/news" {
		t.Fatalf("href extraction failed: %v", hm)
	}
}

type stubRoundTripFunc func(*http.Request) (*http.Response, error)

func (f stubRoundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestWebSearchHTTP202RateLimitReported(t *testing.T) {
	client := &http.Client{
		Transport: stubRoundTripFunc(func(r *http.Request) (*http.Response, error) {
			u := r.URL.String()
			if strings.Contains(u, "duckduckgo.com") {
				return &http.Response{
					StatusCode: http.StatusAccepted,
					Header:     http.Header{"Content-Type": {"text/html"}},
					Body:       io.NopCloser(strings.NewReader("<html>bot challenge</html>")),
					Request:    r,
				}, nil
			}
			if strings.Contains(u, "news.google.com") {
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"application/xml"}},
					Body:       io.NopCloser(strings.NewReader("<rss><channel></channel></rss>")),
					Request:    r,
				}, nil
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"query":{"search":[]}}`)),
				Request:    r,
			}, nil
		}),
	}
	res := ToolWebSearchWithConfig(context.Background(), client, "tinkmind", 3, SearchConfig{})
	msg, _ := res["message"].(string)
	if !strings.Contains(msg, "202") {
		t.Fatalf("expected HTTP 202 rate-limit to be reported in message, got %+v", res)
	}
}
