package sandbox

import (
	"bytes"
	"context"
	"encoding/json"
	"encoding/xml"
	"errors"
	"fmt"
	"html"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
)

const (
	MaxHTTPBodyBytes = 512 * 1024
)

type ToolMeta struct {
	Name        string `json:"name"`
	Label       string `json:"label"`
	Description string `json:"description"`
	Enabled     bool   `json:"enabled"`
}

type ToolSchema struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

type SearchConfig struct {
	Engine  string
	APIKey  string
	BaseURL string
}

type Options struct {
	EnablePySandbox bool
	PythonBin       string
	HTTPClient      *http.Client
	SearchConfigFn  func() SearchConfig
}

func BuiltinMeta(enablePy bool) []ToolMeta {
	items := []ToolMeta{
		{Name: "web_search", Label: "联网搜索", Description: "实时联网检索新闻、百科与公开事实（含 SSRF 隔离）", Enabled: true},
		{Name: "get_current_time", Label: "当前时间", Description: "获取精确日期、时间、星期与 IANA 时区", Enabled: true},
		{Name: "calculator", Label: "科学计算", Description: "纯 Go 安全数学 AST 沙箱计算（零 eval）", Enabled: true},
		{Name: "python_eval", Label: "Python 沙箱", Description: "受限 AST 白名单纯运算沙箱（默认关闭，仅本地显式开启）", Enabled: enablePy},
	}
	return items
}

func BuiltinSchemas(enablePy bool) []ToolSchema {
	schemas := []ToolSchema{
		{
			Name:        "web_search",
			Description: "实时联网搜索。遇不确定事实、最新资讯、天气或需查证信息时调用。",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query": map[string]any{"type": "string", "description": "搜索关键词"},
					"top_k": map[string]any{"type": "integer", "description": "返回条数（1-8，默认 5）"},
				},
				"required": []string{"query"},
			},
		},
		{
			Name:        "get_current_time",
			Description: "获取当前精确日期、时间与星期。",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"timezone": map[string]any{"type": "string", "description": "IANA 时区，默认 Asia/Shanghai"},
				},
				"required": []string{},
			},
		},
		{
			Name:        "calculator",
			Description: "精确数学与科学计算（支持四则、幂次、sqrt/sin/cos/log/factorial 等）。",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"expression": map[string]any{"type": "string", "description": "数学表达式，如 (128*64)+sqrt(256)"},
				},
				"required": []string{"expression"},
			},
		},
	}
	if enablePy {
		schemas = append(schemas, ToolSchema{
			Name:        "python_eval",
			Description: "在受限 AST 白名单与隔离临时目录中执行短 Python 数值/字符串脚本。",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"code": map[string]any{"type": "string", "description": "受限 Python 代码"},
				},
				"required": []string{"code"},
			},
		})
	}
	return schemas
}

type ExecResult struct {
	Name       string         `json:"name"`
	Arguments  map[string]any `json:"arguments"`
	Result     map[string]any `json:"result"`
	OK         bool           `json:"ok"`
	DurationMs float64        `json:"duration_ms"`
}

func ExecuteTool(ctx context.Context, opts Options, name string, args map[string]any) ExecResult {
	start := time.Now()
	if args == nil {
		args = map[string]any{}
	}
	var out map[string]any
	switch strings.TrimSpace(name) {
	case "calculator":
		expr := strArg(args, "expression")
		if expr == "" {
			expr = strArg(args, "expr")
		}
		out = EvalCalculator(expr)
	case "get_current_time":
		out = ToolCurrentTime(strArg(args, "timezone"))
	case "web_search":
		topK := intArg(args, "top_k", 5)
		client := opts.HTTPClient
		if client == nil {
			client = NewSafeHTTPClient(9 * time.Second)
		}
		var scfg SearchConfig
		if opts.SearchConfigFn != nil {
			scfg = opts.SearchConfigFn()
		}
		out = ToolWebSearchWithConfig(ctx, client, strArg(args, "query"), topK, scfg)
	case "python_eval":
		if !opts.EnablePySandbox {
			out = map[string]any{"error": "python_eval sandbox is disabled (set TINKMIND_ENABLE_PY_SANDBOX=true to opt in)"}
		} else {
			out = ToolPythonEval(ctx, opts.PythonBin, strArg(args, "code"))
		}
	default:
		out = map[string]any{"error": fmt.Sprintf("未知工具: %s", name)}
	}
	_, hasErr := out["error"]
	durMs := float64(time.Since(start).Microseconds()) / 1000.0
	return ExecResult{
		Name:       name,
		Arguments:  args,
		Result:     out,
		OK:         !hasErr,
		DurationMs: float64(int64(durMs*100)) / 100,
	}
}

func strArg(args map[string]any, key string) string {
	v, ok := args[key]
	if !ok || v == nil {
		return ""
	}
	if s, ok := v.(string); ok {
		return s
	}
	return fmt.Sprintf("%v", v)
}

func intArg(args map[string]any, key string, def int) int {
	v, ok := args[key]
	if !ok || v == nil {
		return def
	}
	switch n := v.(type) {
	case int:
		return n
	case int64:
		return int(n)
	case float64:
		return int(n)
	case json.Number:
		if iv, err := n.Int64(); err == nil {
			return int(iv)
		}
	}
	return def
}

// ==================== Tool: get_current_time ====================

var (
	weekdaysZH = [7]string{"星期日", "星期一", "星期二", "星期三", "星期四", "星期五", "星期六"}
	weekdaysEN = [7]string{"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"}
)

func ToolCurrentTime(tzName string) map[string]any {
	reqTZ := strings.TrimSpace(tzName)
	if reqTZ == "" {
		reqTZ = "Asia/Shanghai"
	}
	resolved := reqTZ
	loc, err := time.LoadLocation(reqTZ)
	if err != nil {
		low := strings.ToLower(reqTZ)
		switch low {
		case "asia/shanghai", "asia/beijing", "cst", "utc+8", "beijing":
			loc = time.FixedZone("Asia/Shanghai", 8*3600)
			resolved = "Asia/Shanghai (UTC+08:00)"
		case "utc":
			loc = time.UTC
			resolved = "UTC"
		default:
			return map[string]any{"error": fmt.Sprintf("invalid timezone: %s", reqTZ)}
		}
	}
	now := time.Now().In(loc)
	wd := int(now.Weekday())
	return map[string]any{
		"timezone":       resolved,
		"datetime":       now.Format("2006-01-02 15:04:05"),
		"date":           now.Format("2006-01-02"),
		"time":           now.Format("15:04:05"),
		"weekday":        fmt.Sprintf("%s (%s)", weekdaysZH[wd], weekdaysEN[wd]),
		"unix_timestamp": now.Unix(),
	}
}

// ==================== Tool: web_search (SSRF-Safe) ====================

const (
	browserUA   = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
	wikiBotUA   = "TinkMindBot/1.0 (https://www.tinkmind.com)"
)

var (
	reHasCJK       = regexp.MustCompile(`[\p{Han}]`)
	reHTMLTags     = regexp.MustCompile(`<[^>]+>`)
	reSpaces       = regexp.MustCompile(`\s+`)
	reDDGLiteAnchor = regexp.MustCompile(`(?is)<a\b([^>]*\bclass=['"][^'"]*result-link[^'"]*['"][^>]*)>(.*?)</a>`)
	reHrefAttr     = regexp.MustCompile(`(?is)\bhref=['"]([^'"]+)['"]`)
	reDDGLiteSnip  = regexp.MustCompile(`(?is)<td\b[^>]*\bclass=['"][^'"]*result-snippet[^'"]*['"][^>]*>(.*?)</td>`)
)

type SearchHit struct {
	Title   string `json:"title"`
	Snippet string `json:"snippet"`
	URL     string `json:"url"`
}

func cleanSnippet(s string, maxRunes int) string {
	noTags := reHTMLTags.ReplaceAllString(s, " ")
	unesc := html.UnescapeString(noTags)
	collapsed := strings.TrimSpace(reSpaces.ReplaceAllString(unesc, " "))
	runes := []rune(collapsed)
	if len(runes) > maxRunes {
		return string(runes[:maxRunes]) + "…"
	}
	return collapsed
}

func unwrapDDGURL(raw string) string {
	u := strings.TrimSpace(html.UnescapeString(raw))
	if strings.HasPrefix(u, "//") {
		u = "https:" + u
	}
	if parsed, err := url.Parse(u); err == nil {
		if uddg := strings.TrimSpace(parsed.Query().Get("uddg")); uddg != "" {
			return uddg
		}
	}
	return u
}

func formatPubDateShort(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	for _, layout := range []string{time.RFC1123Z, time.RFC1123, time.RFC822Z, time.RFC822, time.RFC3339} {
		if t, err := time.Parse(layout, s); err == nil {
			return t.Format("2006-01-02")
		}
	}
	return ""
}

func safeReadGet(ctx context.Context, client *http.Client, targetURL string, headers map[string]string) ([]byte, error) {
	if err := ValidateTargetURL(targetURL); err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", browserUA)
	req.Header.Set("Accept-Language", "zh-CN,zh;q=0.9,en;q=0.8")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusAccepted {
		return nil, fmt.Errorf("upstream status 202 (rate-limited)")
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("upstream status %d", resp.StatusCode)
	}
	return io.ReadAll(io.LimitReader(resp.Body, MaxHTTPBodyBytes))
}

func safeReadPostJSON(ctx context.Context, client *http.Client, targetURL string, payload any, headers map[string]string) ([]byte, error) {
	if err := ValidateTargetURL(targetURL); err != nil {
		return nil, err
	}
	bodyBytes, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, targetURL, bytes.NewReader(bodyBytes))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	req.Header.Set("User-Agent", wikiBotUA)
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, MaxHTTPBodyBytes))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("upstream status %d: %s", resp.StatusCode, cleanSnippet(string(raw), 160))
	}
	return raw, nil
}

func searchWikipedia(ctx context.Context, client *http.Client, query string, topK int) ([]SearchHit, error) {
	lang := "en"
	if reHasCJK.MatchString(query) {
		lang = "zh"
	}
	qs := url.Values{}
	qs.Set("action", "query")
	qs.Set("list", "search")
	qs.Set("srsearch", query)
	qs.Set("srlimit", fmt.Sprintf("%d", topK))
	qs.Set("format", "json")
	qs.Set("utf8", "1")
	target := fmt.Sprintf("https://%s.wikipedia.org/w/api.php?%s", lang, qs.Encode())
	raw, err := safeReadGet(ctx, client, target, map[string]string{"User-Agent": wikiBotUA})
	if err != nil {
		return nil, err
	}
	var payload struct {
		Query struct {
			Search []struct {
				Title   string `json:"title"`
				Snippet string `json:"snippet"`
			} `json:"search"`
		} `json:"query"`
	}
	if err := json.Unmarshal(raw, &payload); err != nil {
		return nil, err
	}
	hits := make([]SearchHit, 0, topK)
	for _, h := range payload.Query.Search {
		if len(hits) >= topK {
			break
		}
		title := strings.TrimSpace(h.Title)
		if title == "" {
			continue
		}
		hits = append(hits, SearchHit{
			Title:   title,
			Snippet: cleanSnippet(h.Snippet, 320),
			URL:     fmt.Sprintf("https://%s.wikipedia.org/wiki/%s", lang, url.PathEscape(strings.ReplaceAll(title, " ", "_"))),
		})
	}
	return hits, nil
}

func searchDDGLite(ctx context.Context, client *http.Client, query string, topK int) ([]SearchHit, error) {
	target := fmt.Sprintf("https://lite.duckduckgo.com/lite/?q=%s", url.QueryEscape(query))
	raw, err := safeReadGet(ctx, client, target, nil)
	if err != nil {
		return nil, err
	}
	body := string(raw)
	linkMatches := reDDGLiteAnchor.FindAllStringSubmatch(body, topK+2)
	snipMatches := reDDGLiteSnip.FindAllStringSubmatch(body, topK+2)
	hits := make([]SearchHit, 0, len(linkMatches))
	for i, lm := range linkMatches {
		if len(hits) >= topK {
			break
		}
		title := cleanSnippet(lm[2], 180)
		if title == "" {
			continue
		}
		href := ""
		if hm := reHrefAttr.FindStringSubmatch(lm[1]); len(hm) > 1 {
			href = unwrapDDGURL(hm[1])
		}
		snip := ""
		if i < len(snipMatches) {
			snip = cleanSnippet(snipMatches[i][1], 360)
		}
		hits = append(hits, SearchHit{
			Title:   title,
			Snippet: snip,
			URL:     href,
		})
	}
	return hits, nil
}

func searchGoogleNewsRSS(ctx context.Context, client *http.Client, query string, topK int) ([]SearchHit, error) {
	qs := url.Values{}
	qs.Set("q", query)
	if reHasCJK.MatchString(query) {
		qs.Set("hl", "zh-CN")
		qs.Set("gl", "CN")
		qs.Set("ceid", "CN:zh-Hans")
	} else {
		qs.Set("hl", "en-US")
		qs.Set("gl", "US")
		qs.Set("ceid", "US:en")
	}
	target := "https://news.google.com/rss/search?" + qs.Encode()
	raw, err := safeReadGet(ctx, client, target, nil)
	if err != nil {
		return nil, err
	}
	var rss struct {
		Channel struct {
			Items []struct {
				Title       string `xml:"title"`
				Description string `xml:"description"`
				Link        string `xml:"link"`
				PubDate     string `xml:"pubDate"`
				Source      string `xml:"source"`
			} `xml:"item"`
		} `xml:"channel"`
	}
	if err := xml.Unmarshal(raw, &rss); err != nil {
		return nil, err
	}
	hits := make([]SearchHit, 0, topK)
	for _, it := range rss.Channel.Items {
		if len(hits) >= topK {
			break
		}
		title := cleanSnippet(it.Title, 180)
		if title == "" {
			continue
		}
		dateTag := formatPubDateShort(it.PubDate)
		src := strings.TrimSpace(it.Source)
		desc := cleanSnippet(it.Description, 280)
		var parts []string
		if dateTag != "" {
			parts = append(parts, "["+dateTag+"]")
		}
		if src != "" {
			parts = append(parts, src)
		}
		if desc != "" && !strings.EqualFold(desc, title) {
			parts = append(parts, desc)
		}
		snip := strings.Join(parts, " · ")
		if snip == "" {
			snip = title
		}
		hits = append(hits, SearchHit{
			Title:   title,
			Snippet: snip,
			URL:     strings.TrimSpace(it.Link),
		})
	}
	return hits, nil
}

func searchTavily(ctx context.Context, client *http.Client, query string, topK int, cfg SearchConfig) ([]SearchHit, error) {
	if strings.TrimSpace(cfg.APIKey) == "" {
		return nil, errors.New("tavily api key is empty")
	}
	endpoint := "https://api.tavily.com/search"
	if strings.TrimSpace(cfg.BaseURL) != "" {
		endpoint = strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/")
	}
	raw, err := safeReadPostJSON(ctx, client, endpoint, map[string]any{
		"api_key":        strings.TrimSpace(cfg.APIKey),
		"query":          query,
		"max_results":    topK,
		"search_depth":   "basic",
		"include_answer": false,
	}, nil)
	if err != nil {
		return nil, err
	}
	var resp struct {
		Results []struct {
			Title   string `json:"title"`
			Content string `json:"content"`
			URL     string `json:"url"`
		} `json:"results"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return nil, err
	}
	hits := make([]SearchHit, 0, len(resp.Results))
	for _, r := range resp.Results {
		if len(hits) >= topK {
			break
		}
		hits = append(hits, SearchHit{
			Title:   cleanSnippet(r.Title, 180),
			Snippet: cleanSnippet(r.Content, 420),
			URL:     strings.TrimSpace(r.URL),
		})
	}
	return hits, nil
}

func searchBocha(ctx context.Context, client *http.Client, query string, topK int, cfg SearchConfig) ([]SearchHit, error) {
	if strings.TrimSpace(cfg.APIKey) == "" {
		return nil, errors.New("bocha api key is empty")
	}
	endpoint := "https://api.bochaai.com/v1/web-search"
	if strings.TrimSpace(cfg.BaseURL) != "" {
		endpoint = strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/")
	}
	raw, err := safeReadPostJSON(ctx, client, endpoint, map[string]any{
		"query":   query,
		"summary": true,
		"count":   topK,
	}, map[string]string{
		"Authorization": "Bearer " + strings.TrimSpace(cfg.APIKey),
	})
	if err != nil {
		return nil, err
	}
	var resp struct {
		Data struct {
			WebPages struct {
				Value []struct {
					Name    string `json:"name"`
					Snippet string `json:"snippet"`
					Summary string `json:"summary"`
					URL     string `json:"url"`
				} `json:"value"`
			} `json:"webPages"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return nil, err
	}
	hits := make([]SearchHit, 0, len(resp.Data.WebPages.Value))
	for _, r := range resp.Data.WebPages.Value {
		if len(hits) >= topK {
			break
		}
		snip := strings.TrimSpace(r.Summary)
		if snip == "" {
			snip = r.Snippet
		}
		hits = append(hits, SearchHit{
			Title:   cleanSnippet(r.Name, 180),
			Snippet: cleanSnippet(snip, 420),
			URL:     strings.TrimSpace(r.URL),
		})
	}
	return hits, nil
}

func searchSerper(ctx context.Context, client *http.Client, query string, topK int, cfg SearchConfig) ([]SearchHit, error) {
	if strings.TrimSpace(cfg.APIKey) == "" {
		return nil, errors.New("serper api key is empty")
	}
	endpoint := "https://google.serper.dev/search"
	if strings.TrimSpace(cfg.BaseURL) != "" {
		endpoint = strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/")
	}
	payload := map[string]any{"q": query, "num": topK}
	if reHasCJK.MatchString(query) {
		payload["hl"] = "zh-cn"
		payload["gl"] = "cn"
	}
	raw, err := safeReadPostJSON(ctx, client, endpoint, payload, map[string]string{
		"X-API-KEY": strings.TrimSpace(cfg.APIKey),
	})
	if err != nil {
		return nil, err
	}
	var resp struct {
		Organic []struct {
			Title   string `json:"title"`
			Snippet string `json:"snippet"`
			Link    string `json:"link"`
			Date    string `json:"date"`
		} `json:"organic"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return nil, err
	}
	hits := make([]SearchHit, 0, len(resp.Organic))
	for _, r := range resp.Organic {
		if len(hits) >= topK {
			break
		}
		snip := cleanSnippet(r.Snippet, 400)
		if strings.TrimSpace(r.Date) != "" {
			snip = "[" + strings.TrimSpace(r.Date) + "] " + snip
		}
		hits = append(hits, SearchHit{
			Title:   cleanSnippet(r.Title, 180),
			Snippet: snip,
			URL:     strings.TrimSpace(r.Link),
		})
	}
	return hits, nil
}

func searchBrave(ctx context.Context, client *http.Client, query string, topK int, cfg SearchConfig) ([]SearchHit, error) {
	if strings.TrimSpace(cfg.APIKey) == "" {
		return nil, errors.New("brave api key is empty")
	}
	endpoint := "https://api.search.brave.com/res/v1/web/search"
	if strings.TrimSpace(cfg.BaseURL) != "" {
		endpoint = strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/")
	}
	target := fmt.Sprintf("%s?q=%s&count=%d", endpoint, url.QueryEscape(query), topK)
	raw, err := safeReadGet(ctx, client, target, map[string]string{
		"Accept":               "application/json",
		"X-Subscription-Token": strings.TrimSpace(cfg.APIKey),
	})
	if err != nil {
		return nil, err
	}
	var resp struct {
		Web struct {
			Results []struct {
				Title       string `json:"title"`
				Description string `json:"description"`
				URL         string `json:"url"`
			} `json:"results"`
		} `json:"web"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return nil, err
	}
	hits := make([]SearchHit, 0, len(resp.Web.Results))
	for _, r := range resp.Web.Results {
		if len(hits) >= topK {
			break
		}
		hits = append(hits, SearchHit{
			Title:   cleanSnippet(r.Title, 180),
			Snippet: cleanSnippet(r.Description, 400),
			URL:     strings.TrimSpace(r.URL),
		})
	}
	return hits, nil
}

func searchSearXNG(ctx context.Context, client *http.Client, query string, topK int, cfg SearchConfig) ([]SearchHit, error) {
	base := strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/")
	if base == "" {
		return nil, errors.New("searxng base_url is empty")
	}
	target := fmt.Sprintf("%s/search?q=%s&format=json", base, url.QueryEscape(query))
	headers := map[string]string{"Accept": "application/json"}
	if strings.TrimSpace(cfg.APIKey) != "" {
		headers["Authorization"] = "Bearer " + strings.TrimSpace(cfg.APIKey)
	}
	raw, err := safeReadGet(ctx, client, target, headers)
	if err != nil {
		return nil, err
	}
	var resp struct {
		Results []struct {
			Title   string `json:"title"`
			Content string `json:"content"`
			URL     string `json:"url"`
		} `json:"results"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return nil, err
	}
	hits := make([]SearchHit, 0, len(resp.Results))
	for _, r := range resp.Results {
		if len(hits) >= topK {
			break
		}
		hits = append(hits, SearchHit{
			Title:   cleanSnippet(r.Title, 180),
			Snippet: cleanSnippet(r.Content, 400),
			URL:     strings.TrimSpace(r.URL),
		})
	}
	return hits, nil
}

func searchBuiltinMerged(ctx context.Context, client *http.Client, query string, topK int) ([]SearchHit, string, error) {
	var (
		wg       sync.WaitGroup
		ddgHits  []SearchHit
		ddgErr   error
		newsHits []SearchHit
		newsErr  error
	)
	wg.Add(2)
	go func() {
		defer wg.Done()
		c, cancel := context.WithTimeout(ctx, 7*time.Second)
		defer cancel()
		ddgHits, ddgErr = searchDDGLite(c, client, query, topK)
	}()
	go func() {
		defer wg.Done()
		c, cancel := context.WithTimeout(ctx, 7*time.Second)
		defer cancel()
		newsHits, newsErr = searchGoogleNewsRSS(c, client, query, topK)
	}()
	wg.Wait()

	merged := make([]SearchHit, 0, topK)
	seen := make(map[string]struct{}, topK*2)
	addHit := func(h SearchHit) {
		if len(merged) >= topK {
			return
		}
		key := strings.ToLower(strings.TrimSpace(h.URL))
		if key == "" {
			key = strings.ToLower(strings.TrimSpace(h.Title))
		}
		if _, dup := seen[key]; dup {
			return
		}
		seen[key] = struct{}{}
		merged = append(merged, h)
	}

	// Interleave web results (ddg_lite) and dated news (google_news) so queries get both rich snippets and latest 2026 freshness
	maxN := len(ddgHits)
	if len(newsHits) > maxN {
		maxN = len(newsHits)
	}
	for i := 0; i < maxN && len(merged) < topK; i++ {
		if i < len(ddgHits) {
			addHit(ddgHits[i])
		}
		if i < len(newsHits) {
			addHit(newsHits[i])
		}
	}

	if len(merged) > 0 {
		src := "ddg_lite+google_news"
		if len(ddgHits) == 0 {
			src = "google_news"
		} else if len(newsHits) == 0 {
			src = "ddg_lite"
		}
		return merged, src, nil
	}

	// Fallback to Wikipedia for encyclopedic topics
	wCtx, wCancel := context.WithTimeout(ctx, 7*time.Second)
	defer wCancel()
	wikiHits, wikiErr := searchWikipedia(wCtx, client, query, topK)
	if wikiErr == nil && len(wikiHits) > 0 {
		return wikiHits, "wikipedia", nil
	}
	if ddgErr != nil {
		return nil, "", ddgErr
	}
	if newsErr != nil {
		return nil, "", newsErr
	}
	return nil, "", wikiErr
}

func ToolWebSearch(ctx context.Context, client *http.Client, query string, topK int) map[string]any {
	return ToolWebSearchWithConfig(ctx, client, query, topK, SearchConfig{})
}

func ToolWebSearchWithConfig(ctx context.Context, client *http.Client, query string, topK int, cfg SearchConfig) map[string]any {
	q := strings.TrimSpace(query)
	if q == "" {
		return map[string]any{"query": q, "results": []SearchHit{}, "error": "搜索关键词不能为空"}
	}
	if len([]rune(q)) > 200 {
		return map[string]any{"query": q, "results": []SearchHit{}, "error": "搜索关键词过长（上限 200 字符）"}
	}
	if topK < 1 {
		topK = 1
	}
	if topK > 8 {
		topK = 8
	}
	if client == nil {
		client = NewSafeHTTPClient(9 * time.Second)
	}

	engine := strings.ToLower(strings.TrimSpace(cfg.Engine))
	var proErr error
	if engine != "" && engine != "builtin" {
		callCtx, cancel := context.WithTimeout(ctx, 9*time.Second)
		var hits []SearchHit
		switch engine {
		case "tavily":
			hits, proErr = searchTavily(callCtx, client, q, topK, cfg)
		case "bocha":
			hits, proErr = searchBocha(callCtx, client, q, topK, cfg)
		case "serper":
			hits, proErr = searchSerper(callCtx, client, q, topK, cfg)
		case "brave":
			hits, proErr = searchBrave(callCtx, client, q, topK, cfg)
		case "searxng":
			hits, proErr = searchSearXNG(callCtx, client, q, topK, cfg)
		}
		cancel()
		if proErr == nil && len(hits) > 0 {
			return map[string]any{
				"query":   q,
				"source":  engine,
				"results": hits,
			}
		}
	}

	hits, src, err := searchBuiltinMerged(ctx, client, q, topK)
	if err == nil && len(hits) > 0 {
		res := map[string]any{
			"query":   q,
			"source":  src,
			"results": hits,
		}
		if proErr != nil {
			res["fallback_from"] = engine
		}
		return res
	}
	lastErr := err
	if lastErr == nil {
		lastErr = proErr
	}
	msg := "未检索到公开匹配结果"
	if lastErr != nil {
		msg = fmt.Sprintf("检索失败: %v", lastErr)
	}
	return map[string]any{
		"query":   q,
		"results": []SearchHit{},
		"message": msg,
	}
}

// ==================== Tool: python_eval (Opt-In Local Only) ====================

var (
	rePyForbiddenTokens = regexp.MustCompile(`(?i)\b(import|from|open|exec|eval|compile|__import__|globals|locals|vars|dir|getattr|setattr|delattr|breakpoint|input|exit|quit)\b`)
	rePyDunder          = regexp.MustCompile(`__[a-zA-Z0-9_]*__`)
	rePyPrivAttr        = regexp.MustCompile(`\.[_][a-zA-Z0-9_]*`)
)

func ValidatePythonSandboxCode(code string) error {
	trimmed := strings.TrimSpace(code)
	if trimmed == "" {
		return errors.New("python code is empty")
	}
	if len(trimmed) > 4096 {
		return errors.New("python code exceeds 4 KiB limit")
	}
	if rePyForbiddenTokens.MatchString(trimmed) {
		return errors.New("blocked keyword or builtin in python_eval sandbox")
	}
	if rePyDunder.MatchString(trimmed) {
		return errors.New("blocked dunder identifier in python_eval sandbox")
	}
	if rePyPrivAttr.MatchString(trimmed) {
		return errors.New("blocked private attribute access in python_eval sandbox")
	}
	return nil
}

const pySandboxRunner = `
import ast, math, json, sys, io, contextlib, tracemalloc

MEM_LIMIT_BYTES = 64 * 1024 * 1024
try:
    import resource
    if hasattr(resource, "RLIMIT_DATA"):
        _, hard_data = resource.getrlimit(resource.RLIMIT_DATA)
        cap_data = MEM_LIMIT_BYTES if hard_data == resource.RLIM_INFINITY else min(hard_data, MEM_LIMIT_BYTES)
        resource.setrlimit(resource.RLIMIT_DATA, (cap_data, cap_data))
    if hasattr(resource, "RLIMIT_AS"):
        cur_vm = 0
        try:
            with open("/proc/self/statm", "r") as f:
                cur_vm = int(f.read().split()[0]) * resource.getpagesize()
        except Exception:
            cur_vm = 0
        _, hard_as = resource.getrlimit(resource.RLIMIT_AS)
        target_as = cur_vm + MEM_LIMIT_BYTES if cur_vm > 0 else MEM_LIMIT_BYTES * 2
        if hard_as != resource.RLIM_INFINITY:
            target_as = min(hard_as, target_as)
        resource.setrlimit(resource.RLIMIT_AS, (target_as, target_as))
except Exception:
    pass

src = sys.stdin.read()
tree = ast.parse(src, mode="exec")
ALLOWED_NODES = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign,
    ast.Name, ast.Load, ast.Store, ast.Constant,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Subscript, ast.Slice,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
    ast.For, ast.If, ast.Break, ast.Continue, ast.Pass, ast.Call, ast.Attribute,
)
SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool,
    "dict": dict, "divmod": divmod, "enumerate": enumerate, "filter": filter,
    "float": float, "hex": hex, "int": int, "len": len, "list": list,
    "map": map, "max": max, "min": min, "oct": oct, "pow": pow,
    "print": print, "range": range, "reversed": reversed, "round": round,
    "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
}
SAFE_GLOBALS = {"__builtins__": SAFE_BUILTINS, "math": math, "pi": math.pi, "e": math.e}

for node in ast.walk(tree):
    if not isinstance(node, ALLOWED_NODES):
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")
    if isinstance(node, ast.Name) and node.id.startswith("_"):
        raise ValueError(f"Disallowed identifier: {node.id}")
    if isinstance(node, ast.Attribute):
        if node.attr.startswith("_"):
            raise ValueError(f"Disallowed attribute: {node.attr}")
        if isinstance(node.value, ast.Name) and node.value.id == "math":
            continue
        if node.attr not in ("append", "extend", "keys", "values", "items", "get", "split", "join", "strip", "upper", "lower", "replace"):
            raise ValueError(f"Disallowed attribute: {node.attr}")

buf = io.StringIO()
tracemalloc.start()
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(tree, "<sandbox>", "exec"), SAFE_GLOBALS, SAFE_GLOBALS)
    _, peak = tracemalloc.get_traced_memory()
    if peak > MEM_LIMIT_BYTES:
        raise MemoryError(f"python_eval memory limit exceeded ({peak} > {MEM_LIMIT_BYTES})")
finally:
    tracemalloc.stop()
print(json.dumps({"stdout": buf.getvalue()[:4096]}, ensure_ascii=False))
`

func ToolPythonEval(ctx context.Context, pythonBin string, code string) map[string]any {
	if err := ValidatePythonSandboxCode(code); err != nil {
		return map[string]any{"error": err.Error()}
	}
	if strings.TrimSpace(pythonBin) == "" {
		pythonBin = "python3"
	}
	tmpDir, err := os.MkdirTemp("", "tinkmind-py-*")
	if err != nil {
		return map[string]any{"error": err.Error()}
	}
	defer os.RemoveAll(tmpDir)

	runnerPath := filepath.Join(tmpDir, "runner.py")
	if err := os.WriteFile(runnerPath, []byte(pySandboxRunner), 0o600); err != nil {
		return map[string]any{"error": err.Error()}
	}

	runCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	cmd := exec.CommandContext(runCtx, pythonBin, "-I", "-S", runnerPath)
	cmd.Dir = tmpDir
	cmd.Env = []string{"PYTHONNOUSERSITE=1", "PYTHONDONTWRITEBYTECODE=1"}
	cmd.Stdin = strings.NewReader(code)

	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err = cmd.Run()
	if errors.Is(runCtx.Err(), context.DeadlineExceeded) {
		return map[string]any{"error": "python_eval timed out (2s limit)"}
	}
	if err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		return map[string]any{"error": msg}
	}
	var parsed map[string]any
	if uerr := json.Unmarshal(stdout.Bytes(), &parsed); uerr != nil {
		return map[string]any{"stdout": strings.TrimSpace(stdout.String())}
	}
	return parsed
}
