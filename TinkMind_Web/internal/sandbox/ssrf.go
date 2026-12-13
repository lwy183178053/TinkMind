package sandbox

import (
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"strings"
	"syscall"
	"time"
)

var (
	ErrSSRFBlocked       = errors.New("blocked unsafe or non-public network target")
	ErrTooManyRedirects  = errors.New("too many redirects")
	ErrUnsafeScheme      = errors.New("only https URLs are permitted")
)

var blockedPrefixes = mustParsePrefixes([]string{
	"0.0.0.0/8",          // This network / unspecified
	"10.0.0.0/8",         // RFC1918 private
	"100.64.0.0/10",      // CGNAT (RFC6598)
	"127.0.0.0/8",        // Loopback
	"169.254.0.0/16",     // Link-local & cloud metadata (169.254.169.254)
	"172.16.0.0/12",      // RFC1918 private
	"192.0.0.0/24",       // IETF protocol assignments
	"192.0.2.0/24",       // TEST-NET-1
	"192.88.99.0/24",     // 6to4 relay anycast
	"192.168.0.0/16",     // RFC1918 private
	"198.18.0.0/15",      // Benchmarking
	"198.51.100.0/24",    // TEST-NET-2
	"203.0.113.0/24",     // TEST-NET-3
	"224.0.0.0/4",        // Multicast
	"240.0.0.0/4",        // Reserved / broadcast
	"255.255.255.255/32", // Limited broadcast
	"::/128",             // IPv6 unspecified
	"::1/128",            // IPv6 loopback
	"100::/64",           // Discard-only
	"2001:db8::/32",      // Documentation
	"fc00::/7",           // IPv6 unique local
	"fe80::/10",          // IPv6 link-local
	"ff00::/8",           // IPv6 multicast
})

func mustParsePrefixes(cidrs []string) []netip.Prefix {
	out := make([]netip.Prefix, 0, len(cidrs))
	for _, c := range cidrs {
		out = append(out, netip.MustParsePrefix(c))
	}
	return out
}

func IsBlockedNetIP(addr netip.Addr) bool {
	if !addr.IsValid() {
		return true
	}
	addr = addr.Unmap()
	if addr.IsLoopback() || addr.IsPrivate() || addr.IsLinkLocalUnicast() ||
		addr.IsLinkLocalMulticast() || addr.IsMulticast() || addr.IsUnspecified() ||
		addr.IsInterfaceLocalMulticast() {
		return true
	}
	for _, p := range blockedPrefixes {
		if p.Contains(addr) {
			return true
		}
	}
	return false
}

func IsBlockedIP(ip net.IP) bool {
	if ip == nil {
		return true
	}
	addr, ok := netip.AddrFromSlice(ip)
	if !ok {
		return true
	}
	return IsBlockedNetIP(addr)
}

func ValidateTargetURL(rawURL string) error {
	u, err := url.Parse(rawURL)
	if err != nil {
		return fmt.Errorf("invalid URL: %w", err)
	}
	if !strings.EqualFold(u.Scheme, "https") {
		return ErrUnsafeScheme
	}
	if u.User != nil {
		return ErrSSRFBlocked
	}
	host := strings.ToLower(strings.TrimSpace(u.Hostname()))
	if host == "" {
		return ErrSSRFBlocked
	}
	if host == "localhost" || strings.HasSuffix(host, ".localhost") ||
		strings.HasSuffix(host, ".local") || strings.HasSuffix(host, ".internal") ||
		host == "metadata" || strings.Contains(host, "169.254.169.254") {
		return ErrSSRFBlocked
	}
	if addr, err := netip.ParseAddr(host); err == nil {
		if IsBlockedNetIP(addr) {
			return ErrSSRFBlocked
		}
	}
	return nil
}

// SafeDialControl runs inside net.Dialer.Control after DNS resolution and
// blocks connections to private, loopback, link-local, CGNAT, multicast, or metadata IPs.
func SafeDialControl(_ string, address string, _ syscall.RawConn) error {
	host, _, err := net.SplitHostPort(address)
	if err != nil {
		host = address
	}
	// Strip IPv6 zone index if present (e.g. fe80::1%eth0)
	if idx := strings.IndexByte(host, '%'); idx != -1 {
		host = host[:idx]
	}
	addr, err := netip.ParseAddr(host)
	if err != nil {
		return fmt.Errorf("%w: invalid address %q", ErrSSRFBlocked, host)
	}
	if IsBlockedNetIP(addr) {
		return fmt.Errorf("%w: %s", ErrSSRFBlocked, addr.Unmap().String())
	}
	return nil
}

// SafeCheckRedirect enforces max 3 redirects and validates every hop against SSRF rules.
func SafeCheckRedirect(req *http.Request, via []*http.Request) error {
	if len(via) >= 3 {
		return ErrTooManyRedirects
	}
	return ValidateTargetURL(req.URL.String())
}

func NewSafeHTTPClient(timeout time.Duration) *http.Client {
	if timeout <= 0 {
		timeout = 7 * time.Second
	}
	dialer := &net.Dialer{
		Timeout:   4 * time.Second,
		KeepAlive: 0,
		Control:   SafeDialControl,
	}
	transport := &http.Transport{
		DialContext:         dialer.DialContext,
		DisableKeepAlives:   true,
		TLSHandshakeTimeout: 4 * time.Second,
		MaxIdleConns:        8,
	}
	return &http.Client{
		Timeout:       timeout,
		Transport:     transport,
		CheckRedirect: SafeCheckRedirect,
	}
}
