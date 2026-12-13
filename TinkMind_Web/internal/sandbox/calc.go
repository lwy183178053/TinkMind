package sandbox

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"unicode"
)

const (
	maxCalcExprLen   = 256
	maxCalcASTDepth  = 64
	maxCalcExponent  = 1000.0
	maxFactorialArg  = 170
)

type tokenKind int

const (
	tokEOF tokenKind = iota
	tokNumber
	tokIdent
	tokPlus
	tokMinus
	tokMul
	tokDiv
	tokFloorDiv
	tokMod
	tokPow
	tokLParen
	tokRParen
	tokComma
)

type calcToken struct {
	kind tokenKind
	num  float64
	text string
}

func normalizeMathExpr(expr string) string {
	r := strings.NewReplacer(
		"×", "*",
		"÷", "/",
		"（", "(",
		"）", ")",
		"−", "-",
		"，", ",",
		"π", "pi",
	)
	return strings.TrimSpace(r.Replace(expr))
}

func tokenizeMath(s string) ([]calcToken, error) {
	var tokens []calcToken
	i := 0
	n := len(s)
	for i < n {
		c := s[i]
		if unicode.IsSpace(rune(c)) {
			i++
			continue
		}
		if (c >= '0' && c <= '9') || c == '.' {
			start := i
			hasDot := false
			for i < n && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.') {
				if s[i] == '.' {
					if hasDot {
						return nil, errors.New("invalid numeric literal")
					}
					hasDot = true
				}
				i++
			}
			// Optional scientific notation (e.g. 1e-5, 2.5E+3)
			if i < n && (s[i] == 'e' || s[i] == 'E') {
				expPos := i
				i++
				if i < n && (s[i] == '+' || s[i] == '-') {
					i++
				}
				digitStart := i
				for i < n && s[i] >= '0' && s[i] <= '9' {
					i++
				}
				if i == digitStart {
					i = expPos // not scientific notation, backtrack (e.g. constant e)
				}
			}
			var val float64
			if _, err := fmt.Sscanf(s[start:i], "%g", &val); err != nil {
				return nil, fmt.Errorf("invalid number: %s", s[start:i])
			}
			tokens = append(tokens, calcToken{kind: tokNumber, num: val, text: s[start:i]})
			continue
		}
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' {
			start := i
			for i < n && ((s[i] >= 'a' && s[i] <= 'z') || (s[i] >= 'A' && s[i] <= 'Z') || (s[i] >= '0' && s[i] <= '9') || s[i] == '_') {
				i++
			}
			tokens = append(tokens, calcToken{kind: tokIdent, text: strings.ToLower(s[start:i])})
			continue
		}
		switch c {
		case '+':
			tokens = append(tokens, calcToken{kind: tokPlus, text: "+"})
			i++
		case '-':
			tokens = append(tokens, calcToken{kind: tokMinus, text: "-"})
			i++
		case '*':
			if i+1 < n && s[i+1] == '*' {
				tokens = append(tokens, calcToken{kind: tokPow, text: "**"})
				i += 2
			} else {
				tokens = append(tokens, calcToken{kind: tokMul, text: "*"})
				i++
			}
		case '/':
			if i+1 < n && s[i+1] == '/' {
				tokens = append(tokens, calcToken{kind: tokFloorDiv, text: "//"})
				i += 2
			} else {
				tokens = append(tokens, calcToken{kind: tokDiv, text: "/"})
				i++
			}
		case '%':
			tokens = append(tokens, calcToken{kind: tokMod, text: "%"})
			i++
		case '^':
			tokens = append(tokens, calcToken{kind: tokPow, text: "^"})
			i++
		case '(':
			tokens = append(tokens, calcToken{kind: tokLParen, text: "("})
			i++
		case ')':
			tokens = append(tokens, calcToken{kind: tokRParen, text: ")"})
			i++
		case ',':
			tokens = append(tokens, calcToken{kind: tokComma, text: ","})
			i++
		default:
			return nil, fmt.Errorf("disallowed character in expression: %q", c)
		}
	}
	tokens = append(tokens, calcToken{kind: tokEOF})
	return tokens, nil
}

type calcParser struct {
	tokens []calcToken
	pos    int
	depth  int
}

func (p *calcParser) peek() calcToken {
	if p.pos >= len(p.tokens) {
		return calcToken{kind: tokEOF}
	}
	return p.tokens[p.pos]
}

func (p *calcParser) next() calcToken {
	tok := p.peek()
	if p.pos < len(p.tokens) {
		p.pos++
	}
	return tok
}

func (p *calcParser) enter() error {
	p.depth++
	if p.depth > maxCalcASTDepth {
		return errors.New("expression nesting too deep")
	}
	return nil
}

func (p *calcParser) leave() {
	p.depth--
}

func (p *calcParser) parseExpr() (float64, error) {
	if err := p.enter(); err != nil {
		return 0, err
	}
	defer p.leave()

	left, err := p.parseTerm()
	if err != nil {
		return 0, err
	}
	for {
		tok := p.peek()
		if tok.kind != tokPlus && tok.kind != tokMinus {
			break
		}
		p.next()
		right, err := p.parseTerm()
		if err != nil {
			return 0, err
		}
		if tok.kind == tokPlus {
			left += right
		} else {
			left -= right
		}
	}
	return left, nil
}

func (p *calcParser) parseTerm() (float64, error) {
	if err := p.enter(); err != nil {
		return 0, err
	}
	defer p.leave()

	left, err := p.parseUnary()
	if err != nil {
		return 0, err
	}
	for {
		tok := p.peek()
		if tok.kind != tokMul && tok.kind != tokDiv && tok.kind != tokFloorDiv && tok.kind != tokMod {
			break
		}
		p.next()
		right, err := p.parseUnary()
		if err != nil {
			return 0, err
		}
		switch tok.kind {
		case tokMul:
			left *= right
		case tokDiv:
			if right == 0 {
				return 0, errors.New("division by zero")
			}
			left /= right
		case tokFloorDiv:
			if right == 0 {
				return 0, errors.New("division by zero")
			}
			left = math.Floor(left / right)
		case tokMod:
			if right == 0 {
				return 0, errors.New("modulo by zero")
			}
			left = math.Mod(left, right)
		}
	}
	return left, nil
}

func (p *calcParser) parseUnary() (float64, error) {
	if err := p.enter(); err != nil {
		return 0, err
	}
	defer p.leave()

	tok := p.peek()
	if tok.kind == tokPlus {
		p.next()
		return p.parseUnary()
	}
	if tok.kind == tokMinus {
		p.next()
		v, err := p.parseUnary()
		if err != nil {
			return 0, err
		}
		return -v, nil
	}
	return p.parsePower()
}

func (p *calcParser) parsePower() (float64, error) {
	if err := p.enter(); err != nil {
		return 0, err
	}
	defer p.leave()

	base, err := p.parsePrimary()
	if err != nil {
		return 0, err
	}
	if p.peek().kind == tokPow {
		p.next()
		exp, err := p.parseUnary() // right-associative, allows 2^-3
		if err != nil {
			return 0, err
		}
		if math.Abs(exp) > maxCalcExponent {
			return 0, errors.New("exponent too large (max |exp| <= 1000)")
		}
		return math.Pow(base, exp), nil
	}
	return base, nil
}

func (p *calcParser) parsePrimary() (float64, error) {
	if err := p.enter(); err != nil {
		return 0, err
	}
	defer p.leave()

	tok := p.next()
	switch tok.kind {
	case tokNumber:
		return tok.num, nil
	case tokLParen:
		v, err := p.parseExpr()
		if err != nil {
			return 0, err
		}
		if p.next().kind != tokRParen {
			return 0, errors.New("missing closing parenthesis")
		}
		return v, nil
	case tokIdent:
		if p.peek().kind == tokLParen {
			p.next() // consume '('
			var args []float64
			if p.peek().kind != tokRParen {
				for {
					arg, err := p.parseExpr()
					if err != nil {
						return 0, err
					}
					args = append(args, arg)
					if p.peek().kind == tokComma {
						p.next()
						continue
					}
					break
				}
			}
			if p.next().kind != tokRParen {
				return 0, errors.New("missing closing parenthesis in function call")
			}
			return evalSafeFunc(tok.text, args)
		}
		switch tok.text {
		case "pi":
			return math.Pi, nil
		case "e":
			return math.E, nil
		case "tau":
			return 2 * math.Pi, nil
		default:
			return 0, fmt.Errorf("unknown identifier: %s", tok.text)
		}
	default:
		return 0, errors.New("unexpected token in expression")
	}
}

func evalSafeFunc(name string, args []float64) (float64, error) {
	needOne := func() (float64, error) {
		if len(args) != 1 {
			return 0, fmt.Errorf("%s expects 1 argument", name)
		}
		return args[0], nil
	}

	switch name {
	case "abs":
		x, err := needOne()
		if err != nil {
			return 0, err
		}
		return math.Abs(x), nil
	case "sqrt":
		x, err := needOne()
		if err != nil {
			return 0, err
		}
		if x < 0 {
			return 0, errors.New("sqrt of negative number")
		}
		return math.Sqrt(x), nil
	case "floor":
		x, err := needOne()
		if err != nil {
			return 0, err
		}
		return math.Floor(x), nil
	case "ceil":
		x, err := needOne()
		if err != nil {
			return 0, err
		}
		return math.Ceil(x), nil
	case "sin":
		x, err := needOne()
		if err != nil {
			return 0, err
		}
		return math.Sin(x), nil
	case "cos":
		x, err := needOne()
		if err != nil {
			return 0, err
		}
		return math.Cos(x), nil
	case "tan":
		x, err := needOne()
		if err != nil {
			return 0, err
		}
		return math.Tan(x), nil
	case "asin":
		x, err := needOne()
		if err != nil {
			return 0, err
		}
		return math.Asin(x), nil
	case "acos":
		x, err := needOne()
		if err != nil {
			return 0, err
		}
		return math.Acos(x), nil
	case "atan":
		x, err := needOne()
		if err != nil {
			return 0, err
		}
		return math.Atan(x), nil
	case "log":
		if len(args) == 1 {
			if args[0] <= 0 {
				return 0, errors.New("log domain error")
			}
			return math.Log(args[0]), nil
		}
		if len(args) == 2 {
			if args[0] <= 0 || args[1] <= 0 || args[1] == 1 {
				return 0, errors.New("log base domain error")
			}
			return math.Log(args[0]) / math.Log(args[1]), nil
		}
		return 0, errors.New("log expects 1 or 2 arguments")
	case "log10":
		x, err := needOne()
		if err != nil {
			return 0, err
		}
		if x <= 0 {
			return 0, errors.New("log10 domain error")
		}
		return math.Log10(x), nil
	case "log2":
		x, err := needOne()
		if err != nil {
			return 0, err
		}
		if x <= 0 {
			return 0, errors.New("log2 domain error")
		}
		return math.Log2(x), nil
	case "exp":
		x, err := needOne()
		if err != nil {
			return 0, err
		}
		if math.Abs(x) > 709 {
			return 0, errors.New("exp argument overflow")
		}
		return math.Exp(x), nil
	case "round":
		if len(args) == 1 {
			return math.Round(args[0]), nil
		}
		if len(args) == 2 {
			digits := int(args[1])
			if digits < -10 || digits > 12 {
				return 0, errors.New("round digits out of range")
			}
			scale := math.Pow10(digits)
			return math.Round(args[0]*scale) / scale, nil
		}
		return 0, errors.New("round expects 1 or 2 arguments")
	case "min":
		if len(args) == 0 {
			return 0, errors.New("min expects at least 1 argument")
		}
		m := args[0]
		for _, v := range args[1:] {
			if v < m {
				m = v
			}
		}
		return m, nil
	case "max":
		if len(args) == 0 {
			return 0, errors.New("max expects at least 1 argument")
		}
		m := args[0]
		for _, v := range args[1:] {
			if v > m {
				m = v
			}
		}
		return m, nil
	case "pow":
		if len(args) != 2 {
			return 0, errors.New("pow expects 2 arguments")
		}
		if math.Abs(args[1]) > maxCalcExponent {
			return 0, errors.New("exponent too large (max |exp| <= 1000)")
		}
		return math.Pow(args[0], args[1]), nil
	case "factorial":
		x, err := needOne()
		if err != nil {
			return 0, err
		}
		if x < 0 || x > maxFactorialArg || math.Floor(x) != x {
			return 0, errors.New("factorial requires integer in 0..170")
		}
		n := int(x)
		res := 1.0
		for i := 2; i <= n; i++ {
			res *= float64(i)
		}
		return res, nil
	default:
		return 0, fmt.Errorf("unsupported function: %s", name)
	}
}

func EvalCalculator(rawExpr string) map[string]any {
	expr := strings.TrimSpace(rawExpr)
	if expr == "" || len(expr) > maxCalcExprLen {
		return map[string]any{
			"expression": expr,
			"error":      "表达式为空或过长（上限 256 字符）",
		}
	}
	norm := normalizeMathExpr(expr)
	tokens, err := tokenizeMath(norm)
	if err != nil {
		return map[string]any{
			"expression": expr,
			"error":      err.Error(),
		}
	}
	p := &calcParser{tokens: tokens}
	val, err := p.parseExpr()
	if err != nil {
		return map[string]any{
			"expression": expr,
			"error":      err.Error(),
		}
	}
	if p.peek().kind != tokEOF {
		return map[string]any{
			"expression": expr,
			"error":      "unexpected trailing tokens",
		}
	}
	if math.IsNaN(val) || math.IsInf(val, 0) {
		return map[string]any{
			"expression": expr,
			"error":      "计算结果溢出或无定义",
		}
	}
	if math.Abs(val) < 1e15 {
		if math.Abs(val-math.Round(val)) < 1e-12 {
			return map[string]any{
				"expression": expr,
				"result":     int64(math.Round(val)),
			}
		}
		rounded := math.Round(val*1e10) / 1e10
		if math.Abs(rounded) < 1e15 && math.Abs(rounded-math.Round(rounded)) == 0 {
			return map[string]any{
				"expression": expr,
				"result":     int64(rounded),
			}
		}
		val = rounded
	}
	if math.IsNaN(val) || math.IsInf(val, 0) {
		return map[string]any{
			"expression": expr,
			"error":      "计算结果溢出或无定义",
		}
	}
	return map[string]any{
		"expression": expr,
		"result":     val,
	}
}
