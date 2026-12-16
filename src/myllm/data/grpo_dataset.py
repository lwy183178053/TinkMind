from __future__ import annotations

import ast
from collections import Counter
from fractions import Fraction
import functools
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from torch.utils.data import Dataset

from ..serve.tools import parse_tool_calls
from .cleaners import contains_identity_contamination, contains_refusal_cliche
from .tokenizer import BilingualTokenizer

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_SIMPLE_FRAC_RE = re.compile(r"^\\frac\{(-?\d+)\}\{(-?\d+)\}$")
_NUM_EXTRACT_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")
_WS_RE = re.compile(r"\s+")

_UNITTEST_RUNNER = r"""
import bisect, builtins, collections, contextlib, datetime, decimal, fractions, functools, heapq, io, itertools, json, math, re, string, sys
from typing import Any, Callable, DefaultDict, Deque, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union
builtins.input = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("input disabled"))
payload = json.loads(sys.stdin.read())
setup_code = payload.get("setup_code") or ""
code = payload["code"]
test_code = payload["test_code"]
ns = {
    "__name__": "__main__",
    "Any": Any,
    "Callable": Callable,
    "DefaultDict": DefaultDict,
    "Deque": Deque,
    "Dict": Dict,
    "Iterable": Iterable,
    "Iterator": Iterator,
    "List": List,
    "Optional": Optional,
    "Sequence": Sequence,
    "Set": Set,
    "Tuple": Tuple,
    "Union": Union,
    "math": math,
    "collections": collections,
    "heapq": heapq,
    "bisect": bisect,
    "itertools": itertools,
    "functools": functools,
    "re": re,
    "string": string,
    "json": json,
    "datetime": datetime,
    "decimal": decimal,
    "fractions": fractions,
}
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        if setup_code:
            exec(compile(setup_code, "<setup>", "exec"), ns)
        exec(compile(code, "<candidate>", "exec"), ns)
        exec(compile(test_code, "<test>", "exec"), ns)
    sys.stdout.write("PASS")
except Exception as exc:
    sys.stdout.write("FAIL:" + type(exc).__name__)
"""

_STDIO_RUNNER = r"""
import bisect, collections, datetime, decimal, fractions, functools, heapq, io, itertools, json, math, re, string, sys
from typing import Any, Callable, DefaultDict, Deque, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union
payload = json.loads(sys.stdin.read())
setup_code = payload.get("setup_code") or ""
code = payload["code"]
cases = payload.get("cases") or []
orig_stdin = sys.stdin
orig_stdout = sys.stdout
orig_stderr = sys.stderr
try:
    compiled_setup = compile(setup_code, "<setup>", "exec") if setup_code else None
    compiled_code = compile(code, "<candidate>", "exec")
except Exception as exc:
    orig_stdout.write("FAIL:" + type(exc).__name__)
    raise SystemExit(0)

if not cases:
    orig_stdout.write("FAIL:NoCases")
    raise SystemExit(0)

for idx, case in enumerate(cases):
    inp = str(case.get("input", "")).replace("\r\n", "\n")
    exp_norm = str(case.get("output", "")).replace("\r\n", "\n").strip()
    exp_lines = [ln.rstrip() for ln in exp_norm.splitlines()]
    ns = {
        "__name__": "__main__",
        "Any": Any,
        "Callable": Callable,
        "DefaultDict": DefaultDict,
        "Deque": Deque,
        "Dict": Dict,
        "Iterable": Iterable,
        "Iterator": Iterator,
        "List": List,
        "Optional": Optional,
        "Sequence": Sequence,
        "Set": Set,
        "Tuple": Tuple,
        "Union": Union,
        "math": math,
        "collections": collections,
        "heapq": heapq,
        "bisect": bisect,
        "itertools": itertools,
        "functools": functools,
        "re": re,
        "string": string,
        "json": json,
        "datetime": datetime,
        "decimal": decimal,
        "fractions": fractions,
    }
    in_buf = io.TextIOWrapper(io.BytesIO(inp.encode("utf-8")), encoding="utf-8", errors="replace")
    out_raw = io.BytesIO()
    out_buf = io.TextIOWrapper(out_raw, encoding="utf-8", errors="replace", write_through=True)
    err_buf = io.StringIO()
    sys.stdin = in_buf
    sys.stdout = out_buf
    sys.stderr = err_buf
    try:
        try:
            if compiled_setup is not None:
                exec(compiled_setup, ns)
            exec(compiled_code, ns)
        except SystemExit as se:
            if se.code not in (None, 0):
                sys.stdout = orig_stdout
                orig_stdout.write(f"FAIL:SystemExit:{idx}")
                raise SystemExit(0)
        except Exception as exc:
            sys.stdout = orig_stdout
            orig_stdout.write(f"FAIL:{type(exc).__name__}:{idx}")
            raise SystemExit(0)
        try:
            out_buf.flush()
        except Exception:
            pass
        actual_out = out_raw.getvalue().decode("utf-8", errors="replace")
    finally:
        sys.stdin = orig_stdin
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        try:
            in_buf.close()
        except Exception:
            pass
        try:
            out_buf.close()
        except Exception:
            pass
    actual_norm = actual_out.replace("\r\n", "\n").strip()
    actual_lines = [ln.rstrip() for ln in actual_norm.splitlines()]
    if actual_lines != exp_lines:
        orig_stdout.write(f"FAIL:Mismatch:{idx}")
        raise SystemExit(0)

orig_stdout.write("PASS")
"""


def strip_think_tags(text: str) -> str:
    """Return the visible answer after stripping closed `<think>...</think>` blocks."""
    s = str(text or "")
    if "</think>" in s:
        return s.rsplit("</think>", 1)[-1].strip()
    return _THINK_BLOCK_RE.sub("", s).strip()


def score_think_format(completion: str, verifier_type: str = "") -> float:
    """
    Score always-on `<think>...</think>` structural validity in `[0.0, 1.0]`.
      - Missing `<think>`/`</think>`, malformed/unclosed/nested tags, or `<tool_call>` inside `<think>` -> `0.0`
      - Clean leading balanced `<think>...</think>` with `>= 15`-char reasoning and non-empty
        visible answer (or valid `<tool_call>`) -> `1.0`
    """
    text = str(completion or "").strip()
    if not text:
        return 0.0
    n_open = text.count("<think>")
    n_close = text.count("</think>")
    if n_open == 0 and n_close == 0:
        return 0.0
    if n_open != 1 or n_close != 1:
        return 0.0
    if not text.startswith("<think>"):
        return 0.0
    end_idx = text.find("</think>")
    think_body = text[len("<think>") : end_idx].strip()
    post_body = text[end_idx + len("</think>") :].strip()
    if len(think_body) < 15 or not post_body:
        return 0.0
    if "<tool_call>" in think_body or "</tool_call>" in think_body:
        return 0.0
    if "<think>" in post_body or "</think>" in post_body:
        return 0.0
    return 1.0


def score_effort_length(completion: str, effort: str) -> float:
    """
    Bounded effort-aware length shaping in `[-0.15, +0.15]` applied ONLY when `task_r > 0`.
      - `low`: rewards concise `<think>` (`<= 400` chars), gently penalizes verbose `> 800` chars
      - `medium`: rewards balanced `<think>` (`150..1200` chars)
      - `high`: rewards thorough `<think>` (`>= 300` chars), penalizes ultra-short `< 100` chars
    """
    eff = str(effort or "").strip().lower()
    if eff not in ("low", "medium", "high"):
        return 0.0
    text = str(completion or "").strip()
    m = _THINK_BLOCK_RE.search(text)
    if not m:
        return 0.0
    n_chars = len(m.group(1).strip())
    if eff == "low":
        if n_chars <= 400:
            return 0.10
        if n_chars <= 800:
            return 0.0
        if n_chars <= 1200:
            return -0.08
        return -0.15
    if eff == "medium":
        if 150 <= n_chars <= 1200:
            return 0.05
        if n_chars < 60:
            return -0.05
        if n_chars > 2500:
            return -0.10
        return 0.0
    # high
    if n_chars >= 300:
        return 0.10
    if n_chars >= 100:
        return 0.0
    return -0.15


def _extract_last_boxed(text: str) -> Optional[str]:
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx < 0:
        return None
    pos = idx + len(marker)
    depth = 1
    out: List[str] = []
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        pos += 1
    if depth != 0:
        return None
    val = "".join(out).strip()
    return val or None


def _strip_tex_text_wrappers(s: str) -> str:
    """Unwrap balanced `\\text{...}` / `\\mathrm{...}` groups without corrupting later braces."""
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        matched_prefix: Optional[str] = None
        for prefix in ("\\text{", "\\mathrm{"):
            if s.startswith(prefix, i):
                matched_prefix = prefix
                break
        if matched_prefix is None:
            out.append(s[i])
            i += 1
            continue
        j = i + len(matched_prefix)
        depth = 1
        while j < n and depth > 0:
            ch = s[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            j += 1
        if depth == 0:
            inner = s[i + len(matched_prefix) : j - 1]
            out.append(_strip_tex_text_wrappers(inner))
            i = j
        else:
            out.append(s[i:])
            break
    return "".join(out)


def _normalize_math_str(raw: str) -> str:
    s = str(raw or "").strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    s = _strip_tex_text_wrappers(s).strip()
    s = s.rstrip(".").replace(",", "").strip()
    s = _WS_RE.sub("", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return s


def _try_as_fraction(s: str) -> Optional[Fraction]:
    norm = _normalize_math_str(s)
    m = _SIMPLE_FRAC_RE.match(norm)
    if m:
        num, den = int(m.group(1)), int(m.group(2))
        if den != 0:
            return Fraction(num, den)
    try:
        return Fraction(norm)
    except Exception:
        return None


_ADVERSARIAL_POW_RE = re.compile(r"(?:\*\*|\^)\s*\{?\s*\d{3,}")
_ADVERSARIAL_KW_RE = re.compile(r"(?:factorial|sum\s*\(|prod\s*\(|eval|exec|import|lambda|\\sum|\\prod|\\int|\\lim)", re.IGNORECASE)
_MATH_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_SYMPY_TEST_POINTS = (0.37, 1.23, 2.71)


def _is_safe_math_expr_str(s: str) -> bool:
    if not s or len(s) > 100:
        return False
    if "!" in s or "__" in s:
        return False
    if _ADVERSARIAL_POW_RE.search(s):
        return False
    if _ADVERSARIAL_KW_RE.search(s):
        return False
    if len(_MATH_TOKEN_RE.findall(s)) > 64:
        return False
    return True


def _convert_braced_exponents(s: str) -> str:
    """Convert balanced `^{...}` groups to `**(...)` for non-backslash `parse_expr` fallback."""
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("^{", i):
            j = i + 2
            depth = 1
            while j < n and depth > 0:
                if s[j] == "{":
                    depth += 1
                elif s[j] == "}":
                    depth -= 1
                j += 1
            if depth == 0:
                inner = _convert_braced_exponents(s[i + 2 : j - 1])
                out.append(f"**({inner})")
                i = j
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _parse_math_expr_safe(s: str) -> Optional[Any]:
    if not _is_safe_math_expr_str(s):
        return None
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except Exception:
        return None

    try:
        expr = None
        use_latex = "\\" in s or "^{" in s or "_{" in s
        if use_latex:
            try:
                from latex2sympy2_extended import latex2sympy  # type: ignore

                expr = latex2sympy(s)
            except Exception:
                expr = None
            if expr is None:
                try:
                    from sympy.parsing.latex import parse_latex

                    expr = parse_latex(s)
                except Exception:
                    expr = None
            if expr is None and "\\" in s:
                return None

        if expr is None:
            if "_{" in s:
                return None
            expr_src = _convert_braced_exponents(s) if "^{" in s else s
            if "{" in expr_src or "}" in expr_src:
                return None
            safe_globals = {
                "__builtins__": {},
                "Integer": sympy.Integer,
                "Float": sympy.Float,
                "Rational": sympy.Rational,
                "Symbol": sympy.Symbol,
                "Add": sympy.Add,
                "Mul": sympy.Mul,
                "Pow": sympy.Pow,
            }
            safe_locals = {
                "pi": sympy.pi,
                "E": sympy.E,
                "e": sympy.E,
                "I": sympy.I,
                "i": sympy.I,
                "sqrt": sympy.sqrt,
                "abs": sympy.Abs,
                "Abs": sympy.Abs,
                "sin": sympy.sin,
                "cos": sympy.cos,
                "tan": sympy.tan,
                "log": sympy.log,
                "ln": sympy.log,
                "exp": sympy.exp,
                "a": sympy.Symbol("a"),
                "b": sympy.Symbol("b"),
                "c": sympy.Symbol("c"),
                "k": sympy.Symbol("k"),
                "n": sympy.Symbol("n"),
                "t": sympy.Symbol("t"),
                "x": sympy.Symbol("x"),
                "y": sympy.Symbol("y"),
                "z": sympy.Symbol("z"),
            }
            transforms = standard_transformations + (implicit_multiplication_application, convert_xor)
            expr = parse_expr(
                expr_src,
                local_dict=safe_locals,
                global_dict=safe_globals,
                transformations=transforms,
                evaluate=False,
            )

        if not isinstance(expr, sympy.Expr):
            return None
        if expr.atoms(sympy.Set):
            return None
        if len(expr.free_symbols) > 1:
            return None
        if sympy.count_ops(expr) > 64:
            return None
        forbidden_types = (sympy.factorial, sympy.Sum, sympy.Product, sympy.Integral, sympy.Derivative)
        if any(expr.has(ft) for ft in forbidden_types):
            return None
        for p in expr.atoms(sympy.Pow):
            if p.exp.has(sympy.Pow):
                return None
            if not p.exp.free_symbols:
                try:
                    exp_val = complex(p.exp.evalf(5))
                    if not (math.isfinite(exp_val.real) and math.isfinite(exp_val.imag)) or abs(exp_val) > 100:
                        return None
                except Exception:
                    return None
        return expr
    except Exception:
        return None


def _math_exprs_numerically_equal(expr_p: Any, expr_t: Any) -> bool:
    try:
        free = expr_p.free_symbols | expr_t.free_symbols
        if len(free) > 1:
            return False
        if not free:
            vp = complex(expr_p.evalf(15))
            vt = complex(expr_t.evalf(15))
            if not (
                math.isfinite(vp.real)
                and math.isfinite(vp.imag)
                and math.isfinite(vt.real)
                and math.isfinite(vt.imag)
            ):
                return False
            return abs(vp - vt) <= 1e-6
        sym = next(iter(free))
        for pt in _SYMPY_TEST_POINTS:
            vp = complex(expr_p.subs(sym, pt).evalf(15))
            vt = complex(expr_t.subs(sym, pt).evalf(15))
            if not (
                math.isfinite(vp.real)
                and math.isfinite(vp.imag)
                and math.isfinite(vt.real)
                and math.isfinite(vt.imag)
            ):
                return False
            if abs(vp - vt) > 1e-6:
                return False
        return True
    except Exception:
        return False


def _math_answers_match(pred: str, targets: Sequence[str]) -> bool:
    p_norm = _normalize_math_str(pred)
    if not p_norm:
        return False
    p_frac = _try_as_fraction(p_norm)
    norm_targets: List[str] = []
    for tgt in targets:
        t_norm = _normalize_math_str(tgt)
        if not t_norm:
            continue
        norm_targets.append(t_norm)
        if p_norm.lower() == t_norm.lower():
            return True
        if p_frac is not None:
            t_frac = _try_as_fraction(t_norm)
            if t_frac is not None and p_frac == t_frac:
                return True

    if len(p_norm) <= 100 and _is_safe_math_expr_str(p_norm):
        expr_p = None
        parsed_p = False
        for t_norm in norm_targets:
            if len(t_norm) > 100 or not _is_safe_math_expr_str(t_norm):
                continue
            if not parsed_p:
                expr_p = _parse_math_expr_safe(p_norm)
                parsed_p = True
            if expr_p is None:
                break
            expr_t = _parse_math_expr_safe(t_norm)
            if expr_t is not None and _math_exprs_numerically_equal(expr_p, expr_t):
                return True
    return False


def _verify_math_exact(completion: str, verifier: Dict[str, Any]) -> float:
    visible = strip_think_tags(completion) or str(completion or "")
    targets: List[str] = []
    if verifier.get("answer"):
        targets.append(str(verifier["answer"]))
    for a in verifier.get("aliases") or []:
        if a and str(a) not in targets:
            targets.append(str(a))
    if not targets:
        return 0.0

    # When an explicit final-answer marker (`\boxed{...}` or `####`) is present, judge strictly
    # on that marker to prevent reward hacking (e.g. wrong `\boxed{99}` with target number elsewhere).
    boxed = _extract_last_boxed(visible)
    if boxed is not None:
        return 1.0 if _math_answers_match(boxed, targets) else 0.0

    if "####" in visible:
        hash_tail = visible.rsplit("####", 1)[-1].strip()
        hash_cand = hash_tail.splitlines()[0].strip() if hash_tail else ""
        return 1.0 if (hash_cand and _math_answers_match(hash_cand, targets)) else 0.0

    candidates: List[str] = []
    nums = _NUM_EXTRACT_RE.findall(visible)
    if nums:
        candidates.append(nums[-1])
    if visible.strip():
        candidates.append(visible.strip().splitlines()[-1].strip())

    for cand in candidates:
        if _math_answers_match(cand, targets):
            return 1.0
    return 0.0


def _parse_entry_point(entry_point: str) -> Tuple[str, str]:
    ep = (entry_point or "").strip()
    if not ep:
        return "", ""
    if "." in ep:
        cls_part, method_part = ep.split(".", 1)
        cls_name = cls_part.replace("()", "").strip()
        return cls_name, method_part.strip()
    return "", ep


def _extract_python_code(completion: str, entry_point: str = "") -> Optional[str]:
    visible = strip_think_tags(completion) or str(completion or "")
    cls_name, method_name = _parse_entry_point(entry_point)
    cls_target = cls_name or "Solution"

    cls_def_re = re.compile(rf"(?m)^[ \t]*class\s+{re.escape(cls_target)}\s*(?:\([^)]*\))?\s*:")
    cls_any_re = re.compile(rf"\bclass\s+{re.escape(cls_target)}\b")
    method_def_re = (
        re.compile(rf"(?m)^[ \t]*def\s+{re.escape(method_name)}\s*\(")
        if method_name
        else None
    )
    method_any_re = (
        re.compile(rf"\bdef\s+{re.escape(method_name)}\s*\(")
        if method_name
        else None
    )

    blocks = _CODE_BLOCK_RE.findall(visible)
    if blocks:
        if entry_point:
            if cls_name and method_any_re is not None:
                for blk in reversed(blocks):
                    if cls_any_re.search(blk) and method_any_re.search(blk):
                        return blk.strip()
            for blk in reversed(blocks):
                has_method = bool(
                    method_name and ((method_any_re is not None and method_any_re.search(blk)) or f"def {method_name}" in blk)
                )
                has_cls = bool(cls_any_re.search(blk))
                if has_method or has_cls:
                    return blk.strip()
        return blocks[-1].strip()

    if entry_point:
        cls_m = cls_def_re.search(visible)
        def_m = method_def_re.search(visible) if method_def_re is not None else None
        if cls_m and (def_m is None or cls_m.start() <= def_m.start()):
            if cls_name or (def_m is not None and def_m.group(0)[0] in (" ", "\t")):
                return visible[cls_m.start() :].strip()
        if def_m:
            return visible[def_m.start() :].strip()
        if method_name and f"def {method_name}" in visible:
            def_idx = visible.find(f"def {method_name}")
            cls_idx = visible.find(f"class {cls_target}")
            if cls_idx >= 0 and cls_idx < def_idx:
                return visible[cls_idx:].strip()
            return visible[def_idx:].strip()
        if cls_name and cls_m:
            return visible[cls_m.start() :].strip()
    return None


def _sanitized_exec_env() -> Dict[str, str]:
    """Build a minimal sanitized environment (NEVER forward HF_TOKEN / SSH / Admin secrets into exec)."""
    safe_env: Dict[str, str] = {
        "CUDA_VISIBLE_DEVICES": "-1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
    }
    for key in ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TMP", "TEMP", "LANG", "LC_ALL"):
        val = os.environ.get(key)
        if val:
            safe_env[key] = val
    return safe_env


def _verify_python_unittest(completion: str, verifier: Dict[str, Any], timeout_s: float = 3.0) -> float:
    test_code = str(verifier.get("test_code") or "").strip()
    entry_point = str(verifier.get("entry_point") or "").strip()
    setup_code = str(verifier.get("setup_code") or "").strip()
    stdio_raw = verifier.get("stdio_cases")
    stdio_cases: List[Dict[str, str]] = []
    if isinstance(stdio_raw, list) and stdio_raw:
        for c in stdio_raw:
            if not isinstance(c, dict) or not isinstance(c.get("input"), str) or not isinstance(c.get("output"), str):
                return 0.0
            stdio_cases.append({"input": c["input"], "output": c["output"]})

    if not test_code and not stdio_cases:
        return 0.0

    code = _extract_python_code(completion, entry_point=entry_point)
    if not code and stdio_cases:
        visible = strip_think_tags(completion) or str(completion or "")
        vis_s = visible.strip()
        if vis_s and ("input(" in vis_s or "sys.stdin" in vis_s or "print(" in vis_s):
            try:
                ast.parse(vis_s)
                code = vis_s
            except SyntaxError:
                code = None
    if not code:
        return 0.0

    safe_env = _sanitized_exec_env()
    try:
        with tempfile.TemporaryDirectory(prefix="myllm_rlvr_") as tmp_cwd:
            if stdio_cases:
                proc_io = subprocess.run(
                    [sys.executable, "-I", "-c", _STDIO_RUNNER],
                    input=json.dumps({"code": code, "setup_code": setup_code, "cases": stdio_cases}),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    env=safe_env,
                    cwd=tmp_cwd,
                    timeout=timeout_s,
                )
                if proc_io.returncode != 0 or proc_io.stdout.strip() != "PASS":
                    return 0.0
            if test_code:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", _UNITTEST_RUNNER],
                    input=json.dumps({"code": code, "test_code": test_code, "setup_code": setup_code}),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    env=safe_env,
                    cwd=tmp_cwd,
                    timeout=timeout_s,
                )
                if proc.returncode != 0 or proc.stdout.strip() != "PASS":
                    return 0.0
            return 1.0
    except Exception:
        return 0.0


_NODE_SANDBOX_RUNNER = r"""
const vm = require("node:vm");
const fs = require("node:fs");
const code = fs.readFileSync(0, "utf8");
const logs = [];
const fmtArg = (v) => {
  if (typeof v === "bigint") return v.toString();
  if (typeof v === "string") return v;
  if (v === undefined) return "undefined";
  try {
    return JSON.stringify(v, (_, x) => (typeof x === "bigint" ? x.toString() : x));
  } catch {
    return String(v);
  }
};
const safeVal = (v, seen = new WeakSet()) => {
  if (v === null || v === undefined) return v;
  const t = typeof v;
  if (t === "boolean" || t === "string") return v;
  if (t === "number") return Number.isFinite(v) ? v : String(v);
  if (t === "bigint") return v.toString();
  if (t === "function") return "[Function]";
  if (t === "symbol") return String(v);
  if (t === "object") {
    if (seen.has(v)) return "[Circular]";
    seen.add(v);
    if (Array.isArray(v)) return v.map((x) => safeVal(x, seen));
    if (v instanceof Date) return v.toISOString();
    if (v instanceof RegExp) return String(v);
    const out = {};
    for (const k of Object.keys(v)) out[k] = safeVal(v[k], seen);
    return out;
  }
  return String(v);
};
const sandbox = {
  Math, Number, BigInt, String, Boolean, Array, Object, JSON, Date, RegExp, Map, Set,
  parseInt, parseFloat, isNaN, isFinite,
  console: {
    log: (...a) => { logs.push(a.map(fmtArg).join(" ")); },
    warn: (...a) => { logs.push(a.map(fmtArg).join(" ")); },
    error: (...a) => { logs.push(a.map(fmtArg).join(" ")); },
  },
};
const ctx = vm.createContext(sandbox, { codeGeneration: { strings: false, wasm: false } });
const timeoutMs = 1500;
let res;
try {
  let script;
  try {
    script = new vm.Script("(function(){\nreturn (\n" + code + "\n);\n})()");
  } catch (e) {
    if (e instanceof SyntaxError) {
      script = new vm.Script("(function(){\n" + code + "\n})()");
    } else {
      throw e;
    }
  }
  res = script.runInContext(ctx, { timeout: timeoutMs });
  const hasRes = res !== undefined;
  const normRes = hasRes ? safeVal(res) : null;
  process.stdout.write(JSON.stringify({ ok: true, hasResult: hasRes, result: normRes, stdout: logs.join("\n") }));
} catch (err) {
  process.stdout.write(JSON.stringify({ ok: false, error: (err && err.name ? err.name + ": " : "") + (err && err.message ? err.message : String(err)) }));
}
"""

_PY_ARITH_FUNCS: Dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "factorial": lambda n: math.factorial(int(n)) if 0 <= int(n) <= 170 and int(n) == n else (_ for _ in ()).throw(ValueError("factorial range")),
}
_PY_ARITH_CONSTS: Dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _eval_py_ast_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_py_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError("Unsupported literal")
    if isinstance(node, ast.Name):
        k = node.id.lower()
        if k in _PY_ARITH_CONSTS:
            return _PY_ARITH_CONSTS[k]
        raise ValueError(f"Unknown name {node.id}")
    if isinstance(node, ast.UnaryOp):
        v = _eval_py_ast_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError("Unsupported unary op")
    if isinstance(node, ast.BinOp):
        l = _eval_py_ast_node(node.left)
        r = _eval_py_ast_node(node.right)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.Div):
            return l / r
        if isinstance(node.op, ast.FloorDiv):
            return l // r
        if isinstance(node.op, ast.Mod):
            return l % r
        if isinstance(node.op, ast.Pow):
            if abs(float(r)) > 1000.0:
                raise ValueError("Exponent too large")
            return l ** r
        raise ValueError("Unsupported binop")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id.lower()
        if fn in _PY_ARITH_FUNCS and not node.keywords:
            return _PY_ARITH_FUNCS[fn](*(_eval_py_ast_node(a) for a in node.args))
    raise ValueError("Unsupported expression")


def _eval_python_arith_fallback(code: str) -> Dict[str, Any]:
    expr = str(code or "").strip().rstrip(";").strip()
    if expr.startswith("return "):
        expr = expr[len("return ") :].strip()
    expr = re.sub(r"\bMath\.(PI|E)\b", lambda m: m.group(1).lower(), expr)
    expr = re.sub(r"\bMath\.([A-Za-z0-9_]+)\b", r"\1", expr)
    expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**")
    if not expr or len(expr) > 256:
        return {"error": "Empty or oversized arithmetic fallback"}
    try:
        val = _eval_py_ast_node(ast.parse(expr, mode="eval"))
        if isinstance(val, float):
            if not math.isfinite(val):
                return {"error": "Non-finite arithmetic result"}
            if val.is_integer() and abs(val) < 1e15:
                val = int(val)
            else:
                val = round(val, 10)
        return {"result": val}
    except Exception as exc:
        return {"error": str(exc)}


@functools.lru_cache(maxsize=2048)
def _eval_js_sandbox_cached(code: str) -> str:
    raw = str(code or "")
    if len(raw) > 16384:
        return json.dumps({"error": "Code too large"})
    src = raw.strip()
    if not src:
        return json.dumps({"error": "Empty code"})
    node_bin = shutil.which("node")
    if not node_bin:
        return json.dumps(_eval_python_arith_fallback(src), ensure_ascii=False)
    safe_env: Dict[str, str] = {"NODE_NO_WARNINGS": "1"}
    for key in ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TMP", "TEMP", "LANG", "LC_ALL"):
        val = os.environ.get(key)
        if val:
            safe_env[key] = val
    try:
        proc = subprocess.run(
            [node_bin, "--disallow-code-generation-from-strings", "-e", _NODE_SANDBOX_RUNNER],
            input=src,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=safe_env,
            timeout=2.5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout.strip())
            if not parsed.get("ok"):
                return json.dumps({"error": parsed.get("error", "JS execution failed")}, ensure_ascii=False)
            out: Dict[str, Any] = {}
            if parsed.get("hasResult"):
                out["result"] = parsed.get("result")
            if parsed.get("stdout"):
                out["stdout"] = parsed.get("stdout")
            if "result" not in out and "stdout" not in out:
                out["result"] = None
                out["stdout"] = ""
            return json.dumps(out, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)
    return json.dumps({"error": "Node sandbox execution failed"})


def _eval_js_sandbox(code: str) -> Dict[str, Any]:
    return json.loads(_eval_js_sandbox_cached(str(code or "")))


def _js_results_match(actual_res: Dict[str, Any], expected: Any) -> bool:
    if not isinstance(actual_res, dict) or "error" in actual_res:
        return False
    candidates: List[Any] = []
    if "result" in actual_res and actual_res["result"] is not None:
        candidates.append(actual_res["result"])
    if actual_res.get("stdout"):
        stdout_s = str(actual_res["stdout"]).strip()
        candidates.append(stdout_s)
        for line in reversed(stdout_s.splitlines()):
            ls = line.strip()
            if ls:
                candidates.append(ls)
                break
    if not candidates:
        return False

    for cand in candidates:
        if isinstance(expected, bool):
            if isinstance(cand, bool) and cand is expected:
                return True
            if isinstance(cand, str) and cand.strip().lower() == ("true" if expected else "false"):
                return True
            continue
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            if isinstance(cand, (int, float)) and not isinstance(cand, bool):
                if abs(float(cand) - float(expected)) <= 1e-6:
                    return True
            elif isinstance(cand, str):
                try:
                    if str(int(cand.strip())) == str(expected):
                        return True
                except ValueError:
                    pass
                try:
                    if abs(float(cand.strip()) - float(expected)) <= 1e-6:
                        return True
                except ValueError:
                    pass
            continue
        if isinstance(expected, str):
            exp_s = expected.strip()
            if isinstance(cand, str):
                if cand.strip() == exp_s:
                    return True
            elif str(cand).strip() == exp_s:
                return True
            try:
                if abs(float(str(cand).strip()) - float(exp_s)) <= 1e-6:
                    return True
            except ValueError:
                pass
            continue
        if cand == expected:
            return True
        try:
            if json.dumps(cand, sort_keys=True, ensure_ascii=False) == json.dumps(expected, sort_keys=True, ensure_ascii=False):
                return True
        except Exception:
            pass
    return False


def _is_nonempty_tool_arg(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, str):
        return bool(val.strip())
    if isinstance(val, (list, dict, tuple, set)):
        return len(val) > 0
    return True


def _call_has_required_keys(call: Dict[str, Any], req_keys: Sequence[str]) -> bool:
    if not req_keys:
        return True
    args = call.get("arguments")
    if not isinstance(args, dict):
        return False
    return all(k in args and _is_nonempty_tool_arg(args[k]) for k in req_keys)


_BUILTIN_RLVR_TOOLS = frozenset({"get_current_time", "code_sandbox", "web_search"})


def _verify_tool_call(completion: str, verifier: Dict[str, Any]) -> float:
    full = str(completion or "")
    for bad in verifier.get("forbidden_substrings") or []:
        if bad and bad in full:
            return 0.0

    if (
        full.count("<think>") != full.count("</think>")
        or ("<think>" in full and full.rfind("<think>") > full.rfind("</think>"))
    ):
        return 0.0

    visible = strip_think_tags(full)
    if not visible:
        return 0.0

    calls = parse_tool_calls(visible)
    if not calls:
        return 0.0

    expected_tools = verifier.get("expected_tools")
    req_vals = [str(v) for v in (verifier.get("required_arg_values") or []) if str(v).strip()]
    has_exp_res = "expected_result" in verifier and verifier["expected_result"] is not None

    allowed_raw = verifier.get("allowed_tools")
    allowed_tools: List[str] = (
        [str(t).strip() for t in allowed_raw if isinstance(t, str) and t.strip()]
        if isinstance(allowed_raw, list)
        else []
    )
    allowed_set = set(allowed_tools)
    req_arg_keys = [
        str(k).strip()
        for k in (verifier.get("required_arg_keys") or [])
        if isinstance(k, str) and k.strip()
    ]
    is_universal = bool(verifier.get("universal_schema")) or bool(allowed_tools)

    if is_universal:
        if allowed_set and any(str(c.get("name") or "").strip() not in allowed_set for c in calls):
            return 0.0
    else:
        if any(str(c.get("name") or "").strip() not in _BUILTIN_RLVR_TOOLS for c in calls):
            return 0.0

    if isinstance(expected_tools, list) and expected_tools:
        exp_names = [str(t).strip() for t in expected_tools if str(t).strip()]
        if not exp_names:
            return 0.0
        if not is_universal and any(t not in _BUILTIN_RLVR_TOOLS for t in exp_names):
            return 0.0
        if is_universal and allowed_set and any(t not in allowed_set for t in exp_names):
            return 0.0
        exp_counts = Counter(exp_names)
        got_counts = Counter(str(c.get("name") or "").strip() for c in calls)
        if any(got_counts[t] < cnt for t, cnt in exp_counts.items()):
            return 0.0
        matched_multi = [c for c in calls if str(c.get("name") or "").strip() in exp_counts]
        if req_arg_keys:
            if len(exp_counts) == 1:
                if not matched_multi or not all(_call_has_required_keys(c, req_arg_keys) for c in matched_multi):
                    return 0.0
            else:
                for k in req_arg_keys:
                    if not any(
                        isinstance(c.get("arguments"), dict)
                        and k in c["arguments"]
                        and _is_nonempty_tool_arg(c["arguments"][k])
                        for c in matched_multi
                    ):
                        return 0.0
        if not is_universal:
            for c in calls:
                if c.get("name") == "code_sandbox":
                    c_args = c.get("arguments") or {}
                    if not isinstance(c_args.get("code"), str) or not c_args["code"].strip():
                        return 0.0
            if has_exp_res:
                sb_calls = [c for c in calls if c.get("name") == "code_sandbox"]
                if sb_calls and not any(
                    _js_results_match(_eval_js_sandbox((c.get("arguments") or {}).get("code", "")), verifier["expected_result"])
                    for c in sb_calls
                ):
                    return 0.0
        if not req_vals:
            return 1.0
        all_args_str = json.dumps([c.get("arguments") or {} for c in calls], ensure_ascii=False).lower()
        hits = sum(1 for v in req_vals if v.lower() in all_args_str)
        if hits == len(req_vals):
            return 1.0
        return 0.25

    expected_tool = str(verifier.get("expected_tool") or "").strip()
    if not is_universal and expected_tool not in _BUILTIN_RLVR_TOOLS:
        return 0.0
    if is_universal and allowed_set and expected_tool and expected_tool not in allowed_set:
        return 0.0
    if expected_tool:
        matched_calls = [c for c in calls if c.get("name") == expected_tool]
    elif is_universal and allowed_set:
        matched_calls = [c for c in calls if str(c.get("name") or "").strip() in allowed_set]
    else:
        matched_calls = []
    if not matched_calls:
        return 0.0

    if is_universal:
        key_matched = [c for c in matched_calls if _call_has_required_keys(c, req_arg_keys)]
        if not key_matched:
            return 0.0
        if not req_vals:
            return 1.0
        for c in key_matched:
            args_str = json.dumps(c.get("arguments") or {}, ensure_ascii=False).lower()
            if sum(1 for v in req_vals if v.lower() in args_str) == len(req_vals):
                return 1.0
        return 0.25

    if expected_tool == "code_sandbox":
        valid_sb = [
            c for c in matched_calls
            if isinstance((c.get("arguments") or {}).get("code"), str) and (c.get("arguments") or {})["code"].strip()
        ]
        if not valid_sb:
            return 0.0
        if has_exp_res:
            for c in valid_sb:
                if _js_results_match(_eval_js_sandbox((c.get("arguments") or {})["code"]), verifier["expected_result"]):
                    return 1.0
            return 0.0
        if req_vals:
            for c in valid_sb:
                code_str = (c.get("arguments") or {})["code"]
                pred_res = _eval_js_sandbox(code_str)
                exp_res = _eval_js_sandbox(req_vals[0])
                if (
                    "error" not in pred_res
                    and "error" not in exp_res
                    and "result" in exp_res
                    and exp_res["result"] is not None
                    and _js_results_match(pred_res, exp_res["result"])
                ):
                    return 1.0
                args_str = json.dumps(c.get("arguments") or {}, ensure_ascii=False).lower()
                if sum(1 for v in req_vals if v.lower() in args_str) == len(req_vals):
                    return 1.0
            return 0.25
        for c in valid_sb:
            res = _eval_js_sandbox((c.get("arguments") or {})["code"])
            if "error" not in res:
                return 1.0
        return 0.25

    if req_arg_keys:
        matched_calls = [c for c in matched_calls if _call_has_required_keys(c, req_arg_keys)]
        if not matched_calls:
            return 0.0

    matched_call = matched_calls[0]
    if not req_vals:
        return 1.0

    args = matched_call.get("arguments") or {}
    args_str = json.dumps(args, ensure_ascii=False).lower()
    hits = sum(1 for v in req_vals if v.lower() in args_str)
    if hits == len(req_vals):
        return 1.0
    return 0.25


def _verify_visible_values(completion: str, verifier: Dict[str, Any]) -> float:
    full = str(completion or "")
    forbidden = verifier.get("forbidden_substrings") or []
    for bad in forbidden:
        if bad and bad in full:
            return 0.0

    visible = strip_think_tags(full)
    if not visible:
        return 0.0

    req_vals = [str(v) for v in (verifier.get("required_values") or []) if str(v).strip()]
    if not req_vals:
        if (
            str(verifier.get("type") or "").strip() == "no_tool_call"
            and bool(verifier.get("universal_schema"))
            and isinstance(forbidden, list)
            and "<tool_call>" in forbidden
        ):
            if (
                full.count("<think>") != full.count("</think>")
                or ("<think>" in full and full.rfind("<think>") > full.rfind("</think>"))
            ):
                return 0.0
            if "<tool_call>" in full or "</tool_call>" in full:
                return 0.0
            vis_s = visible.strip()
            if len(vis_s) < 8:
                return 0.0
            if contains_refusal_cliche(vis_s) or contains_identity_contamination(vis_s):
                return 0.0
        return 1.0

    vis_lower = visible.lower()
    vis_nocomma = vis_lower.replace(",", "")
    hits = 0
    for val in req_vals:
        vl = val.lower()
        if vl in vis_lower or vl.replace(",", "") in vis_nocomma:
            hits += 1
    return float(hits) / float(len(req_vals))


IFEVAL_SUPPORTED_FUNCS: Tuple[str, ...] = (
    "validate_lowercase",
    "validate_uppercase",
    "validate_forbidden_words",
    "validate_word_constraint",
    "verify_paragraph_count",
    "validate_paragraphs",
    "validate_end",
    "validate_json_format",
    "validate_no_commas",
    "verify_keyword_frequency",
    "validate_quotation",
    "validate_highlighted_sections",
    "validate_repeat_prompt",
    "verify_letter_frequency",
    "validate_frequency_capital_words",
    "verify_sentence_constraint",
    "validate_sections",
    "validate_choice",
    "validate_title",
    "validate_placeholders",
    "verify_bullet_points",
    "validate_two_responses",
    "verify_postscript",
    "verify_keywords",
)
_IFEVAL_SUPPORTED_SET = frozenset(IFEVAL_SUPPORTED_FUNCS)
_IFEVAL_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.", re.IGNORECASE)
_IFEVAL_DECIMAL_RE = re.compile(r"(?<=\d)\.(?=\d)")


def _ifeval_word_pattern(term: str) -> str:
    esc = re.escape(term)
    left = r"\b" if term and (term[0].isalnum() or term[0] == "_") else ""
    right = r"\b" if term and (term[-1].isalnum() or term[-1] == "_") else ""
    return f"{left}{esc}{right}"


def _ifeval_match_quantifier(count: int, target: int, quantifier: Optional[str]) -> bool:
    q = str(quantifier or "at least").strip().lower()
    if q in ("at least", "at_least", ">="):
        return count >= target
    if q in ("at most", "at_most", "<="):
        return count <= target
    if q in ("less than", "less_than", "<"):
        return count < target
    if q in ("around", "approximately", "about"):
        tol = max(1, int(round(0.1 * max(target, 0))))
        return abs(count - target) <= tol
    if q in ("exact", "exactly", "=="):
        return count == target
    return count >= target


def _ifeval_count_sentences(text: str) -> int:
    s = _IFEVAL_ABBREV_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), text)
    s = _IFEVAL_DECIMAL_RE.sub("<DOT>", s)
    parts = [p.strip() for p in re.split(r"(?:[.!?]+(?:\s+|$)|[。！？]+)", s) if p.strip()]
    return sum(1 for p in parts if re.search(r"[\w\u4e00-\u9fff]", p))


def _verify_ifeval_constraints(completion: str, verifier: Dict[str, Any]) -> float:
    full = str(completion or "")
    if (
        full.count("<think>") != full.count("</think>")
        or ("<think>" in full and full.rfind("<think>") > full.rfind("</think>"))
    ):
        return 0.0
    visible = strip_think_tags(full)
    if not visible or not visible.strip():
        return 0.0

    params: Dict[str, Any] = {}
    if isinstance(verifier.get("kwargs"), dict):
        params.update(verifier["kwargs"])
    params.update(verifier)

    func_name = str(params.get("func_name") or "").strip()
    if func_name not in _IFEVAL_SUPPORTED_SET:
        return 0.0

    vis = visible.strip()

    try:
        if func_name == "validate_lowercase":
            return 1.0 if (any(ch.isalpha() for ch in vis) and not any(ch.isupper() for ch in vis)) else 0.0

        if func_name == "validate_uppercase":
            return 1.0 if (any(ch.isalpha() for ch in vis) and not any(ch.islower() for ch in vis)) else 0.0

        if func_name == "validate_forbidden_words":
            fw = params.get("forbidden_words")
            if isinstance(fw, str):
                fw = [x.strip() for x in fw.split(",") if x.strip()]
            if not isinstance(fw, list) or not fw:
                return 0.0
            for w in fw:
                ws = str(w).strip()
                if ws and re.search(_ifeval_word_pattern(ws), vis, re.IGNORECASE):
                    return 0.0
            return 1.0

        if func_name == "validate_word_constraint":
            n = int(params["N"])
            q = params.get("quantifier") or "at least"
            word_count = len(re.findall(r"\w+", vis))
            return 1.0 if _ifeval_match_quantifier(word_count, n, q) else 0.0

        if func_name == "verify_paragraph_count":
            n = int(params["N"])
            raw_parts = [p.strip() for p in re.split(r"\s*\*\s*\*\s*\*\s*", vis)]
            return 1.0 if (len(raw_parts) == n and all(bool(p) for p in raw_parts)) else 0.0

        if func_name == "validate_paragraphs":
            n = int(params["N"])
            idx = int(params["i"])
            first_word = str(params.get("first_word") or "").strip()
            if not first_word or n <= 0 or idx < 1 or idx > n:
                return 0.0
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", vis.replace("\r\n", "\n")) if p.strip()]
            if len(paragraphs) != n:
                return 0.0
            tokens = paragraphs[idx - 1].lstrip().split()
            if not tokens:
                return 0.0
            punct = ".,!?;:\"'`()[]{}*"
            got_first = tokens[0].strip(punct).lower()
            exp_first = first_word.strip(punct).lower()
            return 1.0 if (got_first == exp_first and bool(exp_first)) else 0.0

        if func_name == "validate_end":
            end_phrase = str(params.get("end_phrase") or "").strip()
            if not end_phrase:
                return 0.0
            cand = vis
            if not end_phrase.endswith('"') and cand.endswith('"'):
                cand = cand[:-1].rstrip()
            return 1.0 if cand.lower().endswith(end_phrase.lower()) else 0.0

        if func_name == "validate_json_format":
            cand = vis
            if cand.startswith("```"):
                cand = re.sub(r"^```(?:json)?\s*", "", cand, flags=re.IGNORECASE)
                cand = re.sub(r"\s*```$", "", cand).strip()
            parsed = json.loads(cand)
            return 1.0 if isinstance(parsed, (dict, list)) else 0.0

        if func_name == "validate_no_commas":
            return 1.0 if ("," not in vis) else 0.0

        if func_name == "verify_keyword_frequency":
            word = str(params.get("word") or "").strip()
            n = int(params["N"])
            if not word:
                return 0.0
            cnt = len(re.findall(_ifeval_word_pattern(word), vis, re.IGNORECASE))
            q = params.get("quantifier")
            if q:
                return 1.0 if _ifeval_match_quantifier(cnt, n, q) else 0.0
            return 1.0 if cnt == n else 0.0

        if func_name == "validate_quotation":
            return 1.0 if (len(vis) >= 2 and vis.startswith('"') and vis.endswith('"')) else 0.0

        if func_name == "validate_highlighted_sections":
            n = int(params["N"])
            matches = re.findall(r"\*\*([^\n*]+)\*\*|\*([^\n*]+)\*", vis)
            cnt = sum(1 for a, b in matches if (a or b).strip())
            return 1.0 if cnt >= n else 0.0

        if func_name == "validate_repeat_prompt":
            orig = str(params.get("original_prompt") or "").strip()
            if not orig:
                return 0.0
            vis_low = vis.lower()
            orig_low = orig.lower()
            starts = vis_low.startswith(orig_low) or _WS_RE.sub(" ", vis_low).startswith(_WS_RE.sub(" ", orig_low))
            return 1.0 if (starts and len(_WS_RE.sub(" ", vis)) > len(_WS_RE.sub(" ", orig))) else 0.0

        if func_name == "verify_letter_frequency":
            letter = str(params.get("letter") or "").strip().lower()
            n = int(params["N"])
            if len(letter) != 1:
                return 0.0
            cnt = vis.lower().count(letter)
            q = params.get("quantifier")
            if q:
                return 1.0 if _ifeval_match_quantifier(cnt, n, q) else 0.0
            return 1.0 if cnt == n else 0.0

        if func_name == "validate_frequency_capital_words":
            n = int(params["N"])
            q = params.get("quantifier") or "at least"
            cap_words = [w for w in re.findall(r"\w+", vis) if w.isupper() and any(ch.isalpha() for ch in w)]
            return 1.0 if _ifeval_match_quantifier(len(cap_words), n, q) else 0.0

        if func_name == "verify_sentence_constraint":
            n = int(params["N"])
            q = params.get("quantifier") or "at least"
            scount = _ifeval_count_sentences(vis)
            return 1.0 if _ifeval_match_quantifier(scount, n, q) else 0.0

        if func_name == "validate_sections":
            n = int(params["N"])
            splitter = str(params.get("section_splitter") or "").strip()
            if not splitter:
                return 0.0
            matches = re.findall(rf"(?m)(?:^|\s){re.escape(splitter)}\s*[A-Za-z0-9]+", vis)
            return 1.0 if len(matches) == n else 0.0

        if func_name == "validate_choice":
            raw_opts = params.get("options")
            if isinstance(raw_opts, list):
                opts = [str(o).strip() for o in raw_opts if str(o).strip()]
            else:
                opt_str = str(raw_opts or "").strip()
                if "/" in opt_str:
                    opts = [o.strip() for o in opt_str.split("/") if o.strip()]
                elif "," in opt_str:
                    opts = [o.strip() for o in opt_str.split(",") if o.strip()]
                elif " or " in opt_str:
                    opts = [o.strip() for o in opt_str.split(" or ") if o.strip()]
                else:
                    opts = [opt_str] if opt_str else []
            if not opts:
                return 0.0
            vis_low = vis.lower()
            if vis_low in [o.lower() for o in opts]:
                return 1.0
            matched = 0
            for opt in opts:
                ol = opt.lower()
                pat = _ifeval_word_pattern(ol)
                if re.search(pat, vis_low):
                    matched += 1
            return 1.0 if matched == 1 else 0.0

        if func_name == "validate_title":
            for inner in re.findall(r"<<([^<>\n]+)>>", vis):
                if inner.strip():
                    return 1.0
            return 0.0

        if func_name == "validate_placeholders":
            n = int(params["N"])
            matches = [m for m in re.findall(r"\[([^\[\]\n]+)\]", vis) if m.strip()]
            return 1.0 if len(matches) >= n else 0.0

        if func_name == "verify_bullet_points":
            n = int(params["N"])
            bullets = re.findall(r"(?m)^[ \t]*(?:\*(?!\*)|-)[ \t]+\S", vis)
            return 1.0 if len(bullets) == n else 0.0

        if func_name == "validate_two_responses":
            parts = [p.strip() for p in vis.split("******")]
            return 1.0 if (len(parts) == 2 and bool(parts[0]) and bool(parts[1]) and parts[0].lower() != parts[1].lower()) else 0.0

        if func_name == "verify_postscript":
            marker = str(params.get("postscript_marker") or "").strip()
            if not marker:
                return 0.0
            candidates = [marker]
            if marker.lower() == "ps:":
                candidates.extend(["P.S.:", "P.S."])
            for cand_m in candidates:
                m = re.search(rf"(?is)(?:^|\n|\s){re.escape(cand_m)}\s*\S+", vis)
                if m and vis[: m.start()].strip():
                    return 1.0
            return 0.0

        if func_name == "verify_keywords":
            kw_list = params.get("keyword_list")
            if isinstance(kw_list, str):
                kw_list = [k.strip() for k in kw_list.split(",") if k.strip()]
            if not isinstance(kw_list, list):
                return 0.0
            kws = [str(k).strip() for k in kw_list if str(k).strip()]
            if not kws:
                return 0.0
            vis_low = vis.lower()
            return 1.0 if all(k.lower() in vis_low for k in kws) else 0.0
    except Exception:
        return 0.0

    return 0.0


def verify_rlvr_completion(
    completion: str,
    verifier: Dict[str, Any],
    *,
    format_weight: float = 0.15,
    code_timeout_s: float = 3.0,
) -> Tuple[float, float, float]:
    """
    Compute deterministic verifiable RLVR reward `(total_reward, task_reward, format_reward)`
    across math, executable Python unit tests / stdio cases, built-in & universal schema
    tool calling tasks, IFEval instruction constraints, and optional effort-aware length
    shaping (`verifier["reasoning_effort"]`).
    """
    vtype = str((verifier or {}).get("type") or "").strip()
    if vtype == "math_exact":
        task_r = _verify_math_exact(completion, verifier)
    elif vtype == "python_unittest":
        task_r = _verify_python_unittest(completion, verifier, timeout_s=code_timeout_s)
    elif vtype == "tool_call":
        task_r = _verify_tool_call(completion, verifier)
    elif vtype in ("tool_response_faithful", "no_tool_call"):
        task_r = _verify_visible_values(completion, verifier)
    elif vtype == "ifeval_constraints":
        task_r = _verify_ifeval_constraints(completion, verifier)
    else:
        task_r = 0.0

    fmt_r = score_think_format(completion, verifier_type=vtype)
    fw = min(max(float(format_weight), 0.0), 0.5)
    base_total = (1.0 - fw) * task_r + fw * fmt_r
    effort = str((verifier or {}).get("reasoning_effort") or "").strip().lower()
    if task_r > 0.0 and effort in ("low", "medium", "high"):
        base_total += score_effort_length(completion, effort)
    total_r = max(0.0, min(1.0, base_total))
    return float(total_r), float(task_r), float(fmt_r)


def format_grpo_prompt(messages: Sequence[Dict[str, str]]) -> str:
    """Format ChatML prompt messages ending with `<|im_start|>assistant\\n`."""
    parts: List[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip()
        content = str(msg.get("content", ""))
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


class GRPODataset(Dataset):
    """Dataset of verifiable RLVR prompts (`grpo_train.jsonl` / `grpo_val.jsonl`)."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: BilingualTokenizer,
        max_prompt_len: int = 2048,
        allowed_difficulties: Optional[Sequence[str]] = None,
    ) -> None:
        self.path = Path(jsonl_path)
        self.tokenizer = tokenizer
        self.max_prompt_len = int(max_prompt_len)
        self.allowed_difficulties: Optional[set[str]] = (
            {str(d).strip().lower() for d in allowed_difficulties if str(d).strip()}
            if allowed_difficulties is not None
            else None
        )
        self.items: List[Dict[str, Any]] = []
        if not self.path.exists():
            raise FileNotFoundError(f"GRPO dataset not found: {self.path}")

        with self.path.open("r", encoding="utf-8") as f:
            for raw in f:
                s = raw.strip()
                if not s:
                    continue
                obj = json.loads(s)
                prompt_msgs = obj.get("prompt")
                verifier = obj.get("verifier")
                if not isinstance(prompt_msgs, list) or not prompt_msgs or not isinstance(verifier, dict):
                    continue
                difficulty = str(obj.get("difficulty") or "medium").strip().lower()
                if self.allowed_difficulties is not None and difficulty not in self.allowed_difficulties:
                    continue
                prompt_text = format_grpo_prompt(prompt_msgs)
                prompt_ids = tokenizer.encode(prompt_text, add_bos=False)
                if len(prompt_ids) < 2 or len(prompt_ids) > self.max_prompt_len:
                    continue
                self.items.append(
                    {
                        "id": str(obj.get("id", f"grpo_{len(self.items)}")),
                        "domain": str(obj.get("domain", "general")),
                        "difficulty": difficulty,
                        "source": str(obj.get("source", "unknown")),
                        "prompt_messages": prompt_msgs,
                        "prompt_ids": prompt_ids,
                        "verifier": verifier,
                    }
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


def grpo_collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {"items": list(batch)}
