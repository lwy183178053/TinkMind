"""
Built-in lightweight Agent Tools for TinkMind Web UI & Chat API.

Keeps the schema deliberately compact across 3 production tools so context overhead
stays minimal at 4K/8K and negligible across TinkMind-1.3B's 64K/128K context:
  1. `web_search`        — Live web search matching TinkMind-1.3B Search-Agent training schema (`query`, `top_k`)
  2. `get_current_time`  — Exact local/timezone date, time, weekday, and unix timestamp
  3. `code_sandbox`      — Isolated Node.js VM JavaScript sandbox (`return`, `console.log`, `BigInt`, `Math`, `Date`, `JSON`, `RegExp`)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
import json
import re
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

_SANDBOX_MAX_CODE_CHARS = 16384
_SANDBOX_TIMEOUT_MS = 3000

BUILTIN_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "web_search",
        "description": "实时联网搜索。遇不确定事实、最新资讯、天气或需查证信息时调用。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
                "top_k": {"type": "integer", "description": "返回条数（1-8，默认 5）"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_current_time",
        "description": "获取当前精确日期、时间与星期。",
        "parameters": {
            "type": "object",
            "properties": {
                "timezone": {"type": "string", "description": "IANA 时区，默认 Asia/Shanghai"},
            },
            "required": [],
        },
    },
    {
        "name": "code_sandbox",
        "description": "安全JS沙箱：执行数学、BigInt、正则、日期、JSON处理，用return或console.log输出",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "JavaScript代码（支持return、console.log、Math、BigInt、Date、JSON、RegExp）",
                },
            },
            "required": ["code"],
        },
    },
]

BUILTIN_TOOL_META: List[Dict[str, str]] = [
    {"name": "web_search", "label": "联网搜索", "description": "实时联网检索新闻、天气与百科事实"},
    {"name": "get_current_time", "label": "当前时间", "description": "获取精确日期、时间、星期与时区"},
    {"name": "code_sandbox", "label": "代码沙箱", "description": "安全 JS 沙箱：精确计算、BigInt、正则、日期与数据处理"},
]


def build_tools_system_prompt(user_system_prompt: Optional[str] = None) -> str:
    """Build compact training-aligned system prompt injecting TinkMind's built-in tool schemas."""
    schema_json = json.dumps(BUILTIN_TOOL_SCHEMAS, ensure_ascii=False, separators=(",", ":"))
    core = (
        "你是 TinkMind，严谨、诚实且善于使用工具的智能助手。\n"
        "原则：确定常识与编程直接回答；遇到实时信息、时间日期、复杂计算或不确定事实，"
        "先用 <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call> 调用工具查证后再作答，绝不编造。\n"
        f"<|tool_list_start|>\n{schema_json}\n<|tool_list_end|>"
    )
    if user_system_prompt and user_system_prompt.strip():
        return f"{user_system_prompt.strip()}\n\n{core}"
    return core


def parse_tool_call_payload(raw_body: str) -> Optional[Dict[str, Any]]:
    """Parse a single `<tool_call>` body (with optional markdown fence) into `{"name": str, "arguments": dict}`."""
    body = str(raw_body or "").strip()
    if not body:
        return None
    if body.startswith("```"):
        body = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", body)
        body = re.sub(r"\s*```$", "", body).strip()
    try:
        obj = json.loads(body)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    raw_name = obj.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    args = obj.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {"raw": args}
    if not isinstance(args, dict):
        args = {}
    return {"name": raw_name.strip(), "arguments": args}


def parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Extract valid `<tool_call>{...}</tool_call>` payloads from model output."""
    calls: List[Dict[str, Any]] = []
    if not text or "<tool_call>" not in text:
        return calls
    for m in _TOOL_CALL_RE.finditer(text):
        payload = parse_tool_call_payload(m.group(1))
        if payload is not None:
            calls.append(payload)
    return calls


def strip_tool_call_blocks(text: str) -> str:
    """Remove `<tool_call>...</tool_call>` blocks from assistant text for clean display."""
    if not text:
        return ""
    cleaned = _TOOL_CALL_RE.sub("", text)
    # Strip any trailing incomplete `<tool_call>` fragment when generation cut off mid-call
    idx = cleaned.find("<tool_call>")
    if idx != -1:
        cleaned = cleaned[:idx]
    return cleaned.strip()


def extract_visible_answer(raw_text: str, fallback_text: str = "") -> str:
    """
    Extract clean final visible assistant answer from `raw_text`, stripping closed
    `<think>...</think>` blocks, unclosed `<think>...` tails, and `<tool_call>` tags.
    """
    src = str(raw_text or "")
    if "<think>" not in src and "</think>" not in src and "<tool_call>" not in src:
        return strip_tool_call_blocks(str(fallback_text or src))
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", src)
    open_idx = cleaned.find("<think>")
    if open_idx != -1:
        cleaned = cleaned[:open_idx]
    cleaned = cleaned.replace("</think>", "")
    return strip_tool_call_blocks(cleaned)


# ==================== Tool 1: Isolated Node.js VM Code Sandbox ====================

_NODE_SANDBOX_RUNNER = r"""
"use strict";
const fs = require("node:fs");
const vm = require("node:vm");

const MAX_OUT = 8192;
const MAX_RES = 16384;
const TIMEOUT_MS = 3000;
let stdout = "";
let stdoutTrunc = false;

function safeVal(val, depth, seen) {
  if (val === null || val === undefined) return val;
  const t = typeof val;
  if (t === "boolean" || t === "string") return val;
  if (t === "bigint") return val.toString();
  if (t === "number") return Number.isFinite(val) ? val : String(val);
  if (t === "symbol" || t === "function") return String(val);

  const tag = Object.prototype.toString.call(val);
  if (tag === "[object Date]") {
    return Number.isNaN(val.getTime()) ? "Invalid Date" : val.toISOString();
  }
  if (tag === "[object RegExp]") return val.toString();
  if (tag === "[object Error]") {
    return { name: String(val.name || "Error"), message: String(val.message || "") };
  }
  if (depth >= 6) return "[MaxDepth]";
  if (!seen) seen = new Set();
  if (seen.has(val)) return "[Circular]";
  seen.add(val);
  try {
    if (tag === "[object Set]") {
      const arr = [];
      let idx = 0;
      for (const item of val) {
        if (idx++ >= 200) { arr.push("...(共 " + val.size + " 项)"); break; }
        arr.push(safeVal(item, depth + 1, seen));
      }
      return arr;
    }
    if (tag === "[object Map]") {
      const obj = {};
      let idx = 0;
      for (const [k, v] of val) {
        if (idx++ >= 100) { obj["..."] = "共 " + val.size + " 项"; break; }
        obj[String(k)] = safeVal(v, depth + 1, seen);
      }
      return obj;
    }
    if (Array.isArray(val) || ArrayBuffer.isView(val)) {
      const len = val.length;
      const lim = Math.min(len, 200);
      const arr = new Array(lim);
      for (let i = 0; i < lim; i++) arr[i] = safeVal(val[i], depth + 1, seen);
      if (len > 200) arr.push("...(共 " + len + " 项)");
      return arr;
    }
    const keys = Object.keys(val);
    const lim = Math.min(keys.length, 100);
    const obj = {};
    for (let i = 0; i < lim; i++) obj[keys[i]] = safeVal(val[keys[i]], depth + 1, seen);
    if (keys.length > 100) obj["..."] = "共 " + keys.length + " 项";
    return obj;
  } finally {
    seen.delete(val);
  }
}

function fmtArg(a) {
  if (typeof a === "string") return a;
  if (typeof a === "bigint") return a.toString();
  if (a === null || a === undefined) return String(a);
  try { return JSON.stringify(safeVal(a, 0)); } catch (_) { return String(a); }
}

function logFn() {
  if (stdoutTrunc) return;
  const parts = [];
  for (let i = 0; i < arguments.length; i++) parts.push(fmtArg(arguments[i]));
  const next = (stdout ? stdout + "\n" : "") + parts.join(" ");
  if (next.length > MAX_OUT) {
    stdout = next.slice(0, MAX_OUT) + "\n...(stdout 已截断)";
    stdoutTrunc = true;
  } else {
    stdout = next;
  }
}

const safeConsole = Object.freeze({ log: logFn, info: logFn, warn: logFn, error: logFn });
const sandbox = {
  Math,
  Number,
  BigInt,
  String,
  Boolean,
  Array,
  Object,
  JSON,
  Date,
  RegExp,
  Map,
  Set,
  parseInt,
  parseFloat,
  isNaN,
  isFinite,
  console: safeConsole,
};

function emitPayload(payload) {
  process.stdout.write(JSON.stringify(payload));
}

function finalizeOk(val) {
  const hasResult = val !== undefined;
  if (!hasResult && !stdout) {
    emitPayload({
      result: null,
      stdout: "",
      note: "代码已执行但无输出，请使用 return 返回结果或 console.log() 打印",
    });
    return;
  }
  let safeRes = null;
  if (hasResult) {
    safeRes = safeVal(val, 0);
    try {
      const encoded = JSON.stringify(safeRes);
      if (encoded && encoded.length > MAX_RES) {
        safeRes = encoded.slice(0, MAX_RES) + "...(结果已截断)";
      }
    } catch (_) {
      safeRes = String(val).slice(0, MAX_RES);
    }
  }
  emitPayload({ result: safeRes, stdout });
}

function formatErr(err) {
  if (err && typeof err === "object") {
    const name = err.name ? String(err.name) : "Error";
    const msg = err.message ? String(err.message) : String(err);
    return msg.startsWith(name + ":") ? msg : (name + ": " + msg);
  }
  return "Error: " + String(err);
}

try {
  const code = fs.readFileSync(0, "utf8");
  const ctx = vm.createContext(sandbox, {
    codeGeneration: { strings: false, wasm: false },
  });
  let val;
  try {
    val = vm.runInContext(
      "(() => {\n\"use strict\";\nreturn (\n" + code + "\n);\n})()",
      ctx,
      { timeout: TIMEOUT_MS }
    );
  } catch (exprErr) {
    if (exprErr && exprErr.name === "SyntaxError") {
      val = vm.runInContext(
        "(() => {\n\"use strict\";\n" + code + "\n})()",
        ctx,
        { timeout: TIMEOUT_MS }
      );
    } else {
      throw exprErr;
    }
  }

  if (val && typeof val.then === "function") {
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      const out = { error: "Error: Script execution timed out" };
      if (stdout) out.stdout = stdout;
      emitPayload(out);
    }, TIMEOUT_MS);
    Promise.resolve(val).then(
      (resolved) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        finalizeOk(resolved);
      },
      (rejErr) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        const out = { error: formatErr(rejErr) };
        if (stdout) out.stdout = stdout;
        emitPayload(out);
      }
    );
  } else {
    finalizeOk(val);
  }
} catch (err) {
  const out = { error: formatErr(err) };
  if (stdout) out.stdout = stdout;
  emitPayload(out);
}
""".strip()


def tool_code_sandbox(code: str) -> Dict[str, Any]:
    """Execute untrusted JavaScript inside an isolated `node:vm` sandbox (no fs/process/fetch)."""
    src = str(code or "")
    if not src.strip():
        return {"error": "Empty code"}
    if len(src) > _SANDBOX_MAX_CODE_CHARS:
        return {"error": f"代码过长（上限 {_SANDBOX_MAX_CODE_CHARS} 字符）"}

    node_bin = shutil.which("node")
    if not node_bin:
        return {"error": "Node.js runtime unavailable"}

    try:
        proc = subprocess.run(
            [node_bin, "--disallow-code-generation-from-strings", "-e", _NODE_SANDBOX_RUNNER],
            input=src,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=(_SANDBOX_TIMEOUT_MS / 1000.0) + 1.5,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"error": "Error: Sandbox execution timed out"}
    except OSError:
        return {"error": "Node.js runtime unavailable"}
    except Exception as exc:
        return {"error": f"Error: {exc}"}

    raw_out = (proc.stdout or "").strip()
    if raw_out:
        try:
            parsed = json.loads(raw_out)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    err_tail = (proc.stderr or "").strip()
    if err_tail:
        return {"error": err_tail[:500]}
    return {"error": f"Error: Sandbox exited with code {proc.returncode}"}


# ==================== Tool 2: Current Time ====================

_WEEKDAYS_ZH = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
_WEEKDAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def tool_get_current_time(tz_name: Optional[str] = None) -> Dict[str, Any]:
    req_tz = str(tz_name or "Asia/Shanghai").strip() or "Asia/Shanghai"
    tz_obj: Any
    resolved_name = req_tz
    try:
        tz_obj = ZoneInfo(req_tz)
    except Exception:
        # Windows fallback if tzdata package is unavailable for Asia/Shanghai
        if req_tz.lower() in ("asia/shanghai", "asia/beijing", "cst", "utc+8", "beijing"):
            tz_obj = timezone(timedelta(hours=8))
            resolved_name = "Asia/Shanghai (UTC+08:00)"
        elif req_tz.upper() == "UTC":
            tz_obj = timezone.utc
            resolved_name = "UTC"
        else:
            tz_obj = datetime.now().astimezone().tzinfo
            resolved_name = str(tz_obj)

    now = datetime.now(tz_obj)
    wd = now.weekday()
    return {
        "timezone": resolved_name,
        "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": f"{_WEEKDAYS_ZH[wd]} ({_WEEKDAYS_EN[wd]})",
        "unix_timestamp": int(now.timestamp()),
    }


# ==================== Tool 3: Web Search (Multi-Source Fallback) ====================

_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}


class _DDGHtmlParser(HTMLParser):
    """Lightweight stdlib parser for DuckDuckGo HTML search results."""

    def __init__(self) -> None:
        super().__init__()
        self.results: List[Dict[str, str]] = []
        self._in_title = False
        self._in_snippet = False
        self._cur_title: List[str] = []
        self._cur_url: str = ""
        self._cur_snippet: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        cls = attr_map.get("class", "")
        if tag == "a" and "result__a" in cls:
            self._in_title = True
            self._cur_title = []
            self._cur_url = attr_map.get("href", "")
        elif "result__snippet" in cls:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
            title = " ".join("".join(self._cur_title).split()).strip()
            if title:
                self.results.append({"title": title, "url": self._cur_url, "snippet": ""})
        elif self._in_snippet and tag in ("a", "div", "span"):
            self._in_snippet = False
            snip = " ".join("".join(self._cur_snippet).split()).strip()
            if self.results and snip and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snip

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


def _search_bing_rss(query: str, top_k: int, timeout: float = 7.0) -> List[Dict[str, str]]:
    url = f"https://www.bing.com/search?q={urllib.parse.quote(query)}&format=rss&count={top_k}"
    req = urllib.request.Request(url, headers=_HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    root = ET.fromstring(raw)
    out: List[Dict[str, str]] = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        desc = (item.findtext("description") or "").strip()
        link = (item.findtext("link") or "").strip()
        if title or desc:
            out.append({"title": title, "snippet": desc[:320], "url": link})
        if len(out) >= top_k:
            break
    return out


def _search_ddg_html(query: str, top_k: int, timeout: float = 7.0) -> List[Dict[str, str]]:
    url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote(query)}"
    req = urllib.request.Request(url, headers=_HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    parser = _DDGHtmlParser()
    parser.feed(html)
    out: List[Dict[str, str]] = []
    for r in parser.results[:top_k]:
        out.append({"title": r["title"], "snippet": r["snippet"][:320], "url": r["url"]})
    return out


def _search_wikipedia(query: str, top_k: int, timeout: float = 7.0) -> List[Dict[str, str]]:
    has_zh = bool(re.search(r"[\u4e00-\u9fff]", query))
    lang = "zh" if has_zh else "en"
    qs = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": top_k,
            "format": "json",
            "utf8": "1",
        }
    )
    url = f"https://{lang}.wikipedia.org/w/api.php?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "TinkMind/1.0 (local research assistant)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    hits = (data.get("query") or {}).get("search") or []
    out: List[Dict[str, str]] = []
    for h in hits[:top_k]:
        title = str(h.get("title", "")).strip()
        snippet = re.sub(r"<[^>]+>", "", str(h.get("snippet", ""))).strip()
        page_url = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
        if title:
            out.append({"title": title, "snippet": snippet[:320], "url": page_url})
    return out


def tool_web_search(query: str, top_k: int = 5) -> Dict[str, Any]:
    q = str(query or "").strip()
    if not q:
        return {"query": q, "results": [], "error": "搜索关键词为空"}
    k = max(1, min(8, int(top_k or 5)))

    errors: List[str] = []
    for source_name, fn in (
        ("bing_rss", _search_bing_rss),
        ("duckduckgo", _search_ddg_html),
        ("wikipedia", _search_wikipedia),
    ):
        try:
            items = fn(q, k)
            if items:
                return {"query": q, "source": source_name, "results": items}
        except Exception as exc:
            errors.append(f"{source_name}: {type(exc).__name__}")

    return {
        "query": q,
        "results": [],
        "error": f"当前网络未能检索到结果（{'; '.join(errors)}）",
    }


def execute_tool_call(name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Dispatch a single tool call cleanly and return `(ok, result, duration_ms)` envelope."""
    args = arguments if isinstance(arguments, dict) else {}
    t0 = time.perf_counter()
    tool_name = str(name or "").strip()

    if tool_name == "web_search":
        res = tool_web_search(
            query=str(args.get("query", "")),
            top_k=int(args.get("top_k", 5) or 5),
        )
    elif tool_name == "get_current_time":
        res = tool_get_current_time(tz_name=args.get("timezone"))
    elif tool_name == "code_sandbox":
        raw_code = args.get("code") if "code" in args else args.get("script", "")
        res = tool_code_sandbox(code=str(raw_code if raw_code is not None else ""))
    else:
        res = {"error": f"未知工具：{tool_name}（可用工具：web_search, get_current_time, code_sandbox）"}

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    ok = "error" not in res or (tool_name == "web_search" and bool(res.get("results")))
    return {
        "name": tool_name,
        "arguments": args,
        "result": res,
        "ok": bool(ok),
        "duration_ms": elapsed_ms,
    }


def format_parallel_tool_responses(tool_outputs: Sequence[Dict[str, Any]]) -> str:
    """Wrap one or more executed tool results into consecutive `<tool_response>` blocks."""
    blocks: List[str] = []
    for item in tool_outputs:
        payload: Any = (
            item["result"]
            if (isinstance(item, dict) and "name" in item and "result" in item)
            else item
        )
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        blocks.append(f"<tool_response>\n{body}\n</tool_response>")
    return "\n".join(blocks)


def format_tool_response_message(tool_outputs: Sequence[Dict[str, Any]]) -> str:
    """Wrap one or more executed tool results into TinkMind's `<tool_response>` user message."""
    return format_parallel_tool_responses(tool_outputs)
