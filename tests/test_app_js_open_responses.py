from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_STATIC_DIR = _REPO_ROOT / "TinkMind_Web" / "static"
_NODE_BIN = shutil.which("node")

pytestmark = pytest.mark.skipif(_NODE_BIN is None, reason="Node.js not installed")


def _run_node_harness(js_body: str) -> Dict[str, Any]:
    assert _NODE_BIN is not None
    wrapper = f"""
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const staticDir = {json.dumps(str(_STATIC_DIR))};

function makeClassList() {{
  const set = new Set();
  return {{
    add: (...a) => a.forEach((x) => set.add(x)),
    remove: (...a) => a.forEach((x) => set.delete(x)),
    toggle: (x, force) => {{
      if (force === undefined) {{
        if (set.has(x)) {{ set.delete(x); return false; }}
        set.add(x); return true;
      }}
      if (force) {{ set.add(x); return true; }}
      set.delete(x); return false;
    }},
    contains: (x) => set.has(x),
  }};
}}

function makeEl(id) {{
  const listeners = {{}};
  return {{
    id,
    value: "",
    innerHTML: "",
    textContent: "",
    disabled: false,
    scrollHeight: 40,
    scrollTop: 0,
    dataset: {{}},
    style: {{ setProperty: () => {{}} }},
    classList: makeClassList(),
    listeners,
    addEventListener: (ev, fn) => {{
      (listeners[ev] = listeners[ev] || []).push(fn);
    }},
    querySelector: () => null,
    querySelectorAll: () => [],
    closest: () => null,
    setAttribute: () => {{}},
    focus: () => {{}},
    select: () => {{}},
    appendChild: () => {{}},
    remove: () => {{}},
  }};
}}

const elements = {{
  app: makeEl("app"),
  "chat-input": makeEl("chat-input"),
  "btn-send": makeEl("btn-send"),
  "chat-messages": makeEl("chat-messages"),
  main: makeEl("main"),
}};

const storageMap = new Map();
const fetchCalls = [];
let fetchHandler = async () => ({{
  ok: true,
  status: 200,
  headers: {{ get: () => "application/json" }},
  json: async () => ({{}}),
}});

const sandbox = {{
  console,
  TextEncoder,
  TextDecoder,
  URL,
  Intl,
  Date,
  Math,
  Number,
  String,
  Array,
  Object,
  Map,
  Set,
  RegExp,
  Error,
  JSON,
  AbortController,
  performance: {{ now: () => Date.now() }},
  requestAnimationFrame: (fn) => fn(),
  setTimeout,
  clearTimeout,
  setInterval: () => 1,
  clearInterval: () => {{}},
  localStorage: {{
    getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
    setItem: (k, v) => storageMap.set(k, String(v)),
    removeItem: (k) => storageMap.delete(k),
  }},
  document: {{
    compatMode: "CSS1Compat",
    documentElement: {{ setAttribute: () => {{}} }},
    getElementById: (id) => elements[id] || null,
    querySelectorAll: () => [],
    addEventListener: () => {{}},
    createElement: (tag) => makeEl(tag),
  }},
  fetch: async (url, opts) => {{
    fetchCalls.push({{ url, opts }});
    return fetchHandler(url, opts);
  }},
}};
sandbox.globalThis = sandbox;
sandbox.window = sandbox;
sandbox.self = sandbox;

const ctx = vm.createContext(sandbox);
for (const rel of [
  "vendor/marked.min.js",
  "vendor/purify.min.js",
  "vendor/katex.min.js",
  "app.js",
]) {{
  const code = fs.readFileSync(path.join(staticDir, rel), "utf8");
  vm.runInContext(code, ctx, {{ filename: rel }});
}}

(async () => {{
  const hooks = ctx.__tinkmindTestHooks;
  const setFetchHandler = (fn) => {{ fetchHandler = fn; }};
  {js_body}
}})().catch((err) => {{
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
}});
"""
    proc = subprocess.run(
        [_NODE_BIN, "-e", wrapper],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Node harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_app_js_local_tools_and_summary() -> None:
    out = _run_node_harness(
        """
        const assert = require("assert");

        // 1. execLocalCalculator: arithmetic, functions, limits, zero eval / identifier rejection
        assert.strictEqual(hooks.execLocalCalculator({ expression: "(128*64)+sqrt(256)" }).result, 8208);
        assert.strictEqual(hooks.execLocalCalculator({ expression: "2 ** 3 ** 2" }).result, 512);
        assert.strictEqual(hooks.execLocalCalculator({ expression: "17 // 5 + 17 % 5" }).result, 5);
        assert.strictEqual(hooks.execLocalCalculator({ expression: "（3 × 4） ÷ 2" }).result, 6);
        assert.strictEqual(hooks.execLocalCalculator({ expression: "factorial(5)" }).result, 120);
        assert.strictEqual(hooks.execLocalCalculator({ expression: "log10(1000) + log2(16)" }).result, 7);
        assert.strictEqual(hooks.execLocalCalculator({ expression: "round(3.14159, 2)" }).result, 3.14);
        assert.strictEqual(hooks.execLocalCalculator({ expression: "min(10,3,7) + max(2,9)" }).result, 12);

        // Bounds, depth, length, and dangerous identifier rejection
        assert.ok(hooks.execLocalCalculator({ expression: "" }).error);
        assert.ok(hooks.execLocalCalculator({ expression: "1+".repeat(130) + "1" }).error);
        assert.ok(hooks.execLocalCalculator({ expression: "(".repeat(70) + "1" + ")".repeat(70) }).error);
        assert.ok(hooks.execLocalCalculator({ expression: "2 ** 1001" }).error);
        assert.ok(hooks.execLocalCalculator({ expression: "10 ^ 1001" }).error);
        assert.ok(hooks.execLocalCalculator({ expression: "10 ^ 1000" }).error);
        assert.ok(hooks.execLocalCalculator({ expression: "factorial(171)" }).error);
        assert.ok(hooks.execLocalCalculator({ expression: "process.exit(1)" }).error);
        assert.ok(hooks.execLocalCalculator({ expression: "globalThis" }).error);
        assert.ok(hooks.execLocalCalculator({ expression: "__proto__" }).error);
        assert.ok(hooks.execLocalCalculator({ expression: "constructor" }).error);
        assert.ok(hooks.execLocalCalculator({ expression: "require('fs')" }).error);

        // 2. execLocalGetCurrentTime: local & IANA timezones
        const tLocal = hooks.execLocalGetCurrentTime({});
        assert.ok(tLocal.timezone && tLocal.datetime && tLocal.date && tLocal.time && tLocal.weekday);
        assert.strictEqual(typeof tLocal.unix_timestamp, "number");
        const tUtc = hooks.execLocalGetCurrentTime({ timezone: "UTC" });
        assert.strictEqual(tUtc.timezone, "UTC");
        const tNy = hooks.execLocalGetCurrentTime({ timezone: "America/New_York" });
        assert.strictEqual(tNy.timezone, "America/New_York");
        const tBad = hooks.execLocalGetCurrentTime({ timezone: "Mars/Olympus_Mons" });
        assert.ok(tBad.error);

        // 3. buildMergedToolsList deduplication
        const merged = hooks.buildMergedToolsList([
          { name: "web_search", label: "联网搜索", description: "search", enabled: true },
          { name: "calculator", label: "服务端计算", description: "dup", enabled: true },
          { name: "get_current_time", label: "服务端时间", description: "dup", enabled: true },
          { name: "python_eval", label: "Python 沙箱", description: "py", enabled: true },
        ]);
        const byName = Object.fromEntries(merged.map((t) => [t.name, t]));
        assert.strictEqual(merged.length, 4);
        assert.strictEqual(byName.calculator.scope, "浏览器本地执行");
        assert.strictEqual(byName.get_current_time.scope, "浏览器本地执行");
        assert.strictEqual(byName.web_search.scope, "服务端执行");
        assert.strictEqual(byName.python_eval.scope, "服务端执行");

        // 4. buildLocalExtractiveSummary fallback
        const sum = hooks.buildLocalExtractiveSummary([
          { role: "system", content: "secret system prompt" },
          { role: "user", content: "第一轮问题" },
          { role: "assistant", content: "<think>hidden</think>第一轮回答<tool_call>{}</tool_call>" },
        ]);
        assert.ok(!sum.includes("secret system prompt"));
        assert.ok(!sum.includes("hidden"));
        assert.ok(sum.includes("[用户] 第一轮问题"));
        assert.ok(sum.includes("[助手] 第一轮回答"));

        console.log(JSON.stringify({ ok: true, mergedCount: merged.length }));
        """
    )
    assert out["ok"] is True
    assert out["mergedCount"] == 4


def test_app_js_responses_turn_processor_and_client_loop() -> None:
    out = _run_node_harness(
        """
        const assert = require("assert");

        // 1. createResponsesTurnProcessor: reasoning_text & reasoning_summary_text, narration demotion, Copy isolation
        const msg = { role: "assistant", content: "", trace: [], tokens: [] };
        const proc = hooks.createResponsesTurnProcessor(msg, Date.now() - 500);

        proc.handleEvent("response.created", { type: "response.created", response: { id: "r1" } });
        proc.handleEvent("response.output_item.added", {
          type: "response.output_item.added",
          output_index: 0,
          item: { id: "rs_1", type: "reasoning" },
        });
        proc.handleEvent("response.reasoning_text.delta", {
          type: "response.reasoning_text.delta",
          item_id: "rs_1",
          output_index: 0,
          delta: "思考A",
        });
        proc.handleEvent("response.reasoning_summary_text.delta", {
          type: "response.reasoning_summary_text.delta",
          item_id: "rs_1",
          output_index: 0,
          delta: "+B",
        });
        proc.handleEvent("response.output_item.done", {
          type: "response.output_item.done",
          output_index: 0,
          item: { id: "rs_1", type: "reasoning" },
        });

        // Pre-tool message (narration) followed by web_search_call -> must demote to trace.narration
        proc.handleEvent("response.output_item.added", {
          type: "response.output_item.added",
          output_index: 1,
          item: { id: "msg_pre", type: "message", role: "assistant" },
        });
        proc.handleEvent("response.output_text.delta", {
          type: "response.output_text.delta",
          item_id: "msg_pre",
          output_index: 1,
          delta: "我先帮你查一下...",
        });
        proc.handleEvent("response.output_item.added", {
          type: "response.output_item.added",
          output_index: 2,
          item: { id: "ws_1", type: "web_search_call", action: { type: "search", query: "TinkMind" }, status: "in_progress" },
        });
        proc.handleEvent("response.output_item.done", {
          type: "response.output_item.done",
          output_index: 2,
          item: {
            id: "ws_1",
            type: "web_search_call",
            status: "completed",
            action: { type: "search", query: "TinkMind" },
            results: [{ title: "TinkMind", url: "https://tinkmind.com" }],
            duration_ms: 42,
            ok: true,
          },
        });

        // Final answer message
        proc.handleEvent("response.output_item.added", {
          type: "response.output_item.added",
          output_index: 3,
          item: { id: "msg_final", type: "message", role: "assistant" },
        });
        proc.handleEvent("response.output_text.delta", {
          type: "response.output_text.delta",
          item_id: "msg_final",
          output_index: 3,
          delta: "最终答案是 42。",
        });
        proc.handleEvent("response.completed", {
          type: "response.completed",
          response: {
            id: "r1",
            status: "completed",
            output: [
              { id: "rs_1", type: "reasoning" },
              { id: "ws_1", type: "web_search_call" },
              { id: "msg_final", type: "message" },
            ],
            output_text: "最终答案是 42。",
            usage: { output_tokens: 20 },
            tinkmind: { latency_ms: 500, avg_exit_steps: 1.5 },
          },
        });

        assert.strictEqual(msg.trace[0].type, "think");
        assert.strictEqual(msg.trace[0].text, "思考A+B");
        assert.strictEqual(msg.trace[1].type, "narration");
        assert.strictEqual(msg.trace[1].text, "我先帮你查一下...");
        assert.strictEqual(msg.trace[2].type, "tool");
        assert.strictEqual(msg.trace[2].name, "web_search");
        assert.strictEqual(msg.trace[2].source, "server");
        assert.strictEqual(msg.trace[2].status, "ok");
        assert.strictEqual(hooks.getMessageCopyText(msg), "最终答案是 42。");
        assert.ok(!hooks.getMessageCopyText(msg).includes("我先帮你查一下"));
        assert.ok(!hooks.getMessageCopyText(msg).includes("思考A"));
        assert.strictEqual(msg.meta.latency_ms, 500);

        // 2. End-to-end client loop via sendMessage (btn-send click) verifying workingInput preservation
        function sseResponse(frames) {
          const text = frames.map(([ev, data]) => `event: ${ev}\\ndata: ${JSON.stringify(data)}\\n\\n`).join("");
          const encoded = new TextEncoder().encode(text);
          let sent = false;
          return {
            ok: true,
            status: 200,
            headers: { get: () => "text/event-stream" },
            body: {
              getReader: () => ({
                read: async () => {
                  if (!sent) { sent = true; return { value: encoded, done: false }; }
                  return { value: undefined, done: true };
                },
              }),
            },
          };
        }

        const capturedResponsesBodies = [];
        let turn = 0;
        setFetchHandler(async (url, opts) => {
          if (url === "/v1/responses") {
            const body = JSON.parse(opts.body);
            capturedResponsesBodies.push(body);
            turn++;
            if (turn === 1) {
              return sseResponse([
                ["response.created", { type: "response.created", response: { id: "r_step1" } }],
                ["response.output_item.added", { type: "response.output_item.added", output_index: 0, item: { id: "rs_step1", type: "reasoning" } }],
                ["response.reasoning_text.delta", { type: "response.reasoning_text.delta", item_id: "rs_step1", output_index: 0, delta: "调用计算器" }],
                ["response.output_item.added", { type: "response.output_item.added", output_index: 1, item: { id: "fc_step1", type: "function_call", call_id: "call_calc_99", name: "calculator" } }],
                ["response.function_call_arguments.done", { type: "response.function_call_arguments.done", item_id: "fc_step1", output_index: 1, arguments: "{\\"expression\\":\\"6*7\\"}" }],
                ["response.completed", {
                  type: "response.completed",
                  response: {
                    id: "r_step1",
                    status: "completed",
                    output: [
                      { id: "rs_step1", type: "reasoning", encrypted_content: "enc_keep_me", content: [{ type: "reasoning_text", text: "调用计算器" }] },
                      { id: "ws_step1", type: "web_search_call", status: "completed", action: { type: "search", query: "q" }, results: [] },
                      { id: "fc_step1", type: "function_call", call_id: "call_calc_99", name: "calculator", arguments: "{\\"expression\\":\\"6*7\\"}" },
                    ],
                  },
                }],
              ]);
            }
            return sseResponse([
              ["response.output_item.added", { type: "response.output_item.added", output_index: 0, item: { id: "msg_step2", type: "message", role: "assistant" } }],
              ["response.output_text.delta", { type: "response.output_text.delta", item_id: "msg_step2", output_index: 0, delta: "答案是 42。" }],
              ["response.completed", {
                type: "response.completed",
                response: {
                  id: "r_step2",
                  status: "completed",
                  output: [{ id: "msg_step2", type: "message" }],
                  output_text: "答案是 42。",
                  usage: { output_tokens: 8 },
                },
              }],
            ]);
          }
          return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => ({}) };
        });

        elements["chat-input"].value = "计算 6*7";
        elements["btn-send"].listeners.click[0]();
        for (let i = 0; i < 100 && (hooks.state.activeStreams.size > 0 || capturedResponsesBodies.length < 2); i++) {
          await new Promise((r) => setTimeout(r, 10));
        }

        assert.strictEqual(capturedResponsesBodies.length, 2);
        const secondInput = capturedResponsesBodies[1].input;
        assert.ok(secondInput.some((it) => it.type === "reasoning" && it.encrypted_content === "enc_keep_me"));
        assert.ok(secondInput.some((it) => it.type === "web_search_call" && it.id === "ws_step1"));
        assert.ok(secondInput.some((it) => it.type === "function_call" && it.call_id === "call_calc_99"));
        const fco = secondInput.find((it) => it.type === "function_call_output" && it.call_id === "call_calc_99");
        assert.ok(fco);
        assert.strictEqual(JSON.parse(fco.output).result, 42);

        console.log(JSON.stringify({ ok: true, turns: capturedResponsesBodies.length }));
        """
    )
    assert out["ok"] is True
    assert out["turns"] == 2


def test_app_js_vendored_markdown_katex_and_xss() -> None:
    out = _run_node_harness(
        """
        const assert = require("assert");

        // Ensure vendored libraries are loaded
        assert.ok(ctx.marked && ctx.marked.Marked, "marked must be loaded");
        assert.ok(ctx.DOMPurify, "DOMPurify must be loaded");
        assert.ok(ctx.katex && typeof ctx.katex.renderToString === "function", "katex must be loaded");

        // 1. GFM tables
        const tableMd = "| Name | Value |\\n| --- | --- |\\n| Alpha | 42 |";
        const tableHtml = hooks.renderMarkdown(tableMd);
        assert.ok(tableHtml.includes("<table>") && tableHtml.includes("<thead>") && tableHtml.includes("<td>42</td>"));

        // 2. Inline math $E=mc^2$ and \\(a^2+b^2=c^2\\)
        const inlineHtml = hooks.renderMarkdown("Energy $E=mc^2$ and \\\\(a^2+b^2=c^2\\\\).");
        assert.ok(inlineHtml.includes('class="katex"'), "inline math must render via KaTeX");
        assert.ok(!inlineHtml.includes("$E=mc^2$"), "raw dollar delimiters must be replaced");

        // 3. Display math $$...$$ and \\[...\\]
        const disp1 = hooks.renderMarkdown("$$\\\\sum_{i=1}^n \\\\frac{1}{i^2} = \\\\frac{\\\\pi^2}{6}$$");
        assert.ok(disp1.includes("katex-display"), "display $$...$$ must render with katex-display");
        const disp2 = hooks.renderMarkdown("\\\\[x = \\\\frac{-b \\\\pm \\\\sqrt{b^2-4ac}}{2a}\\\\]");
        assert.ok(disp2.includes("katex-display"), "display \\\\[...\\\\] must render with katex-display");

        // 4. Currency $100, $5 and $10, $12.50 - $15.00 NOT mangled into math
        const cur1 = hooks.renderMarkdown("Price is $100 today.");
        assert.ok(!cur1.includes("katex") && cur1.includes("$100"), "currency $100 must not become math: " + cur1);
        const cur2 = hooks.renderMarkdown("Costs between $5 and $10 per item.");
        assert.ok(!cur2.includes("katex") && cur2.includes("$5 and $10"), "currency $5 and $10 must not become math: " + cur2);
        const cur3 = hooks.renderMarkdown("Price is $12.50 - $15.00");
        assert.ok(!cur3.includes("katex") && cur3.includes("$12.50 - $15.00"), "currency range must not become math: " + cur3);

        // 5. Code block & inline code with $HOME / $x^2$ / math fence NOT mangled into math
        const codeBlockMd = "```bash\\necho $HOME\\n```\\n```math\\n$a+b$\\n```\\nAnd inline `$x^2$` and `$HOME/bin`.";
        const codeHtml = hooks.renderMarkdown(codeBlockMd);
        assert.ok(!codeHtml.includes("katex"), "math in code must not become katex: " + codeHtml);
        assert.ok(codeHtml.includes("$HOME") && codeHtml.includes("$a+b$") && codeHtml.includes("$x^2$") && codeHtml.includes("$HOME/bin"));

        // 6. Streaming unclosed $$ and unclosed ``` safe without throwing
        const unclosedMath = hooks.renderMarkdown("Streaming $$\\\\frac{1}{2}");
        assert.ok(unclosedMath.includes("$$"));
        const unclosedCode = hooks.renderMarkdown("```js\\nconst x = '$HOME';");
        assert.ok(unclosedCode.includes("code-block") && unclosedCode.includes("$HOME"));

        // 7. XSS <img src=x onerror=alert(1)>, <svg onload=alert(1)>, <script>, javascript: link, KaTeX trust:false
        const xssHtml = hooks.renderMarkdown('<img src=x onerror=alert(1)> <svg onload=alert(1)> <script>alert(1)</script> [bad](javascript:alert(1))');
        assert.ok(!xssHtml.toLowerCase().includes("onerror"), "onerror must be stripped: " + xssHtml);
        assert.ok(!xssHtml.toLowerCase().includes("onload"), "onload must be stripped: " + xssHtml);
        assert.ok(!xssHtml.toLowerCase().includes("<svg"), "<svg must be stripped: " + xssHtml);
        assert.ok(!xssHtml.toLowerCase().includes("<script"), "<script must be stripped: " + xssHtml);
        assert.ok(!xssHtml.toLowerCase().includes("javascript:"), "javascript: must be stripped: " + xssHtml);
        const katexXss = hooks.renderMarkdown("$\\\\href{javascript:alert(1)}{x}$");
        assert.ok(!katexXss.includes("<a "), "KaTeX trust:false must block \\\\href link: " + katexXss);

        console.log(JSON.stringify({ ok: true }));
        """
    )
    assert out["ok"] is True


def test_app_js_duration_formatting_across_ui() -> None:
    out = _run_node_harness(
        """
        const assert = require("assert");

        // 1. Exhaustive formatDuration boundary checks
        assert.strictEqual(hooks.formatDuration(null), "");
        assert.strictEqual(hooks.formatDuration(undefined), "");
        assert.strictEqual(hooks.formatDuration(""), "");
        assert.strictEqual(hooks.formatDuration(NaN), "");
        assert.strictEqual(hooks.formatDuration(Infinity), "");
        assert.strictEqual(hooks.formatDuration(-1), "");

        // < 1s -> ms
        assert.strictEqual(hooks.formatDuration(0), "0 ms");
        assert.strictEqual(hooks.formatDuration(4), "4 ms");
        assert.strictEqual(hooks.formatDuration(721), "721 ms");
        assert.strictEqual(hooks.formatDuration(999), "999 ms");
        assert.strictEqual(hooks.formatDuration(999.4), "999 ms");

        // >= 1s and < 1min -> 1 decimal second (no "1000 ms" or "60.0秒")
        assert.strictEqual(hooks.formatDuration(999.5), "1.0秒");
        assert.strictEqual(hooks.formatDuration(1000), "1.0秒");
        assert.strictEqual(hooks.formatDuration(1234), "1.2秒");
        assert.strictEqual(hooks.formatDuration(5566), "5.6秒");
        assert.strictEqual(hooks.formatDuration(59940), "59.9秒");

        // >= 1min and < 1h -> M分S秒 (no "60分0秒")
        assert.strictEqual(hooks.formatDuration(59950), "1分0秒");
        assert.strictEqual(hooks.formatDuration(60000), "1分0秒");
        assert.strictEqual(hooks.formatDuration(61200), "1分1秒");
        assert.strictEqual(hooks.formatDuration(125400), "2分5秒");
        assert.strictEqual(hooks.formatDuration(3599400), "59分59秒");

        // >= 1h -> H小时M分钟 (max unit is hours, even > 24h)
        assert.strictEqual(hooks.formatDuration(3599500), "1小时0分钟");
        assert.strictEqual(hooks.formatDuration(3600000), "1小时0分钟");
        assert.strictEqual(hooks.formatDuration(3659000), "1小时0分钟");
        assert.strictEqual(hooks.formatDuration(3660000), "1小时1分钟");
        assert.strictEqual(hooks.formatDuration(5400000), "1小时30分钟");
        assert.strictEqual(hooks.formatDuration(90060000), "25小时1分钟");
        assert.strictEqual(hooks.formatDuration(172860000), "48小时1分钟");

        // 2. Thinking + Tool + Final Output footer all use formatDuration
        const traceMsg = {
          role: "assistant",
          content: "完成回答",
          thinkElapsedMs: 75200,
          trace: [
            { type: "think", text: "推导完成", closed: true },
            { type: "tool", name: "get_current_time", status: "ok", duration_ms: 4, arguments: {}, result: {} },
            { type: "tool", name: "web_search", status: "ok", duration_ms: 5566, arguments: { query: "q" }, result: {} },
            { type: "tool", name: "python_eval", status: "ok", duration_ms: 3900000, arguments: {}, result: {} },
          ],
          meta: { latency_ms: 5566 },
        };
        const traceHtml = hooks.renderTraceHtml(traceMsg, false, true);
        assert.ok(traceHtml.includes("1分15秒"), "thinking elapsed must format as 1分15秒: " + traceHtml);
        assert.ok(traceHtml.includes("4 ms"), "sub-second tool must stay ms: " + traceHtml);
        assert.ok(traceHtml.includes("5.6秒"), "multi-second tool must format as 5.6秒: " + traceHtml);
        assert.ok(traceHtml.includes("1小时5分钟"), "multi-hour tool must format as 1小时5分钟: " + traceHtml);
        assert.ok(!traceHtml.includes("5566 ms"), "must not show raw 5566 ms");

        // Final output footer latency in renderChatView
        hooks.state.sessions = [{ id: "s_dur", title: "dur", messages: [traceMsg] }];
        hooks.state.activeSessionId = "s_dur";
        hooks.renderChatView();
        const chatHtml = elements["chat-messages"].innerHTML;
        assert.ok(chatHtml.includes("msg-footer-meta") && chatHtml.includes("5.6秒"), "footer must format latency_ms: " + chatHtml);
        assert.ok(!chatHtml.includes("5566 ms"), "footer must not show raw 5566 ms");

        console.log(JSON.stringify({ ok: true }));
        """
    )
    assert out["ok"] is True


def test_app_js_thinking_math_formatting_and_dedup_regression() -> None:
    out = _run_node_harness(
        """
        const assert = require("assert");

        // 1. Thinking & narration blocks render Markdown + KaTeX and still block XSS + protect currency/code
        const msg = {
          role: "assistant",
          content: "最终答案",
          thinkElapsedMs: 2400,
          trace: [
            {
              type: "think",
              text: [
                "思考：根据欧拉公式 $e^{i\\\\pi} + 1 = 0$ 与 \\\\(a^2 + b^2 = c^2\\\\)。",
                "",
                "$$\\\\int_0^1 x^2 \\\\, dx = \\\\frac{1}{3}$$",
                "",
                "\\\\[\\\\sum_{k=1}^n k = \\\\frac{n(n+1)}{2}\\\\]",
                "",
                "价格是 $100，代码 `$x^2$`，恶意标签 <img src=x onerror=alert(1)> <script>alert(1)</script>。",
              ].join("\\n"),
              closed: true,
            },
            {
              type: "narration",
              text: "先验证 $\\\\sqrt{144} = 12$。",
            },
          ],
        };
        const html = hooks.renderTraceHtml(msg, false, true);
        assert.ok(html.includes('class="trace-inline-think"'), "must include think container");
        assert.ok(html.includes('class="katex"'), "thinking inline math must render via KaTeX");
        assert.ok(html.includes("katex-display"), "thinking display math must render with katex-display");
        assert.ok(!html.includes("$e^{i\\\\pi} + 1 = 0$"), "raw inline math delimiter in think must be replaced");
        assert.ok(html.includes("$100"), "currency in think must remain literal");
        assert.ok(html.includes("<code>$x^2$</code>"), "inline code in think must remain literal");
        assert.ok(!html.toLowerCase().includes("onerror") && !html.toLowerCase().includes("<script"), "XSS in think must be stripped");
        assert.ok(html.includes('class="trace-inline-narration"') && !html.includes("$\\\\sqrt{144} = 12$"), "narration math must render via KaTeX");

        // 2. Display math inside paragraph keeps balanced <p>...</p> tags
        const inlineDisplay = hooks.renderMarkdown("前文 $$x^2$$ 后文");
        assert.ok(inlineDisplay.startsWith("<p>") && inlineDisplay.includes("</p>"), "must keep balanced <p>: " + inlineDisplay);
        assert.ok(inlineDisplay.includes("katex-display"), "inline $$...$$ must render display math");

        // 3. Regression: reasoning_text.done followed by output_item.done for same reasoning item must NOT duplicate think block
        const dedupMsg = { role: "assistant", content: "", trace: [], tokens: [] };
        const proc = hooks.createResponsesTurnProcessor(dedupMsg, Date.now());
        proc.handleEvent("response.output_item.added", {
          type: "response.output_item.added",
          output_index: 0,
          item: { id: "rs_dup_1", type: "reasoning" },
        });
        proc.handleEvent("response.reasoning_text.delta", {
          type: "response.reasoning_text.delta",
          item_id: "rs_dup_1",
          delta: "今天是2026年12月14日。",
        });
        proc.handleEvent("response.reasoning_text.done", {
          type: "response.reasoning_text.done",
          item_id: "rs_dup_1",
          text: "今天是2026年12月14日。",
        });
        proc.handleEvent("response.output_item.done", {
          type: "response.output_item.done",
          output_index: 0,
          item: {
            id: "rs_dup_1",
            type: "reasoning",
            content: [{ type: "reasoning_text", text: "今天是2026年12月14日。" }],
          },
        });
        // Second round after tool call with new reasoning id -> should create a 2nd distinct think step
        proc.handleEvent("response.output_item.added", {
          type: "response.output_item.added",
          output_index: 1,
          item: { id: "ws_dup_1", type: "web_search_call", status: "in_progress" },
        });
        proc.handleEvent("response.output_item.done", {
          type: "response.output_item.done",
          output_index: 1,
          item: { id: "ws_dup_1", type: "web_search_call", status: "completed", duration_ms: 721, results: [] },
        });
        proc.handleEvent("response.output_item.added", {
          type: "response.output_item.added",
          output_index: 2,
          item: { id: "rs_dup_2", type: "reasoning" },
        });
        proc.handleEvent("response.reasoning_text.delta", {
          type: "response.reasoning_text.delta",
          item_id: "rs_dup_2",
          delta: "第二轮思考 $x=1$。",
        });
        proc.handleEvent("response.reasoning_text.done", {
          type: "response.reasoning_text.done",
          item_id: "rs_dup_2",
          text: "第二轮思考 $x=1$。",
        });
        proc.handleEvent("response.output_item.done", {
          type: "response.output_item.done",
          output_index: 2,
          item: {
            id: "rs_dup_2",
            type: "reasoning",
            summary: [{ type: "summary_text", text: "第二轮思考 $x=1$。" }],
          },
        });

        const thinkSteps = dedupMsg.trace.filter((s) => s.type === "think");
        assert.strictEqual(thinkSteps.length, 2, "must have exactly 2 distinct think steps, got " + thinkSteps.length);
        assert.strictEqual(thinkSteps[0].text, "今天是2026年12月14日。");
        assert.strictEqual(thinkSteps[1].text, "第二轮思考 $x=1$。");

        console.log(JSON.stringify({ ok: true, thinkCount: thinkSteps.length }));
        """
    )
    assert out["ok"] is True
    assert out["thinkCount"] == 2


def test_app_js_streaming_perf_incremental_dom_and_katex_cache() -> None:
    out = _run_node_harness(
        """
        const assert = require("assert");

        // Build a tree-capable DOM mock to exercise the real incremental DOM path
        function makeTreeEl(tag) {
          const el = {
            tagName: String(tag || "DIV").toUpperCase(),
            id: "",
            className: "",
            textContent: "",
            open: false,
            scrollHeight: 200,
            scrollTop: 200,
            clientHeight: 200,
            _innerHTML: "",
            _innerHTMLSets: 0,
            children: [],
            dataset: {},
            style: { setProperty: () => {} },
            classList: makeClassList(),
            appendChild(child) { this.children.push(child); return child; },
            removeChild(child) {
              const i = this.children.indexOf(child);
              if (i >= 0) this.children.splice(i, 1);
              return child;
            },
            replaceChild(nextNode, oldNode) {
              const i = this.children.indexOf(oldNode);
              if (i >= 0) this.children[i] = nextNode;
              return oldNode;
            },
            addEventListener() {},
            setAttribute() {},
            querySelector: () => null,
            querySelectorAll: () => [],
            closest: () => null,
          };
          Object.defineProperty(el, "innerHTML", {
            get() { return this._innerHTML; },
            set(v) {
              this._innerHTML = String(v);
              this._innerHTMLSets++;
              if (v === "") this.children.length = 0;
            },
          });
          return el;
        }

        // 1. splitMarkdownStableBlocks edge cases
        const multiLineMath = "$$\\na = 1\\n\\nb = 2\\n$$\\n\\n后一段";
        const splitMulti = hooks.splitMarkdownStableBlocks(multiLineMath);
        assert.strictEqual(splitMulti.length, 2, "blank line inside $$...$$ must not split");
        assert.ok(splitMulti[0].includes("a = 1") && splitMulti[0].includes("b = 2"));

        const fencedWithDollar = "```tex\\n$$\\n\\n$$\\n```\\n\\nAfter fence";
        const splitFence = hooks.splitMarkdownStableBlocks(fencedWithDollar);
        assert.strictEqual(splitFence.length, 2, "fenced code block with $$ and blank lines must stay intact");

        const inlineCodeDollar = "Use `$$` carefully\\n\\nNext para";
        const splitInlineCode = hooks.splitMarkdownStableBlocks(inlineCodeDollar);
        assert.strictEqual(splitInlineCode.length, 2, "inline code `$$` must not corrupt math state");

        const tightEqs = Array.from({ length: 12 }, (_, i) => `$$f_${i}(x) = x^{${i}}$$`).join("\\n");
        assert.strictEqual(hooks.splitMarkdownStableBlocks(tightEqs).length, 12, "tight $$...$$ lines must split individually");

        const tightOrdered = Array.from({ length: 12 }, (_, i) => `${i + 1}. 项 ${i + 1}：$x_${i + 1}$`).join("\\n");
        const splitOrd = hooks.splitMarkdownStableBlocks(tightOrdered);
        assert.strictEqual(splitOrd.length, 12, "tight ordered list (including 10., 11., 12.) must split individually");
        assert.ok(hooks.renderMarkdown(splitOrd[9]).includes('start="10"'), "item 10 must keep ol start=10");

        const autoOneList = "1. first\\n\\n1. second";
        assert.strictEqual(hooks.splitMarkdownStableBlocks(autoOneList).length, 1, "all-1. auto-numbered list must stay intact");

        const indentedList = "1. Para 1\\n\\n   Para 2 indented\\n\\n2. Next item";
        const splitIndent = hooks.splitMarkdownStableBlocks(indentedList);
        assert.strictEqual(splitIndent.length, 2, "indented continuation must stay with item 1");
        assert.ok(splitIndent[0].includes("Para 2 indented"));

        const refLinkDoc = "See [site][ref]\\n\\n[ref]: https://example.com";
        assert.strictEqual(hooks.splitMarkdownStableBlocks(refLinkDoc).length, 1, "ref-link definitions must keep single block");

        const tableWithMath = "| F | D |\\n| --- | --- |\\n| $x^2$ | $2x$ |\\n| $x^3$ | $3x^2$ |";
        assert.strictEqual(hooks.splitMarkdownStableBlocks(tableWithMath).length, 1, "table must stay single block");

        // 2. KaTeX LRU cache + incremental block DOM freezing during 60-formula streaming
        hooks.katexFormulaCache.clear();
        let katexRenderCount = 0;
        const origKatexRender = ctx.katex.renderToString.bind(ctx.katex);
        ctx.katex.renderToString = (...args) => {
          katexRenderCount++;
          return origKatexRender(...args);
        };

        // Patch document.createElement to tree-capable DOM and test syncMarkdownBlocksDOM with 60 formulas streamed in 200+ chunks
        ctx.document.createElement = (tag) => makeTreeEl(tag);
        const streamContainer = makeTreeEl("div");
        const doc60 = Array.from({ length: 60 }, (_, idx) => {
          const i = idx + 1;
          return `${i}. 公式 ${i}：设 $g_${i}(x) = x^{${i}}$，积分：\\n\\n$$\\\\int_0^1 x^{${i}} dx = \\\\frac{1}{${i}+1}$$`;
        }).join("\\n\\n");
        let chunkCount = 0;
        for (let len = 35; len <= doc60.length; len += 35) {
          hooks.syncMarkdownBlocksDOM(streamContainer, doc60.slice(0, len));
          chunkCount++;
        }
        hooks.syncMarkdownBlocksDOM(streamContainer, doc60);
        chunkCount++;

        assert.strictEqual(streamContainer.children.length, 120, "60 formula sections should produce 120 blocks");
        assert.strictEqual(katexRenderCount, 120, "each unique formula must be rendered by KaTeX exactly once across " + chunkCount + " frames, got " + katexRenderCount);
        // Frozen earlier blocks (e.g., block 0..100) must NOT be rewritten on later chunks
        const block0WritesBefore = streamContainer.children[0]._innerHTMLSets;
        const block50WritesBefore = streamContainer.children[50]._innerHTMLSets;
        hooks.syncMarkdownBlocksDOM(streamContainer, doc60 + "\\n\\n尾段 $h(x) = \\\\cos(x)$");
        assert.strictEqual(streamContainer.children[0]._innerHTMLSets, block0WritesBefore, "block 0 must stay frozen");
        assert.strictEqual(streamContainer.children[50]._innerHTMLSets, block50WritesBefore, "block 50 must stay frozen");
        assert.strictEqual(katexRenderCount, 121, "only 1 new formula should invoke KaTeX");

        // 3. Scheduler coalescing (sync + async RAF & flush/cancel)
        let schedRuns = 0;
        const sched = hooks.createStreamRenderScheduler(() => { schedRuns++; }, () => 200);
        sched.schedule();
        sched.schedule();
        sched.schedule();
        assert.strictEqual(schedRuns, 1, "rapid bursts within interval must coalesce");
        sched.flush();
        assert.strictEqual(schedRuns, 2, "flush must run immediately");
        sched.cancel();

        console.log(JSON.stringify({ ok: true, katexRenderCount, chunkCount, blocks: streamContainer.children.length }));
        """
    )
    assert out["ok"] is True
    assert out["katexRenderCount"] == 121
    assert out["blocks"] == 121


def test_app_js_incremental_chat_view_and_live_timer_isolation() -> None:
    """Verify full renderChatView + updateStreamingMessageDOM + updateLiveTimersDOM with tree-capable chatMessages."""
    assert _NODE_BIN is not None
    wrapper = f"""
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const assert = require("assert");

const staticDir = {json.dumps(str(_STATIC_DIR))};

function makeClassList() {{
  const set = new Set();
  return {{
    add: (...a) => a.forEach((x) => set.add(x)),
    remove: (...a) => a.forEach((x) => set.delete(x)),
    toggle: (x, force) => {{
      if (force === undefined) {{
        if (set.has(x)) {{ set.delete(x); return false; }}
        set.add(x); return true;
      }}
      if (force) {{ set.add(x); return true; }}
      set.delete(x); return false;
    }},
    contains: (x) => set.has(x),
  }};
}}

function makeTreeEl(tagOrId) {{
  const el = {{
    id: tagOrId,
    className: "",
    textContent: "",
    value: "",
    disabled: false,
    open: false,
    scrollHeight: 400,
    scrollTop: 400,
    clientHeight: 400,
    _innerHTML: "",
    _innerHTMLSets: 0,
    children: [],
    dataset: {{}},
    style: {{ setProperty: () => {{}} }},
    classList: makeClassList(),
    listeners: {{}},
    addEventListener(ev, fn) {{ (this.listeners[ev] = this.listeners[ev] || []).push(fn); }},
    appendChild(child) {{ this.children.push(child); return child; }},
    removeChild(child) {{ const i = this.children.indexOf(child); if (i >= 0) this.children.splice(i, 1); return child; }},
    replaceChild(n, o) {{ const i = this.children.indexOf(o); if (i >= 0) this.children[i] = n; return o; }},
    querySelector: () => null,
    querySelectorAll: () => [],
    closest: () => null,
    setAttribute() {{}},
    focus() {{}},
    select() {{}},
    remove() {{}},
  }};
  Object.defineProperty(el, "innerHTML", {{
    get() {{ return this._innerHTML; }},
    set(v) {{ this._innerHTML = String(v); this._innerHTMLSets++; if (v === "") this.children.length = 0; }},
  }});
  return el;
}}

const elements = {{
  app: makeTreeEl("app"),
  "chat-input": makeTreeEl("chat-input"),
  "btn-send": makeTreeEl("btn-send"),
  "chat-messages": makeTreeEl("chat-messages"),
  "chat-scroll": makeTreeEl("chat-scroll"),
  main: makeTreeEl("main"),
}};

const sandbox = {{
  console, TextEncoder, TextDecoder, URL, Intl, Date, Math, Number, String, Array, Object, Map, Set, RegExp, Error, JSON, AbortController,
  performance: {{ now: () => Date.now() }},
  requestAnimationFrame: (fn) => fn(),
  setTimeout, clearTimeout, setInterval: () => 1, clearInterval: () => {{}},
  localStorage: {{ getItem: () => null, setItem: () => {{}}, removeItem: () => {{}} }},
  document: {{
    compatMode: "CSS1Compat",
    documentElement: {{ setAttribute: () => {{}} }},
    getElementById: (id) => elements[id] || null,
    querySelectorAll: () => [],
    addEventListener: () => {{}},
    createElement: (tag) => makeTreeEl(tag),
  }},
  fetch: async () => ({{ ok: true, status: 200, headers: {{ get: () => "application/json" }}, json: async () => ({{}}) }}),
}};
sandbox.globalThis = sandbox; sandbox.window = sandbox; sandbox.self = sandbox;

const ctx = vm.createContext(sandbox);
for (const rel of ["vendor/marked.min.js", "vendor/purify.min.js", "vendor/katex.min.js", "app.js"]) {{
  vm.runInContext(fs.readFileSync(path.join(staticDir, rel), "utf8"), ctx, {{ filename: rel }});
}}

const hooks = ctx.__tinkmindTestHooks;
hooks.katexFormulaCache.clear();
let katexCalls = 0;
const origRender = ctx.katex.renderToString.bind(ctx.katex);
ctx.katex.renderToString = (...args) => {{ katexCalls++; return origRender(...args); }};

// Mount a multi-turn session with an older math message + a new streaming message
const oldMsg = {{
  role: "assistant",
  content: "旧回答：$$E = mc^2$$",
  trace: [{{ type: "think", text: "旧思考：$a^2+b^2=c^2$", closed: true }}],
  thinkElapsedMs: 1500,
  meta: {{ latency_ms: 2300 }},
  pending: false,
}};
const streamMsg = {{
  role: "assistant",
  content: "",
  trace: [{{ type: "think", text: "思考推导：$f(x) = \\\\sin(x)$", closed: false }}],
  thinkStartedAt: Date.now() - 62000,
  thinkElapsedMs: 0,
  pending: true,
}};
const sess = {{
  id: "s_inc",
  title: "incremental",
  messages: [
    {{ role: "user", content: "q1" }},
    oldMsg,
    {{ role: "user", content: "q2" }},
    streamMsg,
  ],
}};
hooks.state.sessions = [sess];
hooks.state.activeSessionId = sess.id;
hooks.renderChatView();

const chatEl = elements["chat-messages"];
assert.strictEqual(chatEl.children.length, 4);
const oldRowRef = chatEl.children[1];
const oldContentBlock = oldRowRef.__tmSlots.contentSlot.children[0];
const oldContentWritesBefore = oldContentBlock._innerHTMLSets;
const katexAfterInitial = katexCalls;

// Verify thinking math rendered in incremental DOM too
const streamRow = chatEl.children[3];
const traceRefs = streamRow.__tmSlots.traceSlot.__tmRefs;
assert.ok(traceRefs, "streaming row must mount trace DOM");
assert.ok(traceRefs.titleSpan.textContent.includes("1分2秒"), "live think title must format >1m duration: " + traceRefs.titleSpan.textContent);
const thinkDiv = traceRefs.timeline.children[0];
assert.ok(thinkDiv.children[0].innerHTML.includes('class="katex"'), "live thinking formula must render via KaTeX");

// Live timer tick MUST NOT touch innerHTML or call KaTeX
streamMsg.thinkStartedAt = Date.now() - 3720000; // 1小时2分钟
const thinkWritesBeforeTimer = thinkDiv.children[0]._innerHTMLSets;
hooks.updateLiveTimersDOM(sess, 3);
assert.ok(traceRefs.titleSpan.textContent.includes("1小时2分钟"), "live timer must update to 1小时2分钟: " + traceRefs.titleSpan.textContent);
assert.strictEqual(thinkDiv.children[0]._innerHTMLSets, thinkWritesBeforeTimer, "timer tick must not rewrite think innerHTML");
assert.strictEqual(katexCalls, katexAfterInitial, "timer tick must not call KaTeX");

// User manually collapses trace mid-stream -> subsequent streaming updates must NOT force it back open!
traceRefs.details.open = false;
streamMsg.trace[0].closed = true;
streamMsg.thinkElapsedMs = 3720000;
streamMsg.thinkStartedAt = null;
streamMsg.content = "段落一：$y = x^2$\\n\\n段落二：$$\\\\int_0^1 x dx = \\\\frac{{1}}{{2}}$$";
hooks.updateStreamingMessageDOM(sess, 3);
assert.strictEqual(traceRefs.details.open, false, "user-collapsed trace must stay closed while still streaming");
assert.strictEqual(chatEl.children[1], oldRowRef, "older message DOM node must be preserved");
assert.strictEqual(oldContentBlock._innerHTMLSets, oldContentWritesBefore, "older message must never be re-rendered during streaming");

// Finish stream -> footer formats duration cleanly
streamMsg.pending = false;
streamMsg.meta = {{ latency_ms: 5566 }};
hooks.updateStreamingMessageDOM(sess, 3);
assert.ok(streamRow.__tmSlots.footerSlot.innerHTML.includes("5.6秒"), "completed footer must show 5.6秒");
assert.ok(streamRow.__tmSlots.caret.classList.contains("hidden"), "streaming caret must hide on completion");

// Also verify console.html uses formatDuration
const consoleSrc = fs.readFileSync(path.join(staticDir, "console.html"), "utf8");
assert.ok(consoleSrc.includes("function formatDuration(ms)") && consoleSrc.includes("小时") && consoleSrc.includes("分钟"));

console.log(JSON.stringify({{ ok: true, katexCalls }}));
"""
    proc = subprocess.run(
        [_NODE_BIN, "-e", wrapper],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Incremental DOM harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["ok"] is True


def test_app_js_hardened_markdown_math_and_multiround_trace_regressions() -> None:
    out = _run_node_harness(
        """
        const assert = require("assert");

        // 1. Multi-round reasoning with reused item_id "rs_0" across a tool call must NOT glue rounds together
        const multiMsg = { role: "assistant", content: "", trace: [], tokens: [] };
        const proc = hooks.createResponsesTurnProcessor(multiMsg, Date.now());
        proc.handleEvent("response.output_item.added", { item: { id: "rs_0", type: "reasoning" } });
        proc.handleEvent("response.reasoning_text.delta", { item_id: "rs_0", delta: "第一轮思考 $a=1$" });
        proc.handleEvent("response.reasoning_text.done", { item_id: "rs_0", text: "第一轮思考 $a=1$" });
        proc.handleEvent("response.output_item.done", {
          item: { id: "rs_0", type: "reasoning", content: [{ type: "reasoning_text", text: "第一轮思考 $a=1$" }] },
        });
        proc.handleEvent("response.output_item.added", {
          item: { id: "fc_0", call_id: "call_1", type: "function_call", name: "get_current_time", arguments: "{}" },
        });
        proc.handleEvent("response.output_item.done", {
          item: { id: "fc_0", call_id: "call_1", type: "function_call", name: "get_current_time", arguments: "{}" },
        });
        proc.resetTurnForNextStep();
        proc.handleEvent("response.output_item.added", { item: { id: "rs_0", type: "reasoning" } });
        proc.handleEvent("response.reasoning_text.delta", { item_id: "rs_0", delta: "第二轮思考 $b=2$" });
        proc.handleEvent("response.reasoning_text.done", { item_id: "rs_0", text: "第二轮思考 $b=2$" });
        proc.handleEvent("response.output_item.done", {
          item: { id: "rs_0", type: "reasoning", content: [{ type: "reasoning_text", text: "第二轮思考 $b=2$" }] },
        });
        assert.strictEqual(multiMsg.trace.length, 3, "must have think -> tool -> think, got " + JSON.stringify(multiMsg.trace));
        assert.strictEqual(multiMsg.trace[0].type, "think");
        assert.strictEqual(multiMsg.trace[0].text, "第一轮思考 $a=1$");
        assert.strictEqual(multiMsg.trace[1].type, "tool");
        assert.strictEqual(multiMsg.trace[2].type, "think");
        assert.strictEqual(multiMsg.trace[2].text, "第二轮思考 $b=2$");

        // 2. Tight display equations containing pipe | (absolute value / conditional probability) must split cleanly
        const pipeEqs = Array.from({ length: 20 }, (_, i) => `$$P(A_${i} | B) = |x_${i}|$$`).join("\\n");
        assert.strictEqual(hooks.splitMarkdownStableBlocks(pipeEqs).length, 20, "display math with | must not be misclassified as table");
        const pipeThenFence = "Compute $|x| + |y|$:\\n```python\\nprint(abs(x))\\n```\\nAfter";
        assert.strictEqual(hooks.splitMarkdownStableBlocks(pipeThenFence).length, 3, "para with math pipe + fence must split into 3");

        // 3. Single-newline formula lines split incrementally, while multi-line bold/italic spanning newline stay intact
        const singleNl = Array.from({ length: 25 }, (_, i) => `公式${i + 1}: $(x^{${i + 1}})' = ${i + 1}x^{${i}}$`).join("\\n");
        assert.strictEqual(hooks.splitMarkdownStableBlocks(singleNl).length, 25, "single-newline formula lines must split cleanly");
        const boldMulti = "**The formula $x^2$\\ncontinues bold**";
        const boldBlocks = hooks.splitMarkdownStableBlocks(boldMulti);
        assert.strictEqual(boldBlocks.length, 1, "multi-line bold with math must not split");
        assert.ok(hooks.renderMarkdown(boldBlocks[0]).includes("<strong>"), "multi-line bold must render strong");
        const italicMulti = "*The formula $x^2$\\ncontinues italic*";
        const italicBlocks = hooks.splitMarkdownStableBlocks(italicMulti);
        assert.strictEqual(italicBlocks.length, 1, "multi-line italic with math must not split");
        assert.ok(hooks.renderMarkdown(italicBlocks[0]).includes("<em>"), "multi-line italic must render em");

        // 4. List-indented fences (4/6 spaces), blockquoted fences, and multi-line inline code containing $$ must NOT corrupt math state
        const indentFence = "1. Example:\\n\\n    ```bash\\n    echo $$\\n    ```\\n\\n2. Next $x^2$\\n\\n3. Third $y^2$";
        assert.strictEqual(hooks.splitMarkdownStableBlocks(indentFence).length, 3);
        const indentHtml = hooks.renderMarkdown(indentFence);
        assert.ok(indentHtml.includes('class="code-block"') && !indentHtml.includes("<pre><code><div"));

        const ulSixIndentFence = "- Example:\\n\\n      ```python\\n      print('$$')\\n      ```";
        const ulSixHtml = hooks.renderMarkdown(ulSixIndentFence);
        assert.ok(ulSixHtml.includes('class="code-block"') && !ulSixHtml.includes("<pre><code><div"), "6-space list fence must unwrap cleanly: " + ulSixHtml);

        const quoteFence = "> ```bash\\n> echo $$\\n> ```\\n\\nNext $a^2$\\n\\nThird $b^2$";
        assert.strictEqual(hooks.splitMarkdownStableBlocks(quoteFence).length, 3);
        const quoteFenceHtml = hooks.renderMarkdown(quoteFence);
        assert.ok(quoteFenceHtml.includes("<blockquote>") && quoteFenceHtml.includes('class="code-block"'));

        const nlInlineCode = "Use `code\\nwith $$ inside` here.\\n\\nNext $a^2$\\n\\nThird $b^2$";
        assert.strictEqual(hooks.splitMarkdownStableBlocks(nlInlineCode).length, 3);

        // 5. Bare LaTeX environments and blockquote display math
        const bareAlign = "\\\\begin{align}\\na &= b + c \\\\\\\\\\nd &= e + f\\n\\\\end{align}\\n\\n尾段 $z=1$";
        assert.strictEqual(hooks.splitMarkdownStableBlocks(bareAlign).length, 2);
        const alignHtml = hooks.renderMarkdown(bareAlign);
        assert.ok(alignHtml.includes("katex-display") && !alignHtml.includes("katex-error"), "bare align must render cleanly: " + alignHtml);

        const bareEq = "\\\\begin{equation}\\nE = mc^2\\n\\\\end{equation}";
        const eqHtml = hooks.renderMarkdown(bareEq);
        assert.ok(eqHtml.includes("katex-display") && !eqHtml.includes("katex-error"), "bare equation must render cleanly: " + eqHtml);

        const quoteMath = "> $$\\n> E = mc^2\\n> $$";
        const qmHtml = hooks.renderMarkdown(quoteMath);
        assert.ok(qmHtml.includes("<blockquote>") && qmHtml.includes("katex-display") && !qmHtml.includes("&gt;"), "blockquote display math must strip > cleanly: " + qmHtml);

        // 6. Mixed ordered list numbering preserved (1., 2., 1., 2. -> never restarts at start=2 for item 4)
        const ordMix = "1. First\\n2. Second\\n1. Third\\n2. Fourth";
        const ordMixBlocks = hooks.splitMarkdownStableBlocks(ordMix);
        assert.strictEqual(ordMixBlocks.length, 2, "mixed ordered list must keep items 2..4 together: " + JSON.stringify(ordMixBlocks));
        assert.ok(ordMixBlocks[1].includes("Third") && ordMixBlocks[1].includes("Fourth"));

        // 7. Table with math pipes and XSS sanitizes cleanly and preserves alignment
        const mathTable = "| F | Val |\\n| --- | :---: |\\n| $|x|$ | <img src=x onerror=alert(1)> $P(A|B)$ |";
        assert.strictEqual(hooks.splitMarkdownStableBlocks(mathTable).length, 1);
        const tableHtml = hooks.renderMarkdown(mathTable);
        assert.ok(tableHtml.includes("<table>") && tableHtml.includes('align="center"') && tableHtml.includes('class="katex"'));
        assert.ok(!tableHtml.toLowerCase().includes("onerror"), "table XSS must be stripped");

        console.log(JSON.stringify({ ok: true }));
        """
    )
    assert out["ok"] is True
