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


def test_app_js_turn_navigator_extract_group_and_compact() -> None:
    """Verify extractConversationTurns, groupConversationTurns, /compact merging + 60-turn cap, and missing-ts fallbacks."""
    out = _run_node_harness(
        """
        const assert = require("assert");

        // 1. Empty & <=8 turns
        assert.strictEqual(hooks.extractConversationTurns([]).length, 0);
        assert.strictEqual(hooks.extractConversationTurns(null).length, 0);
        assert.strictEqual(hooks.groupConversationTurns([]).length, 0);

        const msgs8 = [];
        for (let i = 1; i <= 8; i++) {
          msgs8.push({ role: "user", content: "问题 " + i, timestamp: 1700000000000 + i * 60000 });
          msgs8.push({ role: "assistant", content: "回答 " + i, timestamp: 1700000000000 + i * 60000 + 5000 });
        }
        const turns8 = hooks.extractConversationTurns(msgs8);
        assert.strictEqual(turns8.length, 8);
        const grouped8 = hooks.groupConversationTurns(turns8);
        assert.strictEqual(grouped8.length, 8);
        assert.ok(grouped8.every((n) => n.kind === "single"));

        // 2. >8 turns: 35 turns -> 20-turn group + 7-turn group + 8 single recent turns
        const msgs35 = [];
        for (let i = 1; i <= 35; i++) {
          msgs35.push({ role: "user", content: "第" + i + "问", timestamp: 1700000000000 + i * 60000 });
          msgs35.push({ role: "assistant", content: "第" + i + "答", timestamp: 1700000000000 + i * 60000 + 1000 });
        }
        const turns35 = hooks.extractConversationTurns(msgs35);
        assert.strictEqual(turns35.length, 35);
        const grouped35 = hooks.groupConversationTurns(turns35);
        assert.strictEqual(grouped35.length, 10, "2 groups + 8 singles = 10 nodes");
        assert.strictEqual(grouped35[0].kind, "group");
        assert.strictEqual(grouped35[0].isCompacted, false);
        assert.strictEqual(grouped35[0].count, 20);
        assert.strictEqual(grouped35[0].anchorRowIdx, 0);
        assert.strictEqual(grouped35[1].kind, "group");
        assert.strictEqual(grouped35[1].count, 7);
        assert.strictEqual(grouped35[1].anchorRowIdx, 40);
        for (let j = 2; j < 10; j++) {
          assert.strictEqual(grouped35[j].kind, "single");
        }
        assert.strictEqual(grouped35[2].snippet, "第28问");
        assert.strictEqual(grouped35[9].snippet, "第35问");

        // 3. /compact metadata creation & repeated /compact merging + 60-turn cap + recentMsgs timestamp preservation
        setFetchHandler(async (url) => {
          if (url === "/v1/responses") {
            return {
              ok: true,
              status: 200,
              headers: { get: () => "application/json" },
              json: async () => ({ output_text: "摘要总结内容" }),
            };
          }
          return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => ({}) };
        });

        const baseTs = Date.now() - 10 * 60000;
        const compactMsgs = [];
        for (let i = 1; i <= 6; i++) {
          compactMsgs.push({ role: "user", content: "旧问题" + i, timestamp: baseTs + i * 60000 });
          compactMsgs.push({ role: "assistant", content: "旧回答" + i, timestamp: baseTs + i * 60000 + 1000 });
        }
        const sess = { id: "s_cmp", title: "cmp", createdAt: baseTs, updatedAt: baseTs, messages: compactMsgs };
        hooks.state.sessions = [sess];
        hooks.state.activeSessionId = sess.id;

        const ok1 = await hooks.compactActiveSession(false);
        assert.strictEqual(ok1, true);
        assert.strictEqual(sess.messages.length, 5);
        const sum1 = sess.messages[0];
        assert.strictEqual(sum1.meta.compacted, true);
        assert.strictEqual(sum1.meta.compactedCount, 4);
        assert.strictEqual(sum1.meta.compactedStartTs, baseTs + 60000);
        assert.strictEqual(sum1.meta.compactedEndTs, baseTs + 4 * 60000 + 1000);
        assert.strictEqual(sum1.meta.compactedTurns.length, 4);
        assert.strictEqual(sess.messages[1].timestamp, baseTs + 5 * 60000);
        assert.strictEqual(sess.messages[3].timestamp, baseTs + 6 * 60000);

        // Add 65 more turns (after sum1.timestamp) and compact again -> verify sum, earliest/latest Ts, and 60-turn cap
        const laterBase = Date.now() + 60000;
        for (let i = 7; i <= 71; i++) {
          sess.messages.push({ role: "user", content: "新问题" + i, timestamp: laterBase + i * 60000 });
          sess.messages.push({ role: "assistant", content: "新回答" + i, timestamp: laterBase + i * 60000 + 1000 });
        }
        const ok2 = await hooks.compactActiveSession(false);
        assert.strictEqual(ok2, true);
        const sum2 = sess.messages[0];
        assert.strictEqual(sum2.meta.compacted, true);
        assert.strictEqual(sum2.meta.compactedCount, 4 + 65);
        assert.strictEqual(sum2.meta.compactedStartTs, baseTs + 60000);
        assert.strictEqual(sum2.meta.compactedEndTs, laterBase + 69 * 60000 + 1000);
        assert.strictEqual(sum2.meta.compactedTurns.length, 60, "compactedTurns must be capped at 60");
        assert.strictEqual(sum2.meta.compactedTurns[59].snippet, "新问题69");
        assert.strictEqual(sess.messages[1].timestamp, laterBase + 70 * 60000);
        assert.strictEqual(sess.messages[3].timestamp, laterBase + 71 * 60000);

        // extractConversationTurns + groupConversationTurns on compacted + missing-timestamp turns
        const mixedMsgs = [
          { role: "assistant", content: "【上下文摘要】\\n旧摘要", meta: { compacted: true, compactedCount: 3 } },
          ...Array.from({ length: 10 }, (_, k) => ([
            { role: "user", content: "无时间戳问题 " + (k + 1) },
            { role: "assistant", content: "无时间戳回答 " + (k + 1) },
          ])).flat(),
        ];
        const mixedTurns = hooks.extractConversationTurns(mixedMsgs);
        assert.strictEqual(mixedTurns[0].kind, "compacted");
        assert.strictEqual(mixedTurns[0].count, 3);
        const mixedNodes = hooks.groupConversationTurns(mixedTurns);
        assert.strictEqual(mixedNodes[0].kind, "group");
        assert.strictEqual(mixedNodes[0].isCompacted, true);
        assert.strictEqual(mixedNodes[1].kind, "group");
        assert.strictEqual(mixedNodes[1].isCompacted, false);
        assert.strictEqual(mixedNodes[1].count, 2);
        assert.strictEqual(mixedNodes[1].startTs, null);
        assert.strictEqual(mixedNodes.slice(2).length, 8);
        assert.strictEqual(mixedNodes[2].timestamp, null);

        console.log(JSON.stringify({ ok: true }));
        """
    )
    assert out["ok"] is True


def test_app_js_turn_nav_missing_timestamp_popover_fallback() -> None:
    """Verify renderTurnNavigator & hover popover render #N, 第 start–end 轮, and 摘要 when timestamps are missing."""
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

function makeEl(id) {{
  const listeners = {{}};
  return {{
    id,
    value: "",
    innerHTML: "",
    textContent: "",
    disabled: false,
    scrollHeight: 400,
    scrollTop: 0,
    clientHeight: 400,
    clientWidth: 1100,
    offsetHeight: 220,
    children: [],
    dataset: {{}},
    style: {{ setProperty: () => {{}} }},
    classList: makeClassList(),
    listeners,
    addEventListener: (ev, fn) => {{ (listeners[ev] = listeners[ev] || []).push(fn); }},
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
  "chat-scroll": makeEl("chat-scroll"),
  "turn-nav": makeEl("turn-nav"),
  "turn-nav-rail": makeEl("turn-nav-rail"),
  "turn-nav-popover": makeEl("turn-nav-popover"),
  main: makeEl("main"),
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
    createElement: (tag) => makeEl(tag),
  }},
  fetch: async () => ({{ ok: true, status: 200, headers: {{ get: () => "application/json" }}, json: async () => ({{}}) }}),
}};
sandbox.globalThis = sandbox; sandbox.window = sandbox; sandbox.self = sandbox;

const ctx = vm.createContext(sandbox);
for (const rel of ["vendor/marked.min.js", "vendor/purify.min.js", "vendor/katex.min.js", "app.js"]) {{
  vm.runInContext(fs.readFileSync(path.join(staticDir, rel), "utf8"), ctx, {{ filename: rel }});
}}

const hooks = ctx.__tinkmindTestHooks;
const msgs = [
  {{ role: "assistant", content: "【上下文摘要】\\n旧摘要要点", meta: {{ compacted: true, compactedCount: 2 }} }},
];
for (let i = 1; i <= 11; i++) {{
  msgs.push({{ role: "user", content: "轮次" + i + " <img onerror=1>" }});
  msgs.push({{ role: "assistant", content: "回答" + i }});
}}
const sess = {{ id: "s_nav", title: "nav", messages: msgs }};
hooks.state.sessions = [sess];
hooks.state.activeSessionId = sess.id;
hooks.renderChatView();

const railHtml = elements["turn-nav-rail"].innerHTML;
assert.ok(!elements["turn-nav"].classList.contains("hidden"), "turn-nav must be visible");
assert.ok(railHtml.includes("is-group is-compacted"), "must render compacted group tick");
assert.ok(railHtml.includes("is-single"), "must render single recent ticks");

const mouseoverFn = elements["turn-nav"].listeners.mouseover[0];
const fakeTick = (nodeIdx) => ({{
  dataset: {{ turnNodeIdx: String(nodeIdx) }},
  closest: (sel) => (sel === ".turn-nav-tick" ? fakeTick(nodeIdx) : null),
}});

// Hover compacted group (nodeIdx 0)
mouseoverFn({{ target: fakeTick(0) }});
const popCompacted = elements["turn-nav-popover"].innerHTML;
assert.ok(popCompacted.includes("已压缩上下文摘要"), "compacted missing-ts header fallback: " + popCompacted);
assert.ok(popCompacted.includes("摘要"), "compacted missing-ts item fallback: " + popCompacted);

// Hover uncompacted older group (nodeIdx 1 -> turns 1..3)
mouseoverFn({{ target: fakeTick(1) }});
const popGroup = elements["turn-nav-popover"].innerHTML;
assert.ok(popGroup.includes("第 1–3 轮"), "group missing-ts header fallback: " + popGroup);
assert.ok(popGroup.includes("#1") && popGroup.includes("#3"), "group missing-ts item prefix: " + popGroup);
assert.ok(!popGroup.includes("<img"), "user snippet must be HTML escaped");

// Hover recent single dot (nodeIdx 2 -> turn 4)
mouseoverFn({{ target: fakeTick(2) }});
const popSingle = elements["turn-nav-popover"].innerHTML;
assert.ok(popSingle.includes("#4"), "single missing-ts prefix #4: " + popSingle);

console.log(JSON.stringify({{ ok: true }}));
"""
    proc = subprocess.run(
        [_NODE_BIN, "-e", wrapper],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Turn nav harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert json.loads(proc.stdout.strip().splitlines()[-1])["ok"] is True


def test_app_js_action_icons_user_copy_and_footer_states() -> None:
    """Verify user/assistant SVG action icons, pending hiding, error/aborted regenerate, and verbatim user copy."""
    out = _run_node_harness(
        """
        const assert = require("assert");

        // 1. getMessageCopyText preserves user text verbatim (including <tag>/<think>)
        const rawUser = { role: "user", content: "测试 <think>原样</think> <tag> & <b>hi</b>" };
        assert.strictEqual(hooks.getMessageCopyText(rawUser), "测试 <think>原样</think> <tag> & <b>hi</b>");

        const rawAssistant = { role: "assistant", content: "<think>secret</think>正式回复<tool_call>{}</tool_call>" };
        assert.strictEqual(hooks.getMessageCopyText(rawAssistant), "正式回复");

        // 2. renderChatView fallback path outputs user stack + Copy icon, assistant Copy+Regen icons, and hides while pending
        const sess = {
          id: "s_icons",
          title: "icons",
          messages: [
            { role: "assistant", content: "无前置用户的欢迎回答", pending: false },
            { role: "user", content: "问题 <tag>one</tag>" },
            { role: "assistant", content: "完整回答", pending: false, meta: { latency_ms: 1200 } },
            { role: "user", content: "中断测试" },
            { role: "assistant", content: "", error: true, pending: false },
            { role: "user", content: "流式测试" },
            { role: "assistant", content: "正在生成...", pending: true },
          ],
        };
        hooks.state.sessions = [sess];
        hooks.state.activeSessionId = sess.id;
        hooks.renderChatView();
        const html = elements["chat-messages"].innerHTML;

        assert.ok(html.includes('class="msg-user-stack"'), "missing .msg-user-stack");
        assert.ok(html.includes('class="msg-user-actions"'), "missing .msg-user-actions");
        assert.ok(html.includes('data-copy-msg-idx="1"'), "user row 1 must have copy icon");
        assert.ok(html.includes('data-copy-msg-idx="3"'), "user row 3 must have copy icon");

        assert.ok(html.includes('data-copy-msg-idx="0"'), "assistant 0 must have copy icon");
        assert.ok(!html.includes('data-regen-msg-idx="0"'), "assistant 0 without preceding user must not have regenerate");

        assert.ok(html.includes('class="msg-footer-actions"'), "missing .msg-footer-actions");
        assert.ok(html.includes('data-copy-msg-idx="2"') && html.includes('data-regen-msg-idx="2"'), "completed assistant 2 must have Copy + Regenerate");

        assert.ok(!html.includes('data-copy-msg-idx="4"'), "empty/error assistant 4 must omit Copy");
        assert.ok(html.includes('data-regen-msg-idx="4"'), "empty/error assistant 4 with preceding user must keep Regenerate");

        assert.ok(!html.includes('data-copy-msg-idx="6"') && !html.includes('data-regen-msg-idx="6"'), "pending assistant 6 must hide action buttons");

        console.log(JSON.stringify({ ok: true }));
        """
    )
    assert out["ok"] is True


def test_app_js_regenerate_assistant_message_flow() -> None:
    """Verify regenerateAssistantMessage stream guard, turn truncation, ts preservation, includeDraft:false, and model/effort."""
    out = _run_node_harness(
        """
        const assert = require("assert");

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

        const calls = [];
        setFetchHandler(async (url, opts) => {
          calls.push({ url, body: JSON.parse(opts.body) });
          return sseResponse([
            ["response.output_item.added", { item: { id: "msg_r", type: "message", role: "assistant" } }],
            ["response.output_text.delta", { item_id: "msg_r", delta: "重新生成的新回复" }],
            ["response.completed", {
              response: {
                id: "resp_regen",
                status: "completed",
                output: [{ id: "msg_r", type: "message" }],
                output_text: "重新生成的新回复",
                usage: { output_tokens: 6 },
              },
            }],
          ]);
        });

        const origUserTs = 1700000123456;
        const sess = {
          id: "s_regen",
          title: "regen",
          messages: [
            { role: "user", content: "第一问", timestamp: origUserTs },
            { role: "assistant", content: "旧第一答", timestamp: origUserTs + 500 },
            { role: "user", content: "第二问", timestamp: origUserTs + 10000 },
            { role: "assistant", content: "旧第二答", timestamp: origUserTs + 11000 },
          ],
        };
        hooks.state.sessions = [sess];
        hooks.state.activeSessionId = sess.id;

        // 1. Guarded while streaming
        hooks.state.activeStreams.set(sess.id, { msg: {} });
        await hooks.regenerateAssistantMessage(1);
        assert.strictEqual(calls.length, 0, "must not regenerate while active stream exists");
        hooks.state.activeStreams.delete(sess.id);

        // 2. Put huge unsent draft in #chat-input that would exceed 90% context if includeDraft were true
        hooks.state.models = [{ id: "Custom-Model-X", name: "Custom-Model-X", context_length: 1024 }];
        hooks.state.selectedModelId = "Custom-Model-X";
        hooks.state.effortIdx = 2; // High
        elements["chat-input"].value = "草稿".repeat(2000);

        // Regenerate assistant at index 1 -> truncates turns 2 & 3, preserves origUserTs, does NOT compact
        await hooks.regenerateAssistantMessage(1);

        const respCalls = calls.filter((c) => c.url === "/v1/responses");
        assert.strictEqual(respCalls.length, 1, "must invoke /v1/responses exactly once (no /compact call)");
        assert.strictEqual(respCalls[0].body.model, "Custom-Model-X");
        assert.deepStrictEqual(respCalls[0].body.reasoning, { effort: "high" });
        assert.strictEqual(respCalls[0].body.stream, true);

        assert.strictEqual(sess.messages.length, 2, "must truncate subsequent turns after regenerated turn");
        assert.strictEqual(sess.messages[0].role, "user");
        assert.strictEqual(sess.messages[0].content, "第一问");
        assert.strictEqual(sess.messages[0].timestamp, origUserTs, "must preserve original user timestamp");
        assert.strictEqual(sess.messages[1].role, "assistant");
        assert.strictEqual(sess.messages[1].content, "重新生成的新回复");
        assert.strictEqual(elements["chat-input"].value, "草稿".repeat(2000), "must not clear unsent draft");

        console.log(JSON.stringify({ ok: true }));
        """
    )
    assert out["ok"] is True


def test_app_js_trace_master_single_timer_inline_summary() -> None:
    """Follow-up #4: verify single-timer .trace-master-summary with no icon, .trace-chevron, and zero .trace-meta."""
    out = _run_node_harness(
        """
        const assert = require("assert");

        // 1. Completed think step -> 已思考（用时 5.6秒）, title + chevron (no icon), ZERO .trace-meta in summary
        const completedMsg = {
          role: "assistant",
          content: "最终回答",
          thinkElapsedMs: 5566,
          trace: [{ type: "think", text: "思考过程", closed: true }],
          pending: false,
        };
        const htmlDone = hooks.renderTraceHtml(completedMsg, false, true);
        assert.ok(!htmlDone.includes('trace-think-icon'), "must NOT render .trace-think-icon");
        assert.ok(htmlDone.includes('class="trace-title-text">已思考（用时 5.6秒）</span>'), "must render single timer title: " + htmlDone);
        assert.ok(htmlDone.includes('class="trace-chevron"'), "must render trailing .trace-chevron");
        const summaryStart = htmlDone.indexOf('<summary class="trace-master-summary">');
        const summaryEnd = htmlDone.indexOf("</summary>", summaryStart);
        const masterSummaryHtml = htmlDone.slice(summaryStart, summaryEnd);
        assert.ok(!masterSummaryHtml.includes("trace-meta"), "master summary must NOT contain duplicate .trace-meta: " + masterSummaryHtml);

        // 2. Live streaming think step -> 思考中（...） and zero .trace-meta
        const liveMsg = {
          role: "assistant",
          content: "",
          thinkStartedAt: Date.now() - 12500,
          thinkElapsedMs: 0,
          trace: [{ type: "think", text: "实时推理中", closed: false }],
          pending: true,
        };
        const htmlLive = hooks.renderTraceHtml(liveMsg, true, false);
        assert.ok(htmlLive.includes("思考中（"), "live trace must show 思考中（...）: " + htmlLive);
        const liveSumStart = htmlLive.indexOf('<summary class="trace-master-summary">');
        const liveSumEnd = htmlLive.indexOf("</summary>", liveSumStart);
        assert.ok(!htmlLive.slice(liveSumStart, liveSumEnd).includes("trace-meta"), "live master summary must NOT contain .trace-meta");

        console.log(JSON.stringify({ ok: true }));
        """
    )
    assert out["ok"] is True

    # 3. Incremental streaming DOM path (ensureTraceMasterDOM / syncTraceSlotDOM / updateLiveTimersDOM)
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
    tagName: String(tagOrId || "DIV").toUpperCase(),
    className: "",
    textContent: "",
    value: "",
    disabled: false,
    open: false,
    scrollHeight: 400,
    scrollTop: 400,
    clientHeight: 400,
    _innerHTML: "",
    children: [],
    dataset: {{}},
    style: {{ setProperty: () => {{}} }},
    classList: makeClassList(),
    addEventListener() {{}},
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
    set(v) {{ this._innerHTML = String(v); if (v === "") this.children.length = 0; }},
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
const liveMsg = {{
  role: "assistant",
  content: "",
  trace: [{{ type: "think", text: "推理步骤", closed: false }}],
  thinkStartedAt: Date.now() - 3200,
  thinkElapsedMs: 0,
  pending: true,
}};
const sess = {{
  id: "s_trace_dom",
  title: "trace",
  messages: [{{ role: "user", content: "q" }}, liveMsg],
}};
hooks.state.sessions = [sess];
hooks.state.activeSessionId = sess.id;
hooks.renderChatView();

const asstRow = elements["chat-messages"].children[1];
const traceSlot = asstRow.__tmSlots.traceSlot;
const traceRefs = traceSlot.__tmRefs;
assert.ok(traceRefs && traceRefs.titleSpan, "traceRefs must exist");
assert.strictEqual(traceRefs.metaSpan, undefined, "traceRefs must NOT have separate metaSpan");
assert.ok(traceRefs.titleSpan.textContent.startsWith("思考中（"), "live titleSpan: " + traceRefs.titleSpan.textContent);

const masterSummary = traceRefs.details.children[0];
assert.strictEqual(masterSummary.className, "trace-master-summary");
assert.strictEqual(masterSummary.children.length, 1, "summary must have only .trace-summary-left");
const summaryLeft = masterSummary.children[0];
assert.strictEqual(summaryLeft.children.length, 2, "summary left must have ONLY title + chevron (no icon)");
assert.strictEqual(summaryLeft.children[0].className, "trace-title-text");
assert.strictEqual(summaryLeft.children[1].className, "trace-chevron");

// Finish thinking -> 已思考（用时 ...）
liveMsg.trace[0].closed = true;
liveMsg.thinkStartedAt = null;
liveMsg.thinkElapsedMs = 4500;
liveMsg.pending = false;
liveMsg.content = "完成";
hooks.updateStreamingMessageDOM(sess, 1);
assert.strictEqual(traceRefs.titleSpan.textContent, "已思考（用时 4.5秒）");

console.log(JSON.stringify({{ ok: true }}));
"""
    proc = subprocess.run(
        [_NODE_BIN, "-e", wrapper],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Trace DOM harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert json.loads(proc.stdout.strip().splitlines()[-1])["ok"] is True


def test_app_js_preview_drawer_resize_and_turn_nav_coexistence() -> None:
    """Follow-up #3: verify clampPreviewWidth, getMaxPreviewWidth, open/closePreviewDrawer, and #turn-nav coexistence."""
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

function makeEl(id) {{
  const listeners = {{}};
  const attrs = {{}};
  const styleProps = {{}};
  return {{
    id,
    value: "",
    innerHTML: "",
    textContent: "",
    disabled: false,
    scrollHeight: 400,
    scrollTop: 0,
    clientHeight: 600,
    clientWidth: 720,
    offsetWidth: 256,
    offsetHeight: 200,
    children: [],
    dataset: {{}},
    attrs,
    styleProps,
    style: {{
      setProperty: (k, v) => {{ styleProps[k] = v; }},
      removeProperty: (k) => {{ delete styleProps[k]; }},
    }},
    classList: makeClassList(),
    listeners,
    addEventListener: (ev, fn) => {{ (listeners[ev] = listeners[ev] || []).push(fn); }},
    querySelector: () => null,
    querySelectorAll: () => [],
    closest: () => null,
    setAttribute: (k, v) => {{ attrs[k] = v; }},
    focus: () => {{}},
    select: () => {{}},
    appendChild: () => {{}},
    remove: () => {{}},
  }};
}}

const elements = {{
  app: makeEl("app"),
  sidebar: makeEl("sidebar"),
  "chat-input": makeEl("chat-input"),
  "btn-send": makeEl("btn-send"),
  "chat-messages": makeEl("chat-messages"),
  "chat-scroll": makeEl("chat-scroll"),
  "turn-nav": makeEl("turn-nav"),
  "turn-nav-rail": makeEl("turn-nav-rail"),
  "turn-nav-popover": makeEl("turn-nav-popover"),
  "preview-drawer": makeEl("preview-drawer"),
  "preview-resizer": makeEl("preview-resizer"),
  "preview-iframe": makeEl("preview-iframe"),
  "preview-lang-label": makeEl("preview-lang-label"),
  "btn-preview-expand": makeEl("btn-preview-expand"),
  main: makeEl("main"),
}};
elements["preview-drawer"].classList.add("hidden");

const sandbox = {{
  console, TextEncoder, TextDecoder, URL, Intl, Date, Math, Number, String, Array, Object, Map, Set, RegExp, Error, JSON, AbortController,
  innerWidth: 1440,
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
    createElement: (tag) => makeEl(tag),
  }},
  fetch: async () => ({{ ok: true, status: 200, headers: {{ get: () => "application/json" }}, json: async () => ({{}}) }}),
}};
sandbox.globalThis = sandbox; sandbox.window = sandbox; sandbox.self = sandbox;

const ctx = vm.createContext(sandbox);
for (const rel of ["vendor/marked.min.js", "vendor/purify.min.js", "vendor/katex.min.js", "app.js"]) {{
  vm.runInContext(fs.readFileSync(path.join(staticDir, rel), "utf8"), ctx, {{ filename: rel }});
}}

const hooks = ctx.__tinkmindTestHooks;

// 1. getMaxPreviewWidth & clampPreviewWidth
hooks.state.sidebarCollapsed = false;
hooks.state.isNarrowViewport = false;
// winW=1440, sidebarW=256 -> min(1080, 1440 - 256 - 360) = 824
assert.strictEqual(hooks.getMaxPreviewWidth(), 824);
assert.strictEqual(hooks.clampPreviewWidth(100), 320, "must clamp below min to 320");
assert.strictEqual(hooks.clampPreviewWidth(2000), 824, "must clamp above max to 824");
assert.strictEqual(hooks.clampPreviewWidth(512.4), 512);
assert.strictEqual(hooks.clampPreviewWidth("bad"), 430, "NaN must fall back to default 430");

hooks.state.sidebarCollapsed = true;
// winW=1440, sidebarW=0 -> min(1080, 1440 - 360) = 1080
assert.strictEqual(hooks.getMaxPreviewWidth(), 1080);

// 2. openPreviewDrawer & closePreviewDrawer + #turn-nav coexistence
const sess = {{
  id: "s_pv",
  title: "pv",
  messages: [
    {{ role: "user", content: "生成网页" }},
    {{ role: "assistant", content: "```html\\n<div>ok</div>\\n```" }},
  ],
}};
hooks.state.sessions = [sess];
hooks.state.activeSessionId = sess.id;
hooks.renderChatView();

elements.main.clientWidth = 700;
hooks.openPreviewDrawer("html", "<div>ok</div>");
assert.strictEqual(hooks.state.previewLang, "html");
assert.strictEqual(hooks.state.previewSource, "<div>ok</div>");
assert.strictEqual(elements["preview-iframe"].attrs.sandbox, "allow-scripts");
assert.ok(!elements["preview-drawer"].classList.contains("hidden"), "preview drawer must be open");
assert.ok(!elements["turn-nav"].classList.contains("hidden"), "#turn-nav must remain visible when main.clientWidth >= 420");

// Hover tick when main.clientWidth=700 -> popover maxWidth = 700 - 48 = 652px
const mouseoverFn = elements["turn-nav"].listeners.mouseover[0];
const fakeTick = {{ dataset: {{ turnNodeIdx: "0" }}, closest: (s) => (s === ".turn-nav-tick" ? fakeTick : null) }};
mouseoverFn({{ target: fakeTick }});
assert.strictEqual(elements["turn-nav-popover"].style.maxWidth, "652px");

// main.clientWidth=420 -> #turn-nav still visible, maxWidth = 372px
elements.main.clientWidth = 420;
hooks.renderTurnNavigator(sess);
assert.ok(!elements["turn-nav"].classList.contains("hidden"), "#turn-nav must stay visible at 420px");
mouseoverFn({{ target: fakeTick }});
assert.strictEqual(elements["turn-nav-popover"].style.maxWidth, "372px");

// main.clientWidth=419 -> #turn-nav hides
elements.main.clientWidth = 419;
hooks.renderTurnNavigator(sess);
assert.ok(elements["turn-nav"].classList.contains("hidden"), "#turn-nav must hide when main.clientWidth < 420");

hooks.closePreviewDrawer();
assert.ok(elements["preview-drawer"].classList.contains("hidden"), "closePreviewDrawer must hide drawer");

console.log(JSON.stringify({{ ok: true }}));
"""
    proc = subprocess.run(
        [_NODE_BIN, "-e", wrapper],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Preview drawer harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert json.loads(proc.stdout.strip().splitlines()[-1])["ok"] is True


def test_app_js_default_light_theme_and_direct_toggle() -> None:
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

function makeEl(id) {{
  const listeners = {{}};
  const attrs = {{}};
  return {{
    id,
    src: "",
    value: "",
    innerHTML: "",
    textContent: "",
    disabled: false,
    scrollHeight: 40,
    scrollTop: 0,
    dataset: {{}},
    attrs,
    style: {{ setProperty: () => {{}} }},
    classList: makeClassList(),
    listeners,
    addEventListener: (ev, fn) => {{
      (listeners[ev] = listeners[ev] || []).push(fn);
    }},
    querySelector: () => null,
    querySelectorAll: () => [],
    closest: () => null,
    setAttribute: (k, v) => {{ attrs[k] = String(v); }},
    getAttribute: (k) => (k in attrs ? attrs[k] : null),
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
  "sidebar-logo-img": makeEl("sidebar-logo-img"),
  "welcome-logo-img": makeEl("welcome-logo-img"),
  "btn-theme-toggle": makeEl("btn-theme-toggle"),
}};

const docAttrs = {{}};
const storageMap = new Map();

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
    documentElement: {{ setAttribute: (k, v) => {{ docAttrs[k] = String(v); }} }},
    getElementById: (id) => elements[id] || null,
    querySelectorAll: () => [],
    addEventListener: () => {{}},
    createElement: (tag) => makeEl(tag),
  }},
  fetch: async () => ({{
    ok: true,
    status: 200,
    headers: {{ get: () => "application/json" }},
    json: async () => ({{}}),
  }}),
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

const hooks = ctx.__tinkmindTestHooks;
const btn = elements["btn-theme-toggle"];

// 1. Fresh load defaults to light theme
assert.strictEqual(hooks.state.theme, "light");
assert.strictEqual(docAttrs["data-theme"], "light");
assert.strictEqual(elements["sidebar-logo-img"].src, "/assets/tinkmind_logo_light.svg");
assert.strictEqual(elements["welcome-logo-img"].src, "/assets/tinkmind_logo_light.svg");
assert.strictEqual(btn.attrs["aria-pressed"], "false");
assert.strictEqual(btn.attrs["data-theme-state"], "light");

// 2. Single click directly toggles to dark mode
assert.strictEqual((btn.listeners.click || []).length, 1);
btn.listeners.click[0]();
assert.strictEqual(hooks.state.theme, "dark");
assert.strictEqual(docAttrs["data-theme"], "dark");
assert.strictEqual(elements["sidebar-logo-img"].src, "/assets/tinkmind_logo_dark.svg");
assert.strictEqual(elements["welcome-logo-img"].src, "/assets/tinkmind_logo_dark.svg");
assert.strictEqual(btn.attrs["aria-pressed"], "true");
assert.strictEqual(btn.attrs["data-theme-state"], "dark");
assert.strictEqual(storageMap.get("tinkmind_theme_v1"), "dark");

// 3. Second click toggles right back to light mode
btn.listeners.click[0]();
assert.strictEqual(hooks.state.theme, "light");
assert.strictEqual(docAttrs["data-theme"], "light");
assert.strictEqual(elements["sidebar-logo-img"].src, "/assets/tinkmind_logo_light.svg");
assert.strictEqual(btn.attrs["aria-pressed"], "false");
assert.strictEqual(btn.attrs["data-theme-state"], "light");
assert.strictEqual(storageMap.get("tinkmind_theme_v1"), "light");

// 4. Invalid theme value falls back safely to light
hooks.applyTheme("invalid-theme");
assert.strictEqual(hooks.state.theme, "light");
assert.strictEqual(docAttrs["data-theme"], "light");

console.log(JSON.stringify({{ ok: true }}));
"""
    proc = subprocess.run(
        [_NODE_BIN, "-e", wrapper],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Theme toggle harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert json.loads(proc.stdout.strip().splitlines()[-1])["ok"] is True
