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
