from __future__ import annotations

from functools import partial
import http.server
import json
import os
from pathlib import Path
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright_sync.sync_playwright

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WEB_DIR = _REPO_ROOT / "TinkMind_Web"
_GO_BIN = shutil.which("go")

pytestmark = pytest.mark.skipif(_GO_BIN is None, reason="Go toolchain not installed")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _launch_chromium(p: Any):
    """Launch headless Chromium using Playwright's browser or local cached/system Chrome/Edge."""
    errors: List[str] = []
    try:
        return p.chromium.launch(headless=True)
    except Exception as exc:
        errors.append(f"default: {exc}")

    # Check existing ms-playwright cache on Windows/POSIX for any installed chromium revision
    ms_pw_dirs = [
        Path.home() / "AppData" / "Local" / "ms-playwright",
        Path.home() / ".cache" / "ms-playwright",
    ]
    for root in ms_pw_dirs:
        if not root.exists():
            continue
        for pat in (
            "chromium-*/chrome-win*/chrome.exe",
            "chromium_headless_shell-*/chrome-win*/chrome-headless-shell.exe",
            "chromium-*/chrome-linux*/chrome",
        ):
            for exe in sorted(root.glob(pat), reverse=True):
                if exe.is_file():
                    try:
                        return p.chromium.launch(headless=True, executable_path=str(exe))
                    except Exception as exc:
                        errors.append(f"{exe}: {exc}")

    for channel in ("chrome", "msedge"):
        try:
            return p.chromium.launch(headless=True, channel=channel)
        except Exception as exc:
            errors.append(f"channel={channel}: {exc}")

    pytest.skip("No launchable Chromium/Chrome/Edge browser found: " + "; ".join(errors))


class _MockUpstreamState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.responses_calls: List[Dict[str, Any]] = []
        self.reply_seq = 0
        self.hold_event: Optional[threading.Event] = None

    def set_hold(self) -> threading.Event:
        with self.lock:
            ev = threading.Event()
            self.hold_event = ev
            return ev

    def release_hold(self) -> None:
        with self.lock:
            if self.hold_event is not None:
                self.hold_event.set()
                self.hold_event = None


class _MockUpstreamHandler(http.server.BaseHTTPRequestHandler):
    state: _MockUpstreamState

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model_name": "TinkMind-1.3B",
                    "cuda_available": False,
                    "model_loaded": True,
                },
            )
            return
        if path in ("/v1/models", "/models"):
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "TinkMind-1.3B",
                            "object": "model",
                            "created": 1700000000,
                            "owned_by": "tinkmind",
                            "context_length": 131072,
                        }
                    ],
                },
            )
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/responses", "/responses"):
            self._send_json(404, {"error": "not found"})
            return

        length = int(self.headers.get("Content-Length", "0") or 0)
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        body = json.loads(raw_body.decode("utf-8"))

        with self.state.lock:
            self.state.responses_calls.append(body)
            self.state.reply_seq += 1
            seq = self.state.reply_seq
            hold_ev = self.state.hold_event

        inp = body.get("input")
        last_user_text = ""
        if isinstance(inp, str):
            last_user_text = inp
        elif isinstance(inp, list):
            for item in reversed(inp):
                if isinstance(item, dict) and item.get("role") == "user":
                    c = item.get("content")
                    if isinstance(c, str):
                        last_user_text = c
                        break

        if not body.get("stream", False):
            self._send_json(
                200,
                {
                    "id": f"resp_cmp_{seq}",
                    "object": "response",
                    "status": "completed",
                    "output": [
                        {
                            "id": f"msg_cmp_{seq}",
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "已压缩的历史核心要点。"}],
                        }
                    ],
                    "output_text": "已压缩的历史核心要点。",
                    "usage": {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
                },
            )
            return

        has_sb_output = False
        sb_output_payload: Dict[str, Any] = {}
        if isinstance(inp, list):
            for item in inp:
                if isinstance(item, dict) and item.get("type") == "function_call_output" and item.get("call_id") == "call_sb_sixes":
                    has_sb_output = True
                    try:
                        sb_output_payload = json.loads(str(item.get("output") or "{}"))
                    except Exception:
                        sb_output_payload = {}

        if "SANDBOX_COUNT_SIXES" in last_user_text and not has_sb_output:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def emit_fc(ev: str, payload: Dict[str, Any]) -> None:
                frame = f"event: {ev}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(frame)
                self.wfile.flush()

            code_str = 'const s = "666666666"; console.log("counted"); return { count: [...s].filter(c => c === "6").length, len: s.length };'
            args_json = json.dumps({"code": code_str}, ensure_ascii=False)
            emit_fc("response.created", {"type": "response.created", "response": {"id": f"resp_{seq}"}})
            emit_fc("response.output_item.added", {"type": "response.output_item.added", "output_index": 0, "item": {"id": f"rs_{seq}", "type": "reasoning"}})
            emit_fc("response.reasoning_text.delta", {"type": "response.reasoning_text.delta", "item_id": f"rs_{seq}", "delta": "用代码沙箱精确数一下 6 的个数"})
            emit_fc("response.output_item.done", {"type": "response.output_item.done", "output_index": 0, "item": {"id": f"rs_{seq}", "type": "reasoning", "content": [{"type": "reasoning_text", "text": "用代码沙箱精确数一下 6 的个数"}]}})
            emit_fc("response.output_item.added", {"type": "response.output_item.added", "output_index": 1, "item": {"id": f"fc_{seq}", "type": "function_call", "call_id": "call_sb_sixes", "name": "code_sandbox"}})
            emit_fc("response.function_call_arguments.done", {"type": "response.function_call_arguments.done", "item_id": f"fc_{seq}", "output_index": 1, "arguments": args_json})
            emit_fc("response.output_item.done", {"type": "response.output_item.done", "output_index": 1, "item": {"id": f"fc_{seq}", "type": "function_call", "call_id": "call_sb_sixes", "name": "code_sandbox", "arguments": args_json}})
            emit_fc("response.completed", {
                "type": "response.completed",
                "response": {
                    "id": f"resp_{seq}",
                    "status": "completed",
                    "output": [
                        {"id": f"rs_{seq}", "type": "reasoning", "content": [{"type": "reasoning_text", "text": "用代码沙箱精确数一下 6 的个数"}]},
                        {"id": f"fc_{seq}", "type": "function_call", "call_id": "call_sb_sixes", "name": "code_sandbox", "arguments": args_json},
                    ],
                    "usage": {"input_tokens": 12, "output_tokens": 10, "total_tokens": 22},
                },
            })
            return

        if "SANDBOX_COUNT_SIXES" in last_user_text and has_sb_output:
            res_obj = sb_output_payload.get("result") or {}
            reply_text = f"沙箱实测完成：一共 {res_obj.get('count')} 个 6（总长度 {res_obj.get('len')}，stdout={sb_output_payload.get('stdout')}）。"
        elif "PREVIEW_HTML" in last_user_text:
            reply_text = (
                f"回复 #{seq}：以下是可预览代码：\n\n"
                "```html\n<div id=\"pv-box\">Preview OK</div>\n```"
            )
        else:
            reply_text = (
                f"回复 #{seq}：针对「{last_user_text[:24]}」的完整回答，"
                "这是一段用于验证左右对称内边距和换行对齐效果的测试文本。"
            )

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def emit(ev: str, payload: Dict[str, Any]) -> None:
            frame = f"event: {ev}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(frame)
            self.wfile.flush()

        emit("response.created", {"type": "response.created", "response": {"id": f"resp_{seq}"}})
        emit(
            "response.output_item.added",
            {"type": "response.output_item.added", "output_index": 0, "item": {"id": f"rs_{seq}", "type": "reasoning"}},
        )
        emit(
            "response.reasoning_text.delta",
            {"type": "response.reasoning_text.delta", "item_id": f"rs_{seq}", "delta": "分析问题步骤"},
        )
        time.sleep(0.02)
        emit(
            "response.output_item.done",
            {"type": "response.output_item.done", "output_index": 0, "item": {"id": f"rs_{seq}", "type": "reasoning"}},
        )
        emit(
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {"id": f"msg_{seq}", "type": "message", "role": "assistant"},
            },
        )
        emit(
            "response.output_text.delta",
            {"type": "response.output_text.delta", "item_id": f"msg_{seq}", "delta": reply_text},
        )

        if "HOLD_STREAM" in last_user_text and hold_ev is not None:
            hold_ev.wait(timeout=10.0)

        emit(
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    "id": f"resp_{seq}",
                    "status": "completed",
                    "output": [
                        {"id": f"rs_{seq}", "type": "reasoning"},
                        {"id": f"msg_{seq}", "type": "message"},
                    ],
                    "output_text": reply_text,
                    "usage": {"input_tokens": 12, "output_tokens": 18},
                    "tinkmind": {"latency_ms": 1200, "avg_exit_steps": 1.4},
                },
            },
        )


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def _wait_http_ready(url: str, timeout: float = 15.0) -> None:
    import urllib.request

    deadline = time.time() + timeout
    last_err: Optional[Exception] = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = exc
        time.sleep(0.1)
    raise RuntimeError(f"Server did not become ready at {url}: {last_err}")


def _rects_overlap(a: Dict[str, float], b: Dict[str, float]) -> bool:
    return not (
        a["right"] <= b["left"] + 0.5
        or a["left"] >= b["right"] - 0.5
        or a["bottom"] <= b["top"] + 0.5
        or a["top"] >= b["bottom"] - 0.5
    )


def test_web_ui_chromium_layout_turn_nav_actions_and_themes() -> None:
    assert _GO_BIN is not None

    with tempfile.TemporaryDirectory(prefix="tinkmind_e2e_") as tmp_str:
        tmp_dir = Path(tmp_str)
        bin_name = "tinkmind_web.exe" if sys.platform.startswith("win") else "tinkmind_web"
        bin_path = tmp_dir / bin_name
        data_dir = tmp_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        build_proc = subprocess.run(
            [_GO_BIN, "build", "-o", str(bin_path), "."],
            cwd=str(_WEB_DIR),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert build_proc.returncode == 0, f"go build failed:\n{build_proc.stdout}\n{build_proc.stderr}"

        mock_state = _MockUpstreamState()

        class BoundHandler(_MockUpstreamHandler):
            state = mock_state

        mock_server = _ThreadingHTTPServer(("127.0.0.1", 0), BoundHandler)
        mock_port = int(mock_server.server_address[1])
        mock_thread = threading.Thread(target=mock_server.serve_forever, daemon=True)
        mock_thread.start()

        web_port = _find_free_port()
        console_path = "/c-testconsolee2e123456"
        admin_token = "e2e-admin-secret-token"
        env = os.environ.copy()
        env.update(
            {
                "TINKMIND_LISTEN": f"127.0.0.1:{web_port}",
                "TINKMIND_BACKEND_URL": f"http://127.0.0.1:{mock_port}",
                "TINKMIND_OPENAI_BASE_URL": f"http://127.0.0.1:{mock_port}/v1",
                "TINKMIND_OPENAI_API_KEY": "sk-mock-e2e-key",
                "TINKMIND_API_HOST": "api.tinkmind.local",
                "TINKMIND_CONSOLE_PATH": console_path,
                "TINKMIND_ADMIN_TOKEN": admin_token,
                "TINKMIND_DATA_DIR": str(data_dir),
                "TINKMIND_RATE_LIMIT_RPS": "200",
                "TINKMIND_RATE_LIMIT_BURST": "400",
            }
        )

        web_proc = subprocess.Popen(
            [str(bin_path)],
            cwd=str(tmp_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        try:
            base_url = f"http://127.0.0.1:{web_port}"
            _wait_http_ready(f"{base_url}/api/health", timeout=15.0)

            with sync_playwright() as p:
                browser = _launch_chromium(p)
                context = browser.new_context(viewport={"width": 1440, "height": 900})
                context.grant_permissions(["clipboard-read", "clipboard-write"], origin=base_url)
                page = context.new_page()

                console_errors: List[str] = []
                page_errors: List[str] = []
                bad_responses: List[str] = []

                page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
                )
                page.on("pageerror", lambda err: page_errors.append(str(err)))
                page.on(
                    "response",
                    lambda res: bad_responses.append(f"{res.status} {res.url}")
                    if res.status >= 400
                    else None,
                )

                page.goto(base_url, wait_until="networkidle")

                # 0. Initial load checks: default light theme, SEO meta tags, removed tools button/modal, icon-only sun/moon toggle
                init_meta = page.evaluate(
                    """() => {
                        const desc = document.querySelector('meta[name="description"]')?.getAttribute('content') || '';
                        const ogDesc = document.querySelector('meta[property="og:description"]')?.getAttribute('content') || '';
                        const btn = document.getElementById('btn-theme-toggle');
                        const sun = btn?.querySelector('.theme-icon-sun');
                        const moon = btn?.querySelector('.theme-icon-moon');
                        return {
                            theme: document.documentElement.getAttribute('data-theme'),
                            bodyBg: getComputedStyle(document.body).backgroundColor,
                            title: document.title,
                            desc,
                            ogDesc,
                            sidebarLogo: document.getElementById('sidebar-logo-img')?.getAttribute('src') || '',
                            welcomeLogo: document.getElementById('welcome-logo-img')?.getAttribute('src') || '',
                            hasToolsBtn: document.getElementById('btn-tools-modal') !== null,
                            hasToolsModal: document.getElementById('tools-modal') !== null,
                            hasPrefsPopover: document.getElementById('prefs-popover') !== null,
                            hasPrefsBtn: document.getElementById('btn-prefs-toggle') !== null,
                            toggleText: (btn?.innerText || '').trim(),
                            sunVis: sun ? getComputedStyle(sun).visibility : '',
                            moonVis: moon ? getComputedStyle(moon).visibility : '',
                        };
                    }"""
                )
                assert init_meta["theme"] == "light", f"expected default light theme, got {init_meta}"
                assert init_meta["bodyBg"] == "rgb(255, 255, 255)", f"expected light bg on first load: {init_meta}"
                assert "TinkMind" in init_meta["title"] and len(init_meta["desc"]) >= 30
                assert init_meta["ogDesc"] == init_meta["desc"]
                assert init_meta["sidebarLogo"].endswith("/assets/tinkmind_logo_light.svg")
                assert init_meta["welcomeLogo"].endswith("/assets/tinkmind_logo_light.svg")
                assert not init_meta["hasToolsBtn"] and not init_meta["hasToolsModal"]
                assert not init_meta["hasPrefsPopover"] and not init_meta["hasPrefsBtn"]
                assert init_meta["toggleText"] == "", f"theme toggle must be icon-only, got text={init_meta['toggleText']!r}"
                assert init_meta["sunVis"] == "visible" and init_meta["moonVis"] == "hidden"

                # Single click switches directly to dark mode with moon icon; second click returns to light with sun icon
                page.click("#btn-theme-toggle")
                page.wait_for_function(
                    "() => document.documentElement.getAttribute('data-theme') === 'dark' && getComputedStyle(document.body).backgroundColor === 'rgb(10, 10, 11)'",
                    timeout=5000,
                )
                page.wait_for_timeout(240)
                dark_icons = page.evaluate(
                    """() => ({
                        sunVis: getComputedStyle(document.querySelector('#btn-theme-toggle .theme-icon-sun')).visibility,
                        moonVis: getComputedStyle(document.querySelector('#btn-theme-toggle .theme-icon-moon')).visibility,
                        logo: document.getElementById('sidebar-logo-img')?.getAttribute('src') || '',
                    })"""
                )
                assert dark_icons["moonVis"] == "visible" and dark_icons["sunVis"] == "hidden", f"dark icons: {dark_icons}"
                assert dark_icons["logo"].endswith("/assets/tinkmind_logo_dark.svg")

                # Reload while dark -> must persist dark theme and moon icon
                page.reload(wait_until="networkidle")
                reloaded_dark = page.evaluate(
                    """() => ({
                        theme: document.documentElement.getAttribute('data-theme'),
                        bodyBg: getComputedStyle(document.body).backgroundColor,
                        sunVis: getComputedStyle(document.querySelector('#btn-theme-toggle .theme-icon-sun')).visibility,
                        moonVis: getComputedStyle(document.querySelector('#btn-theme-toggle .theme-icon-moon')).visibility,
                        logo: document.getElementById('sidebar-logo-img')?.getAttribute('src') || '',
                    })"""
                )
                assert reloaded_dark["theme"] == "dark" and reloaded_dark["bodyBg"] == "rgb(10, 10, 11)"
                assert reloaded_dark["moonVis"] == "visible" and reloaded_dark["sunVis"] == "hidden"
                assert reloaded_dark["logo"].endswith("/assets/tinkmind_logo_dark.svg")

                page.click("#btn-theme-toggle")
                page.wait_for_function(
                    "() => document.documentElement.getAttribute('data-theme') === 'light' && getComputedStyle(document.body).backgroundColor === 'rgb(255, 255, 255)'",
                    timeout=5000,
                )
                page.wait_for_timeout(240)
                light_icons = page.evaluate(
                    """() => ({
                        sunVis: getComputedStyle(document.querySelector('#btn-theme-toggle .theme-icon-sun')).visibility,
                        moonVis: getComputedStyle(document.querySelector('#btn-theme-toggle .theme-icon-moon')).visibility,
                    })"""
                )
                assert light_icons["sunVis"] == "visible" and light_icons["moonVis"] == "hidden", f"light icons: {light_icons}"

                # 1. Empty welcome screen: #turn-nav must be hidden
                assert not page.locator("#turn-nav").is_visible(), "#turn-nav must be hidden on welcome screen"

                def send_prompt(text: str, wait_count: Optional[int] = None) -> None:
                    before = page.locator("#chat-messages .msg-row.assistant").count()
                    page.fill("#chat-input", text)
                    page.click("#btn-send")
                    if wait_count is not None:
                        page.wait_for_function(
                            f"() => document.querySelectorAll('#chat-messages .msg-row.assistant').length >= {wait_count}",
                            timeout=10000,
                        )
                    else:
                        page.wait_for_function(
                            f"""() => {{
                                const rows = document.querySelectorAll('#chat-messages .msg-row.assistant');
                                if (rows.length <= {before}) return false;
                                const last = rows[rows.length - 1];
                                return last.querySelector('.msg-footer-actions') !== null;
                            }}""",
                            timeout=10000,
                        )

                # 2. Streaming state: action buttons MUST be hidden while pending === true
                hold_ev = mock_state.set_hold()
                page.fill("#chat-input", "HOLD_STREAM 验证流式隐藏按钮 <tag>")
                page.click("#btn-send")
                page.wait_for_selector("#chat-messages .msg-row.assistant", timeout=10000)
                assert page.locator("#chat-messages .msg-row.assistant:first-of-type .msg-footer-actions").count() == 0, (
                    "Action icons must be hidden while streaming"
                )
                mock_state.release_hold()
                page.wait_for_selector("#chat-messages .msg-row.assistant .msg-footer-actions", timeout=10000)

                # 3. Assistant Copy & Regenerate + User Copy icons
                asst_row = page.locator("#chat-messages .msg-row.assistant").first
                asst_row.hover()
                page.wait_for_timeout(180)
                copy_btn = asst_row.locator("[data-copy-msg-idx]")
                regen_btn = asst_row.locator("[data-regen-msg-idx]")
                assert copy_btn.is_visible() and copy_btn.locator("svg").count() == 1
                assert regen_btn.is_visible() and regen_btn.locator("svg").count() == 1
                assert copy_btn.evaluate("el => getComputedStyle(el).borderStyle") == "none"

                copy_btn.click()
                assert "is-copied" in (copy_btn.get_attribute("class") or "")
                copied_asst = page.evaluate("() => navigator.clipboard.readText()")
                assert "回复 #1" in copied_asst

                # Click Regenerate -> replaces assistant reply cleanly
                before_calls = len(mock_state.responses_calls)
                regen_btn.click()
                page.wait_for_function(
                    "() => (document.querySelector('#chat-messages .msg-row.assistant .msg-content-slot')?.textContent || '').includes('回复 #2')",
                    timeout=10000,
                )
                assert len(mock_state.responses_calls) == before_calls + 1

                # Hover User message -> bottom-right Copy icon inside .msg-user-stack copies verbatim
                user_row = page.locator("#chat-messages .msg-row.user").first
                user_row.hover()
                page.wait_for_timeout(180)
                user_copy_btn = user_row.locator(".msg-user-actions [data-copy-msg-idx]")
                assert user_copy_btn.is_visible() and user_copy_btn.locator("svg").count() == 1
                user_copy_btn.click()
                assert "is-copied" in (user_copy_btn.get_attribute("class") or "")
                copied_user = page.evaluate("() => navigator.clipboard.readText()")
                assert copied_user == "HOLD_STREAM 验证流式隐藏按钮 <tag>"

                # 4. Build multi-turn + compacted session (>=12 turns + compacted group + preview HTML block)
                for i in range(2, 7):
                    send_prompt(f"早期对话问题 {i}")
                # Trigger /compact
                page.fill("#chat-input", "/compact")
                page.click("#btn-send")
                page.wait_for_function(
                    "() => (document.querySelector('#chat-messages')?.textContent || '').includes('上下文摘要')",
                    timeout=10000,
                )
                # Add 11 more turns -> 1 compacted group + 1 older uncompacted group + 8 recent dots
                for i in range(7, 17):
                    send_prompt(f"后续对话问题 {i} 长文本验证换行与滚动高度")
                send_prompt("PREVIEW_HTML 生成预览")

                # 5. Verify layout, symmetry, scrollbar, user bubble, and #turn-nav across Themes & Viewports
                viewports = [
                    ("desktop_1440", 1440, 900, True),
                    ("desktop_1280", 1280, 800, True),
                    ("mobile_390", 390, 844, False),
                ]
                for theme_name, expected_bg in (("dark", "rgb(10, 10, 11)"), ("light", "rgb(255, 255, 255)")):
                    page.set_viewport_size({"width": 1440, "height": 900})
                    page.wait_for_timeout(120)
                    # Toggle theme directly via single-click icon button when needed
                    cur_theme = page.evaluate("() => document.documentElement.getAttribute('data-theme')")
                    if cur_theme != theme_name:
                        page.click("#btn-theme-toggle")
                    page.wait_for_function(
                        f"() => document.documentElement.getAttribute('data-theme') === '{theme_name}' && getComputedStyle(document.body).backgroundColor === '{expected_bg}'",
                        timeout=5000,
                    )

                    for vp_name, w, h, expect_nav in viewports:
                        page.set_viewport_size({"width": w, "height": h})
                        page.wait_for_timeout(120)

                        metrics = page.evaluate(
                            """() => {
                                const bodyBg = getComputedStyle(document.body).backgroundColor;
                                const chatMessages = document.getElementById('chat-messages');
                                const composerCard = document.getElementById('composer-card');
                                const chatScroll = document.getElementById('chat-scroll');
                                const turnNav = document.getElementById('turn-nav');
                                const scrollBtn = document.getElementById('btn-scroll-bottom');
                                const chatRect = chatMessages.getBoundingClientRect();
                                const compRect = composerCard.getBoundingClientRect();

                                const asstContent = document.querySelector('#chat-messages .msg-row.assistant .msg-content-slot');
                                const asstContentRect = asstContent.getBoundingClientRect();
                                const leftInset = asstContentRect.left - chatRect.left;
                                const rightInset = chatRect.right - asstContentRect.right;

                                const userBubble = document.querySelector('#chat-messages .msg-row.user .msg-user-bubble');
                                const ubStyle = getComputedStyle(userBubble);
                                const ubRect = userBubble.getBoundingClientRect();

                                // Scroll slightly upward to test #btn-scroll-bottom visibility & non-overlap
                                chatScroll.scrollTop = Math.max(0, chatScroll.scrollHeight - chatScroll.clientHeight - 180);
                                chatScroll.dispatchEvent(new Event('scroll'));

                                const sbWidth = chatScroll.offsetWidth - chatScroll.clientWidth;
                                const navStyle = getComputedStyle(turnNav);
                                const navVisible = !turnNav.classList.contains('hidden') && navStyle.display !== 'none';
                                const navRect = turnNav.getBoundingClientRect();
                                const sbBtnRect = scrollBtn.getBoundingClientRect();

                                const groupTicks = turnNav.querySelectorAll('.turn-nav-tick.is-group').length;
                                const compactedTicks = turnNav.querySelectorAll('.turn-nav-tick.is-compacted').length;
                                const singleTicks = turnNav.querySelectorAll('.turn-nav-tick.is-single').length;

                                return {
                                    bodyBg,
                                    chatWidth: chatRect.width,
                                    composerWidth: compRect.width,
                                    leftInset,
                                    rightInset,
                                    sbWidth,
                                    scrollOverflow: chatScroll.scrollHeight > chatScroll.clientHeight,
                                    ubBg: ubStyle.backgroundColor,
                                    ubBorderStyle: ubStyle.borderStyle,
                                    ubBorderWidth: ubStyle.borderWidth,
                                    navVisible,
                                    navRect: { left: navRect.left, right: navRect.right, top: navRect.top, bottom: navRect.bottom },
                                    sbBtnRect: { left: sbBtnRect.left, right: sbBtnRect.right, top: sbBtnRect.top, bottom: sbBtnRect.bottom },
                                    ubRect: { left: ubRect.left, right: ubRect.right, top: ubRect.top, bottom: ubRect.bottom },
                                    groupTicks,
                                    compactedTicks,
                                    singleTicks,
                                };
                            }"""
                        )

                        assert metrics["bodyBg"] == expected_bg, f"{theme_name}/{vp_name} bodyBg={metrics['bodyBg']}"
                        assert metrics["chatWidth"] <= metrics["composerWidth"] + 0.5, (
                            f"{theme_name}/{vp_name} chatWidth {metrics['chatWidth']} > composerWidth {metrics['composerWidth']}"
                        )
                        assert abs(metrics["leftInset"] - metrics["rightInset"]) <= 1.5, (
                            f"{theme_name}/{vp_name} asymmetric AI inset: left={metrics['leftInset']} right={metrics['rightInset']}"
                        )
                        assert metrics["scrollOverflow"], f"{theme_name}/{vp_name} expected scrollable chat thread"
                        assert 0 <= metrics["sbWidth"] <= 8, (
                            f"{theme_name}/{vp_name} expected thin scrollbar <= 8px, got {metrics['sbWidth']}"
                        )

                        expected_ub_bg = "rgba(37, 99, 235, 0.14)" if theme_name == "dark" else "rgba(37, 99, 235, 0.08)"
                        assert metrics["ubBg"] == expected_ub_bg, f"{theme_name}/{vp_name} user bubble bg={metrics['ubBg']}"
                        assert metrics["ubBorderStyle"] != "none" and metrics["ubBorderWidth"] == "1px", (
                            f"{theme_name}/{vp_name} user bubble border={metrics['ubBorderWidth']} {metrics['ubBorderStyle']}"
                        )

                        if expect_nav:
                            assert metrics["navVisible"], f"{theme_name}/{vp_name} #turn-nav should be visible"
                            assert metrics["compactedTicks"] >= 1
                            assert metrics["groupTicks"] >= 2
                            assert metrics["singleTicks"] == 8
                            assert not _rects_overlap(metrics["navRect"], metrics["sbBtnRect"]), (
                                f"{theme_name}/{vp_name} #turn-nav overlaps #btn-scroll-bottom"
                            )
                            assert not _rects_overlap(metrics["navRect"], metrics["ubRect"]), (
                                f"{theme_name}/{vp_name} #turn-nav overlaps .msg-user-bubble"
                            )
                        else:
                            assert not metrics["navVisible"], f"{theme_name}/{vp_name} #turn-nav must be hidden on mobile <=768px"

                # 6. Turn Navigator hover/click/highlight/Escape/outside-click & #preview-drawer hiding at 1440x900
                page.set_viewport_size({"width": 1440, "height": 900})
                page.wait_for_timeout(120)

                # Hover compacted capsule
                compacted_tick = page.locator("#turn-nav .turn-nav-tick.is-compacted").first
                compacted_tick.hover()
                pop = page.locator("#turn-nav-popover")
                pop.wait_for(state="visible", timeout=5000)
                pop_text = pop.inner_text()
                assert "已压缩" in pop_text and "turns" in pop_text, f"Compacted popover unexpected: {pop_text}"
                assert pop.locator(".turn-nav-pop-item .turn-nav-pop-time").count() >= 1

                # Hover uncompacted older group capsule
                older_group_tick = page.locator("#turn-nav .turn-nav-tick.is-group:not(.is-compacted)").first
                older_group_tick.hover()
                pop.wait_for(state="visible", timeout=5000)
                older_text = pop.inner_text()
                assert "turns" in older_text and ":" in older_text, f"Group popover missing HH:MM / count: {older_text}"

                # Hover recent single dot -> shows prompt preview
                single_dot = page.locator("#turn-nav .turn-nav-tick.is-single").first
                single_dot.hover()
                pop.wait_for(state="visible", timeout=5000)
                assert pop.locator(".turn-nav-pop-item").count() == 8

                # Escape closes popover
                page.keyboard.press("Escape")
                assert not pop.is_visible(), "Escape must close #turn-nav-popover"

                # Outside click closes popover
                older_group_tick.hover()
                pop.wait_for(state="visible", timeout=5000)
                page.click("#chat-input")
                assert not pop.is_visible(), "Outside click must close #turn-nav-popover"

                # Click item in popover -> scrolls & highlights target row
                older_group_tick.hover()
                pop.wait_for(state="visible", timeout=5000)
                first_pop_item = pop.locator(".turn-nav-pop-item").first
                target_row_idx = int(first_pop_item.get_attribute("data-jump-row") or "0")
                first_pop_item.click()
                assert not pop.is_visible(), "Clicking item must close #turn-nav-popover"
                has_highlight = page.evaluate(
                    f"() => document.getElementById('chat-messages').children[{target_row_idx}].classList.contains('turn-nav-highlight')"
                )
                assert has_highlight, "Target row must receive .turn-nav-highlight"

                # 7. Follow-up #4: Borderless inline single-timer thinking summary (.trace-master)
                trace_info = page.evaluate(
                    """() => {
                        const tm = document.querySelector('#chat-messages .trace-master');
                        const summary = tm.querySelector('.trace-master-summary');
                        const tmStyle = getComputedStyle(tm);
                        const sumStyle = getComputedStyle(summary);
                        const body = tm.querySelector('.trace-master-body');
                        const bodyWidth = tm.closest('.msg-assistant-body').getBoundingClientRect().width;
                        const sumRect = summary.getBoundingClientRect();
                        return {
                            bg: tmStyle.backgroundColor,
                            borderTopWidth: tmStyle.borderTopWidth,
                            borderRightWidth: tmStyle.borderRightWidth,
                            borderBottomWidth: tmStyle.borderBottomWidth,
                            borderLeftWidth: tmStyle.borderLeftWidth,
                            sumDisplay: sumStyle.display,
                            sumWidth: sumRect.width,
                            parentBodyWidth: bodyWidth,
                            hasIcon: summary.querySelector('.trace-think-icon svg') !== null,
                            hasChevron: summary.querySelector('.trace-chevron svg') !== null,
                            titleText: (summary.querySelector('.trace-title-text')?.textContent || '').trim(),
                            metaInSummary: summary.querySelectorAll('.trace-meta').length,
                            bodyBorderTop: getComputedStyle(body).borderTopWidth,
                        };
                    }"""
                )
                assert trace_info["bg"] == "rgba(0, 0, 0, 0)", f"trace-master bg must be transparent: {trace_info}"
                for side in ("borderTopWidth", "borderRightWidth", "borderBottomWidth", "borderLeftWidth"):
                    assert trace_info[side] == "0px", f"trace-master {side} must be 0px: {trace_info}"
                assert trace_info["sumDisplay"] == "inline-flex", f"summary must be inline-flex: {trace_info}"
                assert trace_info["sumWidth"] < trace_info["parentBodyWidth"], "summary must fit content, not full width"
                assert not trace_info["hasIcon"], "trace-master summary must NOT render blue think icon"
                assert trace_info["hasChevron"]
                assert "已思考（用时" in trace_info["titleText"], f"unexpected single timer title: {trace_info['titleText']}"
                assert trace_info["metaInSummary"] == 0, "summary must have zero duplicate .trace-meta"

                # Expand .trace-master -> lightweight .trace-master-body with zero top border
                page.locator("#chat-messages .trace-master-summary").first.click()
                assert page.locator("#chat-messages .trace-master").first.get_attribute("open") is not None
                body_border = page.evaluate(
                    "() => getComputedStyle(document.querySelector('#chat-messages .trace-master-body')).borderTopWidth"
                )
                assert body_border == "0px", f"trace-master-body must have 0px top border, got {body_border}"

                # 8. Follow-up #3: Resizable #preview-drawer + #turn-nav coexistence
                page.locator("[data-preview-idx]").last.click()
                page.wait_for_selector("#preview-drawer:not(.hidden)", timeout=5000)

                # Header & iframe sandbox attributes
                assert page.locator("#preview-drawer .preview-title").inner_text().strip() == "预览"
                assert "Sandbox Preview" not in page.locator("#preview-drawer").inner_text()
                assert page.locator("#preview-lang-label").inner_text().strip().upper() == "HTML"
                sandbox_attr = page.locator("#preview-iframe").get_attribute("sandbox") or ""
                assert "allow-scripts" in sandbox_attr and "allow-same-origin" not in sandbox_attr

                # Coexistence: #turn-nav remains visible inside #main to the left of #preview-drawer & chat <= composer
                coex = page.evaluate(
                    """() => {
                        const mainBox = document.getElementById('main').getBoundingClientRect();
                        const navBox = document.getElementById('turn-nav').getBoundingClientRect();
                        const pvBox = document.getElementById('preview-drawer').getBoundingClientRect();
                        const chatBox = document.getElementById('chat-messages').getBoundingClientRect();
                        const compBox = document.getElementById('composer-card').getBoundingClientRect();
                        return { mainBox, navBox, pvBox, chatW: chatBox.width, compW: compBox.width };
                    }"""
                )
                assert page.locator("#turn-nav").is_visible(), "#turn-nav must stay visible alongside #preview-drawer on 1440x900"
                assert coex["navBox"]["x"] + coex["navBox"]["width"] <= coex["pvBox"]["x"] + 1.0
                assert coex["chatW"] <= coex["compW"] + 0.5

                # Hover #turn-nav tick while preview drawer is open -> popover stays strictly inside #main
                page.locator("#turn-nav .turn-nav-tick.is-single").first.hover()
                pop.wait_for(state="visible", timeout=5000)
                pop_coex = page.evaluate(
                    """() => ({
                        mainBox: document.getElementById('main').getBoundingClientRect(),
                        popBox: document.getElementById('turn-nav-popover').getBoundingClientRect(),
                        pvBox: document.getElementById('preview-drawer').getBoundingClientRect(),
                    })"""
                )
                assert pop_coex["popBox"]["x"] >= pop_coex["mainBox"]["x"] - 1.0
                assert pop_coex["popBox"]["x"] + pop_coex["popBox"]["width"] <= pop_coex["pvBox"]["x"] + 1.0
                page.keyboard.press("Escape")

                # Fast drag on #preview-resizer sweeping across #preview-iframe (must NOT be swallowed by iframe)
                resizer_box = page.locator("#preview-resizer").bounding_box()
                iframe_box = page.locator("#preview-iframe").bounding_box()
                assert resizer_box and iframe_box
                start_x = resizer_box["x"] + resizer_box["width"] / 2
                start_y = resizer_box["y"] + resizer_box["height"] / 2
                page.mouse.move(start_x, start_y)
                page.mouse.down()
                # Fast sweep into iframe area, then drag left to 540px width (1440 - 900 = 540)
                page.mouse.move(iframe_box["x"] + iframe_box["width"] * 0.6, iframe_box["y"] + 180, steps=2)
                page.mouse.move(900, 220, steps=3)
                page.mouse.up()
                page.wait_for_timeout(80)
                dragged_w = page.locator("#preview-drawer").bounding_box()["width"]
                assert abs(dragged_w - 540) <= 12, f"expected dragged width ~540px, got {dragged_w}"

                # Clamping checks: drag far left -> clamped to <= maxPreviewWidth; drag far right -> clamped >= 320
                resizer_box2 = page.locator("#preview-resizer").bounding_box()
                page.mouse.move(resizer_box2["x"] + resizer_box2["width"] / 2, resizer_box2["y"] + 120)
                page.mouse.down()
                page.mouse.move(20, 120, steps=3)
                page.mouse.up()
                max_clamped_w = page.locator("#preview-drawer").bounding_box()["width"]
                assert 700 <= max_clamped_w <= 840, f"expected max clamped width ~824px, got {max_clamped_w}"

                resizer_box3 = page.locator("#preview-resizer").bounding_box()
                page.mouse.move(resizer_box3["x"] + resizer_box3["width"] / 2, resizer_box3["y"] + 120)
                page.mouse.down()
                page.mouse.move(1430, 120, steps=3)
                page.mouse.up()
                min_clamped_w = page.locator("#preview-drawer").bounding_box()["width"]
                assert abs(min_clamped_w - 320) <= 4, f"expected min clamped width 320px, got {min_clamped_w}"

                # Set custom width 520px, reload page, and verify persistence in localStorage
                resizer_box4 = page.locator("#preview-resizer").bounding_box()
                page.mouse.move(resizer_box4["x"] + resizer_box4["width"] / 2, resizer_box4["y"] + 120)
                page.mouse.down()
                page.mouse.move(920, 120, steps=3)
                page.mouse.up()
                assert abs(page.locator("#preview-drawer").bounding_box()["width"] - 520) <= 10

                page.reload(wait_until="networkidle")
                page.locator("#history-list .history-item").first.click()
                page.wait_for_selector("[data-preview-idx]", timeout=5000)
                page.locator("[data-preview-idx]").last.click()
                page.wait_for_selector("#preview-drawer:not(.hidden)", timeout=5000)
                reloaded_w = page.locator("#preview-drawer").bounding_box()["width"]
                assert abs(reloaded_w - 520) <= 10, f"persisted width expected ~520px after reload, got {reloaded_w}"

                # Double-click #preview-resizer resets to 430px
                page.locator("#preview-resizer").dblclick()
                page.wait_for_timeout(80)
                reset_w = page.locator("#preview-drawer").bounding_box()["width"]
                assert abs(reset_w - 430) <= 4, f"dblclick reset expected 430px, got {reset_w}"

                # Expand / restore toggle (#btn-preview-expand)
                expand_btn = page.locator("#btn-preview-expand")
                assert expand_btn.get_attribute("aria-pressed") == "false"
                expand_btn.click()
                assert expand_btn.get_attribute("aria-pressed") == "true"
                assert page.locator("#preview-drawer").bounding_box()["width"] > 700
                expand_btn.click()
                assert expand_btn.get_attribute("aria-pressed") == "false"
                assert abs(page.locator("#preview-drawer").bounding_box()["width"] - 430) <= 4

                # Copy source (#btn-preview-copy)
                pv_copy_btn = page.locator("#btn-preview-copy")
                pv_copy_btn.click()
                assert "is-copied" in (pv_copy_btn.get_attribute("class") or "")
                assert '<div id="pv-box">Preview OK</div>' in page.evaluate("() => navigator.clipboard.readText()")

                # Download (#btn-preview-download)
                with page.expect_download() as dl_info:
                    page.click("#btn-preview-download")
                assert dl_info.value.suggested_filename == "tinkmind-preview.html"

                # Refresh & Close
                page.click("#btn-preview-refresh")
                page.wait_for_timeout(80)
                assert page.locator("#preview-drawer").is_visible()
                page.click("#btn-preview-close")
                page.wait_for_timeout(120)
                assert not page.locator("#preview-drawer").is_visible()
                assert page.locator("#turn-nav").is_visible()

                # 9. Sidebar history list: hidden scrollbar + bottom fade mask + bottom item scrollable
                page.evaluate(
                    """() => {
                        const now = Date.now();
                        const fakeSessions = Array.from({ length: 28 }, (_, i) => ({
                            id: 'tm_hist_' + i,
                            title: '历史对话示例条目 #' + (i + 1),
                            createdAt: now - i * 60000,
                            updatedAt: now - i * 60000,
                            messages: [{ role: 'user', content: 'hi ' + i }],
                        }));
                        localStorage.setItem('tinkmind_sessions_v1', JSON.stringify(fakeSessions));
                    }"""
                )
                page.reload(wait_until="networkidle")
                sidebar_metrics = page.evaluate(
                    """() => {
                        const list = document.getElementById('history-list');
                        const style = getComputedStyle(list);
                        const maskImg = style.maskImage || style.webkitMaskImage || '';
                        const beforeTop = list.scrollTop;
                        list.scrollTop = list.scrollHeight;
                        const afterTop = list.scrollTop;
                        const lastItem = list.querySelector('.history-item:last-child');
                        const listRect = list.getBoundingClientRect();
                        const lastRect = lastItem ? lastItem.getBoundingClientRect() : null;
                        return {
                            overflows: list.scrollHeight > list.clientHeight,
                            sbWidth: list.offsetWidth - list.clientWidth,
                            scrollbarWidthStyle: style.scrollbarWidth,
                            maskImg,
                            beforeTop,
                            afterTop,
                            lastBottomGap: lastRect ? (listRect.bottom - lastRect.bottom) : -1,
                        };
                    }"""
                )
                assert sidebar_metrics["overflows"], f"expected overflowing history list: {sidebar_metrics}"
                assert sidebar_metrics["sbWidth"] == 0, f"history list scrollbar must be hidden (0px): {sidebar_metrics}"
                assert sidebar_metrics["scrollbarWidthStyle"] == "none", f"expected scrollbar-width: none: {sidebar_metrics}"
                assert "linear-gradient" in sidebar_metrics["maskImg"], f"expected bottom fade mask-image: {sidebar_metrics}"
                assert sidebar_metrics["afterTop"] > sidebar_metrics["beforeTop"], "history list must remain scrollable"
                assert sidebar_metrics["lastBottomGap"] >= 40, (
                    f"last history item should clear the bottom fade zone when scrolled to bottom: {sidebar_metrics}"
                )
                # Last history item must remain clickable after scrolling to bottom
                page.locator("#history-list .history-item").last.click()
                page.wait_for_function(
                    "() => (document.getElementById('chat-title-bar')?.textContent || '').includes('#28')",
                    timeout=5000,
                )

                # 9b. Responsive fade clamp on short viewport & mobile drawer direct theme toggle
                page.set_viewport_size({"width": 640, "height": 260})
                page.wait_for_timeout(120)
                page.click("#btn-sidebar-expand")
                page.wait_for_timeout(260)
                short_mask = page.evaluate(
                    "() => getComputedStyle(document.getElementById('history-list')).maskImage || ''"
                )
                assert "min(" in short_mask, f"expected responsive min() fade clamp on short viewport, got {short_mask!r}"

                page.set_viewport_size({"width": 390, "height": 844})
                page.wait_for_timeout(120)
                mob_before = page.evaluate("() => document.documentElement.getAttribute('data-theme')")
                page.click("#btn-theme-toggle")
                page.wait_for_timeout(260)
                mob_after = page.evaluate(
                    """() => ({
                        theme: document.documentElement.getAttribute('data-theme'),
                        drawerOpen: !document.getElementById('app').classList.contains('sidebar-collapsed'),
                    })"""
                )
                assert mob_after["theme"] != mob_before, f"mobile drawer theme toggle failed: {mob_before} -> {mob_after}"
                assert mob_after["drawerOpen"], "toggling theme inside mobile drawer should keep drawer open"
                # Restore light mode for cleanliness
                if mob_after["theme"] != "light":
                    page.click("#btn-theme-toggle")
                    page.wait_for_timeout(200)

                # 9c. Real Chromium isolated browser JS sandbox (code_sandbox): functionality, isolation, timeout kill, and chat E2E
                page.set_viewport_size({"width": 1280, "height": 840})
                page.wait_for_timeout(120)
                sb_checks = page.evaluate(
                    """async () => {
                      const h = window.__tinkmindTestHooks;
                      localStorage.setItem("tm_sandbox_canary", "SUPER_SECRET_CANARY");
                      document.cookie = "tm_sb_canary=COOKIE_SECRET; path=/";
                      const c1 = await h.execLocalCodeSandbox({ code: '"666666666".length' });
                      const c2 = await h.execLocalCodeSandbox({ code: '[..."strawberry"].filter(c => c === "r").length' });
                      const c3 = await h.execLocalCodeSandbox({ code: 'const big = 2n ** 64n; console.log("ok", 42); return { big, calc: (128 * 64) + Math.sqrt(256) };' });
                      const iso = await h.execLocalCodeSandbox({
                        code: `
                          const g = Function("return this")();
                          return {
                            fetchT: typeof fetch,
                            gFetchT: typeof g.fetch,
                            xhrT: typeof XMLHttpRequest,
                            wsT: typeof WebSocket,
                            docT: typeof document,
                            winT: typeof window,
                            lsT: typeof localStorage,
                            postT: typeof g.postMessage,
                            importT: typeof g.importScripts
                          };
                        `
                      });
                      const killed = await h.execLocalCodeSandbox({ code: 'while (true) {}' }, { timeoutMs: 300 });
                      const afterKill = await h.execLocalCodeSandbox({ code: '2 + 3' });
                      return { c1, c2, c3, iso, killed, afterKill };
                    }"""
                )
                assert sb_checks["c1"].get("result") == 9, f"count 6s failed: {sb_checks['c1']}"
                assert sb_checks["c2"].get("result") == 3, f"strawberry r count failed: {sb_checks['c2']}"
                assert sb_checks["c3"].get("stdout") == "ok 42", f"stdout failed: {sb_checks['c3']}"
                assert sb_checks["c3"].get("result") == {"big": "18446744073709551616", "calc": 8208}, f"bigint/math failed: {sb_checks['c3']}"
                assert all(v == "undefined" for v in (sb_checks["iso"].get("result") or {}).values()), f"sandbox isolation leak: {sb_checks['iso']}"
                assert "超时" in str(sb_checks["killed"].get("error") or ""), f"infinite loop not killed: {sb_checks['killed']}"
                assert sb_checks["afterKill"].get("result") == 5, f"UI/sandbox unresponsive after kill: {sb_checks['afterKill']}"

                # End-to-end chat turn invoking code_sandbox through Open Responses SSE loop
                page.click("#btn-new-chat")
                page.wait_for_timeout(120)
                page.fill("#chat-input", "SANDBOX_COUNT_SIXES 666666666")
                page.click("#btn-send")
                page.wait_for_function(
                    """() => {
                      const rows = document.querySelectorAll('#chat-messages .msg-row.assistant');
                      if (!rows.length) return false;
                      const last = rows[rows.length - 1];
                      const visibleTxt = last.innerText || '';
                      const fullTxt = last.textContent || '';
                      return visibleTxt.includes('一共 9 个 6') && fullTxt.includes('代码沙箱');
                    }""",
                    timeout=10000,
                )

                # 10. Admin console: default light theme on fresh context + Built-in Tools tab + error/auth edge cases
                console_ctx = browser.new_context(viewport={"width": 1280, "height": 840})
                console_page = console_ctx.new_page()
                console_authed = False
                ignore_tools_fault = False
                console_page.on(
                    "console",
                    lambda msg: console_errors.append("console: " + msg.text)
                    if msg.type == "error"
                    and (console_authed or "status of 401" not in msg.text)
                    and not (ignore_tools_fault and ("status of 500" in msg.text or "status of 401" in msg.text))
                    else None,
                )
                console_page.on("pageerror", lambda err: page_errors.append("console: " + str(err)))
                console_page.on(
                    "response",
                    lambda res: bad_responses.append(f"console {res.status} {res.url}")
                    if res.status >= 400
                    and (console_authed or not res.url.endswith("/api/session"))
                    and not (ignore_tools_fault and res.url.endswith("/api/tools"))
                    else None,
                )
                console_page.goto(f"{base_url}{console_path}", wait_until="networkidle")
                assert console_page.evaluate("() => document.documentElement.getAttribute('data-theme')") == "light"
                console_page.fill("#auth-token-input", admin_token)
                console_page.click("#btn-auth-submit")
                console_page.wait_for_selector("#dashboard-view:not(.hidden)", timeout=5000)
                console_authed = True

                console_page.click("#tab-tools")
                console_page.wait_for_selector("#panel-tools:not(.hidden)", timeout=5000)
                console_page.wait_for_selector("#tools-list .tool-row", timeout=5000)
                tools_text = console_page.locator("#panel-tools").inner_text()
                for expected_tool in ("web_search", "get_current_time", "code_sandbox", "联网搜索", "当前时间", "代码沙箱", "上限"):
                    assert expected_tool in tools_text, f"console tools panel missing {expected_tool!r}: {tools_text}"
                for forbidden_tool in ("python_eval", "calculator", "未启用"):
                    assert forbidden_tool not in tools_text, f"console tools panel must not contain legacy {forbidden_tool!r}: {tools_text}"

                # 10b. Transient 500 on /api/tools shows explicit error state and recovers on tab re-click
                ignore_tools_fault = True
                console_page.route(
                    "**/api/tools",
                    lambda route: route.fulfill(status=500, content_type="application/json", body='{"error":"boom"}'),
                )
                console_page.click("#tab-nodes")
                console_page.click("#tab-tools")
                console_page.wait_for_function(
                    "() => (document.getElementById('tools-list')?.textContent || '').includes('加载失败')",
                    timeout=5000,
                )
                assert "加载失败" in console_page.locator("#tools-count").inner_text()
                console_page.unroute("**/api/tools")
                console_page.click("#tab-tools")
                console_page.wait_for_selector("#tools-list .tool-row", timeout=5000)
                assert console_page.locator("#tools-list .tool-row").count() == 3

                # 10c. Session expiry (401) on /api/tools redirects back to auth gate with clear message
                console_page.route(
                    "**/api/tools",
                    lambda route: route.fulfill(status=401, content_type="application/json", body='{"error":"unauthorized"}'),
                )
                console_page.click("#tab-tools")
                console_page.wait_for_selector("#gate-view:not(.hidden)", timeout=5000)
                assert "会话已失效" in console_page.locator("#auth-error").inner_text()
                console_ctx.close()

                assert console_errors == [], f"Unexpected console errors: {console_errors}"
                assert page_errors == [], f"Unexpected page errors: {page_errors}"
                assert bad_responses == [], f"Unexpected >=400 responses: {bad_responses}"

                context.close()
                browser.close()
        finally:
            web_proc.terminate()
            try:
                web_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                web_proc.kill()
                web_proc.wait(timeout=5)
            mock_server.shutdown()
            mock_server.server_close()
