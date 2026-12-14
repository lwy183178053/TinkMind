from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Iterator, List, Optional

import websockets

from myllm.config import AppConfig
from myllm.serve.relay_worker import RelayWorker

_REPO_ROOT = Path(__file__).resolve().parents[1]


class _StubModelManager:
    def __init__(
        self,
        *,
        loaded: bool = True,
        model_name: str = "LoopMind-1.3B",
        max_context_length: int = 131072,
        cuda_available: bool = True,
        chunks: Optional[List[Dict[str, Any]]] = None,
        block_until_cancel: bool = False,
    ) -> None:
        self.loaded = loaded
        self.model_name = model_name
        self.max_context_length = max_context_length
        self.cuda_available = cuda_available
        self.chunks = chunks or []
        self.block_until_cancel = block_until_cancel
        self._lock = threading.RLock()
        self.last_cancel_event: Optional[threading.Event] = None
        self.last_stream_kwargs: Dict[str, Any] = {}
        self.stream_finished = threading.Event()

    def get_vram_stats(self) -> Dict[str, Any]:
        if not self.cuda_available:
            return {
                "cuda_available": False,
                "device_name": "cpu",
                "allocated_mb": 0.0,
                "free_mb": 0.0,
                "total_mb": 0.0,
            }
        return {
            "cuda_available": True,
            "device_name": "NVIDIA GeForce RTX 5070",
            "allocated_mb": 2560.0,
            "free_mb": 9728.0,
            "total_mb": 12288.0,
        }

    def get_status(self) -> Dict[str, Any]:
        return {
            "loaded": self.loaded,
            "model_name": self.model_name,
            "max_context_length": self.max_context_length,
            "vram": self.get_vram_stats(),
        }

    def resolve_inference_params(self, **kwargs: Any) -> tuple[Dict[str, Any], Optional[str]]:
        effort = kwargs.get("reasoning_effort") or "medium"
        thr = kwargs.get("early_exit_threshold")
        if thr is None:
            thr = {"low": 0.55, "medium": 0.78, "high": 0.92}.get(str(effort).lower(), 0.78)
        return (
            {
                "early_exit_threshold": float(thr),
                "max_new_tokens": kwargs.get("max_new_tokens") or 64,
                "temperature": kwargs.get("temperature") if kwargs.get("temperature") is not None else 0.65,
                "top_p": kwargs.get("top_p") if kwargs.get("top_p") is not None else 0.9,
                "repetition_penalty": kwargs.get("repetition_penalty") or 1.1,
                "top_k": kwargs.get("top_k") or 0,
                "no_repeat_ngram_size": kwargs.get("no_repeat_ngram_size"),
                "frequency_penalty": kwargs.get("frequency_penalty") or 0.0,
            },
            str(effort),
        )

    def build_chat_prompt(self, messages: Any, system_prompt: Any = None, enable_thinking: Any = None) -> str:
        return "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"

    def extract_prior_assistant_tokens(self, messages: Any) -> List[int]:
        return []

    def stream_generate(
        self,
        prompt: str,
        cancel_event: Optional[threading.Event] = None,
        **kwargs: Any,
    ) -> Iterator[Dict[str, Any]]:
        self.last_cancel_event = cancel_event
        self.last_stream_kwargs = dict(kwargs)
        with self._lock:
            try:
                if self.block_until_cancel:
                    yield {"type": "delta", "delta": "working...", "exit_step": 1}
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        time.sleep(0.02)
                    return

                for item in self.chunks:
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    yield item
            finally:
                self.stream_finished.set()


def test_relay_worker_register_heartbeat_and_unloaded_models() -> None:
    async def _run() -> None:
        received: List[Dict[str, Any]] = []
        seen_tokens: List[str] = []
        got_heartbeat = asyncio.Event()

        async def _handler(ws: Any) -> None:
            seen_tokens.append(str(ws.request.headers.get("X-Worker-Token", "")))
            async for raw in ws:
                frame = json.loads(raw)
                received.append(frame)
                if frame["type"] == "register":
                    await ws.send(json.dumps({"type": "registered", "node_id": frame["node_id"]}))
                elif frame["type"] == "heartbeat":
                    got_heartbeat.set()

        mm = _StubModelManager(loaded=True, model_name="LoopMind-1.3B", max_context_length=131072)
        worker: Optional[RelayWorker] = None
        async with websockets.serve(_handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            worker = RelayWorker(
                model_manager=mm,  # type: ignore[arg-type]
                config=AppConfig(),
                relay_url=f"ws://127.0.0.1:{port}/ws/worker",
                worker_token="test-secret-token",
                node_name="Home-RTX5070",
                node_id="rtx5070-test",
                heartbeat_interval_s=1.0,
            )
            task = asyncio.create_task(worker.run_forever())
            try:
                await asyncio.wait_for(got_heartbeat.wait(), timeout=5.0)
            finally:
                worker.stop()
                await asyncio.wait_for(task, timeout=5.0)

        assert seen_tokens == ["test-secret-token"]
        reg = next(f for f in received if f["type"] == "register")
        hb = next(f for f in received if f["type"] == "heartbeat")
        for frame in (reg, hb):
            assert frame["node_id"] == "rtx5070-test"
            assert frame["name"] == "Home-RTX5070"
            assert frame["models"] == [
                {"id": "TinkMind-1.3B", "name": "TinkMind-1.3B", "context_length": 131072}
            ]
            assert frame["gpu_name"] == "NVIDIA GeForce RTX 5070"
            assert frame["vram_used_mb"] == 2560.0
            assert frame["vram_total_mb"] == 12288.0
            assert isinstance(frame["gpu_util_pct"], float)
            assert frame["active_jobs"] == 0

        # Unloaded model reports models: []
        mm.loaded = False
        unloaded_payload = worker.build_status_payload("register")
        assert unloaded_payload["models"] == []

    asyncio.run(_run())


def test_relay_worker_chat_stream_and_non_stream() -> None:
    async def _run() -> None:
        chunks = [
            {"type": "delta", "delta": "step1", "exit_step": 1},
            {"type": "delta", "delta": "</think>\nHi ", "exit_step": 2},
            {
                "type": "delta",
                "delta": '<tool_call>\n{"name":"code_sandbox","arguments":{"code":"return 6*7;"}}\n</tool_call>',
                "exit_step": 2,
            },
            {
                "type": "done",
                "prompt_tokens": 25,
                "completion_tokens": 18,
                "raw_text": 'step1</think>\nHi <tool_call>\n{"name":"code_sandbox","arguments":{"code":"return 6*7;"}}\n</tool_call>',
                "finish_reason": "stop",
                "avg_exit_steps": 1.75,
                "exit_distribution": [0.25, 0.75],
                "latency_ms": 120.5,
                "tokens_per_sec": 149.4,
                "early_exit_threshold": 0.78,
            },
        ]
        mm = _StubModelManager(loaded=True, chunks=chunks)

        stream_frames: List[Dict[str, Any]] = []
        non_stream_frames: List[Dict[str, Any]] = []
        both_done = asyncio.Event()

        async def _handler(ws: Any) -> None:
            async for raw in ws:
                frame = json.loads(raw)
                ftype = frame.get("type")
                if ftype == "register":
                    await ws.send(json.dumps({"type": "registered", "node_id": frame["node_id"]}))
                    await ws.send(
                        json.dumps(
                            {
                                "type": "chat_req",
                                "request_id": "req_stream",
                                "model": "TinkMind-1.3B",
                                "messages": [{"role": "user", "content": "calc 6*7"}],
                                "enable_thinking": True,
                                "reasoning_effort": "medium",
                                "stream": True,
                            }
                        )
                    )
                    continue

                req_id = frame.get("request_id")
                if req_id == "req_stream":
                    stream_frames.append(frame)
                    if ftype == "chat_done":
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "chat_req",
                                    "request_id": "req_sync",
                                    "model": "TinkMind-1.3B",
                                    "messages": [{"role": "user", "content": "calc 6*7"}],
                                    "enable_thinking": True,
                                    "reasoning_effort": "medium",
                                    "stream": False,
                                }
                            )
                        )
                elif req_id == "req_sync":
                    non_stream_frames.append(frame)
                    if ftype == "chat_done":
                        both_done.set()

        async with websockets.serve(_handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            worker = RelayWorker(
                model_manager=mm,  # type: ignore[arg-type]
                config=AppConfig(),
                relay_url=f"ws://127.0.0.1:{port}/ws/worker",
                worker_token="tok",
                node_id="n1",
                heartbeat_interval_s=30.0,
            )
            task = asyncio.create_task(worker.run_forever())
            try:
                await asyncio.wait_for(both_done.wait(), timeout=5.0)
            finally:
                worker.stop()
                await asyncio.wait_for(task, timeout=5.0)

        # Streaming assertions
        s_chunks = [f for f in stream_frames if f["type"] == "chat_chunk"]
        s_done = [f for f in stream_frames if f["type"] == "chat_done"]
        assert len(s_done) == 1
        assert any("reasoning_content" in c for c in s_chunks)
        assert any("delta" in c for c in s_chunks)
        tc_chunks = [c for c in s_chunks if "tool_calls" in c]
        assert len(tc_chunks) == 1
        assert tc_chunks[0]["tool_calls"][0]["index"] == 0
        assert tc_chunks[0]["tool_calls"][0]["function"]["name"] == "code_sandbox"
        assert json.loads(tc_chunks[0]["tool_calls"][0]["function"]["arguments"]) == {"code": "return 6*7;"}

        done = s_done[0]
        assert done["finish_reason"] == "tool_calls"
        assert done["reasoning_content"] == "step1"
        assert done["text"] == "Hi"
        assert len(done["tool_calls"]) == 1
        assert done["usage"] == {"prompt_tokens": 25, "completion_tokens": 18, "total_tokens": 43}
        assert done["tinkmind"]["avg_exit_steps"] == 1.75
        assert done["tinkmind"]["early_exit_threshold"] == 0.78
        assert done["tinkmind"]["enable_thinking"] is True

        # Non-streaming assertions: ONLY chat_done, zero intermediate chat_chunk frames
        assert [f["type"] for f in non_stream_frames] == ["chat_done"]
        sync_done = non_stream_frames[0]
        assert sync_done["text"] == "Hi"
        assert sync_done["reasoning_content"] == "step1"
        assert len(sync_done["tool_calls"]) == 1
        assert sync_done["usage"]["total_tokens"] == 43

    asyncio.run(_run())


def test_relay_worker_cancel_aborts_without_deadlock() -> None:
    async def _run() -> None:
        mm = _StubModelManager(loaded=True, block_until_cancel=True)
        got_chunk = asyncio.Event()

        async def _handler(ws: Any) -> None:
            async for raw in ws:
                frame = json.loads(raw)
                ftype = frame.get("type")
                if ftype == "register":
                    await ws.send(json.dumps({"type": "registered", "node_id": frame["node_id"]}))
                    await ws.send(
                        json.dumps(
                            {
                                "type": "chat_req",
                                "request_id": "req_cancel_1",
                                "model": "TinkMind-1.3B",
                                "messages": [{"role": "user", "content": "long gen"}],
                                "stream": True,
                            }
                        )
                    )
                elif ftype == "chat_chunk" and frame.get("request_id") == "req_cancel_1":
                    got_chunk.set()
                    await ws.send(json.dumps({"type": "cancel", "request_id": "req_cancel_1"}))

        async with websockets.serve(_handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            worker = RelayWorker(
                model_manager=mm,  # type: ignore[arg-type]
                config=AppConfig(),
                relay_url=f"ws://127.0.0.1:{port}/ws/worker",
                worker_token="tok",
                node_id="n-cancel",
                heartbeat_interval_s=30.0,
            )
            task = asyncio.create_task(worker.run_forever())
            try:
                await asyncio.wait_for(got_chunk.wait(), timeout=5.0)
                finished = await asyncio.to_thread(mm.stream_finished.wait, 3.0)
                assert finished, "stream_generate did not exit promptly after cancel"
                # Wait briefly for _run_chat_job finally cleanup
                for _ in range(40):
                    if len(worker._active_jobs) == 0:
                        break
                    await asyncio.sleep(0.02)
            finally:
                worker.stop()
                await asyncio.wait_for(task, timeout=5.0)

        assert mm.last_cancel_event is not None and mm.last_cancel_event.is_set()
        acquired = mm._lock.acquire(timeout=1.0)
        assert acquired, "ModelManager._lock remained deadlocked after cancel"
        mm._lock.release()
        assert len(worker._active_jobs) == 0

    asyncio.run(_run())


def test_relay_worker_error_responses() -> None:
    async def _run() -> None:
        mm = _StubModelManager(loaded=False)
        errs: Dict[str, Dict[str, Any]] = {}
        both_errs = asyncio.Event()

        async def _handler(ws: Any) -> None:
            async for raw in ws:
                frame = json.loads(raw)
                ftype = frame.get("type")
                if ftype == "register":
                    await ws.send(json.dumps({"type": "registered", "node_id": frame["node_id"]}))
                    await ws.send(
                        json.dumps(
                            {
                                "type": "chat_req",
                                "request_id": "req_empty",
                                "model": "TinkMind-1.3B",
                                "messages": [],
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "chat_req",
                                "request_id": "req_unloaded",
                                "model": "TinkMind-1.3B",
                                "messages": [{"role": "user", "content": "hi"}],
                            }
                        )
                    )
                elif ftype == "chat_err":
                    errs[str(frame.get("request_id"))] = frame
                    if "req_empty" in errs and "req_unloaded" in errs:
                        both_errs.set()

        async with websockets.serve(_handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            worker = RelayWorker(
                model_manager=mm,  # type: ignore[arg-type]
                config=AppConfig(),
                relay_url=f"ws://127.0.0.1:{port}/ws/worker",
                worker_token="tok",
                node_id="n-err",
                heartbeat_interval_s=30.0,
            )
            task = asyncio.create_task(worker.run_forever())
            try:
                await asyncio.wait_for(both_errs.wait(), timeout=5.0)
            finally:
                worker.stop()
                await asyncio.wait_for(task, timeout=5.0)

        assert errs["req_empty"]["code"] == "invalid_request"
        assert errs["req_empty"]["status"] == 400
        assert errs["req_unloaded"]["code"] == "model_not_loaded"
        assert errs["req_unloaded"]["status"] == 400

    asyncio.run(_run())


def test_relay_worker_reconnects_after_forced_disconnect() -> None:
    async def _run() -> None:
        mm = _StubModelManager(loaded=True)
        conn_count = 0
        reconnected = asyncio.Event()
        registered_node_ids: List[str] = []

        async def _handler(ws: Any) -> None:
            nonlocal conn_count
            conn_count += 1
            idx = conn_count
            async for raw in ws:
                frame = json.loads(raw)
                if frame.get("type") == "register":
                    registered_node_ids.append(frame["node_id"])
                    if idx == 1:
                        await ws.close(code=1011, reason="forced drop")
                        return
                    await ws.send(json.dumps({"type": "registered", "node_id": frame["node_id"]}))
                    reconnected.set()

        async with websockets.serve(_handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            worker = RelayWorker(
                model_manager=mm,  # type: ignore[arg-type]
                config=AppConfig(),
                relay_url=f"ws://127.0.0.1:{port}/ws/worker",
                worker_token="tok",
                node_id="n-reconn",
                heartbeat_interval_s=30.0,
            )
            task = asyncio.create_task(worker.run_forever())
            try:
                await asyncio.wait_for(reconnected.wait(), timeout=6.0)
            finally:
                worker.stop()
                await asyncio.wait_for(task, timeout=5.0)

        assert conn_count >= 2
        assert registered_node_ids[:2] == ["n-reconn", "n-reconn"]

    asyncio.run(_run())


def test_serve_web_cli_help_exposes_relay_flags() -> None:
    proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "serve_web.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--relay", "--worker-token", "--node-name", "--node-id", "--relay-only"):
        assert flag in proc.stdout, f"Missing CLI flag {flag} in serve_web.py --help"


def test_relay_worker_high_volume_over_queue_capacity() -> None:
    async def _run() -> None:
        total_chunks = 128
        chunks: List[Dict[str, Any]] = [
            {"type": "delta", "delta": f"t{i} ", "exit_step": 1}
            for i in range(total_chunks)
        ]
        chunks.append(
            {
                "type": "done",
                "prompt_tokens": 10,
                "completion_tokens": total_chunks,
                "raw_text": "".join(f"t{i} " for i in range(total_chunks)),
                "finish_reason": "stop",
                "avg_exit_steps": 1.0,
                "exit_distribution": [1.0],
                "latency_ms": 20.0,
                "tokens_per_sec": 500.0,
                "early_exit_threshold": 0.78,
            }
        )
        mm = _StubModelManager(loaded=True, chunks=chunks)
        received_deltas: List[str] = []
        done_frames: List[Dict[str, Any]] = []
        done_ev = asyncio.Event()

        async def _handler(ws: Any) -> None:
            async for raw in ws:
                frame = json.loads(raw)
                ftype = frame.get("type")
                if ftype == "register":
                    await ws.send(json.dumps({"type": "registered", "node_id": frame["node_id"]}))
                    await ws.send(
                        json.dumps(
                            {
                                "type": "chat_req",
                                "request_id": "req_bulk_128",
                                "model": "TinkMind-1.3B",
                                "messages": [{"role": "user", "content": "bulk"}],
                                "enable_thinking": False,
                                "stream": True,
                            }
                        )
                    )
                elif ftype == "chat_chunk" and frame.get("request_id") == "req_bulk_128":
                    if "delta" in frame:
                        received_deltas.append(frame["delta"])
                elif ftype == "chat_done" and frame.get("request_id") == "req_bulk_128":
                    done_frames.append(frame)
                    done_ev.set()

        async with websockets.serve(_handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            worker = RelayWorker(
                model_manager=mm,  # type: ignore[arg-type]
                config=AppConfig(),
                relay_url=f"ws://127.0.0.1:{port}/ws/worker",
                worker_token="tok",
                node_id="n-bulk",
                heartbeat_interval_s=30.0,
            )
            task = asyncio.create_task(worker.run_forever())
            try:
                await asyncio.wait_for(done_ev.wait(), timeout=6.0)
                for _ in range(40):
                    if len(worker._active_jobs) == 0:
                        break
                    await asyncio.sleep(0.02)
            finally:
                worker.stop()
                await asyncio.wait_for(task, timeout=5.0)

        assert len(done_frames) == 1
        assert "".join(received_deltas) == "".join(f"t{i} " for i in range(total_chunks))
        assert done_frames[0]["usage"]["completion_tokens"] == total_chunks
        assert len(worker._active_jobs) == 0

    asyncio.run(_run())


def test_relay_worker_multimodel_context_and_dynamic_load_unload() -> None:
    class _DynamicStatusMM(_StubModelManager):
        def __init__(self) -> None:
            super().__init__(loaded=True, model_name="LoopMind-1.3B", max_context_length=64)
            self.custom_models: Optional[List[Dict[str, Any]]] = [
                {"id": "LoopMind-1.3B", "name": "LoopMind-1.3B", "context_length": 64},
                {"id": "TinkMind-Lite", "name": "TinkMind-Lite", "context_length": 0},
                {"id": "TinkMind-Pro", "context_length": -5},
                {"id": "tinkmind-lite", "name": "dup-ignored", "context_length": 999999},
            ]

        def get_status(self) -> Dict[str, Any]:
            st = super().get_status()
            if self.custom_models is not None:
                st["models"] = list(self.custom_models)
            return st

    mm = _DynamicStatusMM()
    worker = RelayWorker(
        model_manager=mm,  # type: ignore[arg-type]
        config=AppConfig(),
        relay_url="ws://127.0.0.1:1/ws/worker",
        worker_token="tok",
        node_id="dyn-node",
        heartbeat_interval_s=1.0,
    )

    # 1. Multi-model list normalizes brand name, preserves tiny positive ctx=64, falls back <=0 to 131072
    multi = worker.build_status_payload("register")
    assert multi["models"] == [
        {"id": "TinkMind-1.3B", "name": "TinkMind-1.3B", "context_length": 64},
        {"id": "TinkMind-Lite", "name": "TinkMind-Lite", "context_length": 131072},
        {"id": "TinkMind-Pro", "name": "TinkMind-Pro", "context_length": 131072},
    ]

    # 2. Single-model fallback preserves tiny positive max_context_length (64) and falls back <=0 to 131072
    mm.custom_models = None
    mm.max_context_length = 64
    single_tiny = worker.build_status_payload("heartbeat")
    assert single_tiny["models"] == [
        {"id": "TinkMind-1.3B", "name": "TinkMind-1.3B", "context_length": 64}
    ]
    mm.max_context_length = 0
    single_zero = worker.build_status_payload("heartbeat")
    assert single_zero["models"] == [
        {"id": "TinkMind-1.3B", "name": "TinkMind-1.3B", "context_length": 131072}
    ]

    # 3. Live WS dynamic load -> unload -> reload transition on heartbeats
    async def _run() -> None:
        frames: List[Dict[str, Any]] = []
        done = asyncio.Event()

        async def _handler(ws: Any) -> None:
            async for raw in ws:
                frame = json.loads(raw)
                frames.append(frame)
                if frame["type"] == "register":
                    await ws.send(json.dumps({"type": "registered", "node_id": frame["node_id"]}))
                    mm.loaded = False
                elif frame["type"] == "heartbeat":
                    if frame["models"] == []:
                        mm.loaded = True
                        mm.model_name = "TinkMind-65K"
                        mm.max_context_length = 65536
                    elif frame["models"] and frame["models"][0]["id"] == "TinkMind-65K":
                        done.set()

        async with websockets.serve(_handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            live_worker = RelayWorker(
                model_manager=mm,  # type: ignore[arg-type]
                config=AppConfig(),
                relay_url=f"ws://127.0.0.1:{port}/ws/worker",
                worker_token="tok",
                node_id="dyn-ws",
                heartbeat_interval_s=1.0,
            )
            mm.loaded = True
            mm.model_name = "LoopMind-1.3B"
            mm.max_context_length = 512
            task = asyncio.create_task(live_worker.run_forever())
            try:
                await asyncio.wait_for(done.wait(), timeout=6.0)
            finally:
                live_worker.stop()
                await asyncio.wait_for(task, timeout=5.0)

        reg = next(f for f in frames if f["type"] == "register")
        hbs = [f for f in frames if f["type"] == "heartbeat"]
        assert reg["models"] == [{"id": "TinkMind-1.3B", "name": "TinkMind-1.3B", "context_length": 512}]
        assert any(h["models"] == [] for h in hbs)
        assert any(
            h["models"] == [{"id": "TinkMind-65K", "name": "TinkMind-65K", "context_length": 65536}]
            for h in hbs
        )

    asyncio.run(_run())


def test_relay_worker_responses_req_stream_nonstream_tools_and_errors() -> None:
    async def _run() -> None:
        chunks = [
            {"type": "delta", "delta": "think step1", "exit_step": 2},
            {"type": "delta", "delta": "</think>\n", "exit_step": 2},
            {
                "type": "delta",
                "delta": '<tool_call>\n{"name":"code_sandbox","arguments":{"code":"return 6*7;"}}\n</tool_call>',
                "exit_step": 1,
            },
            {
                "type": "done",
                "prompt_tokens": 30,
                "completion_tokens": 12,
                "raw_text": 'think step1</think>\n<tool_call>\n{"name":"code_sandbox","arguments":{"code":"return 6*7;"}}\n</tool_call>',
                "finish_reason": "stop",
                "avg_exit_steps": 1.6,
                "exit_distribution": [0.4, 0.6],
                "latency_ms": 88.5,
                "tokens_per_sec": 135.6,
                "early_exit_threshold": 0.92,
            },
        ]
        mm = _StubModelManager(loaded=True, chunks=chunks)

        stream_frames: List[Dict[str, Any]] = []
        non_stream_frames: List[Dict[str, Any]] = []
        err_frames: Dict[str, Dict[str, Any]] = {}
        all_done = asyncio.Event()

        async def _handler(ws: Any) -> None:
            async for raw in ws:
                frame = json.loads(raw)
                ftype = frame.get("type")
                if ftype == "register":
                    await ws.send(json.dumps({"type": "registered", "node_id": frame["node_id"]}))
                    await ws.send(
                        json.dumps(
                            {
                                "type": "responses_req",
                                "request_id": "resp_stream",
                                "model": "TinkMind-1.3B",
                                "input": [{"type": "message", "role": "user", "content": "calc 6*7"}],
                                "tools": [
                                    {
                                        "type": "function",
                                        "name": "code_sandbox",
                                        "description": "sandbox",
                                        "parameters": {"type": "object"},
                                    }
                                ],
                                "reasoning": {"effort": "high"},
                                "enable_thinking": True,
                                "stream": True,
                            }
                        )
                    )
                    continue

                req_id = frame.get("request_id")
                if req_id == "resp_stream":
                    stream_frames.append(frame)
                    if ftype == "responses_done":
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "responses_req",
                                    "request_id": "resp_sync",
                                    "model": "TinkMind-1.3B",
                                    "input": "calc 6*7",
                                    "enable_thinking": True,
                                    "reasoning": {"effort": "high"},
                                    "stream": False,
                                }
                            )
                        )
                elif req_id == "resp_sync":
                    non_stream_frames.append(frame)
                    if ftype == "responses_done":
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "responses_req",
                                    "request_id": "resp_empty",
                                    "model": "TinkMind-1.3B",
                                    "input": "",
                                }
                            )
                        )
                        mm.loaded = False
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "responses_req",
                                    "request_id": "resp_unloaded",
                                    "model": "TinkMind-1.3B",
                                    "input": "hi",
                                }
                            )
                        )
                elif req_id in ("resp_empty", "resp_unloaded") and ftype == "responses_err":
                    err_frames[str(req_id)] = frame
                    if len(err_frames) == 2:
                        all_done.set()

        async with websockets.serve(_handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            worker = RelayWorker(
                model_manager=mm,  # type: ignore[arg-type]
                config=AppConfig(),
                relay_url=f"ws://127.0.0.1:{port}/ws/worker",
                worker_token="tok",
                node_id="n-resp",
                heartbeat_interval_s=30.0,
            )
            task = asyncio.create_task(worker.run_forever())
            try:
                await asyncio.wait_for(all_done.wait(), timeout=5.0)
            finally:
                worker.stop()
                await asyncio.wait_for(task, timeout=5.0)

        # Verify "<tool_response>" stop injection when tools non-empty
        assert mm.last_stream_kwargs.get("stop") is None  # overwritten by resp_sync without tools
        s_events = [f for f in stream_frames if f["type"] == "responses_event"]
        s_done = [f for f in stream_frames if f["type"] == "responses_done"]
        assert len(s_done) == 1
        ev_names = [e["event"] for e in s_events]
        assert "response.created" in ev_names
        assert "response.reasoning_summary_text.delta" in ev_names
        assert "response.function_call_arguments.delta" in ev_names
        assert "response.function_call_arguments.done" in ev_names
        assert ev_names[-1] == "response.completed"

        # Lazy message creation: no phantom empty message item emitted on <think>...<tool_call>
        added_types = [
            e["data"]["item"]["type"]
            for e in s_events
            if e["event"] == "response.output_item.added"
        ]
        assert added_types == ["reasoning", "function_call"]

        done_resp = s_done[0]["response"]
        assert done_resp["status"] == "completed"
        assert done_resp["usage"] == {"input_tokens": 30, "output_tokens": 12, "total_tokens": 42}
        assert done_resp["tinkmind"]["avg_exit_steps"] == 1.6
        assert done_resp["tinkmind"]["early_exit_threshold"] == 0.92
        assert [it["type"] for it in done_resp["output"]] == ["reasoning", "function_call"]
        assert done_resp["output"][1]["name"] == "code_sandbox"

        # Non-streaming assertions: ONLY responses_done, zero responses_event frames
        assert [f["type"] for f in non_stream_frames] == ["responses_done"]
        assert non_stream_frames[0]["response"]["tinkmind"]["avg_exit_steps"] == 1.6
        assert [it["type"] for it in non_stream_frames[0]["response"]["output"]] == ["reasoning", "function_call"]

        # Error frames
        assert err_frames["resp_empty"]["code"] == "invalid_request"
        assert err_frames["resp_empty"]["status"] == 400
        assert err_frames["resp_unloaded"]["code"] == "model_not_loaded"
        assert err_frames["resp_unloaded"]["status"] == 400

    asyncio.run(_run())


def test_relay_worker_responses_req_injects_tool_response_stop() -> None:
    async def _run() -> None:
        mm = _StubModelManager(
            loaded=True,
            chunks=[
                {"type": "delta", "delta": "ok"},
                {"type": "done", "prompt_tokens": 5, "completion_tokens": 2, "raw_text": "ok"},
            ],
        )
        done_ev = asyncio.Event()

        async def _handler(ws: Any) -> None:
            async for raw in ws:
                frame = json.loads(raw)
                if frame.get("type") == "register":
                    await ws.send(json.dumps({"type": "registered", "node_id": frame["node_id"]}))
                    await ws.send(
                        json.dumps(
                            {
                                "type": "responses_req",
                                "request_id": "resp_stop",
                                "model": "TinkMind-1.3B",
                                "input": "hi",
                                "tools": [{"type": "web_search"}],
                                "stop": ["END"],
                                "stream": False,
                            }
                        )
                    )
                elif frame.get("type") == "responses_done":
                    done_ev.set()

        async with websockets.serve(_handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            worker = RelayWorker(
                model_manager=mm,  # type: ignore[arg-type]
                config=AppConfig(),
                relay_url=f"ws://127.0.0.1:{port}/ws/worker",
                worker_token="tok",
                node_id="n-stop",
                heartbeat_interval_s=30.0,
            )
            task = asyncio.create_task(worker.run_forever())
            try:
                await asyncio.wait_for(done_ev.wait(), timeout=5.0)
            finally:
                worker.stop()
                await asyncio.wait_for(task, timeout=5.0)

        assert mm.last_stream_kwargs.get("stop") == ["END", "<tool_response>"]

    asyncio.run(_run())
