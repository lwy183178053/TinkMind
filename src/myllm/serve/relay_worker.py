from __future__ import annotations

import asyncio
import json
import logging
import queue
import re
import socket
import threading
from typing import Any, Dict, List, Optional, Tuple
import uuid

import websockets
from websockets.exceptions import ConnectionClosed

from ..config import AppConfig
from .model_manager import (
    ModelManager,
    _normalize_brand_model_name,
    inject_reasoning_effort_signal,
)
from .openai_api import (
    OpenAIMessage,
    _OpenResponsesStreamState,
    _StreamStructuredSplitter,
    _convert_chat_messages,
    _convert_responses_input,
    _inject_tools_into_messages,
    _normalize_stop,
    _resolve_stop_with_tools,
    parse_structured_output,
)

logger = logging.getLogger(__name__)

_MAX_WS_FRAME_BYTES = 16 * 1024 * 1024
_BACKOFF_INITIAL_S = 1.0
_BACKOFF_MAX_S = 30.0


def _slugify_node_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", name.strip().lower()).strip("-")
    return slug or "node"


def _coerce_context_length(raw: Any, fallback: int = 131072) -> int:
    try:
        val = int(raw)
        if val > 0:
            return val
    except (TypeError, ValueError):
        pass
    return fallback


class RelayWorker:
    """
    Lightweight outbound WebSocket worker that connects a local `ModelManager`
    to the Go TinkMind Relay Hub (`/ws/worker`).
    """

    def __init__(
        self,
        model_manager: ModelManager,
        config: AppConfig,
        relay_url: str,
        worker_token: str,
        node_name: Optional[str] = None,
        node_id: Optional[str] = None,
        heartbeat_interval_s: float = 15.0,
    ) -> None:
        self.mm = model_manager
        self.config = config
        self.relay_url = str(relay_url).strip()
        self.worker_token = str(worker_token).strip()
        resolved_name = (node_name or "").strip() or socket.gethostname() or "tinkmind-worker"
        self.node_name = resolved_name
        self.node_id = (node_id or "").strip() or f"{_slugify_node_name(resolved_name)}-{uuid.uuid4().hex[:6]}"
        self.heartbeat_interval_s = max(1.0, float(heartbeat_interval_s))

        self._active_jobs: Dict[str, Tuple[asyncio.Task[None], threading.Event]] = {}
        self._send_lock: Optional[asyncio.Lock] = None
        self._ws: Any = None

        self._stop_requested = threading.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_async_event: Optional[asyncio.Event] = None
        self._bg_thread: Optional[threading.Thread] = None

    @staticmethod
    def _probe_gpu_util_pct(cuda_available: bool) -> float:
        if not cuda_available:
            return 0.0
        try:
            import torch

            if torch.cuda.is_available() and hasattr(torch.cuda, "utilization"):
                return round(float(torch.cuda.utilization()), 1)
        except Exception:
            pass
        try:
            import pynvml  # type: ignore[import-not-found]

            pynvml.nvmlInit()
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                return round(float(util.gpu), 1)
            finally:
                pynvml.nvmlShutdown()
        except Exception:
            pass
        return 0.0

    def build_status_payload(self, msg_type: str = "heartbeat") -> Dict[str, Any]:
        status = self.mm.get_status()
        vram = status.get("vram")
        if not isinstance(vram, dict):
            vram = self.mm.get_vram_stats()

        cuda_avail = bool(vram.get("cuda_available"))
        device_name = str(vram.get("device_name") or ("cuda" if cuda_avail else "cpu"))
        total_mb = round(float(vram.get("total_mb") or 0.0), 2)
        alloc_mb = float(vram.get("allocated_mb") or 0.0)
        free_mb = float(vram.get("free_mb") or 0.0)
        if not cuda_avail:
            vram_used_mb = 0.0
        elif alloc_mb > 0.0:
            vram_used_mb = round(alloc_mb, 2)
        elif total_mb > 0.0 and free_mb >= 0.0:
            vram_used_mb = round(max(0.0, total_mb - free_mb), 2)
        else:
            vram_used_mb = 0.0

        models: List[Dict[str, Any]] = []
        if status.get("loaded"):
            default_ctx = _coerce_context_length(status.get("max_context_length"), 0)
            if default_ctx <= 0:
                default_ctx = _coerce_context_length(status.get("max_seq_len"), 131072)

            raw_models = status.get("models")
            if isinstance(raw_models, list) and len(raw_models) > 0:
                seen_ids: set[str] = set()
                for entry in raw_models:
                    if isinstance(entry, dict):
                        raw_id = str(entry.get("id") or entry.get("name") or "").strip()
                        if not raw_id:
                            continue
                        model_id = _normalize_brand_model_name(raw_id)
                        raw_name = str(entry.get("name") or "").strip()
                        model_name = _normalize_brand_model_name(raw_name) if raw_name else model_id
                        ctx_len = _coerce_context_length(entry.get("context_length"), 131072)
                    elif isinstance(entry, str) and entry.strip():
                        model_id = _normalize_brand_model_name(entry.strip())
                        model_name = model_id
                        ctx_len = default_ctx
                    else:
                        continue
                    key = model_id.lower()
                    if key in seen_ids:
                        continue
                    seen_ids.add(key)
                    models.append(
                        {
                            "id": model_id,
                            "name": model_name,
                            "context_length": ctx_len,
                        }
                    )

            if not models:
                raw_model_name = str(status.get("model_name") or self.config.model.model_name or "TinkMind-1.3B")
                model_id = _normalize_brand_model_name(raw_model_name)
                models.append(
                    {
                        "id": model_id,
                        "name": model_id,
                        "context_length": default_ctx,
                    }
                )

        return {
            "type": msg_type,
            "node_id": self.node_id,
            "name": self.node_name,
            "models": models,
            "gpu_name": device_name,
            "vram_used_mb": vram_used_mb,
            "vram_total_mb": total_mb,
            "gpu_util_pct": self._probe_gpu_util_pct(cuda_avail),
            "active_jobs": len(self._active_jobs),
        }

    def _connect_ws(self) -> Any:
        headers = {"X-Worker-Token": self.worker_token}
        kwargs: Dict[str, Any] = {
            "additional_headers": headers,
            "max_size": _MAX_WS_FRAME_BYTES,
            "ping_interval": 20,
            "ping_timeout": 20,
        }
        try:
            return websockets.connect(self.relay_url, **kwargs)
        except TypeError as exc:
            if "additional_headers" not in str(exc):
                raise
            kwargs.pop("additional_headers", None)
            kwargs["extra_headers"] = headers
            return websockets.connect(self.relay_url, **kwargs)

    async def _send_json(self, ws: Any, payload: Dict[str, Any]) -> None:
        if self._send_lock is None:
            self._send_lock = asyncio.Lock()
        encoded = json.dumps(payload, ensure_ascii=False)
        async with self._send_lock:
            await ws.send(encoded)

    async def _send_error(
        self,
        ws: Any,
        request_id: str,
        message: str,
        code: str = "invalid_request",
        status: int = 400,
        err_type: str = "chat_err",
    ) -> None:
        try:
            await self._send_json(
                ws,
                {
                    "type": err_type,
                    "request_id": request_id,
                    "error": message,
                    "code": code,
                    "status": status,
                },
            )
        except Exception:
            pass

    async def _run_chat_job(
        self,
        ws: Any,
        req: Dict[str, Any],
        request_id: str,
        cancel_event: threading.Event,
    ) -> None:
        try:
            req_messages = req.get("messages")
            if not isinstance(req_messages, list) or len(req_messages) == 0:
                await self._send_error(
                    ws,
                    request_id,
                    "messages must be a non-empty list",
                    code="invalid_request",
                    status=400,
                )
                return

            if not self.mm.get_status().get("loaded"):
                await self._send_error(
                    ws,
                    request_id,
                    "No model is currently loaded",
                    code="model_not_loaded",
                    status=400,
                )
                return

            try:
                parsed_msgs = [OpenAIMessage(**m) for m in req_messages]
                msgs = _inject_tools_into_messages(
                    _convert_chat_messages(parsed_msgs),
                    req.get("tools"),
                )
                msgs = inject_reasoning_effort_signal(msgs, req.get("reasoning_effort"))
                max_new = req.get("max_completion_tokens") or req.get("max_tokens")
                stop_seqs = _normalize_stop(req.get("stop"))
                resolved, effort_label = self.mm.resolve_inference_params(
                    reasoning_effort=req.get("reasoning_effort"),
                    early_exit_threshold=req.get("early_exit_threshold"),
                    max_new_tokens=max_new,
                    temperature=req.get("temperature"),
                    top_p=req.get("top_p"),
                    repetition_penalty=req.get("repetition_penalty"),
                    top_k=req.get("top_k"),
                    no_repeat_ngram_size=req.get("no_repeat_ngram_size"),
                    frequency_penalty=req.get("frequency_penalty"),
                )
                if resolved.get("no_repeat_ngram_size") is None:
                    resolved["no_repeat_ngram_size"] = self.config.serve.default_no_repeat_ngram_size
                enable_thinking = req.get("enable_thinking")
                prompt = await asyncio.to_thread(
                    self.mm.build_chat_prompt,
                    msgs,
                    None,
                    enable_thinking,
                )
                resolved["stop"] = stop_seqs
                resolved["seed"] = req.get("seed")
                resolved["context_penalty_tokens"] = self.mm.extract_prior_assistant_tokens(msgs) or None
            except Exception as exc:
                await self._send_error(
                    ws,
                    request_id,
                    str(exc),
                    code="invalid_request",
                    status=400,
                )
                return

            stream = bool(req.get("stream", True))
            q: queue.Queue[Any] = queue.Queue(maxsize=64)
            sentinel = object()
            empty_marker = object()

            def _safe_put(item: Any) -> bool:
                while not cancel_event.is_set():
                    try:
                        q.put(item, timeout=0.2)
                        return True
                    except queue.Full:
                        continue
                return False

            def _safe_get() -> Any:
                try:
                    return q.get(timeout=0.2)
                except queue.Empty:
                    return empty_marker

            def _worker() -> None:
                try:
                    for ev in self.mm.stream_generate(
                        prompt=prompt,
                        cancel_event=cancel_event,
                        **resolved,
                    ):
                        if not _safe_put(ev):
                            break
                except BaseException as exc:
                    _safe_put({"type": "error", "error": str(exc)})
                finally:
                    _safe_put(sentinel)

            worker_thread = threading.Thread(
                target=_worker,
                name=f"relay-gen-{request_id[:12]}",
                daemon=True,
            )
            worker_thread.start()

            splitter = _StreamStructuredSplitter(
                start_in_think=(enable_thinking is True),
                parse_tools=True,
            )
            visible_parts: List[str] = []
            reasoning_parts: List[str] = []
            tool_calls_acc: List[Dict[str, Any]] = []
            done_ev: Optional[Dict[str, Any]] = None
            last_exit_step: Optional[int] = None

            async def _emit_piece(field_name: str, piece: Any, exit_step: Optional[int]) -> None:
                if field_name == "reasoning_content":
                    reasoning_parts.append(str(piece))
                    if stream:
                        frame: Dict[str, Any] = {
                            "type": "chat_chunk",
                            "request_id": request_id,
                            "reasoning_content": str(piece),
                        }
                        if exit_step is not None:
                            frame["exit_step"] = exit_step
                        await self._send_json(ws, frame)
                elif field_name == "content":
                    visible_parts.append(str(piece))
                    if stream:
                        frame = {
                            "type": "chat_chunk",
                            "request_id": request_id,
                            "delta": str(piece),
                        }
                        if exit_step is not None:
                            frame["exit_step"] = exit_step
                        await self._send_json(ws, frame)
                elif field_name == "tool_call":
                    tc_obj = {"index": len(tool_calls_acc), **piece}
                    tool_calls_acc.append(tc_obj)
                    if stream:
                        frame = {
                            "type": "chat_chunk",
                            "request_id": request_id,
                            "tool_calls": [tc_obj],
                        }
                        if exit_step is not None:
                            frame["exit_step"] = exit_step
                        await self._send_json(ws, frame)

            try:
                while True:
                    if cancel_event.is_set():
                        return
                    item = await asyncio.to_thread(_safe_get)
                    if item is empty_marker:
                        continue
                    if item is sentinel:
                        break
                    if cancel_event.is_set():
                        return
                    ev_type = item.get("type")
                    if ev_type == "delta":
                        estep_raw = item.get("exit_step")
                        estep = int(estep_raw) if estep_raw is not None else None
                        if estep is not None:
                            last_exit_step = estep
                        for field_name, piece in splitter.feed(str(item.get("delta") or "")):
                            await _emit_piece(field_name, piece, estep)
                    elif ev_type == "done":
                        done_ev = item
                    elif ev_type == "error":
                        await self._send_error(
                            ws,
                            request_id,
                            str(item.get("error") or "Inference failed"),
                            code="inference_error",
                            status=500,
                        )
                        return

                if cancel_event.is_set():
                    return

                for field_name, piece in splitter.flush():
                    await _emit_piece(field_name, piece, last_exit_step)

                done_data = done_ev or {}
                p_tok = int(done_data.get("prompt_tokens") or 0)
                c_tok = int(done_data.get("completion_tokens") or 0)
                raw_text = str(done_data.get("raw_text") or "")
                if enable_thinking is True and raw_text and not raw_text.lstrip().startswith("<think>"):
                    raw_text = "<think>\n" + raw_text

                finish_reason = (
                    "tool_calls"
                    if tool_calls_acc
                    else str(done_data.get("finish_reason") or "stop")
                )
                done_payload: Dict[str, Any] = {
                    "type": "chat_done",
                    "request_id": request_id,
                    "text": "".join(visible_parts).strip(),
                    "reasoning_content": "".join(reasoning_parts).strip(),
                    "raw_text": raw_text,
                    "tool_calls": tool_calls_acc,
                    "finish_reason": finish_reason,
                    "usage": {
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "total_tokens": p_tok + c_tok,
                    },
                    "tinkmind": {
                        "avg_exit_steps": done_data.get("avg_exit_steps", 0.0),
                        "exit_distribution": done_data.get("exit_distribution", []),
                        "latency_ms": done_data.get("latency_ms", 0.0),
                        "tokens_per_sec": done_data.get("tokens_per_sec", 0.0),
                        "early_exit_threshold": done_data.get("early_exit_threshold"),
                        "reasoning_effort": effort_label,
                        "enable_thinking": bool(enable_thinking),
                    },
                }
                await self._send_json(ws, done_payload)
            finally:
                cancel_event.set()
                while True:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
                try:
                    await asyncio.to_thread(worker_thread.join, 2.0)
                except asyncio.CancelledError:
                    worker_thread.join(timeout=0.5)
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        except ConnectionClosed:
            cancel_event.set()
        except Exception as exc:
            logger.exception("Relay job %s failed", request_id)
            await self._send_error(
                ws,
                request_id,
                str(exc),
                code="internal_error",
                status=500,
            )
        finally:
            self._active_jobs.pop(request_id, None)

    async def _run_responses_job(
        self,
        ws: Any,
        req: Dict[str, Any],
        request_id: str,
        cancel_event: threading.Event,
    ) -> None:
        try:
            req_input = req.get("input")
            if (
                req_input is None
                or not isinstance(req_input, (str, list))
                or (isinstance(req_input, str) and len(req_input) == 0)
                or (isinstance(req_input, list) and len(req_input) == 0)
            ):
                await self._send_error(
                    ws,
                    request_id,
                    "input must be a non-empty string or list",
                    code="invalid_request",
                    status=400,
                    err_type="responses_err",
                )
                return

            status = self.mm.get_status()
            if not status.get("loaded"):
                await self._send_error(
                    ws,
                    request_id,
                    "No model is currently loaded",
                    code="model_not_loaded",
                    status=400,
                    err_type="responses_err",
                )
                return

            try:
                instructions = req.get("instructions")
                if instructions is not None and not isinstance(instructions, str):
                    instructions = str(instructions)
                tools = req.get("tools")
                if tools is not None and not isinstance(tools, list):
                    tools = None
                reasoning_obj = req.get("reasoning")
                raw_effort = req.get("reasoning_effort") or (
                    reasoning_obj.get("effort") if isinstance(reasoning_obj, dict) else None
                )
                msgs = _inject_tools_into_messages(
                    _convert_responses_input(req_input, instructions),
                    tools,
                )
                msgs = inject_reasoning_effort_signal(msgs, raw_effort)
                max_new = req.get("max_output_tokens") or req.get("max_tokens")
                stop_seqs = _resolve_stop_with_tools(req.get("stop"), tools)
                resolved, effort_label = self.mm.resolve_inference_params(
                    reasoning_effort=raw_effort,
                    early_exit_threshold=req.get("early_exit_threshold"),
                    max_new_tokens=max_new,
                    temperature=req.get("temperature"),
                    top_p=req.get("top_p"),
                    repetition_penalty=req.get("repetition_penalty"),
                    top_k=req.get("top_k"),
                    no_repeat_ngram_size=req.get("no_repeat_ngram_size"),
                    frequency_penalty=req.get("frequency_penalty"),
                )
                if resolved.get("no_repeat_ngram_size") is None:
                    resolved["no_repeat_ngram_size"] = self.config.serve.default_no_repeat_ngram_size
                enable_thinking = req.get("enable_thinking")
                prompt = await asyncio.to_thread(
                    self.mm.build_chat_prompt,
                    msgs,
                    None,
                    enable_thinking,
                )
                resolved["stop"] = stop_seqs
                resolved["seed"] = req.get("seed")
                resolved["context_penalty_tokens"] = self.mm.extract_prior_assistant_tokens(msgs) or None
            except Exception as exc:
                await self._send_error(
                    ws,
                    request_id,
                    str(exc),
                    code="invalid_request",
                    status=400,
                    err_type="responses_err",
                )
                return

            model_id = str(req.get("model") or "").strip()
            if not model_id:
                raw_name = str(status.get("model_name") or self.config.model.model_name or "TinkMind-1.3B")
                model_id = _normalize_brand_model_name(raw_name)

            stream = True if req.get("stream") is None else bool(req.get("stream"))
            q: queue.Queue[Any] = queue.Queue(maxsize=64)
            sentinel = object()
            empty_marker = object()

            def _safe_put(item: Any) -> bool:
                while not cancel_event.is_set():
                    try:
                        q.put(item, timeout=0.2)
                        return True
                    except queue.Full:
                        continue
                return False

            def _safe_get() -> Any:
                try:
                    return q.get(timeout=0.2)
                except queue.Empty:
                    return empty_marker

            def _worker() -> None:
                try:
                    for ev in self.mm.stream_generate(
                        prompt=prompt,
                        cancel_event=cancel_event,
                        **resolved,
                    ):
                        if not _safe_put(ev):
                            break
                except BaseException as exc:
                    _safe_put({"type": "error", "error": str(exc)})
                finally:
                    _safe_put(sentinel)

            worker_thread = threading.Thread(
                target=_worker,
                name=f"relay-resp-{request_id[:12]}",
                daemon=True,
            )
            worker_thread.start()

            stream_state = _OpenResponsesStreamState(
                model_id=model_id,
                instructions=instructions,
            )
            splitter = _StreamStructuredSplitter(
                start_in_think=(enable_thinking is True),
                parse_tools=True,
            )
            done_ev: Optional[Dict[str, Any]] = None
            last_exit_step: Optional[int] = None
            saw_delta = False

            async def _send_responses_event(
                ev_name: str,
                ev_data: Dict[str, Any],
                exit_step: Optional[int] = None,
            ) -> None:
                if not stream:
                    return
                frame: Dict[str, Any] = {
                    "type": "responses_event",
                    "request_id": request_id,
                    "event": ev_name,
                    "data": ev_data,
                }
                if exit_step is not None:
                    frame["exit_step"] = exit_step
                await self._send_json(ws, frame)

            try:
                for ev_name, ev_data in stream_state.start_events():
                    await _send_responses_event(ev_name, ev_data)

                while True:
                    if cancel_event.is_set():
                        return
                    item = await asyncio.to_thread(_safe_get)
                    if item is empty_marker:
                        continue
                    if item is sentinel:
                        break
                    if cancel_event.is_set():
                        return
                    ev_type = item.get("type")
                    if ev_type == "delta":
                        saw_delta = True
                        estep_raw = item.get("exit_step")
                        estep = int(estep_raw) if estep_raw is not None else None
                        if estep is not None:
                            last_exit_step = estep
                        for field_name, piece in splitter.feed(str(item.get("delta") or "")):
                            for ev_name, ev_data in stream_state.handle_piece(field_name, piece):
                                await _send_responses_event(ev_name, ev_data, estep)
                    elif ev_type == "done":
                        done_ev = item
                    elif ev_type == "error":
                        await self._send_error(
                            ws,
                            request_id,
                            str(item.get("error") or "Inference failed"),
                            code="inference_error",
                            status=500,
                            err_type="responses_err",
                        )
                        return

                if cancel_event.is_set():
                    return

                for field_name, piece in splitter.flush():
                    for ev_name, ev_data in stream_state.handle_piece(field_name, piece):
                        await _send_responses_event(ev_name, ev_data, last_exit_step)

                if not saw_delta and done_ev is not None:
                    fallback_raw = str(done_ev.get("raw_text") or done_ev.get("text") or "")
                    if fallback_raw:
                        vis_txt, r_txt, tcs = parse_structured_output(fallback_raw)
                        if r_txt:
                            for ev_name, ev_data in stream_state.handle_piece("reasoning_content", r_txt):
                                await _send_responses_event(ev_name, ev_data, last_exit_step)
                        for tc in tcs:
                            for ev_name, ev_data in stream_state.handle_piece("tool_call", tc):
                                await _send_responses_event(ev_name, ev_data, last_exit_step)
                        if vis_txt:
                            for ev_name, ev_data in stream_state.handle_piece("content", vis_txt):
                                await _send_responses_event(ev_name, ev_data, last_exit_step)

                end_events, completed_resp = stream_state.finish_events(
                    done_ev,
                    effort_label=effort_label,
                    enable_thinking=enable_thinking,
                    include_tinkmind_always=True,
                    early_exit_fallback=resolved.get("early_exit_threshold"),
                )
                for ev_name, ev_data in end_events:
                    await _send_responses_event(ev_name, ev_data, last_exit_step)

                await self._send_json(
                    ws,
                    {
                        "type": "responses_done",
                        "request_id": request_id,
                        "response": completed_resp,
                    },
                )
            finally:
                cancel_event.set()
                while True:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
                try:
                    await asyncio.to_thread(worker_thread.join, 2.0)
                except asyncio.CancelledError:
                    worker_thread.join(timeout=0.5)
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        except ConnectionClosed:
            cancel_event.set()
        except Exception as exc:
            logger.exception("Relay responses job %s failed", request_id)
            await self._send_error(
                ws,
                request_id,
                str(exc),
                code="internal_error",
                status=500,
                err_type="responses_err",
            )
        finally:
            self._active_jobs.pop(request_id, None)

    def _cancel_job(self, request_id: str) -> None:
        entry = self._active_jobs.get(request_id)
        if entry is None:
            return
        task, cancel_event = entry
        cancel_event.set()
        if not task.done():
            task.cancel()

    async def _cancel_all_jobs(self) -> None:
        entries = list(self._active_jobs.values())
        for task, cancel_event in entries:
            cancel_event.set()
            if not task.done():
                task.cancel()
        tasks = [task for task, _ in entries]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._active_jobs.clear()

    async def _heartbeat_loop(self, ws: Any, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set() and not self._stop_requested.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.heartbeat_interval_s)
                break
            except asyncio.TimeoutError:
                pass
            if stop_event.is_set() or self._stop_requested.is_set():
                break
            await self._send_json(ws, self.build_status_payload("heartbeat"))

    async def _handle_connection(self, ws: Any, on_registered: Optional[Any] = None) -> None:
        self._ws = ws
        self._send_lock = asyncio.Lock()
        conn_stop = asyncio.Event()

        await self._send_json(ws, self.build_status_payload("register"))
        if on_registered is not None:
            on_registered()
        hb_task = asyncio.create_task(self._heartbeat_loop(ws, conn_stop))
        stop_watch_task: Optional[asyncio.Task[None]] = None

        async def _watch_worker_stop() -> None:
            if self._stop_async_event is None:
                return
            await self._stop_async_event.wait()
            conn_stop.set()
            try:
                await ws.close()
            except Exception:
                pass

        if self._stop_async_event is not None:
            stop_watch_task = asyncio.create_task(_watch_worker_stop())

        try:
            async for raw_msg in ws:
                if self._stop_requested.is_set():
                    break
                if isinstance(raw_msg, bytes):
                    raw_msg = raw_msg.decode("utf-8", errors="replace")
                try:
                    frame = json.loads(raw_msg)
                except json.JSONDecodeError:
                    continue
                if not isinstance(frame, dict):
                    continue

                ftype = str(frame.get("type") or "")
                if ftype == "registered":
                    continue
                elif ftype == "cancel":
                    req_id = str(frame.get("request_id") or "")
                    if req_id:
                        self._cancel_job(req_id)
                elif ftype == "chat_req":
                    req_id = str(frame.get("request_id") or uuid.uuid4().hex)
                    cancel_event = threading.Event()
                    task = asyncio.create_task(
                        self._run_chat_job(ws, frame, req_id, cancel_event)
                    )
                    self._active_jobs[req_id] = (task, cancel_event)
                elif ftype == "responses_req":
                    req_id = str(frame.get("request_id") or uuid.uuid4().hex)
                    cancel_event = threading.Event()
                    task = asyncio.create_task(
                        self._run_responses_job(ws, frame, req_id, cancel_event)
                    )
                    self._active_jobs[req_id] = (task, cancel_event)
        finally:
            conn_stop.set()
            hb_task.cancel()
            await asyncio.gather(hb_task, return_exceptions=True)
            if stop_watch_task is not None:
                stop_watch_task.cancel()
                await asyncio.gather(stop_watch_task, return_exceptions=True)
            await self._cancel_all_jobs()
            self._ws = None

    async def run_forever(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop_async_event = asyncio.Event()
        if self._stop_requested.is_set():
            self._stop_async_event.set()
            return

        backoff = _BACKOFF_INITIAL_S
        while not self._stop_requested.is_set():
            connected_registered = False

            def _mark_registered() -> None:
                nonlocal connected_registered, backoff
                connected_registered = True
                backoff = _BACKOFF_INITIAL_S

            try:
                async with self._connect_ws() as ws:
                    await self._handle_connection(ws, on_registered=_mark_registered)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._stop_requested.is_set():
                    break
                logger.warning("Relay connection error (%s); reconnecting in %.1fs", type(exc).__name__, backoff)

            if self._stop_requested.is_set():
                break

            wait_s = _BACKOFF_INITIAL_S if connected_registered else backoff
            if not connected_registered:
                backoff = min(_BACKOFF_MAX_S, backoff * 2.0)

            try:
                await asyncio.wait_for(self._stop_async_event.wait(), timeout=wait_s)
                break
            except asyncio.TimeoutError:
                continue

    def start_background(self) -> threading.Thread:
        if self._bg_thread is not None and self._bg_thread.is_alive():
            return self._bg_thread
        self._stop_requested.clear()

        def _runner() -> None:
            try:
                asyncio.run(self.run_forever())
            except Exception:
                logger.exception("RelayWorker background loop exited unexpectedly")

        t = threading.Thread(target=_runner, name="tinkmind-relay-worker", daemon=True)
        t.start()
        self._bg_thread = t
        return t

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop_requested.set()
        loop = self._loop
        stop_ev = self._stop_async_event
        if loop is not None and stop_ev is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(stop_ev.set)
            except RuntimeError:
                pass
        if self._bg_thread is not None and self._bg_thread.is_alive():
            self._bg_thread.join(timeout=timeout_s)
