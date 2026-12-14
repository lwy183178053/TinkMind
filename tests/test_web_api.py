from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Dict, Iterator

import pytest
import torch
from fastapi.testclient import TestClient

from myllm.config import AppConfig, ModelConfig
from myllm.serve.app import create_app
from myllm.serve.model_manager import ModelManager


def _create_stage_checkpoints(create_synthetic_stage_checkpoint, cfg: AppConfig) -> Dict[str, Path]:
    ckpt_root = Path(cfg.train.checkpoints_dir)
    s1_dir, _ = create_synthetic_stage_checkpoint(
        ckpt_root / "stage1" / "step_000010",
        cfg,
        stage="stage1",
        global_step=10,
        dtype=torch.bfloat16,
        seed=42,
        moe_load_bias_fill=0.25,
        extra_trainer_state={"phase": "A", "best_val_loss": 4.21},
    )
    s2_dir, _ = create_synthetic_stage_checkpoint(
        ckpt_root / "stage2" / "final",
        cfg,
        stage="stage2",
        global_step=20,
        dtype=torch.bfloat16,
        seed=42,
        moe_load_bias_fill=0.75,
        extra_trainer_state={"best_val_loss": 3.55},
    )
    s4_dir, _ = create_synthetic_stage_checkpoint(
        ckpt_root / "stage4" / "final",
        cfg,
        stage="stage4",
        global_step=30,
        dtype=torch.bfloat16,
        seed=42,
        moe_load_bias_fill=0.75,
        extra_trainer_state={"best_val_loss": 3.10},
    )
    return {"stage1": s1_dir, "stage2": s2_dir, "stage4": s4_dir}


def test_zero_cdn_static_serving_and_tinkmind_brand(tmp_path: Path, make_tiny_app_config) -> None:
    cfg = make_tiny_app_config(tmp_path)
    web_dir = Path(cfg.serve.web_dir)

    for fname in ("index.html", "styles.css", "app.js"):
        content = (web_dir / fname).read_text(encoding="utf-8")
        assert not re.search(r"https?://", content, re.IGNORECASE), (
            f"External URL found in {fname}"
        )
        assert not re.search(r"wss?://", content, re.IGNORECASE), (
            f"External WebSocket URL found in {fname}"
        )

    app = create_app(config=cfg)
    with TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "TinkMind" in r_html.text
        assert 'id="effort-segmented"' in r_html.text
        assert 'id="btn-tools"' in r_html.text
        assert 'id="model-selector-group"' in r_html.text
        assert 'id="stage-filter-group"' not in r_html.text
        assert 'data-effort="low"' in r_html.text
        assert 'data-effort="medium"' in r_html.text
        assert 'data-effort="high"' in r_html.text
        assert 'data-effort="custom"' not in r_html.text
        assert 'id="params-popover"' not in r_html.text
        assert 'id="context-pill"' in r_html.text
        assert 'id="context-pill-text"' in r_html.text
        assert 'id="welcome-subtitle"' in r_html.text
        assert 'id="welcome-examples"' in r_html.text
        assert "/static/tinkmind_favicon.svg" in r_html.text
        r_fav = client.get("/static/tinkmind_favicon.svg")
        assert r_fav.status_code == 200 and "<svg" in r_fav.text
        assert not re.search(r"https?://", r_html.text, re.IGNORECASE)
        assert "no-cache" in r_html.headers.get("cache-control", "").lower()

        r_css = client.get("/styles.css")
        r_js = client.get("/app.js")
        assert r_css.status_code == 200 and "no-cache" in r_css.headers.get("cache-control", "").lower()
        assert r_js.status_code == 200 and "no-cache" in r_js.headers.get("cache-control", "").lower()

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
        assert r_health.json()["model_name"] == cfg.model.model_name

        # Training web routes were cleanly removed
        assert client.get("/api/train/status").status_code == 404

        r_vram = client.get("/api/system/vram")
        assert r_vram.status_code == 200
        vram = r_vram.json()
        for k in ("cuda_available", "allocated_mb", "reserved_mb", "free_mb", "total_mb"):
            assert k in vram


def test_checkpoints_load_infer_and_unload_vram(
    tmp_path: Path,
    make_tiny_app_config,
    make_synthetic_tokenizer,
    create_synthetic_stage_checkpoint,
) -> None:
    cfg = make_tiny_app_config(tmp_path)
    make_synthetic_tokenizer(Path(cfg.data.tokenizer_dir))
    paths = _create_stage_checkpoints(create_synthetic_stage_checkpoint, cfg)

    app = create_app(config=cfg)
    with TestClient(app) as client:
        # 1. Checkpoints list discovers Stage 1, 2, and 4 full-parameter checkpoints
        r_ckpts = client.get("/api/checkpoints")
        assert r_ckpts.status_code == 200
        ckpts = r_ckpts.json()["checkpoints"]
        ids = {c["id"] for c in ckpts}
        assert "stage1/step_000010" in ids
        assert "stage2/final" in ids
        assert "stage4/final" in ids
        for c in ckpts:
            assert c.get("model_group")
            assert c.get("model_badge")
            assert c.get("stage_label")

        # 2. Load Stage 1 checkpoint
        r_load = client.post(
            "/api/model/load",
            json={"checkpoint_path": str(paths["stage1"])},
        )
        assert r_load.status_code == 200, r_load.text
        load_data = r_load.json()
        assert load_data["loaded"] is True

        if torch.cuda.is_available():
            assert load_data["vram"]["allocated_mb"] > 0.0

        # 3. Generate (raw completion)
        r_gen = client.post(
            "/api/infer/generate",
            json={
                "prompt": "Hello world",
                "early_exit_threshold": 0.75,
                "max_new_tokens": 6,
                "temperature": 0.0,
            },
        )
        assert r_gen.status_code == 200, r_gen.text
        gen = r_gen.json()
        assert isinstance(gen["text"], str)
        assert len(gen["tokens"]) == len(gen["token_exit_steps"])
        assert all(1 <= s <= 4 for s in gen["token_exit_steps"])
        if gen["completion_tokens"] > 0:
            assert sum(gen["exit_distribution"]) == pytest.approx(1.0, abs=1e-2)
        assert gen["latency_ms"] > 0

        # 4. ChatML bilingual inference
        r_chat = client.post(
            "/api/infer/chat",
            json={
                "messages": [{"role": "user", "content": "你好，你是谁？"}],
                "early_exit_threshold": 0.85,
                "max_new_tokens": 6,
                "temperature": 0.7,
            },
        )
        assert r_chat.status_code == 200, r_chat.text
        chat_res = r_chat.json()
        assert isinstance(chat_res["text"], str)
        assert "avg_exit_steps" in chat_res

        # 4b. Web UI SSE streaming endpoints (/api/infer/generate/stream & /api/infer/chat/stream)
        with client.stream(
            "POST",
            "/api/infer/generate/stream",
            json={"prompt": "Hello world", "max_new_tokens": 6, "temperature": 0.0},
        ) as s_gen:
            assert s_gen.status_code == 200
            s_lines = [ln for ln in s_gen.iter_lines() if ln.startswith("data: ")]
            assert s_lines[-1] == "data: [DONE]"
            s_events = [json.loads(ln[6:]) for ln in s_lines[:-1]]
            assert any(ev.get("type") == "done" for ev in s_events)
            done_ev = [ev for ev in s_events if ev.get("type") == "done"][-1]
            assert isinstance(done_ev.get("text"), str)
            assert isinstance(done_ev.get("tokens"), list)
            assert "avg_exit_steps" in done_ev

        with client.stream(
            "POST",
            "/api/infer/chat/stream",
            json={"messages": [{"role": "user", "content": "你好"}], "max_new_tokens": 6, "temperature": 0.0},
        ) as s_chat:
            assert s_chat.status_code == 200
            c_lines = [ln for ln in s_chat.iter_lines() if ln.startswith("data: ")]
            assert c_lines[-1] == "data: [DONE]"
            c_events = [json.loads(ln[6:]) for ln in c_lines[:-1]]
            assert any(ev.get("type") == "done" for ev in c_events)

        # 5. Unload and verify VRAM release
        r_unload = client.post("/api/model/unload")
        assert r_unload.status_code == 200
        unload_data = r_unload.json()
        assert unload_data["unloaded"] is True
        assert client.get("/api/model/status").json()["loaded"] is False
        if torch.cuda.is_available():
            assert unload_data["vram_after"]["allocated_mb"] < unload_data["vram_before"]["allocated_mb"]

        # 6. Load Stage 2 Full-Parameter SFT checkpoint and verify FP32 load_bias restoration
        r_load2 = client.post(
            "/api/model/load",
            json={"checkpoint_path": str(paths["stage2"])},
        )
        assert r_load2.status_code == 200, r_load2.text
        load2 = r_load2.json()
        assert load2["loaded"] is True
        mm: ModelManager = app.state.model_manager
        bufs = dict(mm.model.named_buffers())
        lb_key = [k for k in bufs if k.endswith("load_bias")][0]
        assert torch.allclose(bufs[lb_key].cpu(), torch.full_like(bufs[lb_key].cpu(), 0.75))

        r_chat2 = client.post(
            "/api/infer/chat",
            json={"messages": [{"role": "user", "content": "Explain attention"}], "max_new_tokens": 4},
        )
        assert r_chat2.status_code == 200
        assert client.post("/api/model/unload").status_code == 200


def test_openai_chat_completions_and_responses_api(
    tmp_path: Path,
    make_tiny_app_config,
    make_synthetic_tokenizer,
    create_synthetic_stage_checkpoint,
) -> None:
    """Verify /v1/models, /v1/chat/completions (sync & SSE), /v1/responses (sync & SSE), and structured parsing."""
    from myllm.serve.openai_api import parse_structured_output

    # 1. Verify <think> and <tool_call> parser
    raw_sample = (
        "<think>\n先查北京天气。\n</think>\n"
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "北京"}}\n</tool_call>'
    )
    vis, reasoning, tcs = parse_structured_output(raw_sample)
    assert vis == ""
    assert reasoning == "先查北京天气。"
    assert len(tcs) == 1
    assert tcs[0]["function"]["name"] == "get_weather"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"city": "北京"}

    cfg = make_tiny_app_config(tmp_path)
    make_synthetic_tokenizer(Path(cfg.data.tokenizer_dir))
    paths = _create_stage_checkpoints(create_synthetic_stage_checkpoint, cfg)

    app = create_app(config=cfg)
    with TestClient(app) as client:
        # 2. /v1/models lists model + checkpoints
        r_models = client.get("/v1/models")
        assert r_models.status_code == 200
        m_body = r_models.json()
        assert m_body["object"] == "list"
        model_ids = {m["id"] for m in m_body["data"]}
        assert cfg.model.model_name in model_ids
        assert "stage1/step_000010" in model_ids

        # 3. Calling before loading returns OpenAI-formatted error
        r_err = client.post(
            "/v1/chat/completions",
            json={"model": "TinkMind-1.3B", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_err.status_code == 400
        assert r_err.json()["error"]["code"] == "model_not_loaded"

        r_err_resp = client.post(
            "/v1/responses",
            json={"model": "TinkMind-1.3B", "input": "hi"},
        )
        assert r_err_resp.status_code == 400
        assert r_err_resp.json()["error"]["code"] == "model_not_loaded"

        # Load Stage 1 checkpoint
        assert client.post("/api/model/load", json={"checkpoint_path": str(paths["stage1"])}).status_code == 200

        # 4. /v1/chat/completions (non-streaming, multimodal content parts + tools)
        r_cc = client.post(
            "/v1/chat/completions",
            json={
                "model": "TinkMind-1.3B",
                "messages": [
                    {"role": "system", "content": "You are TinkMind."},
                    {"role": "user", "content": [{"type": "text", "text": "Hello world"}]},
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get city weather",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                        },
                    }
                ],
                "max_tokens": 6,
                "temperature": 0.0,
                "early_exit_threshold": 0.8,
            },
        )
        assert r_cc.status_code == 200, r_cc.text
        cc = r_cc.json()
        assert cc["object"] == "chat.completion"
        assert cc["id"].startswith("chatcmpl-")
        assert cc["choices"][0]["message"]["role"] == "assistant"
        assert cc["usage"]["prompt_tokens"] > 0
        assert "tinkmind" in cc and "avg_exit_steps" in cc["tinkmind"]

        # 5. /v1/chat/completions (streaming SSE + include_usage)
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "TinkMind-1.3B",
                "messages": [{"role": "user", "content": "你好"}],
                "max_tokens": 6,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as resp_stream:
            assert resp_stream.status_code == 200
            lines = [ln for ln in resp_stream.iter_lines() if ln.startswith("data: ")]
            assert lines[-1] == "data: [DONE]"
            chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
            assert chunks[0]["object"] == "chat.completion.chunk"
            assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
            assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
            assert "usage" in chunks[-1]

        # 6. /v1/responses (non-streaming string input + instructions)
        r_rsp = client.post(
            "/v1/responses",
            json={
                "model": "TinkMind-1.3B",
                "instructions": "Be concise.",
                "input": "Hello world",
                "max_output_tokens": 6,
                "temperature": 0.0,
            },
        )
        assert r_rsp.status_code == 200, r_rsp.text
        rsp = r_rsp.json()
        assert rsp["object"] == "response"
        assert rsp["id"].startswith("resp_")
        assert rsp["status"] == "completed"
        assert isinstance(rsp["output_text"], str)
        assert rsp["output"][0]["type"] == "message"
        assert rsp["usage"]["input_tokens"] > 0
        assert "tinkmind" in rsp

        # 7. /v1/responses (streaming SSE events)
        with client.stream(
            "POST",
            "/v1/responses",
            json={
                "model": "TinkMind-1.3B",
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "你好"}]}],
                "max_output_tokens": 6,
                "temperature": 0.0,
                "stream": True,
            },
        ) as rsp_stream:
            assert rsp_stream.status_code == 200
            events = [ln[7:] for ln in rsp_stream.iter_lines() if ln.startswith("event: ")]
            assert "response.created" in events
            assert "response.output_text.done" in events
            assert events[-1] == "response.completed"

        # 8. /v1/completions (EvalScope-style large max_tokens + top_p=0.0 + seed reproducibility)
        r_cmpl1 = client.post(
            "/v1/completions",
            json={
                "model": "TinkMind-1.3B",
                "prompt": "Hello world",
                "max_tokens": 8192,
                "temperature": 0.0,
                "top_p": 0.0,
                "seed": 42,
            },
        )
        assert r_cmpl1.status_code == 200, r_cmpl1.text
        c1 = r_cmpl1.json()
        assert c1["object"] == "text_completion"
        assert c1["usage"]["completion_tokens"] > 0

        r_cmpl2 = client.post(
            "/v1/completions",
            json={
                "model": "TinkMind-1.3B",
                "prompt": "Hello world",
                "max_tokens": 8192,
                "temperature": 0.0,
                "top_p": 0.0,
                "seed": 42,
            },
        )
        assert r_cmpl2.status_code == 200
        assert r_cmpl2.json()["choices"][0]["text"] == c1["choices"][0]["text"]

        # 9. Early client disconnect during SSE must not deadlock ModelManager lock
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "TinkMind-1.3B",
                "messages": [{"role": "user", "content": "Hello world"}],
                "max_tokens": 20,
                "temperature": 0.0,
                "stream": True,
            },
        ) as abort_stream:
            assert abort_stream.status_code == 200
            for _ in abort_stream.iter_lines():
                break  # Abort immediately after first line

        # Subsequent request must succeed immediately without hanging
        r_after = client.post(
            "/v1/completions",
            json={"model": "TinkMind-1.3B", "prompt": "Hi", "max_tokens": 3, "temperature": 0.0},
        )
        assert r_after.status_code == 200

        # 10. reasoning_effort (low/medium/high) + custom override + independent enable_thinking
        from myllm.serve.openai_api import _StreamThinkSplitter

        splitter = _StreamThinkSplitter(start_in_think=False)
        routed = []
        for ch in ["<th", "ink>步骤1", "\n步骤2</th", "ink>\n最终答案"]:
            routed.extend(splitter.feed(ch))
        routed.extend(splitter.flush())
        assert "".join(v for k, v in routed if k == "reasoning_content") == "步骤1\n步骤2"
        assert "".join(v for k, v in routed if k == "content") == "最终答案"

        r_low = client.post(
            "/v1/chat/completions",
            json={
                "model": "TinkMind-1.3B",
                "messages": [{"role": "user", "content": "你好"}],
                "reasoning_effort": "low",
                "enable_thinking": True,
                "max_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert r_low.status_code == 200, r_low.text
        low_body = r_low.json()
        assert low_body["tinkmind"]["early_exit_threshold"] == pytest.approx(0.55)
        assert low_body["tinkmind"]["reasoning_effort"] == "low"
        assert low_body["tinkmind"]["enable_thinking"] is True

        # Responses API standard nested `reasoning: {"effort": "high"}` + explicit override test
        r_high = client.post(
            "/v1/responses",
            json={
                "model": "TinkMind-1.3B",
                "input": "你好",
                "reasoning": {"effort": "high"},
                "enable_thinking": False,
                "max_output_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert r_high.status_code == 200, r_high.text
        assert r_high.json()["tinkmind"]["early_exit_threshold"] == pytest.approx(0.92)
        assert r_high.json()["tinkmind"]["reasoning_effort"] == "high"

        r_custom = client.post(
            "/v1/responses",
            json={
                "model": "TinkMind-1.3B",
                "input": "你好",
                "reasoning": {"effort": "low"},
                "early_exit_threshold": 0.67,
                "max_output_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert r_custom.status_code == 200
        assert r_custom.json()["tinkmind"]["early_exit_threshold"] == pytest.approx(0.67)

        # Web UI /api/infer/chat/stream with enable_thinking emits synthetic <think> opener first
        with client.stream(
            "POST",
            "/api/infer/chat/stream",
            json={
                "messages": [{"role": "user", "content": "你好"}],
                "reasoning_effort": "high",
                "enable_thinking": True,
                "max_new_tokens": 4,
                "temperature": 0.0,
            },
        ) as think_stream:
            assert think_stream.status_code == 200
            t_lines = [ln for ln in think_stream.iter_lines() if ln.startswith("data: ")]
            t_events = [json.loads(ln[6:]) for ln in t_lines[:-1]]
            assert t_events[0]["type"] == "delta" and t_events[0]["delta"] == "<think>\n"
            t_done = [ev for ev in t_events if ev.get("type") == "done"][-1]
            assert t_done["early_exit_threshold"] == pytest.approx(0.92)

        # 11. Concurrent multi-dialog requests: status endpoint must stay non-blocking during active stream
        import concurrent.futures

        def _run_stream(prompt_text: str) -> int:
            with client.stream(
                "POST",
                "/api/infer/generate/stream",
                json={"prompt": prompt_text, "max_new_tokens": 6, "temperature": 0.0},
            ) as sr:
                assert sr.status_code == 200
                lines = [ln for ln in sr.iter_lines() if ln.startswith("data: ")]
                assert lines[-1] == "data: [DONE]"
                return len(lines)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            f1 = pool.submit(_run_stream, "Hello world")
            f2 = pool.submit(_run_stream, "你好世界")
            f_status = pool.submit(lambda: client.get("/api/model/status").status_code)
            assert f_status.result(timeout=10) == 200
            assert f1.result(timeout=20) >= 2
            assert f2.result(timeout=20) >= 2

        assert client.post("/api/model/unload").status_code == 200


def test_web_and_openai_sampling_params_wiring_and_validation(
    tmp_path: Path,
    make_tiny_app_config,
    make_synthetic_tokenizer,
    create_synthetic_stage_checkpoint,
) -> None:
    """Verify /api/infer/* and /v1/* accept & validate top_k, no_repeat_ngram_size, frequency_penalty."""
    cfg = make_tiny_app_config(tmp_path)
    make_synthetic_tokenizer(Path(cfg.data.tokenizer_dir))
    paths = _create_stage_checkpoints(create_synthetic_stage_checkpoint, cfg)

    app = create_app(config=cfg)
    with TestClient(app) as client:
        assert client.post("/api/model/load", json={"checkpoint_path": str(paths["stage1"])}).status_code == 200

        # Valid new sampling params on /api/infer/generate & /api/infer/chat
        r_gen = client.post(
            "/api/infer/generate",
            json={
                "prompt": "Hello world",
                "max_new_tokens": 4,
                "temperature": 0.7,
                "top_k": 10,
                "no_repeat_ngram_size": 3,
                "frequency_penalty": 0.4,
            },
        )
        assert r_gen.status_code == 200, r_gen.text

        r_chat = client.post(
            "/api/infer/chat",
            json={
                "messages": [{"role": "user", "content": "你好"}],
                "max_new_tokens": 4,
                "temperature": 0.7,
                "top_k": 20,
                "no_repeat_ngram_size": 0,
                "frequency_penalty": 0.2,
            },
        )
        assert r_chat.status_code == 200, r_chat.text

        # Validation errors (422) on out-of-range inputs
        assert client.post(
            "/api/infer/generate",
            json={"prompt": "Hello", "top_k": -1},
        ).status_code == 422
        assert client.post(
            "/api/infer/generate",
            json={"prompt": "Hello", "no_repeat_ngram_size": -1},
        ).status_code == 422
        assert client.post(
            "/api/infer/chat",
            json={"messages": [{"role": "user", "content": "hi"}], "frequency_penalty": 2.5},
        ).status_code == 422

        # OpenAI endpoints accept new sampling params
        r_oai_chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "TinkMind-1.3B",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 4,
                "top_k": 15,
                "no_repeat_ngram_size": 3,
                "frequency_penalty": 0.5,
            },
        )
        assert r_oai_chat.status_code == 200, r_oai_chat.text

        r_oai_cmpl = client.post(
            "/v1/completions",
            json={
                "model": "TinkMind-1.3B",
                "prompt": "Hello world",
                "max_tokens": 4,
                "top_k": 15,
                "no_repeat_ngram_size": 4,
                "frequency_penalty": 0.3,
            },
        )
        assert r_oai_cmpl.status_code == 200, r_oai_cmpl.text

        # Positional backward compatibility on ModelManager.generate / chat
        mm: ModelManager = app.state.model_manager
        res_pos_gen = mm.generate("Hello", 0.8, 3, 0.0, 0.9, 1.1, None, 42)
        assert res_pos_gen["completion_tokens"] <= 3
        res_pos_chat = mm.chat([{"role": "user", "content": "Hi"}], None, 0.8, 3, 0.0, 0.9, 1.1, None, 42, False)
        assert res_pos_chat["completion_tokens"] <= 3

        # Lower custom threshold bound (0.15..0.99) and multi-turn <think> history sanitization
        r_low_thr = client.post(
            "/api/infer/chat",
            json={
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "<think>\ninternal\n</think>\nFinal answer."},
                    {"role": "user", "content": "More?"},
                    {"role": "assistant", "content": "<think>\n"},
                    {"role": "user", "content": "Hi again"},
                ],
                "early_exit_threshold": 0.20,
                "max_new_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert r_low_thr.status_code == 200, r_low_thr.text
        assert r_low_thr.json()["early_exit_threshold"] == pytest.approx(0.20)
        prompt_clean = mm.build_chat_prompt(
            [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "<think>\nsecret</think>\nVisible reply"},
                {"role": "user", "content": "Q2"},
                {"role": "assistant", "content": "<think>\n"},
                {"role": "user", "content": "Q3"},
            ],
            enable_thinking=False,
        )
        assert "<think>" not in prompt_clean and "secret" not in prompt_clean
        assert "Visible reply" in prompt_clean
        assert len(mm.extract_prior_assistant_tokens([{"role": "assistant", "content": "Visible reply"}])) > 0

        # Context length API (`/api/infer/context`) and status metadata
        st = client.get("/api/model/status").json()
        assert st["max_context_length"] == st["max_seq_len"]
        r_ctx = client.post(
            "/api/infer/context",
            json={
                "mode": "chat",
                "messages": [
                    {"role": "user", "content": "Hello world"},
                    {"role": "assistant", "content": "<think>\nhidden</think>\nHi there!"},
                    {"role": "user", "content": "Next turn"},
                ],
                "enable_thinking": False,
            },
        )
        assert r_ctx.status_code == 200, r_ctx.text
        ctx_body = r_ctx.json()
        assert ctx_body["current_tokens"] > 0
        assert ctx_body["max_context_length"] == st["max_context_length"]
        assert 0.0 <= ctx_body["usage_ratio"]

        assert client.post("/api/model/unload").status_code == 200


def test_unified_inference_presets_yaml_matching() -> None:
    """Verify `configs/inference_presets.yaml` maps TinkMind-1.3B (sole official V1) and fallback models cleanly."""
    from myllm.serve.model_manager import load_inference_presets_file, match_model_inference_presets

    doc = load_inference_presets_file()
    models_map = doc.get("models") or {}
    assert "TinkMind-1.3B" in models_map
    assert "LoopMind-325M" not in models_map
    assert "LoopMind-2.6B-v2" not in models_map

    v1 = match_model_inference_presets(ModelConfig(model_name="TinkMind-1.3B", d_model=1536, max_seq_len=65536), doc)
    assert v1["profile_key"] == "TinkMind-1.3B"
    v1_legacy = match_model_inference_presets(ModelConfig(model_name="LoopMind-1.3B", d_model=1536, max_seq_len=65536), doc)
    assert v1_legacy["profile_key"] == "TinkMind-1.3B"
    assert v1["native_context_length"] == 65536
    assert v1["max_context_length"] == 131072
    assert v1["yarn_factor"] == pytest.approx(2.0)
    assert v1["presets"]["low"]["max_new_tokens"] == 4096
    assert v1["presets"]["medium"]["max_new_tokens"] == 8192
    assert v1["presets"]["high"]["max_new_tokens"] == 16384
    assert v1["presets"]["low"]["early_exit_threshold"] < v1["presets"]["medium"]["early_exit_threshold"] < v1["presets"]["high"]["early_exit_threshold"]

    tiny = match_model_inference_presets(ModelConfig(model_name="TinkMind-1.3B", d_model=64, max_seq_len=64), doc)
    assert tiny["profile_key"] == "default"
    assert tiny["presets"]["low"]["early_exit_threshold"] == pytest.approx(0.55)
    assert tiny["presets"]["medium"]["early_exit_threshold"] == pytest.approx(0.78)
    assert tiny["presets"]["high"]["early_exit_threshold"] == pytest.approx(0.92)


def test_responses_stream_flush_reasoning_delta_and_think_splitter_contract() -> None:
    """Regression: /v1/responses flush emits buffered trailing <think> delta & _StreamThinkSplitter keeps .in_think / </think>\\n."""
    from myllm.serve.openai_api import _StreamThinkSplitter

    splitter = _StreamThinkSplitter(start_in_think=False)
    assert splitter.in_think is False
    ev_open = splitter.feed("<think>\nstep1")
    assert splitter.in_think is True
    assert "".join(v for k, v in ev_open if k == "reasoning_content") == "\nstep1"
    ev_close = splitter.feed("</think>\nfinal")
    assert splitter.in_think is False
    assert "".join(v for k, v in ev_close if k == "content") == "final"

    class _StubResponsesMM:
        def get_status(self):
            return {"loaded": True, "model_name": "TinkMind-1.3B"}

        def get_active_preset_bundle(self):
            return {"profile_key": "TinkMind-1.3B", "presets": {"medium": {"early_exit_threshold": 0.78}}}

        def resolve_inference_params(self, **kw):
            return (
                {
                    "early_exit_threshold": 0.78,
                    "max_new_tokens": 64,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "repetition_penalty": 1.0,
                    "top_k": 0,
                    "no_repeat_ngram_size": 0,
                    "frequency_penalty": 0.0,
                },
                "medium",
            )

        def build_chat_prompt(self, messages, system_prompt=None, enable_thinking=None) -> str:
            return "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"

        def extract_prior_assistant_tokens(self, messages):
            return []

        def stream_generate(self, prompt: str, **kw) -> Iterator[dict]:
            # Trailing '<' inside unclosed <think> is held in splitter._buf until flush()
            yield {"type": "delta", "delta": "thinking step<"}
            yield {
                "type": "done",
                "prompt_tokens": 8,
                "completion_tokens": 4,
                "finish_reason": "length",
                "avg_exit_steps": 2.0,
                "exit_distribution": [0.0, 1.0, 0.0],
                "latency_ms": 10.0,
                "tokens_per_sec": 40.0,
                "early_exit_threshold": 0.78,
            }

    app = create_app(config=AppConfig(), model_manager=_StubResponsesMM())  # type: ignore[arg-type]
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/responses",
            json={"model": "TinkMind-1.3B", "input": "hi", "enable_thinking": True, "stream": True},
        ) as resp:
            assert resp.status_code == 200
            sse_events = []
            cur_ev = None
            for ln in resp.iter_lines():
                if ln.startswith("event: "):
                    cur_ev = ln[7:]
                elif ln.startswith("data: "):
                    sse_events.append((cur_ev, json.loads(ln[6:])))

    reasoning_deltas = [d["delta"] for ev, d in sse_events if ev == "response.reasoning_summary_text.delta"]
    assert "".join(reasoning_deltas) == "thinking step<"
    assert reasoning_deltas[-1] == "<"
    completed = [d for ev, d in sse_events if ev == "response.completed"][-1]["response"]
    assert completed["output"][0]["summary"][0]["text"] == "thinking step<"


def test_responses_structured_tool_call_lazy_message_and_input_helpers() -> None:
    """Verify /v1/responses lazy message creation for <think>...<tool_call>, _convert_responses_input, and _format_tools_block."""
    from myllm.serve.openai_api import _convert_responses_input, _format_tools_block

    # 1. _convert_responses_input retains intra-turn `reasoning` items, strips earlier completed-turn `reasoning`,
    #    merges parallel `function_call` / `function_call_output` items, and summarizes `web_search_call` items
    converted = _convert_responses_input(
        [
            {"type": "message", "role": "user", "content": "上一轮问题"},
            {"type": "reasoning", "id": "rs_old", "summary": [{"type": "summary_text", "text": "历史内部思考应剥离"}]},
            {"type": "message", "role": "assistant", "content": "上一轮回答"},
            {"type": "message", "role": "user", "content": "查一下天气"},
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "内部思考"}]},
            {
                "type": "web_search_call",
                "id": "ws_1",
                "action": {"type": "search", "query": "北京天气"},
                "results": [{"title": "北京预报", "snippet": "晴 22°C", "url": "https://weather.example/bj"}],
            },
            {"type": "web_search_call", "id": "ws_empty"},
            {"type": "function_call", "call_id": "call_1", "name": "code_sandbox", "arguments": '{"code":"return 1+1;"}'},
            {"type": "function_call_output", "call_id": "call_1", "output": '{"result":2}'},
        ],
        instructions="Be helpful.",
    )
    assert converted[0] == {"role": "system", "content": "Be helpful."}
    assert not any("历史内部思考应剥离" in m["content"] for m in converted)
    assert any("内部思考" in m["content"] for m in converted)
    ws_msgs = [m for m in converted if "[web_search: 北京天气]" in m["content"]]
    assert len(ws_msgs) == 1 and ws_msgs[0]["role"] == "assistant" and "晴 22°C" in ws_msgs[0]["content"]
    assert len(converted) == 7  # system + old_user + old_asst + cur_user + ws_summary + function_call + function_call_output

    # 1b. Parallel function_call + function_call_output merging & intra-turn reasoning attachment
    par_converted = _convert_responses_input(
        [
            {"type": "message", "role": "user", "content": "对比北京和东京时间并算 6*7"},
            {"type": "reasoning", "id": "rs_p1", "summary": [{"type": "summary_text", "text": "并行调用三项工具"}]},
            {"type": "function_call", "call_id": "c1", "name": "get_current_time", "arguments": '{"timezone":"Asia/Shanghai"}'},
            {"type": "function_call", "call_id": "c2", "name": "code_sandbox", "arguments": '{"code":"return 6*7;"}'},
            {"type": "function_call_output", "call_id": "c1", "output": '{"time":"10:00:00"}'},
            {"type": "function_call_output", "call_id": "c2", "output": '{"result":42}'},
        ],
        instructions=None,
    )
    assert [m["role"] for m in par_converted] == ["user", "assistant", "user"]
    assert par_converted[1]["content"].startswith("<think>\n并行调用三项工具\n</think>\n")
    assert par_converted[1]["content"].count("<tool_call>") == 2
    assert par_converted[2]["content"].count("<tool_response>") == 2
    assert "</tool_response>\n<tool_response>" in par_converted[2]["content"]

    # 1c. Unclosed <think> isolation in parse_structured_output
    from myllm.serve.openai_api import parse_structured_output
    vis_u, reason_u, tc_u = parse_structured_output("<think>\n未闭合的思考内容不应泄露")
    assert vis_u == "" and reason_u == "未闭合的思考内容不应泄露" and tc_u == []
    vis_p, reason_p, _ = parse_structured_output("可见前缀<think>\n截断思考")
    assert vis_p == "可见前缀" and reason_p == "截断思考"

    # 2. _format_tools_block handles {"type": "web_search"} and deduplicates same-name client function override
    block_builtin = _format_tools_block(
        [
            {"type": "web_search"},
            {"type": "function", "name": "calculator", "description": "calc", "parameters": {"type": "object"}},
        ]
    )
    assert '"name": "web_search"' in block_builtin
    assert '"name": "calculator"' in block_builtin

    block_override = _format_tools_block(
        [
            {"type": "web_search"},
            {"type": "function", "name": "web_search", "description": "client override", "parameters": {"type": "object"}},
        ]
    )
    assert block_override.count('"name": "web_search"') == 1
    assert "client override" in block_override

    # 3. /v1/responses SSE <think>...<tool_call> lazy message (no phantom empty message) + <tool_response> stop
    seen_stops: list = []

    class _StubToolResponsesMM:
        def get_status(self):
            return {"loaded": True, "model_name": "TinkMind-1.3B"}

        def get_active_preset_bundle(self):
            return {"profile_key": "TinkMind-1.3B", "presets": {"medium": {"early_exit_threshold": 0.78}}}

        def resolve_inference_params(self, **kw):
            return (
                {
                    "early_exit_threshold": 0.78,
                    "max_new_tokens": 64,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "repetition_penalty": 1.0,
                    "top_k": 0,
                    "no_repeat_ngram_size": 0,
                    "frequency_penalty": 0.0,
                },
                "medium",
            )

        def build_chat_prompt(self, messages, system_prompt=None, enable_thinking=None) -> str:
            return "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"

        def extract_prior_assistant_tokens(self, messages):
            return []

        def stream_generate(self, prompt: str, **kw) -> Iterator[dict]:
            seen_stops.append(kw.get("stop"))
            yield {"type": "delta", "delta": "先思考用计算器</think>\n"}
            yield {"type": "delta", "delta": '<tool_call>\n{"name":"calculator","arguments":{"expression":"6*7"}}\n</tool_call>'}
            yield {
                "type": "done",
                "prompt_tokens": 12,
                "completion_tokens": 9,
                "finish_reason": "stop",
                "avg_exit_steps": 1.5,
                "exit_distribution": [0.5, 0.5],
                "latency_ms": 12.0,
                "tokens_per_sec": 75.0,
                "early_exit_threshold": 0.78,
            }

    app = create_app(config=AppConfig(), model_manager=_StubToolResponsesMM())  # type: ignore[arg-type]
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/responses",
            json={
                "model": "TinkMind-1.3B",
                "input": "6*7=?",
                "tools": [{"type": "function", "name": "calculator", "parameters": {"type": "object"}}],
                "enable_thinking": True,
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            sse_events = []
            cur_ev = None
            for ln in resp.iter_lines():
                if ln.startswith("event: "):
                    cur_ev = ln[7:]
                elif ln.startswith("data: "):
                    sse_events.append((cur_ev, json.loads(ln[6:])))

    assert seen_stops == [["<tool_response>"]]
    added_types = [d["item"]["type"] for ev, d in sse_events if ev == "response.output_item.added"]
    assert added_types == ["reasoning", "function_call"]
    assert not any(ev == "response.output_text.delta" for ev, _ in sse_events)
    fc_done = [d for ev, d in sse_events if ev == "response.function_call_arguments.done"]
    assert len(fc_done) == 1 and fc_done[0]["name"] == "calculator"
    assert json.loads(fc_done[0]["arguments"]) == {"expression": "6*7"}
    completed = [d for ev, d in sse_events if ev == "response.completed"][-1]["response"]
    assert [it["type"] for it in completed["output"]] == ["reasoning", "function_call"]
