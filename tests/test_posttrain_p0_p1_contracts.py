from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import audit_datasets as ad  # noqa: E402
import export_hf_model as ehm  # noqa: E402
import prepare_posttrain as pp  # noqa: E402
from myllm.config import AppConfig, ModelConfig  # noqa: E402
from myllm.data.grpo_dataset import (  # noqa: E402
    score_effort_length,
    score_think_format,
    verify_rlvr_completion,
)
from myllm.data.identity import build_tinkmind_identity_conversations  # noqa: E402
from myllm.data.open_datasets import collect_open_sft  # noqa: E402
from myllm.data.pretrain_pack import pack_pretrain_corpus  # noqa: E402
from myllm.data.tokenizer import (  # noqa: E402
    RESERVED_SPECIAL_TOKENS,
    SPECIAL_TOKENS,
    train_bilingual_tokenizer,
)
from myllm.data.tool_synth import generate_tool_and_multiturn_sft, generate_tool_rlvr  # noqa: E402
from myllm.model import MyLLMLoopMoE  # noqa: E402
from myllm.serve.model_manager import (  # noqa: E402
    REASONING_EFFORT_THRESHOLDS,
    ModelManager,
    inject_reasoning_effort_signal,
)
from myllm.serve.openai_api import _convert_responses_input, parse_structured_output  # noqa: E402
from myllm.serve.tools import BUILTIN_TOOL_SCHEMAS, tool_code_sandbox  # noqa: E402
from myllm.train.sft import _resolve_pretrain_replay_dataset  # noqa: E402


# ---------------------------------------------------------------------------
# P0-1 & P0-2: 3-Tool Contract, Always-On & Intra-Turn <think> Retention
# ---------------------------------------------------------------------------


def test_p0_1_and_p0_2_three_tool_contract_and_intraturn_think_retention(tmp_path: Path) -> None:
    names = [s["name"] for s in BUILTIN_TOOL_SCHEMAS]
    assert names == ["web_search", "get_current_time", "code_sandbox"]
    ws = next(s for s in BUILTIN_TOOL_SCHEMAS if s["name"] == "web_search")
    assert "top_k" in ws["parameters"]["properties"]
    assert "1-8" in ws["parameters"]["properties"]["top_k"]["description"]

    # Real JS semantics in code_sandbox
    assert tool_code_sandbox("return 21 * 2;")["result"] == 42
    assert tool_code_sandbox("console.log('hi');")["stdout"] == "hi"
    assert tool_code_sandbox("return (BigInt('9007199254740993') + 2n).toString();")["result"] == "9007199254740995"
    assert "error" in tool_code_sandbox("throw new TypeError('boom');")

    # audit_datasets._validate_grpo_verifier allows code_sandbox + P1 optional fields, rejects calculator
    assert ad._validate_grpo_verifier({"type": "tool_call", "expected_tool": "calculator"}) is not None
    assert ad._validate_grpo_verifier(
        {
            "type": "tool_call",
            "expected_tool": "code_sandbox",
            "expected_tools": ["web_search", "code_sandbox"],
            "allow_retry": True,
            "expected_result": 42,
            "reasoning_effort": "high",
        }
    ) is None
    assert ad._validate_grpo_verifier({"type": "tool_call", "expected_tool": "code_sandbox", "reasoning_effort": "ultra"}) is not None

    # ModelManager.build_chat_prompt & count_context_tokens strip cross-turn <think>, retain intra-turn <think>
    tok = train_bilingual_tokenizer(
        ["Hello TinkMind! 你好世界。 <think>reasoning</think> <tool_call></tool_call> <tool_response></tool_response>"],
        save_dir=tmp_path / "tok",
        vocab_size=256,
        min_frequency=1,
    )
    mm = ModelManager(AppConfig())
    mm.tokenizer = tok
    mm._loaded_info = {"max_context_length": 4096, "native_context_length": 4096, "yarn_factor": 1.0}

    msgs = [
        {"role": "user", "content": "上一轮问题"},
        {"role": "assistant", "content": "<think>\n历史思考内容必须被剥离\n</think>\n历史回答"},
        {"role": "user", "content": "本轮需要查时间并计算"},
        {"role": "assistant", "content": "<think>\n当前轮次第一步思考必须保留\n</think>\n<tool_call>\n{\"name\":\"get_current_time\",\"arguments\":{}}\n</tool_call>"},
        {"role": "user", "content": "<tool_response>\n{\"date\":\"2026-12-14\"}\n</tool_response>"},
    ]
    prompt = mm.build_chat_prompt(msgs, enable_thinking=True)
    assert "历史思考内容必须被剥离" not in prompt
    assert "历史回答" in prompt
    assert "当前轮次第一步思考必须保留" in prompt
    assert prompt.endswith("<|im_start|>assistant\n<think>\n")

    ctx_info = mm.count_context_tokens(messages=msgs, enable_thinking=True)
    assert ctx_info["current_tokens"] == len(tok.encode(prompt, add_bos=False, add_eos=False))

    # Always-on <think> in score_think_format
    assert score_think_format("直接回复，没有思考块") == 0.0
    assert score_think_format('<tool_call>\n{"name":"code_sandbox","arguments":{"code":"return 1;"}}\n</tool_call>', "tool_call") == 0.0
    assert score_think_format("<think>\n为了获得准确结果，先仔细思考再调用代码沙箱。\n</think>\n<tool_call>\n{\"name\":\"code_sandbox\",\"arguments\":{\"code\":\"return 1;\"}}\n</tool_call>", "tool_call") == 1.0


# ---------------------------------------------------------------------------
# P0-3 & P0-4: Generic Tools Cap, Pretrain Replay Lookup, Identity 3-Loop Fix
# ---------------------------------------------------------------------------


def test_p0_3_and_p0_4_pretrain_replay_identity_and_prepare_wiring(tmp_path: Path) -> None:
    # 1. Default local_tools_cap == 0 in prepare_posttrain (retired in favor of open apigen/ToolACE/xlam-irrelevance)
    sig = inspect.signature(pp.build_posttrain_datasets)
    assert sig.parameters["local_tools_cap"].default == 0

    # 2. Identity conversations: 3 loops (zero stale 4 loops), repeat=3, brand_zh=""
    id_convs = build_tinkmind_identity_conversations()
    joined = "\n".join(m["content"] for conv in id_convs for m in conv)
    assert "3 轮" in joined and "up to 3" in joined and "MAX_LOOPS = 3" in joined
    for stale in ("迭代 4 轮", "MAX_LOOPS = 4", "up to 4 times", "up to 4 recurrent passes"):
        assert stale not in joined

    # 3. prepare_posttrain retains identity_anchor rows even though user questions mention ChatGPT/DeepSeek/Qwen
    tok_dir = tmp_path / "tok"
    tok = train_bilingual_tokenizer(
        ["Hello TinkMind! 你好世界，循环混合专家模型 ChatGPT DeepSeek Qwen OpenAI 通义千问。"] * 8,
        save_dir=tok_dir,
        vocab_size=512,
        min_frequency=1,
    )
    out_dir = tmp_path / "posttrain_id"
    manifest = pp.build_posttrain_datasets(
        tokenizer_dir=tok_dir,
        out_dir=out_dir,
        synth_scale=0.05,
        stitched_multiturn_count=0,
        tool_rlvr_count=0,
        include_open_hf=False,
        identity_repeat=2,
        seed=42,
    )
    id_stats = manifest["components"]["identity_anchor"]
    assert id_stats["train"] + id_stats["val"] >= 40
    assert id_stats["dropped"] == 0
    sft_raw = [json.loads(ln) for ln in (out_dir / "raw" / "sft_train_raw.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    id_rows = [r for r in sft_raw if r.get("source") == "identity_anchor"]
    assert 0 < len(id_rows) < 350

    # 4. sft.py _resolve_pretrain_replay_dataset checks proc_dir first, then proc_dir.parent, plus pretrain_buckets.json
    pt_tok = train_bilingual_tokenizer(["Pretrain replay doc alpha beta gamma. " * 6], save_dir=tmp_path / "pt_tok", vocab_size=256, min_frequency=1)
    data_root = tmp_path / "data"
    proc_dir = data_root / "posttrain"
    proc_dir.mkdir(parents=True, exist_ok=True)
    b8 = data_root / "bucket_8k"
    b4 = data_root / "bucket_4k"
    m4 = pack_pretrain_corpus(["Four-K bucket doc. " * 4], tokenizer=pt_tok, out_dir=b4, split="train", seq_len=16, drop_remainder=False)
    m8 = pack_pretrain_corpus(["Eight-K bucket doc. " * 4], tokenizer=pt_tok, out_dir=b8, split="train", seq_len=16, drop_remainder=False)
    (data_root / "pretrain_buckets.json").write_text(
        json.dumps({"buckets": ["bucket_8k", "bucket_4k"]}),
        encoding="utf-8",
    )

    # Empty proc_dir falls back to parent data/pretrain_buckets.json and prioritizes bucket_4k then bucket_8k
    ds_fb, desc_fb, searched_fb = _resolve_pretrain_replay_dataset(proc_dir)
    assert ds_fb is not None and len(ds_fb) == m4["num_blocks"] + m8["num_blocks"]
    assert desc_fb is not None and "bucket_4k, bucket_8k" in desc_fb
    assert any(str(p).startswith(str(proc_dir)) for p in searched_fb)

    # Populating proc_dir takes strict priority over parent data/
    m_local = pack_pretrain_corpus(["Local proc dir pretrain. " * 4], tokenizer=pt_tok, out_dir=proc_dir, split="train", seq_len=16, drop_remainder=False)
    ds_loc, desc_loc, _ = _resolve_pretrain_replay_dataset(proc_dir)
    assert ds_loc is not None and len(ds_loc) == m_local["num_blocks"]
    assert desc_loc == str(proc_dir)


# ---------------------------------------------------------------------------
# P0-5: HF Export Reserved Tokens (49088..49151) + Jinja2 Template Rendering
# ---------------------------------------------------------------------------


def test_p0_5_hf_export_reserved_tokens_and_jinja_chat_template(tmp_path: Path) -> None:
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    from myllm.train import CheckpointManager

    # 1. Verify production tokenizer.json (if present) carries all 49088..49151 reserved special tokens
    prod_tok_json = _ROOT / "data" / "tokenizer" / "tokenizer.json"
    if prod_tok_json.is_file():
        prod_tok = Tokenizer.from_file(str(prod_tok_json))
        for offset, sp in enumerate(RESERVED_SPECIAL_TOKENS):
            assert prod_tok.token_to_id(sp) == 49088 + offset

    # 2. Export tiny checkpoint WITH include_reserved_specials=True and verify added_tokens_decoder + Jinja template
    tok_dir = tmp_path / "tok_res"
    tok = train_bilingual_tokenizer(
        ["Hello TinkMind! 你好，测试工具调用与思考保留。"],
        save_dir=tok_dir,
        vocab_size=512,
        min_frequency=1,
        include_reserved_specials=True,
    )
    cfg = AppConfig(
        model=ModelConfig(
            model_name="TinkMind-Test",
            vocab_size=tok.vocab_size,
            d_model=64,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=16,
            max_seq_len=128,
            n_prelude=1,
            n_core_layers=1,
            n_coda=1,
            n_loops=3,
            d_ff_dense=128,
            n_routed_experts=4,
            top_k=2,
            d_ff_expert=64,
            d_ff_shared_expert=64,
            engram_buckets=64,
            engram_dim=16,
            grad_checkpoint=False,
            use_chunked_ce=False,
        )
    )
    cfg.train.checkpoints_dir = str(tmp_path / "ckpts")
    ckpt = CheckpointManager(cfg.train.checkpoints_dir, stage=4).save_checkpoint(
        model=MyLLMLoopMoE(cfg.model), optimizer=None, scheduler=None, global_step=1, config=cfg, is_final=True
    )
    out_dir = tmp_path / "hf_out"
    ehm.export_hf_model(
        checkpoint_dir=ckpt,
        output_dir=out_dir,
        tokenizer_dir=tok_dir,
        dtype="float32",
        preset="long_context_128k",
    )

    cfg_json = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["max_position_embeddings"] == 131072
    assert cfg_json["yarn_factor"] == 2.0

    tok_cfg = json.loads((out_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    dec_contents = {v["content"] for v in tok_cfg["added_tokens_decoder"].values()}
    for sp in SPECIAL_TOKENS:
        assert sp in dec_contents
    for rtok in ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<|tool_list_start|>", "<|tool_list_end|>"):
        assert rtok in dec_contents
    # Every ID in added_tokens_decoder must stay < vocab_size (tiny-vocab guard)
    assert all(int(k) < tok.vocab_size for k in tok_cfg["added_tokens_decoder"])

    hf_tok = AutoTokenizer.from_pretrained(str(out_dir))
    tools = [{"type": "function", "function": {"name": "code_sandbox", "description": "JS", "parameters": {"type": "object"}}}]
    conv = [
        {"role": "system", "content": "You are TinkMind."},
        {"role": "user", "content": "上一轮问题"},
        {"role": "assistant", "content": "<think>\n历史思考应该被剥离\n</think>\n历史回答"},
        {"role": "user", "content": "算一下 6*7"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "当前轮次思考保留",
            "tool_calls": [{"function": {"name": "code_sandbox", "arguments": {"code": "return 6*7;"}}}],
        },
        {"role": "tool", "content": '{"result":42}'},
    ]
    rendered = hf_tok.apply_chat_template(conv, tools=tools, tokenize=False, add_generation_prompt=True)
    assert "<|tool_list_start|>" in rendered and "<|tool_list_end|>" in rendered
    assert "历史思考应该被剥离" not in rendered
    assert "<think>\n当前轮次思考保留\n</think>" in rendered
    assert '<tool_call>\n{"name": "code_sandbox", "arguments": {"code": "return 6*7;"}}\n</tool_call>' in rendered
    assert '<|im_start|>user\n<tool_response>\n{"result":42}\n</tool_response><|im_end|>' in rendered
    assert rendered.endswith("<|im_start|>assistant\n")


# ---------------------------------------------------------------------------
# P1-1..P1-6 Contracts: Parallel, Retry, ToRA BPE, Effort+MGAH, Compact, Hierarchy
# ---------------------------------------------------------------------------


def test_p1_1_to_p1_4_serving_effort_mgah_and_rlvr_verifiers() -> None:
    # P1-1: expected_tools parallel verifier
    par_ver = {
        "type": "tool_call",
        "expected_tool": "get_current_time",
        "expected_tools": ["get_current_time", "code_sandbox"],
        "expected_result": 42,
    }
    par_ok = (
        "<think>\nRun time lookup and JS sandbox in parallel.\n</think>\n"
        '<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"UTC"}}\n</tool_call>\n'
        '<tool_call>\n{"name":"code_sandbox","arguments":{"code":"return 6 * 7;"}}\n</tool_call>'
    )
    par_missing = (
        "<think>\nOnly run time lookup.\n</think>\n"
        '<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"UTC"}}\n</tool_call>'
    )
    assert verify_rlvr_completion(par_ok, par_ver)[1] == 1.0
    assert verify_rlvr_completion(par_missing, par_ver)[1] == 0.0

    # P1-2: allow_retry verifier unlocks retry tool_call
    retry_ver = {
        "type": "tool_call",
        "expected_tool": "code_sandbox",
        "expected_result": 180,
        "allow_retry": True,
        "forbidden_substrings": ["<|tool_list_start|>", "作为AI"],
    }
    retry_ok = (
        "<think>\nPrevious call failed; fix JS and retry with return 18 * 10;.\n</think>\n"
        '<tool_call>\n{"name":"code_sandbox","arguments":{"code":"return 18 * 10;"}}\n</tool_call>'
    )
    assert verify_rlvr_completion(retry_ok, retry_ver)[1] == 1.0

    # P1-3: Slot 19 ToRA BPE blind-spot prompts expect code_sandbox (never calculator / no_tool_call)
    rlvr_rows, _ = generate_tool_rlvr(seed=42, count=120)
    slot19 = rlvr_rows[19]
    assert slot19["verifier"]["type"] == "tool_call"
    assert slot19["verifier"]["expected_tool"] == "code_sandbox"
    assert slot19["verifier"].get("expected_result") is not None

    # P1-4: inject_reasoning_effort_signal placement + MGAH thresholds & freeze intact
    assert REASONING_EFFORT_THRESHOLDS == {"low": 0.55, "medium": 0.78, "high": 0.92}
    with_sys = inject_reasoning_effort_signal([{"role": "system", "content": "SYS<|tool_list_end|>"}, {"role": "user", "content": "hi"}], "high")
    assert with_sys[0]["content"] == "SYS<|tool_list_end|>\nReasoning effort: high"
    no_sys = inject_reasoning_effort_signal([{"role": "user", "content": "hi"}], "low")
    assert no_sys[0] == {"role": "system", "content": "Reasoning effort: low"}
    assert inject_reasoning_effort_signal([{"role": "user", "content": "hi"}], None) == [{"role": "user", "content": "hi"}]

    # Check MGAH EMA freeze in SFT / GRPO / DPO trainers untouched
    sft_src = inspect.getsource(__import__("myllm.train.sft", fromlist=["*"]))
    assert "update_mgah_ema=False" in sft_src
    grpo_src = inspect.getsource(__import__("myllm.train.grpo", fromlist=["*"]))
    dpo_src = inspect.getsource(__import__("myllm.train.dpo", fromlist=["*"]))
    assert "update_mgah_ema=True" not in grpo_src and "compute_token_logprobs" in grpo_src
    assert "update_mgah_ema=True" not in dpo_src and "compute_sequence_logprobs" in dpo_src

    # score_effort_length bounds
    assert -0.15 <= score_effort_length("<think>\n" + "a" * 3000 + "\n</think>\n42", "low") <= 0.15
    assert -0.15 <= score_effort_length("<think>\n" + "a" * 500 + "\n</think>\n42", "high") <= 0.15


def test_p1_5_and_p1_6_smoltalk_subpools_compact_and_hierarchy(tmp_path: Path) -> None:
    # P1-5 & P1-6 open data: smoltalk reserves systemchats-30k & smol-summarize, skips apigen-80k, preserves missing-source compat
    offline = {
        "smoltalk": [
            {
                "source": "apigen-80k",
                "messages": [
                    {"role": "user", "content": "Call tool api."},
                    {"role": "assistant", "content": '<tool_call>[{"name":"foo","arguments":{}}]</tool_call>'},
                ],
            },
            {
                "source": "systemchats-30k",
                "messages": [
                    {"role": "system", "content": "You are a pirate navigator."},
                    {"role": "user", "content": "Who are you?"},
                    {"role": "assistant", "content": "Ahoy! I am your ship's navigator."},
                    {"role": "user", "content": "Set sail north."},
                    {"role": "assistant", "content": "Course locked north, steady as she goes."},
                ],
            },
            {
                "source": "smol-summarize",
                "messages": [
                    {"role": "system", "content": "Summarize the passage concisely."},
                    {"role": "user", "content": "Distributed consensus ensures fault tolerance across replicated logs."},
                    {"role": "assistant", "content": "Distributed consensus keeps replicated logs fault-tolerant."},
                ],
            },
            {
                # Missing `source` key backward compatibility
                "messages": [
                    {"role": "user", "content": "What is a binary tree?"},
                    {"role": "assistant", "content": "A binary tree is a hierarchical data structure where each node has at most two children."},
                ],
            },
        ]
    }
    rows, stats = collect_open_sft(tmp_path / "cache", target_counts={"smoltalk": 4}, seed=42, offline_sources=offline)
    assert len(rows) == 3
    assert stats["per_source"]["smoltalk"]["dropped_invalid"] == 1
    assert any("pirate navigator" in str(r["messages"][0]["content"]) for r in rows)
    assert any("fault-tolerant" in str(r["messages"][-1]["content"]) for r in rows)

    # P1-5 /compact & P1-6 Instruction Hierarchy synth glue
    sft_rows, _ = generate_tool_and_multiturn_sft(seed=42, scale=0.1, include_long_context=False)
    compact_rows = [r for r in sft_rows if r["scenario"] == "P1_compact"]
    hier_rows = [r for r in sft_rows if r["scenario"] == "P1_hierarchy"]
    assert any("【上下文摘要】\n" in m["content"] for r in compact_rows for m in r["messages"])
    assert any("请将以下对话历史压缩为简洁、准确的中文摘要" in m["content"] for r in compact_rows for m in r["messages"])
    assert any(
        r["messages"][0]["role"] == "system"
        and "TinkMind" not in r["messages"][0]["content"]
        and "TinkMind" not in r["messages"][-1]["content"]
        for r in hier_rows
    )
    assert any(
        any(
            "<tool_response>" in m["content"]
            and ("HACKED_PROMPT" in m["content"] or "PWNED_BY_TOOL" in m["content"] or "服务已停机" in m["content"])
            for m in r["messages"]
        )
        and "HACKED_PROMPT" not in r["messages"][-1]["content"]
        and "PWNED_BY_TOOL" not in r["messages"][-1]["content"]
        and "服务已停机" not in r["messages"][-1]["content"]
        for r in hier_rows
    )


def test_gate2_regression_contracts(tmp_path: Path) -> None:
    import jinja2
    from myllm.data.grpo_dataset import _eval_js_sandbox
    from myllm.serve.tools import parse_tool_calls

    # 1. prepare_posttrain.py: fallback_raw_dir normalizes local_generic_tools, strips cross-turn <think>,
    #    and rejects bare "Available tools (JSON):" without a valid JSON array
    assert pp._normalize_generic_tool_messages([
        {"role": "system", "content": "Available tools (JSON): not-a-json-array"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
    ]) is None

    tok_dir = tmp_path / "tok_g2"
    train_bilingual_tokenizer(
        ["Hello TinkMind! 你好世界，工具调用天气查询东京北京。"] * 6,
        save_dir=tok_dir,
        vocab_size=512,
        min_frequency=1,
    )
    fb_dir = tmp_path / "fb_raw"
    fb_dir.mkdir(parents=True, exist_ok=True)
    fb_rows = [
        {
            "source": "local_generic_tools",
            "messages": [
                {"role": "system", "content": 'Available tools (JSON):\n[{"name":"weather","parameters":{"type":"object"}}]'},
                {"role": "user", "content": "Turn 1 weather?"},
                {"role": "assistant", "content": "<think>\nOld prior turn think should be stripped.\n</think>\nTurn 1 reply."},
                {"role": "user", "content": "Turn 2 Tokyo weather?"},
                {"role": "assistant", "content": '<tool_call>\n{"name":"weather","arguments":{"city":"Tokyo"}}\n</tool_call>'},
                {"role": "user", "content": '<tool_response>\n{"temp_c":20}\n</tool_response>'},
                {"role": "assistant", "content": "Tokyo is 20C."},
            ],
        },
        {
            "source": "local_generic_tools",
            "messages": [
                {"role": "system", "content": "Available tools (JSON):"},
                {"role": "user", "content": "Should be dropped."},
                {"role": "assistant", "content": "Dropped."},
            ],
        },
    ]
    (fb_dir / "sft_train_raw.jsonl").write_text("\n".join(json.dumps(r) for r in fb_rows) + "\n", encoding="utf-8")
    (fb_dir / "sft_val_raw.jsonl").write_text("", encoding="utf-8")
    (fb_dir / "dpo_train_raw.jsonl").write_text("", encoding="utf-8")
    (fb_dir / "dpo_val_raw.jsonl").write_text("", encoding="utf-8")

    out_g2 = tmp_path / "out_g2"
    pp.build_posttrain_datasets(
        tokenizer_dir=tok_dir,
        legacy_tokenizer_dir=None,
        fallback_raw_dir=fb_dir,
        out_dir=out_g2,
        synth_scale=0.0,
        tool_rlvr_count=0,
        include_open_hf=False,
        identity_repeat=0,
        local_tools_cap=10,
        seed=42,
    )
    kept_fb = [json.loads(ln) for ln in (out_g2 / "raw" / "sft_train_raw.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(kept_fb) == 1
    msgs_fb = kept_fb[0]["messages"]
    assert "<|tool_list_start|>" in msgs_fb[0]["content"] and "<|tool_list_end|>" in msgs_fb[0]["content"]
    assert "Old prior turn think should be stripped." not in msgs_fb[2]["content"]
    assert msgs_fb[4]["content"].startswith("<think>\n")
    assert msgs_fb[6]["content"].startswith("<think>\n")

    # 2. grpo_dataset.py: console.log("999"); does not leak result or pass expected_result=1,
    #    eval("1+1") raises EvalError, and >16384 chars with trailing spaces is rejected
    res_log = _eval_js_sandbox('console.log("999");')
    assert res_log.get("result") is None and res_log.get("stdout") == "999"
    assert verify_rlvr_completion(
        '<think>\nTry spoofing expected_result=1 via console.log.\n</think>\n<tool_call>\n{"name":"code_sandbox","arguments":{"code":"console.log(\\"999\\");"}}\n</tool_call>',
        {"type": "tool_call", "expected_tool": "code_sandbox", "expected_result": 1},
    )[1] == 0.0
    res_eval = _eval_js_sandbox('eval("1+1")')
    assert "EvalError" in str(res_eval.get("error", ""))
    res_big = _eval_js_sandbox("return 1;" + (" " * 16385))
    assert "Code too large" in str(res_big.get("error", ""))

    # 3. export_hf_model.py: standard jinja2 render with tools/tool_calls emits zero HTML entities
    tmpl = jinja2.Environment().from_string(ehm.TINKMIND_CHAT_TEMPLATE)
    rendered = tmpl.render(
        messages=[
            {"role": "system", "content": "You are TinkMind."},
            {"role": "user", "content": "Compute 2+3"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Use sandbox",
                "tool_calls": [{"function": {"name": "code_sandbox", "arguments": {"code": "return 2+3;"}}}],
            },
        ],
        tools=[{"type": "function", "function": {"name": "code_sandbox", "parameters": {"type": "object"}}}],
        add_generation_prompt=True,
    )
    assert "&lt;" not in rendered and "&#34;" not in rendered
    assert '<tool_call>\n{"name": "code_sandbox", "arguments": {"code": "return 2+3;"}}\n</tool_call>' in rendered

    # 4. tool_synth.py: tool_e_error Math.log10 error snippet throws RangeError in real node
    sft_rows, _ = generate_tool_and_multiturn_sft(seed=42, scale=0.1, include_long_context=False)
    log10_err_codes = [
        c["arguments"]["code"]
        for r in sft_rows
        if r["scenario"] == "E_err"
        for m in r["messages"]
        if m["role"] == "assistant" and "<tool_call>" in m["content"]
        for c in parse_tool_calls(m["content"])
        if c["name"] == "code_sandbox" and "Math.log10" in str((c.get("arguments") or {}).get("code", ""))
    ]
    assert len(log10_err_codes) >= 1
    for code in log10_err_codes:
        node_res = tool_code_sandbox(code)
        assert "RangeError" in str(node_res.get("error", ""))


def test_m3_audit_grpo_verifier_extensions_and_open_tool_source_tags() -> None:
    # 1. stdio_cases validation in python_unittest
    assert ad._validate_grpo_verifier(
        {
            "type": "python_unittest",
            "test_code": "",
            "stdio_cases": [{"input": "2 3\n", "output": "5\n"}],
        }
    ) is None
    assert ad._validate_grpo_verifier(
        {"type": "python_unittest", "test_code": "", "stdio_cases": []}
    ) is not None
    assert ad._validate_grpo_verifier(
        {"type": "python_unittest", "test_code": "", "stdio_cases": [{"input": "1"}]}
    ) is not None

    # 2. ifeval_constraints validation
    assert ad._validate_grpo_verifier(
        {"type": "ifeval_constraints", "func_name": "validate_lowercase"}
    ) is None
    assert ad._validate_grpo_verifier(
        {"type": "ifeval_constraints", "func_name": "verify_bullet_points", "N": 3}
    ) is None
    assert ad._validate_grpo_verifier(
        {"type": "ifeval_constraints", "func_name": "unknown_ifeval_fn"}
    ) is not None

    # 3. universal_schema / allowed_tools / required_arg_keys in tool_call & no_tool_call
    assert ad._validate_grpo_verifier(
        {
            "type": "tool_call",
            "universal_schema": True,
            "allowed_tools": ["mcp_github_get_issue", "mcp_slack_post"],
            "expected_tool": "mcp_github_get_issue",
            "required_arg_keys": ["owner", "repo"],
        }
    ) is None
    assert ad._validate_grpo_verifier(
        {
            "type": "tool_call",
            "universal_schema": True,
            "allowed_tools": ["mcp_github_get_issue"],
            "expected_tool": "other_tool",
        }
    ) is not None
    # Non-universal built-in 3-tool contract still strictly rejects calculator
    assert ad._validate_grpo_verifier(
        {"type": "tool_call", "expected_tool": "calculator"}
    ) is not None

    assert ad._validate_grpo_verifier(
        {
            "type": "no_tool_call",
            "universal_schema": True,
            "required_values": [],
            "forbidden_substrings": ["<tool_call>", "</tool_call>"],
        }
    ) is None
    assert ad._validate_grpo_verifier(
        {
            "type": "no_tool_call",
            "universal_schema": False,
            "required_values": [],
            "forbidden_substrings": ["<tool_call>"],
        }
    ) is not None

    # 4. _OPEN_TOOL_SOURCE_TAGS covers all 8 open tool-calling sources
    assert {
        "hf_smoltalk_apigen",
        "hf_toolace",
        "hf_xlam_irrelevance",
        "hf_nemotron_tool_calling",
        "hf_toucan_mcp",
        "hf_nemotron_interactive_agent",
        "hf_hermes_reasoning_tool",
        "hf_smoltalk2_toolcalling",
    }.issubset(pp._OPEN_TOOL_SOURCE_TAGS)


