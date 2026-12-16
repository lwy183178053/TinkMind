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
import prepare_posttrain as pp  # noqa: E402
import push_stage_datasets_hf as stage_hf  # noqa: E402
from myllm.config import AppConfig, DataConfig, ModelConfig, load_config  # noqa: E402
from myllm.data.corpus_hygiene import has_refusal_slop, is_clean_posttrain_record  # noqa: E402
from myllm.data.dpo_dataset import DPODataset, tokenize_dpo_pair  # noqa: E402
from myllm.data.open_datasets import (  # noqa: E402
    _extract_infinity_instruct_zh_messages,
    _extract_smoltalk_apigen_messages,
    _extract_toolace_messages,
    _extract_xlam_irrelevance_messages,
    _parse_toolace_call_list,
    collect_grpo_rlvr,
    collect_open_dpo,
    collect_open_sft,
)
from myllm.data.sft_dataset import tokenize_sft_messages  # noqa: E402
from myllm.data.tokenizer import train_bilingual_tokenizer  # noqa: E402
from myllm.model import MyLLMLoopMoE  # noqa: E402
from myllm.serve.tools import parse_tool_calls  # noqa: E402
from myllm.train import CheckpointManager  # noqa: E402


# ---------------------------------------------------------------------------
# Optimization 1: Open Function-Calling Replacement (apigen-80k + ToolACE + xlam-irrelevance)
# ---------------------------------------------------------------------------


def test_opt1_open_function_calling_extractors_and_zero_legacy_tools(tmp_path: Path) -> None:
    # 1. Budget parity: 1200 apigen + 1200 toolace + 600 xlam = 3000 (1:1 replacement for old local_generic_tools)
    sft_t = pp.DEFAULT_POSTTRAIN_OPEN_SFT_TARGETS
    assert sft_t["smoltalk_apigen"] + sft_t["toolace"] + sft_t["xlam_irrelevance"] == 3000
    sig = inspect.signature(pp.build_posttrain_datasets)
    assert sig.parameters["local_tools_cap"].default == 0

    # 2. smoltalk_apigen: OpenAI wrapper schema + parallel tool calls + irrelevance reply + unknown tool rejection
    apigen_parallel = {
        "source": "apigen-80k",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You have access to the following tools:\n"
                    '<tools>[{"type":"function","function":{"name":"get_user","description":"Fetch user info","parameters":{"type":"object","properties":{"uid":{"type":"string"}},"required":["uid"]}}}]</tools>'
                ),
            },
            {"role": "user", "content": "Fetch profiles for u1 and u2."},
            {
                "role": "assistant",
                "content": '<tool_call>[{"name":"get_user","arguments":{"uid":"u1"}},{"name":"get_user","arguments":{"uid":"u2"}}]</tool_call>',
            },
        ],
    }
    apigen_irrel = {
        "source": "apigen-80k",
        "messages": [
            {
                "role": "system",
                "content": 'Tools:\n<tools>[{"name":"get_weather","description":"Weather lookup","parameters":{"city":{"type":"str"}}}]</tools>',
            },
            {"role": "user", "content": "Book a flight to Mars."},
            {"role": "assistant", "content": "The query cannot be answered with the provided tools."},
        ],
    }
    apigen_unknown_tool = {
        "source": "apigen-80k",
        "messages": [
            {
                "role": "system",
                "content": '<tools>[{"name":"get_weather","description":"Weather","parameters":{}}]</tools>',
            },
            {"role": "user", "content": "Call nonexistent tool."},
            {"role": "assistant", "content": '<tool_call>[{"name":"hack_db","arguments":{}}]</tool_call>'},
        ],
    }
    msgs_par = _extract_smoltalk_apigen_messages(apigen_parallel)
    assert msgs_par is not None
    assert "<|tool_list_start|>" in msgs_par[0]["content"] and "<|tool_list_end|>" in msgs_par[0]["content"]
    assert "<tools>" not in msgs_par[0]["content"]
    calls = parse_tool_calls(msgs_par[-1]["content"])
    assert len(calls) == 2 and [c["arguments"]["uid"] for c in calls] == ["u1", "u2"]
    assert _extract_smoltalk_apigen_messages(apigen_irrel) is not None
    assert _extract_smoltalk_apigen_messages(apigen_unknown_tool) is None

    # 3. ToolACE: multi-turn call with space/dot name + nested dict/list + tool role -> <tool_response>, reject exotic => syntax
    toolace_good = {
        "system": (
            "Here is a list of functions in JSON format that you can invoke:\n"
            '[{"name": "Market Trends API", "description": "Get trends", "parameters": {"type": "dict", "properties": {"country": {"type": "string"}, "filters": {"type": "list"}}}},'
            ' {"name": "Quote.Lookup", "description": "Get quote", "parameters": {"type": "dict", "properties": {"symbol": {"type": "string"}}}}].\n'
            "Put it in the format of [func1(params_name=params_value)]"
        ),
        "conversations": [
            {"from": "user", "value": "Check US market trends and AAPL quote."},
            {
                "from": "assistant",
                "value": '[Market Trends API(country="us", filters=["TECH", "ENERGY"]), Quote.Lookup(symbol="AAPL")]',
            },
            {"from": "tool", "value": '[{"name":"Market Trends API","results":{"sp500":5200}},{"name":"Quote.Lookup","results":{"price":215}}]'},
            {"from": "assistant", "value": "US S&P 500 is at 5,200 and AAPL is trading at $215."},
        ],
    }
    toolace_exotic = {
        "system": (
            "Here is a list of functions in JSON format that you can invoke:\n"
            '[{"name": "getCases", "description": "Cases", "parameters": {}}]'
        ),
        "conversations": [
            {"from": "user", "value": "Check cases."},
            {"from": "assistant", "value": '[getCases=>[location|"LA";year|2021]]'},
        ],
    }
    ta_msgs = _extract_toolace_messages(toolace_good)
    assert ta_msgs is not None
    assert "<|tool_list_start|>" in ta_msgs[0]["content"]
    ta_calls = parse_tool_calls(ta_msgs[2]["content"])
    assert len(ta_calls) == 2
    assert ta_calls[0] == {"name": "Market Trends API", "arguments": {"country": "us", "filters": ["TECH", "ENERGY"]}}
    assert ta_calls[1] == {"name": "Quote.Lookup", "arguments": {"symbol": "AAPL"}}
    assert ta_msgs[3]["role"] == "user" and ta_msgs[3]["content"].startswith("<tool_response>\n")
    assert _extract_toolace_messages(toolace_exotic) is None

    # 4. xlam_irrelevance: grounded no-tool-call reply, zero refusal slop, zero <tool_call>, rejects non-empty answers
    xlam_good = {
        "query": "What is the CO2 footprint of 500kWh wind energy in Europe?",
        "tools": json.dumps([
            {"name": "get_recipe", "description": "Get cooking recipe", "parameters": {"dish": {"type": "str"}}},
            {"name": "stock_split_history", "description": "Stock splits", "parameters": {"ticker": {"type": "str"}}},
        ]),
        "answers": "[]",
    }
    xlam_non_empty = dict(xlam_good, answers='[{"name":"get_recipe","arguments":{"dish":"pasta"}}]')
    xl_msgs = _extract_xlam_irrelevance_messages(xlam_good)
    assert xl_msgs is not None
    assert "<|tool_list_start|>" in xl_msgs[0]["content"]
    assert "<tool_call>" not in xl_msgs[-1]["content"]
    assert "get_recipe" in xl_msgs[-1]["content"]
    assert not has_refusal_slop(xl_msgs[-1]["content"])[0]
    assert is_clean_posttrain_record(stage="sft", record={"source": "hf_xlam_irrelevance", "messages": xl_msgs})[0]
    assert _extract_xlam_irrelevance_messages(xlam_non_empty) is None

    # 5. End-to-end collect_open_sft + prepare_posttrain: open tools survive allow_tool_call=True AND local_tools_cap=0 drops BOTH train & val legacy rows
    tok_dir = tmp_path / "tok"
    train_bilingual_tokenizer(
        ["Hello TinkMind! 你好世界，工具调用函数参数。 <tool_call></tool_call> <tool_response></tool_response> <|tool_list_start|><|tool_list_end|>"] * 6,
        save_dir=tok_dir,
        vocab_size=512,
        min_frequency=1,
    )
    fb_dir = tmp_path / "fb_raw"
    fb_dir.mkdir()
    legacy_tool_row = {
        "source": "local_generic_tools",
        "messages": [
            {"role": "system", "content": 'Available tools (JSON):\n[{"name":"weather","parameters":{"type":"object"}}]'},
            {"role": "user", "content": "Weather in Beijing?"},
            {"role": "assistant", "content": '<tool_call>\n{"name":"weather","arguments":{"city":"Beijing"}}\n</tool_call>'},
        ],
    }
    (fb_dir / "sft_train_raw.jsonl").write_text(json.dumps(legacy_tool_row) + "\n", encoding="utf-8")
    (fb_dir / "sft_val_raw.jsonl").write_text(json.dumps(legacy_tool_row) + "\n", encoding="utf-8")
    (fb_dir / "dpo_train_raw.jsonl").write_text("", encoding="utf-8")
    (fb_dir / "dpo_val_raw.jsonl").write_text("", encoding="utf-8")

    out_dir = tmp_path / "pt_out"
    manifest = pp.build_posttrain_datasets(
        tokenizer_dir=tok_dir,
        legacy_tokenizer_dir=None,
        fallback_raw_dir=fb_dir,
        out_dir=out_dir,
        synth_scale=0.0,
        tool_rlvr_count=0,
        include_open_hf=False,
        identity_repeat=0,
        offline_open_sft={
            "smoltalk_apigen": [apigen_parallel, apigen_irrel, apigen_unknown_tool],
            "toolace": [toolace_good, toolace_exotic],
            "xlam_irrelevance": [xlam_good, xlam_non_empty],
        },
        seed=42,
    )
    assert "local_generic_tools" not in manifest["sft_sources_train"]
    assert "local_generic_tools" not in manifest["sft_sources_val"]
    all_open_sources = set(manifest["sft_sources_train"]) | set(manifest["sft_sources_val"])
    assert {"hf_smoltalk_apigen", "hf_toolace", "hf_xlam_irrelevance"}.issubset(all_open_sources)
    assert manifest["bad_align"] == 0


# ---------------------------------------------------------------------------
# Optimization 2: RM-curated Chinese BAAI/Infinity-Instruct replacing 10K legacy local_general_sft
# ---------------------------------------------------------------------------


def test_opt2_infinity_instruct_zh_curated_replacement(tmp_path: Path) -> None:
    sig = inspect.signature(pp.build_posttrain_datasets)
    assert sig.parameters["local_general_sft_cap"].default == 0
    assert sig.parameters["local_general_dpo_cap"].default == 0
    assert sig.parameters["local_search_agent_cap"].default == 2500
    assert pp.DEFAULT_POSTTRAIN_OPEN_SFT_TARGETS["infinity_instruct_zh"] == 18000

    good_zh_multi = {
        "langdetect": "zh-cn",
        "reward": 8.5,
        "conversations": [
            {"from": "human", "value": "请详细说明分布式系统中 Raft 共识算法的领导者选举机制是如何工作的？"},
            {"from": "gpt", "value": "Raft 将节点分为领导者、跟随者和候选人三种状态。当跟随者在随机选举超时时间内未收到领导者心跳时，会递增任期号转为候选人并向其他节点发起 RequestVote 投票请求，获得超过半数选票即当选新领导者。"},
            {"from": "human", "value": "如果同一任期内发生选票平分怎么办？"},
            {"from": "gpt", "value": "如果出现选票平分，该任期内没有节点能获得多数票，所有候选人会等待各自重新生成的随机选举超时时间后再开启新一轮任期投票，从而迅速打破平局。"},
        ],
    }
    low_reward_zh = {
        "langdetect": "zh-cn",
        "reward": -3.2,
        "conversations": [
            {"from": "human", "value": "解释一下什么是哈希表冲突以及常见处理方式？"},
            {"from": "gpt", "value": "哈希表冲突就是两个不同的键经过哈希函数映射到了同一个槽位，常见方法有拉链法和开放寻址法两种。"},
        ],
    }
    en_row = {
        "langdetect": "en",
        "reward": 12.0,
        "conversations": [
            {"from": "human", "value": "Explain how B+ trees optimize disk I/O in relational databases."},
            {"from": "gpt", "value": "B+ trees store all payload pointers in linked leaf nodes and keep internal nodes compact with high fanout, minimizing tree height and disk seeks."},
        ],
    }
    short_zh = {
        "langdetect": "zh-cn",
        "reward": 9.0,
        "conversations": [
            {"from": "human", "value": "你好"},
            {"from": "gpt", "value": "你好，请问有什么需要帮忙？"},
        ],
    }

    assert _extract_infinity_instruct_zh_messages(good_zh_multi) is not None
    assert _extract_infinity_instruct_zh_messages(low_reward_zh) is None
    assert _extract_infinity_instruct_zh_messages(en_row) is None
    assert _extract_infinity_instruct_zh_messages(short_zh) is None

    rows, stats = collect_open_sft(
        tmp_path / "cache",
        target_counts={"infinity_instruct_zh": 10},
        offline_sources={"infinity_instruct_zh": [good_zh_multi, low_reward_zh, en_row, short_zh]},
        seed=42,
    )
    assert len(rows) == 1
    assert rows[0]["source"] == "hf_infinity_instruct_zh"
    assert rows[0]["category"] == "multiturn"
    assert stats["per_source"]["infinity_instruct_zh"]["dropped_invalid"] == 3


# ---------------------------------------------------------------------------
# Optimization 3: Stage 3 GRPO Difficulty Rebalancing (Zero Epoch Dilution)
# ---------------------------------------------------------------------------


def test_opt3_grpo_rlvr_rebalance_and_hard_ratio_cap(tmp_path: Path) -> None:
    targets = pp.DEFAULT_POSTTRAIN_OPEN_RLVR_TARGETS
    # Expanded M3 RLVR budget: 47,686 open RLVR (+ 7,400 synth = 55,086 raw)
    assert sum(targets.values()) == 47686
    # Olympiad hard sources kept bounded, 1.3B medium sweet-spot + new STEM/IFEval/Tool sources present
    assert targets["math_dapo"] <= 300
    assert targets["math_deepmath"] <= 500
    assert targets["math_lighteval"] >= 4800
    assert targets["math_simplerl"] >= 4100
    assert targets["math_deepscaler"] >= 4000
    assert targets["code_opencoder"] >= 3200
    assert targets["code_acecode"] >= 6000
    assert targets["math_bigmath"] == 4500
    assert targets["math_skywork_or1"] == 3500
    assert targets["stem_webinstruct"] == 3000
    assert targets["code_skywork_or1"] == 2500
    assert targets["if_rlvr"] == 3000
    assert targets["open_tool_rlvr"] == 3600

    # Verify difficulty_cap_hard_ratio=0.15 caps hard outliers on multi-difficulty math_deepmath
    # while still keeping full target on 100%-hard math_dapo
    deepmath_rows = [
        {"question": f"Easy algebra problem #{i}: compute {i} + 5.", "final_answer": str(i + 5), "difficulty": 2.0}
        for i in range(12)
    ] + [
        {"question": f"Medium algebra problem #{i}: compute 2 * {i} + 3.", "final_answer": str(2 * i + 3), "difficulty": 5.0}
        for i in range(18)
    ] + [
        {"question": f"Hard olympiad problem #{i}: compute 3 * {i} + 7.", "final_answer": str(3 * i + 7), "difficulty": 8.5}
        for i in range(30)
    ]
    dapo_rows = [
        {"prompt": f"AIME competition problem #{i}: compute {i} + 100.", "reward_model": {"ground_truth": str(i + 100)}}
        for i in range(10)
    ]

    rows, stats = collect_grpo_rlvr(
        tmp_path / "rlvr_cache",
        target_counts={"math_deepmath": 20, "math_dapo": 5},
        offline_sources={"math_deepmath": deepmath_rows, "math_dapo": dapo_rows},
        difficulty_cap_hard_ratio=0.15,
        seed=42,
    )
    dm_rows = [r for r in rows if r["source"] == "hf_deepmath"]
    dp_rows = [r for r in rows if r["source"] == "hf_dapo_math"]
    assert len(dm_rows) == 20
    assert len(dp_rows) == 5
    dm_hard = sum(1 for r in dm_rows if r["difficulty"] == "hard")
    dm_med = sum(1 for r in dm_rows if r["difficulty"] == "medium")
    assert dm_hard <= 3  # <= 15% of 20
    assert dm_med >= 10  # medium prioritized

    # Also verify code-side difficulty cap (e.g. code_acecode survivors prioritized for easy/medium)
    ace_rows = [
        {
            "question": f"Easy code task #{i}: return n + {i}.",
            "test_cases": [f"assert fn_{i}(1) == {1 + i}"],
            "inferences": [
                {"completion": f"def fn_{i}(n):\n    return n + {i}\n", "pass_rate": 1.0},
                {"completion": f"def fn_{i}(n):\n    return n + {i}\n", "pass_rate": 0.9},
            ],
        }
        for i in range(6)
    ] + [
        {
            "question": f"Medium code task #{i}: return n * 2 + {i}.",
            "test_cases": [f"assert mfn_{i}(3) == {6 + i}"],
            "inferences": [
                {"completion": f"def mfn_{i}(n):\n    return n * 2 + {i}\n", "pass_rate": 1.0},
                {"completion": f"def mfn_{i}(n):\n    return 0\n", "pass_rate": 0.0},
            ],
        }
        for i in range(8)
    ] + [
        {
            "question": f"Hard code task #{i}: return n * 3 + {i}.",
            "test_cases": [f"assert hfn_{i}(2) == {6 + i}"],
            "inferences": [
                {"completion": f"def hfn_{i}(n):\n    return n * 3 + {i}\n", "pass_rate": 1.0},
                *[{"completion": f"def hfn_{i}(n):\n    return 0\n", "pass_rate": 0.0} for _ in range(9)],
            ],
        }
        for i in range(12)
    ]
    code_rows, _ = collect_grpo_rlvr(
        tmp_path / "rlvr_code_cache",
        target_counts={"code_acecode": 10},
        offline_sources={"code_acecode": ace_rows},
        verify_code_solutions=False,
        difficulty_cap_hard_ratio=0.15,
        seed=42,
    )
    assert len(code_rows) == 10
    assert sum(1 for r in code_rows if r["difficulty"] == "hard") <= 2


# ---------------------------------------------------------------------------
# Optimization 4: Stage 4 DPO 6144 Sequence Length & On-Policy <think> Support
# ---------------------------------------------------------------------------


def test_opt4_dpo_6144_config_and_onpolicy_think_support(tmp_path: Path) -> None:
    # 1. Config & default parity across YAML, DataConfig, open_datasets, prepare_posttrain
    assert DataConfig().dpo_max_seq_len == 6144
    assert load_config(_ROOT / "configs" / "tinkmind_1.3b_posttrain.yaml").data.dpo_max_seq_len == 6144
    assert load_config(_ROOT / "configs" / "default.yaml").data.dpo_max_seq_len == 6144
    assert inspect.signature(pp.build_posttrain_datasets).parameters["dpo_max_seq_len"].default == 6144
    assert inspect.signature(collect_open_dpo).parameters["max_tokens"].default == 6144

    # 2. collect_open_dpo with max_tokens=6144 retains long >14,000-char valid DPO pairs (no premature 14K-char drop!)
    import hashlib

    vocab_a = [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
        "iota", "kappa", "lambda", "mu", "nu", "xi", "rho", "sigma", "tau",
        "phi", "chi", "psi", "omega",
    ]
    vocab_b = [
        "algebra", "topology", "geometry", "calculus", "combinatorics", "matrix",
        "tensor", "manifold", "operator", "spectrum", "kernel", "lattice",
        "residue", "series", "vector", "metric", "graph", "orbit", "sheaf",
        "bundle", "simplex", "ring",
    ]

    def _make_clean_prose(tag: str, n_lines: int) -> str:
        out_lines: List[str] = []
        for i in range(n_lines):
            h = hashlib.sha256(f"{tag}-{i}".encode()).hexdigest()
            w1 = vocab_a[(i * 7 + int(h[:2], 16)) % len(vocab_a)]
            w2 = vocab_b[(i * 11 + int(h[2:4], 16)) % len(vocab_b)]
            out_lines.append(
                f"Step {i}: {w1}_{h[:5]} relates to {w2}_{h[5:10]} giving value {(i * 37 + int(h[10:14], 16)) % 9973}."
            )
        return "\n".join(out_lines)

    tok_dir = tmp_path / "tok_dpo"
    seed_corpus = [_make_clean_prose(f"seed{k}", 60) + " <think></think> <tool_call></tool_call> 你好世界推理分析" for k in range(6)]
    tok = train_bilingual_tokenizer(
        seed_corpus,
        save_dir=tok_dir,
        vocab_size=2048,
        min_frequency=1,
    )
    long_prompt_body = _make_clean_prose("prompt", 85)
    long_chosen_body = _make_clean_prose("chosen", 85)
    long_rejected_body = _make_clean_prose("rejected", 85)
    assert len(long_prompt_body) + len(long_chosen_body) + len(long_rejected_body) > 15000

    open_dpo_rows, _ = collect_open_dpo(
        tmp_path / "dpo_cache",
        target_counts={"truthy_dpo": 5},
        offline_sources={
            "truthy_dpo": [
                {
                    "prompt": f"Analyze carefully:\n{long_prompt_body}",
                    "chosen": f"Detailed answer:\n{long_chosen_body}",
                    "rejected": f"Weak answer:\n{long_rejected_body}",
                }
            ]
        },
        tokenizer=tok,
        max_tokens=6144,
        seed=42,
    )
    assert len(open_dpo_rows) == 1

    # 3. On-policy <think> DPO ingestion in prepare_posttrain:
    #    - accepts valid <think> pair in (4096, 6144] token band!
    #    - accepts anti-looping pair where chosen has clean <think> and rejected has looping/missing <think>!
    #    - drops broken/unclosed <think> on chosen and drops >6144-token pair!
    n_lines_5k = 190
    while True:
        chosen_5k = f"<think>\n{_make_clean_prose('think5k', n_lines_5k)}\n</think>\nFinal verified conclusion with clear evidence."
        c_len = len(tok.encode(chosen_5k, add_bos=False))
        if c_len > 4200:
            break
        n_lines_5k += 30
    assert 4096 < c_len < 6000, f"Expected chosen_5k token len in (4096, 6000), got {c_len}"
    rejected_5k = "Direct rushed answer without careful verification or step-by-step reasoning."

    n_lines_over = n_lines_5k + 120
    while True:
        oversized_chosen = f"<think>\n{_make_clean_prose('over', n_lines_over)}\n</think>\nOversized."
        if len(tok.encode(oversized_chosen, add_bos=False)) > 6300:
            break
        n_lines_over += 40

    onpolicy_jsonl = tmp_path / "onpolicy_dpo.jsonl"
    onpolicy_rows = [
        # Pair 1: 4K-6K <think> pair (MUST survive at 6144!)
        {
            "source": "onpolicy_think_dpo",
            "prompt": [{"role": "user", "content": "Solve the multi-step analytical question thoroughly."}],
            "chosen": chosen_5k,
            "rejected": rejected_5k,
        },
        # Pair 2: Anti-looping on-policy pair (chosen clean <think>, rejected degenerate loop -> MUST survive!)
        {
            "source": "onpolicy_think_dpo",
            "prompt": [{"role": "user", "content": "Compute 18 * 25 and explain briefly."}],
            "chosen": "<think>\nBreak 18 * 25 into (18 / 2) * 50 = 9 * 50 = 450.\n</think>\n18 × 25 = 450.",
            "rejected": "<think>\nCheck again 18*25. Check again 18*25. Check again 18*25. Check again 18*25.\n</think>\n440.",
        },
        # Pair 3: Broken unclosed <think> on chosen -> MUST be dropped!
        {
            "source": "onpolicy_think_dpo",
            "prompt": [{"role": "user", "content": "What is 7 * 8?"}],
            "chosen": "<think>\nUnclosed think tag without closing marker",
            "rejected": "55",
        },
        # Pair 4: >6144 tokens -> MUST be dropped by _tok_dpo!
        {
            "source": "onpolicy_think_dpo",
            "prompt": [{"role": "user", "content": "Oversized reasoning prompt."}],
            "chosen": oversized_chosen,
            "rejected": "Short rejected reply.",
        },
    ]
    onpolicy_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in onpolicy_rows) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_op"
    manifest = pp.build_posttrain_datasets(
        tokenizer_dir=tok_dir,
        out_dir=out_dir,
        dpo_max_seq_len=6144,
        synth_scale=0.0,
        tool_rlvr_count=0,
        include_open_hf=False,
        identity_repeat=0,
        onpolicy_dpo_path=onpolicy_jsonl,
        seed=42,
    )
    assert manifest["dpo_max_seq_len"] == 6144
    assert manifest["bad_align"] == 0
    assert manifest["components"]["onpolicy_think_dpo"]["dropped"] == 1  # broken unclosed <think>
    assert manifest["dpo_train_total"] + manifest["dpo_val_total"] == 2  # Pair 1 (>4K) + Pair 2 (anti-loop)
    assert manifest["dpo_dropped_tokenize"]["train"] + manifest["dpo_dropped_tokenize"]["val"] == 1  # Pair 4 (>6144)

    # Audit tokenized DPO files strictly with audit_datasets
    dpo_tr_audit = ad.audit_tokenized_jsonl(out_dir / "dpo_train.jsonl", kind="dpo", vocab_size=tok.vocab_size, allow_empty=True)
    dpo_va_audit = ad.audit_tokenized_jsonl(out_dir / "dpo_val.jsonl", kind="dpo", vocab_size=tok.vocab_size, allow_empty=True)
    assert dpo_tr_audit["ok"] and dpo_va_audit["ok"]
    assert max(dpo_tr_audit["max_len"], dpo_va_audit["max_len"]) > 4096
    assert max(dpo_tr_audit["max_len"], dpo_va_audit["max_len"]) <= 6144

    # Direct DPODataset raw-text loading at 6144 (for `train_dpo.py --dpo-train-file`)
    ds_raw = DPODataset(onpolicy_jsonl, max_seq_len=6144, tokenizer=tok)
    assert len(ds_raw) >= 2
    assert any(item["chosen_input_ids"].shape[0] > 4096 for item in ds_raw)

    # Verify train_dpo.py exposes --dpo-train-file and --dpo-val-file without breaking CLI
    import subprocess

    help_out = subprocess.check_output(
        [sys.executable, str(_SCRIPTS_DIR / "train_dpo.py"), "--help"],
        text=True,
        encoding="utf-8",
    )
    assert "--dpo-train-file" in help_out and "--dpo-val-file" in help_out


# ---------------------------------------------------------------------------
# Edge-Case & Regression Contracts (ToolACE names/NaN, RM rewards, val caps,
# On-Policy DPO hygiene/roles, DPODataset resilience, train_dpo 1-step, HF manifest)
# ---------------------------------------------------------------------------


def test_opt_edge_cases_toolace_reward_valcaps_onpolicy_and_stage_manifest(tmp_path: Path) -> None:
    import subprocess
    import yaml

    # 1. ToolACE parser: parentheses, apostrophes, commas in names + prefix collision + NaN/Inf reject + plain JSON array reply
    assert _parse_toolace_call_list(
        '[Vehicle Identification Number (VIN) Lookup(state_code="CA", license_plate="4ABC123")]',
        {"Vehicle Identification Number (VIN) Lookup"},
    ) == [{"name": "Vehicle Identification Number (VIN) Lookup", "arguments": {"state_code": "CA", "license_plate": "4ABC123"}}]
    assert _parse_toolace_call_list(
        "[Today's Wordle Solution()]",
        {"Today's Wordle Solution"},
    ) == [{"name": "Today's Wordle Solution", "arguments": {}}]
    assert _parse_toolace_call_list(
        '[Search for Words in Title, Text, or URL(query="Abraham Lincoln"), Countries All (min)(language="Spanish")]',
        {"Search for Words in Title, Text, or URL", "Countries All (min)"},
    ) == [
        {"name": "Search for Words in Title, Text, or URL", "arguments": {"query": "Abraham Lincoln"}},
        {"name": "Countries All (min)", "arguments": {"language": "Spanish"}},
    ]
    assert _parse_toolace_call_list(
        '[Get Horoscope (English Only)(sign="Capricorn")]',
        {"Get Horoscope", "Get Horoscope (English Only)"},
    ) == [{"name": "Get Horoscope (English Only)", "arguments": {"sign": "Capricorn"}}]
    assert _parse_toolace_call_list("[calc(x=NaN)]", {"calc"}) is None
    assert _parse_toolace_call_list("[calc(x=Infinity)]", {"calc"}) is None
    assert _parse_toolace_call_list("[f(a=1,)]", {"f"}) is None

    toolace_json_arr_reply = {
        "system": 'Here is a list of functions in JSON format that you can invoke:\n[{"name":"get_fruit","description":"Fruit","parameters":{}}]',
        "conversations": [
            {"from": "user", "value": "List two fruits as a JSON array."},
            {"from": "assistant", "value": '["apple", "banana"]'},
        ],
    }
    arr_msgs = _extract_toolace_messages(toolace_json_arr_reply)
    assert arr_msgs is not None and arr_msgs[-1]["content"] == '["apple", "banana"]'

    # 2. Infinity-Instruct reward edge cases: strict finite numeric check
    q_zh = "请非常详细地介绍一下现代操作系统的虚拟内存分页管理机制、多级页表结构、TLB快表缓存原理以及页面置换算法的核心优势与权衡？"
    a_zh = "现代操作系统的虚拟内存分页管理机制通过将进程地址空间划分为固定大小的页面，并利用多级页表按需映射到物理内存页框，同时借助TLB快表缓存热点页表项降低地址转换延迟，兼顾内存利用率与性能。"
    base_inf = {"langdetect": "zh-cn", "conversations": [{"from": "human", "value": q_zh}, {"from": "gpt", "value": a_zh}]}
    assert _extract_infinity_instruct_zh_messages({**base_inf, "reward": "5.2"}) is not None
    for bad_rew in (-5.0, "-5.0", None, float("nan"), float("inf"), True, False, "invalid"):
        assert _extract_infinity_instruct_zh_messages({**base_inf, "reward": bad_rew}) is None

    # 3. prepare_posttrain: legacy_tok branch respects cap=0 on BOTH train and val (zero leakage)
    tok_dir = tmp_path / "tok"
    tok = train_bilingual_tokenizer(
        ["Hello TinkMind! 你好世界 Python def return assert <think></think> <tool_call></tool_call> <tool_response></tool_response> " * 6],
        save_dir=tok_dir,
        vocab_size=512,
        min_frequency=1,
    )
    proc_dir = tmp_path / "legacy_proc"
    proc_dir.mkdir()
    sft_rec = tokenize_sft_messages(
        [
            {"role": "user", "content": "Explain how dynamic programming avoids redundant subproblem computations in detail with clear examples and complexity."},
            {"role": "assistant", "content": "Dynamic programming stores solutions to overlapping subproblems in a memoization table or bottom-up array so each state is solved once, turning exponential recursion into polynomial time."},
        ],
        tokenizer=tok,
        max_seq_len=256,
    )
    dpo_rec = tokenize_dpo_pair(
        [{"role": "user", "content": "What is the time complexity of binary search on a sorted array?"}],
        chosen="Binary search halves the search range each step, giving O(log n) worst-case time complexity.",
        rejected="Binary search is O(n^2).",
        tokenizer=tok,
        max_seq_len=256,
    )
    assert sft_rec is not None and dpo_rec is not None
    (proc_dir / "sft_train.jsonl").write_text(json.dumps(sft_rec) + "\n", encoding="utf-8")
    (proc_dir / "sft_val.jsonl").write_text(json.dumps(sft_rec) + "\n", encoding="utf-8")
    (proc_dir / "dpo_train.jsonl").write_text(json.dumps(dpo_rec) + "\n", encoding="utf-8")
    (proc_dir / "dpo_val.jsonl").write_text(json.dumps(dpo_rec) + "\n", encoding="utf-8")

    man_zero = pp.build_posttrain_datasets(
        tokenizer_dir=tok_dir,
        legacy_tokenizer_dir=tok_dir,
        processed_dir=proc_dir,
        out_dir=tmp_path / "out_zero_caps",
        local_cot_cap=0,
        local_general_sft_cap=0,
        local_tools_cap=0,
        local_general_dpo_cap=0,
        synth_scale=0.0,
        tool_rlvr_count=0,
        include_open_hf=False,
        identity_repeat=0,
        seed=42,
    )
    assert "local_general_sft" not in man_zero["sft_sources_train"]
    assert "local_general_sft" not in man_zero["sft_sources_val"]
    assert "local_general_dpo" not in man_zero["dpo_sources_train"]
    assert "local_general_dpo" not in man_zero["dpo_sources_val"]

    # 4. onpolicy_dpo_path: multi-turn human/gpt/tool normalization + code <think> + drop trailing assistant / canned-think rejected / brand rejected
    op_rows = [
        {
            "source": "onpolicy_think_dpo",
            "prompt": [
                {"role": "human", "content": "Check Tokyo weather."},
                {"role": "gpt", "content": '<tool_call>\n{"name":"web_search","arguments":{"query":"Tokyo weather"}}\n</tool_call>'},
                {"role": "tool", "content": '{"results":[{"snippet":"Tokyo 22C sunny"}]}'},
            ],
            "chosen": "<think>\nThe search result indicates Tokyo is 22C and sunny right now.\n</think>\nTokyo is currently 22°C and sunny.",
            "rejected": "Tokyo is currently snowing heavily.",
        },
        {
            "source": "onpolicy_think_dpo",
            "prompt": [{"role": "user", "content": "写一个 Python 函数 add(a, b) 返回两数之和。"}],
            "chosen": "<think>\nDefine a clean Python function add(a, b) returning a + b.\n</think>\n```python\ndef add(a, b):\n    return a + b\n```",
            "rejected": "```python\ndef add(a, b):\n    return a - b\n```",
        },
        {
            "source": "onpolicy_think_dpo",
            "prompt": [{"role": "user", "content": "Capital of France?"}],
            "chosen": "<think>\nRecall European capitals carefully: France's capital is Paris.\n</think>\nThe capital of France is Paris.",
            "rejected": "<think>\n这是基础常识，直接回复即可。\n</think>\nLyon.",
        },
        {
            "source": "onpolicy_think_dpo",
            "prompt": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
            "chosen": "<think>\nTrailing assistant turn should be rejected.\n</think>\nInvalid prompt.",
            "rejected": "Also invalid.",
        },
        {
            "source": "onpolicy_think_dpo",
            "prompt": [{"role": "user", "content": "Summarize TCP handshake."}],
            "chosen": "<think>\nDescribe SYN, SYN-ACK, and ACK steps clearly.\n</think>\nTCP establishes a connection via SYN, SYN-ACK, and ACK.",
            "rejected": "DeepSeek says TCP uses one packet \ufffd.",
        },
    ]
    op_path = tmp_path / "op_edge.jsonl"
    op_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in op_rows) + "\n", encoding="utf-8")
    out_op_edge = tmp_path / "out_op_edge"
    man_op = pp.build_posttrain_datasets(
        tokenizer_dir=tok_dir,
        out_dir=out_op_edge,
        dpo_max_seq_len=6144,
        synth_scale=0.0,
        tool_rlvr_count=0,
        include_open_hf=False,
        identity_repeat=0,
        onpolicy_dpo_path=op_path,
        seed=42,
    )
    assert man_op["components"]["onpolicy_think_dpo"]["train"] + man_op["components"]["onpolicy_think_dpo"]["val"] == 2
    assert man_op["components"]["onpolicy_think_dpo"]["dropped"] == 3
    for fn in ("dpo_train_raw.jsonl", "dpo_val_raw.jsonl"):
        rp = out_op_edge / "raw" / fn
        if rp.exists() and rp.stat().st_size > 0:
            assert ad.audit_raw_canned_think(rp)["ok"]

    # 5. DPODataset raw-text resilience + real 1-step CPU `train_dpo.py --dpo-train-file --dpo-val-file` run
    raw_dpo_edge = tmp_path / "raw_dpo_edge.jsonl"
    raw_dpo_edge.write_text(
        "\n".join([
            json.dumps({"prompt": "What is 2 + 2?", "chosen": "<think>\nAdd 2 and 2 to get 4.\n</think>\n4", "rejected": "5"}),
            json.dumps({"prompt": "What is 3 + 3?", "chosen": "<think>\nAdd 3 and 3 to get 6.\n</think>\n6", "rejected": "7"}),
            json.dumps({"prompt": "Identical?", "chosen": "same", "rejected": "same"}),
            json.dumps({"prompt": "Missing chosen?", "rejected": "oops"}),
            json.dumps({"prompt": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Bad"}], "chosen": "A", "rejected": "B"}),
        ]) + "\n",
        encoding="utf-8",
    )
    ds_edge = DPODataset(raw_dpo_edge, max_seq_len=128, tokenizer=tok)
    assert len(ds_edge) == 2

    cfg = AppConfig(
        model=ModelConfig(
            model_name="TinkMind-Tiny",
            vocab_size=tok.vocab_size,
            d_model=64,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=16,
            max_seq_len=256,
            n_prelude=1,
            n_core_layers=1,
            n_coda=1,
            n_loops=2,
            d_ff_dense=128,
            n_routed_experts=4,
            top_k=2,
            d_ff_expert=64,
            d_ff_shared_expert=64,
            engram_buckets=64,
            engram_dim=16,
            grad_checkpoint=True,
            coda_grad_checkpoint=True,
            use_chunked_ce=True,
            ce_chunk_size=32,
        )
    )
    cfg.data.tokenizer_dir = str(tok_dir)
    cfg.data.processed_dir = str(tmp_path / "unused_proc")
    cfg.data.dpo_max_seq_len = 128
    cfg.train.device = "cpu"
    cfg.train.dtype = "float32"
    cfg.train.checkpoints_dir = str(tmp_path / "ckpts")
    cfg.train.logs_dir = str(tmp_path / "logs")
    cfg.train.dpo_micro_batch_size = 2
    cfg.train.dpo_grad_accum_steps = 1
    cfg.train.dpo_total_steps = 2
    cfg.train.dpo_warmup_steps = 1
    cfg.train.dpo_eval_interval = 1
    cfg.train.dpo_save_interval = 10
    ckpt = CheckpointManager(cfg.train.checkpoints_dir, stage=3).save_checkpoint(
        model=MyLLMLoopMoE(cfg.model), optimizer=None, scheduler=None, global_step=1, config=cfg, is_final=True
    )
    cfg_path = tmp_path / "tiny_dpo.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg.to_dict()), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(_SCRIPTS_DIR / "train_dpo.py"),
            "--config", str(cfg_path),
            "--stage3-checkpoint", str(ckpt),
            "--dpo-train-file", str(raw_dpo_edge),
            "--dpo-val-file", str(raw_dpo_edge),
            "--max-steps", "1",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, f"train_dpo failed: {proc.stderr}"
    assert '"global_step": 1' in proc.stdout

    # 6. push_stage_datasets_hf stage manifest propagates dpo_max_seq_len=6144 (never stale 4096)
    pt_stage_dir = tmp_path / "pt_stage"
    (pt_stage_dir / "raw").mkdir(parents=True)
    grpo_row = {"prompt": [{"role": "user", "content": "2+2?"}], "domain": "math", "difficulty": "easy", "verifier": {"type": "math_exact", "answer": "4"}}
    for fn in ("sft_train.jsonl", "sft_val.jsonl"):
        (pt_stage_dir / fn).write_text(json.dumps(sft_rec) + "\n", encoding="utf-8")
    for fn in ("dpo_train.jsonl", "dpo_val.jsonl"):
        (pt_stage_dir / fn).write_text(json.dumps(dpo_rec) + "\n", encoding="utf-8")
    for fn in ("grpo_train.jsonl", "grpo_val.jsonl"):
        (pt_stage_dir / fn).write_text(json.dumps(grpo_row) + "\n", encoding="utf-8")
    for fn in ("sft_train_raw.jsonl", "sft_val_raw.jsonl", "dpo_train_raw.jsonl", "dpo_val_raw.jsonl"):
        (pt_stage_dir / "raw" / fn).write_text('{"source":"test"}\n', encoding="utf-8")
    (pt_stage_dir / "manifest.json").write_text(
        json.dumps({"sft_max_seq_len": 16384, "dpo_max_seq_len": 6144}),
        encoding="utf-8",
    )
    _, stage_manifest = stage_hf.build_posttrain_upload_plan(pt_stage_dir)
    assert stage_manifest["stages"]["stage4_dpo"]["max_seq_len"] == 6144
    assert stage_manifest["stages"]["stage2_sft"]["max_seq_len"] == 16384
    assert "ifeval_constraints" in stage_manifest["stages"]["stage3_grpo"]["verifiers"]


def test_opt5_expanded_targets_caps_yaml_budgets_and_search_agent_cap(tmp_path: Path) -> None:
    # 1. Verify exact Section 5 target sums and key coverage
    sft_t = pp.DEFAULT_POSTTRAIN_OPEN_SFT_TARGETS
    dpo_t = pp.DEFAULT_POSTTRAIN_OPEN_DPO_TARGETS
    rlvr_t = pp.DEFAULT_POSTTRAIN_OPEN_RLVR_TARGETS

    assert sum(sft_t.values()) == 218750
    assert sft_t["chinese_r1_distill"] == 45000
    assert sft_t["openthoughts3"] == 20000
    assert sft_t["nemotron_math_cot"] == 8000
    assert sft_t["nemotron_code_cot"] == 7000
    assert sft_t["nemotron_stem_cot"] == 6000
    assert sft_t["nemotron_tool_calling"] == 12000
    assert sft_t["toucan_mcp"] == 12000
    assert sft_t["nemotron_interactive_agent"] == 3000
    assert sft_t["hermes_reasoning_tool"] == 5000
    assert sft_t["smoltalk2_toolcalling"] == 4000
    assert sft_t["smoltalk2_multiturn_if"] == 7000
    assert sft_t["smoltalk2_systemchats_think"] == 5000
    assert sft_t["smoltalk2_longalign_think"] == 3000
    assert sft_t["smoltalk2_magpie_ultra"] == 8000
    assert sft_t["tulu3_sft"] == 6000

    assert sum(dpo_t.values()) == 82450
    assert dpo_t["smoltalk2_think_pref"] == 10000
    assert dpo_t["dolci_think_dpo"] == 6000
    assert dpo_t["helpsteer3_pref"] == 10000
    assert dpo_t["tulu3_pref"] == 8000
    assert dpo_t["skywork_reward_pref"] == 6000

    assert sum(rlvr_t.values()) == 47686

    # 2. Verify TinkMind-1.3B posttrain YAML budgets without altering architecture
    cfg_post = load_config(_ROOT / "configs" / "tinkmind_1.3b_posttrain.yaml")
    assert cfg_post.model.vocab_size == 49152
    assert cfg_post.model.n_loops == 3
    assert cfg_post.data.sft_max_seq_len == 16384
    assert cfg_post.data.grpo_max_prompt_len == 2048
    assert cfg_post.data.dpo_max_seq_len == 6144
    assert cfg_post.train.sft_total_steps == 12000
    assert cfg_post.train.grpo_total_steps == 800
    assert cfg_post.train.grpo_max_new_tokens == 1536
    assert cfg_post.train.dpo_total_steps == 1500

    # 3. Verify local_search_agent_cap enforces train cap (and cap=0 drops all)
    tok_dir = tmp_path / "tok_sa"
    train_bilingual_tokenizer(
        ["Hello TinkMind! 你好世界，北京上海深圳天气与时间查询。 <think></think> <tool_call></tool_call> <tool_response></tool_response> <|tool_list_start|><|tool_list_end|>"] * 6,
        save_dir=tok_dir,
        vocab_size=512,
        min_frequency=1,
    )
    sa_dir = tmp_path / "sa"
    sa_dir.mkdir(parents=True, exist_ok=True)
    sa_rows = [
        {
            "messages": [
                {"role": "system", "content": "<|tool_list_start|>[{\"name\":\"web_search\"}]<|tool_list_end|>"},
                {"role": "user", "content": f"请查询城市编号 #{i} 的实时天气状况与气温预报？"},
                {
                    "role": "assistant",
                    "content": f"<think>\n用户询问城市编号 #{i} 的实时天气，需要调用 web_search 获取最新数据。\n</think>\n<tool_call>\n{{\"name\":\"web_search\",\"arguments\":{{\"query\":\"城市{i} 今日天气\"}}}}\n</tool_call>",
                },
                {"role": "user", "content": f"<tool_response>\n{{\"weather\":\"晴 {20 + i}C\"}}\n</tool_response>"},
                {"role": "assistant", "content": f"城市编号 #{i} 今天天气晴朗，气温约 {20 + i}°C。"},
            ]
        }
        for i in range(6)
    ]
    (sa_dir / "search_agent_sft.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sa_rows) + "\n",
        encoding="utf-8",
    )
    (sa_dir / "search_agent_dpo.jsonl").write_text("", encoding="utf-8")

    man_cap2 = pp.build_posttrain_datasets(
        tokenizer_dir=tok_dir,
        search_agent_dir=sa_dir,
        out_dir=tmp_path / "out_sa2",
        local_search_agent_cap=2,
        synth_scale=0.0,
        tool_rlvr_count=0,
        include_open_hf=False,
        identity_repeat=0,
        seed=42,
    )
    assert man_cap2["components"]["local_search_agent_sft"]["train"] <= 2

    man_cap0 = pp.build_posttrain_datasets(
        tokenizer_dir=tok_dir,
        search_agent_dir=sa_dir,
        out_dir=tmp_path / "out_sa0",
        local_search_agent_cap=0,
        synth_scale=0.0,
        tool_rlvr_count=0,
        include_open_hf=False,
        identity_repeat=0,
        seed=42,
    )
    assert man_cap0["components"]["local_search_agent_sft"] == {"train": 0, "val": 0}
