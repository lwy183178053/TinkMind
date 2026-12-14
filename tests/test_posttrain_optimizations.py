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
from myllm.config import DataConfig, load_config  # noqa: E402
from myllm.data.corpus_hygiene import has_refusal_slop, is_clean_posttrain_record  # noqa: E402
from myllm.data.dpo_dataset import DPODataset  # noqa: E402
from myllm.data.open_datasets import (  # noqa: E402
    _extract_infinity_instruct_zh_messages,
    _extract_smoltalk_apigen_messages,
    _extract_toolace_messages,
    _extract_xlam_irrelevance_messages,
    collect_grpo_rlvr,
    collect_open_dpo,
    collect_open_sft,
)
from myllm.data.tokenizer import train_bilingual_tokenizer  # noqa: E402
from myllm.serve.tools import parse_tool_calls  # noqa: E402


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
    assert sig.parameters["local_general_sft_cap"].default == 5000
    assert pp.DEFAULT_POSTTRAIN_OPEN_SFT_TARGETS["infinity_instruct_zh"] == 10000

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
    # Strictly equal total budget (27,586) -> 0 GRPO epoch dilution
    assert sum(targets.values()) == 27586
    # Olympiad hard sources slashed, 1.3B medium sweet-spot sources boosted
    assert targets["math_dapo"] <= 300
    assert targets["math_deepmath"] <= 500
    assert targets["math_lighteval"] >= 4800
    assert targets["math_simplerl"] >= 4100
    assert targets["math_deepscaler"] >= 4000
    assert targets["code_opencoder"] >= 3200
    assert targets["code_acecode"] >= 6000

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
