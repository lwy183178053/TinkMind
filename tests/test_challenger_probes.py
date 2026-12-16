from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest
import torch

from myllm.config import ModelConfig, load_config
from myllm.data.dpo_dataset import DPODataset
from myllm.data.pretrain_pack import PretrainDataset
from myllm.data.sft_dataset import SFTDataset
from myllm.data.tokenizer import BilingualTokenizer
from myllm.model.architecture import MyLLMLoopMoE
from myllm.model.core import ExitGate
from myllm.serve.model_manager import ModelManager
from myllm.train.weights import load_base_safetensors
from myllm.train.optim import zeropower_via_newtonschulz5

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl_head(src: Path, dst: Path, max_lines: int = 50) -> int:
    count = 0
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            if line.strip():
                fout.write(line if line.endswith("\n") else line + "\n")
                count += 1
                if count >= max_lines:
                    break
    return count


def test_real_artifacts_stage0_and_checkpoints_integrity(tmp_path: Path) -> None:
    tok_path = ROOT / "data" / "tokenizer" / "tokenizer.json"
    post_dir = ROOT / "data" / "posttrain"
    ckpt_root = ROOT / load_config(ROOT / "configs" / "default.yaml").train.checkpoints_dir
    if not tok_path.exists() or not (post_dir / "sft_train.jsonl").exists():
        pytest.skip("TinkMind-1.3B tokenizer / posttrain artifacts not present")

    tok = BilingualTokenizer.load(ROOT / "data" / "tokenizer")
    assert tok.vocab_size == 49152
    assert tok.pad_token_id == 0
    assert tok.bos_token_id == 1
    assert tok.eos_token_id == 2
    assert tok.im_start_token_id == 3
    assert tok.im_end_token_id == 4

    for split in ("train", "val"):
        sft_slice = tmp_path / f"sft_{split}_head50.jsonl"
        assert _write_jsonl_head(post_dir / f"sft_{split}.jsonl", sft_slice, max_lines=50) >= 1
        sft = SFTDataset(sft_slice, max_seq_len=16384, pad_token_id=0)
        assert len(sft) > 0
        for i in range(len(sft)):
            lbl = sft[i]["labels"]
            assert (lbl != -100).any()
            first_valid = int(torch.nonzero(lbl != -100, as_tuple=False)[0].item())
            assert first_valid > 0 and (lbl[:first_valid] == -100).all()

        dpo_slice = tmp_path / f"dpo_{split}_head50.jsonl"
        assert _write_jsonl_head(post_dir / f"dpo_{split}.jsonl", dpo_slice, max_lines=50) >= 1
        dpo = DPODataset(dpo_slice, max_seq_len=4096)
        assert len(dpo) > 0
        for i in range(len(dpo)):
            rec = dpo[i]
            assert (rec["chosen_labels"] != -100).any()
            assert (rec["rejected_labels"] != -100).any()

    if not (ckpt_root / "stage4" / "final").is_dir():
        pytest.skip("Stage 1-4 full-parameter checkpoints not present")

    s1_final = ckpt_root / "stage1" / "final" / "model.safetensors"
    s2_full = ckpt_root / "stage2" / "final" / "model.safetensors"
    s3_full = ckpt_root / "stage3" / "final" / "model.safetensors"
    s4_full = ckpt_root / "stage4" / "final" / "model.safetensors"

    for p in (s1_final, s2_full, s3_full, s4_full):
        assert p.is_file(), f"Missing full-parameter checkpoint artifact: {p}"
    assert _sha256(s1_final) != _sha256(s2_full)
    assert _sha256(s2_full) != _sha256(s4_full)


def test_no_ablation_or_temp_artifacts_present() -> None:
    ckpt_root = ROOT / "checkpoints"
    if ckpt_root.is_dir():
        tmp_old = [p for p in ckpt_root.rglob("*") if p.name.endswith(".tmp") or p.name.endswith(".old")]
        assert tmp_old == [], f"Leftover temp checkpoint dirs: {tmp_old}"
        top_names = {p.name for p in ckpt_root.iterdir() if p.is_dir()}
        assert top_names.issubset({"stage1", "stage2", "stage3", "stage4"}), f"Unexpected checkpoint dirs: {top_names}"

    logs_dir = ROOT / "logs"
    if logs_dir.is_dir():
        for p in logs_dir.rglob("*"):
            assert "ablat" not in p.name.lower(), f"Unexpected ablation log: {p}"


def test_muon_newton_schulz_and_exit_gate_numerical_boundaries() -> None:
    edge_mats = [
        torch.zeros(64, 128),
        torch.ones(64, 128),
        torch.randn(64, 128) * 1e-20,
        torch.randn(64, 128) * 1e12,
        torch.randn(64, 128) * 1e35,
        torch.randn(256, 64),
        torch.randn(128, 128),
    ]
    for mat in edge_mats:
        out = zeropower_via_newtonschulz5(mat)
        assert out.shape == mat.shape
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    gate = ExitGate(128).to(device=device, dtype=dtype).eval()
    with torch.no_grad():
        for val in (0.0, 1e4, -1e4):
            x = torch.full((2, 8, 128), val, device=device, dtype=dtype)
            lambdas = [gate(x) for _ in range(4)]
            probs = ExitGate.compute_exit_probs(lambdas)
            assert not torch.isnan(probs).any()
            assert (probs >= 0.0).all()
            assert (probs.sum(dim=0) - 1.0).abs().max().item() < 1e-6


def test_cross_doc_isolation_packed_block(make_tiny_model_config) -> None:
    proc_dir = ROOT / "data" / "processed"
    s1_weights = ROOT / "checkpoints" / "stage1" / "final" / "model.safetensors"
    if (proc_dir / "pretrain_train_meta.json").exists() and s1_weights.is_file():
        cfg = load_config(ROOT / "configs" / "default.yaml")
        # Use the model config saved inside the on-disk checkpoint so older 100M checkpoints stay testable
        ts_path = s1_weights.parent / "trainer_state.json"
        if ts_path.is_file():
            ts = json.loads(ts_path.read_text(encoding="utf-8"))
            saved_m = (ts.get("config") or {}).get("model")
            if isinstance(saved_m, dict):
                valid_keys = ModelConfig.__dataclass_fields__.keys()
                cfg.model = ModelConfig(**{k: v for k, v in saved_m.items() if k in valid_keys})
        ds = PretrainDataset(proc_dir, split="train")
        item = None
        for idx in range(min(len(ds), 100)):
            cand = ds[idx]
            if len(torch.unique(cand["doc_ids"])) >= 2:
                item = cand
                break
        assert item is not None
        input_ids = item["input_ids"].unsqueeze(0)
        doc_ids = item["doc_ids"].unsqueeze(0)
        attention_mask = item["attention_mask"].unsqueeze(0)

        model = MyLLMLoopMoE(cfg.model)
        load_base_safetensors(model, s1_weights, target_device="cpu", target_dtype=torch.float32)
        model = model.eval()
    else:
        tiny_cfg = make_tiny_model_config(n_coda=1, engram_dim=32)
        model = MyLLMLoopMoE(tiny_cfg).eval()
        input_ids = torch.randint(10, 200, (1, 32))
        doc_ids = torch.cat([torch.zeros((1, 16), dtype=torch.long), torch.ones((1, 16), dtype=torch.long)], dim=1)
        attention_mask = torch.ones_like(input_ids)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    input_ids = input_ids.to(device)
    doc_ids = doc_ids.to(device)
    attention_mask = attention_mask.to(device)

    d0 = int(doc_ids[0, 0].item())
    doc0_mask = doc_ids[0] == d0
    doc1_mask = doc_ids[0] != d0

    inp_pert_b = input_ids.clone()
    inp_pert_b[0, doc1_mask] = (inp_pert_b[0, doc1_mask] + 37) % (model.config.vocab_size - 10) + 10

    with torch.no_grad():
        cos, sin = model.rotary_emb(model.tok_embeddings.weight, seq_len=input_ids.shape[1])
        am = model.build_attention_mask(
            input_ids.shape[1], input_ids.shape[1], device, doc_ids=doc_ids, attention_mask=attention_mask
        )
        # Prelude + MiniEngram + Core Layer 0 Attention must be bit-identical (0.0)
        h_a = model._encode_prelude(input_ids, cos, sin, am, doc_ids)
        h_b = model._encode_prelude(inp_pert_b, cos, sin, am, doc_ids)
        assert (h_a[0, doc0_mask] - h_b[0, doc0_mask]).abs().max().item() == 0.0

        u_a, _ = model.core.layers[0].attn(h_a, cos, sin, am)
        u_b, _ = model.core.layers[0].attn(h_b, cos, sin, am)
        assert (u_a[0, doc0_mask] - u_b[0, doc0_mask]).abs().max().item() == 0.0

        out_a = model(input_ids=input_ids, doc_ids=doc_ids, attention_mask=attention_mask, return_logits=True)
        out_b = model(input_ids=inp_pert_b, doc_ids=doc_ids, attention_mask=attention_mask, return_logits=True)
        assert (out_a.logits[0, doc0_mask] - out_b.logits[0, doc0_mask]).abs().max().item() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 Stage 4 inference probe")
def test_stage3_early_exit_threshold_sensitivity() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    s_final = ROOT / cfg.train.checkpoints_dir / "stage4" / "final"
    if not s_final.is_dir():
        s_final = ROOT / cfg.train.checkpoints_dir / "stage3" / "final"
    if not s_final.is_dir():
        pytest.skip(f"{s_final} not present")

    mm = ModelManager(cfg)
    try:
        info = mm.load_model(s_final, device="cuda")
        assert info["device"] == "cuda"
        assert info["dtype"] == "bfloat16"

        for prompt in (
            "请用通俗易懂的语言解释什么是量子纠缠。",
            "Explain why the sky appears blue in simple terms.",
        ):
            low = mm.chat(
                [{"role": "user", "content": prompt}],
                early_exit_threshold=0.40,
                max_new_tokens=32,
                temperature=0.0,
            )
            high = mm.chat(
                [{"role": "user", "content": prompt}],
                early_exit_threshold=0.95,
                max_new_tokens=32,
                temperature=0.0,
            )
            assert low["completion_tokens"] > 0 and high["completion_tokens"] > 0
            assert low["avg_exit_steps"] <= high["avg_exit_steps"] + 1e-6
    finally:
        mm.unload_model()


def test_live_uvicorn_api_e2e() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "scripts/serve_web.py", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.time() + 25.0
        ready = False
        while time.time() < deadline:
            try:
                if httpx.get(f"{base_url}/api/health", timeout=2.0).status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.25)
        assert ready, f"Uvicorn failed to become ready at {base_url}"

        root_res = httpx.get(f"{base_url}/", timeout=5.0)
        assert root_res.status_code == 200
        body = root_res.json()
        assert body["status"] == "ok"
        assert body["api"] == "/v1/responses"
        assert "TinkMind" in body["service"]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


# ==================== Gate 2 Post-Training Expansion Challenger Probes ====================


def test_gate2_model_and_tokenizer_invariance() -> None:
    from myllm.data.tokenizer import RESERVED_SPECIAL_TOKENS, SPECIAL_TOKENS

    cfg = load_config(ROOT / "configs/tinkmind_1.3b_posttrain.yaml")
    model = MyLLMLoopMoE(cfg.model)
    assert sum(p.numel() for p in model.parameters()) == 1_302_395_957
    assert len(model.state_dict()) == 756

    tok = BilingualTokenizer.load(ROOT / "data/tokenizer")
    assert tok.vocab_size == 49152
    for idx, sp in enumerate(SPECIAL_TOKENS):
        assert tok.tokenizer.token_to_id(sp) == idx
    for offset, sp in enumerate(RESERVED_SPECIAL_TOKENS):
        assert tok.tokenizer.token_to_id(sp) == 49088 + offset


def test_gate2_stdio_cases_and_ifeval_and_extractors(monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect
    import random

    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import audit_datasets
    import prepare_posttrain
    from myllm.data.grpo_dataset import (
        IFEVAL_SUPPORTED_FUNCS,
        _verify_ifeval_constraints,
        _verify_python_unittest,
        _verify_tool_call,
        _verify_visible_values,
    )
    from myllm.data.open_datasets import (
        _extract_helpsteer3_dpo_pair,
        _extract_nemotron_interactive_agent_messages,
        _extract_skywork_or1_code_rlvr,
        _extract_smoltalk2_toolcalling_messages,
        _extract_toucan_mcp_messages,
        _open_dpo_source_iter,
        _open_rlvr_source_iter,
        _open_sft_source_iter,
        collect_grpo_rlvr,
        collect_open_dpo,
        collect_open_sft,
        normalize_multiturn_think_retention,
    )

    # stdio_cases boundary checks
    v_ml = {
        "type": "python_unittest",
        "test_code": "",
        "stdio_cases": [
            {"input": "2\n10 20\n30 40\n", "output": "30\n70\n"},
            {"input": "1\n5 7\n", "output": "12\r\n"},
        ],
    }
    code_ml = "```python\nn = int(input())\nfor _ in range(n):\n    a, b = map(int, input().split())\n    print(a + b)\n```"
    assert _verify_python_unittest(code_ml, v_ml) == 1.0

    v_read = {"type": "python_unittest", "test_code": "", "stdio_cases": [{"input": "1 2 3 4\n", "output": "10"}]}
    assert _verify_python_unittest("```python\nimport sys\nprint(sum(map(int, sys.stdin.read().split())))\n```", v_read) == 1.0
    assert _verify_python_unittest("```python\nimport sys\nprint(sum(map(int, sys.stdin.buffer.read().decode().split())))\n```", v_read) == 1.0
    assert _verify_python_unittest("```python\nimport sys\nprint(sum(map(int, sys.stdin.read().split())))\nsys.exit(0)\n```", v_read) == 1.0
    assert _verify_python_unittest("```python\nprint(10)\nsys.exit(1)\n```", v_read) == 0.0
    assert _verify_python_unittest("```python\ndef bad(:\n    pass\n```", v_read) == 0.0
    assert _verify_python_unittest("```python\nwhile True:\n    pass\n```", v_read, timeout_s=0.5) == 0.0

    monkeypatch.setenv("MYLLM_CHALLENGER_SECRET", "top_secret_val")
    assert _verify_python_unittest(
        "```python\nimport os\nprint(os.environ.get('MYLLM_CHALLENGER_SECRET', 'NONE'))\n```",
        {"type": "python_unittest", "test_code": "", "stdio_cases": [{"input": "", "output": "top_secret_val"}]},
    ) == 0.0
    assert audit_datasets._validate_grpo_verifier({"type": "python_unittest", "test_code": "", "stdio_cases": []}) is not None
    assert audit_datasets._validate_grpo_verifier({"type": "python_unittest", "test_code": "", "stdio_cases": [{"input": "1"}]}) is not None

    # All 24 ifeval_constraints checks with noisy <think> isolation
    assert len(IFEVAL_SUPPORTED_FUNCS) == 24
    dirty_think = "<think>\nUPPERCASE, forbiddenword, commas, here, *bullet* <<title>> [placeholder] ****** P.S. done!\n</think>\n"
    ifeval_cases = [
        ("validate_lowercase", {"func_name": "validate_lowercase"}, dirty_think + "all lowercase words here.", dirty_think + "Has Uppercase."),
        ("validate_uppercase", {"func_name": "validate_uppercase"}, dirty_think + "ALL UPPERCASE WORDS HERE.", dirty_think + "all lowercase."),
        ("validate_forbidden_words", {"func_name": "validate_forbidden_words", "forbidden_words": ["forbiddenword", "ban"]}, dirty_think + "clean safe response.", dirty_think + "this contains forbiddenword inside."),
        ("validate_word_constraint", {"func_name": "validate_word_constraint", "N": 4, "quantifier": "at least"}, dirty_think + "one two three four five", dirty_think + "one two"),
        ("verify_paragraph_count", {"func_name": "verify_paragraph_count", "N": 3}, dirty_think + "Para one\n***\nPara two\n***\nPara three", dirty_think + "Para one\n***\nPara two"),
        ("validate_paragraphs", {"func_name": "validate_paragraphs", "N": 2, "i": 2, "first_word": "Second"}, dirty_think + "First paragraph here.\n\nSecond paragraph starts properly.", dirty_think + "First paragraph here.\n\nWrong start here."),
        ("validate_end", {"func_name": "validate_end", "end_phrase": "All done!"}, dirty_think + "Here is my response. All done!", dirty_think + "Here is my response."),
        ("validate_json_format", {"func_name": "validate_json_format"}, dirty_think + '```json\n{"a": 1, "b": [2, 3]}\n```', dirty_think + "not json at all"),
        ("validate_no_commas", {"func_name": "validate_no_commas"}, dirty_think + "No commas anywhere in this sentence.", dirty_think + "Hello, this has a comma."),
        ("verify_keyword_frequency", {"func_name": "verify_keyword_frequency", "word": "quantum", "N": 2, "quantifier": "at least"}, dirty_think + "Quantum physics and quantum computing.", dirty_think + "Only one quantum mention."),
        ("validate_quotation", {"func_name": "validate_quotation"}, dirty_think + '"Quoted full response"', dirty_think + "Unquoted response"),
        ("validate_highlighted_sections", {"func_name": "validate_highlighted_sections", "N": 2}, dirty_think + "Here is *one* and **two** sections.", dirty_think + "Only *one* highlight."),
        ("validate_repeat_prompt", {"func_name": "validate_repeat_prompt", "original_prompt": "Explain gravity."}, dirty_think + "Explain gravity. Gravity is a fundamental force.", dirty_think + "Gravity is a fundamental force."),
        ("verify_letter_frequency", {"func_name": "verify_letter_frequency", "letter": "z", "N": 2, "quantifier": "exactly"}, dirty_think + "zebra quiz", dirty_think + "zebra jazz"),
        ("validate_frequency_capital_words", {"func_name": "validate_frequency_capital_words", "N": 2, "quantifier": "at least"}, dirty_think + "NASA and ESA launched.", dirty_think + "Only NASA launched."),
        ("verify_sentence_constraint", {"func_name": "verify_sentence_constraint", "N": 2, "quantifier": "exactly"}, dirty_think + "First sentence. Second sentence!", dirty_think + "Only one sentence."),
        ("validate_sections", {"func_name": "validate_sections", "N": 2, "section_splitter": "Section"}, dirty_think + "Section 1\nContent A\nSection 2\nContent B", dirty_think + "Section 1\nContent A"),
        ("validate_choice", {"func_name": "validate_choice", "options": ["Yes", "No"]}, dirty_think + "The answer is Yes.", dirty_think + "Yes or No maybe."),
        ("validate_title", {"func_name": "validate_title"}, dirty_think + "<<My Title>>\nBody text.", dirty_think + "No title brackets."),
        ("validate_placeholders", {"func_name": "validate_placeholders", "N": 2}, dirty_think + "Hello [name], welcome to [place].", dirty_think + "Hello [name]."),
        ("verify_bullet_points", {"func_name": "verify_bullet_points", "N": 2}, dirty_think + "* Item one\n- Item two", dirty_think + "* Only one bullet"),
        ("validate_two_responses", {"func_name": "validate_two_responses"}, dirty_think + "Response A\n******\nResponse B", dirty_think + "Same\n******\nSame"),
        ("verify_postscript", {"func_name": "verify_postscript", "postscript_marker": "P.S."}, dirty_think + "Main body text.\nP.S. Remember this.", dirty_think + "Main body only."),
        ("verify_keywords", {"func_name": "verify_keywords", "keyword_list": ["alpha", "beta"]}, dirty_think + "Alpha and Beta are here.", dirty_think + "Only alpha is here."),
    ]
    for fn, ver, pos_comp, neg_comp in ifeval_cases:
        ver_full = {"type": "ifeval_constraints", **ver}
        assert audit_datasets._validate_grpo_verifier(ver_full) is None, fn
        assert _verify_ifeval_constraints(pos_comp, ver_full) == 1.0, fn
        assert _verify_ifeval_constraints(neg_comp, ver_full) == 0.0, fn
        assert _verify_ifeval_constraints("<think>unclosed\n" + pos_comp.split("</think>\n", 1)[1], ver_full) == 0.0, fn

    # Extractors & target-key mapping
    t_msgs = _extract_toucan_mcp_messages({
        "subset_name": "multi-turn",
        "tools": json.dumps([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]),
        "messages": json.dumps([
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "tool_call", "content": "{'name': 'get_weather', 'arguments': '{\"city\": \"Paris\"}'}" },
            {"role": "tool_response", "content": '{"temp": 18}'},
            {"role": "assistant", "reasoning_content": "Weather result is 18C.", "content": "It is 18C in Paris."},
        ]),
    })
    assert t_msgs is not None and "<|tool_list_start|>" in t_msgs[0]["content"]

    s2_msgs = _extract_smoltalk2_toolcalling_messages({
        "messages": [
            {"role": "user", "content": "Compute 6*7."},
            {"role": "assistant", "content": "<think>\nCall python_eval for 6*7.\n</think>\n<tool_call>{'name': 'python_eval', 'arguments': {'expr': '6*7'}}</tool_call>"},
            {"role": "user", "content": "Observation: 42"},
            {"role": "assistant", "content": "<think>\nGot 42 from tool.\n</think>\nThe answer is 42."},
        ],
        "chat_template_kwargs": {"xml_tools": ['{"type":"function","function":{"name":"python_eval","parameters":{"type":"object"}}}\n{"type":"function","function":{"name":"search","parameters":{"type":"object"}}}']},
    })
    assert s2_msgs is not None and '"search"' in s2_msgs[0]["content"]

    na_msgs = _extract_nemotron_interactive_agent_messages({
        "tools": [{"type": "function", "function": {"name": "cancel_order", "parameters": {"type": "object"}}}],
        "messages": [
            {"role": "system", "content": "<policy>\nConfirm first.\n</policy>"},
            {"role": "user", "content": "Cancel order 1."},
            {"role": "assistant", "reasoning_content": "", "content": "Confirm canceling order 1?"},
            {"role": "user", "content": "Yes."},
            {"role": "assistant", "reasoning_content": "Cancelled cleanly.", "content": "Order 1 cancelled."},
        ],
    })
    assert na_msgs is not None and "<policy>" in na_msgs[0]["content"]
    assert "<think>" not in na_msgs[2]["content"] and "<think>" in na_msgs[4]["content"]

    assert _extract_helpsteer3_dpo_pair({"context": [{"role": "user", "content": "Hi"}], "response1": "A", "response2": "B", "overall_preference": -2})[1] == "A"
    assert _extract_helpsteer3_dpo_pair({"context": [{"role": "user", "content": "Hi"}], "response1": "A", "response2": "B", "overall_preference": 2})[1] == "B"
    assert _extract_helpsteer3_dpo_pair({"context": [{"role": "user", "content": "Hi"}], "response1": "A", "response2": "B", "overall_preference": -1}) is None
    assert _extract_skywork_or1_code_rlvr({"prompt": [{"role": "user", "content": "TwoSum"}], "reward_model": {"ground_truth": json.dumps({"fn_name": "twoSum", "inputs": ["1"], "outputs": ["1"]})}}) is None

    rng = random.Random(7)
    diverse = " ".join(f"w{i}_{rng.randint(100, 999)}" for i in range(6000))[:24000].strip()
    while len(diverse) < 24000:
        diverse += "z"
    diverse = diverse[:24000]
    assert normalize_multiturn_think_retention([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": f"<think>\n{diverse}\n</think>\nFinal answer."}]) is not None
    assert normalize_multiturn_think_retention([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": f"<think>\n{diverse}x\n</think>\nFinal answer."}]) is None

    sft_src = inspect.getsource(_open_sft_source_iter)
    for k in prepare_posttrain.DEFAULT_POSTTRAIN_OPEN_SFT_TARGETS:
        _, st = collect_open_sft(ROOT / "data/open_cache", offline_sources={k: []}, target_counts={k: 10})
        assert k in st["per_source"] and f'"{k}"' in sft_src
    dpo_src = inspect.getsource(_open_dpo_source_iter)
    for k in prepare_posttrain.DEFAULT_POSTTRAIN_OPEN_DPO_TARGETS:
        _, st = collect_open_dpo(ROOT / "data/open_cache", offline_sources={k: []}, target_counts={k: 10})
        assert k in st["per_source"] and f'"{k}"' in dpo_src
    rlvr_src = inspect.getsource(_open_rlvr_source_iter)
    for k in prepare_posttrain.DEFAULT_POSTTRAIN_OPEN_RLVR_TARGETS:
        _, st = collect_grpo_rlvr(ROOT / "data/open_cache", offline_sources={k: []}, target_counts={k: 10})
        assert k in st["per_source"] and f'"{k}"' in rlvr_src

    v_uni_no = {"type": "no_tool_call", "universal_schema": True, "required_values": [], "forbidden_substrings": ["<tool_call>", "</tool_call>"]}
    assert audit_datasets._validate_grpo_verifier(v_uni_no) is None
    assert _verify_visible_values("<think>\nNo tool applies.\n</think>\nNone of the tools apply to this request.", v_uni_no) == 1.0
    assert _verify_visible_values('<think>\nCall\n</think>\n<tool_call>{"name":"x","arguments":{}}</tool_call>', v_uni_no) == 0.0
    assert _verify_visible_values("<think>\nRefuse\n</think>\nAs an AI language model, I cannot help with that.", v_uni_no) == 0.0


def test_gate2_regression_builtin_tool_call_rejects_calculator() -> None:
    """
    Regression Bug 2: When universal_schema is absent/False, _verify_tool_call must strictly
    reject non-builtin tools like 'calculator' (matching audit_datasets._validate_grpo_verifier).
    """
    from myllm.data.grpo_dataset import _verify_tool_call

    assert (
        _verify_tool_call(
            '<think>\nCalc\n</think>\n<tool_call>\n{"name":"calculator","arguments":{"expr":"1+1"}}\n</tool_call>',
            {"type": "tool_call", "expected_tool": "calculator"},
        )
        == 0.0
    )
    assert (
        _verify_tool_call(
            '<think>\nCalc\n</think>\n<tool_call>\n{"name":"code_sandbox","arguments":{"code":"return 2"}}\n</tool_call>\n'
            '<tool_call>\n{"name":"calculator","arguments":{"expr":"1+1"}}\n</tool_call>',
            {"type": "tool_call", "expected_tool": "code_sandbox"},
        )
        == 0.0
    )


def test_gate2_regression_open_tool_rlvr_prompt_fits_2048_tokens() -> None:
    """
    Regression Bug 1: _extract_open_tool_rlvr must not return prompts exceeding grpo_max_prompt_len=2048
    BPE tokens (otherwise collect_grpo_rlvr counts them toward target and prepare_posttrain drops them).
    """
    from myllm.data.grpo_dataset import format_grpo_prompt
    from myllm.data.open_datasets import _extract_open_tool_rlvr

    tok = BilingualTokenizer.load(ROOT / "data/tokenizer")
    zh_tools = [
        {
            "type": "function",
            "function": {
                "name": f"query_service_{i}",
                "description": "查询企业级实时订单与物流状态，支持多条件过滤、分页排序和字段筛选。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "订单编号"},
                        "region": {"type": "string", "description": "区域代码"},
                        "page": {"type": "integer", "description": "页码"},
                    },
                    "required": ["order_id"],
                },
            },
        }
        for i in range(15)
    ]
    zh_row = {
        "subset_name": "single-turn-original",
        "tools": json.dumps(zh_tools, ensure_ascii=False),
        "messages": json.dumps(
            [
                {
                    "role": "user",
                    "content": "请帮我查询订单 ORD-2026-0001 在华东地区的物流状态，"
                    + ("并核对所有字段的完整格式与异常处理说明。" * 40),
                },
                {"role": "tool_call", "content": '{"name": "query_service_0", "arguments": {"order_id": "ORD-2026-0001"}}'},
                {"role": "tool_response", "content": '{"status": "shipped"}'},
                {"role": "assistant", "content": "已发货。"},
            ],
            ensure_ascii=False,
        ),
    }
    rec = _extract_open_tool_rlvr(zh_row)
    if rec is not None:
        prompt_ids = tok.encode(format_grpo_prompt(rec["prompt"]), add_bos=False)
        assert len(prompt_ids) <= 2048, f"open_tool_rlvr prompt length {len(prompt_ids)} > 2048"

