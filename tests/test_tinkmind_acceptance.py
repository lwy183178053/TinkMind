from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Tuple

import pytest
import torch

from myllm.config import ModelConfig, load_config
from myllm.data.identity import (
    build_tinkmind_identity_conversations,
    build_tinkmind_identity_dpo_pairs,
)
from myllm.model import MyLLMLoopMoE
from myllm.serve.model_manager import (
    ModelManager,
    load_inference_presets_file,
    match_model_inference_presets,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Exact Weight & Parameter Compatibility Invariant
# ---------------------------------------------------------------------------


def test_default_model_weight_and_state_dict_compatibility() -> None:
    cfg = load_config(_REPO_ROOT / "configs" / "default.yaml")
    assert cfg.model.model_name == "TinkMind-1.3B"
    assert cfg.data.model_brand_name == "TinkMind"
    assert cfg.data.model_brand_zh == ""
    assert cfg.data.include_tinkmind_identity is True

    with torch.device("meta"):
        model = MyLLMLoopMoE(cfg.model)

    dedup_params = sum({id(p): p.numel() for p in model.parameters()}.values())
    assert dedup_params == 1_302_395_957

    sd = model.state_dict()
    assert len(sd) == 756
    loopmind_keys = [k for k in sd if "loopmind" in k.lower()]
    assert loopmind_keys == []


# ---------------------------------------------------------------------------
# 2. Backward Compatibility for Legacy LoopMind Metadata & Config Fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("legacy_val", "new_val", "expected"),
    [
        (False, None, False),
        (True, None, True),
        (False, True, True),
    ],
)
def test_load_config_legacy_include_loopmind_identity_and_model_name(
    tmp_path: Path,
    legacy_val: bool,
    new_val: bool | None,
    expected: bool,
) -> None:
    data_lines = [f"  include_loopmind_identity: {str(legacy_val).lower()}"]
    if new_val is not None:
        data_lines.append(f"  include_tinkmind_identity: {str(new_val).lower()}")

    cfg_path = tmp_path / "legacy.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "model:",
                "  model_name: LoopMind-1.3B",
                "  d_model: 1536",
                "data:",
                *data_lines,
                "",
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_config(cfg_path)
    assert cfg.model.model_name == "LoopMind-1.3B"
    assert cfg.data.include_tinkmind_identity is expected


def test_match_model_inference_presets_accepts_legacy_loopmind_name() -> None:
    presets_doc = load_inference_presets_file(_REPO_ROOT / "configs" / "inference_presets.yaml")
    legacy_mc = ModelConfig(model_name="LoopMind-1.3B", d_model=1536, max_seq_len=65536)

    matched = match_model_inference_presets(legacy_mc, presets_doc=presets_doc)
    assert matched["profile_key"] == "TinkMind-1.3B"
    assert matched["native_context_length"] == 65536
    assert matched["max_context_length"] == 131072
    assert matched["yarn_factor"] == 2.0
    assert set(matched["presets"].keys()) == {"low", "medium", "high"}


def test_model_manager_normalizes_legacy_loopmind_checkpoint_metadata(
    tmp_path: Path,
    make_tiny_app_config,
    create_synthetic_stage_checkpoint,
) -> None:
    cfg = make_tiny_app_config(tmp_path)
    ckpt_dir, _ = create_synthetic_stage_checkpoint(
        Path(cfg.train.checkpoints_dir) / "stage1" / "step_000010",
        cfg,
        stage="stage1",
        global_step=10,
    )

    ts_path = ckpt_dir / "trainer_state.json"
    ts = json.loads(ts_path.read_text(encoding="utf-8"))
    ts["config"]["model"]["model_name"] = "LoopMind-1.3B"
    ts_path.write_text(json.dumps(ts, ensure_ascii=False, indent=2), encoding="utf-8")

    # Also verify model_config.json fallback path normalizes legacy model_name.
    mc_ckpt_dir = Path(cfg.train.checkpoints_dir) / "stage2" / "step_000020"
    mc_ckpt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt_dir / "model.safetensors", mc_ckpt_dir / "model.safetensors")
    (mc_ckpt_dir / "model_config.json").write_text(
        json.dumps({"model_name": "LoopMind-1.3B", "d_model": 1536, "max_seq_len": 65536}),
        encoding="utf-8",
    )

    manager = ModelManager(cfg)
    listed = manager.list_checkpoints()
    assert len(listed) == 2
    for item in listed:
        assert item["model_name"] == "TinkMind-1.3B"
        assert item["model_group"] == "TinkMind-1.3B"

    by_id = {item["id"]: item for item in listed}
    assert by_id["stage2/step_000020"]["model_badge"] == "V1 · 1.3B · 64K→128K"

    extracted_ts, _ = manager._extract_model_config(ckpt_dir, cfg.model)
    assert extracted_ts.model_name == "TinkMind-1.3B"

    extracted_mc, _ = manager._extract_model_config(mc_ckpt_dir, cfg.model)
    assert extracted_mc.model_name == "TinkMind-1.3B"


# ---------------------------------------------------------------------------
# 3. Canonical Logo 01 Byte-for-Byte Parity & Monochrome Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_paths",
    [
        (
            "assets/tinkmind_favicon.svg",
            "web/tinkmind_favicon.svg",
            "TinkMind_Web/static/tinkmind_favicon.svg",
        ),
        (
            "assets/tinkmind_favicon.ico",
            "web/tinkmind_favicon.ico",
            "TinkMind_Web/static/tinkmind_favicon.ico",
        ),
        (
            "assets/tinkmind_logo_light.svg",
            "TinkMind_Web/static/tinkmind_logo_light.svg",
        ),
        (
            "assets/tinkmind_logo_dark.svg",
            "TinkMind_Web/static/tinkmind_logo_dark.svg",
        ),
        (
            "assets/tinkmind_icon.svg",
            "TinkMind_Web/static/tinkmind_icon.svg",
        ),
    ],
)
def test_logo01_byte_parity_across_assets_web_and_go_static(rel_paths: Tuple[str, ...]) -> None:
    blobs = []
    for rel in rel_paths:
        p = _REPO_ROOT / rel
        assert p.is_file(), f"Missing canonical asset: {rel}"
        data = p.read_bytes()
        assert len(data) > 0, f"Empty canonical asset: {rel}"
        blobs.append((rel, data))

    ref_rel, ref_data = blobs[0]
    for rel, data in blobs[1:]:
        assert data == ref_data, f"Byte-for-byte mismatch between {ref_rel} and {rel}"


@pytest.mark.parametrize(
    ("rel_svg", "expected_color"),
    [
        ("assets/tinkmind_icon.svg", "#0F172A"),
        ("assets/tinkmind_logo_light.svg", "#0F172A"),
        ("assets/tinkmind_logo_dark.svg", "#F8FAFC"),
        ("assets/tinkmind_favicon.svg", "#F8FAFC"),
    ],
)
def test_logo01_monochrome_svgs_exclude_logo02_blue_spark_colors(
    rel_svg: str,
    expected_color: str,
) -> None:
    text = (_REPO_ROOT / rel_svg).read_text(encoding="utf-8")
    upper = text.upper()
    assert "#2563EB" not in upper, f"{rel_svg} must not contain Logo 02 blue #2563EB"
    assert "#3B82F6" not in upper, f"{rel_svg} must not contain Logo 02 blue #3B82F6"
    assert expected_color.upper() in upper


# ---------------------------------------------------------------------------
# 4. Self-Contained HF Export Import & model_type Check (Zero myllm Imports)
# ---------------------------------------------------------------------------


def test_hf_export_self_contained_import_without_myllm(tmp_path: Path) -> None:
    hf_src_dir = _REPO_ROOT / "src" / "myllm" / "hf_export"
    expected_files = ("__init__.py", "configuration_tinkmind.py", "modeling_tinkmind.py")

    for fname in expected_files:
        src_file = hf_src_dir / fname
        assert src_file.is_file(), f"Missing HF export file: {src_file}"
        tree = ast.parse(src_file.read_text(encoding="utf-8"), filename=str(src_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("myllm"), (
                        f"{fname} imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("myllm"), (
                    f"{fname} imports from {node.module}"
                )

    isolated_pkg = tmp_path / "tinkmind_hf"
    isolated_pkg.mkdir()
    for fname in expected_files:
        shutil.copy2(hf_src_dir / fname, isolated_pkg / fname)

    probe_code = "\n".join(
        [
            "import sys",
            f"sys.path.insert(0, {str(tmp_path)!r})",
            "import torch",
            "from tinkmind_hf.configuration_tinkmind import TinkMindConfig",
            "from tinkmind_hf.modeling_tinkmind import TinkMindForCausalLM",
            "assert 'myllm' not in sys.modules",
            "assert TinkMindConfig.model_type == 'tinkmind'",
            "cfg = TinkMindConfig(vocab_size=64, hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64, n_prelude=1, n_core_layers=1, n_coda=1, n_loops=2, n_routed_experts=2, d_ff_expert=32, d_ff_shared_expert=32, engram_buckets=32, engram_dim=16)",
            "assert cfg.model_type == 'tinkmind'",
            "with torch.device('meta'):",
            "    m = TinkMindForCausalLM(cfg)",
            "assert m.config.model_type == 'tinkmind'",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe_code],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated HF import failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"


# ---------------------------------------------------------------------------
# 5. Identity Builders Semantic Guard
# ---------------------------------------------------------------------------


def test_tinkmind_identity_builders_semantic_guard() -> None:
    convs = build_tinkmind_identity_conversations()
    dpo_pairs = build_tinkmind_identity_dpo_pairs()
    assert len(convs) > 0
    assert len(dpo_pairs) > 0

    texts = []
    for conv in convs:
        for msg in conv:
            texts.append(str(msg.get("content", "")))
    for ctx_msgs, chosen, rejected in dpo_pairs:
        for msg in ctx_msgs:
            texts.append(str(msg.get("content", "")))
        texts.append(str(chosen))
        texts.append(str(rejected))

    assert any("TinkMind" in t for t in texts)

    forbidden_exact = (
        "灵环",
        "TinkMind（TinkMind）",
        "TinkMind (TinkMind)",
        "中文名叫「TinkMind」",
        "中文名：TinkMind",
        "Chinese name: TinkMind",
        "「TinkMind」",
    )
    for t in texts:
        assert "loopmind" not in t.lower(), f"Forbidden 'loopmind' found in: {t!r}"
        for bad in forbidden_exact:
            assert bad not in t, f"Forbidden phrase {bad!r} found in: {t!r}"
