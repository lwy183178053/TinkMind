from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import pytest
import torch
from safetensors.torch import save_file, save_model

from myllm.config import AppConfig, DataConfig, ModelConfig, ServeConfig, TrainConfig
from myllm.data.tokenizer import BilingualTokenizer, train_bilingual_tokenizer
from myllm.model.architecture import MyLLMLoopMoE

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_DEFAULT_SYNTHETIC_CORPUS = [
    "Hello world! Machine learning models process Chinese and English text cleanly.",
    "你好世界！LoopMind 灵环循环混合专家模型能够流畅地理解和生成中英文回答。",
    "Recurrent depth loops allow adaptive early exit per token.",
    "深度学习中的注意力机制和混合专家网络可以提升推理效率。",
] * 20


@pytest.fixture
def make_tiny_model_config() -> Callable[..., ModelConfig]:
    """Return a factory producing small, fast `ModelConfig` presets for unit/integration tests."""

    def _factory(preset: str = "base", **overrides: Any) -> ModelConfig:
        if preset == "base":
            cfg_kwargs: Dict[str, Any] = dict(
                vocab_size=256,
                d_model=64,
                max_seq_len=64,
                n_q_heads=4,
                n_kv_heads=2,
                head_dim=16,
                n_prelude=2,
                n_coda=2,
                n_core_layers=2,
                n_loops=4,
                d_ff_dense=128,
                n_shared_experts=1,
                n_routed_experts=8,
                top_k=2,
                d_ff_expert=64,
                engram_buckets=128,
                engram_dim=16,
                engram_conv_kernel=4,
                grad_checkpoint=False,
            )
        elif preset == "v1_3":
            cfg_kwargs = dict(
                model_name="LoopMind-1.3B-Tiny",
                vocab_size=256,
                d_model=64,
                max_seq_len=32,
                n_q_heads=4,
                n_kv_heads=2,
                head_dim=16,
                use_qk_norm=True,
                use_gated_attn=True,
                rope_theta=100000.0,
                yarn_factor=1.0,
                n_prelude=1,
                n_core_layers=2,
                n_coda=1,
                n_loops=3,
                active_loops=None,
                d_ff_dense=128,
                n_shared_experts=1,
                d_ff_shared_expert=96,
                n_routed_experts=6,
                top_k=2,
                d_ff_expert=48,
                engram_buckets=128,
                engram_dim=32,
                engram_conv_kernel=4,
                tie_word_embeddings=True,
                use_engram=True,
                use_moe=True,
                use_early_exit=True,
                use_memory_guided_halting=True,
                mgah_fast_prior=[0.70, 0.22, 0.08],
                mgah_deep_prior=[0.15, 0.30, 0.55],
                loop_independent_norm=True,
                loop_independent_router=True,
                loop_gated_update=True,
                residual_mode="attnres",
                init_mode="mup_depth_scaled",
                grad_checkpoint=False,
                coda_grad_checkpoint=False,
                use_chunked_ce=False,
                ce_chunk_size=16,
            )
        elif preset == "infer":
            n_loops = int(overrides.get("n_loops", 4))
            use_engram = bool(overrides.get("use_engram", True))
            cfg_kwargs = dict(
                model_name="LoopMind-Test",
                vocab_size=256,
                d_model=64,
                max_seq_len=64,
                n_q_heads=4,
                n_kv_heads=2,
                head_dim=16,
                use_qk_norm=True,
                use_gated_attn=False,
                rope_theta=50000.0,
                yarn_factor=1.0,
                yarn_original_max_position_embeddings=32,
                n_prelude=2,
                n_coda=2,
                n_core_layers=2,
                n_loops=n_loops,
                active_loops=None,
                early_exit_threshold=0.6,
                loop_kv_mode="reuse_loop0",
                d_ff_dense=96,
                n_shared_experts=1,
                d_ff_shared_expert=None,
                n_routed_experts=6,
                top_k=2,
                d_ff_expert=48,
                engram_buckets=128,
                engram_dim=16,
                engram_conv_kernel=4,
                use_engram=use_engram,
                use_moe=True,
                use_early_exit=True,
                use_memory_guided_halting=use_engram,
                mgah_fast_prior=[0.65, 0.23, 0.08, 0.04][:n_loops],
                mgah_deep_prior=[0.15, 0.20, 0.30, 0.35][:n_loops],
                loop_independent_norm=True,
                loop_independent_router=True,
                loop_gated_update=True,
                residual_mode="attnres",
                grad_checkpoint=False,
            )
        else:
            raise ValueError(f"Unknown tiny model preset: {preset!r}")

        cfg_kwargs.update(overrides)
        return ModelConfig(**cfg_kwargs)

    return _factory


@pytest.fixture
def tiny_model_config(make_tiny_model_config: Callable[..., ModelConfig]) -> ModelConfig:
    """Default tiny `ModelConfig` instance."""
    return make_tiny_model_config()


@pytest.fixture
def make_tiny_app_config(make_tiny_model_config: Callable[..., ModelConfig]) -> Callable[..., AppConfig]:
    """Return a factory producing `AppConfig` wired to `tmp_path` for serve or training tests."""

    def _factory(
        tmp_path: Path,
        *,
        preset: str = "serve",
        model_overrides: Optional[Dict[str, Any]] = None,
        data_overrides: Optional[Dict[str, Any]] = None,
        train_overrides: Optional[Dict[str, Any]] = None,
        serve_overrides: Optional[Dict[str, Any]] = None,
    ) -> AppConfig:
        if preset == "serve":
            m_defaults: Dict[str, Any] = dict(vocab_size=512, n_prelude=1, n_coda=1, n_core_layers=1, engram_buckets=256)
            d_defaults: Dict[str, Any] = dict(
                tokenizer_dir=str(tmp_path / "tokenizer"),
                vocab_size=512,
                max_seq_len=64,
            )
            t_defaults: Dict[str, Any] = dict(
                checkpoints_dir=str(tmp_path / "checkpoints"),
                logs_dir=str(tmp_path / "logs"),
                pretrain_total_steps=10,
                sft_total_steps=10,
                dpo_total_steps=10,
            )
            s_defaults: Dict[str, Any] = dict(
                web_dir=str(PROJECT_ROOT / "web"),
                default_device="cuda" if torch.cuda.is_available() else "cpu",
                default_max_new_tokens=12,
            )
        elif preset == "train":
            m_defaults = dict(max_seq_len=32)
            d_defaults = dict(
                raw_dir=str(tmp_path / "raw"),
                cleaned_dir=str(tmp_path / "cleaned"),
                tokenizer_dir=str(tmp_path / "tokenizer"),
                processed_dir=str(tmp_path / "processed"),
                vocab_size=256,
                max_seq_len=32,
                sft_max_seq_len=32,
                dpo_max_seq_len=32,
            )
            t_defaults = dict(
                seed=123,
                dtype="float32",
                device="cpu",
                checkpoints_dir=str(tmp_path / "checkpoints"),
                logs_dir=str(tmp_path / "logs"),
                pretrain_micro_batch_size=2,
                pretrain_grad_accum_steps=2,
                pretrain_total_steps=6,
                pretrain_warmup_steps=2,
                pretrain_phase_a_ratio=0.75,
                pretrain_eval_interval=3,
                pretrain_save_interval=3,
                pretrain_log_interval=1,
                pretrain_probe_interval=100,
                sft_micro_batch_size=2,
                sft_grad_accum_steps=2,
                sft_total_steps=4,
                sft_warmup_steps=1,
                sft_eval_interval=2,
                sft_save_interval=2,
                sft_replay_ratio=0.10,
                dpo_micro_batch_size=2,
                dpo_grad_accum_steps=2,
                dpo_total_steps=4,
                dpo_warmup_steps=1,
                dpo_eval_interval=2,
                dpo_save_interval=2,
            )
            s_defaults = {}
        else:
            raise ValueError(f"Unknown tiny app preset: {preset!r}")

        if model_overrides:
            m_defaults.update(model_overrides)
        if data_overrides:
            d_defaults.update(data_overrides)
        if train_overrides:
            t_defaults.update(train_overrides)
        if serve_overrides:
            s_defaults.update(serve_overrides)

        return AppConfig(
            model=make_tiny_model_config(**m_defaults),
            data=DataConfig(**d_defaults),
            train=TrainConfig(**t_defaults),
            serve=ServeConfig(**s_defaults),
        )

    return _factory


@pytest.fixture
def make_synthetic_tokenizer() -> Callable[..., BilingualTokenizer]:
    """Return a factory training a small deterministic `BilingualTokenizer` into `save_dir`."""

    def _factory(
        save_dir: Path,
        *,
        vocab_size: int = 512,
        corpus: Optional[Sequence[str]] = None,
        min_frequency: int = 1,
        include_reserved_specials: Optional[bool] = None,
    ) -> BilingualTokenizer:
        return train_bilingual_tokenizer(
            list(corpus) if corpus is not None else list(_DEFAULT_SYNTHETIC_CORPUS),
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            save_dir=save_dir,
            include_reserved_specials=include_reserved_specials,
        )

    return _factory


@pytest.fixture
def create_synthetic_stage_checkpoint() -> Callable[..., Tuple[Path, MyLLMLoopMoE]]:
    """Return a factory writing a synthetic stage checkpoint (`model.safetensors`, `moe_biases.pt`, `trainer_state.json`)."""

    def _factory(
        ckpt_dir: Path,
        cfg: AppConfig,
        *,
        stage: str = "stage1",
        global_step: int = 10,
        dtype: torch.dtype = torch.float32,
        seed: int = 42,
        moe_load_bias_fill: Optional[float] = None,
        mgah_stats: Optional[Tuple[float, float, float]] = None,
        extra_trainer_state: Optional[Dict[str, Any]] = None,
        dedup_tied_key: Optional[str] = None,
        model: Optional[MyLLMLoopMoE] = None,
    ) -> Tuple[Path, MyLLMLoopMoE]:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if model is None:
            torch.manual_seed(seed)
            model = MyLLMLoopMoE(cfg.model).to(dtype=dtype)

        with torch.no_grad():
            for layer in model.core.layers:
                if layer.use_moe:
                    layer.moe.load_bias = layer.moe.load_bias.float()
                    if moe_load_bias_fill is not None:
                        layer.moe.load_bias.fill_(float(moe_load_bias_fill))
            if mgah_stats is not None:
                model.mgah_score_mean.fill_(float(mgah_stats[0]))
                model.mgah_score_var.fill_(float(mgah_stats[1]))
                model.mgah_ema_initialized.fill_(float(mgah_stats[2]))

        if dedup_tied_key is not None:
            sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
            sd.pop(dedup_tied_key, None)
            save_file(sd, str(ckpt_dir / "model.safetensors"))
        else:
            save_model(model, str(ckpt_dir / "model.safetensors"))

        moe_biases = {
            f"{name}.load_bias": mod.load_bias.detach().cpu().clone()
            for name, mod in model.named_modules()
            if hasattr(mod, "load_bias") and isinstance(mod.load_bias, torch.Tensor)
        }
        if moe_biases:
            torch.save(moe_biases, str(ckpt_dir / "moe_biases.pt"))

        ts: Dict[str, Any] = {
            "stage": stage,
            "global_step": global_step,
            "config": cfg.to_dict(),
        }
        if extra_trainer_state:
            ts.update(extra_trainer_state)
        (ckpt_dir / "trainer_state.json").write_text(json.dumps(ts), encoding="utf-8")
        return ckpt_dir, model

    return _factory
