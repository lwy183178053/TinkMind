from __future__ import annotations

import json
import logging
from pathlib import Path
import random
import signal
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import torch
import torch.nn as nn

from .checkpoint import CheckpointManager
from .controller import TrainingController
from .weights import load_base_safetensors, load_moe_bias_state_dict, unwrap_model

logger = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device_and_dtype(device_str: str, dtype_str: str) -> Tuple[torch.device, torch.dtype]:
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device(device_str)
    dtype = getattr(torch, dtype_str, torch.bfloat16)
    if not isinstance(dtype, torch.dtype):
        dtype = torch.bfloat16
    if device.type == "cpu" and dtype in (torch.bfloat16, torch.float16):
        dtype = torch.float32
    return device, dtype


def configure_cuda_backend(device: torch.device) -> None:
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def get_vram_gb(device: torch.device) -> Tuple[float, float]:
    if device.type != "cuda":
        return 0.0, 0.0
    alloc = float(torch.cuda.memory_allocated(device)) / (1024.0 ** 3)
    peak = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
    return alloc, peak


def maybe_compile_model(model: nn.Module, enabled: bool, device: torch.device) -> nn.Module:
    """
    Compile hot static regions of `MyLLMLoopMoE` in-place (Prelude/Coda blocks + Core `_run_loop_step` /
    `_run_core_layer`) without wrapping modules in `_orig_mod`, preserving clean `state_dict()` keys
    for safetensors I/O.
    """
    if not enabled or device.type != "cuda":
        return model
    try:
        if hasattr(model, "prelude") and hasattr(model, "coda") and hasattr(model, "core"):
            # Pre-probe native GQA SDPA & grouped_mm once outside any checkpoint context (0 Dynamo graph breaks)
            from ..model.attention import GQAAttention, _is_native_gqa_sdpa_fast
            from ..model.moe import FineGrainedMoE, _is_grouped_mm_supported, _moe_swiglu_from_gu

            gqa_fast_bf16 = _is_native_gqa_sdpa_fast(device, torch.bfloat16)
            gqa_fast_fp16 = _is_native_gqa_sdpa_fast(device, torch.float16)
            _is_grouped_mm_supported(device, torch.bfloat16)
            compiled_moe_swiglu = torch.compile(_moe_swiglu_from_gu)
            for mod in model.modules():
                if isinstance(mod, GQAAttention):
                    mod._native_gqa_fast_bf16 = gqa_fast_bf16
                    mod._native_gqa_fast_fp16 = gqa_fast_fp16
                elif isinstance(mod, FineGrainedMoE):
                    mod._compiled_swiglu_fn = compiled_moe_swiglu

            for block in model.prelude:
                block.compile()
            for block in model.coda:
                block.compile()
            model.core._run_loop_step = torch.compile(model.core._run_loop_step)
            if hasattr(model.core, "_run_core_layer"):
                n_needed = max(
                    32,
                    int(getattr(model.core, "n_core_layers", 8))
                    * int(getattr(model.core, "n_loops", 3))
                    * 2,
                )
                if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
                    cur_limit = int(getattr(torch._dynamo.config, "cache_size_limit", 8))
                    if cur_limit < n_needed:
                        torch._dynamo.config.cache_size_limit = n_needed
                model.core._run_core_layer = torch.compile(model.core._run_core_layer)
            if hasattr(model, "_compiled_ce_chunk_fn"):
                from ..model.architecture import _ce_chunk_loss_and_dlogits_compiled_target

                model._compiled_ce_chunk_fn = torch.compile(_ce_chunk_loss_and_dlogits_compiled_target)
            return model
        return torch.compile(model)
    except Exception as exc:
        print(f"[LoopMind] torch.compile unavailable on this platform ({exc}); continuing eagerly.")
        return model


def register_cli_signals(controller: TrainingController, label: str = "LoopMind") -> None:
    def _handler(signum, _frame) -> None:
        print(f"\n[{label}] Received signal {signum}; saving checkpoint and stopping cleanly...")
        controller.request_stop()

    signal.signal(signal.SIGINT, _handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handler)


def guard_flash_causal_only(
    mcfg: Any,
    model: Optional[nn.Module] = None,
    *,
    stage_label: str = "PostTrain",
) -> None:
    """Ensure `use_flash_causal_only` is False during post-training so padding/doc_ids masks are enforced."""
    targets: List[Any] = []
    seen_ids: set[int] = set()
    for obj in (mcfg, unwrap_model(model) if model is not None else None, model):
        if obj is None:
            continue
        cfg_obj = getattr(obj, "config", obj)
        if cfg_obj is not None and hasattr(cfg_obj, "use_flash_causal_only") and id(cfg_obj) not in seen_ids:
            seen_ids.add(id(cfg_obj))
            targets.append(cfg_obj)
    if any(bool(getattr(t, "use_flash_causal_only", False)) for t in targets):
        msg = (
            f"[{stage_label}] Disabling `use_flash_causal_only=True` inherited from pretrain "
            "config/checkpoint so padding and `doc_ids` attention masks are never bypassed."
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)
        for t in targets:
            t.use_flash_causal_only = False


def resolve_stage_base_checkpoint(
    checkpoints_dir: str | Path,
    *,
    prev_stages: Sequence[int],
    base_checkpoint: Optional[str] = None,
    resume_dir: Optional[Path] = None,
    require_base_weights: bool = True,
    missing_error_prefix: str = "Base checkpoint (model.safetensors) not found",
) -> Tuple[str, bool]:
    """
    Resolve the base checkpoint path for post-training stages (SFT/GRPO/DPO) from explicit arg,
    resumed `trainer_state.json`, or prior stage checkpoints, returning `(base_checkpoint, resume_has_weights)`.
    """
    resume_has_weights = (resume_dir is not None) and (resume_dir / "model.safetensors").exists()

    if base_checkpoint is None and resume_has_weights:
        assert resume_dir is not None
        ts_path = resume_dir / "trainer_state.json"
        if ts_path.exists():
            try:
                ts_data = json.loads(ts_path.read_text(encoding="utf-8"))
                orig_base = ts_data.get("base_checkpoint")
                if isinstance(orig_base, str) and orig_base.strip():
                    if (Path(orig_base.strip()) / "model.safetensors").is_file():
                        base_checkpoint = orig_base.strip()
            except Exception:
                pass

    if base_checkpoint is None:
        for prev_stage in prev_stages:
            mgr = CheckpointManager(checkpoints_dir, stage=prev_stage)
            cand = mgr.final_dir if mgr.final_dir.is_dir() else mgr.resolve_latest()
            if cand is not None and (cand / "model.safetensors").is_file():
                base_checkpoint = str(cand)
                break

    if base_checkpoint is None and resume_has_weights:
        base_checkpoint = str(resume_dir)

    if (not resume_has_weights or require_base_weights) and (
        base_checkpoint is None or not (Path(base_checkpoint) / "model.safetensors").is_file()
    ):
        raise FileNotFoundError(f"{missing_error_prefix}: {base_checkpoint}")
    return str(Path(base_checkpoint)), resume_has_weights


def load_stage_weights(
    model: nn.Module,
    ckpt_dir: str | Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Load `model.safetensors` and optional `moe_biases.pt` from a checkpoint directory."""
    ckpt_path = Path(ckpt_dir)
    load_base_safetensors(
        model,
        ckpt_path / "model.safetensors",
        target_device=device,
        target_dtype=dtype,
    )
    bias_file = ckpt_path / "moe_biases.pt"
    if bias_file.exists():
        load_moe_bias_state_dict(
            model,
            torch.load(bias_file, map_location="cpu", weights_only=True),
        )


def load_stage_resume_state(
    ckpt_mgr: CheckpointManager,
    resume_dir: Optional[Path],
    model: nn.Module,
    optimizer: Any,
    scheduler: Any,
    *,
    device: torch.device,
    schedule_total_steps: int,
    warmup_steps: int,
) -> Dict[str, Any]:
    """Load trainer resume checkpoint and reconcile WSD scheduler horizon overrides."""
    if resume_dir is None:
        return {
            "global_step": 0,
            "epoch": 0,
            "dataset_cursor": 0,
            "best_val": None,
            "metrics_history": [],
            "last_saved_step": -1,
        }
    loaded = ckpt_mgr.load_checkpoint(
        resume_dir,
        model,
        optimizer=optimizer,
        scheduler=scheduler,
        restore_rng=True,
        device=device,
    )
    ts = loaded["trainer_state"]
    global_step = int(ts.get("global_step", 0))
    if scheduler.total_steps != schedule_total_steps:
        scheduler.total_steps = schedule_total_steps
        scheduler.decay_start_step = max(
            scheduler.warmup_steps,
            min(schedule_total_steps, int(warmup_steps)),
        )
        scheduler._apply_lr(global_step)
    return {
        "global_step": global_step,
        "epoch": int(ts.get("epoch", 0)),
        "dataset_cursor": int(ts.get("dataset_cursor", 0)),
        "best_val": ts.get("best_val_loss"),
        "metrics_history": list(loaded.get("metrics_history", [])),
        "last_saved_step": global_step,
    }


def finalize_training_run(
    *,
    stopped: bool,
    stage: int,
    global_step: int,
    schedule_total_steps: int,
    last_saved_step: int,
    ckpt_mgr: CheckpointManager,
    controller: TrainingController,
    save_checkpoint_fn: Callable[[bool], Path],
) -> None:
    """Persist any unsaved final/stop checkpoint and transition controller state cleanly."""
    if stopped:
        if last_saved_step != global_step:
            save_checkpoint_fn(False)
        controller.set_state(
            "stopped",
            stage=stage,
            global_step=global_step,
            total_steps=schedule_total_steps,
        )
        return
    reached_end = global_step >= schedule_total_steps
    if last_saved_step != global_step:
        save_checkpoint_fn(reached_end)
    elif reached_end and not ckpt_mgr.final_dir.is_dir():
        step_d = ckpt_mgr.step_dir(global_step)
        if step_d.is_dir():
            ckpt_mgr.mark_final(step_d)
    controller.set_state(
        "completed",
        stage=stage,
        global_step=global_step,
        total_steps=schedule_total_steps,
    )
