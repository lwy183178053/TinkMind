from __future__ import annotations

from functools import partial
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from ..config import AppConfig
from ..data.pretrain_pack import open_pretrain_dataset
from ..data.sft_dataset import SFTDataset, SFTReplayDataset, sft_collate_fn
from ..data.tokenizer import BilingualTokenizer
from ..model import MyLLMLoopMoE
from .checkpoint import CheckpointManager, CursorDataLoader
from .common import (
    append_jsonl as _append_jsonl,
    configure_cuda_backend,
    finalize_training_run,
    get_vram_gb,
    guard_flash_causal_only,
    load_stage_resume_state,
    load_stage_weights,
    resolve_device_and_dtype as _resolve_device_and_dtype,
    resolve_stage_base_checkpoint,
    seed_everything as _seed_everything,
)
from .controller import TrainingController
from .scheduler import WSDScheduler
from .weights import ensure_fp32_moe_biases, unwrap_model

logger = logging.getLogger(__name__)


def _guard_flash_causal_only(mcfg: Any, model: Optional[torch.nn.Module] = None) -> None:
    """Ensure `use_flash_causal_only` is False during SFT so padding/doc_ids masks are enforced."""
    guard_flash_causal_only(mcfg, model, stage_label="SFT")


def _raw_items_collate(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, Any]:
    """Pass raw variable-length samples through `CursorDataLoader` while exposing batch size."""
    return {"_len": torch.empty(len(batch), dtype=torch.uint8), "items": list(batch)}


def _pack_sorted_microbatches(
    items: Sequence[Dict[str, torch.Tensor]],
    max_padded_tokens: int,
    max_mb_size: int,
) -> List[List[Dict[str, torch.Tensor]]]:
    """
    Sort one optimizer step's samples descending by sequence length and greedily pack them
    into VRAM-bounded micro-batches so long 16K samples never bloat short QA samples.
    """
    ordered = sorted(items, key=lambda x: int(x["input_ids"].shape[0]), reverse=True)
    budget = max(1, int(max_padded_tokens))
    cap = max(1, int(max_mb_size))
    groups: List[List[Dict[str, torch.Tensor]]] = []
    cur: List[Dict[str, torch.Tensor]] = []
    cur_max = 0
    for item in ordered:
        seq_len = int(item["input_ids"].shape[0])
        new_max = max(cur_max, seq_len)
        if cur and (len(cur) >= cap or new_max * (len(cur) + 1) > budget):
            groups.append(cur)
            cur = [item]
            cur_max = seq_len
        else:
            cur.append(item)
            cur_max = new_max
    if cur:
        groups.append(cur)
    return groups


def _resolve_pretrain_replay_dataset(
    proc_dir: Path,
) -> Tuple[Optional[Dataset], Optional[str], List[Path]]:
    """
    Discover pretrain replay data for Stage 2 SFT.

    Searches `proc_dir` completely first (`pretrain_train_meta.json`, bucket manifests,
    `bucket_*/pretrain_train_meta.json`) before falling back to `proc_dir.parent` (`data/`).
    """
    repo_root = Path(__file__).resolve().parents[3]
    search_roots: List[Path] = [proc_dir]
    if proc_dir.parent != proc_dir:
        search_roots.append(proc_dir.parent)

    searched_paths: List[Path] = []
    for root in search_roots:
        pre_meta = root / "pretrain_train_meta.json"
        searched_paths.append(pre_meta)
        if pre_meta.is_file():
            ds = open_pretrain_dataset(root, split="train")
            if ds is not None:
                return ds, str(root), searched_paths

        for cand_name in ("pretrain_buckets.json", "replay_buckets.json", "buckets.json"):
            cand_json = root / cand_name
            searched_paths.append(cand_json)
            if not cand_json.is_file():
                continue
            try:
                manifest = json.loads(cand_json.read_text(encoding="utf-8"))
                raw_buckets = manifest.get("buckets") if isinstance(manifest, dict) else manifest
            except Exception as exc:
                logger.warning("[SFT] Failed to parse pretrain manifest %s: %s", cand_json, exc)
                continue
            if not isinstance(raw_buckets, list) or not raw_buckets:
                continue

            resolved_dirs: List[Path] = []
            seen_dirs: set[str] = set()
            for entry in raw_buckets:
                raw_entry = (
                    entry.get("path") or entry.get("dir")
                    if isinstance(entry, dict)
                    else str(entry)
                )
                if not raw_entry:
                    continue
                b_path = Path(str(raw_entry))
                cands = (
                    [b_path]
                    if b_path.is_absolute()
                    else [
                        cand_json.parent / b_path,
                        repo_root / b_path,
                        Path.cwd() / b_path,
                        cand_json.parent / b_path.name,
                    ]
                )
                for cand_dir in cands:
                    if (cand_dir / "pretrain_train_meta.json").is_file():
                        key = str(cand_dir.resolve()).lower()
                        if key not in seen_dirs:
                            seen_dirs.add(key)
                            resolved_dirs.append(cand_dir)
                        break

            if resolved_dirs:
                # Prefer bucket_4k / bucket_8k ordering first when concatenating multiple shards
                def _bucket_rank(p: Path) -> Tuple[int, str]:
                    n = p.name.lower()
                    if "4k" in n:
                        return (0, n)
                    if "8k" in n:
                        return (1, n)
                    return (2, n)

                resolved_dirs.sort(key=_bucket_rank)
                ds = open_pretrain_dataset(resolved_dirs, split="train")
                if ds is not None:
                    desc = f"{cand_json} ({', '.join(d.name for d in resolved_dirs)})"
                    return ds, desc, searched_paths

        bucket_pattern = root / "bucket_*" / "pretrain_train_meta.json"
        searched_paths.append(bucket_pattern)
        bucket_metas = sorted(root.glob("bucket_*/pretrain_train_meta.json"), key=lambda p: p.parent.name)
        if bucket_metas:
            ds = open_pretrain_dataset(root, split="train")
            if ds is not None:
                return ds, str(root), searched_paths

    return None, None, searched_paths


def build_full_param_groups(
    model: torch.nn.Module,
    weight_decay: float,
) -> tuple[List[Dict[str, Any]], List[torch.nn.Parameter]]:
    """Unfreeze 100% of parameters and separate 2D matrix weights from no-decay params."""
    for p in model.parameters():
        p.requires_grad_(True)
    decay_params: List[torch.nn.Parameter] = []
    no_decay_params: List[torch.nn.Parameter] = []
    seen_ids: set[int] = set()
    for pname, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if (
            p.ndim >= 2
            and "tok_embeddings" not in pname
            and "lm_head" not in pname
            and "engram" not in pname
        ):
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    trainable = decay_params + no_decay_params
    groups = [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return groups, trainable


class SFTTrainer:
    """
    Stage 2 Pure Full-Parameter SFT Trainer with assistant-only loss masking,
    intra-step length-sorted token-budget microbatching, pretraining replay (`SFTReplayDataset`),
    frozen MGAH EMA, and full atomic pause/resume checkpointing.
    """

    def __init__(
        self,
        config: AppConfig,
        controller: Optional[TrainingController] = None,
        resume: Optional[str] = None,
        base_checkpoint: Optional[str] = None,
        max_steps: Optional[int] = None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        tokenizer: Optional[BilingualTokenizer] = None,
    ) -> None:
        self.config = config
        self.tcfg = config.train
        self.mcfg = config.model
        self.dcfg = config.data
        self.controller = controller or TrainingController()
        _guard_flash_causal_only(self.mcfg)

        _seed_everything(self.tcfg.seed)
        self.device, self.dtype = _resolve_device_and_dtype(self.tcfg.device, self.tcfg.dtype)
        self.use_amp = self.device.type == "cuda" and self.dtype in (torch.bfloat16, torch.float16)
        configure_cuda_backend(self.device)

        self.schedule_total_steps = int(self.tcfg.sft_total_steps)
        self.target_steps = (
            min(int(max_steps), self.schedule_total_steps)
            if max_steps is not None
            else self.schedule_total_steps
        )

        self.ckpt_mgr = CheckpointManager(
            self.tcfg.checkpoints_dir,
            stage=2,
            keep_last=self.tcfg.keep_last_checkpoints,
        )
        resume_dir = self.ckpt_mgr.resolve_resume(resume)
        self.base_checkpoint, resume_has_weights = resolve_stage_base_checkpoint(
            self.tcfg.checkpoints_dir,
            prev_stages=(1,),
            base_checkpoint=base_checkpoint,
            resume_dir=resume_dir,
            require_base_weights=False,
            missing_error_prefix="Stage 1 base checkpoint (model.safetensors) not found",
        )

        master_dtype = torch.float32 if self.use_amp else self.dtype
        self.model = MyLLMLoopMoE(self.mcfg)
        if not resume_has_weights:
            load_stage_weights(
                self.model,
                self.base_checkpoint,
                device=self.device,
                dtype=master_dtype,
            )

        _guard_flash_causal_only(self.mcfg, self.model)
        self.model.to(device=self.device, dtype=master_dtype)
        if self.mcfg.tie_word_embeddings:
            self.model.tie_weights()
        ensure_fp32_moe_biases(self.model)

        param_groups, self._trainable_params = build_full_param_groups(
            self.model, weight_decay=float(self.tcfg.sft_weight_decay)
        )
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=float(self.tcfg.sft_lr),
            betas=(0.9, 0.95),
        )
        self.scheduler = WSDScheduler(
            self.optimizer,
            total_steps=self.schedule_total_steps,
            warmup_steps=self.tcfg.sft_warmup_steps,
            decay_start_step=self.tcfg.sft_warmup_steps,
            min_lr_ratio=self.tcfg.sft_min_lr_ratio,
        )

        self.logs_dir = Path(self.tcfg.logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.logs_dir / "metrics_stage2.jsonl"

        resume_state = load_stage_resume_state(
            self.ckpt_mgr,
            resume_dir,
            self.model,
            self.optimizer,
            self.scheduler,
            device=self.device,
            schedule_total_steps=self.schedule_total_steps,
            warmup_steps=int(self.tcfg.sft_warmup_steps),
        )
        self.global_step: int = resume_state["global_step"]
        self.epoch: int = resume_state["epoch"]
        self.dataset_cursor: int = resume_state["dataset_cursor"]
        self.best_val_loss: Optional[float] = resume_state["best_val"]
        self.metrics_history: List[Dict[str, Any]] = resume_state["metrics_history"]
        self._last_saved_step: int = resume_state["last_saved_step"]

        if tokenizer is not None:
            self.tokenizer: Optional[BilingualTokenizer] = tokenizer
        else:
            tok_json = Path(self.dcfg.tokenizer_dir) / "tokenizer.json"
            self.tokenizer = BilingualTokenizer.load(self.dcfg.tokenizer_dir) if tok_json.exists() else None

        if train_dataset is None:
            proc_dir = Path(self.dcfg.processed_dir)
            sft_train_path = proc_dir / "sft_train.jsonl"
            sft_ds = SFTDataset(
                sft_train_path,
                max_seq_len=self.dcfg.sft_max_seq_len,
                pad_token_id=self.mcfg.pad_token_id,
                pad_to_max_len=False,
                tokenizer=self.tokenizer,
            )
            pre_ds, replay_src, searched_paths = _resolve_pretrain_replay_dataset(proc_dir)
            if pre_ds is not None:
                logger.info(
                    "[SFT] Loaded pretrain replay source: %s (total_seqs=%d, replay_ratio=%.4f)",
                    replay_src,
                    len(pre_ds),
                    float(self.tcfg.sft_replay_ratio),
                )
            elif float(self.tcfg.sft_replay_ratio) > 0.0:
                logger.warning(
                    "[SFT] sft_replay_ratio=%.4f > 0, but no pretrain replay dataset/buckets were found "
                    "(searched: %s); pretrain replay is disabled (0%% replay).",
                    float(self.tcfg.sft_replay_ratio),
                    ", ".join(str(p) for p in searched_paths),
                )
            train_dataset = SFTReplayDataset(
                sft_dataset=sft_ds,
                pretrain_dataset=pre_ds,
                replay_ratio=float(self.tcfg.sft_replay_ratio),
                max_seq_len=self.dcfg.sft_max_seq_len,
            )

        if val_dataset is None:
            sft_val_path = Path(self.dcfg.processed_dir) / "sft_val.jsonl"
            if sft_val_path.exists():
                val_dataset = SFTDataset(
                    sft_val_path,
                    max_seq_len=self.dcfg.sft_max_seq_len,
                    pad_token_id=self.mcfg.pad_token_id,
                    pad_to_max_len=False,
                    tokenizer=self.tokenizer,
                )

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        self._collate_fn = partial(sft_collate_fn, pad_token_id=self.mcfg.pad_token_id)
        self._dynamic_token_budget = max(0, int(getattr(self.tcfg, "sft_dynamic_token_budget", 0)))
        self._dynamic_max_mb = max(1, int(getattr(self.tcfg, "sft_max_micro_batch_size", 16)))
        self._eff_batch_size = max(
            1, int(self.tcfg.sft_micro_batch_size) * max(1, int(self.tcfg.sft_grad_accum_steps))
        )
        if self._dynamic_token_budget > 0:
            self.cursor_loader = CursorDataLoader(
                self.train_dataset,
                batch_size=self._eff_batch_size,
                collate_fn=_raw_items_collate,
                seed=self.tcfg.seed,
                epoch=self.epoch,
                cursor=self.dataset_cursor,
                shuffle=True,
            )
        else:
            self.cursor_loader = CursorDataLoader(
                self.train_dataset,
                batch_size=self.tcfg.sft_micro_batch_size,
                collate_fn=self._collate_fn,
                seed=self.tcfg.seed,
                epoch=self.epoch,
                cursor=self.dataset_cursor,
                shuffle=True,
            )

    def _save_checkpoint(self, is_final: bool = False) -> Path:
        ckpt_dir = self.ckpt_mgr.save_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            global_step=self.global_step,
            epoch=self.epoch,
            dataset_cursor=self.dataset_cursor,
            phase="SFT",
            best_val_loss=self.best_val_loss,
            config=self.config,
            metrics_history=self.metrics_history,
            base_checkpoint=self.base_checkpoint,
            is_final=is_final,
        )
        self._last_saved_step = self.global_step
        return ckpt_dir

    @torch.no_grad()
    def evaluate(self, max_batches: int = 20) -> Optional[float]:
        if self.val_dataset is None or len(self.val_dataset) == 0:
            return None
        was_training = self.model.training
        self.model.eval()

        loader = DataLoader(
            self.val_dataset,
            batch_size=self.tcfg.sft_micro_batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=self._collate_fn,
        )
        losses: List[float] = []
        for idx, batch in enumerate(loader):
            if idx >= max_batches:
                break
            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp
            ):
                out = self.model(
                    input_ids=batch["input_ids"].to(self.device, non_blocking=True),
                    labels=batch["labels"].to(self.device, non_blocking=True),
                    doc_ids=batch["doc_ids"].to(self.device, non_blocking=True),
                    attention_mask=batch["attention_mask"].to(self.device, non_blocking=True),
                    phase="B",
                    early_exit_beta=float(self.mcfg.early_exit_beta),
                    p_prior=self.tcfg.phase_b_prior,
                )
            if out.ce_loss is not None:
                losses.append(float(out.ce_loss.item()))

        if was_training:
            self.model.train()
        if not losses:
            return None
        val_loss = float(sum(losses) / len(losses))
        if self.best_val_loss is None or val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
        return val_loss

    def train(self) -> Dict[str, Any]:
        self.controller.set_state(
            "running",
            stage=2,
            phase="SFT",
            global_step=self.global_step,
            total_steps=self.schedule_total_steps,
        )
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        accum_steps = max(1, int(self.tcfg.sft_grad_accum_steps))
        eval_interval = max(1, int(self.tcfg.sft_eval_interval))
        save_interval = max(1, int(self.tcfg.sft_save_interval))

        stopped = False
        try:
            while self.global_step < self.target_steps:
                def _on_pause() -> None:
                    if self._last_saved_step != self.global_step:
                        self._save_checkpoint(is_final=False)

                if self.controller.wait_if_paused(on_pause=_on_pause):
                    stopped = True
                    break

                step_t0 = time.perf_counter()
                self.model.train()
                self.optimizer.zero_grad(set_to_none=True)

                sum_loss_t = torch.zeros((), device=self.device, dtype=torch.float32)
                sum_ce_t = torch.zeros((), device=self.device, dtype=torch.float32)
                sum_aux_t = torch.zeros((), device=self.device, dtype=torch.float32)
                sum_z_t = torch.zeros((), device=self.device, dtype=torch.float32)
                sum_kl_t = torch.zeros((), device=self.device, dtype=torch.float32)
                sum_exp_loops_t = torch.zeros((), device=self.device, dtype=torch.float32)
                sum_mgah_conf_t = torch.zeros((), device=self.device, dtype=torch.float32)
                sum_mgah_corr_t = torch.zeros((), device=self.device, dtype=torch.float32)
                mgah_weight_sum = 0.0
                per_loop_ce_acc: Optional[torch.Tensor] = None
                exit_probs_acc: Optional[torch.Tensor] = None
                moe_loads_acc: Optional[torch.Tensor] = None
                router_ent_acc: Optional[torch.Tensor] = None
                hidden_delta_acc: Optional[torch.Tensor] = None
                gate_means_acc: Optional[torch.Tensor] = None
                step_tokens = 0

                if self._dynamic_token_budget > 0:
                    raw_step, new_epoch, new_cursor = self.cursor_loader.next_batch()
                    self.epoch = new_epoch
                    self.dataset_cursor = new_cursor
                    raw_items: List[Dict[str, torch.Tensor]] = raw_step["items"]
                    total_items = max(1, len(raw_items))
                    packed_groups = _pack_sorted_microbatches(
                        raw_items,
                        max_padded_tokens=self._dynamic_token_budget,
                        max_mb_size=self._dynamic_max_mb,
                    )
                    micro_batches = [
                        (self._collate_fn(grp), float(len(grp)) / float(total_items))
                        for grp in packed_groups
                    ]
                else:
                    fixed_w = 1.0 / float(accum_steps)
                    micro_batches = []
                    for _ in range(accum_steps):
                        batch, new_epoch, new_cursor = self.cursor_loader.next_batch()
                        self.epoch = new_epoch
                        self.dataset_cursor = new_cursor
                        micro_batches.append((batch, fixed_w))

                for batch, mb_weight in micro_batches:
                    step_tokens += int(batch["attention_mask"].sum().item())
                    input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                    labels = batch["labels"].to(self.device, non_blocking=True)
                    doc_ids = batch["doc_ids"].to(self.device, non_blocking=True)
                    attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)

                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp
                    ):
                        out = self.model(
                            input_ids=input_ids,
                            labels=labels,
                            doc_ids=doc_ids,
                            attention_mask=attention_mask,
                            phase="B",
                            early_exit_beta=float(self.mcfg.early_exit_beta),
                            p_prior=self.tcfg.phase_b_prior,
                            update_mgah_ema=False,
                        )
                    assert out.loss is not None
                    (out.loss * mb_weight).backward()

                    with torch.no_grad():
                        sum_loss_t.add_(out.loss.detach().float(), alpha=mb_weight)
                        if out.ce_loss is not None:
                            sum_ce_t.add_(out.ce_loss.detach().float(), alpha=mb_weight)
                        sum_aux_t.add_(out.aux_loss.detach().float(), alpha=mb_weight)
                        sum_z_t.add_(out.z_loss.detach().float(), alpha=mb_weight)
                        sum_kl_t.add_(out.kl_loss.detach().float(), alpha=mb_weight)
                        sum_exp_loops_t.add_(out.expected_loops.detach().float(), alpha=mb_weight)
                        if out.mgah_mem_conf is not None and out.mgah_exit_corr is not None:
                            sum_mgah_conf_t.add_(out.mgah_mem_conf.detach().float(), alpha=mb_weight)
                            sum_mgah_corr_t.add_(out.mgah_exit_corr.detach().float(), alpha=mb_weight)
                            mgah_weight_sum += mb_weight

                        if out.per_loop_ce is not None:
                            t = out.per_loop_ce.detach().float()
                            per_loop_ce_acc = (t * mb_weight) if per_loop_ce_acc is None else per_loop_ce_acc.add_(t, alpha=mb_weight)
                        ep = out.exit_probs.detach().float()
                        exit_probs_acc = (ep * mb_weight) if exit_probs_acc is None else exit_probs_acc.add_(ep, alpha=mb_weight)
                        ml = out.moe_loads.detach().float()
                        moe_loads_acc = (ml * mb_weight) if moe_loads_acc is None else moe_loads_acc.add_(ml, alpha=mb_weight)
                        re_t = out.router_entropy.detach().float()
                        router_ent_acc = (re_t * mb_weight) if router_ent_acc is None else router_ent_acc.add_(re_t, alpha=mb_weight)
                        hd = out.hidden_delta.detach().float()
                        hidden_delta_acc = (hd * mb_weight) if hidden_delta_acc is None else hidden_delta_acc.add_(hd, alpha=mb_weight)
                        gm = out.gate_means.detach().float()
                        gate_means_acc = (gm * mb_weight) if gate_means_acc is None else gate_means_acc.add_(gm, alpha=mb_weight)

                torch.nn.utils.clip_grad_norm_(self._trainable_params, float(self.tcfg.sft_grad_clip))
                self.optimizer.step()
                with torch.no_grad():
                    unwrap_model(self.model).update_load_bias()

                self.global_step += 1
                self.scheduler.step(self.global_step)

                vec_items = (
                    ("per_loop_ce", per_loop_ce_acc),
                    ("exit_probs", exit_probs_acc),
                    ("moe_loads", moe_loads_acc),
                    ("router_entropy", router_ent_acc),
                    ("hidden_delta", hidden_delta_acc),
                    ("gate_means", gate_means_acc),
                )
                pack_parts = [
                    torch.stack(
                        (
                            sum_loss_t,
                            sum_ce_t,
                            sum_aux_t,
                            sum_z_t,
                            sum_kl_t,
                            sum_exp_loops_t,
                            sum_mgah_conf_t,
                            sum_mgah_corr_t,
                        )
                    )
                ]
                for _, acc in vec_items:
                    if acc is not None:
                        pack_parts.append(acc.reshape(-1))
                metrics_cpu = torch.cat(pack_parts).cpu()
                sum_loss, sum_ce, sum_aux, sum_z, sum_kl, sum_exp_loops, sum_mgah_conf, sum_mgah_corr = (
                    metrics_cpu[:8].tolist()
                )
                offset = 8
                vec_out: Dict[str, Any] = {}
                for key, acc in vec_items:
                    if acc is None:
                        vec_out[key] = []
                    else:
                        n = acc.numel()
                        vec_out[key] = metrics_cpu[offset : offset + n].reshape(acc.shape).tolist()
                        offset += n

                elapsed = max(1e-6, time.perf_counter() - step_t0)
                lr_val = float(self.optimizer.param_groups[0]["lr"])
                vram_alloc, vram_peak = get_vram_gb(self.device)

                metrics: Dict[str, Any] = {
                    "stage": 2,
                    "step": self.global_step,
                    "total_steps": self.schedule_total_steps,
                    "epoch": self.epoch,
                    "dataset_cursor": self.dataset_cursor,
                    "phase": "SFT",
                    "loss": sum_loss,
                    "ce_loss": sum_ce,
                    "aux_loss": sum_aux,
                    "z_loss": sum_z,
                    "kl_loss": sum_kl,
                    "per_loop_ce": vec_out["per_loop_ce"],
                    "exit_probs": vec_out["exit_probs"],
                    "expected_loops": sum_exp_loops,
                    "moe_loads": vec_out["moe_loads"],
                    "router_entropy": vec_out["router_entropy"],
                    "hidden_delta": vec_out["hidden_delta"],
                    "gate_means": vec_out["gate_means"],
                    "lr": lr_val,
                    "vram_allocated_gb": vram_alloc,
                    "vram_peak_gb": vram_peak,
                    "tokens_per_sec": float(step_tokens) / elapsed,
                    "timestamp": time.time(),
                }
                if mgah_weight_sum > 0.0:
                    metrics["mgah_mem_conf"] = sum_mgah_conf / mgah_weight_sum
                    metrics["mgah_exit_corr"] = sum_mgah_corr / mgah_weight_sum

                if self.global_step % eval_interval == 0:
                    val_loss = self.evaluate()
                    if val_loss is not None:
                        metrics["val_loss"] = val_loss

                self.metrics_history.append(metrics)
                _append_jsonl(self.log_path, metrics)
                self.controller.emit_metrics(metrics)

                if self.global_step % save_interval == 0:
                    self._save_checkpoint(is_final=(self.global_step >= self.schedule_total_steps))

                if self.controller.is_stop_requested():
                    stopped = True
                    break

            finalize_training_run(
                stopped=stopped,
                stage=2,
                global_step=self.global_step,
                schedule_total_steps=self.schedule_total_steps,
                last_saved_step=self._last_saved_step,
                ckpt_mgr=self.ckpt_mgr,
                controller=self.controller,
                save_checkpoint_fn=lambda is_final: self._save_checkpoint(is_final=is_final),
            )
        except Exception as exc:
            self.controller.set_state(
                "error",
                stage=2,
                global_step=self.global_step,
                total_steps=self.schedule_total_steps,
                error=str(exc),
            )
            raise

        return {
            "stage": 2,
            "global_step": self.global_step,
            "stopped": stopped,
            "best_val_loss": self.best_val_loss,
            "checkpoint": str(self.ckpt_mgr.resolve_latest() or ""),
        }
