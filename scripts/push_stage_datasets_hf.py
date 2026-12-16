"""Stage-mapped HuggingFace dataset uploader & pre-flight validator for TinkMind-1.3B (Sole Official V1).

Uploads upgraded post-training stage files (`sft_*`, `grpo_*`, `dpo_*`, `raw/*`, `manifest.json`,
`stage_dataset_manifest.json`) to `applewen/tinkmind-datasets` (public, **strictly NO README.md**)
while preserving all existing pretrain `buckets/*`, `tokenizer/`, `search_agent/`, `specialty/`, and
`dataset_manifest.json` completely untouched!

Security & Safety:
  - NEVER hardcodes any HF token, password, or private email. Reads token ONLY from
    `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` env vars or `huggingface_hub.get_token()`.
  - Enforces a hard pre-upload NO-`README.md` guard AND post-upload `list_repo_files()`
    assertion on the public HF dataset repo.
  - Enforces strict causal-shift alignment (`bad_align == 0`, vocab bounds `[0, 49152)`) on every
    tokenized SFT/DPO JSONL and schema validation on GRPO JSONLs before uploading.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTHONUNBUFFERED", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from audit_datasets import VOCAB_SIZE, audit_grpo_jsonl, audit_tokenized_jsonl  # noqa: E402
from push_dataset_hf import (  # noqa: E402
    _is_readme_path,
    _sha256_file,
    resolve_hf_token,
    validate_no_readme_in_paths,
    verify_no_remote_readme,
)

DEFAULT_DATASET_REPO = "applewen/tinkmind-datasets"

PRESERVED_UNTOUCHED_PATHS = (
    "buckets/*",
    "tokenizer/",
    "search_agent/",
    "specialty/",
    "dataset_manifest.json",
)


def build_posttrain_upload_plan(
    posttrain_dir: Path,
    repo_id: str = DEFAULT_DATASET_REPO,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Validate post-training files (bad_align == 0, GRPO schema, zero README*) and build upload plan."""
    if not posttrain_dir.is_dir():
        raise FileNotFoundError(f"Posttrain directory not found: {posttrain_dir}")

    # Guard against any README* inside posttrain_dir
    all_local = [p.relative_to(posttrain_dir).as_posix() for p in posttrain_dir.rglob("*") if p.is_file()]
    validate_no_readme_in_paths(all_local, repo_id=repo_id)

    audits: Dict[str, Any] = {}
    for fname, kind in (
        ("sft_train.jsonl", "sft"),
        ("sft_val.jsonl", "sft"),
        ("dpo_train.jsonl", "dpo"),
        ("dpo_val.jsonl", "dpo"),
    ):
        res = audit_tokenized_jsonl(posttrain_dir / fname, kind=kind, vocab_size=VOCAB_SIZE)
        audits[fname] = res
        if not res["ok"]:
            raise ValueError(f"Pre-upload audit failed for {fname}: {res}")

    for fname in ("grpo_train.jsonl", "grpo_val.jsonl"):
        res = audit_grpo_jsonl(posttrain_dir / fname)
        audits[fname] = res
        if not res["ok"]:
            raise ValueError(f"Pre-upload GRPO audit failed for {fname}: {res}")

    required_files = [
        ("sft_train.jsonl", "posttrain/sft_train.jsonl"),
        ("sft_val.jsonl", "posttrain/sft_val.jsonl"),
        ("grpo_train.jsonl", "posttrain/grpo_train.jsonl"),
        ("grpo_val.jsonl", "posttrain/grpo_val.jsonl"),
        ("dpo_train.jsonl", "posttrain/dpo_train.jsonl"),
        ("dpo_val.jsonl", "posttrain/dpo_val.jsonl"),
        ("manifest.json", "posttrain/manifest.json"),
        ("raw/sft_train_raw.jsonl", "posttrain/raw/sft_train_raw.jsonl"),
        ("raw/sft_val_raw.jsonl", "posttrain/raw/sft_val_raw.jsonl"),
        ("raw/dpo_train_raw.jsonl", "posttrain/raw/dpo_train_raw.jsonl"),
        ("raw/dpo_val_raw.jsonl", "posttrain/raw/dpo_val_raw.jsonl"),
    ]

    plan: List[Dict[str, Any]] = []
    for rel_local, remote_path in required_files:
        lp = posttrain_dir / rel_local
        if not lp.is_file():
            raise FileNotFoundError(f"Missing required posttrain artifact: {lp}")
        plan.append(
            {
                "local_path": str(lp),
                "remote_path": remote_path,
                "size_bytes": lp.stat().st_size,
                "sha256": _sha256_file(lp),
            }
        )

    validate_no_readme_in_paths([item["remote_path"] for item in plan], repo_id=repo_id)

    pt_manifest_data: Dict[str, Any] = {}
    pt_manifest_path = posttrain_dir / "manifest.json"
    if pt_manifest_path.is_file():
        try:
            pt_manifest_data = json.loads(pt_manifest_path.read_text(encoding="utf-8"))
        except Exception:
            pt_manifest_data = {}
    sft_max_len = int(pt_manifest_data.get("sft_max_seq_len", 16384))
    dpo_max_len = int(pt_manifest_data.get("dpo_max_seq_len", 6144))

    manifest = {
        "schema_version": 2,
        "model": "TinkMind-1.3B",
        "vocab_size": VOCAB_SIZE,
        "repo_id": repo_id,
        "no_readme_enforced": True,
        "preserved_untouched_paths": list(PRESERVED_UNTOUCHED_PATHS),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stages": {
            "stage1a": {"hf_path": "buckets/bucket_000..004", "seq_len": 4096, "tokens": "10B"},
            "stage1b": {"hf_path": "buckets/bucket_005..008", "seq_len": 4096, "tokens": "8B"},
            "stage1c": {"hf_path": "buckets/bucket_64k_000..001", "seq_len": 65536, "tokens": "4B"},
            "stage2_sft": {"hf_path": "posttrain/sft_{train,val}.jsonl", "max_seq_len": sft_max_len, "bad_align": 0},
            "stage3_grpo": {
                "hf_path": "posttrain/grpo_{train,val}.jsonl",
                "verifiers": [
                    "math_exact",
                    "python_unittest",
                    "tool_call",
                    "tool_response_faithful",
                    "no_tool_call",
                    "ifeval_constraints",
                ],
            },
            "stage4_dpo": {"hf_path": "posttrain/dpo_{train,val}.jsonl", "max_seq_len": dpo_max_len, "bad_align": 0},
        },
        "files": [
            {
                "remote_path": item["remote_path"],
                "size_bytes": item["size_bytes"],
                "sha256": item["sha256"],
            }
            for item in plan
        ],
        "audits": {
            k: {"rows": v["rows"], "ok": v["ok"], "bad_align": v.get("bad_align", 0)}
            for k, v in audits.items()
        },
    }
    return plan, manifest


def push_posttrain_stage_dataset(
    posttrain_dir: Path,
    *,
    repo_id: str = DEFAULT_DATASET_REPO,
    dry_run: bool = False,
    verify_remote: bool = True,
    api: Any = None,
) -> Dict[str, Any]:
    plan, stage_manifest = build_posttrain_upload_plan(posttrain_dir, repo_id=repo_id)
    if dry_run:
        return {"dry_run": True, "repo_id": repo_id, "planned_files": len(plan), "manifest": stage_manifest}

    if api is None:
        from huggingface_hub import HfApi

        token = resolve_hf_token()
        if not token:
            raise RuntimeError("HF_TOKEN / HUGGING_FACE_HUB_TOKEN not set and no cached HF login found.")
        api = HfApi(token=token)

    validate_no_readme_in_paths([item["remote_path"] for item in plan] + ["stage_dataset_manifest.json"], repo_id=repo_id)

    for item in plan:
        print(f"[hf_upload] Uploading {item['remote_path']} ({item['size_bytes']/1e6:.2f} MB)...", flush=True)
        api.upload_file(
            path_or_fileobj=item["local_path"],
            path_in_repo=item["remote_path"],
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Sync TinkMind-1.3B {item['remote_path']}",
        )

    manifest_bytes = (json.dumps(stage_manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    api.upload_file(
        path_or_fileobj=manifest_bytes,
        path_in_repo="stage_dataset_manifest.json",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Update stage_dataset_manifest.json for TinkMind-1.3B V1",
    )

    remote_files: List[str] = []
    if verify_remote:
        remote_files = verify_no_remote_readme(api, repo_id)
        remote_set = set(remote_files)
        missing = [item["remote_path"] for item in plan if item["remote_path"] not in remote_set]
        if missing:
            raise RuntimeError(f"Remote verification failed; missing files in {repo_id}: {missing}")

    return {
        "dry_run": False,
        "repo_id": repo_id,
        "uploaded_files": len(plan) + 1,
        "remote_file_count": len(remote_files),
        "no_readme_verified": verify_remote,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate (bad_align == 0, zero README) and upload TinkMind-1.3B posttrain datasets to HF."
    )
    parser.add_argument("--posttrain-dir", default="data/posttrain")
    parser.add_argument("--repo-id", default=DEFAULT_DATASET_REPO)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-remote", action="store_true")
    args = parser.parse_args()

    res = push_posttrain_stage_dataset(
        Path(args.posttrain_dir),
        repo_id=args.repo_id,
        dry_run=bool(args.dry_run),
        verify_remote=bool(args.verify_remote),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
