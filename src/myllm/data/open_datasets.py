"""
Open HuggingFace Dataset Collector & Strict Denoiser for TinkMind-1.3B Post-Training.

Provides:
  - `validate_think_block`: Balanced `<think>...</think>` guard (12..40,000 chars,
    `<tool_call>` post-`</think>` exemption, line/substring/n-gram loop detection).
  - `normalize_openthoughts_text`: Converts `<|begin_of_thought|>...<|end_of_thought|>`
    into `<think>\\n...\\n</think>\\n` and strips `<|begin_of_solution|>` /
    `<|end_of_solution|>` wrapper tags.
  - `is_clean_messages`: All-turn brand/encoding filter, assistant-scoped
    cliché / refusal / weird-persona / translation-ese filters, and Chinese-prompt
    English-only response guard.
  - `collect_open_sft` / `collect_open_dpo` / `collect_grpo_rlvr`: Selective HF download (or
    injectable `offline_sources`), multi-turn (2-5, 6-12, 13+) & long-context
    (4K-16K token) prioritization, exact + SimHash(max_hamming=3) deduplication,
    and strict zero-`README*` enforcement inside `cache_dir`.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import functools
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from myllm.data.cleaners import (
    Deduplicator,
    SimHashDeduplicator,
    clean_text,
    compute_repetition_ratio,
    contains_identity_contamination,
    contains_refusal_cliche,
    detect_language,
)
from myllm.data.corpus_hygiene import is_clean_posttrain_record
from myllm.data.grpo_dataset import _extract_python_code, format_grpo_prompt, verify_rlvr_completion
from myllm.serve.tools import parse_tool_calls

DEFAULT_SFT_TARGETS: Dict[str, int] = {
    "chinese_r1_distill": 14000,
    "openthoughts": 7000,
    "smoltalk": 7000,
    "code_sft": 5000,
    "longalign": 2500,
}

DEFAULT_DPO_TARGETS: Dict[str, int] = {
    "infinity_preference": 3000,
    "ultrafeedback": 1800,
    "truthy_dpo": 800,
    "math_step_dpo": 900,
}

DEFAULT_RLVR_TARGETS: Dict[str, int] = {
    "math_gsm8k": 850,
    "math_lighteval": 850,
    "code_mbpp": 850,
    "code_humaneval": 164,
}

_WS_RE = re.compile(r"\s+")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_BAD_UNICODE_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")

# Expanded third-party brand / provenance leak detector (applied to ALL turns)
_BRAND_RE = re.compile(
    r"(?:"
    r"\b(?:Qwen|Llama|LLaMA|Mistral|Mixtral|Moonshot|ChatGLM|DeepSeek|OpenAI|ChatGPT|"
    r"GPT-?3(?:\.5)?|GPT-?4[ov]?|Claude|Anthropic|Kimi|Gemini)\b"
    r"|通义千问|文心一言|讯飞星火|智谱清言|豆包|百川|混元|月之暗面|零一万物"
    r"|(?:created|trained|developed|built)\s+by\s+"
    r"(?:openai|anthropic|google|alibaba|baidu|meta|deepseek|zhipu|mistral|moonshot|"
    r"bytedance|tencent|microsoft|cohere|xai|01\.ai)"
    r"|(?:由|是由)\s*(?:OpenAI|Anthropic|Google|谷歌|Meta|百度|阿里|阿里云|腾讯|字节|字节跳动|智谱|月之暗面|深度求索)\s*(?:开发|训练|打造|创建|研发)"
    r")",
    re.IGNORECASE,
)

# Assistant-only AI-cliché & robotic filler patterns
_ASSISTANT_CLICHE_RE = re.compile(
    r"(?:"
    r"作为人工智能|作为一个AI|作为一个人工智能|作为一名人工智能|作为一名|作为一位"
    r"|很高兴为您|希望以上|希望对您有所帮助|如果您还有其他问题|欢迎随时"
    r"|总而言之，|综上所述，|我的知识截止|无法访问互联网|不能上网|AI语言模型|语言模型，我无法"
    r"|I'd be happy to help|Let me know if you have any other questions"
    r")",
    re.IGNORECASE,
)

# Assistant-only weird roleplay personas (never checked on user turns)
_ASSISTANT_PERSONA_RE = re.compile(
    r"(?:无政府主义|英语语言学家|英语教师|一名程序员|一名学生|我是程序员|我是学生|心理咨询师)"
)

# Assistant-only translation-ese fillers
_TRANSLATION_ESE_RE = re.compile(
    r"(?:在当今快节奏的世界中|毫无疑问的是|值得注意的是，在当今|让我们深入探讨)"
)

# Explicit English / translation request detector for Chinese user prompts
_EN_REQUEST_RE = re.compile(
    r"(?:英文|英语|翻译|译成|英译|中译英|\benglish\b|\btranslate\b)",
    re.IGNORECASE,
)

_OPENTHOUGHTS_THOUGHT_RE = re.compile(
    r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>",
    re.DOTALL,
)
_OPENTHOUGHTS_SOL_TAG_RE = re.compile(
    r"<\|(?:begin|end)_of_solution\|>"
)


def normalize_openthoughts_text(text: str) -> str:
    """
    Convert OpenThoughts `<|begin_of_thought|>...<|end_of_thought|>` into
    `<think>\\n...\\n</think>\\n` and strip `<|begin_of_solution|>` /
    `<|end_of_solution|>` wrapper tags.
    """
    if not text:
        return ""
    out = _OPENTHOUGHTS_THOUGHT_RE.sub(
        lambda m: f"<think>\n{m.group(1).strip()}\n</think>\n",
        text,
    )
    # Normalize any stray/unclosed OpenThoughts tags so validate_think_block catches them
    out = out.replace("<|begin_of_thought|>", "<think>\n")
    out = out.replace("<|end_of_thought|>", "\n</think>\n")
    out = _OPENTHOUGHTS_SOL_TAG_RE.sub("", out)
    # Collapse excessive blank lines right after </think>
    out = re.sub(r"</think>\s*", "</think>\n", out)
    return out.strip()


def _has_repeated_think_loop(compact: str) -> bool:
    """
    Detect degenerate `<think>` loops in O(N) without false-dropping legitimate
    12-char domain words/identifiers in long CoT traces:
      1. Any `>= 12`-char non-whitespace substring repeated `>= 3` times consecutively
         (including single-char runs `>= 36`).
      2. Any `>= 24`-char non-whitespace phrase repeated `>= 3` non-overlapping times
         within a 256-char local window.
    """
    length = len(compact)
    if length < 36:
        return False

    # 1. Single-char run >= 36
    run = 1
    for i in range(1, length):
        if compact[i] == compact[i - 1]:
            run += 1
            if run >= 36:
                return True
        else:
            run = 1

    # 2. Consecutive >= 12-char substring repeated >= 3 times (O(N))
    last_pos_12: Dict[str, int] = {}
    for i in range(0, length - 11):
        sub12 = compact[i : i + 12]
        prev = last_pos_12.get(sub12)
        if prev is not None:
            d = i - prev
            if d >= 12 and prev + 3 * d <= length:
                if (
                    compact[prev : prev + d]
                    == compact[prev + d : prev + 2 * d]
                    == compact[prev + 2 * d : prev + 3 * d]
                ):
                    return True
        last_pos_12[sub12] = i

    # 3. Local-window >= 24-char phrase repeated >= 3 non-overlapping times within 256 chars
    n = 24
    if length >= n * 3:
        win_pos: Dict[str, List[int]] = {}
        for i in range(0, length - n + 1):
            sub24 = compact[i : i + n]
            bucket = win_pos.get(sub24)
            if bucket is None:
                win_pos[sub24] = [i]
            elif i >= bucket[-1] + n:
                bucket.append(i)
                while bucket and bucket[0] < i - 256:
                    bucket.pop(0)
                if len(bucket) >= 3:
                    return True

    return False


def validate_think_block(
    content: str,
    *,
    allow_tool_call: bool = True,
    is_code: bool = False,
) -> Tuple[bool, Optional[str]]:
    """
    Validate assistant `<think>...</think>` formatting and anti-loop invariants.

    If neither `<think>` nor `</think>` appears in `content`, returns `(True, None)`
    (fast-mode response). Otherwise enforces:
      - Balanced single `<think>...</think>` at the start of `content`.
      - `12 <= len(think_body) <= 40000` chars.
      - Post-`</think>` visible answer `>= 8` chars, OR valid `<tool_call>` via
        `parse_tool_calls()` when `allow_tool_call=True`.
      - Anti-repetition: line uniqueness `>= 0.55` when `lines >= 6`, no 12-char
        non-whitespace substring repeating `>= 3` times, and repetition ratio
        `<= (0.75 if is_code else 0.25)`.
    """
    text = str(content or "")
    if "<think>" not in text and "</think>" not in text:
        return True, None

    if text.count("<think>") != 1 or text.count("</think>") != 1:
        return False, "unbalanced_think_tags"

    stripped = text.lstrip()
    if not stripped.startswith("<think>"):
        return False, "think_not_at_start"

    end_idx = stripped.find("</think>")
    think_body = stripped[len("<think>") : end_idx].strip()
    post_body = stripped[end_idx + len("</think>") :].strip()

    if len(think_body) < 12:
        return False, "think_too_short"
    if len(think_body) > 40000:
        return False, "think_too_long"

    has_tool_call_tag = "<tool_call>" in post_body or "</tool_call>" in post_body
    if not allow_tool_call and has_tool_call_tag:
        return False, "tool_call_not_allowed"

    valid_tool_call = bool(allow_tool_call and parse_tool_calls(post_body))
    if not valid_tool_call and len(post_body) < 8:
        return False, "answer_too_short"

    lines = [ln.strip() for ln in think_body.splitlines() if ln.strip()]
    if len(lines) >= 6 and (len(set(lines)) / len(lines)) < 0.55:
        return False, "think_line_repetition"

    compact = _WS_RE.sub("", think_body)
    if _has_repeated_think_loop(compact):
        return False, "think_substring_repetition"

    max_rep = 0.75 if is_code else 0.25
    if compute_repetition_ratio(think_body) > max_rep:
        return False, "think_ngram_repetition"
    if len(think_body) > 4000:
        mid = len(think_body) // 2
        if compute_repetition_ratio(think_body[-4000:]) > max_rep:
            return False, "think_tail_repetition"
        if compute_repetition_ratio(think_body[mid : mid + 4000]) > max_rep:
            return False, "think_mid_repetition"

    return True, None


def _strip_think_for_lang_check(text: str) -> str:
    if "<think>" not in text:
        return text
    return re.sub(r"<think>[\s\S]*?</think>", "", text).strip()


def _contains_brand_or_bad_unicode(text: str) -> bool:
    if not text:
        return False
    if _BAD_UNICODE_RE.search(text):
        return True
    if contains_identity_contamination(text):
        return True
    if _BRAND_RE.search(text):
        return True
    return False


def is_clean_messages(
    messages: Sequence[Dict[str, str]],
    *,
    is_code: bool = False,
    check_refusal: bool = True,
    allow_tool_call: bool = True,
) -> bool:
    """
    Validate a ChatML dialogue against TinkMind denoising rules:
      - Non-empty conversation with >= 1 user turn and final assistant turn.
      - All turns: zero third-party AI brands, zero `\\ufffd`/control/surrogate chars.
      - Assistant turns only: zero refusal clichés, zero AI filler clichés, zero
        weird roleplay personas, zero translation-ese, valid `<think>` block, low
        repetition ratio, and Chinese-prompt -> English-only answer guard.
    """
    if not messages:
        return False
    if not any(m.get("role") == "user" for m in messages):
        return False
    if messages[-1].get("role") != "assistant":
        return False

    last_user_text: Optional[str] = None
    for m in messages:
        role = str(m.get("role", "")).strip()
        if role not in ("system", "user", "assistant"):
            return False
        content = str(m.get("content", "") or "")
        if not content.strip():
            return False

        # All-turn brand & malformed Unicode guard
        if _contains_brand_or_bad_unicode(content):
            return False

        if role == "user":
            if "<tool_response>" not in content:
                last_user_text = content
            continue

        if role == "assistant":
            if not allow_tool_call and ("<tool_call>" in content or "</tool_call>" in content):
                return False

            if check_refusal and contains_refusal_cliche(content):
                return False
            if check_refusal and _ASSISTANT_CLICHE_RE.search(content):
                return False
            if _ASSISTANT_PERSONA_RE.search(content):
                return False
            if _TRANSLATION_ESE_RE.search(content):
                return False

            ok_think, _ = validate_think_block(
                content, allow_tool_call=allow_tool_call, is_code=is_code
            )
            if not ok_think:
                return False

            if any(ch * 8 in content for ch in ("。", "！", "?", "？", "的", "一")):
                return False

            visible = _strip_think_for_lang_check(content)
            has_code_fence = "```" in visible
            turn_is_code = is_code or has_code_fence
            turn_is_structured = turn_is_code or bool(allow_tool_call and parse_tool_calls(visible))
            max_rep = 0.75 if turn_is_structured else 0.25
            if compute_repetition_ratio(visible or content) > max_rep:
                return False

            # Chinese prompt -> reject English-only non-code/non-translation response
            if (
                last_user_text
                and not turn_is_code
                and detect_language(last_user_text, cjk_ratio_threshold=0.15) == "zh"
                and not _EN_REQUEST_RE.search(last_user_text)
                and not parse_tool_calls(visible)
            ):
                compact_vis = _WS_RE.sub("", visible)
                if len(compact_vis) >= 40 and _CJK_CHAR_RE.search(compact_vis) is None:
                    return False

    return True


def _is_clean_dpo_pair(
    prompt_msgs: Sequence[Dict[str, str]],
    chosen: str,
    rejected: str,
    *,
    is_code: bool = False,
    allow_tool_call: bool = False,
) -> bool:
    if not prompt_msgs or not any(m.get("role") == "user" for m in prompt_msgs):
        return False
    if prompt_msgs[-1].get("role") == "assistant":
        return False
    c_str = str(chosen or "").strip()
    r_str = str(rejected or "").strip()
    if not c_str or not r_str or c_str == r_str:
        return False

    # Validate chosen full dialogue strictly (assistant rules + all-turn brand rules)
    chosen_msgs = list(prompt_msgs) + [{"role": "assistant", "content": c_str}]
    if not is_clean_messages(
        chosen_msgs, is_code=is_code, check_refusal=True, allow_tool_call=allow_tool_call
    ):
        return False

    # Validate rejected against third-party brand leaks & malformed Unicode
    if _contains_brand_or_bad_unicode(r_str):
        return False
    return True


def _ensure_no_readme_in_dir(root_dir: Path) -> None:
    if not root_dir.is_dir():
        return
    for p in root_dir.rglob("*"):
        if p.is_file() and p.name.lower().startswith("readme"):
            try:
                p.unlink()
            except OSError:
                pass
            if p.exists():
                raise RuntimeError(f"Forbidden README file inside cache_dir: {p}")


def _list_hf_repo_files(
    repo_id: str,
    *,
    prefix: str = "",
    suffixes: Tuple[str, ...] = (".parquet",),
    max_attempts: int = 5,
) -> List[str]:
    """Discover data shard paths in a HF dataset repo via `HfApi().list_repo_tree` with backoff."""
    from huggingface_hub import HfApi

    api = HfApi()
    last_exc: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            tree = api.list_repo_tree(repo_id=repo_id, repo_type="dataset", recursive=True)
            paths: List[str] = []
            for item in tree:
                p = str(getattr(item, "path", "") or "")
                if not p or p.lower().startswith("readme") or "/readme" in p.lower():
                    continue
                if prefix and not p.startswith(prefix):
                    continue
                if suffixes and not p.endswith(suffixes):
                    continue
                if hasattr(item, "size") and getattr(item, "size") is not None:
                    paths.append(p)
            return sorted(paths)
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_attempts:
                time.sleep(min(2.0 ** attempt, 10.0))
    raise RuntimeError(f"Failed to list HF repo tree for {repo_id}: {last_exc}")


def _resolve_modelscope_url_fallback(remote_path: str, dataset_name: str, namespace: str) -> str:
    import urllib.parse

    encoded = urllib.parse.quote(remote_path.lstrip("/"), safe="/")
    return f"https://www.modelscope.cn/api/v1/datasets/{namespace}/{dataset_name}/repo?Revision=master&FilePath={encoded}"


def _download_file_fallback(
    url: str,
    dest_path: Path,
    *,
    timeout: int = 60,
    max_retries: int = 8,
    verify_existing: bool = False,
) -> Path:
    dest = Path(dest_path)
    if dest.is_file() and dest.stat().st_size > 0 and not verify_existing:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.tmp")
    headers: Dict[str, str] = {"User-Agent": "Mozilla/5.0"}
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_tok and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {hf_tok.strip()}"

    import requests

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True) as resp:
                resp.raise_for_status()
                expected = resp.headers.get("Content-Length")
                exp_bytes = int(expected) if (expected and expected.isdigit()) else None
                written = 0
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
                            written += len(chunk)
                    fh.flush()
                    os.fsync(fh.fileno())
                if exp_bytes is not None and written != exp_bytes:
                    raise IOError(f"Incomplete download ({written} != {exp_bytes} bytes) for {url}")
            os.replace(tmp, dest)
            return dest
        except Exception as exc:
            last_exc = exc
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            if attempt + 1 < max_retries:
                time.sleep(min(2.0 ** attempt, 15.0))
    raise RuntimeError(f"Failed to download {url} -> {dest}: {last_exc}")


def _download_hf_file(repo_id: str, filename: str, cache_dir: Path) -> Path:
    if Path(filename).name.lower().startswith("readme"):
        raise ValueError(f"Refusing to download README file: {filename}")
    from huggingface_hub import hf_hub_url, try_to_load_from_cache

    try:
        from myllm.data.download import download_file as _dl_fn
    except ImportError:
        _dl_fn = _download_file_fallback

    cache_dir.mkdir(parents=True, exist_ok=True)
    _ensure_no_readme_in_dir(cache_dir)

    hub_cache = cache_dir / "hub"
    cached = try_to_load_from_cache(
        repo_id=repo_id,
        filename=filename,
        cache_dir=str(hub_cache),
        repo_type="dataset",
    )
    if isinstance(cached, str) and Path(cached).is_file():
        return Path(cached)

    dest = cache_dir / "files" / repo_id.replace("/", "__") / filename
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset")
    out = _dl_fn(
        url=url,
        dest_path=dest,
        timeout=60,
        max_retries=8,
        verify_existing=False,
    )
    _ensure_no_readme_in_dir(cache_dir)
    return out


def _download_modelscope_file(
    namespace: str,
    dataset_name: str,
    remote_path: str,
    cache_dir: Path,
) -> Path:
    if Path(remote_path).name.lower().startswith("readme"):
        raise ValueError(f"Refusing to download README file: {remote_path}")
    try:
        from myllm.data.download import download_file as _dl_fn, resolve_modelscope_url as _ms_url_fn
    except ImportError:
        _dl_fn = _download_file_fallback
        _ms_url_fn = _resolve_modelscope_url_fallback

    cache_dir.mkdir(parents=True, exist_ok=True)
    _ensure_no_readme_in_dir(cache_dir)

    dest = cache_dir / "files" / f"{namespace}__{dataset_name}" / remote_path
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    url = _ms_url_fn(remote_path, dataset_name, namespace)
    out = _dl_fn(
        url=url,
        dest_path=dest,
        timeout=60,
        max_retries=8,
        verify_existing=False,
    )
    _ensure_no_readme_in_dir(cache_dir)
    return out


def _iter_jsonl_file(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def _iter_gzip_jsonl_file(path: Path) -> Iterable[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def _iter_json_or_jsonl_file(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        first_non_ws = ""
        while True:
            ch = f.read(1)
            if not ch:
                break
            if not ch.isspace():
                first_non_ws = ch
                break
        f.seek(0)
        if first_non_ws == "[":
            data = json.load(f)
            if isinstance(data, list):
                for obj in data:
                    if isinstance(obj, dict):
                        yield obj
            return
    yield from _iter_jsonl_file(path)


def _iter_parquet_file(path: Path, batch_size: int = 2048) -> Iterable[Dict[str, Any]]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size):
        for row in batch.to_pylist():
            if isinstance(row, dict):
                yield row


def _normalize_role(raw_role: str) -> str:
    r = str(raw_role or "").strip().lower()
    if r in ("user", "human"):
        return "user"
    if r in ("assistant", "gpt", "model", "bot"):
        return "assistant"
    if r == "system":
        return "system"
    return r


def _normalize_conv_list(items: Any, *, drop_system: bool = False) -> Optional[List[Dict[str, str]]]:
    if not isinstance(items, list) or not items:
        return None
    out: List[Dict[str, str]] = []
    for it in items:
        if not isinstance(it, dict):
            return None
        role = _normalize_role(it.get("role", it.get("from", "")))
        if role not in ("system", "user", "assistant"):
            return None
        if drop_system and role == "system":
            continue
        content = clean_text(str(it.get("content", it.get("value", "")) or ""), strip_web_markup=False)
        if not content:
            return None
        out.append({"role": role, "content": content})
    if not out:
        return None
    return out


def _extract_chinese_r1_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    inst = clean_text(str(row.get("instruction", "") or ""))
    inp = clean_text(str(row.get("input", "") or ""))
    out = clean_text(str(row.get("output", "") or ""))
    if not inst or not out:
        return None
    user_text = f"{inst}\n{inp}".strip() if inp else inst
    return [{"role": "user", "content": user_text}, {"role": "assistant", "content": out}]


def _extract_openthoughts_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    convs = row.get("conversations")
    msgs = _normalize_conv_list(convs, drop_system=True)
    if not msgs:
        return None
    normed: List[Dict[str, str]] = []
    for m in msgs:
        c = normalize_openthoughts_text(m["content"]) if m["role"] == "assistant" else m["content"]
        if not c:
            return None
        normed.append({"role": m["role"], "content": c})
    return normed


def _extract_smoltalk_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    msgs = _normalize_conv_list(row.get("messages"), drop_system=False)
    if not msgs:
        return None
    # Keep smoltalk purely fast-mode (no bloated/stray <think> tags)
    for m in msgs:
        if m["role"] == "assistant" and ("<think>" in m["content"] or "</think>" in m["content"]):
            return None
    return msgs


_APIGEN_TOOLS_TAG_RE = re.compile(r"<tools>\s*(\[[\s\S]*?\])\s*</tools>")
_APIGEN_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\[[\s\S]*?\])\s*</tool_call>")
_TOOLACE_SYS_MARKER = "Here is a list of functions in JSON format that you can invoke:"
_XLAM_IRRELEVANCE_TEMPLATES: Tuple[str, ...] = (
    "None of the available tools ({tools}) provide the functionality needed to answer this request, so no tool call is made.",
    "The provided tools ({tools}) do not match what this query asks for. Please provide a suitable tool or ask a question within their scope.",
    "No tool call is appropriate here because the available functions ({tools}) are unrelated to this task.",
    "This request cannot be fulfilled using the currently declared tools ({tools}), as none of them support this operation.",
    "Looking at the available tool definitions ({tools}), none can handle this query, so I will not invoke any tool.",
    "The declared functions ({tools}) cover different operations and do not apply to this question, so no function call should be made.",
    "None of the provided functions ({tools}) have the capability required for this query; no tool invocation is performed.",
    "These available tools ({tools}) are not applicable to your request, so calling any of them would not answer the question.",
    "No matching tool is declared among ({tools}) for this request, so I am not issuing a tool call.",
    "Because the provided toolset ({tools}) lacks a relevant function for this query, no tool call is emitted.",
)


def _normalize_tool_schema_list(raw_tools: Any) -> Optional[List[Dict[str, Any]]]:
    """Normalize an open function-calling tool list into compact TinkMind tool schema dicts."""
    if isinstance(raw_tools, str):
        try:
            raw_tools = json.loads(raw_tools)
        except Exception:
            return None
    if not isinstance(raw_tools, list) or not raw_tools:
        return None
    norm: List[Dict[str, Any]] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            return None
        fn = item.get("function") if (item.get("type") == "function" and isinstance(item.get("function"), dict)) else item
        name = str(fn.get("name") or "").strip()
        if not name:
            return None
        entry: Dict[str, Any] = {"name": name}
        desc = str(fn.get("description") or "").strip()
        if desc:
            entry["description"] = desc
        params = fn.get("parameters")
        if isinstance(params, dict):
            entry["parameters"] = params
        norm.append(entry)
    return norm or None


def _build_generic_tool_system_prompt(tools: Sequence[Dict[str, Any]]) -> Optional[str]:
    try:
        schema_json = json.dumps(list(tools), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        return None
    return (
        "You are a helpful assistant with access to external tools. "
        'When a tool is required, emit one or more <tool_call>{"name":"...","arguments":{...}}</tool_call> blocks. '
        "If none of the available tools apply or required parameters are missing, explain clearly without fabricating a tool call.\n"
        f"<|tool_list_start|>\n{schema_json}\n<|tool_list_end|>"
    )


def _format_tool_call_blocks(calls: Sequence[Dict[str, Any]]) -> Optional[str]:
    blocks: List[str] = []
    for call in calls:
        if not isinstance(call, dict):
            return None
        name = str(call.get("name") or "").strip()
        args = call.get("arguments", {})
        if not name:
            return None
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                return None
        if not isinstance(args, dict):
            return None
        try:
            payload = json.dumps({"name": name, "arguments": args}, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            return None
        blocks.append(f"<tool_call>\n{payload}\n</tool_call>")
    return "\n".join(blocks) if blocks else None


def _extract_smoltalk_apigen_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """Convert `HuggingFaceTB/smoltalk` `apigen-80k` rows into TinkMind `<|tool_list_start|>` / `<tool_call>` ChatML."""
    src = str(row.get("source") or "").strip().lower()
    if src and src != "apigen-80k":
        return None
    raw_msgs = row.get("messages")
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 3:
        return None
    if _normalize_role(raw_msgs[0].get("role", "")) != "system":
        return None

    sys_raw = str(raw_msgs[0].get("content") or "")
    m_tools = _APIGEN_TOOLS_TAG_RE.search(sys_raw)
    if not m_tools:
        return None
    tools = _normalize_tool_schema_list(m_tools.group(1))
    if not tools:
        return None
    sys_prompt = _build_generic_tool_system_prompt(tools)
    if not sys_prompt:
        return None
    allowed_names = {t["name"] for t in tools}

    out: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    for turn in raw_msgs[1:]:
        if not isinstance(turn, dict):
            return None
        role = _normalize_role(turn.get("role", turn.get("from", "")))
        if role not in ("user", "assistant"):
            return None
        content = clean_text(str(turn.get("content", turn.get("value", "")) or ""), strip_web_markup=False)
        if not content:
            return None
        if role == "assistant":
            if "<think>" in content or "</think>" in content:
                return None
            m_call = _APIGEN_CALL_TAG_RE.search(content)
            if m_call:
                try:
                    parsed_arr = json.loads(m_call.group(1))
                except Exception:
                    return None
                if not isinstance(parsed_arr, list) or not parsed_arr:
                    return None
                for c in parsed_arr:
                    if not isinstance(c, dict) or str(c.get("name") or "").strip() not in allowed_names:
                        return None
                formatted = _format_tool_call_blocks(parsed_arr)
                if not formatted or len(parse_tool_calls(formatted)) != len(parsed_arr):
                    return None
                content = formatted
            elif "<tool_call>" in content or "</tool_call>" in content:
                return None
        out.append({"role": role, "content": content})

    if len(out) < 3 or out[-1]["role"] != "assistant":
        return None
    return out


def _split_top_level(s: str, sep: str = ",") -> Optional[List[str]]:
    parts: List[str] = []
    cur: List[str] = []
    stack: List[str] = []
    in_quote: Optional[str] = None
    escape = False
    for ch in s:
        if in_quote is not None:
            cur.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
            cur.append(ch)
        elif ch in "([{":
            stack.append(ch)
            cur.append(ch)
        elif ch in ")]}":
            if not stack:
                return None
            top = stack[-1]
            if (top == "(" and ch != ")") or (top == "[" and ch != "]") or (top == "{" and ch != "}"):
                return None
            stack.pop()
            cur.append(ch)
        elif ch == sep and not stack:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if in_quote is not None or stack:
        return None
    tail = "".join(cur).strip()
    if tail or parts:
        parts.append(tail)
    return parts


def _find_matching_paren(s: str, open_idx: int) -> int:
    """Return index of matching `)` for `s[open_idx] == '('`, respecting quotes/escapes/nesting, or -1."""
    if open_idx < 0 or open_idx >= len(s) or s[open_idx] != "(":
        return -1
    stack: List[str] = ["("]
    in_quote: Optional[str] = None
    escape = False
    for i in range(open_idx + 1, len(s)):
        ch = s[i]
        if in_quote is not None:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack:
                return -1
            top = stack[-1]
            if (top == "(" and ch != ")") or (top == "[" and ch != "]") or (top == "{" and ch != "}"):
                return -1
            stack.pop()
            if not stack:
                return i
    return -1


def _parse_toolace_value(raw_val: str) -> Tuple[bool, Any]:
    s = raw_val.strip()
    if not s:
        return False, None
    try:
        val = json.loads(s)
        json.dumps(val, ensure_ascii=False, allow_nan=False)
        return True, val
    except Exception:
        pass
    try:
        val = ast.literal_eval(s)
        json.dumps(val, ensure_ascii=False, allow_nan=False)
        return True, val
    except Exception:
        return False, None


def _parse_toolace_call_list(raw_text: str, allowed_names: set[str]) -> Optional[List[Dict[str, Any]]]:
    """Parse canonical ToolACE `[Func Name(k=v, ...), Func2()]` calls with strict delimiter balance.

    Matches declared `allowed_names` longest-prefix-first so RapidAPI/ToolACE function names
    containing parentheses, apostrophes, or commas parse cleanly while exotic non-canonical
    variants (e.g. `func=>[k|v]`) and unknown tools are rejected.
    """
    s = str(raw_text or "").strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    inner = s[1:-1].strip()
    if not inner or not allowed_names:
        return None

    sorted_names = sorted((n for n in allowed_names if n), key=len, reverse=True)
    calls: List[Dict[str, Any]] = []
    pos = 0
    n = len(inner)
    while pos < n:
        while pos < n and inner[pos].isspace():
            pos += 1
        if pos >= n:
            return None

        matched_name: Optional[str] = None
        open_idx = -1
        for cand in sorted_names:
            if inner.startswith(cand, pos):
                after = pos + len(cand)
                while after < n and inner[after].isspace():
                    after += 1
                if after < n and inner[after] == "(":
                    matched_name = cand
                    open_idx = after
                    break
        if matched_name is None or open_idx < 0:
            return None

        close_idx = _find_matching_paren(inner, open_idx)
        if close_idx < 0:
            return None

        arg_str = inner[open_idx + 1 : close_idx].strip()
        args: Dict[str, Any] = {}
        if arg_str:
            kv_parts = _split_top_level(arg_str, sep=",")
            if not kv_parts:
                return None
            for kv in kv_parts:
                if not kv or "=" not in kv:
                    return None
                eq_idx = kv.find("=")
                k = kv[:eq_idx].strip()
                v_raw = kv[eq_idx + 1 :].strip()
                if not k or any(ch in k for ch in " \t\n()[]{}"):
                    return None
                ok_v, val = _parse_toolace_value(v_raw)
                if not ok_v:
                    return None
                args[k] = val

        calls.append({"name": matched_name, "arguments": args})
        pos = close_idx + 1
        while pos < n and inner[pos].isspace():
            pos += 1
        if pos == n:
            break
        if inner[pos] != ",":
            return None
        pos += 1
        while pos < n and inner[pos].isspace():
            pos += 1
        if pos >= n:
            return None
    return calls or None


def _is_plain_json_array_reply(stripped: str, allowed_names: set[str]) -> bool:
    """Return True if `stripped` is a non-empty valid JSON array answer (not a ToolACE call list)."""
    if stripped == "[]":
        return False
    try:
        parsed = json.loads(stripped)
    except Exception:
        return False
    if not isinstance(parsed, list) or not parsed:
        return False
    for elem in parsed:
        if isinstance(elem, dict) and str(elem.get("name") or "").strip() in allowed_names:
            return False
    return True


def _extract_toolace_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """Convert `Team-ACE/ToolACE` multi-turn function-calling dialogues into TinkMind ChatML protocol."""
    sys_raw = str(row.get("system") or "")
    pos = sys_raw.find(_TOOLACE_SYS_MARKER)
    if pos < 0:
        return None
    after = sys_raw[pos + len(_TOOLACE_SYS_MARKER) :].lstrip()
    if not after.startswith("["):
        return None
    try:
        raw_tools, _ = json.JSONDecoder().raw_decode(after)
    except Exception:
        return None
    tools = _normalize_tool_schema_list(raw_tools)
    if not tools:
        return None
    sys_prompt = _build_generic_tool_system_prompt(tools)
    if not sys_prompt:
        return None
    allowed_names = {t["name"] for t in tools}

    convs = row.get("conversations")
    if not isinstance(convs, list) or len(convs) < 2:
        return None

    out: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    for turn in convs:
        if not isinstance(turn, dict):
            return None
        raw_role = str(turn.get("from", turn.get("role", "")) or "").strip().lower()
        val = clean_text(str(turn.get("value", turn.get("content", "")) or ""), strip_web_markup=False)
        if not val:
            return None
        if raw_role in ("user", "human"):
            out.append({"role": "user", "content": val})
        elif raw_role in ("tool", "observation"):
            out.append({"role": "user", "content": f"<tool_response>\n{val}\n</tool_response>"})
        elif raw_role in ("assistant", "gpt", "model"):
            if "<think>" in val or "</think>" in val:
                return None
            stripped = val.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                parsed_calls = _parse_toolace_call_list(stripped, allowed_names)
                if parsed_calls:
                    formatted = _format_tool_call_blocks(parsed_calls)
                    if not formatted or len(parse_tool_calls(formatted)) != len(parsed_calls):
                        return None
                    out.append({"role": "assistant", "content": formatted})
                elif _is_plain_json_array_reply(stripped, allowed_names):
                    if "<tool_call>" in stripped or "</tool_call>" in stripped:
                        return None
                    out.append({"role": "assistant", "content": val})
                else:
                    # Drop exotic/custom ToolACE syntax variants (e.g. `func=>[k|v]`) and bare `[]` cleanly
                    return None
            else:
                if "<tool_call>" in stripped or "</tool_call>" in stripped:
                    return None
                out.append({"role": "assistant", "content": val})
        else:
            return None

    while len(out) > 1 and out[-1]["role"] != "assistant":
        out.pop()
    if len(out) < 3 or not any(m["role"] == "user" and "<tool_response>" not in m["content"] for m in out):
        return None
    return out


def _extract_xlam_irrelevance_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """Convert `MadeAgents/xlam-irrelevance-7.5k` rows into grounded no-tool-call ChatML dialogues."""
    query = clean_text(str(row.get("query") or ""), strip_web_markup=False)
    if not query:
        return None
    ans_raw = str(row.get("answers", "[]") or "[]").strip()
    if ans_raw not in ("", "[]"):
        return None
    tools = _normalize_tool_schema_list(row.get("tools"))
    if not tools:
        return None
    sys_prompt = _build_generic_tool_system_prompt(tools)
    if not sys_prompt:
        return None
    tool_names = [t["name"] for t in tools[:5]]
    tools_str = ", ".join(tool_names)
    if len(tools) > 5:
        tools_str += f" (and {len(tools) - 5} more)"
    h_idx = int(hashlib.blake2b(query.encode("utf-8", errors="ignore"), digest_size=4).hexdigest(), 16)
    reply = _XLAM_IRRELEVANCE_TEMPLATES[h_idx % len(_XLAM_IRRELEVANCE_TEMPLATES)].format(tools=tools_str)
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": query},
        {"role": "assistant", "content": reply},
    ]


def _extract_infinity_instruct_zh_messages(
    row: Dict[str, Any],
    *,
    min_reward: float = 2.0,
) -> Optional[List[Dict[str, str]]]:
    """Extract RM-curated Chinese instruction dialogues from `BAAI/Infinity-Instruct` (`Gen` subset)."""
    ld = str(row.get("langdetect") or "").strip().lower()
    if ld and "zh" not in ld:
        return None
    if "reward" in row:
        rew = row.get("reward")
        if rew is None or isinstance(rew, bool):
            return None
        try:
            rew_f = float(rew)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(rew_f) or rew_f < min_reward:
            return None
    raw_convs = row.get("conversations") if isinstance(row.get("conversations"), list) else row.get("messages")
    msgs = _normalize_conv_list(raw_convs, drop_system=True)
    if not msgs or len(msgs) < 2:
        return None
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if len(msgs) < 2 or not any(m["role"] == "user" for m in msgs):
        return None
    for m in msgs:
        if m["role"] == "assistant" and ("<think>" in m["content"] or "</think>" in m["content"]):
            return None
    total_len = sum(len(m["content"]) for m in msgs)
    if total_len < 120:
        return None
    if not ld:
        joined = " ".join(m["content"] for m in msgs)
        if detect_language(joined, cjk_ratio_threshold=0.15) != "zh":
            return None
    return msgs


def _extract_code_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    if "messages" in row and isinstance(row["messages"], list):
        return _normalize_conv_list(row["messages"], drop_system=False)
    if "conversations" in row and isinstance(row["conversations"], list):
        return _normalize_conv_list(row["conversations"], drop_system=True)
    if "problem" in row and "solution" in row:
        u = clean_text(str(row.get("problem", "") or ""))
        a = clean_text(str(row.get("solution", "") or ""))
        if u and a:
            return [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    if "query" in row and "answer" in row:
        u = clean_text(str(row.get("query", "") or ""))
        a = clean_text(str(row.get("answer", "") or ""))
        if u and a:
            return [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return None


def _extract_longalign_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    if "messages" in row and isinstance(row["messages"], list):
        return _normalize_conv_list(row["messages"], drop_system=False)
    if "conversations" in row and isinstance(row["conversations"], list):
        return _normalize_conv_list(row["conversations"], drop_system=True)
    return None


def _extract_s1k_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    q = clean_text(str(row.get("question", "") or ""))
    if not q:
        return None
    ds_grade = str(row.get("deepseek_grade") or "").strip().lower()
    gm_grade = str(row.get("gemini_grade") or "").strip().lower()

    think_txt = ""
    attempt_txt = ""
    if ds_grade in ("", "yes") and row.get("deepseek_thinking_trajectory") and row.get("deepseek_attempt"):
        think_txt = clean_text(str(row.get("deepseek_thinking_trajectory") or ""))
        attempt_txt = clean_text(str(row.get("deepseek_attempt") or ""))
    elif gm_grade in ("", "yes") and row.get("gemini_thinking_trajectory") and row.get("gemini_attempt"):
        think_txt = clean_text(str(row.get("gemini_thinking_trajectory") or ""))
        attempt_txt = clean_text(str(row.get("gemini_attempt") or ""))
    if not think_txt or not attempt_txt:
        return None
    think_txt = think_txt.replace("<think>", "").replace("</think>", "").strip()
    attempt_txt = attempt_txt.replace("<think>", "").replace("</think>", "").strip()
    if not think_txt or not attempt_txt:
        return None
    return [{"role": "user", "content": q}, {"role": "assistant", "content": f"<think>\n{think_txt}\n</think>\n{attempt_txt}"}]


def _extract_opencodereasoning_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    lic = str(row.get("license") or "").strip().lower()
    if "nc" in lic or "non-commercial" in lic:
        return None
    inp = clean_text(str(row.get("input") or ""))
    out = clean_text(str(row.get("output") or ""))
    if not inp or not out:
        return None
    out = normalize_openthoughts_text(out)
    if "</think>" in out and "<think>" not in out:
        out = "<think>\n" + out.lstrip()
    if "<think>" not in out or "</think>" not in out:
        return None
    return [{"role": "user", "content": inp}, {"role": "assistant", "content": out}]


def _extract_deepmath_cot_messages(row: Dict[str, Any], *, max_think_chars: int = 24000) -> Optional[List[Dict[str, str]]]:
    q = clean_text(str(row.get("question") or ""))
    if not q:
        return None
    for col in ("r1_solution_1", "r1_solution_2", "r1_solution_3"):
        raw = str(row.get(col) or "").strip()
        if not raw:
            continue
        sol = clean_text(raw)
        if "</think>" in sol and "<think>" not in sol:
            sol = "<think>\n" + sol.lstrip()
        sol = re.sub(r"</think>\s*", "</think>\n", sol)
        if "<think>" not in sol or "</think>" not in sol:
            continue
        end_idx = sol.find("</think>")
        start_idx = sol.find("<think>")
        if start_idx != 0 or end_idx <= start_idx:
            continue
        think_body = sol[len("<think>") : end_idx].strip()
        if len(think_body) > max_think_chars:
            continue
        ok_t, _ = validate_think_block(sol, allow_tool_call=False, is_code=False)
        if not ok_t:
            continue
        return [{"role": "user", "content": q}, {"role": "assistant", "content": sol}]
    return None


def _extract_dpo_en_zh_pair(row: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, str]], str, str]]:
    convs = _normalize_conv_list(row.get("conversations"), drop_system=False)
    if not convs:
        return None
    while convs and convs[-1]["role"] == "assistant":
        convs.pop()
    if not convs or not any(m["role"] == "user" for m in convs):
        return None

    def _val(obj: Any) -> str:
        if isinstance(obj, dict):
            return clean_text(str(obj.get("value") or obj.get("content") or ""))
        return clean_text(str(obj or ""))

    chosen = _val(row.get("chosen"))
    rejected = _val(row.get("rejected"))
    if not chosen or not rejected:
        return None
    return convs, chosen, rejected


def _extract_intel_orca_dpo_pair(row: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, str]], str, str]]:
    prompt_txt = clean_text(str(row.get("input") or row.get("question") or row.get("prompt") or ""))
    chosen = clean_text(str(row.get("chosen") or ""))
    rejected = clean_text(str(row.get("rejected") or ""))
    if not prompt_txt or not chosen or not rejected:
        return None
    c_score = row.get("chosen_score")
    r_score = row.get("rejected_score")
    if isinstance(c_score, (int, float)) and isinstance(r_score, (int, float)) and c_score <= r_score:
        return None
    sys_txt = clean_text(str(row.get("system") or ""))
    ctx: List[Dict[str, str]] = []
    if sys_txt and not _contains_brand_or_bad_unicode(sys_txt):
        ctx.append({"role": "system", "content": sys_txt})
    ctx.append({"role": "user", "content": prompt_txt})
    return ctx, chosen, rejected


def _format_code_block_if_needed(code_text: str) -> str:
    s = str(code_text or "").replace("\r\n", "\n").strip()
    if not s:
        return ""
    if "```" in s:
        return s
    return f"```python\n{s}\n```"


def _extract_acecode_dpo_pair(row: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, str]], str, str]]:
    q = clean_text(str(row.get("question") or ""))
    infs = row.get("inferences")
    if not q or not isinstance(infs, list) or len(infs) < 2:
        return None
    passing: List[str] = []
    failing: List[str] = []
    for inf in infs:
        if not isinstance(inf, dict):
            continue
        comp = str(inf.get("completion") or "").strip()
        if not comp:
            continue
        try:
            pr = float(inf.get("pass_rate", -1.0))
        except (TypeError, ValueError):
            continue
        if pr >= 0.9999:
            passing.append(comp)
        elif 0.0 <= pr <= 0.25:
            failing.append(comp)
    if not passing or not failing:
        return None
    chosen = _format_code_block_if_needed(passing[0])
    rejected = _format_code_block_if_needed(failing[0])
    if not chosen or not rejected or chosen == rejected:
        return None
    return [{"role": "user", "content": q}], chosen, rejected


def _extract_pref_pair(row: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, str]], str, str]]:
    """Extract `(prompt_msgs, chosen, rejected)` for Infinity-Preference, UltraFeedback, SmolTalk2, Tulu3, Skywork & Dolci."""
    from myllm.data.tool_synth import strip_thinking_for_history

    kwargs = row.get("chat_template_kwargs")
    custom_inst = ""
    if isinstance(kwargs, dict):
        custom_inst = clean_text(str(kwargs.get("custom_instructions") or ""), strip_web_markup=False)

    def _prep_prefix(msgs: Sequence[Dict[str, str]]) -> Optional[List[Dict[str, str]]]:
        out: List[Dict[str, str]] = []
        for m in msgs:
            if m["role"] == "assistant":
                cleaned = strip_thinking_for_history(m["content"])
                if not cleaned:
                    return None
                out.append({"role": "assistant", "content": cleaned})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        if custom_inst:
            if out and out[0]["role"] == "system":
                if custom_inst not in out[0]["content"]:
                    out[0] = {"role": "system", "content": f"{out[0]['content']}\n\n{custom_inst}"}
            else:
                out.insert(0, {"role": "system", "content": custom_inst})
        return out

    chosen_raw = row.get("chosen")
    rejected_raw = row.get("rejected")
    if isinstance(chosen_raw, list) and isinstance(rejected_raw, list):
        c_msgs = _normalize_conv_list(chosen_raw, drop_system=False)
        r_msgs = _normalize_conv_list(rejected_raw, drop_system=False)
        if not c_msgs or not r_msgs:
            return None
        if c_msgs[-1]["role"] != "assistant" or r_msgs[-1]["role"] != "assistant":
            return None
        c_pref = _prep_prefix(c_msgs[:-1])
        r_pref = _prep_prefix(r_msgs[:-1])
        if not c_pref or not r_pref or c_pref != r_pref:
            return None
        return c_pref, c_msgs[-1]["content"], r_msgs[-1]["content"]

    if isinstance(chosen_raw, str) and isinstance(rejected_raw, str):
        p_raw = row.get("prompt")
        if isinstance(p_raw, list):
            p_norm = _normalize_conv_list(p_raw, drop_system=False)
            p_msgs = _prep_prefix(p_norm) if p_norm else None
        else:
            p_txt = clean_text(str(p_raw or ""))
            p_msgs = _prep_prefix([{"role": "user", "content": p_txt}]) if p_txt else None
        if not p_msgs:
            return None
        return p_msgs, clean_text(chosen_raw), clean_text(rejected_raw)
    return None


def _extract_helpsteer3_dpo_pair(
    row: Dict[str, Any],
    *,
    min_abs_margin: float = 2.0,
) -> Optional[Tuple[List[Dict[str, str]], str, str]]:
    """
    Extract `(prompt_msgs, chosen, rejected)` from `nvidia/HelpSteer3` (`preference` split).
    Sign convention:
      - `overall_preference < 0` => `response1` chosen, `response2` rejected
      - `overall_preference > 0` => `response2` chosen, `response1` rejected
    """
    from myllm.data.tool_synth import strip_thinking_for_history

    pref_raw = row.get("overall_preference")
    if pref_raw is None or isinstance(pref_raw, bool):
        return None
    try:
        pref = float(pref_raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(pref) or abs(pref) < min_abs_margin:
        return None

    r1 = clean_text(str(row.get("response1") or ""), strip_web_markup=False)
    r2 = clean_text(str(row.get("response2") or ""), strip_web_markup=False)
    if not r1 or not r2 or r1 == r2:
        return None

    ctx_raw = row.get("context")
    if isinstance(ctx_raw, list):
        ctx = _normalize_conv_list(ctx_raw, drop_system=False)
    elif isinstance(ctx_raw, str):
        s = clean_text(ctx_raw, strip_web_markup=False)
        ctx = [{"role": "user", "content": s}] if s else None
    else:
        ctx = None
    if not ctx or ctx[-1]["role"] == "assistant" or not any(m["role"] == "user" for m in ctx):
        return None

    norm_ctx: List[Dict[str, str]] = []
    for m in ctx:
        if m["role"] == "assistant":
            cleaned = strip_thinking_for_history(m["content"])
            if not cleaned:
                return None
            norm_ctx.append({"role": "assistant", "content": cleaned})
        else:
            norm_ctx.append(m)

    if pref < 0:
        return norm_ctx, r1, r2
    return norm_ctx, r2, r1


_PER_TURN_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_INLINE_TOOL_CALL_RE = re.compile(r"<tool_call>([\s\S]*?)</tool_call>")
_XML_TOOLS_BLOCK_RE = re.compile(r"<tools>([\s\S]*?)</tools>")


def _is_tool_obs_or_response(content: str) -> bool:
    s = str(content or "").lstrip()
    return s.startswith("<tool_response>") or s.startswith("Observation:") or s.startswith("Observation：")


def normalize_multiturn_think_retention(
    messages: Sequence[Dict[str, str]],
    *,
    max_think_chars: int = 24000,
    allow_tool_call: bool = True,
    is_code: bool = False,
) -> Optional[List[Dict[str, str]]]:
    """
    Enforce Qwen3 / DeepSeek-V3.2 intra-turn `<think>` retention & cross-turn stripping:
      - Locate `last_real_user_idx` (last `role == "user"` whose content does not start with `<tool_response>` or `Observation:`/`Observation：`).
      - Strip `<think>...</think>` on assistant turns `i < last_real_user_idx`.
      - Retain `<think>...</think>` on assistant turns `i > last_real_user_idx`, validating structure and `<= max_think_chars`.
    """
    from myllm.data.tool_synth import strip_thinking_for_history

    if not messages:
        return None
    last_real_user_idx = max(
        (
            i
            for i, m in enumerate(messages)
            if str(m.get("role") or "") == "user"
            and not _is_tool_obs_or_response(str(m.get("content") or ""))
        ),
        default=-1,
    )
    if last_real_user_idx < 0:
        return None

    out: List[Dict[str, str]] = []
    for i, m in enumerate(messages):
        role = str(m.get("role") or "").strip()
        content = str(m.get("content") or "")
        if role not in ("system", "user", "assistant") or not content.strip():
            return None
        if role != "assistant":
            out.append({"role": role, "content": content})
            continue

        if i < last_real_user_idx:
            cleaned = strip_thinking_for_history(content)
            if not cleaned:
                return None
            out.append({"role": "assistant", "content": cleaned})
        else:
            if "<think>" in content or "</think>" in content:
                ok_t, _ = validate_think_block(
                    content,
                    allow_tool_call=allow_tool_call,
                    is_code=(is_code or "```" in content),
                )
                if not ok_t:
                    return None
                m_th = _PER_TURN_THINK_RE.search(content)
                if m_th and len(m_th.group(1).strip()) > max_think_chars:
                    return None
            out.append({"role": "assistant", "content": content})

    if not out or out[-1]["role"] != "assistant":
        return None
    return out


def _parse_python_or_json_dict(raw_val: Any) -> Optional[Dict[str, Any]]:
    """Parse a JSON object or Python dict literal into normalized `{"name": str, "arguments": dict}`."""
    obj: Any = raw_val
    if isinstance(obj, str):
        s = obj.strip()
        if not s:
            return None
        if s.startswith("```"):
            s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
            s = re.sub(r"\s*```$", "", s).strip()
        try:
            obj = json.loads(s)
        except Exception:
            try:
                obj = ast.literal_eval(s)
            except Exception:
                return None
    if not isinstance(obj, dict):
        return None

    fn = obj.get("function") if isinstance(obj.get("function"), dict) else obj
    name = str(fn.get("name") or obj.get("name") or "").strip()
    if not name:
        return None
    args = fn.get("arguments", obj.get("arguments", {}))
    if args is None:
        args = {}
    elif isinstance(args, str):
        a_s = args.strip()
        if not a_s:
            args = {}
        else:
            try:
                args = json.loads(a_s)
            except Exception:
                try:
                    args = ast.literal_eval(a_s)
                except Exception:
                    return None
    if not isinstance(args, dict):
        return None
    try:
        json.dumps({"name": name, "arguments": args}, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return {"name": name, "arguments": args}


def _extract_tools_from_xml_tools_or_raw(raw_tools: Any) -> Optional[List[Dict[str, Any]]]:
    """Parse tools from OpenAI list, JSON array string, JSONL string, or list of JSONL strings (`xml_tools`)."""
    if raw_tools is None:
        return None
    collected: List[Any] = []
    if isinstance(raw_tools, list):
        for item in raw_tools:
            if isinstance(item, dict):
                collected.append(item)
            elif isinstance(item, str):
                s = item.strip()
                if not s:
                    continue
                if s.startswith("["):
                    try:
                        parsed = json.loads(s)
                        if isinstance(parsed, list):
                            collected.extend(parsed)
                            continue
                    except Exception:
                        pass
                for line in s.splitlines():
                    ln = line.strip()
                    if not ln:
                        continue
                    try:
                        parsed_ln = json.loads(ln)
                    except Exception:
                        try:
                            parsed_ln = ast.literal_eval(ln)
                        except Exception:
                            return None
                    if isinstance(parsed_ln, list):
                        collected.extend(parsed_ln)
                    elif isinstance(parsed_ln, dict):
                        collected.append(parsed_ln)
                    else:
                        return None
            else:
                return None
        return _normalize_tool_schema_list(collected)

    if isinstance(raw_tools, str):
        s = raw_tools.strip()
        if not s:
            return None
        if s.startswith("["):
            norm = _normalize_tool_schema_list(s)
            if norm:
                return norm
            try:
                arr = ast.literal_eval(s)
                if isinstance(arr, list):
                    return _normalize_tool_schema_list(arr)
            except Exception:
                pass
        for line in s.splitlines():
            ln = line.strip()
            if not ln:
                continue
            try:
                parsed_ln = json.loads(ln)
            except Exception:
                try:
                    parsed_ln = ast.literal_eval(ln)
                except Exception:
                    return None
            if isinstance(parsed_ln, dict):
                collected.append(parsed_ln)
            elif isinstance(parsed_ln, list):
                collected.extend(parsed_ln)
            else:
                return None
        return _normalize_tool_schema_list(collected)

    return None


def _normalize_inline_tool_call_tags(text: str) -> Optional[str]:
    """Normalize inline `<tool_call>...</tool_call>` blocks (JSON, JSON arrays, or Python dict literals) into canonical JSON blocks."""
    if "<tool_call>" not in text and "</tool_call>" not in text:
        return text
    if text.count("<tool_call>") != text.count("</tool_call>"):
        return None

    failed = False

    def _repl(match: re.Match[str]) -> str:
        nonlocal failed
        raw_inner = match.group(1).strip()
        if not raw_inner:
            failed = True
            return ""
        parsed_any: Any = None
        try:
            parsed_any = json.loads(raw_inner)
        except Exception:
            try:
                parsed_any = ast.literal_eval(raw_inner)
            except Exception:
                failed = True
                return ""
        items = parsed_any if isinstance(parsed_any, list) else [parsed_any]
        norm_calls: List[Dict[str, Any]] = []
        for it in items:
            c = _parse_python_or_json_dict(it)
            if not c:
                failed = True
                return ""
            norm_calls.append(c)
        formatted = _format_tool_call_blocks(norm_calls)
        if not formatted:
            failed = True
            return ""
        return formatted

    out = _INLINE_TOOL_CALL_RE.sub(_repl, text)
    if failed:
        return None
    if not parse_tool_calls(out):
        return None
    return out


def _build_preserved_tool_system_prompt(
    tools: Sequence[Dict[str, Any]],
    existing_system: str = "",
) -> Optional[str]:
    try:
        schema_json = json.dumps(list(tools), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        return None
    tool_block = f"<|tool_list_start|>\n{schema_json}\n<|tool_list_end|>"
    sys_clean = clean_text(existing_system, strip_web_markup=False)
    if not sys_clean:
        return _build_generic_tool_system_prompt(tools)

    # Strip <tools>...</tools> blocks if present and sanitize tag mentions cleanly
    sys_clean = _XML_TOOLS_BLOCK_RE.sub("", sys_clean)
    sys_clean = re.sub(r"Here are the available tools:\s*", "", sys_clean, flags=re.IGNORECASE)
    sys_clean = sys_clean.replace("<tools>", "").replace("</tools>", "").strip()
    if not sys_clean:
        return _build_generic_tool_system_prompt(tools)
    if "<tool_call>" not in sys_clean:
        sys_clean = (
            f"{sys_clean}\n\n"
            'When a tool is required, emit one or more <tool_call>{"name":"...","arguments":{...}}</tool_call> blocks.'
        )
    return f"{sys_clean}\n{tool_block}"


def _normalize_openai_or_mcp_tool_messages(
    row: Dict[str, Any],
    *,
    max_think_chars: int = 24000,
    is_code: bool = False,
    require_tools: bool = True,
) -> Optional[List[Dict[str, str]]]:
    """
    Unified normalizer for OpenAI / MCP / SmolAgents / Hermes / Nemotron tool-calling dialogues:
      - Extracts `tools` from `metadata["tools"]`, `row["tools"]`, `chat_template_kwargs["xml_tools"]`, or `<tools>...</tools>`.
      - Preserves & appends existing `system` content (`<policy>...</policy>`, `custom_instructions`) alongside `<|tool_list_start|>`.
      - Decodes JSON-encoded `messages` strings (`Toucan-1.5M`), OpenAI `tool_calls`, `role == "tool_call"`,
        and Python-dict `<tool_call>{'name':...}</tool_call>` payloads; merges consecutive `tool_call` turns.
      - Converts `role in ("tool", "tool_response", "observation", "function")` -> `role: "user"` `<tool_response>`.
      - Converts non-empty `reasoning_content` -> `<think>...</think>` without dropping empty-reasoning turns.
      - Applies `normalize_multiturn_think_retention` with per-turn `<think> <= max_think_chars`.
    """
    raw_msgs = row.get("messages") if row.get("messages") is not None else row.get("conversations")
    if isinstance(raw_msgs, str):
        try:
            raw_msgs = json.loads(raw_msgs)
        except Exception:
            return None
    if not isinstance(raw_msgs, list) or not raw_msgs:
        return None

    # Gather metadata / chat_template_kwargs
    raw_tools: Any = None
    meta = row.get("metadata")
    if isinstance(meta, str) and meta.strip():
        try:
            meta = json.loads(meta)
        except Exception:
            meta = None
    if isinstance(meta, dict) and meta.get("tools"):
        raw_tools = meta.get("tools")
    if not raw_tools and row.get("tools"):
        raw_tools = row.get("tools")

    custom_inst = ""
    kwargs = row.get("chat_template_kwargs")
    if isinstance(kwargs, dict):
        if not raw_tools and kwargs.get("xml_tools"):
            raw_tools = kwargs.get("xml_tools")
        custom_inst = clean_text(str(kwargs.get("custom_instructions") or ""), strip_web_markup=False)

    # Extract any existing system text (and fallback <tools> XML block)
    sys_parts: List[str] = []
    for turn in raw_msgs:
        if not isinstance(turn, dict):
            return None
        r0 = _normalize_role(turn.get("role", turn.get("from", "")))
        if r0 == "system":
            val = str(turn.get("content", turn.get("value", "")) or "")
            if not raw_tools:
                m_xml = _XML_TOOLS_BLOCK_RE.search(val)
                if m_xml:
                    raw_tools = m_xml.group(1)
            cleaned_sys = clean_text(_XML_TOOLS_BLOCK_RE.sub("", val), strip_web_markup=False)
            if cleaned_sys:
                sys_parts.append(cleaned_sys)

    if custom_inst and custom_inst not in "\n".join(sys_parts):
        sys_parts.append(custom_inst)
    existing_sys = "\n\n".join(p for p in sys_parts if p).strip()

    tools = _extract_tools_from_xml_tools_or_raw(raw_tools)
    if require_tools and not tools:
        return None

    out: List[Dict[str, str]] = []
    if tools:
        sys_prompt = _build_preserved_tool_system_prompt(tools, existing_system=existing_sys)
        if not sys_prompt:
            return None
        out.append({"role": "system", "content": sys_prompt})
    elif existing_sys:
        out.append({"role": "system", "content": existing_sys})

    for turn in raw_msgs:
        raw_role = _normalize_role(turn.get("role", turn.get("from", "")))
        if raw_role == "system":
            continue

        if raw_role in ("user", "human"):
            content = clean_text(str(turn.get("content", turn.get("value", "")) or ""), strip_web_markup=False)
            if not content:
                return None
            if content.lstrip().startswith(("Observation:", "Observation：")):
                wrapped = f"<tool_response>\n{content}\n</tool_response>"
                if out and out[-1]["role"] == "user" and out[-1]["content"].lstrip().startswith("<tool_response>"):
                    out[-1]["content"] = f"{out[-1]['content']}\n{wrapped}"
                else:
                    out.append({"role": "user", "content": wrapped})
            else:
                out.append({"role": "user", "content": content})
            continue

        if raw_role in ("tool", "tool_response", "observation", "function"):
            raw_tr = clean_text(str(turn.get("content", turn.get("value", "")) or ""), strip_web_markup=False)
            if not raw_tr:
                return None
            if raw_tr.lstrip().startswith("<tool_response>") and raw_tr.rstrip().endswith("</tool_response>"):
                wrapped = raw_tr.strip()
            else:
                wrapped = f"<tool_response>\n{raw_tr}\n</tool_response>"
            if out and out[-1]["role"] == "user" and out[-1]["content"].lstrip().startswith("<tool_response>"):
                out[-1]["content"] = f"{out[-1]['content']}\n{wrapped}"
            else:
                out.append({"role": "user", "content": wrapped})
            continue

        if raw_role == "tool_call":
            raw_tc = turn.get("content", turn.get("value", ""))
            parsed_tc = _parse_python_or_json_dict(raw_tc)
            if not parsed_tc:
                return None
            tc_block = _format_tool_call_blocks([parsed_tc])
            if not tc_block:
                return None
            if out and out[-1]["role"] == "assistant":
                out[-1]["content"] = f"{out[-1]['content']}\n{tc_block}"
            else:
                out.append({"role": "assistant", "content": tc_block})
            continue

        if raw_role == "assistant":
            reasoning = clean_text(str(turn.get("reasoning_content") or ""), strip_web_markup=False)
            raw_body = clean_text(str(turn.get("content", turn.get("value", "")) or ""), strip_web_markup=False)
            if "<tool_call>" in raw_body or "</tool_call>" in raw_body:
                norm_body = _normalize_inline_tool_call_tags(raw_body)
                if norm_body is None:
                    return None
                raw_body = norm_body

            tc_blocks = ""
            raw_tool_calls = turn.get("tool_calls")
            if isinstance(raw_tool_calls, str) and raw_tool_calls.strip():
                try:
                    raw_tool_calls = json.loads(raw_tool_calls)
                except Exception:
                    return None
            if isinstance(raw_tool_calls, list) and raw_tool_calls:
                parsed_calls: List[Dict[str, Any]] = []
                for tc in raw_tool_calls:
                    c = _parse_python_or_json_dict(tc)
                    if not c:
                        return None
                    parsed_calls.append(c)
                tc_blocks = _format_tool_call_blocks(parsed_calls) or ""
                if not tc_blocks:
                    return None

            if raw_body and tc_blocks:
                rest = f"{raw_body}\n{tc_blocks}"
            elif raw_body:
                rest = raw_body
            elif tc_blocks:
                rest = tc_blocks
            else:
                rest = ""

            if not rest:
                return None

            if reasoning.strip() and "<think>" not in rest and "</think>" not in rest:
                r_clean = reasoning.replace("<think>", "").replace("</think>", "").strip()
                if r_clean:
                    rest = f"<think>\n{r_clean}\n</think>\n{rest}"
            rest = re.sub(r"</think>\s*", "</think>\n", rest)
            out.append({"role": "assistant", "content": rest})
            continue

        return None

    while out and out[-1]["role"] not in ("assistant", "system"):
        out.pop()
    if not out or out[-1]["role"] != "assistant":
        return None
    if not any(m["role"] == "user" and not _is_tool_obs_or_response(m["content"]) for m in out):
        return None
    return normalize_multiturn_think_retention(
        out,
        max_think_chars=max_think_chars,
        allow_tool_call=True,
        is_code=is_code,
    )


def _extract_nemotron_cot_messages(
    row: Dict[str, Any],
    *,
    max_think_chars: int = 24000,
    is_code: bool = False,
) -> Optional[List[Dict[str, str]]]:
    reasoning_flag = str(row.get("reasoning") or "").strip().lower()
    if reasoning_flag and reasoning_flag != "on":
        return None
    raw_msgs = row.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        return None

    out: List[Dict[str, str]] = []
    for turn in raw_msgs:
        if not isinstance(turn, dict):
            return None
        role = _normalize_role(turn.get("role", turn.get("from", "")))
        if role == "system":
            continue
        if role not in ("user", "assistant"):
            return None
        content = clean_text(str(turn.get("content", turn.get("value", "")) or ""), strip_web_markup=False)
        rc = clean_text(str(turn.get("reasoning_content") or ""), strip_web_markup=False)
        if role == "assistant":
            if rc and "<think>" not in content and "</think>" not in content:
                rc_clean = rc.replace("<think>", "").replace("</think>", "").strip()
                if rc_clean:
                    content = f"<think>\n{rc_clean}\n</think>\n{content}" if content else ""
            content = normalize_openthoughts_text(content)
            if "</think>" in content and "<think>" not in content:
                content = "<think>\n" + content.lstrip()
        if not content:
            return None
        out.append({"role": role, "content": content})

    if not out or out[-1]["role"] != "assistant":
        return None
    if "<think>" not in out[-1]["content"] or "</think>" not in out[-1]["content"]:
        return None
    return normalize_multiturn_think_retention(
        out,
        max_think_chars=max_think_chars,
        allow_tool_call=False,
        is_code=is_code,
    )


def _extract_toucan_mcp_messages(row: Dict[str, Any], *, max_think_chars: int = 24000) -> Optional[List[Dict[str, str]]]:
    return _normalize_openai_or_mcp_tool_messages(row, max_think_chars=max_think_chars, require_tools=True)


def _extract_nemotron_tool_calling_messages(row: Dict[str, Any], *, max_think_chars: int = 24000) -> Optional[List[Dict[str, str]]]:
    return _normalize_openai_or_mcp_tool_messages(row, max_think_chars=max_think_chars, require_tools=True)


def _extract_nemotron_interactive_agent_messages(row: Dict[str, Any], *, max_think_chars: int = 24000) -> Optional[List[Dict[str, str]]]:
    return _normalize_openai_or_mcp_tool_messages(row, max_think_chars=max_think_chars, require_tools=True)


def _extract_hermes_reasoning_tool_messages(row: Dict[str, Any], *, max_think_chars: int = 24000) -> Optional[List[Dict[str, str]]]:
    return _normalize_openai_or_mcp_tool_messages(row, max_think_chars=max_think_chars, require_tools=True)


def _extract_smoltalk2_toolcalling_messages(row: Dict[str, Any], *, max_think_chars: int = 24000) -> Optional[List[Dict[str, str]]]:
    return _normalize_openai_or_mcp_tool_messages(row, max_think_chars=max_think_chars, require_tools=True)


def _extract_smoltalk2_think_messages(row: Dict[str, Any], *, max_think_chars: int = 24000) -> Optional[List[Dict[str, str]]]:
    """Extract SmolTalk2 `<think>` dialogues (`multi_turn_reasoning_if_think`, `systemchats_Qwen3_32B_think`, `LongAlign_64k_think`)."""
    raw_msgs = row.get("messages") if row.get("messages") is not None else row.get("conversations")
    msgs = _normalize_conv_list(raw_msgs, drop_system=False)
    if not msgs:
        return None
    kwargs = row.get("chat_template_kwargs")
    if isinstance(kwargs, dict):
        ci = clean_text(str(kwargs.get("custom_instructions") or ""), strip_web_markup=False)
        if ci:
            if msgs[0]["role"] == "system":
                if ci not in msgs[0]["content"]:
                    msgs[0] = {"role": "system", "content": f"{msgs[0]['content']}\n\n{ci}"}
            else:
                msgs.insert(0, {"role": "system", "content": ci})
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if not msgs or msgs[-1]["role"] != "assistant":
        return None
    normed: List[Dict[str, str]] = []
    for m in msgs:
        c = normalize_openthoughts_text(m["content"]) if m["role"] == "assistant" else m["content"]
        if not c:
            return None
        normed.append({"role": m["role"], "content": c})
    return normalize_multiturn_think_retention(
        normed,
        max_think_chars=max_think_chars,
        allow_tool_call=False,
        is_code=False,
    )


def _extract_tulu3_sft_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    raw_msgs = row.get("messages") if row.get("messages") is not None else row.get("conversations")
    msgs = _normalize_conv_list(raw_msgs, drop_system=False)
    if not msgs or len(msgs) < 2:
        return None
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if not msgs or msgs[-1]["role"] != "assistant":
        return None
    if not any(m["role"] == "user" for m in msgs):
        return None
    return msgs


def _extract_truthy_dpo_pair(row: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, str]], str, str]]:
    prompt_txt = clean_text(str(row.get("prompt", "") or ""))
    chosen = clean_text(str(row.get("chosen", "") or ""))
    rejected = clean_text(str(row.get("rejected", "") or ""))
    if not prompt_txt or not chosen or not rejected:
        return None
    sys_txt = clean_text(str(row.get("system", "") or ""))
    ctx: List[Dict[str, str]] = []
    if sys_txt and not _contains_brand_or_bad_unicode(sys_txt):
        ctx.append({"role": "system", "content": sys_txt})
    ctx.append({"role": "user", "content": prompt_txt})
    return ctx, chosen, rejected


def _extract_math_step_dpo_pair(row: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, str]], str, str]]:
    prompt_txt = clean_text(str(row.get("prompt", "") or ""))
    if not prompt_txt:
        return None
    init_steps = str(row.get("initial_reason_steps", "") or "").strip()
    full_c = str(row.get("full_chosen", "") or "")
    full_r = str(row.get("full_rejected", "") or "")
    step_c = str(row.get("chosen", "") or "")
    step_r = str(row.get("rejected", "") or "")

    c_body = full_c if len(full_c.strip()) >= len(step_c.strip()) else step_c
    r_body = full_r if len(full_r.strip()) >= len(step_r.strip()) else step_r
    c_body = clean_text(c_body)
    r_body = clean_text(r_body)
    if not c_body or not r_body:
        return None

    chosen = f"{init_steps}\n{c_body}".strip() if init_steps else c_body
    rejected = f"{init_steps}\n{r_body}".strip() if init_steps else r_body
    return [{"role": "user", "content": prompt_txt}], chosen, rejected


def _count_user_turns(messages: Sequence[Dict[str, str]]) -> int:
    return sum(1 for m in messages if m.get("role") == "user")


def _total_chars(messages: Sequence[Dict[str, str]]) -> int:
    return sum(len(str(m.get("content", "") or "")) for m in messages)


def _approx_tokens(messages: Sequence[Dict[str, str]]) -> int:
    total = 0.0
    for m in messages:
        txt = str(m.get("content", "") or "")
        cjk = len(_CJK_CHAR_RE.findall(txt))
        non_cjk = max(0, len(txt) - cjk)
        total += cjk * 0.75 + non_cjk * 0.30 + 6.0
    return int(round(total))


def _messages_dedup_key(messages: Sequence[Dict[str, str]]) -> str:
    return json.dumps(
        [{"r": m["role"], "c": _WS_RE.sub(" ", m["content"]).strip()} for m in messages],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _messages_simhash_text(messages: Sequence[Dict[str, str]]) -> str:
    return "\n".join(m["content"] for m in messages if m["role"] in ("user", "assistant"))


def _dpo_dedup_key(prompt: Sequence[Dict[str, str]], chosen: str, rejected: str) -> str:
    return json.dumps(
        {
            "p": [{"r": m["role"], "c": _WS_RE.sub(" ", m["content"]).strip()} for m in prompt],
            "c": _WS_RE.sub(" ", chosen).strip(),
            "r": _WS_RE.sub(" ", rejected).strip(),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _dpo_simhash_text(prompt: Sequence[Dict[str, str]], chosen: str) -> str:
    p_txt = "\n".join(m["content"] for m in prompt if m["role"] == "user")
    return f"{p_txt}\n{chosen}"


def _open_sft_source_iter(
    source_key: str,
    cache_dir: Path,
    offline_sources: Optional[Dict[str, Iterable[Dict[str, Any]]]],
    *,
    max_scan: Optional[int] = None,
) -> Iterable[Dict[str, Any]]:
    if offline_sources is not None:
        it = offline_sources.get(source_key, ())
        for idx, row in enumerate(it):
            if max_scan is not None and idx >= max_scan:
                break
            yield row
        return

    count = 0
    if source_key == "chinese_r1_distill":
        path = _download_hf_file(
            "Congliu/Chinese-DeepSeek-R1-Distill-data-110k-SFT",
            "distill_r1_110k_sft.jsonl",
            cache_dir,
        )
        for row in _iter_jsonl_file(path):
            yield row
            count += 1
            if max_scan is not None and count >= max_scan:
                return
    elif source_key == "openthoughts":
        shards = [
            p for p in _list_hf_repo_files("open-thoughts/OpenThoughts-114k", prefix="data/", suffixes=(".parquet",))
            if "/train-" in p or p.startswith("data/train")
        ]
        for shard in shards:
            path = _download_hf_file("open-thoughts/OpenThoughts-114k", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "openthoughts2":
        shards = [
            p for p in _list_hf_repo_files("open-thoughts/OpenThoughts2-1M", prefix="data/", suffixes=(".parquet",))
            if "train-" in p
        ]
        for shard in shards:
            path = _download_hf_file("open-thoughts/OpenThoughts2-1M", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "openthoughts3":
        raw_shards = [
            p for p in _list_hf_repo_files("open-thoughts/OpenThoughts3-1.2M", prefix="data/", suffixes=(".parquet",))
            if "train-" in p
        ]
        # Stride across code/math/science shards (120 total) so early shards' long/truncated traces don't starve math/science
        step = min(10, max(1, len(raw_shards)))
        shards = [raw_shards[i] for off in range(step) for i in range(off, len(raw_shards), step)]
        per_shard_cap = 2500 if max_scan is not None else None
        for shard in shards:
            path = _download_hf_file("open-thoughts/OpenThoughts3-1.2M", shard, cache_dir)
            shard_cnt = 0
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                shard_cnt += 1
                if max_scan is not None and count >= max_scan:
                    return
                if per_shard_cap is not None and shard_cnt >= per_shard_cap:
                    break
    elif source_key in ("nemotron_math_cot", "nemotron_code_cot", "nemotron_stem_cot", "nemotron_tool_calling"):
        prefix_map = {
            "nemotron_math_cot": "data/math-",
            "nemotron_code_cot": "data/code-",
            "nemotron_stem_cot": "data/stem-",
            "nemotron_tool_calling": "data/tool-",
        }
        shards = _list_hf_repo_files(
            "nvidia/Nemotron-Post-Training-Dataset-v1",
            prefix=prefix_map[source_key],
            suffixes=(".parquet",),
        )
        for shard in shards:
            path = _download_hf_file("nvidia/Nemotron-Post-Training-Dataset-v1", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "toucan_mcp":
        shards = _list_hf_repo_files("Agent-Ark/Toucan-1.5M", prefix="SFT/train-", suffixes=(".parquet",))
        for shard in shards:
            path = _download_hf_file("Agent-Ark/Toucan-1.5M", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "nemotron_interactive_agent":
        path = _download_hf_file("nvidia/Nemotron-Agentic-v1", "data/interactive_agent.jsonl", cache_dir)
        for row in _iter_jsonl_file(path):
            yield row
            count += 1
            if max_scan is not None and count >= max_scan:
                return
    elif source_key == "hermes_reasoning_tool":
        shards = _list_hf_repo_files("interstellarninja/hermes_reasoning_tool_use", prefix="data/", suffixes=(".parquet",))
        for shard in shards:
            path = _download_hf_file("interstellarninja/hermes_reasoning_tool_use", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key in (
        "smoltalk2_toolcalling",
        "smoltalk2_multiturn_if",
        "smoltalk2_systemchats_think",
        "smoltalk2_longalign_think",
        "smoltalk2_magpie_ultra",
    ):
        smol2_prefix = {
            "smoltalk2_toolcalling": "SFT/smolagents_toolcalling_traces_think",
            "smoltalk2_multiturn_if": "SFT/multi_turn_reasoning_if_think",
            "smoltalk2_systemchats_think": "SFT/smoltalk_systemchats_Qwen3_32B_think",
            "smoltalk2_longalign_think": "SFT/LongAlign_64k_Qwen3_32B_yarn_131k_think",
            "smoltalk2_magpie_ultra": "SFT/smoltalk_smollm3_smol_magpie_ultra_no_think",
        }[source_key]
        shards = _list_hf_repo_files("HuggingFaceTB/smoltalk2", prefix=smol2_prefix, suffixes=(".parquet",))
        for shard in shards:
            path = _download_hf_file("HuggingFaceTB/smoltalk2", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "tulu3_sft":
        shards = _list_hf_repo_files("allenai/tulu-3-sft-mixture", prefix="data/train-", suffixes=(".parquet",))
        for shard in shards:
            path = _download_hf_file("allenai/tulu-3-sft-mixture", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "bespoke_stratos":
        shards = _list_hf_repo_files("bespokelabs/Bespoke-Stratos-17k", suffixes=(".parquet",))
        for shard in shards:
            path = _download_hf_file("bespokelabs/Bespoke-Stratos-17k", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "s1k":
        shards = _list_hf_repo_files("simplescaling/s1K-1.1", suffixes=(".parquet",))
        for shard in shards:
            path = _download_hf_file("simplescaling/s1K-1.1", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "opencodereasoning_cot":
        shards = [
            p for p in _list_hf_repo_files("nvidia/OpenCodeReasoning", prefix="split_0/", suffixes=(".parquet",))
        ]
        for shard in shards:
            path = _download_hf_file("nvidia/OpenCodeReasoning", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "deepmath_cot":
        shards = _list_hf_repo_files("zwhe99/DeepMath-103K", prefix="data/", suffixes=(".parquet",))
        for shard in shards:
            path = _download_hf_file("zwhe99/DeepMath-103K", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "smoltalk":
        shards = [
            p for p in _list_hf_repo_files("HuggingFaceTB/smoltalk", prefix="data/all/", suffixes=(".parquet",))
            if "/train-" in p
        ]
        for shard in shards:
            path = _download_hf_file("HuggingFaceTB/smoltalk", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "smoltalk_apigen":
        local_dir = cache_dir / "files" / "HuggingFaceTB__smoltalk" / "data" / "all"
        local_shards = sorted(local_dir.glob("train-*.parquet")) if local_dir.is_dir() else []
        if local_shards:
            for path in local_shards:
                for row in _iter_parquet_file(path):
                    if str(row.get("source") or "").strip().lower() != "apigen-80k":
                        continue
                    yield row
                    count += 1
                    if max_scan is not None and count >= max_scan:
                        return
        else:
            shards = [
                p for p in _list_hf_repo_files("HuggingFaceTB/smoltalk", prefix="data/all/", suffixes=(".parquet",))
                if "/train-" in p
            ]
            for shard in shards:
                path = _download_hf_file("HuggingFaceTB/smoltalk", shard, cache_dir)
                for row in _iter_parquet_file(path):
                    if str(row.get("source") or "").strip().lower() != "apigen-80k":
                        continue
                    yield row
                    count += 1
                    if max_scan is not None and count >= max_scan:
                        return
    elif source_key == "toolace":
        path = _download_hf_file("Team-ACE/ToolACE", "data.json", cache_dir)
        for row in _iter_json_or_jsonl_file(path):
            yield row
            count += 1
            if max_scan is not None and count >= max_scan:
                return
    elif source_key == "xlam_irrelevance":
        path = _download_hf_file("MadeAgents/xlam-irrelevance-7.5k", "xlam-7.5k-irrelevancek.json", cache_dir)
        for row in _iter_json_or_jsonl_file(path):
            yield row
            count += 1
            if max_scan is not None and count >= max_scan:
                return
    elif source_key == "infinity_instruct_zh":
        for shard_idx in range(8):
            shard = f"Gen/train-{shard_idx:05d}-of-00015.parquet"
            path = _download_modelscope_file("BAAI", "Infinity-Instruct", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "code_sft":
        # Interleave CodeFeedback & Magicoder so both contribute cleanly
        cf_path = _download_hf_file(
            "m-a-p/CodeFeedback-Filtered-Instruction",
            "CodeFeedback-Filtered-Instruction.jsonl",
            cache_dir,
        )
        mg_path = _download_hf_file(
            "ise-uiuc/Magicoder-OSS-Instruct-75K",
            "data-oss_instruct-decontaminated.jsonl",
            cache_dir,
        )
        cf_it = iter(_iter_jsonl_file(cf_path))
        mg_it = iter(_iter_jsonl_file(mg_path))
        cf_done, mg_done = False, False
        while not (cf_done and mg_done):
            if not cf_done:
                try:
                    yield next(cf_it)
                    count += 1
                    if max_scan is not None and count >= max_scan:
                        return
                except StopIteration:
                    cf_done = True
            if not mg_done:
                try:
                    yield next(mg_it)
                    count += 1
                    if max_scan is not None and count >= max_scan:
                        return
                except StopIteration:
                    mg_done = True
    elif source_key == "longalign":
        path = _download_hf_file(
            "zai-org/LongAlign-10k",
            "long.jsonl",
            cache_dir,
        )
        for row in _iter_jsonl_file(path):
            yield row
            count += 1
            if max_scan is not None and count >= max_scan:
                return


def _open_dpo_source_iter(
    source_key: str,
    cache_dir: Path,
    offline_sources: Optional[Dict[str, Iterable[Dict[str, Any]]]],
) -> Iterable[Dict[str, Any]]:
    if offline_sources is not None:
        return offline_sources.get(source_key, ())

    if source_key == "infinity_preference":
        shards = _list_hf_repo_files("BAAI/Infinity-Preference", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("BAAI/Infinity-Preference", s, cache_dir)))
    if source_key == "ultrafeedback":
        path = _download_hf_file(
            "HuggingFaceH4/ultrafeedback_binarized",
            "data/train_prefs-00000-of-00001.parquet",
            cache_dir,
        )
        return _iter_parquet_file(path)
    if source_key == "ultrafeedback_clean":
        shards = _list_hf_repo_files("argilla/ultrafeedback-binarized-preferences-cleaned", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("argilla/ultrafeedback-binarized-preferences-cleaned", s, cache_dir)))
    if source_key == "dpo_en_zh":
        en_path = _download_hf_file("llamafactory/DPO-En-Zh-20k", "dpo_en.json", cache_dir)
        zh_path = _download_hf_file("llamafactory/DPO-En-Zh-20k", "dpo_zh.json", cache_dir)
        def _interleave_en_zh():
            it_zh = iter(_iter_json_or_jsonl_file(zh_path))
            it_en = iter(_iter_json_or_jsonl_file(en_path))
            zh_done, en_done = False, False
            while not (zh_done and en_done):
                if not zh_done:
                    try:
                        yield next(it_zh)
                    except StopIteration:
                        zh_done = True
                if not en_done:
                    try:
                        yield next(it_en)
                    except StopIteration:
                        en_done = True
        return _interleave_en_zh()
    if source_key == "capybara_dpo":
        shards = _list_hf_repo_files("argilla/distilabel-capybara-dpo-7k-binarized", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("argilla/distilabel-capybara-dpo-7k-binarized", s, cache_dir)))
    if source_key == "intel_orca_dpo":
        shards = _list_hf_repo_files("argilla/distilabel-intel-orca-dpo-pairs", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("argilla/distilabel-intel-orca-dpo-pairs", s, cache_dir)))
    if source_key == "acecode_dpo":
        shards = _list_hf_repo_files("TIGER-Lab/AceCode-89K", prefix="data/", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("TIGER-Lab/AceCode-89K", s, cache_dir)))
    if source_key == "truthy_dpo":
        path = _download_hf_file(
            "jondurbin/truthy-dpo-v0.1",
            "truthy-dpo.parquet",
            cache_dir,
        )
        return _iter_parquet_file(path)
    if source_key == "math_step_dpo":
        shards = _list_hf_repo_files("xinlai/Math-Step-DPO-10K", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("xinlai/Math-Step-DPO-10K", s, cache_dir)))
    if source_key == "smoltalk2_think_pref":
        shards = _list_hf_repo_files(
            "HuggingFaceTB/smoltalk2",
            prefix="Preference/tulu_3_8b_pref_mix_Qwen3_32B_Qwen3_0.6B_think",
            suffixes=(".parquet",),
        )
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("HuggingFaceTB/smoltalk2", s, cache_dir)))
    if source_key == "dolci_think_dpo":
        shards = _list_hf_repo_files("allenai/Dolci-Think-DPO-7B", prefix="data/train-", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("allenai/Dolci-Think-DPO-7B", s, cache_dir)))
    if source_key == "helpsteer3_pref":
        path = _download_hf_file("nvidia/HelpSteer3", "preference/train.jsonl.gz", cache_dir)
        return _iter_gzip_jsonl_file(path)
    if source_key == "tulu3_pref":
        shards = _list_hf_repo_files("allenai/llama-3.1-tulu-3-8b-preference-mixture", prefix="data/train-", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("allenai/llama-3.1-tulu-3-8b-preference-mixture", s, cache_dir)))
    if source_key == "skywork_reward_pref":
        shards = _list_hf_repo_files("Skywork/Skywork-Reward-Preference-80K-v0.2", prefix="data/train-", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("Skywork/Skywork-Reward-Preference-80K-v0.2", s, cache_dir)))
    return ()


def _reservoir_add(bucket: List[Dict[str, Any]], item: Dict[str, Any], cap: int, seen_in_bucket: int, rng: random.Random) -> None:
    if cap <= 0:
        return
    if len(bucket) < cap:
        bucket.append(item)
    else:
        j = rng.randrange(seen_in_bucket)
        if j < cap:
            bucket[j] = item


def collect_open_sft(
    cache_dir: Path,
    *,
    target_counts: Optional[Dict[str, int]] = None,
    seed: int = 42,
    offline_sources: Optional[Dict[str, Iterable[Dict[str, Any]]]] = None,
    cot_max_think_chars: int = 24000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Collect and denoise open HF SFT datasets into `cache_dir` (or from `offline_sources`),
    prioritizing multi-turn (`2-5`, `6-12`, `13+` turns), concise/medium CoT traces
    (`<= 24,000` chars by default), and long-context rows
    up to 16K tokens, with exact + SimHash(max_hamming=3) deduplication and
    `is_clean_posttrain_record(stage="sft")` enforcement.
    """
    cache_path = Path(cache_dir)
    if offline_sources is None:
        cache_path.mkdir(parents=True, exist_ok=True)
        _ensure_no_readme_in_dir(cache_path)

    rng = random.Random(seed)
    exact_dedup = Deduplicator()
    sim_dedup = SimHashDeduplicator(max_hamming=3)

    if offline_sources is not None:
        active_targets: Dict[str, int] = {
            k: (target_counts[k] if target_counts and k in target_counts else DEFAULT_SFT_TARGETS.get(k, 10000))
            for k in offline_sources.keys()
        }
    elif target_counts is not None:
        active_targets = {k: int(v) for k, v in target_counts.items() if int(v) > 0}
    else:
        active_targets = dict(DEFAULT_SFT_TARGETS)

    # Cap max chars around 48K (~16K tokens) so 16K training rows are preserved without absurd 200K outliers
    max_total_chars = 52000

    all_rows: List[Dict[str, Any]] = []
    per_source_stats: Dict[str, Dict[str, Any]] = {}

    cot_sources = {
        "chinese_r1_distill",
        "openthoughts",
        "openthoughts2",
        "openthoughts3",
        "nemotron_math_cot",
        "nemotron_code_cot",
        "nemotron_stem_cot",
        "bespoke_stratos",
        "s1k",
        "opencodereasoning_cot",
        "deepmath_cot",
    }
    open_tool_sources = {
        "smoltalk_apigen",
        "toolace",
        "xlam_irrelevance",
        "nemotron_tool_calling",
        "toucan_mcp",
        "nemotron_interactive_agent",
        "hermes_reasoning_tool",
        "smoltalk2_toolcalling",
    }
    per_turn_think_cap = 24000

    for src_key, target in active_targets.items():
        if target <= 0:
            continue
        st: Dict[str, Any] = {
            "seen": 0,
            "kept": 0,
            "dropped_invalid": 0,
            "dropped_dup": 0,
            "dropped_near_dup": 0,
        }

        is_code_src = src_key in ("code_sft", "opencodereasoning_cot", "nemotron_code_cot")
        allow_tc_src = src_key in open_tool_sources
        if src_key == "chinese_r1_distill":
            extractor = _extract_chinese_r1_messages
            src_tag = "hf_chinese_r1_distill"
            base_cat = "cot"
            max_scan = max(target * 6, 60000) if offline_sources is None else None
        elif src_key == "openthoughts":
            extractor = _extract_openthoughts_messages
            src_tag = "hf_openthoughts_114k"
            base_cat = "cot"
            max_scan = max(target * 8, 45000) if offline_sources is None else None
        elif src_key == "openthoughts2":
            extractor = _extract_openthoughts_messages
            src_tag = "hf_openthoughts2"
            base_cat = "cot"
            max_scan = max(target * 8, 40000) if offline_sources is None else None
        elif src_key == "openthoughts3":
            extractor = _extract_openthoughts_messages
            src_tag = "hf_openthoughts3"
            base_cat = "cot"
            max_scan = max(target * 15, 200000) if offline_sources is None else None
        elif src_key == "nemotron_math_cot":
            extractor = lambda r: _extract_nemotron_cot_messages(r, max_think_chars=cot_max_think_chars, is_code=False)
            src_tag = "hf_nemotron_math_cot"
            base_cat = "cot"
            max_scan = max(target * 10, 80000) if offline_sources is None else None
        elif src_key == "nemotron_code_cot":
            extractor = lambda r: _extract_nemotron_cot_messages(r, max_think_chars=cot_max_think_chars, is_code=True)
            src_tag = "hf_nemotron_code_cot"
            base_cat = "cot"
            max_scan = max(target * 10, 80000) if offline_sources is None else None
        elif src_key == "nemotron_stem_cot":
            extractor = lambda r: _extract_nemotron_cot_messages(r, max_think_chars=cot_max_think_chars, is_code=False)
            src_tag = "hf_nemotron_stem_cot"
            base_cat = "cot"
            max_scan = max(target * 6, 50000) if offline_sources is None else None
        elif src_key == "bespoke_stratos":
            extractor = _extract_openthoughts_messages
            src_tag = "hf_bespoke_stratos"
            base_cat = "cot"
            max_scan = max(target * 8, 20000) if offline_sources is None else None
        elif src_key == "s1k":
            extractor = _extract_s1k_messages
            src_tag = "hf_s1k"
            base_cat = "cot"
            max_scan = None
        elif src_key == "opencodereasoning_cot":
            extractor = _extract_opencodereasoning_messages
            src_tag = "hf_opencodereasoning_cot"
            base_cat = "cot"
            max_scan = max(target * 8, 80000) if offline_sources is None else None
        elif src_key == "deepmath_cot":
            extractor = lambda r: _extract_deepmath_cot_messages(r, max_think_chars=cot_max_think_chars)
            src_tag = "hf_deepmath_cot"
            base_cat = "cot"
            max_scan = max(target * 6, 45000) if offline_sources is None else None
        elif src_key == "smoltalk":
            extractor = _extract_smoltalk_messages
            src_tag = "hf_smoltalk"
            base_cat = "chat"
            max_scan = max(target * 25, 250000) if offline_sources is None else None
        elif src_key == "smoltalk_apigen":
            extractor = _extract_smoltalk_apigen_messages
            src_tag = "hf_smoltalk_apigen"
            base_cat = "tool"
            max_scan = max(target * 12, 18500) if offline_sources is None else None
        elif src_key == "toolace":
            extractor = _extract_toolace_messages
            src_tag = "hf_toolace"
            base_cat = "tool"
            max_scan = max(target * 10, 12000) if offline_sources is None else None
        elif src_key == "xlam_irrelevance":
            extractor = _extract_xlam_irrelevance_messages
            src_tag = "hf_xlam_irrelevance"
            base_cat = "tool"
            max_scan = max(target * 8, 7500) if offline_sources is None else None
        elif src_key == "nemotron_tool_calling":
            extractor = lambda r: _extract_nemotron_tool_calling_messages(r, max_think_chars=per_turn_think_cap)
            src_tag = "hf_nemotron_tool_calling"
            base_cat = "tool"
            max_scan = max(target * 10, 80000) if offline_sources is None else None
        elif src_key == "toucan_mcp":
            extractor = lambda r: _extract_toucan_mcp_messages(r, max_think_chars=per_turn_think_cap)
            src_tag = "hf_toucan_mcp"
            base_cat = "tool"
            max_scan = max(target * 10, 120000) if offline_sources is None else None
        elif src_key == "nemotron_interactive_agent":
            extractor = lambda r: _extract_nemotron_interactive_agent_messages(r, max_think_chars=per_turn_think_cap)
            src_tag = "hf_nemotron_interactive_agent"
            base_cat = "tool"
            max_scan = max(target * 10, 40000) if offline_sources is None else None
        elif src_key == "hermes_reasoning_tool":
            extractor = lambda r: _extract_hermes_reasoning_tool_messages(r, max_think_chars=per_turn_think_cap)
            src_tag = "hf_hermes_reasoning_tool"
            base_cat = "tool"
            max_scan = max(target * 10, 50000) if offline_sources is None else None
        elif src_key == "smoltalk2_toolcalling":
            extractor = lambda r: _extract_smoltalk2_toolcalling_messages(r, max_think_chars=per_turn_think_cap)
            src_tag = "hf_smoltalk2_toolcalling"
            base_cat = "tool"
            max_scan = max(target * 6, 15000) if offline_sources is None else None
        elif src_key == "smoltalk2_multiturn_if":
            extractor = lambda r: _extract_smoltalk2_think_messages(r, max_think_chars=per_turn_think_cap)
            src_tag = "hf_smoltalk2_multiturn_if"
            base_cat = "chat"
            max_scan = max(target * 6, 35000) if offline_sources is None else None
        elif src_key == "smoltalk2_systemchats_think":
            extractor = lambda r: _extract_smoltalk2_think_messages(r, max_think_chars=per_turn_think_cap)
            src_tag = "hf_smoltalk2_systemchats_think"
            base_cat = "chat"
            max_scan = max(target * 6, 30000) if offline_sources is None else None
        elif src_key == "smoltalk2_longalign_think":
            extractor = lambda r: _extract_smoltalk2_think_messages(r, max_think_chars=per_turn_think_cap)
            src_tag = "hf_smoltalk2_longalign_think"
            base_cat = "chat"
            max_scan = None
        elif src_key == "smoltalk2_magpie_ultra":
            extractor = _extract_smoltalk_messages
            src_tag = "hf_smoltalk2_magpie_ultra"
            base_cat = "chat"
            max_scan = max(target * 8, 60000) if offline_sources is None else None
        elif src_key == "tulu3_sft":
            extractor = _extract_tulu3_sft_messages
            src_tag = "hf_tulu3_sft"
            base_cat = "chat"
            max_scan = max(target * 8, 60000) if offline_sources is None else None
        elif src_key == "infinity_instruct_zh":
            extractor = _extract_infinity_instruct_zh_messages
            src_tag = "hf_infinity_instruct_zh"
            base_cat = "chat"
            max_scan = max(target * 25, 400000) if offline_sources is None else None
        elif src_key == "code_sft":
            extractor = _extract_code_messages
            src_tag = "hf_code_sft"
            base_cat = "code"
            max_scan = max(target * 8, 45000) if offline_sources is None else None
        elif src_key == "longalign":
            extractor = _extract_longalign_messages
            src_tag = "hf_longalign_10k"
            base_cat = "chat"
            max_scan = max(target * 4, 12000) if offline_sources is None else None
        else:
            continue

        # Priority buckets:
        # - For chat/multiturn: 13+, 6-12, 2-5 turns, long, std
        # - For CoT sources: b_std holds concise traces (think_body <= 3000 chars), b_long holds medium traces (3000 < think_body <= cot_max_think_chars)
        b_13plus: List[Dict[str, Any]] = []
        b_6_12: List[Dict[str, Any]] = []
        b_2_5: List[Dict[str, Any]] = []
        b_long: List[Dict[str, Any]] = []
        b_std: List[Dict[str, Any]] = []
        b_syschat: List[Dict[str, Any]] = []
        b_summarize: List[Dict[str, Any]] = []
        b_toucan_irrel: List[Dict[str, Any]] = []
        seen_counts = {"13plus": 0, "6_12": 0, "2_5": 0, "long": 0, "std": 0, "syschat": 0, "summarize": 0, "toucan_irrel": 0}
        syschat_quota = min(int(round(target * 0.24)), 2500) if (src_key == "smoltalk" and target >= 4) else 0
        summarize_quota = min(int(round(target * 0.19)), 2000) if (src_key == "smoltalk" and target >= 4) else 0
        toucan_irrel_quota = max(1, min(int(round(target * 0.25)), 3000)) if src_key == "toucan_mcp" else 0

        try:
            for raw_row in _open_sft_source_iter(src_key, cache_path, offline_sources, max_scan=max_scan):
                st["seen"] += 1
                raw_subsource = str(raw_row.get("source") or "").strip().lower() if src_key == "smoltalk" else ""
                if src_key == "smoltalk" and raw_subsource == "apigen-80k":
                    st["dropped_invalid"] += 1
                    continue
                msgs = extractor(raw_row)
                if not msgs:
                    st["dropped_invalid"] += 1
                    continue

                total_chars = _total_chars(msgs)
                if total_chars > max_total_chars:
                    st["dropped_invalid"] += 1
                    continue
                if src_key == "longalign" and total_chars < 6000:
                    st["dropped_invalid"] += 1
                    continue

                # CoT length cap & structure check
                think_body_len = 0
                if src_key in cot_sources:
                    asst_last = msgs[-1]["content"] if msgs and msgs[-1]["role"] == "assistant" else ""
                    if "<think>" in asst_last and "</think>" in asst_last:
                        tb_end = asst_last.find("</think>")
                        tb_start = asst_last.find("<think>") + len("<think>")
                        think_body_len = len(asst_last[tb_start:tb_end].strip())
                        if think_body_len > cot_max_think_chars:
                            st["dropped_invalid"] += 1
                            continue
                    elif src_key in (
                        "opencodereasoning_cot",
                        "deepmath_cot",
                        "s1k",
                        "bespoke_stratos",
                        "openthoughts2",
                        "openthoughts3",
                        "nemotron_math_cot",
                        "nemotron_code_cot",
                        "nemotron_stem_cot",
                    ):
                        st["dropped_invalid"] += 1
                        continue

                has_code = is_code_src or any("```" in m["content"] for m in msgs)
                if not is_clean_messages(
                    msgs, is_code=has_code, check_refusal=True, allow_tool_call=allow_tc_src
                ):
                    st["dropped_invalid"] += 1
                    continue

                n_user = _count_user_turns(msgs)
                cat = "multiturn" if (n_user >= 2 and base_cat == "chat") else base_cat
                rec = {"messages": msgs, "source": src_tag, "category": cat}
                if is_code_src:
                    rec["is_code"] = True

                ok_hygiene, _ = is_clean_posttrain_record(stage="sft", record=rec)
                if not ok_hygiene:
                    st["dropped_invalid"] += 1
                    continue

                dedup_key = _messages_dedup_key(msgs)
                if exact_dedup.add_if_new(dedup_key) is None:
                    st["dropped_dup"] += 1
                    continue

                sim_text = _messages_simhash_text(msgs)
                if sim_dedup.is_near_duplicate_or_add(sim_text):
                    st["dropped_near_dup"] += 1
                    continue

                toucan_subset = str(raw_row.get("subset_name") or "").strip().lower() if src_key == "toucan_mcp" else ""
                real_user_turns = sum(
                    1 for m in msgs if m.get("role") == "user" and not m.get("content", "").lstrip().startswith("<tool_response>")
                )
                if src_key == "smoltalk" and raw_subsource == "systemchats-30k" and syschat_quota > 0:
                    seen_counts["syschat"] += 1
                    _reservoir_add(b_syschat, rec, max(syschat_quota * 2, syschat_quota), seen_counts["syschat"], rng)
                elif src_key == "smoltalk" and raw_subsource == "smol-summarize" and summarize_quota > 0:
                    seen_counts["summarize"] += 1
                    _reservoir_add(b_summarize, rec, max(summarize_quota * 2, summarize_quota), seen_counts["summarize"], rng)
                elif src_key == "toucan_mcp":
                    if toucan_subset == "irrelevant" and toucan_irrel_quota > 0:
                        seen_counts["toucan_irrel"] += 1
                        _reservoir_add(b_toucan_irrel, rec, max(toucan_irrel_quota * 2, toucan_irrel_quota), seen_counts["toucan_irrel"], rng)
                    elif toucan_subset == "multi-turn" or real_user_turns >= 2:
                        if n_user >= 13:
                            seen_counts["13plus"] += 1
                            _reservoir_add(b_13plus, rec, target, seen_counts["13plus"], rng)
                        elif n_user >= 6:
                            seen_counts["6_12"] += 1
                            _reservoir_add(b_6_12, rec, target, seen_counts["6_12"], rng)
                        else:
                            seen_counts["2_5"] += 1
                            _reservoir_add(b_2_5, rec, target, seen_counts["2_5"], rng)
                    elif total_chars >= 10000:
                        seen_counts["long"] += 1
                        _reservoir_add(b_long, rec, target, seen_counts["long"], rng)
                    else:
                        seen_counts["std"] += 1
                        _reservoir_add(b_std, rec, target, seen_counts["std"], rng)
                elif n_user >= 13:
                    seen_counts["13plus"] += 1
                    _reservoir_add(b_13plus, rec, target, seen_counts["13plus"], rng)
                elif n_user >= 6:
                    seen_counts["6_12"] += 1
                    _reservoir_add(b_6_12, rec, target, seen_counts["6_12"], rng)
                elif n_user >= 2:
                    seen_counts["2_5"] += 1
                    _reservoir_add(b_2_5, rec, target, seen_counts["2_5"], rng)
                elif src_key in cot_sources:
                    if think_body_len > 3000:
                        seen_counts["long"] += 1
                        _reservoir_add(b_long, rec, target, seen_counts["long"], rng)
                    else:
                        seen_counts["std"] += 1
                        _reservoir_add(b_std, rec, target, seen_counts["std"], rng)
                elif src_key == "smoltalk_apigen":
                    # Prioritize parallel multi-tool calls (`>= 2` blocks) in b_long for balanced single/parallel mix
                    if msgs[-1]["content"].count("<tool_call>") >= 2:
                        seen_counts["long"] += 1
                        _reservoir_add(b_long, rec, target, seen_counts["long"], rng)
                    else:
                        seen_counts["std"] += 1
                        _reservoir_add(b_std, rec, target, seen_counts["std"], rng)
                elif total_chars >= 10000:
                    seen_counts["long"] += 1
                    _reservoir_add(b_long, rec, target, seen_counts["long"], rng)
                else:
                    seen_counts["std"] += 1
                    _reservoir_add(b_std, rec, target, seen_counts["std"], rng)

                # Fast early exit once we have rich priority coverage + plenty of reserve
                if offline_sources is None:
                    if src_key in cot_sources and src_key != "s1k":
                        if len(b_std) >= int(target * 0.65) and len(b_long) >= int(target * 0.60):
                            break
                    elif src_key == "smoltalk":
                        if (
                            len(b_syschat) >= syschat_quota
                            and len(b_summarize) >= summarize_quota
                            and len(b_13plus) + len(b_6_12) >= int(target * 0.25)
                            and len(b_2_5) >= int(target * 0.30)
                            and len(b_std) >= int(target * 0.15)
                        ):
                            break
                    elif src_key == "toucan_mcp":
                        if (
                            (len(b_13plus) + len(b_6_12) + len(b_2_5)) >= int(target * 0.45)
                            and len(b_toucan_irrel) >= toucan_irrel_quota
                            and len(b_std) >= int(target * 0.40)
                        ):
                            break
                    elif src_key in ("nemotron_tool_calling", "nemotron_interactive_agent", "hermes_reasoning_tool", "smoltalk2_toolcalling"):
                        if (len(b_13plus) + len(b_6_12) + len(b_2_5)) >= int(target * 0.55) and (len(b_long) + len(b_std)) >= int(target * 0.65):
                            break
                    elif src_key in ("smoltalk2_multiturn_if", "smoltalk2_systemchats_think", "smoltalk2_longalign_think", "smoltalk2_magpie_ultra", "tulu3_sft"):
                        if (len(b_13plus) + len(b_6_12) + len(b_2_5) + len(b_long) + len(b_std)) >= int(target * 1.4):
                            break
                    elif src_key == "smoltalk_apigen":
                        if len(b_long) >= int(target * 0.55) and len(b_std) >= int(target * 0.65):
                            break
                    elif src_key == "toolace":
                        if (len(b_13plus) + len(b_6_12) + len(b_2_5)) >= int(target * 0.65) and len(b_std) >= int(target * 0.50):
                            break
                    elif src_key == "xlam_irrelevance":
                        if len(b_std) >= target and seen_counts["std"] >= target * 2:
                            break
                    elif src_key == "infinity_instruct_zh":
                        if (
                            (len(b_13plus) + len(b_6_12) + len(b_2_5)) >= int(target * 0.05)
                            and len(b_std) >= target
                            and seen_counts["std"] >= int(target * 1.5)
                        ):
                            break
                    elif src_key == "code_sft":
                        if len(b_long) >= int(target * 0.25) and (len(b_2_5) + len(b_std)) >= target:
                            break
                    elif src_key == "longalign":
                        if (len(b_13plus) + len(b_6_12) + len(b_2_5) + len(b_long)) >= target * 2:
                            break
        except Exception as exc:
            if offline_sources is not None:
                raise
            st["error"] = str(exc)[:200]

        # Assemble up to `target` respecting priority:
        # 1) Reserved smoltalk sub-pools (`systemchats-30k`, `smol-summarize`)
        # 2) Deep multi-turn (13+, 6-12), 3) 2-5 turn,
        # 4) For CoT: balanced concise (<=3K) & medium (3K-18K); for others: long + std
        picked: List[Dict[str, Any]] = []
        used_sys = 0
        used_sum = 0
        if src_key == "smoltalk":
            if syschat_quota > 0 and b_syschat:
                # Prioritize multi-turn systemchats-30k first
                b_syschat.sort(key=lambda r: _count_user_turns(r["messages"]), reverse=True)
                take_sys = b_syschat[: min(syschat_quota, target - len(picked))]
                picked.extend(take_sys)
                used_sys = len(take_sys)
            if summarize_quota > 0 and b_summarize and len(picked) < target:
                take_sum = b_summarize[: min(summarize_quota, target - len(picked))]
                picked.extend(take_sum)
                used_sum = len(take_sum)

        for pool in (b_13plus, b_6_12, b_2_5):
            if len(picked) >= target:
                break
            take = pool[: target - len(picked)]
            picked.extend(take)

        used_toucan_irrel = 0
        if src_key == "toucan_mcp" and toucan_irrel_quota > 0 and b_toucan_irrel and len(picked) < target:
            take_ir = b_toucan_irrel[: min(toucan_irrel_quota, target - len(picked))]
            picked.extend(take_ir)
            used_toucan_irrel = len(take_ir)

        if src_key in cot_sources:
            rem = target - len(picked)
            if rem > 0:
                concise_target = max(1, int(round(rem * 0.50)))
                take_std = b_std[: min(concise_target, len(b_std))]
                picked.extend(take_std)
                rem = target - len(picked)
                if rem > 0 and b_long:
                    take_long = b_long[: min(rem, len(b_long))]
                    picked.extend(take_long)
                rem = target - len(picked)
                if rem > 0 and len(b_std) > len(take_std):
                    picked.extend(b_std[len(take_std) : len(take_std) + rem])
        else:
            if len(picked) < target and b_long:
                long_cap = target if src_key == "longalign" else max(1, int(round(target * 0.45)))
                take_long = b_long[: min(long_cap, target - len(picked))]
                picked.extend(take_long)

            if len(picked) < target and b_std:
                picked.extend(b_std[: target - len(picked)])

            if len(picked) < target and b_long:
                # Top up with any remaining b_long if b_std wasn't enough
                already_long = min(len(b_long), target if src_key == "longalign" else max(1, int(round(target * 0.45))))
                picked.extend(b_long[already_long : already_long + (target - len(picked))])

            if src_key == "toucan_mcp" and len(picked) < target and len(b_toucan_irrel) > used_toucan_irrel:
                extra_ir = b_toucan_irrel[used_toucan_irrel : used_toucan_irrel + (target - len(picked))]
                picked.extend(extra_ir)
                used_toucan_irrel += len(extra_ir)

            if src_key == "smoltalk":
                if len(picked) < target and len(b_syschat) > used_sys:
                    extra_sys = b_syschat[used_sys : used_sys + (target - len(picked))]
                    picked.extend(extra_sys)
                    used_sys += len(extra_sys)
                if len(picked) < target and len(b_summarize) > used_sum:
                    extra_sum = b_summarize[used_sum : used_sum + (target - len(picked))]
                    picked.extend(extra_sum)
                    used_sum += len(extra_sum)
                st["sub_pools"] = {
                    "systemchats-30k": used_sys,
                    "smol-summarize": used_sum,
                    "systemchats_seen": seen_counts["syschat"],
                    "summarize_seen": seen_counts["summarize"],
                }

        st["kept"] = len(picked)
        per_source_stats[src_key] = st
        all_rows.extend(picked)

    rng.shuffle(all_rows)

    turn_buckets = {"1_turn": 0, "2_to_5_turns": 0, "6_to_12_turns": 0, "13_plus_turns": 0}
    char_lens: List[int] = []
    n_4k_plus_char = 0
    n_12k_plus_char = 0
    n_4k_plus_tok = 0
    think_count = 0

    for rec in all_rows:
        msgs = rec["messages"]
        ut = _count_user_turns(msgs)
        if ut >= 13:
            turn_buckets["13_plus_turns"] += 1
        elif ut >= 6:
            turn_buckets["6_to_12_turns"] += 1
        elif ut >= 2:
            turn_buckets["2_to_5_turns"] += 1
        else:
            turn_buckets["1_turn"] += 1

        ch = _total_chars(msgs)
        char_lens.append(ch)
        if ch >= 4000:
            n_4k_plus_char += 1
        if ch >= 12000:
            n_12k_plus_char += 1
        if _approx_tokens(msgs) >= 4096:
            n_4k_plus_tok += 1
        if any(m["role"] == "assistant" and "<think>" in m["content"] for m in msgs):
            think_count += 1

    multiturn_count = (
        turn_buckets["2_to_5_turns"] + turn_buckets["6_to_12_turns"] + turn_buckets["13_plus_turns"]
    )
    total_kept = len(all_rows)
    stats: Dict[str, Any] = {
        "total_kept": total_kept,
        "per_source": per_source_stats,
        "turn_buckets": turn_buckets,
        "multiturn_count": multiturn_count,
        "multiturn_ratio": round(multiturn_count / max(1, total_kept), 4),
        "think_count": think_count,
        "length_stats": {
            "min_chars": min(char_lens) if char_lens else 0,
            "max_chars": max(char_lens) if char_lens else 0,
            "avg_chars": round(sum(char_lens) / max(1, total_kept), 1),
            "4k_plus_char_est": n_4k_plus_char,
            "12k_plus_char_est": n_12k_plus_char,
            "4k_plus_tok_est": n_4k_plus_tok,
        },
    }

    if offline_sources is None:
        _ensure_no_readme_in_dir(cache_path)

    return all_rows, stats


def collect_open_dpo(
    cache_dir: Path,
    *,
    target_counts: Optional[Dict[str, int]] = None,
    seed: int = 42,
    offline_sources: Optional[Dict[str, Iterable[Dict[str, Any]]]] = None,
    tokenizer: Optional[Any] = None,
    max_tokens: int = 6144,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Collect and denoise open HF DPO preference pairs into `cache_dir` (or from
    `offline_sources`), with exact + SimHash(max_hamming=3) deduplication,
    `is_clean_posttrain_record(stage="dpo")` hygiene, and `<= max_tokens` length guard.
    """
    cache_path = Path(cache_dir)
    if offline_sources is None:
        cache_path.mkdir(parents=True, exist_ok=True)
        _ensure_no_readme_in_dir(cache_path)

    rng = random.Random(seed)
    exact_dedup = Deduplicator()
    sim_dedup = SimHashDeduplicator(max_hamming=3)

    if offline_sources is not None:
        active_targets: Dict[str, int] = {
            k: (target_counts[k] if target_counts and k in target_counts else DEFAULT_DPO_TARGETS.get(k, 5000))
            for k in offline_sources.keys()
        }
    elif target_counts is not None:
        active_targets = {k: int(v) for k, v in target_counts.items() if int(v) > 0}
    else:
        active_targets = dict(DEFAULT_DPO_TARGETS)

    tok_encode_fn = None
    if tokenizer is not None:
        from myllm.data.dpo_dataset import _encode_final_assistant_only

        tok_encode_fn = _encode_final_assistant_only

    all_rows: List[Dict[str, Any]] = []
    per_source_stats: Dict[str, Dict[str, Any]] = {}

    for src_key, target in active_targets.items():
        if target <= 0:
            continue
        st: Dict[str, Any] = {
            "seen": 0,
            "kept": 0,
            "dropped_invalid": 0,
            "dropped_dup": 0,
            "dropped_near_dup": 0,
        }
        is_code_src = src_key == "acecode_dpo"
        if src_key == "infinity_preference":
            extractor = _extract_pref_pair
            src_tag = "hf_infinity_preference"
        elif src_key == "ultrafeedback":
            extractor = _extract_pref_pair
            src_tag = "hf_ultrafeedback"
        elif src_key == "ultrafeedback_clean":
            extractor = _extract_pref_pair
            src_tag = "hf_ultrafeedback_clean"
        elif src_key == "dpo_en_zh":
            extractor = _extract_dpo_en_zh_pair
            src_tag = "hf_dpo_en_zh"
        elif src_key == "capybara_dpo":
            extractor = _extract_pref_pair
            src_tag = "hf_capybara_dpo"
        elif src_key == "intel_orca_dpo":
            extractor = _extract_intel_orca_dpo_pair
            src_tag = "hf_intel_orca_dpo"
        elif src_key == "acecode_dpo":
            extractor = _extract_acecode_dpo_pair
            src_tag = "hf_acecode_dpo"
        elif src_key == "truthy_dpo":
            extractor = _extract_truthy_dpo_pair
            src_tag = "hf_truthy_dpo"
        elif src_key == "math_step_dpo":
            extractor = _extract_math_step_dpo_pair
            src_tag = "hf_math_step_dpo"
        elif src_key == "smoltalk2_think_pref":
            extractor = _extract_pref_pair
            src_tag = "hf_smoltalk2_think_pref"
        elif src_key == "dolci_think_dpo":
            extractor = _extract_pref_pair
            src_tag = "hf_dolci_think_dpo"
        elif src_key == "helpsteer3_pref":
            extractor = _extract_helpsteer3_dpo_pair
            src_tag = "hf_helpsteer3_pref"
        elif src_key == "tulu3_pref":
            extractor = _extract_pref_pair
            src_tag = "hf_tulu3_pref"
        elif src_key == "skywork_reward_pref":
            extractor = _extract_pref_pair
            src_tag = "hf_skywork_reward_pref"
        else:
            continue

        candidates: List[Dict[str, Any]] = []
        valid_seen = 0
        # Reservoir sample up to `target` from up to `target * 4` valid rows for diversity
        max_valid_pool = target * 4 if offline_sources is None else target * 10

        try:
            for raw_row in _open_dpo_source_iter(src_key, cache_path, offline_sources):
                st["seen"] += 1
                parsed = extractor(raw_row)
                if not parsed:
                    st["dropped_invalid"] += 1
                    continue
                prompt_msgs, chosen, rejected = parsed
                if src_key in ("math_step_dpo", "smoltalk2_think_pref", "dolci_think_dpo"):
                    chosen = normalize_openthoughts_text(chosen)
                    rejected = normalize_openthoughts_text(rejected)
                    m_th = _PER_TURN_THINK_RE.search(chosen)
                    if m_th and len(m_th.group(1).strip()) > 24000:
                        st["dropped_invalid"] += 1
                        continue

                total_chars = _total_chars(prompt_msgs) + len(chosen) + len(rejected)
                max_pair_chars = max(14000, int(max_tokens) * 6)
                if total_chars > max_pair_chars:
                    st["dropped_invalid"] += 1
                    continue

                if tok_encode_fn is not None:
                    c_enc = tok_encode_fn(prompt_msgs, chosen, tokenizer, max_tokens + 1)
                    r_enc = tok_encode_fn(prompt_msgs, rejected, tokenizer, max_tokens + 1)
                    if c_enc is None or r_enc is None or len(c_enc[0]) > max_tokens or len(r_enc[0]) > max_tokens:
                        st["dropped_invalid"] += 1
                        continue
                else:
                    c_tok_est = _approx_tokens(list(prompt_msgs) + [{"role": "assistant", "content": chosen}])
                    r_tok_est = _approx_tokens(list(prompt_msgs) + [{"role": "assistant", "content": rejected}])
                    if max(c_tok_est, r_tok_est) > max_tokens:
                        st["dropped_invalid"] += 1
                        continue

                row_is_code = is_code_src or (
                    src_key == "helpsteer3_pref"
                    and str(raw_row.get("domain") or "").strip().lower() == "code"
                )
                has_code = row_is_code or ("```" in chosen) or any("```" in m["content"] for m in prompt_msgs)
                allow_tc_dpo = any("<|tool_list_start|>" in m["content"] for m in prompt_msgs)
                if not _is_clean_dpo_pair(
                    prompt_msgs, chosen, rejected, is_code=has_code, allow_tool_call=allow_tc_dpo
                ):
                    st["dropped_invalid"] += 1
                    continue

                rec: Dict[str, Any] = {
                    "prompt": prompt_msgs,
                    "chosen": chosen,
                    "rejected": rejected,
                    "source": src_tag,
                }
                if has_code:
                    rec["is_code"] = True
                ok_hyg, _ = is_clean_posttrain_record(stage="dpo", record=rec)
                if not ok_hyg:
                    st["dropped_invalid"] += 1
                    continue
                rec.pop("is_code", None)

                dedup_key = _dpo_dedup_key(prompt_msgs, chosen, rejected)
                if exact_dedup.add_if_new(dedup_key) is None:
                    st["dropped_dup"] += 1
                    continue

                sim_text = _dpo_simhash_text(prompt_msgs, chosen)
                if sim_dedup.is_near_duplicate_or_add(sim_text):
                    st["dropped_near_dup"] += 1
                    continue

                valid_seen += 1
                _reservoir_add(candidates, rec, target, valid_seen, rng)
                if offline_sources is None and valid_seen >= max_valid_pool:
                    break
        except Exception as exc:
            if offline_sources is not None:
                raise
            st["error"] = str(exc)[:200]

        st["kept"] = len(candidates)
        per_source_stats[src_key] = st
        all_rows.extend(candidates)

    rng.shuffle(all_rows)
    multiturn_prompt_count = sum(
        1 for r in all_rows if _count_user_turns(r["prompt"]) >= 2
    )
    stats: Dict[str, Any] = {
        "total_kept": len(all_rows),
        "per_source": per_source_stats,
        "multiturn_prompt_count": multiturn_prompt_count,
    }

    if offline_sources is None:
        _ensure_no_readme_in_dir(cache_path)

    return all_rows, stats


# ==================== GRPO / RLVR Verifiable Math & Code Collector ====================

_SIMPLE_FRAC_RE = re.compile(r"^\\d?frac\{([+-]?\d+)\}\{([+-]?\d+)\}$")
_ASY_RE = re.compile(r"\[asy\]", re.IGNORECASE)
_PROOF_RE = re.compile(r"(?:\bproof\b|证明)", re.IGNORECASE)
_INEQ_RE = re.compile(r"(?:[<>]|\\leq?|\\geq?|\\neq)")
_THOUSAND_NUM_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_UNSAFE_CODE_RE = re.compile(
    r"(?:\binput\s*\(|\bopen\s*\(|\bos\.|\bsys\.|\bsubprocess\b|\bsocket\b|"
    r"\burllib\b|\brequests\b|\bshutil\b|\bpathlib\b|\b__import__\s*\(|"
    r"\b(?:import|from)\s+(?:os|sys|subprocess|socket|urllib|requests|shutil|pathlib)\b)"
)
_PROMPT_WRAPPER_RE = re.compile(
    r"(?:"
    r"Solve the following math problem step by step\.[^\n]*\n+|"
    r"\n*Remember to put your answer on its own line after [\"']Answer:[\"']\.?|"
    r"Return your final response within \\boxed\{\}\.\s*|"
    r"^Question:\s*|"
    r"\n*Answer:\s*Let's think[^\n]*$|"
    r"\n\nWrite the Python function `[^`]+` inside a ```python code block\.$|"
    r"\n\nImplement `class Solution` with method `[^`]+` inside a ```python code block\.$|"
    r"^Complete the following Python function `[^`]+`:\s*"
    r")",
    re.IGNORECASE,
)


def _normalize_problem_for_dedup(text: str) -> str:
    s = str(text or "").strip()
    s = _PROMPT_WRAPPER_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip().lower()
    return s


def _is_valid_rlvr_math_answer(prob: str, raw_ans: str, norm: str) -> bool:
    if not prob or not raw_ans or not norm:
        return False
    if len(raw_ans) > 120 or len(norm) > 100:
        return False
    if _ASY_RE.search(prob) or _ASY_RE.search(raw_ans):
        return False
    if _PROOF_RE.search(prob) or _PROOF_RE.search(raw_ans):
        return False
    if "\\begin{" in raw_ans or "\\begin{" in norm:
        return False
    if _INEQ_RE.search(raw_ans) or _INEQ_RE.search(norm):
        return False
    if "\\cup" in raw_ans or "\\cap" in raw_ans or ";" in raw_ans:
        return False
    s_clean = raw_ans.strip().strip("$").rstrip(".").strip()
    if "," in s_clean and not _THOUSAND_NUM_RE.match(s_clean):
        return False
    return True


def _level_to_difficulty(raw_level: Any, default: str = "medium") -> str:
    s = str(raw_level or "").strip().lower()
    m = re.search(r"(\d+)", s)
    if m:
        lv = int(m.group(1))
        if lv <= 2:
            return "easy"
        if lv <= 4:
            return "medium"
        return "hard"
    return default


def _build_math_rlvr_record(
    prob: str,
    raw_ans: str,
    *,
    source: str,
    difficulty: str,
) -> Optional[Dict[str, Any]]:
    norm, aliases = _normalize_math_answer(raw_ans)
    if not _is_valid_rlvr_math_answer(prob, raw_ans, norm):
        return None
    if _contains_brand_or_bad_unicode(prob) or _contains_brand_or_bad_unicode(norm):
        return None
    rec: Dict[str, Any] = {
        "prompt": [{"role": "user", "content": prob}],
        "domain": "math",
        "difficulty": difficulty if difficulty in ("easy", "medium", "hard") else "medium",
        "source": source,
        "verifier": {"type": "math_exact", "answer": norm, "aliases": aliases},
    }
    # Mandatory GRPOTrainer math self-check
    _, task_r, _ = verify_rlvr_completion(f"\\boxed{{{raw_ans}}}", rec["verifier"])
    if task_r != 1.0:
        return None
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    return rec


def _extract_boxed_content(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    tag_len = len("\\boxed{")
    if idx == -1:
        idx = text.rfind("\\fbox{")
        tag_len = len("\\fbox{")
    if idx == -1:
        return None
    pos = idx + tag_len
    depth = 1
    out: List[str] = []
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        pos += 1
    if depth != 0:
        return None
    res = "".join(out).strip()
    return res or None


def _strip_latex_text_wrappers(s: str) -> str:
    """Strip balanced `\\text{...}` and `\\mathrm{...}` wrappers without splitting unrelated braces."""
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        matched_tag = None
        for tag in ("\\text{", "\\mathrm{"):
            if s.startswith(tag, i):
                matched_tag = tag
                break
        if matched_tag is None:
            out.append(s[i])
            i += 1
            continue
        pos = i + len(matched_tag)
        depth = 1
        inner: List[str] = []
        while pos < n and depth > 0:
            ch = s[pos]
            if ch == "{":
                depth += 1
                inner.append(ch)
            elif ch == "}":
                depth -= 1
                if depth > 0:
                    inner.append(ch)
            else:
                inner.append(ch)
            pos += 1
        if depth == 0:
            out.append("".join(inner).strip())
            i = pos
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _normalize_math_answer(raw: str) -> Tuple[str, List[str]]:
    s = str(raw or "").strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    s = _strip_latex_text_wrappers(s)
    s_clean = s.rstrip(".").strip()
    no_comma = s_clean.replace(",", "").strip()
    no_space = _WS_RE.sub("", no_comma)
    norm = no_space.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")

    aliases: List[str] = []
    for cand in (norm, s_clean, no_comma):
        if cand and cand not in aliases:
            aliases.append(cand)
    frac_m = _SIMPLE_FRAC_RE.match(norm)
    if frac_m:
        num, den = frac_m.group(1), frac_m.group(2)
        slash_form = f"{num}/{den}"
        if slash_form not in aliases:
            aliases.append(slash_form)
    # Integer/float equivalence (e.g. "72.0" <-> "72")
    try:
        fval = float(no_comma)
        if fval.is_integer():
            ival = str(int(fval))
            if ival not in aliases:
                aliases.append(ival)
    except ValueError:
        pass
    return norm, aliases


def _extract_gsm8k_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    q = clean_text(str(row.get("question", "") or ""))
    a_full = str(row.get("answer", "") or "")
    if not q or "####" not in a_full:
        return None
    raw_ans = a_full.rsplit("####", 1)[-1].strip()
    return _build_math_rlvr_record(q, raw_ans, source="hf_gsm8k", difficulty="easy")


def _extract_math_lighteval_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prob = clean_text(str(row.get("problem", "") or ""))
    sol = str(row.get("solution", "") or "")
    if not prob or not sol or _ASY_RE.search(prob):
        return None
    boxed = _extract_boxed_content(sol)
    if not boxed or len(boxed) > 120:
        return None
    diff = _level_to_difficulty(row.get("level"), default="medium")
    return _build_math_rlvr_record(prob, boxed, source="hf_math_lighteval", difficulty=diff)


def _extract_deepscaler_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prob = clean_text(str(row.get("problem", "") or ""))
    raw_ans = str(row.get("answer", "") or "").strip()
    if not raw_ans:
        sol = str(row.get("solution", "") or "")
        raw_ans = _extract_boxed_content(sol) or ""
    if not prob or not raw_ans:
        return None
    diff = "hard" if re.search(r"\b(?:aime|olympiad|putnam|imo|usamo)\b", prob, re.IGNORECASE) else "medium"
    return _build_math_rlvr_record(prob, raw_ans, source="hf_deepscaler", difficulty=diff)


def _extract_dapo_math_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    p_raw = row.get("prompt")
    prob = ""
    if isinstance(p_raw, list):
        for m in p_raw:
            if isinstance(m, dict) and str(m.get("role", "user")).lower() == "user":
                prob = str(m.get("content") or "")
                break
        if not prob and p_raw and isinstance(p_raw[0], dict):
            prob = str(p_raw[0].get("content") or "")
    elif isinstance(p_raw, str):
        prob = p_raw
    prob = _PROMPT_WRAPPER_RE.sub("", clean_text(prob)).strip()
    rm = row.get("reward_model") if isinstance(row.get("reward_model"), dict) else {}
    raw_ans = str(rm.get("ground_truth") or row.get("answer") or "").strip()
    if not prob or not raw_ans:
        return None
    return _build_math_rlvr_record(prob, raw_ans, source="hf_dapo_math", difficulty="hard")


def _extract_deepmath_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prob = clean_text(str(row.get("question", "") or ""))
    raw_ans = str(row.get("final_answer", "") or "").strip()
    if not prob or not raw_ans:
        return None
    try:
        dval = float(row.get("difficulty", 5.0))
    except (TypeError, ValueError):
        dval = 5.0
    if dval <= 3.5:
        diff = "easy"
    elif dval <= 6.0:
        diff = "medium"
    else:
        diff = "hard"
    return _build_math_rlvr_record(prob, raw_ans, source="hf_deepmath", difficulty=diff)


def _extract_simplerl_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prob = clean_text(str(row.get("question", "") or ""))
    if not prob and isinstance(row.get("prompt"), list) and row["prompt"]:
        prob = _PROMPT_WRAPPER_RE.sub("", clean_text(str(row["prompt"][0].get("content") or ""))).strip()
    rm = row.get("reward_model") if isinstance(row.get("reward_model"), dict) else {}
    raw_ans = str(row.get("gt_answer") or row.get("answer") or rm.get("ground_truth") or "").strip()
    if not prob or not raw_ans:
        return None
    extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
    raw_lv = row.get("level") if row.get("level") is not None else extra.get("level")
    diff = _level_to_difficulty(raw_lv, default="medium")
    return _build_math_rlvr_record(prob, raw_ans, source="hf_simplerl", difficulty=diff)


def _extract_mbpp_rlvr(row: Dict[str, Any], *, source: str = "hf_mbpp", difficulty: str = "easy") -> Optional[Tuple[Dict[str, Any], str]]:
    text = clean_text(str(row.get("text") or row.get("prompt") or ""))
    code = str(row.get("code", "") or "").replace("\r\n", "\n").strip()
    test_list = row.get("test_list") or []
    setup = str(row.get("test_setup_code", "") or "").replace("\r\n", "\n").strip()
    test_full = str(row.get("test") or "").replace("\r\n", "\n").strip()
    if not text or not code:
        return None
    if _contains_brand_or_bad_unicode(text) or _contains_brand_or_bad_unicode(code):
        return None

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    func_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not func_defs:
        return None

    if test_full and source == "hf_mbppplus":
        test_code = test_full
    elif isinstance(test_list, list) and test_list:
        joined_tests = "\n".join(str(t).strip() for t in test_list if str(t).strip())
        if not joined_tests:
            return None
        test_code = f"{setup}\n{joined_tests}".strip() if setup else joined_tests
    else:
        return None

    if _UNSAFE_CODE_RE.search(code) or _UNSAFE_CODE_RE.search(test_code):
        return None
    try:
        ast.parse(test_code)
    except SyntaxError:
        return None

    entry_node = func_defs[-1]
    for fn in func_defs:
        if re.search(rf"\b{re.escape(fn.name)}\s*\(", test_code):
            entry_node = fn
            break
    entry_point = entry_node.name
    args_src = ast.unparse(entry_node.args)
    prompt_txt = (
        f"{text}\n\n"
        f"Write the Python function `{entry_point}({args_src})` inside a ```python code block."
    )
    rec = {
        "prompt": [{"role": "user", "content": prompt_txt}],
        "domain": "code",
        "difficulty": difficulty,
        "source": source,
        "verifier": {
            "type": "python_unittest",
            "entry_point": entry_point,
            "test_code": test_code,
        },
    }
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    return rec, code


def _extract_humaneval_rlvr(row: Dict[str, Any], *, source: str = "hf_humaneval", difficulty: str = "medium") -> Optional[Tuple[Dict[str, Any], str]]:
    prompt_src = str(row.get("prompt", "") or "").replace("\r\n", "\n")
    canon = str(row.get("canonical_solution", "") or "").replace("\r\n", "\n")
    test_src = str(row.get("test", "") or "").replace("\r\n", "\n").strip()
    entry_point = str(row.get("entry_point", "") or "").strip()
    if not prompt_src.strip() or not canon.strip() or not test_src or not entry_point:
        return None
    if _contains_brand_or_bad_unicode(prompt_src) or _contains_brand_or_bad_unicode(canon):
        return None

    ref_solution = f"{prompt_src}{canon}"
    test_code = f"{test_src}\ncheck({entry_point})"
    if _UNSAFE_CODE_RE.search(ref_solution) or _UNSAFE_CODE_RE.search(test_code):
        return None
    try:
        ast.parse(ref_solution)
        ast.parse(test_code)
    except SyntaxError:
        return None

    prompt_txt = (
        f"Complete the following Python function `{entry_point}`:\n"
        f"```python\n{prompt_src.strip()}\n```"
    )
    rec = {
        "prompt": [{"role": "user", "content": prompt_txt}],
        "domain": "code",
        "difficulty": difficulty,
        "source": source,
        "verifier": {
            "type": "python_unittest",
            "entry_point": entry_point,
            "test_code": test_code,
        },
    }
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    return rec, ref_solution


def _strip_code_fences(raw_code: str) -> str:
    s = str(raw_code or "").replace("\r\n", "\n").strip()
    extracted = _extract_python_code(s)
    if extracted:
        return extracted
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return s


def _extract_acecode_rlvr(row: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], str]]:
    q = clean_text(str(row.get("question") or ""))
    tcases = row.get("test_cases") or []
    infs = row.get("inferences") or []
    if not q or not isinstance(tcases, list) or not tcases or not isinstance(infs, list) or not infs:
        return None

    rates: List[float] = []
    passing_code: Optional[str] = None
    for inf in infs:
        if not isinstance(inf, dict):
            continue
        try:
            pr = float(inf.get("pass_rate", -1.0))
        except (TypeError, ValueError):
            continue
        if pr >= 0.0:
            rates.append(pr)
        if passing_code is None and pr >= 0.9999 and inf.get("completion"):
            passing_code = _strip_code_fences(str(inf["completion"]))

    if not passing_code or not rates:
        return None
    mean_pr = sum(rates) / float(len(rates))
    if mean_pr >= 0.65:
        diff = "easy"
    elif mean_pr >= 0.25:
        diff = "medium"
    else:
        diff = "hard"

    joined_tests = "\n".join(str(t).strip() for t in tcases if str(t).strip())
    if not joined_tests or _UNSAFE_CODE_RE.search(passing_code) or _UNSAFE_CODE_RE.search(joined_tests):
        return None
    if _contains_brand_or_bad_unicode(q) or _contains_brand_or_bad_unicode(passing_code):
        return None

    try:
        tree = ast.parse(passing_code)
        ast.parse(joined_tests)
    except SyntaxError:
        return None

    func_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not func_defs:
        return None
    entry_node = func_defs[-1]
    for fn in func_defs:
        if re.search(rf"\b{re.escape(fn.name)}\s*\(", joined_tests):
            entry_node = fn
            break
    entry_point = entry_node.name
    args_src = ast.unparse(entry_node.args)
    prompt_txt = (
        f"{q}\n\n"
        f"Write the Python function `{entry_point}({args_src})` inside a ```python code block."
    )
    rec = {
        "prompt": [{"role": "user", "content": prompt_txt}],
        "domain": "code",
        "difficulty": diff,
        "source": "hf_acecode",
        "verifier": {
            "type": "python_unittest",
            "entry_point": entry_point,
            "test_code": joined_tests,
        },
    }
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    return rec, passing_code


def _extract_opencoder_rlvr(row: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], str]]:
    q = clean_text(str(row.get("instruction") or ""))
    code = _strip_code_fences(str(row.get("code") or ""))
    entry_point = str(row.get("entry_point") or "").strip()
    tcases = row.get("testcase") or []
    if not q or not code or not entry_point or not isinstance(tcases, list) or not tcases:
        return None
    joined_tests = "\n".join(str(t).strip() for t in tcases if str(t).strip())
    if not joined_tests or _UNSAFE_CODE_RE.search(code) or _UNSAFE_CODE_RE.search(joined_tests):
        return None
    if _contains_brand_or_bad_unicode(q) or _contains_brand_or_bad_unicode(code):
        return None
    try:
        tree = ast.parse(code)
        ast.parse(joined_tests)
    except SyntaxError:
        return None

    func_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    entry_node = next((fn for fn in func_defs if fn.name == entry_point), None)
    if entry_node is None:
        return None
    n_lines = len([ln for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")])
    diff = "easy" if n_lines <= 12 else "medium"
    args_src = ast.unparse(entry_node.args)
    prompt_txt = (
        f"{q}\n\n"
        f"Write the Python function `{entry_point}({args_src})` inside a ```python code block."
    )
    rec = {
        "prompt": [{"role": "user", "content": prompt_txt}],
        "domain": "code",
        "difficulty": diff,
        "source": "hf_opencoder",
        "verifier": {
            "type": "python_unittest",
            "entry_point": entry_point,
            "test_code": joined_tests,
        },
    }
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    return rec, code


def _extract_leetcode_rlvr(row: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], str]]:
    desc = clean_text(str(row.get("problem_description") or ""))
    starter = str(row.get("starter_code") or "").replace("\r\n", "\n").strip()
    setup_code = str(row.get("prompt") or "").replace("\r\n", "\n").strip()
    completion = str(row.get("completion") or "").replace("\r\n", "\n").strip()
    test_src = str(row.get("test") or "").replace("\r\n", "\n").strip()
    entry_point = str(row.get("entry_point") or "").strip()
    if not desc or not completion or not test_src or not entry_point:
        return None
    if _UNSAFE_CODE_RE.search(completion) or _UNSAFE_CODE_RE.search(test_src):
        return None
    if _contains_brand_or_bad_unicode(desc) or _contains_brand_or_bad_unicode(completion):
        return None

    test_code = f"{test_src}\ncheck({entry_point})"
    try:
        ast.parse(completion)
        ast.parse(test_code)
        if setup_code:
            ast.parse(setup_code)
    except SyntaxError:
        return None

    raw_diff = str(row.get("difficulty") or "").strip().lower()
    diff = raw_diff if raw_diff in ("easy", "medium", "hard") else "medium"

    starter_blk = f"\n```python\n{starter}\n```" if starter else ""
    prompt_txt = (
        f"{desc}\n\n"
        f"Implement the Python solution (entry point `{entry_point}`) inside a ```python code block:{starter_blk}"
    )
    verifier: Dict[str, Any] = {
        "type": "python_unittest",
        "entry_point": entry_point,
        "test_code": test_code,
    }
    if setup_code:
        verifier["setup_code"] = setup_code
    rec = {
        "prompt": [{"role": "user", "content": prompt_txt}],
        "domain": "code",
        "difficulty": diff,
        "source": "hf_leetcode",
        "verifier": verifier,
    }
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    return rec, completion


_BATCH_VERIFY_RUNNER = r"""
import bisect, builtins, collections, contextlib, datetime, decimal, fractions, functools, heapq, io, itertools, json, math, re, string, sys
from typing import Any, Callable, DefaultDict, Deque, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union
builtins.input = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("input disabled"))
items = json.loads(sys.stdin.read())
results = []
for item in items:
    if len(item) == 3:
        code, test_code, setup_code = item
    else:
        code, test_code = item[0], item[1]
        setup_code = ""
    ns = {
        "__name__": "__main__",
        "Any": Any,
        "Callable": Callable,
        "DefaultDict": DefaultDict,
        "Deque": Deque,
        "Dict": Dict,
        "Iterable": Iterable,
        "Iterator": Iterator,
        "List": List,
        "Optional": Optional,
        "Sequence": Sequence,
        "Set": Set,
        "Tuple": Tuple,
        "Union": Union,
        "math": math,
        "collections": collections,
        "heapq": heapq,
        "bisect": bisect,
        "itertools": itertools,
        "functools": functools,
        "re": re,
        "string": string,
        "json": json,
        "datetime": datetime,
        "decimal": decimal,
        "fractions": fractions,
    }
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            if setup_code:
                exec(compile(setup_code, "<setup>", "exec"), ns)
            exec(compile(code, "<ref>", "exec"), ns)
            exec(compile(test_code, "<test>", "exec"), ns)
        results.append(True)
    except Exception:
        results.append(False)
sys.stdout.write(json.dumps(results))
"""


def _verify_python_tasks_cpu(
    pairs: Sequence[Tuple[Any, ...]],
    *,
    timeout_per_batch: float = 15.0,
    timeout_single: float = 3.0,
) -> List[bool]:
    """Verify `(ref_solution, test_code[, setup_code])` tuples on CPU in isolated Python subprocesses."""
    if not pairs:
        return []
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"

    def _run_sub(sub_pairs: Sequence[Tuple[Any, ...]], timeout: float) -> Optional[List[bool]]:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _BATCH_VERIFY_RUNNER],
                input=json.dumps([list(p) for p in sub_pairs]),
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
                timeout=timeout,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout.strip())
                if isinstance(parsed, list) and len(parsed) == len(sub_pairs):
                    return [bool(x) for x in parsed]
        except Exception:
            return None
        return None

    out: List[bool] = []
    batch_size = 40
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        res = _run_sub(chunk, timeout=timeout_per_batch)
        if res is not None:
            out.extend(res)
        else:
            # Isolate individual failing/hanging tasks if a batch timed out or crashed
            for item in chunk:
                single = _run_sub([item], timeout=timeout_single)
                out.append(bool(single and single[0]))
    return out


_IFEVAL_LIVE_FUNC_NAMES = frozenset({
    "validate_lowercase",
    "validate_uppercase",
    "validate_forbidden_words",
    "validate_word_constraint",
    "verify_paragraph_count",
    "validate_paragraphs",
    "validate_end",
    "validate_json_format",
    "validate_no_commas",
    "verify_keyword_frequency",
    "validate_quotation",
    "validate_highlighted_sections",
    "validate_repeat_prompt",
    "verify_letter_frequency",
    "validate_frequency_capital_words",
    "verify_sentence_constraint",
    "validate_sections",
    "validate_choice",
    "validate_title",
    "validate_placeholders",
    "verify_bullet_points",
    "validate_two_responses",
    "verify_postscript",
    "verify_keywords",
})

_WEBINSTRUCT_ANSWER_TYPES = frozenset({
    "Float",
    "Integer",
    "Fraction",
    "Expression",
    "Multiple Choice",
    "Boolean",
    "Percentage",
})


def _extract_prompt_str(raw_prompt: Any) -> str:
    if isinstance(raw_prompt, list):
        for m in raw_prompt:
            if isinstance(m, dict) and str(m.get("role", "user")).lower() == "user":
                return str(m.get("content") or "")
        if raw_prompt and isinstance(raw_prompt[0], dict):
            return str(raw_prompt[0].get("content") or "")
        return ""
    if isinstance(raw_prompt, str):
        return raw_prompt
    return ""


def _skywork_model_diff_to_label(row: Dict[str, Any], default: str = "medium") -> str:
    extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
    md = extra.get("model_difficulty") if isinstance(extra.get("model_difficulty"), dict) else {}
    val = md.get("DeepSeek-R1-Distill-Qwen-1.5B")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        v = float(val)
        if v <= 1.0:
            return "easy"
        if v <= 10.0:
            return "medium"
        return "hard"
    ds = str(row.get("data_source") or "").strip().lower()
    if "hard" in ds and "medium" not in ds:
        return "hard"
    if "easy" in ds:
        return "easy"
    if "medium" in ds:
        return "medium"
    return default


def _extract_bigmath_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prob = _PROMPT_WRAPPER_RE.sub("", clean_text(str(row.get("prompt") or ""))).strip()
    if not prob:
        return None
    sr_raw = row.get("llama8b_solve_rate")
    if sr_raw is None or isinstance(sr_raw, bool):
        return None
    try:
        sr = float(sr_raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(sr) or sr < 0.15 or sr > 0.85:
        return None
    sol_raw = str(row.get("solution") or "").strip()
    if not sol_raw:
        return None
    if "\\boxed{" in sol_raw or "\\fbox{" in sol_raw:
        raw_ans = _extract_boxed_content(sol_raw) or ""
    else:
        raw_ans = sol_raw
    if not raw_ans:
        return None
    if sr >= 0.65:
        diff = "easy"
    elif sr >= 0.30:
        diff = "medium"
    else:
        diff = "hard"
    return _build_math_rlvr_record(prob, raw_ans, source="hf_bigmath", difficulty=diff)


def _extract_skywork_or1_math_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prob = _PROMPT_WRAPPER_RE.sub("", clean_text(_extract_prompt_str(row.get("prompt")))).strip()
    if not prob:
        return None
    rm = row.get("reward_model") if isinstance(row.get("reward_model"), dict) else {}
    gt_raw = rm.get("ground_truth")
    if isinstance(gt_raw, str):
        s = gt_raw.strip()
        if not s:
            return None
        try:
            gt_parsed = json.loads(s)
        except Exception:
            gt_parsed = [s]
    elif isinstance(gt_raw, list):
        gt_parsed = gt_raw
    else:
        gt_parsed = [str(gt_raw)] if gt_raw is not None else []
    if not isinstance(gt_parsed, list):
        gt_parsed = [gt_parsed]
    gt_items = [str(x).strip() for x in gt_parsed if x is not None and str(x).strip()]
    if not gt_items:
        return None
    diff = _skywork_model_diff_to_label(row, default="medium")
    rec = _build_math_rlvr_record(prob, gt_items[0], source="hf_skywork_or1_math", difficulty=diff)
    if not rec:
        return None
    aliases = list(rec["verifier"].get("aliases") or [])
    for extra_ans in gt_items[1:]:
        norm_ex, ex_aliases = _normalize_math_answer(extra_ans)
        if not _is_valid_rlvr_math_answer(prob, extra_ans, norm_ex):
            continue
        if _contains_brand_or_bad_unicode(norm_ex):
            continue
        for cand in [norm_ex, *ex_aliases]:
            if cand and cand not in aliases:
                aliases.append(cand)
    rec["verifier"]["aliases"] = aliases
    return rec


def _extract_skywork_or1_code_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prob = clean_text(_extract_prompt_str(row.get("prompt")))
    if not prob or _contains_brand_or_bad_unicode(prob):
        return None
    rm = row.get("reward_model") if isinstance(row.get("reward_model"), dict) else {}
    gt_raw = rm.get("ground_truth")
    if isinstance(gt_raw, str):
        try:
            gt = json.loads(gt_raw)
        except Exception:
            return None
    elif isinstance(gt_raw, dict):
        gt = gt_raw
    else:
        return None
    if not isinstance(gt, dict):
        return None
    # Strictly exclude non-empty fn_name rows (LeetCode/TACO function-name runner schema)
    if str(gt.get("fn_name") or "").strip():
        return None

    diff = _skywork_model_diff_to_label(row, default="medium")
    verifier: Optional[Dict[str, Any]] = None

    if "inputs" in gt and "outputs" in gt:
        inputs = gt.get("inputs")
        outputs = gt.get("outputs")
        if not isinstance(inputs, list) or not isinstance(outputs, list) or not inputs or len(inputs) != len(outputs):
            return None
        stdio_cases: List[Dict[str, str]] = []
        total_stdio_chars = 0
        for inp, out in zip(inputs[:20], outputs[:20]):
            if not isinstance(inp, str) or not isinstance(out, str):
                return None
            if not out.strip():
                return None
            total_stdio_chars += len(inp) + len(out)
            if total_stdio_chars > 32000:
                break
            stdio_cases.append({"input": inp, "output": out})
        if not stdio_cases:
            return None
        verifier = {
            "type": "python_unittest",
            "test_code": "",
            "stdio_cases": stdio_cases,
            "timeout_sec": 3.0,
        }
    elif "entry_point" in gt and "test_code" in gt:
        ep = str(gt.get("entry_point") or "").strip()
        tc = str(gt.get("test_code") or "").replace("\r\n", "\n").strip()
        imp = str(gt.get("import_prefix") or "").replace("\r\n", "\n").strip()
        if not ep or not tc:
            return None
        if _UNSAFE_CODE_RE.search(tc) or (imp and _UNSAFE_CODE_RE.search(imp)):
            return None
        if "def check(" in tc and f"check({ep})" not in tc:
            tc = f"{tc}\ncheck({ep})"
        if imp:
            tc = f"{imp}\n{tc}"
        try:
            ast.parse(tc)
        except SyntaxError:
            return None
        verifier = {
            "type": "python_unittest",
            "entry_point": ep,
            "test_code": tc,
        }
    else:
        return None

    rec: Dict[str, Any] = {
        "prompt": [{"role": "user", "content": prob}],
        "domain": "code",
        "difficulty": diff,
        "source": "hf_skywork_or1_code",
        "verifier": verifier,
    }
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    return rec


def _extract_webinstruct_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    atype = str(row.get("answer_type") or "").strip()
    if atype not in _WEBINSTRUCT_ANSWER_TYPES:
        return None
    prob = clean_text(str(row.get("question") or ""))
    raw_ans = str(row.get("answer") or "").strip()
    if not prob or not raw_ans:
        return None
    raw_diff = str(row.get("difficulty") or "").strip().lower()
    if "easy" in raw_diff:
        diff = "easy"
    elif "hard" in raw_diff:
        diff = "hard"
    elif "medium" in raw_diff:
        diff = "medium"
    else:
        diff = _level_to_difficulty(raw_diff, default="medium")
    rec = _build_math_rlvr_record(prob, raw_ans, source="hf_webinstruct", difficulty=diff)
    if not rec:
        return None
    rec["domain"] = "stem"
    return rec


def _extract_if_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    ds = str(row.get("dataset") or "").strip().lower()
    if ds and ds != "ifeval":
        return None
    msgs = _normalize_conv_list(row.get("messages"), drop_system=False)
    if not msgs or any(m["role"] not in ("system", "user") for m in msgs) or msgs[-1]["role"] != "user":
        return None
    if any(_contains_brand_or_bad_unicode(m["content"]) for m in msgs):
        return None

    gt_raw = row.get("ground_truth")
    if isinstance(gt_raw, str):
        try:
            gt = json.loads(gt_raw)
        except Exception:
            return None
    elif isinstance(gt_raw, dict):
        gt = gt_raw
    else:
        return None
    if not isinstance(gt, dict):
        return None

    func_name = str(gt.get("func_name") or "").strip()
    if func_name not in _IFEVAL_LIVE_FUNC_NAMES:
        return None

    flat_gt: Dict[str, Any] = {"func_name": func_name}
    for k, v in gt.items():
        if k in ("func_name", "type") or v is None:
            continue
        flat_gt[k] = v

    rec: Dict[str, Any] = {
        "prompt": msgs,
        "domain": "ifeval",
        "difficulty": "medium",
        "source": "hf_if_rlvr",
        "verifier": {"type": "ifeval_constraints", **flat_gt},
    }
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    return rec


def _cap_tools_for_rlvr(
    tools: Sequence[Dict[str, Any]],
    required_names: set[str],
    *,
    max_schema_chars: int = 4500,
) -> Optional[List[Dict[str, Any]]]:
    if not tools:
        return None
    by_name = {t["name"]: t for t in tools if isinstance(t, dict) and t.get("name")}
    if any(req not in by_name for req in required_names):
        return None
    selected: List[Dict[str, Any]] = []
    seen_names: set[str] = set()
    for t in tools:
        if t["name"] in required_names and t["name"] not in seen_names:
            selected.append(t)
            seen_names.add(t["name"])
    if selected:
        s0 = json.dumps(selected, ensure_ascii=False, separators=(",", ":"))
        if len(s0) > max_schema_chars:
            return None
    for t in tools:
        if t["name"] in seen_names:
            continue
        cand = selected + [t]
        sc = json.dumps(cand, ensure_ascii=False, separators=(",", ":"))
        if len(sc) <= max_schema_chars:
            selected = cand
            seen_names.add(t["name"])
    if not selected:
        return None
    return selected


@functools.lru_cache(maxsize=2)
def _get_posttrain_tokenizer() -> Optional[Any]:
    tok_dir = Path(__file__).resolve().parents[3] / "data" / "tokenizer"
    if not (tok_dir / "tokenizer.json").is_file():
        return None
    try:
        from myllm.data.tokenizer import BilingualTokenizer

        return BilingualTokenizer.load(tok_dir)
    except Exception:
        return None


def _estimate_conservative_prompt_tokens(messages: Sequence[Dict[str, str]]) -> int:
    total = 0.0
    for m in messages:
        txt = str(m.get("content") or "")
        cjk = len(_CJK_CHAR_RE.findall(txt))
        non_cjk = max(0, len(txt) - cjk)
        total += cjk * 1.15 + non_cjk * 0.55 + 12.0
    return int(math.ceil(total))


def _prompt_fits_token_budget(
    messages: Sequence[Dict[str, str]],
    *,
    max_prompt_tokens: int = 2048,
) -> bool:
    if _total_chars(messages) > 6500:
        return False
    tok = _get_posttrain_tokenizer()
    if tok is not None:
        ids = tok.encode(format_grpo_prompt(messages), add_bos=False)
        return len(ids) <= max_prompt_tokens
    return _estimate_conservative_prompt_tokens(messages) <= max_prompt_tokens


def _is_nonempty_tool_arg_val(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, str):
        return bool(val.strip())
    if isinstance(val, (list, dict, tuple, set)):
        return len(val) > 0
    return True


def _extract_open_tool_rlvr(
    row: Dict[str, Any],
    *,
    max_schema_chars: int = 4500,
    max_prompt_tokens: int = 2048,
) -> Optional[Dict[str, Any]]:
    """
    Build universal-schema tool-calling or irrelevance `no_tool_call` RLVR tasks from
    `toucan_mcp`, `nemotron_tool_calling`, or `xlam_irrelevance`, capping tool schemas
    and dynamically shrinking distractor tools so prompts stay strictly within
    `max_prompt_tokens` (`grpo_max_prompt_len=2048`).
    """
    # Case 1: xlam_irrelevance row
    if "query" in row and "answers" in row:
        ans_raw = str(row.get("answers", "[]") or "[]").strip()
        if ans_raw not in ("", "[]"):
            return None
        query = clean_text(str(row.get("query") or ""), strip_web_markup=False)
        if not query or _contains_brand_or_bad_unicode(query):
            return None
        tools = _normalize_tool_schema_list(row.get("tools"))
        capped = _cap_tools_for_rlvr(tools or [], set(), max_schema_chars=max_schema_chars)
        if not capped:
            return None

        prompt_msgs: Optional[List[Dict[str, str]]] = None
        while capped:
            sys_prompt = _build_generic_tool_system_prompt(capped)
            if not sys_prompt:
                return None
            cand_msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": query}]
            if _prompt_fits_token_budget(cand_msgs, max_prompt_tokens=max_prompt_tokens):
                prompt_msgs = cand_msgs
                break
            if len(capped) <= 1:
                return None
            capped = capped[: max(1, len(capped) // 2)] if len(capped) > 2 else capped[:-1]
        if not prompt_msgs:
            return None

        rec: Dict[str, Any] = {
            "prompt": prompt_msgs,
            "domain": "tool",
            "difficulty": "medium",
            "source": "hf_open_tool_rlvr",
            "verifier": {
                "type": "no_tool_call",
                "universal_schema": True,
                "required_values": [],
                "forbidden_substrings": ["<tool_call>", "</tool_call>"],
            },
        }
        ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
        if not ok_hyg:
            return None
        _, task_r, _ = verify_rlvr_completion(
            "<think>\nNone of the declared tools apply to this request.\n</think>\nNo tool call is needed to answer this question.",
            rec["verifier"],
        )
        return rec if task_r == 1.0 else None

    # Case 2: Toucan-1.5M / Nemotron-tool-calling / OpenAI tool trajectory
    norm_msgs = _normalize_openai_or_mcp_tool_messages(row, max_think_chars=24000, require_tools=True)
    if not norm_msgs or len(norm_msgs) < 3 or norm_msgs[0]["role"] != "system":
        return None
    if any(_contains_brand_or_bad_unicode(m["content"]) for m in norm_msgs):
        return None

    m_tl = re.search(r"<\|tool_list_start\|>\s*(.*?)\s*<\|tool_list_end\|>", norm_msgs[0]["content"], re.DOTALL)
    if not m_tl:
        return None
    tools = _normalize_tool_schema_list(m_tl.group(1))
    if not tools:
        return None

    subset_name = str(row.get("subset_name") or "").strip().lower()
    target_idx = -1
    target_calls: List[Dict[str, Any]] = []
    for idx, m in enumerate(norm_msgs):
        if m["role"] != "assistant":
            continue
        calls = parse_tool_calls(m["content"])
        if calls:
            target_idx = idx
            target_calls = calls
            break

    if target_idx < 0 and subset_name == "irrelevant":
        for idx, m in enumerate(norm_msgs):
            if m["role"] == "assistant":
                target_idx = idx
                break

    if target_idx <= 0:
        return None

    base_prompt_msgs = [dict(m) for m in norm_msgs[:target_idx]]
    if base_prompt_msgs[-1]["role"] != "user":
        return None

    required_names = {c["name"] for c in target_calls}
    capped = _cap_tools_for_rlvr(tools, required_names, max_schema_chars=max_schema_chars)
    if not capped:
        return None

    min_keep = max(1, len(required_names))
    prompt_msgs = None
    while capped:
        capped_json = json.dumps(capped, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        cand_msgs = [dict(m) for m in base_prompt_msgs]
        cand_msgs[0]["content"] = (
            cand_msgs[0]["content"][: m_tl.start()]
            + f"<|tool_list_start|>\n{capped_json}\n<|tool_list_end|>"
            + cand_msgs[0]["content"][m_tl.end() :]
        )
        if _prompt_fits_token_budget(cand_msgs, max_prompt_tokens=max_prompt_tokens):
            prompt_msgs = cand_msgs
            break
        if len(capped) <= min_keep:
            return None
        next_len = max(min_keep, len(capped) // 2) if len(capped) > min_keep + 1 else len(capped) - 1
        req_part = [t for t in capped if t["name"] in required_names]
        extra_part = [t for t in capped if t["name"] not in required_names]
        keep_extra = max(0, next_len - len(req_part))
        capped = req_part + extra_part[:keep_extra]
    if not prompt_msgs:
        return None

    if target_calls:
        expected_tools = [c["name"] for c in target_calls]
        allowed_tools = [t["name"] for t in capped]
        per_call_nonempty_keys = [
            {
                str(k).strip()
                for k, v in (c.get("arguments") or {}).items()
                if str(k).strip() and _is_nonempty_tool_arg_val(v)
            }
            for c in target_calls
        ]
        if len(set(expected_tools)) == 1 and len(expected_tools) > 1:
            req_set = set.intersection(*per_call_nonempty_keys) if per_call_nonempty_keys else set()
        else:
            req_set = set().union(*per_call_nonempty_keys) if per_call_nonempty_keys else set()
        required_arg_keys = sorted(req_set)
        verifier: Dict[str, Any] = {
            "type": "tool_call",
            "universal_schema": True,
            "allowed_tools": allowed_tools,
            "expected_tool": expected_tools[0],
            "expected_tools": expected_tools,
            "required_arg_keys": required_arg_keys,
        }
        diff = "hard" if len(expected_tools) >= 2 else "medium"
        gt_comp = _format_tool_call_blocks(target_calls)
        if not gt_comp:
            return None
        gt_comp = f"<think>\nInvoke the required tool(s) with valid arguments.\n</think>\n{gt_comp}"
    else:
        verifier = {
            "type": "no_tool_call",
            "universal_schema": True,
            "required_values": [],
            "forbidden_substrings": ["<tool_call>", "</tool_call>"],
        }
        diff = "medium"
        gt_comp = "<think>\nNone of the declared tools apply.\n</think>\nNo tool call is needed for this request."

    rec = {
        "prompt": prompt_msgs,
        "domain": "tool",
        "difficulty": diff,
        "source": "hf_open_tool_rlvr",
        "verifier": verifier,
    }
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    _, task_r, _ = verify_rlvr_completion(gt_comp, rec["verifier"])
    return rec if task_r == 1.0 else None


def _rlvr_prompt_dedup_key(rec: Dict[str, Any]) -> str:
    prompt = rec.get("prompt") or []
    non_sys = [str(m.get("content") or "") for m in prompt if m.get("role") != "system"]
    text = "\n".join(non_sys) if non_sys else (str(prompt[0].get("content") or "") if prompt else "")
    return _normalize_problem_for_dedup(text)


def _open_rlvr_source_iter(
    source_key: str,
    cache_dir: Path,
    offline_sources: Optional[Dict[str, Iterable[Dict[str, Any]]]],
    *,
    max_scan: Optional[int] = None,
) -> Iterable[Dict[str, Any]]:
    if offline_sources is not None:
        it = offline_sources.get(source_key, ())
        for idx, row in enumerate(it):
            if max_scan is not None and idx >= max_scan:
                break
            yield row
        return

    count = 0

    def _yield_parquet_shards(repo_id: str, shards: Sequence[str]) -> Iterable[Dict[str, Any]]:
        nonlocal count
        for shard in shards:
            p = _download_hf_file(repo_id, shard, cache_dir)
            for row in _iter_parquet_file(p):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return

    if source_key == "math_gsm8k":
        shards = _list_hf_repo_files("openai/gsm8k", prefix="main/", suffixes=(".parquet",))
        yield from _yield_parquet_shards("openai/gsm8k", shards)
        return
    if source_key == "math_lighteval":
        shards = _list_hf_repo_files("DigitalLearningGmbH/MATH-lighteval", prefix="data/", suffixes=(".parquet",))
        yield from _yield_parquet_shards("DigitalLearningGmbH/MATH-lighteval", shards)
        return
    if source_key == "math_deepscaler":
        path = _download_hf_file("agentica-org/DeepScaleR-Preview-Dataset", "deepscaler.json", cache_dir)
        for row in _iter_json_or_jsonl_file(path):
            yield row
            count += 1
            if max_scan is not None and count >= max_scan:
                return
        return
    if source_key == "math_dapo":
        shards = _list_hf_repo_files("BytedTsinghua-SIA/DAPO-Math-17k", suffixes=(".parquet",))
        yield from _yield_parquet_shards("BytedTsinghua-SIA/DAPO-Math-17k", shards)
        return
    if source_key == "math_deepmath":
        shards = _list_hf_repo_files("zwhe99/DeepMath-103K", prefix="data/", suffixes=(".parquet",))
        yield from _yield_parquet_shards("zwhe99/DeepMath-103K", shards)
        return
    if source_key == "math_simplerl":
        shards = [
            p for p in _list_hf_repo_files("hkust-nlp/SimpleRL-Zoo-Data", prefix="simplelr_abel", suffixes=(".parquet",))
        ]
        yield from _yield_parquet_shards("hkust-nlp/SimpleRL-Zoo-Data", shards)
        return
    if source_key == "code_mbpp":
        shards = _list_hf_repo_files("google-research-datasets/mbpp", prefix="full/", suffixes=(".parquet",))
        yield from _yield_parquet_shards("google-research-datasets/mbpp", shards)
        return
    if source_key == "code_mbppplus":
        shards = _list_hf_repo_files("evalplus/mbppplus", suffixes=(".parquet",))
        yield from _yield_parquet_shards("evalplus/mbppplus", shards)
        return
    if source_key == "code_humaneval":
        shards = _list_hf_repo_files("openai/openai_humaneval", suffixes=(".parquet",))
        yield from _yield_parquet_shards("openai/openai_humaneval", shards)
        return
    if source_key == "code_humanevalplus":
        shards = _list_hf_repo_files("evalplus/humanevalplus", suffixes=(".parquet",))
        yield from _yield_parquet_shards("evalplus/humanevalplus", shards)
        return
    if source_key == "code_acecode":
        shards = _list_hf_repo_files("TIGER-Lab/AceCode-89K", prefix="data/", suffixes=(".parquet",))
        yield from _yield_parquet_shards("TIGER-Lab/AceCode-89K", shards)
        return
    if source_key == "code_opencoder":
        shards = _list_hf_repo_files("OpenCoder-LLM/opc-sft-stage2", prefix="educational_instruct/", suffixes=(".parquet",))
        yield from _yield_parquet_shards("OpenCoder-LLM/opc-sft-stage2", shards)
        return
    if source_key == "code_leetcode":
        shards = _list_hf_repo_files("newfacade/LeetCodeDataset", suffixes=(".jsonl",))
        for shard in shards:
            p = _download_hf_file("newfacade/LeetCodeDataset", shard, cache_dir)
            for row in _iter_jsonl_file(p):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
        return
    if source_key == "math_bigmath":
        levels = [
            "level_3/train-00000-of-00001.parquet",
            "level_2/train-00000-of-00001.parquet",
            "level_4/train-00000-of-00001.parquet",
            "level_5/train-00000-of-00001.parquet",
        ]
        per_level_cap = max(1500, (max_scan // len(levels)) + 1) if max_scan is not None else None
        for shard in levels:
            p = _download_hf_file("open-r1/Big-Math-RL-Verified-Processed", shard, cache_dir)
            lvl_cnt = 0
            for row in _iter_parquet_file(p):
                yield row
                count += 1
                lvl_cnt += 1
                if max_scan is not None and count >= max_scan:
                    return
                if per_level_cap is not None and lvl_cnt >= per_level_cap:
                    break
        return
    if source_key == "math_skywork_or1":
        shards = _list_hf_repo_files("Skywork/Skywork-OR1-RL-Data", prefix="data/math-", suffixes=(".parquet",))
        yield from _yield_parquet_shards("Skywork/Skywork-OR1-RL-Data", shards)
        return
    if source_key == "code_skywork_or1":
        shards = _list_hf_repo_files("Skywork/Skywork-OR1-RL-Data", prefix="data/code-", suffixes=(".parquet",))
        yield from _yield_parquet_shards("Skywork/Skywork-OR1-RL-Data", shards)
        return
    if source_key == "stem_webinstruct":
        shards = _list_hf_repo_files("TIGER-Lab/WebInstruct-verified", prefix="data/train-", suffixes=(".parquet",))
        yield from _yield_parquet_shards("TIGER-Lab/WebInstruct-verified", shards)
        return
    if source_key == "if_rlvr":
        shards = _list_hf_repo_files("allenai/RLVR-GSM-MATH-IF-Mixed-Constraints", prefix="data/train-", suffixes=(".parquet",))
        yield from _yield_parquet_shards("allenai/RLVR-GSM-MATH-IF-Mixed-Constraints", shards)
        return
    if source_key == "open_tool_rlvr":
        it_toucan = iter(_open_sft_source_iter("toucan_mcp", cache_dir, None, max_scan=max_scan))
        it_nemo = iter(_open_sft_source_iter("nemotron_tool_calling", cache_dir, None, max_scan=max_scan))
        it_xlam = iter(_open_sft_source_iter("xlam_irrelevance", cache_dir, None, max_scan=max_scan))
        iters = [it_toucan, it_nemo, it_xlam]
        done = [False, False, False]
        while not all(done):
            for idx, it in enumerate(iters):
                if done[idx]:
                    continue
                try:
                    yield next(it)
                    count += 1
                    if max_scan is not None and count >= max_scan:
                        return
                except StopIteration:
                    done[idx] = True
        return
    return ()


def _sample_rlvr_by_difficulty(
    items: Sequence[Any],
    target: int,
    rng: random.Random,
    *,
    get_difficulty: Any,
    hard_ratio_cap: Optional[float] = 0.15,
) -> List[Any]:
    """
    Sample up to `target` RLVR items prioritizing `medium` & `easy` (1.3B 30%-70% pass-rate
    sweet spot) while capping `hard` Olympiad outliers when non-hard items are available.
    """
    if len(items) <= target:
        return list(items)
    if hard_ratio_cap is None:
        shuffled = list(items)
        rng.shuffle(shuffled)
        return shuffled[:target]

    easy: List[Any] = []
    medium: List[Any] = []
    hard: List[Any] = []
    for item in items:
        d = str(get_difficulty(item) or "medium").strip().lower()
        if d == "easy":
            easy.append(item)
        elif d == "hard":
            hard.append(item)
        else:
            medium.append(item)

    rng.shuffle(easy)
    rng.shuffle(medium)
    rng.shuffle(hard)

    if not easy and not medium:
        return hard[:target]

    hard_cap = int(round(target * max(0.0, min(1.0, float(hard_ratio_cap)))))
    hard_take = hard[: min(len(hard), hard_cap)]
    non_hard_need = target - len(hard_take)

    med_want = int(round(non_hard_need * 0.65))
    take_med = medium[: min(len(medium), med_want)]
    rem = non_hard_need - len(take_med)
    take_easy = easy[: min(len(easy), rem)]
    rem -= len(take_easy)

    if rem > 0 and len(medium) > len(take_med):
        extra_med = medium[len(take_med) : len(take_med) + rem]
        take_med.extend(extra_med)
        rem -= len(extra_med)
    if rem > 0 and len(easy) > len(take_easy):
        extra_easy = easy[len(take_easy) : len(take_easy) + rem]
        take_easy.extend(extra_easy)
        rem -= len(extra_easy)
    if rem > 0 and len(hard) > len(hard_take):
        hard_take.extend(hard[len(hard_take) : len(hard_take) + rem])

    picked = take_med + take_easy + hard_take
    rng.shuffle(picked)
    return picked[:target]


def collect_grpo_rlvr(
    cache_dir: Path,
    *,
    target_counts: Optional[Dict[str, int]] = None,
    seed: int = 42,
    offline_sources: Optional[Dict[str, Iterable[Dict[str, Any]]]] = None,
    verify_code_solutions: bool = True,
    difficulty_cap_hard_ratio: Optional[float] = 0.15,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Collect and verify clean open HF GRPO / RLVR math & Python coding tasks into
    `cache_dir` (or from `offline_sources`), with normalized problem-body deduplication,
    `difficulty` (`easy`/`medium`/`hard`) tagging, mandatory math & CPU Python unit-test
    verification through `verify_rlvr_completion()`, and zero `README*` enforcement.
    """
    cache_path = Path(cache_dir)
    if offline_sources is None:
        cache_path.mkdir(parents=True, exist_ok=True)
        _ensure_no_readme_in_dir(cache_path)

    rng = random.Random(seed)
    exact_dedup = Deduplicator()

    if offline_sources is not None:
        active_targets: Dict[str, int] = {
            k: (target_counts[k] if target_counts and k in target_counts else DEFAULT_RLVR_TARGETS.get(k, 2000))
            for k in offline_sources.keys()
        }
    elif target_counts is not None:
        active_targets = {k: int(v) for k, v in target_counts.items() if int(v) > 0}
    else:
        active_targets = dict(DEFAULT_RLVR_TARGETS)

    all_rows: List[Dict[str, Any]] = []
    per_source_stats: Dict[str, Dict[str, Any]] = {}

    math_extractors = {
        "math_gsm8k": _extract_gsm8k_rlvr,
        "math_lighteval": _extract_math_lighteval_rlvr,
        "math_deepscaler": _extract_deepscaler_rlvr,
        "math_dapo": _extract_dapo_math_rlvr,
        "math_deepmath": _extract_deepmath_rlvr,
        "math_simplerl": _extract_simplerl_rlvr,
        "math_bigmath": _extract_bigmath_rlvr,
        "math_skywork_or1": _extract_skywork_or1_math_rlvr,
        "stem_webinstruct": _extract_webinstruct_rlvr,
    }
    direct_rlvr_extractors = {
        "code_skywork_or1": _extract_skywork_or1_code_rlvr,
        "if_rlvr": _extract_if_rlvr,
        "open_tool_rlvr": _extract_open_tool_rlvr,
    }
    code_extractors = {
        "code_mbpp": lambda r: _extract_mbpp_rlvr(r, source="hf_mbpp", difficulty="easy"),
        "code_mbppplus": lambda r: _extract_mbpp_rlvr(r, source="hf_mbppplus", difficulty="easy"),
        "code_humaneval": lambda r: _extract_humaneval_rlvr(r, source="hf_humaneval", difficulty="medium"),
        "code_humanevalplus": lambda r: _extract_humaneval_rlvr(r, source="hf_humanevalplus", difficulty="medium"),
        "code_acecode": _extract_acecode_rlvr,
        "code_opencoder": _extract_opencoder_rlvr,
        "code_leetcode": _extract_leetcode_rlvr,
    }

    from myllm.data.cleaners import compute_text_hash64

    for src_key, target in active_targets.items():
        if target <= 0:
            continue
        st: Dict[str, Any] = {"seen": 0, "kept": 0, "dropped_invalid": 0, "dropped_dup": 0, "dropped_verify_fail": 0}
        pool: List[Dict[str, Any]] = []
        code_pairs: List[Tuple[Dict[str, Any], str]] = []
        src_dedup = Deduplicator()

        max_scan: Optional[int] = None
        if offline_sources is None:
            if src_key in ("math_deepmath", "math_deepscaler", "math_bigmath", "math_skywork_or1", "stem_webinstruct"):
                max_scan = max(target * 6, 30000)
            elif src_key in ("open_tool_rlvr", "code_skywork_or1"):
                max_scan = max(target * 8, 30000)
            elif src_key == "if_rlvr":
                max_scan = None
            elif src_key == "math_simplerl":
                max_scan = max(target * 25, 100000)
            elif src_key == "math_dapo":
                max_scan = max(target * 50, 120000)
            elif src_key in ("code_acecode", "code_opencoder"):
                max_scan = max(target * 6, 30000)

        try:
            for raw_row in _open_rlvr_source_iter(src_key, cache_path, offline_sources, max_scan=max_scan):
                st["seen"] += 1
                if src_key in math_extractors or src_key in direct_rlvr_extractors:
                    fn = math_extractors.get(src_key) or direct_rlvr_extractors[src_key]
                    item = fn(raw_row)
                    if not item:
                        st["dropped_invalid"] += 1
                        continue
                    key = _rlvr_prompt_dedup_key(item)
                    if compute_text_hash64(key) in exact_dedup._seen or src_dedup.add_if_new(key) is None:
                        st["dropped_dup"] += 1
                        continue
                    pool.append(item)
                    if offline_sources is None and len(pool) >= max(target * 3, target + 500):
                        break
                elif src_key in code_extractors:
                    extracted = code_extractors[src_key](raw_row)
                    if not extracted:
                        st["dropped_invalid"] += 1
                        continue
                    rec, ref_code = extracted
                    key = _rlvr_prompt_dedup_key(rec)
                    if compute_text_hash64(key) in exact_dedup._seen or src_dedup.add_if_new(key) is None:
                        st["dropped_dup"] += 1
                        continue
                    code_pairs.append((rec, ref_code))
                    if offline_sources is None and len(code_pairs) >= max(target * 2, target + 500):
                        break
                else:
                    break
        except Exception as exc:
            if offline_sources is not None:
                raise
            st["error"] = str(exc)[:200]

        if code_pairs:
            if verify_code_solutions:
                ok_flags = _verify_python_tasks_cpu(
                    [
                        (ref_code, rec["verifier"]["test_code"], rec["verifier"].get("setup_code", ""))
                        for rec, ref_code in code_pairs
                    ]
                )
                survivors: List[Tuple[Dict[str, Any], str]] = []
                for (rec, ref_code), ok in zip(code_pairs, ok_flags):
                    if ok:
                        survivors.append((rec, ref_code))
                    else:
                        st["dropped_verify_fail"] += 1

                if len(survivors) > target:
                    check_cap = min(len(survivors), max(target + 256, int(target * 1.15)))
                    survivors = _sample_rlvr_by_difficulty(
                        survivors,
                        check_cap,
                        rng,
                        get_difficulty=lambda pair: pair[0].get("difficulty"),
                        hard_ratio_cap=difficulty_cap_hard_ratio,
                    )

                # Confirm surviving items pass verify_rlvr_completion end-to-end (stop once `target` pass)
                if survivors:
                    def _check_v(pair: Tuple[Dict[str, Any], str]) -> bool:
                        r, rc = pair
                        comp = f"```python\n{rc}\n```"
                        return verify_rlvr_completion(comp, r["verifier"])[1] == 1.0

                    # Check in bounded chunks so we don't needlessly verify excess candidates past target
                    check_cap = min(len(survivors), max(target + 256, int(target * 1.15)))
                    subset = survivors[:check_cap]
                    if len(subset) > 4:
                        with ThreadPoolExecutor(max_workers=min(8, len(subset))) as ex:
                            v_flags = list(ex.map(_check_v, subset))
                    else:
                        v_flags = [_check_v(p) for p in subset]
                    for (rec, _), vok in zip(subset, v_flags):
                        if vok:
                            pool.append(rec)
                        else:
                            st["dropped_verify_fail"] += 1
            else:
                pool.extend(rec for rec, _ in code_pairs)

        if len(pool) > target:
            pool = _sample_rlvr_by_difficulty(
                pool,
                target,
                rng,
                get_difficulty=lambda r: r.get("difficulty"),
                hard_ratio_cap=difficulty_cap_hard_ratio,
            )

        for rec in pool:
            exact_dedup.add_if_new(_rlvr_prompt_dedup_key(rec))

        st["kept"] = len(pool)
        per_source_stats[src_key] = st
        all_rows.extend(pool)

    rng.shuffle(all_rows)
    # Keep stats["domain_counts"] keys {"math", "code"} by default for backward compatibility,
    # adding new domains ("stem", "ifeval", "tool") when present.
    domain_counts: Dict[str, int] = {
        "math": sum(1 for r in all_rows if r.get("domain") == "math"),
        "code": sum(1 for r in all_rows if r.get("domain") == "code"),
    }
    for extra_dom in ("stem", "ifeval", "tool"):
        cnt = sum(1 for r in all_rows if r.get("domain") == extra_dom)
        if cnt > 0:
            domain_counts[extra_dom] = cnt
    difficulty_counts = {
        "easy": sum(1 for r in all_rows if r.get("difficulty") == "easy"),
        "medium": sum(1 for r in all_rows if r.get("difficulty") == "medium"),
        "hard": sum(1 for r in all_rows if r.get("difficulty") == "hard"),
    }
    stats: Dict[str, Any] = {
        "total_kept": len(all_rows),
        "domain_counts": domain_counts,
        "difficulty_counts": difficulty_counts,
        "per_source": per_source_stats,
    }

    if offline_sources is None:
        _ensure_no_readme_in_dir(cache_path)

    return all_rows, stats
