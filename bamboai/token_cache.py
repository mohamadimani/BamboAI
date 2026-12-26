"""Persistent cache for tokenized local corpus splits."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Callable

import torch

from .bpe_tokenizer import BPETokenizer


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = ROOT / "models" / "fa_transformer_bpe" / "token_cache"


def _tokenizer_fingerprint(tokenizer: BPETokenizer) -> str:
    payload = json.dumps(
        {
            "vocabulary": tokenizer.vocabulary,
            "merges": [list(pair) for pair in tokenizer.merges],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def load_or_encode_token_ids(
    source_path: str | Path,
    tokenizer: BPETokenizer,
    split_name: str,
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[torch.Tensor, bool]:
    """Load cached token IDs or encode and atomically cache a UTF-8 text split.

    Cache keys include the complete source content and tokenizer vocabulary/rules,
    so changed data or a changed tokenizer automatically gets a fresh cache file.
    The persisted tensor uses int32 to reduce disk usage; callers receive int64 IDs.
    """
    source = Path(source_path)
    raw_text = source.read_bytes()
    source_fingerprint = hashlib.sha256(raw_text).hexdigest()[:16]
    tokenizer_fingerprint = _tokenizer_fingerprint(tokenizer)
    safe_split = re.sub(r"[^A-Za-z0-9_-]+", "_", split_name).strip("_")
    if not safe_split:
        raise ValueError("split_name must contain at least one safe character.")

    cache_root = Path(cache_dir)
    cache_path = cache_root / (
        f"{safe_split}_{source_fingerprint}_{tokenizer_fingerprint}.pt"
    )

    if cache_path.is_file():
        try:
            cached = torch.load(
                cache_path, map_location="cpu", weights_only=True
            )
            if (
                isinstance(cached, torch.Tensor)
                and cached.ndim == 1
                and cached.dtype in (torch.int32, torch.int64)
                and (
                    cached.numel() == 0
                    or (
                        int(cached.min()) >= 0
                        and int(cached.max()) < tokenizer.vocab_size
                    )
                )
            ):
                return cached.to(dtype=torch.long), True
        except Exception:
            # A damaged or incompatible cache is safe to rebuild from source text.
            pass

    text = raw_text.decode("utf-8")
    token_ids = tokenizer.encode(text, progress_callback=progress_callback)
    encoded = torch.tensor(token_ids, dtype=torch.int32)

    cache_root.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_name(cache_path.name + ".tmp")
    torch.save(encoded, temporary_path)
    temporary_path.replace(cache_path)

    return encoded.to(dtype=torch.long), False
