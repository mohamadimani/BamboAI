"""Deterministic evaluation for the independent BamboAI V2 pretraining checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from .bpe_tokenizer import BPETokenizer
from .model_config_v2 import ModelConfigV2
from .token_cache import load_or_encode_token_ids
from .transformer_v2 import TransformerV2


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "fa_transformer_v2"
DATA_DIR = ROOT / "datasets" / "processed_v2" / "fa" / "pretraining"
CHECKPOINT_PATH = MODEL_DIR / "model.pt"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"
VALIDATION_PATH = DATA_DIR / "validation.txt"
CACHE_DIR = MODEL_DIR / "token_cache"
DEFAULT_MAX_TOKENS = 100_000
DEFAULT_BATCH_SIZE = 4


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _make_windows(
    token_count: int,
    block_size: int,
    max_tokens: int,
) -> list[tuple[int, int]]:
    """Return deterministic, non-overlapping-in-practice evaluation windows.

    max_tokens=0 evaluates the complete split. Otherwise, windows are spread
    evenly over the complete validation stream for a representative fixed sample.
    """
    if token_count < 2:
        raise ValueError("At least two validation tokens are required.")
    if max_tokens < 0:
        raise ValueError("max_tokens cannot be negative.")

    available_targets = token_count - 1
    if max_tokens == 0 or max_tokens >= available_targets:
        return [
            (start, min(block_size, available_targets - start))
            for start in range(0, available_targets, block_size)
        ]

    window_count = min(
        math.ceil(max_tokens / block_size),
        max(1, math.ceil(available_targets / block_size)),
    )
    max_start = max(0, token_count - block_size - 1)
    if window_count == 1:
        starts = [max_start // 2]
    else:
        starts = [
            round(index * max_start / (window_count - 1))
            for index in range(window_count)
        ]
    return [(start, block_size) for start in starts]


@torch.no_grad()
def evaluate_ids(
    model: TransformerV2,
    token_ids: torch.Tensor,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, float | int | str]:
    """Compute token-weighted loss, perplexity and next-token top-1 accuracy."""
    if token_ids.ndim != 1:
        raise ValueError("token_ids must be a one-dimensional tensor.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    windows = _make_windows(
        token_ids.numel(), model.block_size, max_tokens
    )
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    # Group windows by length so the final partial full-split window can be
    # batched separately without padding or changing the evaluation targets.
    lengths = sorted({length for _, length in windows})
    grouped_starts = {
        length: [start for start, size in windows if size == length]
        for length in lengths
    }
    total_batches = sum(
        math.ceil(len(starts) / batch_size)
        for starts in grouped_starts.values()
    )
    completed_batches = 0
    started_at = time.perf_counter()

    print(
        f"شروع ارزیابی: {len(windows):,} پنجره در "
        f"{total_batches:,} batch | batch size={batch_size}",
        flush=True,
    )
    for length in lengths:
        starts = grouped_starts[length]
        for offset in range(0, len(starts), batch_size):
            batch_starts = starts[offset : offset + batch_size]
            inputs = torch.stack(
                [token_ids[start : start + length] for start in batch_starts]
            )
            targets = torch.stack(
                [token_ids[start + 1 : start + length + 1] for start in batch_starts]
            )
            logits = model(inputs)
            flat_logits = logits.reshape(-1, model.vocab_size)
            flat_targets = targets.reshape(-1)
            total_loss += F.cross_entropy(
                flat_logits, flat_targets, reduction="sum"
            ).item()
            total_correct += int(
                (flat_logits.argmax(dim=-1) == flat_targets).sum().item()
            )
            total_tokens += flat_targets.numel()
            completed_batches += 1

            progress_interval = max(1, total_batches // 50)
            if (
                completed_batches == 1
                or completed_batches % progress_interval == 0
                or completed_batches == total_batches
            ):
                elapsed = max(time.perf_counter() - started_at, 1e-9)
                speed = total_tokens / elapsed
                remaining_batches = total_batches - completed_batches
                eta_seconds = (
                    remaining_batches * (elapsed / completed_batches)
                )
                percent = completed_batches * 100 / total_batches
                print(
                    f"ارزیابی V2: {percent:5.1f}% "
                    f"({completed_batches:,}/{total_batches:,} batch) | "
                    f"{total_tokens:,} توکن | "
                    f"{speed:,.0f} توکن/ثانیه | "
                    f"زمان باقی‌مانده تقریبی: {eta_seconds / 60:.1f} دقیقه",
                    flush=True,
                )

    if total_tokens == 0:
        raise ValueError("No validation targets were evaluated.")

    average_loss = total_loss / total_tokens
    return {
        "tokens_evaluated": total_tokens,
        "loss": average_loss,
        "perplexity": math.exp(min(average_loss, 80.0)),
        "top1_accuracy": total_correct / total_tokens,
        "evaluation_scope": "full_validation" if max_tokens == 0 else "evenly_spaced_validation_sample",
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the independent BamboAI V2 checkpoint."
    )
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--validation", type=Path, default=VALIDATION_PATH)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Number of validation targets to sample; use 0 for the complete split.",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    if min(args.batch_size, args.threads) < 1:
        parser.error("--batch-size and --threads must be positive.")
    if args.max_tokens < 0:
        parser.error("--max-tokens cannot be negative.")
    for path in (args.checkpoint, args.tokenizer, args.validation):
        if not path.is_file():
            parser.error(f"Required file not found: {path}")

    try:
        torch.set_num_threads(args.threads)
        checkpoint: dict[str, Any] = torch.load(
            args.checkpoint, map_location="cpu", weights_only=True
        )
        if (
            checkpoint.get("version") != 2
            or checkpoint.get("model_type") != "BamboAI-TransformerV2"
        ):
            raise ValueError("The checkpoint is not a supported BamboAI V2 checkpoint.")

        config_data = checkpoint.get("model_config")
        if not isinstance(config_data, dict):
            raise ValueError("Checkpoint is missing its V2 model configuration.")
        config = ModelConfigV2(**config_data)

        tokenizer_sha = _sha256(args.tokenizer)
        if checkpoint.get("tokenizer_sha256") != tokenizer_sha:
            raise ValueError("Checkpoint and tokenizer SHA-256 do not match.")

        tokenizer = BPETokenizer.load(args.tokenizer)
        if tokenizer.vocab_size != config.vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match the checkpoint.")

        model = TransformerV2(config)
        state = checkpoint.get("model_state_dict")
        if not isinstance(state, dict):
            raise ValueError("Checkpoint is missing model weights.")
        model.load_state_dict(state, strict=True)
        if (
            isinstance(checkpoint.get("parameter_count"), int)
            and checkpoint["parameter_count"] != model.parameter_count()
        ):
            raise ValueError("Checkpoint parameter count does not match the model.")
        model.eval()

        print("در حال آماده‌سازی توکن‌های اعتبارسنجی V2...")
        token_ids, cache_hit = load_or_encode_token_ids(
            args.validation,
            tokenizer,
            "validation",
            cache_dir=CACHE_DIR,
            progress_callback=lambda current, total: print(
                f"توکن‌سازی اعتبارسنجی V2: {current * 100 // max(total, 1)}% "
                f"({current:,}/{total:,})",
                flush=True,
            ) if total and (current == total or current % 500_000 < 50_000) else None,
        )
        print(
            "کش توکن‌ها بارگذاری شد."
            if cache_hit
            else "توکن‌های اعتبارسنجی ساخته و ذخیره شدند."
        )
        metrics = evaluate_ids(
            model,
            token_ids,
            max_tokens=args.max_tokens,
            batch_size=args.batch_size,
        )
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        parser.error(str(exc))

    epoch = checkpoint.get("epoch", "unknown")
    report = {
        "model_type": checkpoint["model_type"],
        "checkpoint_epoch": epoch,
        "parameter_count": model.parameter_count(),
        "vocab_size": tokenizer.vocab_size,
        "validation_token_count": token_ids.numel(),
        **metrics,
    }
    output_path = args.output or (
        MODEL_DIR / f"evaluation_epoch_{epoch}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("BamboAI V2 | گزارش ارزیابی")
    print(f"Epoch checkpoint: {epoch}")
    print(f"پارامترها: {report['parameter_count']:,}")
    print(f"توکن‌های ارزیابی‌شده: {metrics['tokens_evaluated']:,}")
    print(f"Loss: {metrics['loss']:.4f}")
    print(f"Perplexity: {metrics['perplexity']:.2f}")
    print(f"Top-1 Accuracy: {metrics['top1_accuracy'] * 100:.2f}%")
    print(f"دامنه ارزیابی: {metrics['evaluation_scope']}")
    print(f"گزارش ذخیره شد: {output_path}")


if __name__ == "__main__":
    main()
