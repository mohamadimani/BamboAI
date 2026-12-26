"""Deterministic full-split evaluation for the local BPE Transformer."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from .token_cache import load_or_encode_token_ids
from .transformer_runtime import load_model


ROOT = Path(__file__).resolve().parent.parent
VALIDATION_PATH = ROOT / "datasets" / "processed" / "fa" / "validation.txt"
RESULT_PATH = ROOT / "models" / "fa_transformer_bpe" / "evaluation.json"


@torch.no_grad()
def evaluate_ids(model: Any, token_ids: torch.Tensor) -> dict[str, float | int]:
    """Evaluate every next-token target once using fixed, non-overlapping blocks."""
    if token_ids.ndim != 1:
        raise ValueError("token_ids must be a one-dimensional tensor.")
    if token_ids.numel() < 2:
        raise ValueError("At least two validation tokens are required.")

    model.eval()
    block_size = int(model.block_size)
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    # Each input position predicts the token immediately after it.
    # Blocks are non-overlapping, making the evaluation repeatable.
    for start in range(0, token_ids.numel() - 1, block_size):
        inputs = token_ids[start : start + block_size]
        targets = token_ids[start + 1 : start + 1 + inputs.numel()]
        if targets.numel() == 0:
            continue
        if inputs.numel() != targets.numel():
            inputs = inputs[: targets.numel()]

        logits = model(inputs.unsqueeze(0))
        flat_logits = logits.reshape(-1, model.vocab_size)
        flat_targets = targets.reshape(-1)
        total_loss += F.cross_entropy(
            flat_logits,
            flat_targets,
            reduction="sum",
        ).item()
        total_correct += int(
            (flat_logits.argmax(dim=-1) == flat_targets).sum().item()
        )
        total_tokens += flat_targets.numel()

    if total_tokens == 0:
        raise ValueError("No validation targets were evaluated.")

    average_loss = total_loss / total_tokens
    perplexity = math.exp(min(average_loss, 80.0))
    return {
        "tokens_evaluated": total_tokens,
        "loss": average_loss,
        "perplexity": perplexity,
        "top1_accuracy": total_correct / total_tokens,
    }


def _tokenization_progress(current: int, total: int) -> None:
    if total:
        percent = current * 100 // total
        print(
            f"پیشرفت توکن‌سازی اعتبارسنجی: {percent}% "
            f"({current:,}/{total:,} کاراکتر)",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained BamboAI Persian BPE Transformer."
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=VALIDATION_PATH,
        help="UTF-8 validation text file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULT_PATH,
        help="Where to save evaluation metrics as JSON.",
    )
    args = parser.parse_args()

    if not args.validation.is_file():
        parser.error(
            f"Validation file not found: {args.validation}. "
            "Run python -m bamboai.prepare_data first."
        )

    try:
        model, tokenizer = load_model()
        print("در حال آماده‌سازی توکن‌های اعتبارسنجی...")
        token_ids, cache_hit = load_or_encode_token_ids(
            args.validation,
            tokenizer,
            "validation",
            progress_callback=_tokenization_progress,
        )
        if cache_hit:
            print("توکن‌های اعتبارسنجی از حافظه محلی بارگذاری شدند.")
        else:
            print("توکن‌های اعتبارسنجی ساخته و ذخیره شدند.")
        metrics = evaluate_ids(model, token_ids)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("BamboAI | ارزیابی کامل مدل")
    print(f"توکن‌های ارزیابی‌شده: {metrics['tokens_evaluated']:,}")
    print(f"Loss: {metrics['loss']:.4f}")
    print(f"Perplexity: {metrics['perplexity']:.2f}")
    print(f"دقت پیش‌بینی توکن بعدی: {metrics['top1_accuracy'] * 100:.2f}%")
    print(f"گزارش ذخیره شد: {args.output}")


if __name__ == "__main__":
    main()
