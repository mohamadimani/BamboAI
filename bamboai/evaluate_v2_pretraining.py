"""Deterministic validation/test evaluation for BamboAI V2 and V2.1."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from .bpe_tokenizer import BPETokenizer
from .model_config_v2 import ModelConfigV2
from .token_cache import load_or_encode_token_ids
from .transformer_v2 import TransformerV2


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "fa_transformer_v2_1"
DATA_DIR = ROOT / "datasets" / "processed_v2_1" / "fa" / "pretraining"
CHECKPOINT_PATH = MODEL_DIR / "best.pt"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"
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
    """Return fixed evenly spaced windows, or every target for max_tokens=0."""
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
    token_character_lengths: torch.Tensor | None = None,
    special_token_ids: tuple[int, ...] = (0, 1, 2, 3),
    progress: bool = True,
) -> dict[str, float | int | str]:
    """Compute token-weighted NLL, perplexity, top-1 accuracy and BPC."""
    if token_ids.ndim != 1:
        raise ValueError("token_ids must be a one-dimensional tensor.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    windows = _make_windows(token_ids.numel(), model.block_size, max_tokens)
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    text_token_loss = 0.0
    text_character_count = 0
    if token_character_lengths is not None:
        if token_character_lengths.ndim != 1 or token_character_lengths.numel() != model.vocab_size:
            raise ValueError("Token character-length table must match model vocabulary.")
        token_character_lengths = token_character_lengths.to(dtype=torch.long)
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
    for length in lengths:
        starts = grouped_starts[length]
        for offset in range(0, len(starts), batch_size):
            batch_starts = starts[offset:offset + batch_size]
            inputs = torch.stack(
                [token_ids[start:start + length] for start in batch_starts]
            )
            targets = torch.stack(
                [token_ids[start + 1:start + length + 1] for start in batch_starts]
            )
            logits = model(inputs)
            flat_logits = logits.reshape(-1, model.vocab_size)
            flat_targets = targets.reshape(-1)
            per_token_loss = F.cross_entropy(
                flat_logits, flat_targets, reduction="none"
            )
            total_loss += per_token_loss.sum().item()
            total_correct += int(
                (flat_logits.argmax(dim=-1) == flat_targets).sum().item()
            )
            total_tokens += flat_targets.numel()
            if token_character_lengths is not None:
                text_mask = torch.ones_like(flat_targets, dtype=torch.bool)
                for special_id in special_token_ids:
                    text_mask &= flat_targets != special_id
                text_token_loss += per_token_loss[text_mask].sum().item()
                text_character_count += int(
                    token_character_lengths[flat_targets[text_mask]].sum().item()
                )
            completed_batches += 1
            if progress:
                interval = max(1, total_batches // 50)
                if (
                    completed_batches == 1
                    or completed_batches % interval == 0
                    or completed_batches == total_batches
                ):
                    print(
                        f"ارزیابی: {completed_batches * 100 / total_batches:5.1f}% "
                        f"({completed_batches:,}/{total_batches:,} batch) | "
                        f"{total_tokens:,} توکن",
                        flush=True,
                    )

    if total_tokens == 0:
        raise ValueError("No validation targets were evaluated.")

    average_loss = total_loss / total_tokens
    result: dict[str, float | int | str] = {
        "tokens_evaluated": total_tokens,
        "loss": average_loss,
        "perplexity": math.exp(min(average_loss, 80.0)),
        "top1_accuracy": total_correct / total_tokens,
        "evaluation_scope": (
            "full_validation_or_test"
            if max_tokens == 0 or max_tokens >= token_ids.numel() - 1
            else "evenly_spaced_validation_or_test_sample"
        ),
    }
    if token_character_lengths is not None and text_character_count > 0:
        result["bits_per_character"] = (
            text_token_loss / text_character_count / math.log(2.0)
        )
        result["bpc_is_estimated"] = (
            total_tokens < token_ids.numel() - 1
        )
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a BamboAI V2/V2.1 checkpoint on held-out Persian text."
    )
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--validation", type=Path, default=None,
                        help="Optional text split path; overrides the default split file.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                        help="Validation targets to sample; use 0 for the complete split.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    if min(args.batch_size, args.threads) < 1:
        parser.error("--batch-size and --threads must be positive.")
    if args.max_tokens < 0:
        parser.error("--max-tokens cannot be negative.")

    text_path = args.validation or (DATA_DIR / f"{args.split}.txt")
    tokenizer_path = args.tokenizer
    for path in (args.checkpoint, tokenizer_path, text_path):
        if not path.is_file():
            parser.error(f"Required file not found: {path}")

    try:
        torch.set_num_threads(args.threads)
        checkpoint: dict[str, Any] = torch.load(
            args.checkpoint, map_location="cpu", weights_only=True
        )
        allowed = (
            (checkpoint.get("version") == 2 and checkpoint.get("model_type") == "BamboAI-TransformerV2")
            or
            (checkpoint.get("version") == 3 and checkpoint.get("model_type") == "BamboAI-TransformerV2.1")
        )
        if not allowed:
            raise ValueError("Unsupported BamboAI V2 checkpoint version or model type.")

        config_data = checkpoint.get("model_config")
        if not isinstance(config_data, dict):
            raise ValueError("Checkpoint is missing its V2 model configuration.")
        config = ModelConfigV2(**config_data)
        if checkpoint.get("tokenizer_sha256") != _sha256(tokenizer_path):
            raise ValueError("Checkpoint and tokenizer SHA-256 do not match.")

        tokenizer = BPETokenizer.load(tokenizer_path)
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

        print(f"در حال آماده‌سازی توکن‌های {args.split} V2...")
        token_ids, cache_hit = load_or_encode_token_ids(
            text_path, tokenizer, args.split, cache_dir=CACHE_DIR,
            progress_callback=lambda current, total: print(
                f"توکن‌سازی: {current * 100 // max(total, 1)}% "
                f"({current:,}/{total:,} کاراکتر)",
                flush=True,
            ) if total and (current == total or current % 500_000 < 50_000) else None,
        )
        print("کش توکن‌ها بارگذاری شد." if cache_hit else "توکن‌ها ساخته و ذخیره شدند.")
        special_names = {
            "<pad>", "<unk>", "<bos>", "<eos>", "<user>", "<assistant>", "<end>"
        }
        token_character_lengths = torch.tensor(
            [0 if token in special_names else len(token) for token in tokenizer.vocabulary],
            dtype=torch.long,
        )
        special_token_ids = tuple(
            tokenizer.token_to_id[token]
            for token in special_names
            if token in tokenizer.token_to_id
        )
        metrics = evaluate_ids(
            model, token_ids, max_tokens=args.max_tokens,
            batch_size=args.batch_size,
            token_character_lengths=token_character_lengths,
            special_token_ids=special_token_ids,
        )
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    epoch = checkpoint.get("epoch", "unknown")
    report = {
        "model_type": checkpoint["model_type"],
        "checkpoint_epoch": epoch,
        "checkpoint_global_step": checkpoint.get("global_step"),
        "parameter_count": model.parameter_count(),
        "vocab_size": tokenizer.vocab_size,
        "split": args.split,
        "split_token_count": token_ids.numel(),
        **metrics,
    }
    output_path = args.output or (
        MODEL_DIR / f"evaluation_{args.split}_epoch_{epoch}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("BamboAI | گزارش ارزیابی V2")
    print(f"Checkpoint epoch: {epoch}")
    print(f"Split: {args.split}")
    print(f"پارامترها: {report['parameter_count']:,}")
    print(f"واژگان: {tokenizer.vocab_size:,}")
    print(f"توکن‌های ارزیابی‌شده: {metrics['tokens_evaluated']:,}")
    print(f"Loss: {metrics['loss']:.4f}")
    print(f"Perplexity: {metrics['perplexity']:.2f}")
    print(f"Top-1 Accuracy: {metrics['top1_accuracy'] * 100:.2f}%")
    if "bits_per_character" in metrics:
        suffix = " (estimated)" if metrics["bpc_is_estimated"] else ""
        print(f"Bits per character: {metrics['bits_per_character']:.4f}{suffix}")
    print(f"گزارش ذخیره شد: {output_path}")


if __name__ == "__main__":
    main()
