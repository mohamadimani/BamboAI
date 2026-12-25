"""Bigram baseline evaluated with the same BPE vocabulary as the Transformer."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .bpe_tokenizer import BPETokenizer


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets" / "processed" / "fa"
MODEL_DIR = ROOT / "models" / "fa_transformer_bpe"
RESULT_PATH = MODEL_DIR / "bigram_baseline.json"


def evaluate_bigram(
    train_ids: torch.Tensor,
    validation_ids: torch.Tensor,
    vocab_size: int,
    *,
    alpha: float = 0.1,
) -> dict[str, float | int]:
    """Score validation next-token predictions using add-alpha bigram counts."""
    if train_ids.ndim != 1 or validation_ids.ndim != 1:
        raise ValueError("Token ID inputs must be one-dimensional.")
    if train_ids.numel() < 2 or validation_ids.numel() < 2:
        raise ValueError("Training and validation data need at least two tokens.")
    if vocab_size < 1 or alpha <= 0:
        raise ValueError("vocab_size and alpha must be positive.")

    counts = torch.zeros((vocab_size, vocab_size), dtype=torch.float64)
    pair_ids = train_ids[:-1] * vocab_size + train_ids[1:]
    counts += torch.bincount(
        pair_ids, minlength=vocab_size * vocab_size
    ).reshape(vocab_size, vocab_size).to(torch.float64)

    previous = validation_ids[:-1]
    targets = validation_ids[1:]
    row_totals = counts.sum(dim=1)
    selected_counts = counts[previous, targets]
    denominators = row_totals[previous] + alpha * vocab_size
    log_probabilities = torch.log(
        (selected_counts + alpha) / denominators
    )
    loss = -float(log_probabilities.mean().item())

    smoothed = counts + alpha
    predictions = smoothed.argmax(dim=1)
    accuracy = float((predictions[previous] == targets).double().mean().item())

    return {
        "tokens_evaluated": int(targets.numel()),
        "loss": loss,
        "perplexity": math.exp(min(loss, 80.0)),
        "top1_accuracy": accuracy,
        "alpha": alpha,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a BPE bigram baseline on the Persian corpus."
    )
    parser.add_argument("--train", type=Path, default=DATA_DIR / "train.txt")
    parser.add_argument(
        "--validation", type=Path, default=DATA_DIR / "validation.txt"
    )
    parser.add_argument("--output", type=Path, default=RESULT_PATH)
    parser.add_argument("--alpha", type=float, default=0.1)
    args = parser.parse_args()

    tokenizer_path = MODEL_DIR / "tokenizer.json"
    if not tokenizer_path.is_file():
        parser.error(
            "BPE tokenizer not found. Run python -m bamboai.train_transformer first."
        )
    if not args.train.is_file() or not args.validation.is_file():
        parser.error("Train/validation files are missing. Prepare the corpus first.")

    tokenizer = BPETokenizer.load(tokenizer_path)
    train_ids = torch.tensor(
        tokenizer.encode(args.train.read_text(encoding="utf-8")), dtype=torch.long
    )
    validation_ids = torch.tensor(
        tokenizer.encode(args.validation.read_text(encoding="utf-8")),
        dtype=torch.long,
    )
    try:
        metrics = evaluate_bigram(
            train_ids, validation_ids, tokenizer.vocab_size, alpha=args.alpha
        )
    except ValueError as exc:
        parser.error(str(exc))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("BamboAI | خط‌پایهٔ آماری Bigram")
    print(f"توکن‌های ارزیابی‌شده: {metrics['tokens_evaluated']:,}")
    print(f"Loss: {metrics['loss']:.4f}")
    print(f"Perplexity: {metrics['perplexity']:.2f}")
    print(f"دقت پیش‌بینی توکن بعدی: {metrics['top1_accuracy'] * 100:.2f}%")
    print(f"گزارش ذخیره شد: {args.output}")


if __name__ == "__main__":
    main()
