"""Prepare the first local Persian training dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from .dataset import prepare_corpus


ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Persian train/validation text files for BamboAI."
    )
    parser.add_argument("--seed", type=Path, default=ROOT / "corpus" / "fa_seed.txt")
    parser.add_argument("--input", type=Path, default=ROOT / "datasets" / "raw" / "fa")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets" / "processed" / "fa")
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Fixed random seed for a reproducible train/validation split (default: 42).",
    )
    args = parser.parse_args()

    try:
        stats = prepare_corpus(
            args.seed,
            args.input,
            args.output,
            args.validation_ratio,
            args.split_seed,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))

    print("مجموعه داده فارسی آماده شد.")
    print(f"تعداد فایل‌های منبع: {stats['source_files']}")
    print(f"تعداد پاراگراف‌ها: {stats['paragraphs']}")
    print(f"کاراکترهای آموزش: {stats['train_characters']}")
    print(f"کاراکترهای اعتبارسنجی: {stats['validation_characters']}")
    print(f"تعداد کاراکترهای یکتا: {stats['vocabulary_characters']}")
    print(f"بذر تقسیم تصادفی: {stats['split_seed']}")
    print(f"مسیر خروجی: {args.output}")


if __name__ == "__main__":
    main()
