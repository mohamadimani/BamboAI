"""Create a cleaned local Wikipedia corpus without re-downloading source data."""

from __future__ import annotations

import argparse
from pathlib import Path

from .dataset import clean_local_wikipedia_corpus


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "datasets" / "raw" / "fa" / "wiki_general_10k.txt"
DEFAULT_OUTPUT = ROOT / "datasets" / "raw" / "fa" / "wiki_general_10k_clean.txt"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove Wikipedia footer categories and navigation sections locally."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    try:
        stats = clean_local_wikipedia_corpus(args.input, args.output)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))

    print("پاک‌سازی محلی ویکی‌پدیا انجام شد.")
    print(f"اسناد ورودی: {stats['source_documents']:,}")
    print(f"اسناد پاک‌سازی‌شده: {stats['cleaned_documents']:,}")
    print(f"اسناد حذف‌شده یا تکراری: {stats['removed_documents']:,}")
    print(
        "نشانه‌های رده پیش از پاک‌سازی: "
        f"{stats['source_category_markers']:,}"
    )
    print(
        "نشانه‌های رده پس از پاک‌سازی: "
        f"{stats['cleaned_category_markers']:,}"
    )
    print(
        "نشانه‌های پیوند به بیرون پیش از پاک‌سازی: "
        f"{stats['source_external_link_markers']:,}"
    )
    print(
        "نشانه‌های پیوند به بیرون پس از پاک‌سازی: "
        f"{stats['cleaned_external_link_markers']:,}"
    )
    print(f"فایل خام اولیه حفظ شد: {args.input}")
    print(f"فایل پاک‌سازی‌شده: {args.output}")
    print("گام بعدی: اجرای python -m bamboai.prepare_data")


if __name__ == "__main__":
    main()
