"""Download a small, reproducible Persian Wikipedia sample for local training.

This contacts the public Hugging Face dataset viewer only to retrieve corpus rows.
All downloaded text is saved locally; model training and inference remain offline.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .dataset import normalize_persian


DATASET_ID = "DibaAi/DiLLM.nano"
CONFIG = "wiki_general"
SPLIT = "train"
API_URL = "https://datasets-server.huggingface.co/rows"
PAGE_SIZE = 100
DEFAULT_ROWS = 500
MAX_ROWS = 5_000
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "datasets" / "raw" / "fa"
OUTPUT_FILE = OUTPUT_DIR / "wiki_general_sample.txt"
METADATA_FILE = OUTPUT_DIR / "wiki_general_sample.metadata.json"


def fetch_page(offset: int, length: int) -> dict[str, Any]:
    """Fetch one public slice from the dataset viewer."""
    query = urlencode(
        {
            "dataset": DATASET_ID,
            "config": CONFIG,
            "split": SPLIT,
            "offset": offset,
            "length": length,
        }
    )
    request = Request(
        f"{API_URL}?{query}",
        headers={"User-Agent": "BamboAI-local-corpus-builder/0.1"},
    )

    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if "rows" not in payload or "num_rows_total" not in payload:
                raise RuntimeError(f"Unexpected dataset response: {payload}")
            return payload
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2 * (attempt + 1))

    raise RuntimeError(f"Could not download dataset rows: {last_error}")


def sample_offsets(total_rows: int, requested_rows: int) -> list[tuple[int, int]]:
    """Spread a limited sample across the dataset instead of taking only its start."""
    if total_rows < 1:
        raise ValueError("The selected dataset split is empty.")
    if not 1 <= requested_rows <= MAX_ROWS:
        raise ValueError(f"rows must be between 1 and {MAX_ROWS}.")

    count = min(requested_rows, total_rows)
    page_count = math.ceil(count / PAGE_SIZE)
    offsets: list[tuple[int, int]] = []

    for page_index in range(page_count):
        length = min(PAGE_SIZE, count - page_index * PAGE_SIZE)
        if page_count == 1:
            offset = 0
        else:
            offset = round(
                page_index * (total_rows - length) / (page_count - 1)
            )
        offsets.append((offset, length))

    return offsets


def extract_documents(payload: dict[str, Any]) -> list[str]:
    """Extract unique Persian Wikipedia article texts from viewer rows."""
    documents: list[str] = []
    seen: set[str] = set()

    for item in payload.get("rows", []):
        row = item.get("row", {})
        title = row.get("title", "")
        body = row.get("text", "")
        if not isinstance(title, str) or not isinstance(body, str):
            continue

        combined = normalize_persian(f"{title}\n{body}")
        if len(combined) < 120 or combined in seen:
            continue

        seen.add(combined)
        documents.append(combined)

    return documents


def download_sample(requested_rows: int = DEFAULT_ROWS) -> dict[str, int]:
    """Download a spread-out sample and save UTF-8 text locally."""
    first_page = fetch_page(0, min(PAGE_SIZE, requested_rows))
    total_rows = int(first_page["num_rows_total"])
    pages = sample_offsets(total_rows, requested_rows)

    documents: list[str] = []
    for index, (offset, length) in enumerate(pages, start=1):
        payload = (
            first_page
            if offset == 0
            else fetch_page(offset, length)
        )
        new_documents = extract_documents(payload)
        documents.extend(new_documents)
        print(
            f"بخش {index}/{len(pages)}: "
            f"{len(new_documents)} متن دریافت شد."
        )

    if not documents:
        raise RuntimeError("No usable Persian documents were returned.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text("\n\n".join(documents) + "\n", encoding="utf-8")

    metadata = {
        "dataset": DATASET_ID,
        "configuration": CONFIG,
        "split": SPLIT,
        "license": "CC-BY-SA-4.0",
        "source": "Persian Wikipedia (2025-07 dump, as described by dataset card)",
        "dataset_card": f"https://huggingface.co/datasets/{DATASET_ID}",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_rows": requested_rows,
        "downloaded_documents": len(documents),
        "file": OUTPUT_FILE.name,
    }
    METADATA_FILE.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "total_dataset_rows": total_rows,
        "requested_rows": requested_rows,
        "downloaded_documents": len(documents),
        "characters": sum(len(document) for document in documents),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a small Persian Wikipedia text sample for BamboAI."
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=DEFAULT_ROWS,
        help=f"Number of documents to sample (1-{MAX_ROWS}; default {DEFAULT_ROWS}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the existing local sample file.",
    )
    args = parser.parse_args()

    if OUTPUT_FILE.exists() and not args.force:
        parser.error(
            f"{OUTPUT_FILE} already exists. Use --force to replace it."
        )

    try:
        stats = download_sample(args.rows)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    print("\nنمونه متن فارسی دریافت و روی سیستم ذخیره شد.")
    print(f"کل اسناد مجموعه: {stats['total_dataset_rows']:,}")
    print(f"اسناد قابل استفاده دریافت‌شده: {stats['downloaded_documents']:,}")
    print(f"تعداد کاراکترها: {stats['characters']:,}")
    print(f"فایل: {OUTPUT_FILE}")
    print("گام بعدی: اجرای مجدد python -m bamboai.prepare_data")


if __name__ == "__main__":
    main()
