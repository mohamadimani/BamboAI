"""Download a resumable Persian Wikipedia sample for local training.

The download step uses the public Hugging Face dataset viewer. All downloaded
text is stored locally; preprocessing, training and inference remain local.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from email.utils import parsedate_to_datetime
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .dataset import clean_flattened_wikipedia_article, clean_wikipedia_text


DATASET_ID = "DibaAi/DiLLM.nano"
CONFIG = "wiki_general"
SPLIT = "train"
API_URL = "https://datasets-server.huggingface.co/rows"
PAGE_SIZE = 100
REQUEST_DELAY_SECONDS = 1.5
MAX_RATE_LIMIT_RETRIES = 8
DEFAULT_ROWS = 10_000
MAX_ROWS = 10_000
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "datasets" / "raw" / "fa"
OUTPUT_FILE = OUTPUT_DIR / "wiki_general_10k.txt"
METADATA_FILE = OUTPUT_DIR / "wiki_general_10k.metadata.json"
STATE_FILE = OUTPUT_DIR / "wiki_general_10k.state.json"
HASH_FILE = OUTPUT_DIR / "wiki_general_10k.sha256"


def fetch_page(offset: int, length: int) -> dict[str, Any]:
    """Fetch one public slice from the dataset viewer."""
    if not 1 <= length <= PAGE_SIZE:
        raise ValueError(f"Page length must be between 1 and {PAGE_SIZE}.")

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
        headers={"User-Agent": "BamboAI-local-corpus-builder/0.2"},
    )

    last_error: Exception | None = None
    rate_limit_retries = 0
    transient_retries = 0

    while True:
        try:
            with urlopen(request, timeout=90) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if "rows" not in payload or "num_rows_total" not in payload:
                raise RuntimeError(f"Unexpected dataset response: {payload}")
            return payload
        except HTTPError as exc:
            last_error = exc
            if exc.code == 429:
                rate_limit_retries += 1
                if rate_limit_retries > MAX_RATE_LIMIT_RETRIES:
                    raise RuntimeError(
                        "The dataset server is still rate-limiting requests. "
                        "Progress is saved; wait a while and rerun with --resume."
                    ) from exc

                wait_seconds = _retry_wait_seconds(exc.headers, rate_limit_retries)
                print(
                    f"محدودیت درخواست (429). "
                    f"{wait_seconds} ثانیه صبر می‌کنیم؛ سپس خودکار ادامه می‌دهیم.",
                    flush=True,
                )
                time.sleep(wait_seconds)
                continue

            transient_retries += 1
            if transient_retries > 5:
                break
            time.sleep(min(2 ** transient_retries, 30))
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            transient_retries += 1
            if transient_retries > 5:
                break
            time.sleep(min(2 ** transient_retries, 30))

    raise RuntimeError(f"Could not download dataset rows: {last_error}")


def _retry_wait_seconds(headers: Any, retry_number: int) -> int:
    """Honor provider rate-limit headers, with conservative fallback waits."""
    retry_after = headers.get("Retry-After")
    if retry_after:
        try:
            return max(1, min(int(float(retry_after)), 1800))
        except (TypeError, ValueError):
            try:
                retry_at = parsedate_to_datetime(retry_after)
                now = datetime.now(retry_at.tzinfo or timezone.utc)
                return max(1, min(int((retry_at - now).total_seconds()), 1800))
            except (TypeError, ValueError, OverflowError):
                pass

    # Hugging Face documents five-minute request windows. Its RateLimit
    # header can specify the exact seconds to reset, e.g. t=300.
    rate_limit = headers.get("RateLimit", "")
    match = re.search(r"(?:^|[; ,])t=(\d+)", rate_limit)
    if match:
        return max(1, min(int(match.group(1)), 1800))

    # If the server omits reset headers, back off conservatively.
    return min(300 * (2 ** (retry_number - 1)), 1800)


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
    """Extract unique Persian Wikipedia article texts from one page."""
    documents: list[str] = []
    seen: set[str] = set()

    for item in payload.get("rows", []):
        row = item.get("row", {})
        title = row.get("title", "")
        body = row.get("text", "")
        if not isinstance(title, str) or not isinstance(body, str):
            continue

        combined = clean_wikipedia_text(f"{title}\n{body}")
        # Store each article as one logical record so preprocessing can split
        # at article boundaries rather than leaking paragraphs across splits.
        combined = re.sub(r"\s+", " ", combined).strip()
        combined = clean_flattened_wikipedia_article(combined)
        if len(combined) < 120 or combined in seen:
            continue

        seen.add(combined)
        documents.append(combined)

    return documents


def _write_state(state: dict[str, Any]) -> None:
    """Atomically persist download progress for safe resumption."""
    temporary = STATE_FILE.with_suffix(".state.tmp")
    temporary.write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(STATE_FILE)


def _load_hashes() -> set[str]:
    if not HASH_FILE.is_file():
        return set()
    return {
        line.strip()
        for line in HASH_FILE.read_text(encoding="ascii").splitlines()
        if line.strip()
    }


def download_sample(
    requested_rows: int = DEFAULT_ROWS,
    *,
    resume: bool = False,
    force: bool = False,
) -> dict[str, int]:
    """Download a spread-out sample, checkpointing after every page."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    existing_files = [path for path in (OUTPUT_FILE, STATE_FILE, HASH_FILE) if path.exists()]
    if force:
        for path in (OUTPUT_FILE, STATE_FILE, HASH_FILE, METADATA_FILE):
            path.unlink(missing_ok=True)
        existing_files = []

    if resume:
        if not STATE_FILE.is_file():
            raise FileNotFoundError("No unfinished download checkpoint exists.")
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if int(state.get("requested_rows", -1)) != requested_rows:
            raise ValueError(
                "Resume row count differs from the original download. "
                "Use the same --rows value or restart with --force."
            )
        if state.get("dataset") != DATASET_ID or state.get("config") != CONFIG:
            raise ValueError("Resume checkpoint belongs to a different dataset.")
        total_rows = int(state["total_rows"])
        pages = sample_offsets(total_rows, requested_rows)
        next_page = int(state["next_page"])
        downloaded_documents = int(state["downloaded_documents"])
        character_count = int(state["characters"])
        if next_page >= len(pages):
            state["completed"] = True
            return {
                "total_dataset_rows": total_rows,
                "requested_rows": requested_rows,
                "downloaded_documents": downloaded_documents,
                "characters": character_count,
            }
    else:
        if existing_files:
            raise FileExistsError(
                f"{OUTPUT_FILE.name} already exists. "
                "Use --resume to continue or --force to restart."
            )
        first_page = fetch_page(0, min(PAGE_SIZE, requested_rows))
        total_rows = int(first_page["num_rows_total"])
        pages = sample_offsets(total_rows, requested_rows)
        next_page = 0
        downloaded_documents = 0
        character_count = 0
        state = {
            "dataset": DATASET_ID,
            "config": CONFIG,
            "split": SPLIT,
            "requested_rows": requested_rows,
            "total_rows": total_rows,
            "next_page": 0,
            "downloaded_documents": 0,
            "characters": 0,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "completed": False,
        }
        OUTPUT_FILE.write_text("", encoding="utf-8")
        HASH_FILE.write_text("", encoding="ascii")
        _write_state(state)

    seen_hashes = _load_hashes()
    print(
        f"دانلود {requested_rows:,} سند از {total_rows:,} سند؛ "
        f"ادامه از بسته {next_page + 1:,}/{len(pages):,}"
    )

    for page_index in range(next_page, len(pages)):
        offset, length = pages[page_index]
        payload = (
            first_page
            if not resume and page_index == 0
            else fetch_page(offset, length)
        )
        documents = extract_documents(payload)

        new_documents: list[str] = []
        new_hashes: list[str] = []
        for document in documents:
            digest = hashlib.sha256(document.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            new_hashes.append(digest)
            new_documents.append(document)

        if new_documents:
            with OUTPUT_FILE.open("a", encoding="utf-8", newline="\n") as output:
                if output.tell() > 0:
                    output.write("\n\n")
                output.write("\n\n".join(new_documents))
                output.write("\n")
                output.flush()

            with HASH_FILE.open("a", encoding="ascii", newline="\n") as hashes:
                hashes.write("\n".join(new_hashes) + "\n")
                hashes.flush()

        downloaded_documents += len(new_documents)
        character_count += sum(len(document) for document in new_documents)

        state.update(
            {
                "next_page": page_index + 1,
                "downloaded_documents": downloaded_documents,
                "characters": character_count,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        _write_state(state)

        if (page_index + 1) % 10 == 0 or page_index + 1 == len(pages):
            print(
                f"بسته {page_index + 1:,}/{len(pages):,} | "
                f"متن یکتای ذخیره‌شده: {downloaded_documents:,} | "
                f"کاراکترها: {character_count:,}"
            )

        # Be gentle with the public dataset viewer.
        time.sleep(REQUEST_DELAY_SECONDS)

    state["completed"] = True
    state["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_state(state)

    metadata = {
        "dataset": DATASET_ID,
        "configuration": CONFIG,
        "split": SPLIT,
        "license": "CC-BY-SA-4.0",
        "source": "Persian Wikipedia (2025-07 dump, as described by dataset card)",
        "dataset_card": f"https://huggingface.co/datasets/{DATASET_ID}",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_rows": requested_rows,
        "downloaded_documents": downloaded_documents,
        "characters": character_count,
        "file": OUTPUT_FILE.name,
        "deduplicated_by_sha256": True,
    }
    METADATA_FILE.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "total_dataset_rows": total_rows,
        "requested_rows": requested_rows,
        "downloaded_documents": downloaded_documents,
        "characters": character_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a resumable Persian Wikipedia sample for BamboAI."
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=DEFAULT_ROWS,
        help=f"Number of documents to sample (1-{MAX_ROWS}; default {DEFAULT_ROWS}).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted download with the same --rows value.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete and restart this 10k sample file (the older 100k file is preserved).",
    )
    args = parser.parse_args()

    try:
        stats = download_sample(
            args.rows,
            resume=args.resume,
            force=args.force,
        )
    except KeyboardInterrupt:
        print(
            "\nدانلود متوقف شد. فایل‌ها و نقطه ادامه ذخیره شده‌اند؛ "
            "برای ادامه همان دستور را با --resume اجرا کن."
        )
        return
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    print("\nنمونه متن فارسی ذخیره شد.")
    print(f"کل اسناد مجموعه: {stats['total_dataset_rows']:,}")
    print(f"متن یکتای دریافت‌شده: {stats['downloaded_documents']:,}")
    print(f"تعداد کاراکترها: {stats['characters']:,}")
    print(f"فایل: {OUTPUT_FILE}")
    print("گام بعدی: اجرای python -m bamboai.prepare_data")


if __name__ == "__main__":
    main()
