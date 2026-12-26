"""Download and independently audit the non-Wikipedia Digiato V2 pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "datasets" / "raw_v2" / "fa" / "pretraining" / "digiato"
MANIFEST_PATH = ROOT / "datasets" / "manifests" / "v2_sources.json"

DATASET_ID = "AIgenius1/digiato-persian-pretraining-dataset"
DATASET_CARD_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
LICENSE = "CC-BY-NC-SA-4.0"
ATTRIBUTION = "Digiato (digiato.com); dataset prepared by AIgenius1"
PARTS = {
    index: f"digiato_persian_pretraining_articles_{index:04d}.jsonl"
    for index in range(1, 9)
}
DOWNLOAD_BASE = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/main"
MAX_DOWNLOAD_BYTES = 120 * 1024 * 1024
PERSIAN_RE = re.compile(r"[\u0600-\u06ff]")
HTML_RE = re.compile(r"<\s*/?\s*[a-zA-Z][^>]*>")
BOILERPLATE_RE = re.compile(
    r"جمع‌بندی روز|سلب مسئولیت|برای مشاهده مطالب بیشتر|مطالب مرتبط",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, *, force: bool = False) -> dict[str, Any]:
    """Download a public source file atomically, with size and checksum checks."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        return {
            "downloaded": False,
            "bytes": destination.stat().st_size,
            "sha256": sha256_file(destination),
        }

    temporary = destination.with_name(destination.name + ".part")
    temporary.unlink(missing_ok=True)
    request = Request(
        url,
        headers={
            "User-Agent": "BamboAI-V2-corpus-auditor/1.0",
            "Accept": "application/json, application/octet-stream;q=0.9, */*;q=0.8",
        },
    )
    written = 0
    digest = hashlib.sha256()
    try:
        with urlopen(request, timeout=90) as response, temporary.open("wb") as target:
            status = getattr(response, "status", 200)
            if status < 200 or status >= 300:
                raise RuntimeError(f"Unexpected HTTP status: {status}")
            header_length = response.headers.get("Content-Length")
            expected_length = int(header_length) if header_length else None
            if expected_length is not None and expected_length > MAX_DOWNLOAD_BYTES:
                raise ValueError(
                    f"File is larger than the allowed pilot limit: {expected_length:,} bytes."
                )

            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_DOWNLOAD_BYTES:
                    raise ValueError("Download exceeded the 120 MiB pilot limit.")
                target.write(chunk)
                digest.update(chunk)

            target.flush()

        if written == 0:
            raise RuntimeError("The downloaded file is empty.")
        if expected_length is not None and written != expected_length:
            raise RuntimeError(
                f"Incomplete download: expected {expected_length:,}, received {written:,} bytes."
            )
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    return {
        "downloaded": True,
        "bytes": written,
        "sha256": digest.hexdigest(),
    }


def audit_jsonl(path: str | Path) -> dict[str, Any]:
    """Audit the JSONL records without changing the source file."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    records_total = 0
    invalid_json = 0
    invalid_schema = 0
    non_digiato_urls = 0
    non_persian = 0
    duplicate_texts = 0
    empty_texts = 0
    html_hits = 0
    boilerplate_hits = 0
    total_characters = 0
    persian_characters = 0
    letter_characters = 0
    lengths: list[int] = []
    topics: Counter[str] = Counter()
    authors: set[str] = set()
    seen_hashes: set[str] = set()

    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        for raw_line in stream:
            if not raw_line.strip():
                continue
            records_total += 1
            try:
                item = json.loads(raw_line)
            except json.JSONDecodeError:
                invalid_json += 1
                continue

            if not isinstance(item, dict):
                invalid_schema += 1
                continue

            text = item.get("text")
            title = item.get("title")
            article_url = item.get("article_url")
            topic = item.get("topic")
            if not all(isinstance(value, str) for value in (text, title, article_url, topic)):
                invalid_schema += 1
                continue
            text = text.strip()
            if not text:
                empty_texts += 1
                continue

            if not re.match(r"^https?://(?:www\.)?digiato\.com(?:/|$)", article_url, re.I):
                non_digiato_urls += 1
                continue

            persian_count = len(PERSIAN_RE.findall(text))
            if persian_count < 20:
                non_persian += 1
                continue

            normalized_for_hash = re.sub(r"\s+", " ", text).strip()
            text_hash = hashlib.sha256(normalized_for_hash.encode("utf-8")).hexdigest()
            if text_hash in seen_hashes:
                duplicate_texts += 1
            else:
                seen_hashes.add(text_hash)

            text_length = len(text)
            lengths.append(text_length)
            total_characters += text_length
            persian_characters += persian_count
            letter_characters += sum(char.isalpha() for char in text)
            topics[topic.strip() or "(empty)"] += 1
            author = item.get("author")
            if isinstance(author, str) and author.strip():
                authors.add(author.strip())
            html_hits += len(HTML_RE.findall(text))
            boilerplate_hits += len(BOILERPLATE_RE.findall(text))

    valid_records = len(lengths)
    return {
        "file": source.name,
        "records_total": records_total,
        "records_valid": valid_records,
        "invalid_json_lines": invalid_json,
        "invalid_schema_records": invalid_schema,
        "non_digiato_urls": non_digiato_urls,
        "non_persian_records": non_persian,
        "empty_text_records": empty_texts,
        "duplicate_text_records_after_first": duplicate_texts,
        "total_text_characters": total_characters,
        "persian_character_ratio": round(
            persian_characters / max(1, letter_characters), 4
        ),
        "mean_article_characters": round(
            statistics.mean(lengths), 1
        ) if lengths else 0,
        "median_article_characters": round(
            statistics.median(lengths), 1
        ) if lengths else 0,
        "min_article_characters": min(lengths, default=0),
        "max_article_characters": max(lengths, default=0),
        "articles_under_250_characters": sum(length < 250 for length in lengths),
        "html_tag_occurrences_in_text": html_hits,
        "boilerplate_marker_occurrences": boilerplate_hits,
        "unique_authors": len(authors),
        "unique_topics": len(topics),
        "top_topics": topics.most_common(20),
    }


def update_manifest(
    *,
    part: int,
    path: Path,
    download_info: dict[str, Any],
    audit: dict[str, Any],
) -> None:
    """Append or update this source-part entry in the local provenance manifest."""
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.is_file():
        payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    else:
        payload = {
            "version": 2,
            "policy": "No Wikipedia-derived records in V2.",
            "sources": [],
        }

    if not isinstance(payload, dict) or not isinstance(payload.get("sources"), list):
        raise ValueError("The V2 source manifest has an invalid structure.")

    try:
        local_path = path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        local_path = path.resolve().as_posix()

    entry = {
        "source_id": "digiato",
        "dataset_id": DATASET_ID,
        "dataset_card_url": DATASET_CARD_URL,
        "license": LICENSE,
        "attribution": ATTRIBUTION,
        "commercial_use": "not permitted under the declared CC BY-NC-SA 4.0 terms",
        "part": part,
        "download_url": f"{DOWNLOAD_BASE}/{PARTS[part]}",
        "local_path": local_path,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        **download_info,
        "audit": audit,
    }
    sources = [
        item for item in payload["sources"]
        if not (
            isinstance(item, dict)
            and item.get("source_id") == "digiato"
            and item.get("part") == part
        )
    ]
    sources.append(entry)
    payload["sources"] = sources

    temporary = MANIFEST_PATH.with_name(MANIFEST_PATH.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(MANIFEST_PATH)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Download and audit one non-Wikipedia Digiato V2 pilot shard."
    )
    parser.add_argument("--part", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    filename = PARTS[args.part]
    destination = OUTPUT_DIR / filename
    url = f"{DOWNLOAD_BASE}/{filename}"

    try:
        if args.audit_only:
            download_info = {
                "downloaded": False,
                "bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
            }
        else:
            download_info = download_file(url, destination, force=args.force)

        audit = audit_jsonl(destination)
        update_manifest(
            part=args.part,
            path=destination,
            download_info=download_info,
            audit=audit,
        )
    except (OSError, UnicodeError, ValueError, RuntimeError, URLError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    print("BamboAI V2 | ممیزی پایلوت Digiato")
    print(f"فایل: {destination}")
    print(f"دریافت جدید: {'بله' if download_info['downloaded'] else 'خیر (فایل موجود)'}")
    print(f"حجم: {download_info['bytes']:,} bytes")
    print(f"SHA-256: {download_info['sha256']}")
    print(f"رکوردهای ورودی: {audit['records_total']:,}")
    print(f"رکوردهای معتبر: {audit['records_valid']:,}")
    print(f"JSON نامعتبر: {audit['invalid_json_lines']:,}")
    print(f"رکورد تکراری: {audit['duplicate_text_records_after_first']:,}")
    print(f"نسبت نویسه‌های فارسی در حروف: {audit['persian_character_ratio']:.2%}")
    print(f"میانه طول مقاله: {audit['median_article_characters']:,}")
    print(f"تعداد موضوع‌ها: {audit['unique_topics']}")
    print(f"تگ HTML باقی‌مانده: {audit['html_tag_occurrences_in_text']:,}")
    print(f"نشانه‌های boilerplate: {audit['boilerplate_marker_occurrences']:,}")
    print(f"گزارش ممیزی در manifest ذخیره شد: {MANIFEST_PATH}")
    print("این فایل هنوز وارد آموزش نمی‌شود؛ ابتدا نمونه‌ها و مجوز بررسی می‌شوند.")


if __name__ == "__main__":
    main()
