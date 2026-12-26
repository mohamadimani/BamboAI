"""Prepare the Digiato V2 pilot shard for Persian language-model pretraining."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset import normalize_persian


ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = (
    ROOT / "datasets" / "raw_v2" / "fa" / "pretraining" / "digiato"
    / "digiato_persian_pretraining_articles_0001.jsonl"
)
OUTPUT_DIR = ROOT / "datasets" / "processed_v2" / "fa" / "pretraining"

DATASET_ID = "AIgenius1/digiato-persian-pretraining-dataset"
LICENSE = "CC-BY-NC-SA-4.0"
ATTRIBUTION = "Digiato (digiato.com); dataset prepared by AIgenius1"
MIN_ARTICLE_CHARACTERS = 160
HTML_RE = re.compile(r"<\s*/?\s*[a-zA-Z][^>]*>")
URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
NAVIGATION_LINE_RE = re.compile(
    r"^\s*(?:بیشتر\s+بخوانید|همچنین\s+بخوانید|مطالب\s+مرتبط)"
    r"\s*(?::|：|$).*$",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_article_text(value: str) -> str:
    """Apply conservative cleanup; preserve normal prose and inline wording."""
    text = html.unescape(value)
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    kept_lines = [
        line for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if not NAVIGATION_LINE_RE.match(line)
    ]
    text = normalize_persian("\n".join(kept_lines))
    # A navigation marker can be present as a standalone paragraph.
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip() and not NAVIGATION_LINE_RE.match(paragraph.strip())
    ]
    return "\n\n".join(paragraphs).strip()


def _split_by_topic(
    records: list[dict[str, str]],
    validation_ratio: float,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not 0.05 <= validation_ratio <= 0.3:
        raise ValueError("validation_ratio must be between 0.05 and 0.3.")

    buckets: dict[str, list[dict[str, str]]] = {}
    for record in records:
        buckets.setdefault(record["topic"], []).append(record)

    rng = random.Random(seed)
    train: list[dict[str, str]] = []
    validation: list[dict[str, str]] = []
    for topic in sorted(buckets):
        group = list(buckets[topic])
        rng.shuffle(group)
        val_count = 0 if len(group) < 2 else max(1, round(len(group) * validation_ratio))
        val_count = min(val_count, max(0, len(group) - 1))
        validation.extend(group[:val_count])
        train.extend(group[val_count:])

    rng.shuffle(train)
    rng.shuffle(validation)
    if not train or not validation:
        raise ValueError("The corpus is too small to create non-empty train/validation splits.")
    return train, validation


def _render_document(record: dict[str, str]) -> str:
    title = record["title"].strip()
    text = record["text"].strip()
    if title and not text.startswith(title):
        return f"{title}\n\n{text}"
    return text


def _write_text(path: Path, records: list[dict[str, str]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    content = "\n\n".join(_render_document(record) for record in records).strip()
    temporary.write_text(content + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, records: list[dict[str, str]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def prepare_pretraining_corpus(
    source_path: str | Path = RAW_PATH,
    output_dir: str | Path = OUTPUT_DIR,
    *,
    validation_ratio: float = 0.1,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    source = Path(source_path)
    destination = Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Digiato raw shard not found: {source}")

    names = (
        "train.txt",
        "validation.txt",
        "train.jsonl",
        "validation.jsonl",
        "stats.json",
    )
    existing = [destination / name for name in names if (destination / name).exists()]
    if existing and not force:
        raise FileExistsError(
            "Processed Digiato V2 files already exist. Use --force to replace them."
        )

    records: list[dict[str, str]] = []
    seen: set[str] = set()
    invalid_json = 0
    invalid_schema = 0
    too_short = 0
    duplicates = 0
    total = 0

    with source.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                invalid_json += 1
                continue

            if not isinstance(row, dict):
                invalid_schema += 1
                continue
            title = row.get("title")
            raw_text = row.get("text")
            topic = row.get("topic")
            article_url = row.get("article_url")
            if not all(
                isinstance(value, str)
                for value in (title, raw_text, topic, article_url)
            ):
                invalid_schema += 1
                continue

            cleaned = clean_article_text(raw_text)
            clean_title = normalize_persian(title).strip()
            if len(cleaned) < MIN_ARTICLE_CHARACTERS:
                too_short += 1
                continue

            digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            records.append(
                {
                    "title": clean_title,
                    "topic": topic.strip() or "(نامشخص)",
                    "article_url": article_url.strip(),
                    "text": cleaned,
                }
            )

    if len(records) < 2:
        raise ValueError("Fewer than two usable articles remain after conservative cleanup.")

    train, validation = _split_by_topic(records, validation_ratio, seed)
    destination.mkdir(parents=True, exist_ok=True)

    _write_text(destination / "train.txt", train)
    _write_text(destination / "validation.txt", validation)
    _write_jsonl(destination / "train.jsonl", train)
    _write_jsonl(destination / "validation.jsonl", validation)

    topic_counts = Counter(record["topic"] for record in records)
    lengths = [len(record["text"]) for record in records]
    train_characters = sum(len(_render_document(record)) for record in train)
    validation_characters = sum(len(_render_document(record)) for record in validation)
    report: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": DATASET_ID,
        "source_license": LICENSE,
        "attribution": ATTRIBUTION,
        "commercial_use": "not permitted under declared CC BY-NC-SA 4.0 terms",
        "source_file": source.name,
        "source_sha256": sha256_file(source),
        "raw_source_modified": False,
        "records_total": total,
        "records_usable": len(records),
        "invalid_json": invalid_json,
        "invalid_schema": invalid_schema,
        "articles_under_minimum_length": too_short,
        "duplicate_texts": duplicates,
        "min_article_characters": min(lengths),
        "median_article_characters": statistics.median(lengths),
        "mean_article_characters": round(statistics.mean(lengths), 1),
        "max_article_characters": max(lengths),
        "unique_topics": len(topic_counts),
        "topic_counts": dict(sorted(topic_counts.items())),
        "train_documents": len(train),
        "validation_documents": len(validation),
        "train_characters": train_characters,
        "validation_characters": validation_characters,
        "validation_ratio_target": validation_ratio,
        "split_seed": seed,
        "train_text_sha256": sha256_file(destination / "train.txt"),
        "validation_text_sha256": sha256_file(destination / "validation.txt"),
    }
    stats_path = destination / "stats.json"
    temporary_stats = stats_path.with_name(stats_path.name + ".tmp")
    temporary_stats.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_stats.replace(stats_path)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Prepare the non-Wikipedia Digiato V2 pretraining pilot."
    )
    parser.add_argument("--source", type=Path, default=RAW_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    try:
        report = prepare_pretraining_corpus(
            args.source,
            args.output_dir,
            validation_ratio=args.validation_ratio,
            seed=args.seed,
            force=args.force,
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    print("BamboAI V2 | آماده‌سازی پایلوت پیش‌آموزش فارسی")
    print(f"مقاله‌های ورودی: {report['records_total']:,}")
    print(f"مقاله‌های قابل استفاده: {report['records_usable']:,}")
    print(f"تکراری: {report['duplicate_texts']:,}")
    print(f"کوتاه‌تر از حداقل طول: {report['articles_under_minimum_length']:,}")
    print(f"موضوع‌ها: {report['unique_topics']}")
    print(f"اسناد آموزش: {report['train_documents']:,}")
    print(f"اسناد اعتبارسنجی: {report['validation_documents']:,}")
    print(f"کاراکترهای آموزش: {report['train_characters']:,}")
    print(f"کاراکترهای اعتبارسنجی: {report['validation_characters']:,}")
    print(f"گزارش: {args.output_dir / 'stats.json'}")
    print("فایل خام Digiato تغییری نکرده است.")


if __name__ == "__main__":
    main()
