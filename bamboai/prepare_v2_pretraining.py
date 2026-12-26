"""Prepare an isolated V2.1 Persian pretraining corpus with EOS and three splits."""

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
OUTPUT_DIR = ROOT / "datasets" / "processed_v2_1" / "fa" / "pretraining"

DATASET_ID = "AIgenius1/digiato-persian-pretraining-dataset"
LICENSE = "CC-BY-NC-SA-4.0"
ATTRIBUTION = "Digiato (digiato.com); dataset prepared by AIgenius1"
MIN_ARTICLE_CHARACTERS = 160
EOS_MARKER = "<eos>"
HTML_RE = re.compile(r"<\s*/?\s*[a-zA-Z][^>]*>")
URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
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
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip() and not NAVIGATION_LINE_RE.match(paragraph.strip())
    ]
    return "\n\n".join(paragraphs).strip()


def _simhash(text: str) -> tuple[int, int] | None:
    """Create a conservative 32-bit SimHash from sampled word trigrams."""
    words = WORD_RE.findall(normalize_persian(text).lower())
    if len(words) < 60:
        return None
    stride = max(1, (len(words) - 2) // 64)
    shingles = [
        " ".join(words[index:index + 3])
        for index in range(0, len(words) - 2, stride)
    ][:80]
    votes = [0] * 32
    for shingle in shingles:
        value = int.from_bytes(
            hashlib.blake2s(shingle.encode("utf-8"), digest_size=4).digest(),
            "big",
        )
        for bit in range(32):
            votes[bit] += 1 if value & (1 << bit) else -1
    signature = sum(1 << bit for bit, vote in enumerate(votes) if vote >= 0)
    return signature, len(words)


def _remove_near_duplicates(
    records: list[dict[str, str]],
    *,
    max_hamming_distance: int = 3,
) -> tuple[list[dict[str, str]], int]:
    """Drop conservative near-duplicate candidates before creating data splits."""
    buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
    kept: list[dict[str, str]] = []
    removed = 0

    for record in records:
        fingerprint = _simhash(record["text"])
        if fingerprint is None:
            kept.append(record)
            continue
        signature, word_count = fingerprint
        candidates: set[tuple[int, int]] = set()
        for band in range(4):
            value = (signature >> (band * 8)) & 0xFF
            candidates.update(buckets.get((band, value), []))

        duplicate = False
        for previous_signature, previous_words in candidates:
            length_ratio = min(word_count, previous_words) / max(
                word_count, previous_words
            )
            if length_ratio < 0.75:
                continue
            distance = (signature ^ previous_signature).bit_count()
            if distance <= max_hamming_distance:
                duplicate = True
                break

        if duplicate:
            removed += 1
            continue

        kept_index = len(kept)
        kept.append(record)
        for band in range(4):
            value = (signature >> (band * 8)) & 0xFF
            buckets.setdefault((band, value), []).append((signature, word_count))

    return kept, removed


def _split_by_topic(
    records: list[dict[str, str]],
    validation_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Split whole articles by topic into deterministic train/validation/test sets."""
    if not 0.05 <= validation_ratio <= 0.3:
        raise ValueError("validation_ratio must be between 0.05 and 0.3.")
    if not 0.05 <= test_ratio <= 0.3 or validation_ratio + test_ratio >= 0.5:
        raise ValueError("test_ratio must be 0.05..0.3 and combined holdout below 0.5.")

    buckets: dict[str, list[dict[str, str]]] = {}
    for record in records:
        buckets.setdefault(record["topic"], []).append(record)

    rng = random.Random(seed)
    train: list[dict[str, str]] = []
    validation: list[dict[str, str]] = []
    test: list[dict[str, str]] = []
    for topic in sorted(buckets):
        group = list(buckets[topic])
        rng.shuffle(group)
        count = len(group)
        if count >= 3:
            test_count = max(1, round(count * test_ratio))
            validation_count = max(1, round(count * validation_ratio))
            while test_count + validation_count >= count:
                if validation_count >= test_count and validation_count > 1:
                    validation_count -= 1
                elif test_count > 1:
                    test_count -= 1
                else:
                    break
        elif count == 2:
            validation_count, test_count = 1, 0
        else:
            validation_count, test_count = 0, 0

        test.extend(group[:test_count])
        validation.extend(group[test_count:test_count + validation_count])
        train.extend(group[test_count + validation_count:])

    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)
    if not train or not validation or not test:
        raise ValueError(
            "The corpus needs enough records/topics to create non-empty train, "
            "validation and test splits."
        )
    return train, validation, test


def _render_document(record: dict[str, str]) -> str:
    title = record["title"].strip()
    text = record["text"].strip()
    if title and not text.startswith(title):
        return f"{title}\n\n{text}"
    return text


def _write_text(path: Path, records: list[dict[str, str]]) -> None:
    """Write an explicit EOS marker after each source article."""
    temporary = path.with_name(path.name + ".tmp")
    content = f"\n\n{EOS_MARKER}\n\n".join(
        _render_document(record) for record in records
    ).strip()
    temporary.write_text(content + f"\n{EOS_MARKER}\n", encoding="utf-8")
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
    test_ratio: float = 0.1,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    source = Path(source_path)
    destination = Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Digiato raw shard not found: {source}")

    names = (
        "train.txt", "validation.txt", "test.txt",
        "train.jsonl", "validation.jsonl", "test.jsonl", "stats.json",
    )
    existing = [destination / name for name in names if (destination / name).exists()]
    if existing and not force:
        raise FileExistsError(
            f"Processed V2.1 data already exists in {destination}. "
            "Use --force only after preserving any run you need."
        )

    records: list[dict[str, str]] = []
    seen: set[str] = set()
    invalid_json = invalid_schema = too_short = duplicates = total = 0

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

            title, raw_text, topic, article_url = (
                row.get("title"), row.get("text"), row.get("topic"), row.get("article_url")
            )
            if not all(isinstance(value, str) for value in (title, raw_text, topic, article_url)):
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
            records.append({
                "title": clean_title,
                "topic": topic.strip() or "(نامشخص)",
                "article_url": article_url.strip(),
                "text": cleaned,
            })

    if len(records) < 3:
        raise ValueError("Fewer than three usable articles remain after cleanup.")

    records, near_duplicates = _remove_near_duplicates(records)
    if len(records) < 3:
        raise ValueError("Near-duplicate filtering left fewer than three articles.")

    train, validation, test = _split_by_topic(
        records, validation_ratio, test_ratio, seed
    )
    destination.mkdir(parents=True, exist_ok=True)
    split_records = {
        "train": train, "validation": validation, "test": test,
    }
    for split_name, split in split_records.items():
        _write_text(destination / f"{split_name}.txt", split)
        _write_jsonl(destination / f"{split_name}.jsonl", split)

    topic_counts = Counter(record["topic"] for record in records)
    lengths = [len(record["text"]) for record in records]
    split_chars = {
        name: sum(len(_render_document(record)) for record in split)
        for name, split in split_records.items()
    }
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
        "records_usable_before_near_dedup": len(records) + near_duplicates,
        "records_usable": len(records),
        "invalid_json": invalid_json,
        "invalid_schema": invalid_schema,
        "articles_under_minimum_length": too_short,
        "duplicate_texts": duplicates,
        "near_duplicate_texts_removed": near_duplicates,
        "min_article_characters": min(lengths),
        "median_article_characters": statistics.median(lengths),
        "mean_article_characters": round(statistics.mean(lengths), 1),
        "max_article_characters": max(lengths),
        "unique_topics": len(topic_counts),
        "topic_counts": dict(sorted(topic_counts.items())),
        "train_documents": len(train),
        "validation_documents": len(validation),
        "test_documents": len(test),
        "train_characters": split_chars["train"],
        "validation_characters": split_chars["validation"],
        "test_characters": split_chars["test"],
        "eos_marker": EOS_MARKER,
        "validation_ratio_target": validation_ratio,
        "test_ratio_target": test_ratio,
        "split_seed": seed,
        "split_sha256": {
            name: sha256_file(destination / f"{name}.txt")
            for name in split_records
        },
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
        description="Prepare the V2.1 non-Wikipedia Digiato pretraining corpus."
    )
    parser.add_argument("--source", type=Path, default=RAW_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    try:
        report = prepare_pretraining_corpus(
            args.source, args.output_dir,
            validation_ratio=args.validation_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            force=args.force,
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    print("BamboAI V2.1 | آماده‌سازی پایلوت پیش‌آموزش فارسی")
    print(f"مقاله‌های ورودی: {report['records_total']:,}")
    print(f"قابل استفاده: {report['records_usable']:,}")
    print(f"تکراری دقیق: {report['duplicate_texts']:,}")
    print(f"تکراری نزدیک حذف‌شده: {report['near_duplicate_texts_removed']:,}")
    print(f"Train: {report['train_documents']:,}")
    print(f"Validation: {report['validation_documents']:,}")
    print(f"Test: {report['test_documents']:,}")
    print(f"گزارش: {args.output_dir / 'stats.json'}")
    print("فایل خام و داده‌های پردازش‌شده V2 قبلی تغییر نکردند.")


if __name__ == "__main__":
    main()
