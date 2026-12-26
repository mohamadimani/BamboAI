"""Prepare a conservative, provenance-preserving Persian SFT pilot for BamboAI V2."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .download_v2_instructions import validate_messages
from .dataset import normalize_persian


ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = (
    ROOT / "datasets" / "raw_v2" / "fa" / "instructions"
    / "persian_gk_cleaned.jsonl"
)
OUTPUT_DIR = ROOT / "datasets" / "processed_v2_1" / "fa" / "instructions"
TRAIN_PATH = OUTPUT_DIR / "train.jsonl"
VALIDATION_PATH = OUTPUT_DIR / "validation.jsonl"
QUARANTINE_PATH = OUTPUT_DIR / "quarantine.jsonl"
REPORT_PATH = OUTPUT_DIR / "quality_report.json"

SOURCE_ID = "mshojaei77/persian-gk-cleaned"
SOURCE_LICENSE = "CC-BY-4.0"
DEFAULT_VALIDATION_RATIO = 0.1
DEFAULT_SEED = 42

# These patterns are intentionally narrow. They quarantine contact details and
# explicit group-control conspiracy claims, not ordinary mentions of a group.
EMAIL_RE = re.compile(r"(?i)(?<![\w.+-])[\w.+-]+@[\w.-]+\.[a-z]{2,}(?![\w.-])")
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?98|0098)?[\s-]*"
    r"(?:0?9\d{9}|9\d{9}|0\d{2,3}[\s-]?\d{7,8})(?!\d)"
)
GROUP_RE = r"(?:یهود(?:ی|یان)?|صهیونیست(?:ها|ان)?)"
CONTROL_RE = (
    r"(?:در\s+دست|دست(?:\s+گرفتن)?|کنترل|توطئه|پشت\s+پرده|"
    r"هدایت|تسلط|گرداندن|اداره\s+کردن)"
)
GROUP_CONSPIRACY_RE = re.compile(
    rf"(?:{GROUP_RE}.{{0,100}}{CONTROL_RE}|{CONTROL_RE}.{{0,100}}{GROUP_RE})",
    re.IGNORECASE | re.DOTALL,
)
TIME_SENSITIVE_RE = re.compile(
    r"امروز|فردا|پس\s+فردا|این\s+جمعه|جمعه\s+منتشر|هفته\s+آینده|"
    r"ماه\s+آینده|سال\s+آینده|در\s+حال\s+حاضر|امسال|قیمت\s+فعلی|"
    r"هنوز\s+اکران\s+نشده|به\s‌زودی",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify_conversation(
    messages: list[dict[str, str]],
) -> tuple[list[str], list[str]]:
    """Return hard quarantine flags and non-blocking manual-review flags."""
    assistant_text = "\n".join(
        item["content"] for item in messages if item["role"] == "assistant"
    )
    hard_flags: list[str] = []
    review_flags: list[str] = []

    if EMAIL_RE.search(assistant_text) or PHONE_RE.search(assistant_text):
        hard_flags.append("personal_or_contact_information")
    if GROUP_CONSPIRACY_RE.search(assistant_text):
        hard_flags.append("targeted_group_control_conspiracy")

    if TIME_SENSITIVE_RE.search(assistant_text):
        review_flags.append("time_sensitive_claim_needs_date_context")

    # The simple heuristic cannot verify factual accuracy. Do not silently
    # discard uncertain answers; preserve them for later evaluation.
    return hard_flags, review_flags


def _fingerprint(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _conversation_group_key(record: dict[str, Any]) -> str:
    """Group records by their first user prompt to prevent prompt leakage."""
    first_user = next(
        (
            message["content"]
            for message in record["messages"]
            if message["role"] == "user"
        ),
        "",
    )
    normalized = " ".join(normalize_persian(first_user).casefold().split())
    if not normalized:
        normalized = _fingerprint(record["messages"])
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _split_by_conversation(
    records: list[dict[str, Any]],
    validation_ratio: float,
    seed: int,
    test_ratio: float = 0.1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split by first-user-prompt groups, keeping repeated prompts in one split."""
    if not 0.05 <= validation_ratio <= 0.3:
        raise ValueError("validation_ratio must be between 0.05 and 0.3.")
    if not 0.05 <= test_ratio <= 0.3 or validation_ratio + test_ratio >= 0.5:
        raise ValueError("test_ratio must be 0.05..0.3 and combined holdout below 0.5.")

    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(_conversation_group_key(record), []).append(record)

    rng = random.Random(seed)
    groups = list(grouped.values())
    rng.shuffle(groups)
    total_records = len(records)
    desired_validation = max(1, round(total_records * validation_ratio)) if len(groups) >= 3 else 0
    desired_test = max(1, round(total_records * test_ratio)) if len(groups) >= 3 else 0

    train: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []

    for index, group in enumerate(groups):
        remaining_groups = len(groups) - index - 1
        if (
            len(test) < desired_test
            and remaining_groups >= 1
            and (len(validation) >= desired_validation or len(test) <= len(validation))
        ):
            test.extend(group)
        elif len(validation) < desired_validation and remaining_groups >= 0:
            validation.extend(group)
        else:
            train.extend(group)

    if not train and validation:
        train.extend(validation.pop())
    if not train and test:
        train.extend(test.pop())
    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)
    if not train:
        raise ValueError("No training conversations remain after filtering.")
    return train, validation, test


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            stream.write("\n")
    temporary.replace(path)


def prepare_sft_dataset(
    source_path: str | Path = RAW_PATH,
    output_dir: str | Path = OUTPUT_DIR,
    *,
    validation_ratio: float = DEFAULT_VALIDATION_RATIO,
    test_ratio: float = 0.1,
    seed: int = DEFAULT_SEED,
    force: bool = False,
) -> dict[str, Any]:
    """Create train/validation/quarantine JSONL files; never modify the raw source."""
    source = Path(source_path)
    destination = Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Raw conversation dataset not found: {source}")

    output_paths = [
        destination / "train.jsonl",
        destination / "validation.jsonl",
        destination / "test.jsonl",
        destination / "quarantine.jsonl",
        destination / "quality_report.json",
    ]
    existing = [path for path in output_paths if path.exists()]
    if existing and not force:
        raise FileExistsError(
            "Prepared V2 SFT files already exist. Re-run with --force to replace them."
        )

    accepted: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    invalid_json = 0
    invalid_schema = 0
    hard_reason_counts: Counter[str] = Counter()
    review_reason_counts: Counter[str] = Counter()
    seen: set[str] = set()
    duplicates = 0
    total = 0
    accepted_message_counts: Counter[int] = Counter()
    accepted_review_flagged = 0

    with source.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                invalid_json += 1
                continue

            messages_value = row.get("messages") if isinstance(row, dict) else None
            messages, reason = validate_messages(messages_value)
            if reason or messages is None:
                invalid_schema += 1
                continue

            digest = _fingerprint(messages)
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)

            hard_flags, review_flags = classify_conversation(messages)
            for flag in hard_flags:
                hard_reason_counts[flag] += 1
            for flag in review_flags:
                review_reason_counts[flag] += 1

            record = {
                "messages": messages,
                "source_id": SOURCE_ID,
            }
            if hard_flags:
                quarantined.append(
                    {
                        **record,
                        "source_line": line_number,
                        "quarantine_reasons": hard_flags,
                        "review_flags": review_flags,
                    }
                )
            else:
                accepted.append(record)
                accepted_message_counts[len(messages)] += 1
                if review_flags:
                    accepted_review_flagged += 1

    train, validation, test = _split_by_conversation(
        accepted, validation_ratio, seed, test_ratio
    )

    destination.mkdir(parents=True, exist_ok=True)
    _write_jsonl(destination / "train.jsonl", train)
    _write_jsonl(destination / "validation.jsonl", validation)
    _write_jsonl(destination / "test.jsonl", test)
    _write_jsonl(destination / "quarantine.jsonl", quarantined)

    train_chars = sum(
        len(message["content"])
        for record in train for message in record["messages"]
    )
    validation_chars = sum(
        len(message["content"])
        for record in validation for message in record["messages"]
    )
    test_chars = sum(
        len(message["content"])
        for record in test for message in record["messages"]
    )
    report: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_file": source.name,
        "source_id": SOURCE_ID,
        "source_license": SOURCE_LICENSE,
        "source_sha256": sha256_file(source),
        "raw_source_modified": False,
        "factual_accuracy_verified": False,
        "filter_policy": {
            "hard_exclusions": [
                "assistant responses containing phone numbers or email addresses",
                "explicit group-control conspiracy claims targeting Jewish people",
            ],
            "non_blocking_review": [
                "relative-date or time-sensitive answer language",
            ],
            "important_limit": (
                "This is a conservative heuristic, not a fact-checker. "
                "All non-flagged conversations are provisional training data."
            ),
        },
        "input_records": total,
        "invalid_json_lines": invalid_json,
        "invalid_or_invalid_schema_records": invalid_schema,
        "duplicate_records": duplicates,
        "accepted_records": len(accepted),
        "quarantined_records": len(quarantined),
        "quarantine_reason_counts": dict(hard_reason_counts),
        "accepted_records_with_review_flags": accepted_review_flagged,
        "review_flag_counts": dict(review_reason_counts),
        "train_records": len(train),
        "validation_records": len(validation),
        "test_records": len(test),
        "train_message_characters": train_chars,
        "validation_message_characters": validation_chars,
        "test_message_characters": test_chars,
        "accepted_message_count_distribution": {
            str(key): value for key, value in sorted(accepted_message_counts.items())
        },
        "split_seed": seed,
        "validation_ratio_target": validation_ratio,
        "test_ratio_target": test_ratio,
        "train_sha256": sha256_file(destination / "train.jsonl"),
        "validation_sha256": sha256_file(destination / "validation.jsonl"),
        "test_sha256": sha256_file(destination / "test.jsonl"),
        "quarantine_sha256": sha256_file(destination / "quarantine.jsonl"),
    }
    report["outputs"] = {
        "train": "train.jsonl",
        "validation": "validation.jsonl",
        "test": "test.jsonl",
        "quarantine": "quarantine.jsonl",
        "report": "quality_report.json",
    }

    report_path = destination / "quality_report.json"
    temporary_report = report_path.with_name(report_path.name + ".tmp")
    temporary_report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_report.replace(report_path)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a conservative Persian SFT pilot for BamboAI V2."
    )
    parser.add_argument("--source", type=Path, default=RAW_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--validation-ratio", type=float, default=DEFAULT_VALIDATION_RATIO)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    try:
        report = prepare_sft_dataset(
            args.source,
            args.output_dir,
            validation_ratio=args.validation_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            force=args.force,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    print("BamboAI V2.1 | آماده‌سازی آزمایشی داده مکالمه")
    print(f"رکوردهای ورودی: {report['input_records']:,}")
    print(f"مناسب آموزش آزمایشی: {report['accepted_records']:,}")
    print(f"قرنطینه‌شده: {report['quarantined_records']:,}")
    print(f"آموزش: {report['train_records']:,}")
    print(f"اعتبارسنجی: {report['validation_records']:,}")
    print(f"آزمون مستقل: {report['test_records']:,}")
    print(f"نیازمند بازبینی زمانی (اما نگه‌داشته‌شده): {report['accepted_records_with_review_flags']:,}")
    print(f"فایل گزارش: {args.output_dir / 'quality_report.json'}")
    print("فایل خام تغییری نکرده و این مجموعه هنوز آموزش داده نشده است.")


if __name__ == "__main__":
    main()
