"""Download and validate a Persian ChatML instruction dataset for BamboAI V2."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from email.utils import parsedate_to_datetime
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "datasets" / "raw_v2" / "fa" / "instructions"
OUTPUT_PATH = OUTPUT_DIR / "persian_gk_cleaned.jsonl"
REPORT_PATH = OUTPUT_DIR / "persian_gk_cleaned.audit.json"
MANIFEST_PATH = ROOT / "datasets" / "manifests" / "v2_sources.json"

DATASET_ID = "mshojaei77/persian-gk-cleaned"
DATASET_CARD_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
LICENSE = "CC-BY-4.0"
ATTRIBUTION = "mshojaei77 and contributors; persian-gk dataset"
API_ROOT = "https://datasets-server.huggingface.co"
PAGE_SIZE = 100
PAGE_DELAY_SECONDS = 1.5
MAX_RECORDS = 20_000
PERSIAN_RE = re.compile(r"[\u0600-\u06ff]")


def _get_json(url: str, *, retries: int = 8) -> dict[str, Any]:
    """Fetch a Hugging Face dataset-server JSON response with rate-limit-aware retries."""
    request = Request(
        url,
        headers={"User-Agent": "BamboAI-V2-chat-auditor/1.0", "Accept": "application/json"},
    )
    last_error: Exception | None = None

    for attempt in range(retries):
        try:
            with urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict):
                raise RuntimeError("Dataset server returned a non-object JSON response.")
            return payload
        except HTTPError as exc:
            last_error = exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt + 1 == retries:
                break

            # Respect Retry-After whether the server sends seconds or an HTTP date.
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            delay = min(180, 5 * (2 ** attempt))
            if retry_after:
                try:
                    delay = max(1, int(float(retry_after)))
                except ValueError:
                    try:
                        retry_at = parsedate_to_datetime(retry_after)
                        if retry_at.tzinfo is None:
                            retry_at = retry_at.replace(tzinfo=timezone.utc)
                        delay = max(
                            1,
                            int((retry_at - datetime.now(timezone.utc)).total_seconds()),
                        )
                    except (TypeError, ValueError, OverflowError):
                        pass
            delay = min(180, delay)
        except (URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            last_error = exc
            if attempt + 1 == retries:
                break
            delay = min(180, 2 ** (attempt + 1))
        time.sleep(delay)

    raise RuntimeError(f"Could not retrieve dataset-server response after {retries} attempts: {last_error}") from last_error


def _find_train_config() -> str:
    """Discover the dataset's train split and its config instead of guessing."""
    query = urlencode({"dataset": DATASET_ID})
    payload = _get_json(f"{API_ROOT}/splits?{query}")
    splits = payload.get("splits")
    if not isinstance(splits, list):
        raise RuntimeError("Dataset server did not return a splits list.")

    candidates = [
        item for item in splits
        if isinstance(item, dict) and item.get("split") == "train"
    ]
    if len(candidates) != 1 or not isinstance(candidates[0].get("config"), str):
        raise RuntimeError(
            "Expected exactly one discoverable train split for the Persian chat dataset."
        )
    return candidates[0]["config"]


def validate_messages(value: Any) -> tuple[list[dict[str, str]] | None, str | None]:
    """Validate a single ChatML conversation and return a normalized copy."""
    if not isinstance(value, list) or not 2 <= len(value) <= 10 or len(value) % 2:
        return None, "invalid_message_count"

    normalized: list[dict[str, str]] = []
    total_letters = 0
    persian_letters = 0

    for index, message in enumerate(value):
        if not isinstance(message, dict):
            return None, "invalid_message"
        expected_role = "user" if index % 2 == 0 else "assistant"
        role = message.get("role")
        text = message.get("content")
        if role != expected_role:
            return None, "invalid_role_order"
        if not isinstance(text, str) or not text.strip():
            return None, "empty_or_invalid_content"

        text = text.strip()
        letters = [char for char in text if char.isalpha()]
        total_letters += len(letters)
        persian_letters += sum(bool(PERSIAN_RE.fullmatch(char)) for char in letters)
        normalized.append({"role": role, "content": text})

    if total_letters == 0 or persian_letters / total_letters < 0.35:
        return None, "insufficient_persian"

    return normalized, None


def audit_conversations(path: str | Path) -> dict[str, Any]:
    """Audit the downloaded JSONL without changing it."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    total = 0
    invalid_json = 0
    rejection_reasons: Counter[str] = Counter()
    duplicates = 0
    valid = 0
    turns: Counter[int] = Counter()
    seen: set[str] = set()
    chars = 0
    persian_chars = 0
    letter_chars = 0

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

            messages = row.get("messages") if isinstance(row, dict) else None
            clean, reason = validate_messages(messages)
            if reason:
                rejection_reasons[reason] += 1
                continue

            assert clean is not None
            fingerprint = json.dumps(
                clean, ensure_ascii=False, separators=(",", ":")
            )
            digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)

            valid += 1
            turns[len(clean)] += 1
            for message in clean:
                text = message["content"]
                chars += len(text)
                letters = [char for char in text if char.isalpha()]
                letter_chars += len(letters)
                persian_chars += sum(
                    bool(PERSIAN_RE.fullmatch(char)) for char in letters
                )

    return {
        "file": source.name,
        "conversations_total": total,
        "conversations_valid_unique": valid,
        "invalid_json_lines": invalid_json,
        "duplicate_conversations_after_first": duplicates,
        "rejected_by_reason": dict(rejection_reasons),
        "message_count_distribution": {
            str(key): value for key, value in sorted(turns.items())
        },
        "total_message_characters": chars,
        "persian_character_ratio": round(
            persian_chars / max(1, letter_chars), 4
        ),
    }


def _update_manifest(report: dict[str, Any], config: str, split: str, sha256: str) -> None:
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
        local_path = OUTPUT_PATH.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        local_path = OUTPUT_PATH.resolve().as_posix()

    entry = {
        "source_id": "persian_gk_cleaned",
        "dataset_id": DATASET_ID,
        "dataset_card_url": DATASET_CARD_URL,
        "license": LICENSE,
        "attribution": ATTRIBUTION,
        "split_config": config,
        "split": split,
        "local_path": local_path,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "bytes": OUTPUT_PATH.stat().st_size,
        "sha256": sha256,
        "audit": report,
    }
    sources = [
        item for item in payload["sources"]
        if not (
            isinstance(item, dict)
            and item.get("source_id") == "persian_gk_cleaned"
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


def download_conversations(*, limit: int | None = None, force: bool = False) -> dict[str, Any]:
    """Download and validate the clean public train split as one JSONL file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT_PATH.exists() and not force:
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. Use --audit-only or --force."
        )

    config = _find_train_config()
    base_params = {"dataset": DATASET_ID, "config": config, "split": "train"}
    first_query = urlencode({**base_params, "offset": 0, "length": PAGE_SIZE})
    first_page = _get_json(f"{API_ROOT}/rows?{first_query}")
    total_rows = int(first_page.get("num_rows_total", 0))
    if total_rows < 1:
        raise RuntimeError("The discovered train split is empty.")

    requested = min(total_rows, limit if limit is not None else total_rows)
    if requested < 1 or requested > MAX_RECORDS:
        raise ValueError(f"limit must be between 1 and {MAX_RECORDS:,}.")

    temporary = OUTPUT_PATH.with_name(OUTPUT_PATH.name + ".part")
    temporary.unlink(missing_ok=True)
    written = 0
    invalid_rows = 0
    seen: set[str] = set()
    first_page_rows = first_page.get("rows", [])

    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as output:
            offset = 0
            while offset < requested:
                length = min(PAGE_SIZE, requested - offset)
                if offset == 0:
                    page = first_page
                else:
                    query = urlencode(
                        {**base_params, "offset": offset, "length": length}
                    )
                    page = _get_json(f"{API_ROOT}/rows?{query}")
                rows = page.get("rows")
                if not isinstance(rows, list) or not rows:
                    raise RuntimeError(f"Dataset server returned no rows at offset {offset}.")

                for wrapped in rows:
                    if written + invalid_rows >= requested:
                        break
                    row = wrapped.get("row") if isinstance(wrapped, dict) else None
                    messages = row.get("messages") if isinstance(row, dict) else None
                    clean, reason = validate_messages(messages)
                    if reason:
                        invalid_rows += 1
                        continue

                    assert clean is not None
                    fingerprint = json.dumps(
                        clean, ensure_ascii=False, separators=(",", ":")
                    )
                    digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
                    if digest in seen:
                        invalid_rows += 1
                        continue
                    seen.add(digest)

                    output.write(
                        json.dumps(
                            {"messages": clean},
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    written += 1

                offset += len(rows)
                print(
                    f"دریافت و اعتبارسنجی: {min(offset, requested):,}/{requested:,} "
                    f"| معتبر یکتا: {written:,} | ردشده/تکراری: {invalid_rows:,}",
                    flush=True,
                )
                if offset < requested:
                    time.sleep(PAGE_DELAY_SECONDS)

            output.flush()

        temporary.replace(OUTPUT_PATH)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    report = audit_conversations(OUTPUT_PATH)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(OUTPUT_PATH.read_bytes()).hexdigest()
    _update_manifest(report, config, "train", digest)
    return {
        "total_rows_available": total_rows,
        "requested_rows": requested,
        "written_unique": written,
        "invalid_or_duplicate": invalid_rows,
        "config": config,
        "report": report,
        "sha256": digest,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Download and audit the non-Wikipedia Persian ChatML V2 pilot."
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args(argv)

    if args.limit is not None and not 1 <= args.limit <= MAX_RECORDS:
        parser.error(f"--limit must be between 1 and {MAX_RECORDS:,}.")

    try:
        if args.audit_only:
            report = audit_conversations(OUTPUT_PATH)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return

        result = download_conversations(limit=args.limit, force=args.force)
    except (OSError, UnicodeError, ValueError, RuntimeError, URLError) as exc:
        parser.error(str(exc))

    print("\nBamboAI V2 | ممیزی مجموعه مکالمه فارسی")
    print(f"کل ردیف‌های منبع: {result['total_rows_available']:,}")
    print(f"ردیف‌های درخواستی: {result['requested_rows']:,}")
    print(f"مکالمه‌های معتبر و یکتا: {result['written_unique']:,}")
    print(f"ردشده یا تکراری: {result['invalid_or_duplicate']:,}")
    print(f"SHA-256: {result['sha256']}")
    print(f"فایل خام: {OUTPUT_PATH}")
    print(f"گزارش ممیزی: {REPORT_PATH}")
    print("این مکالمه‌ها هنوز وارد آموزش نمی‌شوند؛ ابتدا نمونه‌ها باید بازبینی شوند.")


if __name__ == "__main__":
    main()
