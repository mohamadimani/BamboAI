"""Persian text normalization and local dataset preparation."""

from __future__ import annotations

import html
import json
import random
import re
import unicodedata
from pathlib import Path


PERSIAN_TRANSLATION = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ـ": ""})
WIKIPEDIA_TAIL_SECTIONS = {
    "جستارهای وابسته",
    "منابع",
    "منابع و مآخذ",
    "پیوند به بیرون",
    "پانویس",
    "یادداشت",
    "یادداشت‌ها",
    "کتاب‌شناسی",
    "مطالعه بیشتر",
}


def normalize_persian(text: str) -> str:
    """Normalize common Persian/Arabic character variants and whitespace."""
    text = unicodedata.normalize("NFC", text).translate(PERSIAN_TRANSLATION)
    text = "".join(
        char for char in text
        if not (unicodedata.category(char) == "Mn" and "\u0600" <= char <= "\u06ff")
    )

    paragraphs: list[str] = []
    current_lines: list[str] = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        cleaned = re.sub(r"[ \t]+", " ", line).strip()
        if cleaned:
            current_lines.append(cleaned)
        elif current_lines:
            paragraphs.append(" ".join(current_lines))
            current_lines = []
    if current_lines:
        paragraphs.append(" ".join(current_lines))
    return "\n\n".join(paragraphs)


def _remove_nested_markup(text: str, opening: str, closing: str) -> str:
    """Remove balanced nested wiki markup such as templates."""
    output: list[str] = []
    depth = 0
    index = 0
    while index < len(text):
        if text.startswith(opening, index):
            depth += 1
            index += len(opening)
        elif depth and text.startswith(closing, index):
            depth -= 1
            index += len(closing)
        else:
            if depth == 0:
                output.append(text[index])
            index += 1
    return "".join(output)


def clean_wikipedia_text(text: str) -> str:
    """Remove common Wikipedia markup and non-content tail sections."""
    text = html.unescape(text)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"<ref\b[^>]*/\s*>", " ", text, flags=re.IGNORECASE)
    text = re.sub(
        r"<ref\b[^>]*>.*?</ref\s*>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = _remove_nested_markup(text, "{{", "}}")

    lines: list[str] = []
    in_table = False
    heading_pattern = re.compile(r"^(={2,6})\s*(.*?)\s*\1$")
    for line in text.splitlines():
        stripped = line.strip()
        heading = heading_pattern.match(stripped)
        if heading:
            heading_title = re.sub(r"\s+", " ", heading.group(2)).strip()
            if heading_title in WIKIPEDIA_TAIL_SECTIONS:
                # These sections are references/navigation rather than article prose.
                break
        if re.match(r"^رده\s*:", stripped):
            continue
        if stripped.startswith("{|"):
            in_table = True
            continue
        if in_table:
            if stripped.startswith("|}"):
                in_table = False
            continue
        lines.append(line)
    text = "\n".join(lines)

    text = re.sub(
        r"\[\[(?:Category|رده|File|پرونده|تصویر):[^\]]+\]\]",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[(?:https?://\S+)\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(
        r"(?m)^\s*(?:={2,6}\s*(.*?)\s*={2,6}|[*#;:]+)\s*$",
        r"\1",
        text,
    )
    return normalize_persian(text)


def clean_flattened_wikipedia_article(text: str) -> str:
    """Remove flattened Wikipedia footer metadata from an existing article record.

    The downloader flattened section boundaries. Recognized navigation labels
    are removed even on short stubs, while ordinary prose such as "منابع غذایی"
    and scientific terms such as "سرده:" are preserved.
    """
    text = normalize_persian(text).replace("\n\n", " ").strip()
    if not text:
        return ""

    cut_at = len(text)

    # Category and external-link markers are reliable end-of-article anchors.
    hard_marker = re.search(
        r"(?<!\w)(?:پیوند\s+به\s+بیرون|رده\s*:)",
        text,
    )
    if hard_marker is not None:
        cut_at = hard_marker.start()

    # English Wikipedia attribution is an unambiguous bibliography footer.
    attribution = re.search(r"(?i)(?:منابع\s+)?Wikipedia contributors\b", text)
    if attribution is not None:
        candidate = attribution.start()
        previous_label = re.search(
            r"(?<!\w)منابع\s*$",
            text[max(0, candidate - 40):candidate],
        )
        if previous_label is not None:
            candidate = max(0, candidate - 40) + previous_label.start()
        cut_at = min(cut_at, candidate)

    # These phrases are section labels, not ordinary running prose. The
    # lower bound merely avoids matching a rare mention in the opening words.
    navigation_pattern = re.compile(
        r"(?<!\w)(?:جستارهای وابسته|منابع و مآخذ|پانویس|نگارخانه|"
        r"پیوندهای بیرونی|مطالعه بیشتر|کتاب‌شناسی)(?!\w)"
    )
    minimum_navigation_start = min(35, max(0, int(len(text) * 0.08)))
    for match in navigation_pattern.finditer(text, 0, cut_at):
        if match.start() >= minimum_navigation_start:
            cut_at = match.start()
            break

    # "منابع" is ambiguous in Persian. Trim it only when it is a late,
    # standalone heading followed by citations or when it ends the record.
    reference_pattern = re.compile(r"(?<!\w)منابع(?!\w)")
    citation_start = re.compile(
        r"(?i)^(?:https?://|www\.|Wikipedia\b|Wikipedia contributors\b|"
        r"ویکی[‌ ]?پدیای\b|وبگاه\b|[A-Z][A-Za-z]+[,.:])"
    )
    for match in reference_pattern.finditer(text, 0, cut_at):
        if match.start() < max(45, int(len(text) * 0.15)):
            continue
        tail = text[match.end():cut_at].strip(" \t:؛،.-")
        if not tail or citation_start.search(tail):
            cut_at = match.start()
            break

    return text[:cut_at].strip()


def clean_local_wikipedia_corpus(
    source_path: str | Path,
    output_path: str | Path,
) -> dict[str, int]:
    """Clean an already-downloaded flattened corpus without modifying its source."""
    source = Path(source_path)
    destination = Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"Raw Wikipedia corpus not found: {source}")

    raw_text = source.read_text(encoding="utf-8-sig")
    source_documents = [
        item.strip()
        for item in re.split(r"\n\s*\n+", raw_text)
        if item.strip()
    ]

    cleaned_documents: list[str] = []
    seen: set[str] = set()
    removed_documents = 0
    for document in source_documents:
        cleaned = clean_flattened_wikipedia_article(document)
        if len(cleaned) < 120 or cleaned in seen:
            removed_documents += 1
            continue
        seen.add(cleaned)
        cleaned_documents.append(cleaned)

    if not cleaned_documents:
        raise ValueError("No valid articles remain after Wikipedia cleanup.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        "\n\n".join(cleaned_documents) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)

    return {
        "source_documents": len(source_documents),
        "cleaned_documents": len(cleaned_documents),
        "removed_documents": removed_documents,
        "source_category_markers": len(re.findall(r"(?<!\w)رده\s*:", raw_text)),
        "cleaned_category_markers": sum(
            len(re.findall(r"(?<!\w)رده\s*:", document))
            for document in cleaned_documents
        ),
        "source_external_link_markers": len(
            re.findall(r"پیوند\s+به\s+بیرون", raw_text)
        ),
        "cleaned_external_link_markers": sum(
            len(re.findall(r"پیوند\s+به\s+بیرون", document))
            for document in cleaned_documents
        ),
    }


def _read_text_files(directory: Path) -> list[tuple[Path, str]]:
    """Read .txt files recursively, preferring the cleaned 10k Wikipedia sample."""
    if not directory.exists():
        return []
    if not directory.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {directory}")
    files = sorted(path for path in directory.rglob("*.txt") if path.is_file())

    cleaned_sample = directory / "wiki_general_10k_clean.txt"
    if cleaned_sample.is_file():
        excluded = {
            "wiki_general_10k.txt",
            "wiki_general_100k.txt",
            "wiki_general_sample.txt",
        }
        files = [path for path in files if path.name not in excluded]
    elif (directory / "wiki_general_10k.txt").is_file():
        # Keep the older partial 100k file for recovery; do not mix it with the 10k sample.
        files = [path for path in files if path.name != "wiki_general_100k.txt"]

    return [(path, path.read_text(encoding="utf-8-sig")) for path in files]


def _split_paragraphs(
    paragraphs: list[str],
    validation_ratio: float,
    seed: int = 42,
) -> tuple[str, str]:
    """Shuffle documents reproducibly, then split by approximate character count."""
    if not 0.05 <= validation_ratio <= 0.5:
        raise ValueError("validation_ratio must be between 0.05 and 0.5.")
    if len(paragraphs) < 2:
        raise ValueError("At least two non-empty paragraphs are required.")

    shuffled = list(paragraphs)
    random.Random(seed).shuffle(shuffled)

    target = int(sum(map(len, shuffled)) * (1 - validation_ratio))
    current = 0
    split_at = 1
    for index, paragraph in enumerate(shuffled[:-1], start=1):
        current += len(paragraph)
        split_at = index
        if current >= target:
            break

    train = "\n\n".join(shuffled[:split_at]).strip()
    validation = "\n\n".join(shuffled[split_at:]).strip()
    if not train or not validation:
        raise ValueError("Could not create non-empty train and validation sets.")
    return train + "\n", validation + "\n"


def prepare_corpus(
    seed_file: str | Path,
    extra_dir: str | Path,
    output_dir: str | Path,
    validation_ratio: float = 0.1,
    split_seed: int = 42,
) -> dict[str, int]:
    """Combine the starter corpus with local .txt files and create reproducible splits."""
    seed_path = Path(seed_file)
    raw_directory = Path(extra_dir)
    destination = Path(output_dir)
    if not seed_path.is_file():
        raise FileNotFoundError(f"Starter corpus not found: {seed_path}")

    source_texts = [seed_path.read_text(encoding="utf-8-sig")]
    extra_files = _read_text_files(raw_directory)
    source_texts.extend(content for _, content in extra_files)

    paragraphs: list[str] = []
    seen: set[str] = set()
    for source in source_texts:
        for paragraph in normalize_persian(source).split("\n\n"):
            paragraph = paragraph.strip()
            if paragraph and paragraph not in seen:
                seen.add(paragraph)
                paragraphs.append(paragraph)

    train, validation = _split_paragraphs(paragraphs, validation_ratio, split_seed)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "train.txt").write_text(train, encoding="utf-8")
    (destination / "validation.txt").write_text(validation, encoding="utf-8")

    stats = {
        "source_files": 1 + len(extra_files),
        "paragraphs": len(paragraphs),
        "train_characters": len(train.strip()),
        "validation_characters": len(validation.strip()),
        "vocabulary_characters": len(set(train + validation)),
        "split_seed": split_seed,
    }
    (destination / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stats
