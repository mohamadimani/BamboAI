"""Persian text normalization and local dataset preparation."""

from __future__ import annotations

import html
import json
import random
import re
import unicodedata
from pathlib import Path


PERSIAN_TRANSLATION = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ـ": ""})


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
    """Remove common Wikipedia markup while retaining readable article text."""
    text = html.unescape(text)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"<ref\b[^>]*/\s*>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<ref\b[^>]*>.*?</ref\s*>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = _remove_nested_markup(text, "{{", "}}")

    lines: list[str] = []
    in_table = False
    for line in text.splitlines():
        stripped = line.strip()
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
    text = re.sub(r"(?m)^\s*(?:={2,6}\s*(.*?)\s*={2,6}|[*#;:]+)\s*$", r"\1", text)
    return normalize_persian(text)


def _read_text_files(directory: Path) -> list[tuple[Path, str]]:
    """Read .txt files recursively in a stable order."""
    if not directory.exists():
        return []
    if not directory.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {directory}")
    files = sorted(path for path in directory.rglob("*.txt") if path.is_file())
    # Prefer the new bounded sample while retaining the older partial download
    # on disk for recovery; do not silently mix both corpus versions.
    if (directory / "wiki_general_10k.txt").is_file():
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
