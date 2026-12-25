"""Persian text normalization and local dataset preparation."""

from __future__ import annotations

import json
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


def _split_paragraphs(paragraphs: list[str], validation_ratio: float) -> tuple[str, str]:
    if not 0.05 <= validation_ratio <= 0.5:
        raise ValueError("validation_ratio must be between 0.05 and 0.5.")
    if len(paragraphs) < 2:
        raise ValueError("At least two non-empty paragraphs are required.")

    target = int(sum(map(len, paragraphs)) * (1 - validation_ratio))
    current = 0
    split_at = 1
    for index, paragraph in enumerate(paragraphs[:-1], start=1):
        current += len(paragraph)
        split_at = index
        if current >= target:
            break

    train = "\n\n".join(paragraphs[:split_at]).strip()
    validation = "\n\n".join(paragraphs[split_at:]).strip()
    if not train or not validation:
        raise ValueError("Could not create non-empty train and validation sets.")
    return train + "\n", validation + "\n"


def prepare_corpus(
    seed_file: str | Path,
    extra_dir: str | Path,
    output_dir: str | Path,
    validation_ratio: float = 0.1,
) -> dict[str, int]:
    """Combine the starter corpus with local .txt files and create splits."""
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

    train, validation = _split_paragraphs(paragraphs, validation_ratio)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "train.txt").write_text(train, encoding="utf-8")
    (destination / "validation.txt").write_text(validation, encoding="utf-8")

    stats = {
        "source_files": 1 + len(extra_files),
        "paragraphs": len(paragraphs),
        "train_characters": len(train.strip()),
        "validation_characters": len(validation.strip()),
        "vocabulary_characters": len(set(train + validation)),
    }
    (destination / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stats
