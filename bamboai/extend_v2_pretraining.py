"""Build a larger V2.1 training set and carry the trained weights over to it.

Validation and test files are copied unchanged, so losses stay comparable.
New articles that overlap them (or earlier articles) are dropped.
The old data and model folders are only read.

  python -m bamboai.extend_v2_pretraining
  python -m bamboai.train_v2_extended --resume --steps-per-epoch 500 ...
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Iterator

import torch

from .prepare_v2_pretraining import (
    _render_document, clean_article_text, normalize_persian, sha256_file,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "datasets" / "raw_v2" / "fa" / "pretraining" / "digiato"
OLD_DATA = ROOT / "datasets" / "processed_v2_1" / "fa" / "pretraining"
NEW_DATA = ROOT / "datasets" / "processed_v2_2" / "fa" / "pretraining"
OLD_MODEL = ROOT / "models" / "fa_transformer_v2_1"
NEW_MODEL = ROOT / "models" / "fa_transformer_v2_2"
DEFAULT_PARTS = (3, 4, 5, 6, 7, 8)  # part 2 stays unseen for the final test
EOS = "<eos>"
BOILERPLATE = re.compile(
    r"[^.!؟\n]*دیجیاتو[^.!؟\n]{0,20}همراه (?:باشید|ما باشید)[^.!؟\n]{0,10}[.!]?"
)
SHINGLE_WORDS = 8
KEEP_EVERY = 8  # keep 1 of 8 shingles, chosen by content, to save memory
MAX_OVERLAP = 0.2
MIN_WORDS = 40


def fingerprints(text: str) -> set[int]:
    words = text.split()
    hashes = (
        hash(tuple(words[i:i + SHINGLE_WORDS]))
        for i in range(max(1, len(words) - SHINGLE_WORDS + 1))
    )
    selected = {value for value in hashes if value % KEEP_EVERY == 0}
    return selected or {hash(tuple(words))}


def strip_boilerplate(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", BOILERPLATE.sub("", text)).strip()


def old_documents(path: Path) -> Iterator[str]:
    for document in path.read_text(encoding="utf-8").split(EOS):
        if document.strip():
            yield document.strip()


def new_documents(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            record = {
                "title": normalize_persian(row.get("title") or ""),
                "text": clean_article_text(row.get("text") or ""),
            }
            text = strip_boilerplate(_render_document(record))
            if len(text.split()) >= MIN_WORDS:
                yield text


def build_data(sources: list[Path], old: Path, new: Path) -> dict[str, int]:
    """Write new train.txt = old train + unseen articles; copy the other splits."""
    seen: set[int] = set()
    for name in ("validation.txt", "test.txt"):
        for document in old_documents(old / name):
            seen |= fingerprints(document)
    new.mkdir(parents=True, exist_ok=True)
    temporary = new / "train.txt.tmp"
    stats = {"old": 0, "added": 0, "duplicates": 0}
    with temporary.open("w", encoding="utf-8", newline="\n") as out:
        for document in old_documents(old / "train.txt"):
            seen |= fingerprints(document)
            out.write(f"{strip_boilerplate(document)}\n\n{EOS}\n\n")
            stats["old"] += 1
        for source in sources:
            print(f"reading {source.name} ...", flush=True)
            for document in new_documents(source):
                own = fingerprints(document)
                if len(own & seen) / len(own) >= MAX_OVERLAP:
                    stats["duplicates"] += 1
                    continue
                seen |= own
                out.write(f"{document}\n\n{EOS}\n\n")
                stats["added"] += 1
    temporary.replace(new / "train.txt")
    for name in ("validation.txt", "test.txt"):
        shutil.copyfile(old / name, new / name)
    return stats


def carry_over_model(old_model: Path, new_model: Path, new_train: Path) -> int:
    """Copy tokenizer and checkpoints, pointing last.pt at the new train file."""
    new_model.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "training_history.json", "best.pt"):
        if (old_model / name).is_file():
            shutil.copyfile(old_model / name, new_model / name)
    checkpoint = torch.load(
        old_model / "last.pt", map_location="cpu", weights_only=True
    )
    if not checkpoint.get("epoch_finalized"):
        raise ValueError("The last epoch is unfinished. Resume the old run first.")
    checkpoint["train_sha256"] = sha256_file(new_train)
    torch.save(checkpoint, new_model / "last.pt")
    return int(checkpoint["steps_per_epoch"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extend V2.1 pretraining data.")
    parser.add_argument("--parts", type=int, nargs="+", default=list(DEFAULT_PARTS))
    args = parser.parse_args(argv)

    sources = [
        RAW_DIR / f"digiato_persian_pretraining_articles_{part:04d}.jsonl"
        for part in args.parts
    ]
    needed = sources + [
        OLD_DATA / "train.txt", OLD_DATA / "validation.txt", OLD_DATA / "test.txt",
        OLD_MODEL / "last.pt", OLD_MODEL / "tokenizer.json",
    ]
    missing = [str(path) for path in needed if not path.is_file()]
    if missing:
        parser.error("Missing files: " + ", ".join(missing))
    if (NEW_MODEL / "last.pt").exists():
        parser.error(f"{NEW_MODEL} already has a run; it will not be overwritten.")

    stats = build_data(sources, OLD_DATA, NEW_DATA)
    print(f"old articles: {stats['old']:,} | added: {stats['added']:,} "
          f"| dropped as duplicate: {stats['duplicates']:,}")
    steps = carry_over_model(OLD_MODEL, NEW_MODEL, NEW_DATA / "train.txt")
    print(f"Done. Continue with --steps-per-epoch {steps}")


if __name__ == "__main__":
    main()
