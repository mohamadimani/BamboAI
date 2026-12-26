"""Compare checkpoints with different tokenizers on exactly the same raw text.

Example:
  python -m bamboai.evaluate_shared --test shard2.jsonl \\
    --train datasets/processed_v2/fa/pretraining/train.txt \\
            datasets/processed_v2_1/fa/pretraining/train.txt \\
    --model v2 V2_CHECKPOINT V2_TOKENIZER --model v21 V21_CHECKPOINT V21_TOKENIZER
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .bpe_tokenizer import SPECIAL_TOKENS, BPETokenizer
from .dataset import normalize_persian
from .model_config_v2 import ModelConfigV2
from .prepare_v2_pretraining import clean_article_text, sha256_file
from .transformer_v2 import TransformerV2

# An unknown character costs the model's <unk> loss plus this choice among
# 65,536 characters, so a smaller alphabet cannot look better than it is.
UNKNOWN_CHARACTER_NATS = math.log(65_536)
SHINGLE_WORDS = 8
MAX_OVERLAP = 0.2


def load_documents(path: Path) -> list[str]:
    """Read JSONL articles (title/text) or a text file split by <eos>."""
    content = path.read_text(encoding="utf-8-sig")
    if path.suffix == ".jsonl":
        documents = []
        for line in content.split("\n"):
            if line.strip():
                row = json.loads(line)
                title = normalize_persian(row.get("title", ""))
                text = clean_article_text(row["text"])
                if title and not text.startswith(title):
                    text = f"{title}\n\n{text}"
                documents.append(text)
    else:
        documents = content.split("<eos>")
    for marker in SPECIAL_TOKENS:
        documents = [document.replace(marker, " ") for document in documents]
    return [text for text in map(normalize_persian, documents) if text]


def _shingles(words: list[str]) -> set[int]:
    return {
        hash(tuple(words[index:index + SHINGLE_WORDS]))
        for index in range(max(1, len(words) - SHINGLE_WORDS + 1))
    }


def remove_overlap(documents: list[str], train_paths: list[Path]) -> list[str]:
    """Drop test documents sharing many word sequences with any training file."""
    shingles = [_shingles(document.split()) for document in documents]
    wanted = set().union(*shingles)
    found: set[int] = set()
    for path in train_paths:
        window: list[str] = []
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                for word in line.split():
                    if word == "<eos>":
                        window = []
                        continue
                    window = (window + [word])[-SHINGLE_WORDS:]
                    if len(window) == SHINGLE_WORDS:
                        value = hash(tuple(window))
                        if value in wanted:
                            found.add(value)
    # Documents shorter than one shingle are compared by containment.
    short = {d for d in documents if len(d.split()) < SHINGLE_WORDS}
    if short:
        for path in train_paths:
            text = " ".join(path.read_text(encoding="utf-8").split())
            short = {d for d in short if " ".join(d.split()) not in text}
    return [
        document for document, own in zip(documents, shingles)
        if (document in short if len(document.split()) < SHINGLE_WORDS
            else len(own & found) / len(own) < MAX_OVERLAP)
    ]


@torch.no_grad()
def score_document(
    model: TransformerV2, tokenizer: BPETokenizer, text: str
) -> dict[str, float]:
    """Score every token of one normalized document exactly once."""
    ids = tokenizer.encode(text)
    newline = tokenizer.token_to_id.get("\n", tokenizer.token_to_id["<bos>"])
    sequence = torch.tensor([newline, newline, *ids], dtype=torch.long)
    block = model.block_size
    stride = max(1, block // 2)
    nll, correct, unknown = 0.0, 0, 0
    next_target = 2  # position of the first document token
    while next_target < len(sequence):
        end = min(len(sequence), max(next_target + stride, block + 1))
        start = max(0, end - block - 1)
        window = sequence[start:end]
        logits = model(window[:-1].unsqueeze(0))[0]
        first = next_target - start - 1
        logits, targets = logits[first:], window[first + 1:]
        nll += F.cross_entropy(logits, targets, reduction="sum").item()
        is_unknown = targets == tokenizer.unk_id
        unknown += int(is_unknown.sum())
        correct += int(((logits.argmax(-1) == targets) & ~is_unknown).sum())
        next_target = end
    nll += unknown * UNKNOWN_CHARACTER_NATS
    return {
        "nll": nll, "tokens": len(ids), "correct": correct,
        "unknown": unknown, "characters": len(text),
    }


def bits_per_character(rows: list[dict[str, float]]) -> float:
    return sum(r["nll"] for r in rows) / sum(r["characters"] for r in rows) / math.log(2)


def bootstrap_difference(
    first: list[dict], second: list[dict], samples: int = 2000, seed: int = 42
) -> tuple[float, float]:
    """95% interval for BPC(second) - BPC(first), resampling whole documents."""
    rng = random.Random(seed)
    count = len(first)
    differences = []
    for _ in range(samples):
        picks = [rng.randrange(count) for _ in range(count)]
        differences.append(
            bits_per_character([second[i] for i in picks])
            - bits_per_character([first[i] for i in picks])
        )
    differences.sort()
    return differences[int(0.025 * samples)], differences[int(0.975 * samples) - 1]


def load_model(checkpoint_path: Path, tokenizer_path: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("tokenizer_sha256") != sha256_file(tokenizer_path):
        raise ValueError(f"{checkpoint_path}: tokenizer does not match checkpoint.")
    model = TransformerV2(ModelConfigV2(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval(), BPETokenizer.load(tokenizer_path), checkpoint


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Shared-text BPC comparison.")
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--train", type=Path, nargs="+", required=True,
                        help="Every training text of every compared model.")
    parser.add_argument("--model", nargs=3, action="append", required=True,
                        metavar=("NAME", "CHECKPOINT", "TOKENIZER"))
    parser.add_argument("--max-docs", type=int, default=300)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("shared_evaluation.json"))
    args = parser.parse_args(argv)

    if args.max_docs < 1 or args.threads < 1:
        parser.error("--max-docs and --threads must be positive.")
    torch.set_num_threads(args.threads)

    loaded = load_documents(args.test)
    random.Random(42).shuffle(loaded)
    clean = remove_overlap(loaded, args.train)
    documents = clean[:args.max_docs]
    if not documents:
        parser.error("No unseen test documents remain.")
    print(f"test documents: {len(loaded):,} | overlapping: {len(loaded) - len(clean):,}"
          f" | scored: {len(documents):,}")

    report = {
        "test_sha256": sha256_file(args.test),
        "documents": len(documents),
        "overlapping_documents_removed": len(loaded) - len(clean),
        "characters": sum(map(len, documents)),
        "models": {},
    }
    rows_by_name = {}
    for name, checkpoint_path, tokenizer_path in args.model:
        model, tokenizer, checkpoint = load_model(
            Path(checkpoint_path), Path(tokenizer_path))
        rows = []
        for index, document in enumerate(documents, start=1):
            rows.append(score_document(model, tokenizer, document))
            if index % 25 == 0 or index == len(documents):
                print(f"{name}: {index}/{len(documents)}", flush=True)
        rows_by_name[name] = rows
        tokens = sum(r["tokens"] for r in rows)
        loss = sum(r["nll"] for r in rows) / tokens
        report["models"][name] = {
            "bits_per_character": bits_per_character(rows),
            "loss": loss,
            "perplexity": math.exp(min(loss, 80.0)),
            "top1_accuracy": sum(r["correct"] for r in rows) / tokens,
            "tokens": tokens,
            "unknown_characters": sum(r["unknown"] for r in rows),
            "global_step": checkpoint.get("global_step"),
            "checkpoint_sha256": sha256_file(Path(checkpoint_path)),
            "tokenizer_sha256": sha256_file(Path(tokenizer_path)),
        }
        print(name, f"BPC={report['models'][name]['bits_per_character']:.4f}")

    names = list(rows_by_name)
    for other in names[1:]:
        low, high = bootstrap_difference(rows_by_name[names[0]], rows_by_name[other])
        report[f"bpc_{other}_minus_{names[0]}_95ci"] = [low, high]
        print(f"BPC {other} - {names[0]}: 95% CI [{low:.4f}, {high:.4f}]")
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
