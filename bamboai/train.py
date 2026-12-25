"""Train BamboAI's first tiny Persian character-level language model."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch import nn

from .model import CharacterGRU
from .tokenizer import CharacterTokenizer


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets" / "processed" / "fa"
MODEL_DIR = ROOT / "models" / "fa_char_gru"

EPOCHS = 12
STEPS_PER_EPOCH = 120
BATCH_SIZE = 16
SEQUENCE_LENGTH = 64
EMBEDDING_DIM = 32
HIDDEN_SIZE = 64
LEARNING_RATE = 0.003
SEED = 42


def _load_ids(path: Path, tokenizer: CharacterTokenizer) -> torch.Tensor:
    text = path.read_text(encoding="utf-8")
    ids = tokenizer.encode(text)
    if len(ids) < 3:
        raise ValueError(f"Dataset is too short: {path}")
    return torch.tensor(ids, dtype=torch.long)


def _sample_batch(
    ids: torch.Tensor,
    batch_size: int,
    sequence_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(ids) - sequence_length - 1
    if max_start < 1:
        raise ValueError("Training data is too short for the selected sequence length.")

    starts = torch.randint(0, max_start + 1, (batch_size,))
    inputs = torch.stack([ids[start : start + sequence_length] for start in starts])
    targets = torch.stack(
        [ids[start + 1 : start + sequence_length + 1] for start in starts]
    )
    return inputs, targets


@torch.no_grad()
def _evaluate(
    model: CharacterGRU,
    ids: torch.Tensor,
    sequence_length: int,
    criterion: nn.Module,
) -> float:
    model.eval()
    starts = list(range(0, len(ids) - sequence_length, sequence_length))
    if not starts:
        raise ValueError("Validation data is too short for evaluation.")

    total_loss = 0.0
    total_tokens = 0
    for start in starts:
        inputs = ids[start : start + sequence_length].unsqueeze(0)
        targets = ids[start + 1 : start + sequence_length + 1].unsqueeze(0)
        logits = model(inputs)
        loss = criterion(logits.reshape(-1, model.vocab_size), targets.reshape(-1))
        count = targets.numel()
        total_loss += loss.item() * count
        total_tokens += count

    return total_loss / total_tokens


def main() -> None:
    """Run a small, CPU-first training experiment."""
    train_path = DATA_DIR / "train.txt"
    validation_path = DATA_DIR / "validation.txt"
    if not train_path.is_file() or not validation_path.is_file():
        raise FileNotFoundError(
            "Dataset files are missing. Run: python -m bamboai.prepare_data"
        )

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cpu")

    train_text = train_path.read_text(encoding="utf-8")
    validation_text = validation_path.read_text(encoding="utf-8")

    # The character inventory is harmless metadata, so build it from both
    # splits. The model still learns all character-transition patterns only
    # from train.txt; validation text is never used for gradient updates.
    tokenizer = CharacterTokenizer.train([train_text, validation_text])
    train_ids = _load_ids(train_path, tokenizer)
    validation_ids = _load_ids(validation_path, tokenizer)

    sequence_length = min(SEQUENCE_LENGTH, max(8, len(train_ids) // 10))
    if len(train_ids) <= sequence_length + 1:
        raise ValueError("Training data is too short. Add more Persian text first.")
    if len(validation_ids) <= sequence_length:
        raise ValueError("Validation data is too short. Add more Persian text first.")

    model = CharacterGRU(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_size=HIDDEN_SIZE,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    print("BamboAI | آموزش آزمایشی مدل زبانی فارسی")
    print(f"دستگاه: {device}")
    print(f"اندازه واژگان: {tokenizer.vocab_size}")
    print(f"کاراکترهای آموزش: {len(train_ids)}")
    print(f"کاراکترهای اعتبارسنجی: {len(validation_ids)}")
    print(f"پارامترهای مدل: {sum(p.numel() for p in model.parameters()):,}")
    print(f"طول دنباله: {sequence_length}")
    print(f"گام‌های هر دوره: {STEPS_PER_EPOCH}")
    print(f"کاراکترهای نمونه‌برداری‌شده در کل آموزش: {EPOCHS * STEPS_PER_EPOCH * BATCH_SIZE * sequence_length:,}")
    print("-" * 54)

    history: list[dict[str, float | int]] = []
    best_validation_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for _ in range(STEPS_PER_EPOCH):
            inputs, targets = _sample_batch(
                train_ids, BATCH_SIZE, sequence_length
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(
                logits.reshape(-1, tokenizer.vocab_size),
                targets.reshape(-1),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        train_loss = total_loss / STEPS_PER_EPOCH
        validation_loss = _evaluate(
            model, validation_ids, sequence_length, criterion
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "validation_loss": round(validation_loss, 5),
            }
        )
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"validation_loss={validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            tokenizer.save(MODEL_DIR / "tokenizer.json")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab_size": tokenizer.vocab_size,
                    "embedding_dim": EMBEDDING_DIM,
                    "hidden_size": HIDDEN_SIZE,
                    "sequence_length": sequence_length,
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                },
                MODEL_DIR / "model.pt",
            )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("-" * 54)
    print("آموزش آزمایشی تمام شد.")
    print(f"بهترین خطای اعتبارسنجی: {best_validation_loss:.4f}")
    print(f"مدل و توکن‌ساز ذخیره شدند: {MODEL_DIR}")


if __name__ == "__main__":
    main()
