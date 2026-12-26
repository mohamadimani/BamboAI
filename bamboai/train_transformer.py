"""Train a small Persian BPE-tokenized Transformer from scratch."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch import nn

from .bpe_tokenizer import BPETokenizer
from .token_cache import load_or_encode_token_ids
from .transformer import CharacterTransformer


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets" / "processed" / "fa"
MODEL_DIR = ROOT / "models" / "fa_transformer_bpe"

EPOCHS = 10
STEPS_PER_EPOCH = 200
BATCH_SIZE = 8
BLOCK_SIZE = 128
D_MODEL = 96
N_HEADS = 4
N_LAYERS = 2
DROPOUT = 0.1
LEARNING_RATE = 0.0015
VALIDATION_STEPS = 40
BPE_MERGES = 256
BPE_TRAIN_MAX_CHARS = 2_000_000
SEED = 42


def _tokenization_progress(label: str):
    def report(current: int, total: int) -> None:
        if total:
            percent = current * 100 // total
            print(
                f"پیشرفت توکن‌سازی {label}: {percent}% "
                f"({current:,}/{total:,} کاراکتر)",
                flush=True,
            )

    return report


def _load_ids(
    path: Path,
    tokenizer: BPETokenizer,
    split_name: str,
) -> torch.Tensor:
    token_ids, cache_hit = load_or_encode_token_ids(
        path,
        tokenizer,
        split_name,
        progress_callback=_tokenization_progress(split_name),
    )
    print(
        f"توکن‌های {split_name} از حافظه محلی بارگذاری شدند."
        if cache_hit
        else f"توکن‌های {split_name} ساخته و ذخیره شدند."
    )
    if token_ids.numel() < BLOCK_SIZE + 2:
        raise ValueError(f"Dataset is too short for Transformer training: {path}")
    return token_ids


def _sample_batch(
    ids: torch.Tensor,
    batch_size: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(ids) - block_size - 1
    if max_start < 1:
        raise ValueError("Dataset is too short for the selected block size.")

    starts = torch.randint(0, max_start + 1, (batch_size,))
    inputs = torch.stack([ids[start : start + block_size] for start in starts])
    targets = torch.stack(
        [ids[start + 1 : start + block_size + 1] for start in starts]
    )
    return inputs, targets


@torch.no_grad()
def _evaluate(
    model: CharacterTransformer,
    ids: torch.Tensor,
    criterion: nn.Module,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for _ in range(VALIDATION_STEPS):
        inputs, targets = _sample_batch(ids, BATCH_SIZE, model.block_size)
        logits = model(inputs)
        loss = criterion(
            logits.reshape(-1, model.vocab_size),
            targets.reshape(-1),
        )
        total_loss += loss.item() * targets.numel()
        total_tokens += targets.numel()

    return total_loss / total_tokens


def main() -> None:
    """Train and save the best validation checkpoint."""
    train_path = DATA_DIR / "train.txt"
    validation_path = DATA_DIR / "validation.txt"
    if not train_path.is_file() or not validation_path.is_file():
        raise FileNotFoundError(
            "Dataset files are missing. Run: python -m bamboai.prepare_data"
        )

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    train_text = train_path.read_text(encoding="utf-8")
    validation_text = validation_path.read_text(encoding="utf-8")

    print("BamboAI | آموزش Transformer با توکن‌ساز BPE فارسی")
    bpe_sample_size = min(len(train_text), BPE_TRAIN_MAX_CHARS)
    print(
        f"در حال آموزش توکن‌ساز روی حداکثر {bpe_sample_size:,} "
        f"کاراکتر از {len(train_text):,} کاراکتر متن آموزش..."
    )
    tokenizer = BPETokenizer.train(
        train_text,
        validation_text=validation_text,
        num_merges=BPE_MERGES,
        max_train_chars=BPE_TRAIN_MAX_CHARS,
        progress_callback=lambda current, total, best: (
            print(
                f"قواعد BPE: {current}/{total} | "
                f"فراوانی جفت برتر: {best:,}",
                flush=True,
            )
            if current == 1 or current % 16 == 0 or current == total
            else None
        ),
    )
    print("ساخت توکن‌ساز تمام شد؛ متن کامل برای آموزش مدل رمزگذاری می‌شود.", flush=True)

    train_ids = _load_ids(train_path, tokenizer, "train")
    validation_ids = _load_ids(validation_path, tokenizer, "validation")

    model = CharacterTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        block_size=BLOCK_SIZE,
        dropout=DROPOUT,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01,
    )
    criterion = nn.CrossEntropyLoss()

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print("دستگاه: cpu")
    print(f"اندازه واژگان BPE: {tokenizer.vocab_size}")
    print(f"تعداد قواعد ادغام BPE: {len(tokenizer.merges)}")
    print(f"توکن‌های آموزش: {len(train_ids):,}")
    print(f"توکن‌های اعتبارسنجی: {len(validation_ids):,}")
    print(f"پارامترهای مدل: {parameter_count:,}")
    print(f"لایه‌ها: {N_LAYERS} | سرهای توجه: {N_HEADS}")
    print(f"طول زمینه: {BLOCK_SIZE}")
    print(f"گام‌های هر دوره: {STEPS_PER_EPOCH}")
    print("-" * 58)

    history: list[dict[str, float | int]] = []
    best_validation_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for _ in range(STEPS_PER_EPOCH):
            inputs, targets = _sample_batch(
                train_ids, BATCH_SIZE, BLOCK_SIZE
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
        validation_loss = _evaluate(model, validation_ids, criterion)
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
                    "d_model": D_MODEL,
                    "n_heads": N_HEADS,
                    "n_layers": N_LAYERS,
                    "block_size": BLOCK_SIZE,
                    "dropout": DROPOUT,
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
    print("-" * 58)
    print("آموزش Transformer تمام شد.")
    print(f"بهترین خطای اعتبارسنجی: {best_validation_loss:.4f}")
    print(f"مدل و توکن‌ساز ذخیره شدند: {MODEL_DIR}")


if __name__ == "__main__":
    main()
