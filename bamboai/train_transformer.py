"""Train or continue a small Persian BPE-tokenized Transformer."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .bpe_tokenizer import BPETokenizer
from .token_cache import load_or_encode_token_ids
from .transformer import CharacterTransformer


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets" / "processed" / "fa"
MODEL_DIR = ROOT / "models" / "fa_transformer_bpe"

EPOCHS = 10
STEPS_PER_EPOCH = 400
BATCH_SIZE = 8
BLOCK_SIZE = 128
D_MODEL = 96
N_HEADS = 4
N_LAYERS = 2
DROPOUT = 0.1
LEARNING_RATE = 0.0015
RESUME_LEARNING_RATE = 0.0005
VALIDATION_STEPS = 80
BPE_MERGES = 256
BPE_TRAIN_MAX_CHARS = 2_000_000
SEED = 42
LOG_INTERVAL = 100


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


def _load_or_train_tokenizer(
    train_text: str,
    validation_text: str,
    tokenizer_path: Path,
    *,
    resume: bool,
) -> BPETokenizer:
    """Load the checkpoint's exact tokenizer when resuming; otherwise train BPE."""
    if resume:
        if not tokenizer_path.is_file():
            raise FileNotFoundError(
                f"Saved tokenizer not found: {tokenizer_path}"
            )
        print("در حالت ادامه، توکن‌ساز دقیقاً از checkpoint قبلی بارگذاری می‌شود.")
        return BPETokenizer.load(tokenizer_path)

    bpe_sample_size = min(len(train_text), BPE_TRAIN_MAX_CHARS)
    print(
        f"در حال آموزش توکن‌ساز روی حداکثر {bpe_sample_size:,} "
        f"کاراکتر از {len(train_text):,} کاراکتر متن آموزش..."
    )
    return BPETokenizer.train(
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


def _model_config(vocab_size: int) -> dict[str, int | float]:
    return {
        "vocab_size": vocab_size,
        "d_model": D_MODEL,
        "n_heads": N_HEADS,
        "n_layers": N_LAYERS,
        "block_size": BLOCK_SIZE,
        "dropout": DROPOUT,
    }


def _validate_resume_checkpoint(
    checkpoint: dict[str, Any],
    tokenizer: BPETokenizer,
    saved_tokenizer: BPETokenizer,
) -> None:
    """Prevent resuming weights with a different vocabulary or architecture."""
    if (
        tokenizer.vocabulary != saved_tokenizer.vocabulary
        or tokenizer.merges != saved_tokenizer.merges
    ):
        raise ValueError(
            "The requested BPE tokenizer differs from the saved model tokenizer."
        )

    expected = _model_config(tokenizer.vocab_size)
    mismatches = [
        key for key, value in expected.items()
        if checkpoint.get(key) != value
    ]
    if mismatches:
        raise ValueError(
            "The saved checkpoint architecture is incompatible: "
            + ", ".join(mismatches)
        )
    if "model_state_dict" not in checkpoint or "validation_loss" not in checkpoint:
        raise ValueError("The saved checkpoint is missing required training state.")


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


def _resume_baseline(
    history: list[dict[str, float | int]],
    previous_best: float,
    *,
    reset: bool,
) -> tuple[list[dict[str, float | int]], float]:
    """Reset comparable metrics after a corpus refresh while retaining weights."""
    if reset:
        return [], float("inf")
    return history, float(previous_best)


def _load_history(history_path: Path) -> list[dict[str, float | int]]:
    if not history_path.is_file():
        return []
    try:
        payload = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(payload, list):
        return []
    return [
        item for item in payload
        if isinstance(item, dict)
        and isinstance(item.get("epoch"), int)
        and isinstance(item.get("train_loss"), (int, float))
        and isinstance(item.get("validation_loss"), (int, float))
    ]


def main(argv: list[str] | None = None) -> None:
    """Train from scratch or continue the compatible local checkpoint."""
    parser = argparse.ArgumentParser(
        description="Train the local Persian BPE Transformer."
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=STEPS_PER_EPOCH,
        help="Random training batches per epoch (not a full corpus pass).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the existing compatible local checkpoint.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override the default learning rate (0.0005 when resuming).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=4,
        help="Stop after this many consecutive epochs without validation improvement.",
    )
    parser.add_argument(
        "--reset-validation-baseline",
        action="store_true",
        help=(
            "When resuming on a refreshed dataset, keep model weights but "
            "start a new validation-loss baseline and history."
        ),
    )
    args = parser.parse_args(argv)

    if args.epochs < 1 or args.steps_per_epoch < 1 or args.patience < 1:
        parser.error("--epochs, --steps-per-epoch and --patience must be positive.")
    if args.learning_rate is not None and args.learning_rate <= 0:
        parser.error("--learning-rate must be positive.")
    if args.reset_validation_baseline and not args.resume:
        parser.error("--reset-validation-baseline requires --resume.")

    train_path = DATA_DIR / "train.txt"
    validation_path = DATA_DIR / "validation.txt"
    if not train_path.is_file() or not validation_path.is_file():
        raise FileNotFoundError(
            "Dataset files are missing. Run: python -m bamboai.prepare_data"
        )

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    history_path = MODEL_DIR / "training_history.json"
    checkpoint_path = MODEL_DIR / "model.pt"
    tokenizer_path = MODEL_DIR / "tokenizer.json"

    if args.resume and (
        not checkpoint_path.is_file() or not tokenizer_path.is_file()
    ):
        parser.error("No saved checkpoint and tokenizer were found to resume.")

    train_text = train_path.read_text(encoding="utf-8")
    validation_text = validation_path.read_text(encoding="utf-8")

    print("BamboAI | آموزش Transformer با توکن‌ساز BPE فارسی")
    try:
        tokenizer = _load_or_train_tokenizer(
            train_text,
            validation_text,
            tokenizer_path,
            resume=args.resume,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"Cannot load or train tokenizer: {exc}")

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

    history = _load_history(history_path) if args.resume else []
    best_validation_loss = float("inf")

    if args.resume:
        try:
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=True
            )
            # The tokenizer was loaded from this exact saved tokenizer file above.
            _validate_resume_checkpoint(checkpoint, tokenizer, tokenizer)
            model.load_state_dict(checkpoint["model_state_dict"])
            best_validation_loss = float(checkpoint["validation_loss"])
            history, best_validation_loss = _resume_baseline(
                history,
                best_validation_loss,
                reset=args.reset_validation_baseline,
            )
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            parser.error(f"Cannot safely resume checkpoint: {exc}")

        if args.reset_validation_baseline:
            backup_paths = (
                (checkpoint_path, MODEL_DIR / "model_before_corpus_refresh.pt"),
                (tokenizer_path, MODEL_DIR / "tokenizer_before_corpus_refresh.json"),
                (history_path, MODEL_DIR / "training_history_before_corpus_refresh.json"),
            )
            for source, backup in backup_paths:
                if source.is_file() and not backup.exists():
                    shutil.copy2(source, backup)
            print(
                "داده‌ها به‌روزرسانی شده‌اند؛ وزن‌های مدل حفظ می‌شوند، "
                "اما تاریخچه و معیار اعتبارسنجی از نو آغاز می‌شوند."
            )

        print(
            f"ادامه از مدل ذخیره‌شده؛ بهترین خطای قبلی: "
            f"{best_validation_loss:.4f}"
        )
    elif checkpoint_path.is_file():
        print(
            "هشدار: اجرای بدون --resume از ابتدا شروع می‌شود و "
            "ممکن است checkpoint قبلی را جایگزین کند."
        )

    learning_rate = args.learning_rate
    if learning_rate is None:
        learning_rate = RESUME_LEARNING_RATE if args.resume else LEARNING_RATE

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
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
    print(f"گام‌های هر دوره: {args.steps_per_epoch}")
    print(f"نرخ یادگیری: {learning_rate}")
    print(f"بودجه این اجرا: {args.epochs * args.steps_per_epoch:,} گام")
    print("-" * 58)

    stale_epochs = 0
    first_epoch_number = max(
        (int(item["epoch"]) for item in history), default=0
    ) + 1

    for local_epoch in range(1, args.epochs + 1):
        epoch_number = first_epoch_number + local_epoch - 1
        model.train()
        total_loss = 0.0
        interval_loss = 0.0

        for step in range(1, args.steps_per_epoch + 1):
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
            interval_loss += loss.item()
            if step % LOG_INTERVAL == 0 or step == args.steps_per_epoch:
                interval_steps = min(LOG_INTERVAL, step % LOG_INTERVAL or LOG_INTERVAL)
                print(
                    f"Epoch {epoch_number} | گام {step}/{args.steps_per_epoch} "
                    f"| loss={interval_loss / interval_steps:.4f}",
                    flush=True,
                )
                interval_loss = 0.0

        train_loss = total_loss / args.steps_per_epoch
        validation_loss = _evaluate(model, validation_ids, criterion)
        history.append(
            {
                "epoch": epoch_number,
                "train_loss": round(train_loss, 5),
                "validation_loss": round(validation_loss, 5),
            }
        )
        print(
            f"Epoch {epoch_number} | "
            f"train_loss={train_loss:.4f} | "
            f"validation_loss={validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            stale_epochs = 0
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            tokenizer.save(tokenizer_path)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    **_model_config(tokenizer.vocab_size),
                    "epoch": epoch_number,
                    "validation_loss": validation_loss,
                },
                checkpoint_path,
            )
            print("بهترین checkpoint به‌روزرسانی شد.")
        else:
            stale_epochs += 1
            print(
                f"بهبودی در اعتبارسنجی دیده نشد ({stale_epochs}/{args.patience})."
            )

        if stale_epochs >= args.patience:
            print("توقف زودهنگام: خطای اعتبارسنجی بهبود پیدا نکرد.")
            break

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    history_path.write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("-" * 58)
    print("آموزش Transformer تمام شد.")
    print(f"بهترین خطای اعتبارسنجی: {best_validation_loss:.4f}")
    print(f"مدل و توکن‌ساز ذخیره شدند: {MODEL_DIR}")


if __name__ == "__main__":
    main()
