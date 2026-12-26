"""Train the independent BamboAI V2 language model on the local Digiato pilot."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from .bpe_tokenizer import BPETokenizer
from .model_config_v2 import build_config_v2
from .token_cache import load_or_encode_token_ids
from .transformer_v2 import TransformerV2


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets" / "processed_v2" / "fa" / "pretraining"
MODEL_DIR = ROOT / "models" / "fa_transformer_v2"
CACHE_DIR = MODEL_DIR / "token_cache"
TRAIN_PATH = DATA_DIR / "train.txt"
VALIDATION_PATH = DATA_DIR / "validation.txt"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"
CHECKPOINT_PATH = MODEL_DIR / "model.pt"
HISTORY_PATH = MODEL_DIR / "training_history.json"

DEFAULT_PROFILE = "cpu_pilot"
DEFAULT_EPOCHS = 1
DEFAULT_STEPS_PER_EPOCH = 40
DEFAULT_BATCH_SIZE = 2
DEFAULT_LEARNING_RATE = 0.0003
DEFAULT_BPE_MERGES = 512
DEFAULT_BPE_MAX_CHARS = 2_000_000
VALIDATION_STEPS = 12
LOG_INTERVAL = 10
SEED = 42


def _progress(label: str):
    def report(current: int, total: int) -> None:
        if total:
            percent = current * 100 // total
            print(
                f"توکن‌سازی {label}: {percent}% ({current:,}/{total:,} کاراکتر)",
                flush=True,
            )
    return report


def _load_or_train_v2_tokenizer(
    train_text: str,
    tokenizer_path: Path,
    *,
    merges: int,
    max_train_chars: int,
    force: bool,
) -> BPETokenizer:
    if tokenizer_path.is_file() and not force:
        print("توکن‌ساز مستقل V2 از پوشه مدل V2 بارگذاری شد.")
        return BPETokenizer.load(tokenizer_path)

    print(
        f"آموزش BPE مستقل V2: حداکثر {min(len(train_text), max_train_chars):,} "
        f"کاراکتر | حداکثر {merges:,} ادغام"
    )
    tokenizer = BPETokenizer.train(
        train_text,
        num_merges=merges,
        max_train_chars=max_train_chars,
        progress_callback=lambda current, total, best: (
            print(
                f"BPE {current}/{total} | فراوانی جفت برتر: {best:,}",
                flush=True,
            )
            if current == 1 or current % 64 == 0 or current == total
            else None
        ),
    )
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tokenizer_path.with_name(tokenizer_path.name + ".tmp")
    tokenizer.save(temporary)
    temporary.replace(tokenizer_path)
    return tokenizer


def _load_token_ids(
    path: Path,
    tokenizer: BPETokenizer,
    split: str,
) -> torch.Tensor:
    ids, cache_hit = load_or_encode_token_ids(
        path,
        tokenizer,
        split,
        cache_dir=CACHE_DIR,
        progress_callback=_progress(split),
    )
    print(
        f"کش توکن‌های {split} استفاده شد."
        if cache_hit
        else f"توکن‌های {split} ساخته و در کش V2 ذخیره شدند."
    )
    return ids


def _sample_batch(
    ids: torch.Tensor,
    batch_size: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = ids.numel() - block_size - 1
    if max_start < 1:
        raise ValueError(
            f"Not enough tokens ({ids.numel()}) for context length {block_size}."
        )
    starts = torch.randint(0, max_start + 1, (batch_size,))
    inputs = torch.stack([ids[start : start + block_size] for start in starts])
    targets = torch.stack(
        [ids[start + 1 : start + block_size + 1] for start in starts]
    )
    return inputs, targets


@torch.no_grad()
def _evaluate(
    model: TransformerV2,
    ids: torch.Tensor,
    *,
    batch_size: int,
    steps: int = VALIDATION_STEPS,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for _ in range(steps):
        inputs, targets = _sample_batch(ids, batch_size, model.block_size)
        logits = model(inputs)
        loss = F.cross_entropy(
            logits.reshape(-1, model.vocab_size),
            targets.reshape(-1),
            reduction="sum",
        )
        total_loss += float(loss.item())
        total_tokens += targets.numel()
    return total_loss / total_tokens


def _save_checkpoint(
    path: Path,
    model: TransformerV2,
    optimizer: torch.optim.Optimizer,
    *,
    config: dict[str, Any],
    epoch: int,
    train_loss: float,
    validation_loss: float,
    best_validation_loss: float,
    parameter_count: int,
    tokenizer_sha256: str,
) -> None:
    payload = {
        "version": 2,
        "model_type": "BamboAI-TransformerV2",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": config,
        **config,
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "best_validation_loss": best_validation_loss,
        "parameter_count": parameter_count,
        "tokenizer_sha256": tokenizer_sha256,
        "data_source": "Digiato Persian pretraining pilot",
        "data_license": "CC-BY-NC-SA-4.0",
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _restore_checkpoint(
    checkpoint: dict[str, Any],
    model: TransformerV2,
    optimizer: torch.optim.Optimizer,
    *,
    expected_config: dict[str, Any],
    tokenizer_sha256: str,
) -> tuple[int, float]:
    """Restore only a V2 checkpoint with an identical config and tokenizer."""
    if checkpoint.get("version") != 2 or checkpoint.get("model_type") != "BamboAI-TransformerV2":
        raise ValueError("The checkpoint is not a supported BamboAI V2 model.")
    if checkpoint.get("model_config") != expected_config:
        raise ValueError("Checkpoint architecture does not match the selected V2 profile.")
    if checkpoint.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError("Checkpoint tokenizer does not match the current V2 tokenizer.")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint is missing model weights.")
    model.load_state_dict(state, strict=True)
    optimizer_state = checkpoint.get("optimizer_state_dict")
    if isinstance(optimizer_state, dict):
        optimizer.load_state_dict(optimizer_state)
    epoch = checkpoint.get("epoch")
    if not isinstance(epoch, int) or epoch < 1:
        raise ValueError("Checkpoint epoch is invalid.")
    best_loss = checkpoint.get("best_validation_loss", checkpoint.get("validation_loss"))
    if not isinstance(best_loss, (int, float)):
        raise ValueError("Checkpoint validation loss is invalid.")
    return epoch, float(best_loss)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train the independent BamboAI V2 language model."
    )
    parser.add_argument("--profile", choices=("cpu_pilot", "mid_stage", "target_100m"), default=DEFAULT_PROFILE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--steps-per-epoch", type=int, default=DEFAULT_STEPS_PER_EPOCH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--bpe-merges", type=int, default=DEFAULT_BPE_MERGES)
    parser.add_argument("--bpe-max-chars", type=int, default=DEFAULT_BPE_MAX_CHARS)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the current V2 checkpoint using its exact tokenizer and architecture.",
    )
    args = parser.parse_args(argv)

    if min(args.epochs, args.steps_per_epoch, args.batch_size, args.threads) < 1:
        parser.error("epochs, steps-per-epoch, batch-size and threads must be positive.")
    if args.learning_rate <= 0 or args.bpe_max_chars < 1:
        parser.error("learning-rate and bpe-max-chars must be positive.")
    if not 0 <= args.bpe_merges <= 4096:
        parser.error("--bpe-merges must be between 0 and 4096.")
    if args.resume and args.force:
        parser.error("--resume and --force cannot be used together.")

    if not TRAIN_PATH.is_file() or not VALIDATION_PATH.is_file():
        parser.error(
            "V2 pretraining files are missing. Run "
            "python -m bamboai.prepare_v2_pretraining first."
        )
    if args.resume and (not CHECKPOINT_PATH.is_file() or not TOKENIZER_PATH.is_file()):
        parser.error("--resume requires an existing V2 checkpoint and tokenizer.")
    if CHECKPOINT_PATH.exists() and not (args.force or args.resume):
        parser.error(
            f"{CHECKPOINT_PATH} already exists. Use --resume to continue training, "
            "or --force to start a new V2 run."
        )

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_text = TRAIN_PATH.read_text(encoding="utf-8")
    print("BamboAI V2 | آموزش آزمایشی مدل زبانی")
    tokenizer = _load_or_train_v2_tokenizer(
        train_text,
        TOKENIZER_PATH,
        merges=args.bpe_merges,
        max_train_chars=args.bpe_max_chars,
        force=args.force,
    )
    validation_text = VALIDATION_PATH.read_text(encoding="utf-8")
    train_ids = _load_token_ids(TRAIN_PATH, tokenizer, "train")
    validation_ids = _load_token_ids(VALIDATION_PATH, tokenizer, "validation")

    config_obj = build_config_v2(args.profile, tokenizer.vocab_size)
    config = config_obj.to_dict()
    model = TransformerV2(config_obj)
    parameter_count = model.parameter_count()
    tokenizer_sha256 = hashlib_sha256(TOKENIZER_PATH)

    print(f"پروفایل: {args.profile}")
    print(f"اندازه واژگان واقعی: {tokenizer.vocab_size:,}")
    print(f"تعداد پارامتر واقعی: {parameter_count:,}")
    print(f"توکن‌های آموزش: {train_ids.numel():,}")
    print(f"توکن‌های اعتبارسنجی: {validation_ids.numel():,}")
    print(f"زمینه: {config_obj.block_size} | batch: {args.batch_size}")
    print(f"دستگاه: CPU | threadها: {args.threads}")
    print(f"گام‌ها: {args.epochs * args.steps_per_epoch:,}")
    print("این checkpoint فقط متعلق به V2 است؛ V1 دست‌نخورده می‌ماند.")
    print("-" * 60)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.1,
    )
    best_validation_loss = float("inf")
    history: list[dict[str, float | int]] = []
    first_epoch = 1

    if args.resume:
        try:
            checkpoint = torch.load(
                CHECKPOINT_PATH, map_location="cpu", weights_only=True
            )
            previous_epoch, best_validation_loss = _restore_checkpoint(
                checkpoint,
                model,
                optimizer,
                expected_config=config,
                tokenizer_sha256=tokenizer_sha256,
            )
            first_epoch = previous_epoch + 1
            if HISTORY_PATH.is_file():
                try:
                    saved_history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
                    if isinstance(saved_history, list):
                        history = [
                            item for item in saved_history
                            if isinstance(item, dict)
                        ]
                except (OSError, json.JSONDecodeError):
                    history = []
            print(
                f"ادامه از epoch {previous_epoch}؛ "
                f"بهترین validation loss قبلی: {best_validation_loss:.4f}"
            )
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            parser.error(f"Cannot safely resume V2 checkpoint: {exc}")

    for epoch in range(first_epoch, first_epoch + args.epochs):
        model.train()
        total_loss = 0.0
        started = time.perf_counter()

        for step in range(1, args.steps_per_epoch + 1):
            inputs, targets = _sample_batch(
                train_ids, args.batch_size, config_obj.block_size
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, tokenizer.vocab_size),
                targets.reshape(-1),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item())

            if step % LOG_INTERVAL == 0 or step == args.steps_per_epoch:
                elapsed = max(time.perf_counter() - started, 1e-9)
                seen_tokens = step * args.batch_size * config_obj.block_size
                print(
                    f"Epoch {epoch} | گام {step}/{args.steps_per_epoch} "
                    f"| loss={loss.item():.4f} "
                    f"| سرعت میانگین={seen_tokens / elapsed:,.0f} توکن/ثانیه",
                    flush=True,
                )

        train_loss = total_loss / args.steps_per_epoch
        validation_loss = _evaluate(
            model,
            validation_ids,
            batch_size=args.batch_size,
        )
        elapsed = time.perf_counter() - started
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "validation_loss": round(validation_loss, 6),
                "seconds": round(elapsed, 2),
            }
        )
        print(
            f"Epoch {epoch} | train_loss={train_loss:.4f} "
            f"| validation_loss={validation_loss:.4f} "
            f"| زمان={elapsed:.1f}s"
        )

        improved = validation_loss < best_validation_loss
        if improved:
            best_validation_loss = validation_loss

        _save_checkpoint(
            CHECKPOINT_PATH,
            model,
            optimizer,
            config=config,
            epoch=epoch,
            train_loss=train_loss,
            validation_loss=validation_loss,
            best_validation_loss=best_validation_loss,
            parameter_count=parameter_count,
            tokenizer_sha256=tokenizer_sha256,
        )
        print(
            "checkpoint آخرین epoch ذخیره شد."
            if not improved
            else "checkpoint مستقل V2 با بهترین معیار جدید ذخیره شد."
        )

    HISTORY_PATH.write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("-" * 60)
    print("اجرای آزمایشی آموزش V2 تمام شد.")
    print(f"بهترین validation loss: {best_validation_loss:.4f}")
    print(f"checkpoint: {CHECKPOINT_PATH}")
    print("توجه: یک اجرای آزمایشی کوتاه است، نه آموزش نهایی مدل.")


def hashlib_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
