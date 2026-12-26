"""Reproducible, resumable V2.1 CPU pretraining for BamboAI."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from .bpe_tokenizer import BPETokenizer, MAX_BPE_MERGES
from .model_config_v2 import build_config_v2
from .token_cache import load_or_encode_token_ids
from .transformer_v2 import TransformerV2


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets" / "processed_v2_1" / "fa" / "pretraining"
MODEL_DIR = ROOT / "models" / "fa_transformer_v2_1"
CACHE_DIR = MODEL_DIR / "token_cache"
TRAIN_PATH = DATA_DIR / "train.txt"
VALIDATION_PATH = DATA_DIR / "validation.txt"
TEST_PATH = DATA_DIR / "test.txt"
SFT_TRAIN_PATH = ROOT / "datasets" / "processed_v2_1" / "fa" / "instructions" / "train.jsonl"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"
LAST_CHECKPOINT_PATH = MODEL_DIR / "last.pt"
BEST_CHECKPOINT_PATH = MODEL_DIR / "best.pt"
HISTORY_PATH = MODEL_DIR / "training_history.json"

DEFAULT_PROFILE = "cpu_pilot"
DEFAULT_EPOCHS = 1
DEFAULT_STEPS_PER_EPOCH = 500
DEFAULT_BATCH_SIZE = 1
DEFAULT_LEARNING_RATE = 0.0003
DEFAULT_BPE_MERGES = 8192
DEFAULT_BPE_MAX_CHARS = 2_000_000
DEFAULT_WARMUP_STEPS = 100
DEFAULT_SCHEDULE_TOTAL_STEPS = 100_000
DEFAULT_MIN_LR_RATIO = 0.1
DEFAULT_SAVE_STEPS = 250
VALIDATION_TOKENS = 100_000
LOG_INTERVAL = 10
SEED = 42


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    validation_text: str,
    tokenizer_path: Path,
    *,
    additional_text_for_alphabet: str,
    merges: int,
    max_train_chars: int,
    force: bool,
) -> BPETokenizer:
    if tokenizer_path.is_file() and not force:
        print("توکن‌ساز مستقل V2.1 بارگذاری شد.")
        return BPETokenizer.load(tokenizer_path)

    print(
        f"آموزش BPE V2.1: حداکثر {min(len(train_text), max_train_chars):,} "
        f"کاراکتر | حداکثر {merges:,} ادغام"
    )
    tokenizer = BPETokenizer.train(
        train_text,
        validation_text=validation_text,
        additional_text_for_alphabet=additional_text_for_alphabet,
        num_merges=merges,
        max_train_chars=max_train_chars,
        include_chat_tokens=True,
        progress_callback=lambda current, total, best: (
            print(
                f"BPE {current}/{total} | فراوانی جفت برتر: {best:,}",
                flush=True,
            )
            if current == 1 or current % 128 == 0 or current == total
            else None
        ),
    )
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tokenizer_path.with_name(tokenizer_path.name + ".tmp")
    tokenizer.save(temporary)
    temporary.replace(tokenizer_path)
    return tokenizer



def _read_sft_training_text(path: Path) -> str:
    """Read only SFT training messages for tokenizer character coverage."""
    contents: list[str] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid SFT JSONL at line {line_number}: {exc}") from exc
            messages = row.get("messages") if isinstance(row, dict) else None
            if not isinstance(messages, list):
                raise ValueError(f"Invalid SFT conversation at line {line_number}.")
            for message in messages:
                if (
                    not isinstance(message, dict)
                    or message.get("role") not in ("user", "assistant")
                    or not isinstance(message.get("content"), str)
                ):
                    raise ValueError(f"Invalid SFT message at line {line_number}.")
                contents.append(message["content"])
    if not contents:
        raise ValueError(f"No SFT training message text found in {path}.")
    return "\\n".join(contents)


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
        else f"توکن‌های {split} ساخته و در کش V2.1 ذخیره شدند."
    )
    return ids


def _sample_batch(
    ids: torch.Tensor,
    batch_size: int,
    block_size: int,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = ids.numel() - block_size - 1
    if max_start < 0:
        raise ValueError(
            f"Not enough tokens ({ids.numel()}) for context length {block_size}."
        )
    starts = torch.randint(
        0, max_start + 1, (batch_size,), generator=generator
    )
    inputs = torch.stack([ids[start : start + block_size] for start in starts])
    targets = torch.stack(
        [ids[start + 1 : start + block_size + 1] for start in starts]
    )
    return inputs, targets


def _evaluation_windows(
    token_count: int,
    block_size: int,
    max_tokens: int,
) -> list[tuple[int, int]]:
    if token_count < 2:
        raise ValueError("At least two validation tokens are required.")
    if max_tokens < 0:
        raise ValueError("max_tokens cannot be negative.")
    available = token_count - 1
    if max_tokens == 0 or max_tokens >= available:
        return [
            (start, min(block_size, available - start))
            for start in range(0, available, block_size)
        ]
    count = min(math.ceil(max_tokens / block_size), math.ceil(available / block_size))
    max_start = max(0, token_count - block_size - 1)
    starts = (
        [max_start // 2] if count == 1 else
        [round(i * max_start / (count - 1)) for i in range(count)]
    )
    return [(start, block_size) for start in starts]


@torch.no_grad()
def _evaluate(
    model: TransformerV2,
    ids: torch.Tensor,
    *,
    batch_size: int,
    max_tokens: int = VALIDATION_TOKENS,
) -> float:
    """Evaluate the same fixed, evenly spaced validation positions each epoch."""
    windows = _evaluation_windows(ids.numel(), model.block_size, max_tokens)
    previous_mode = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    lengths = sorted({length for _, length in windows})
    for length in lengths:
        starts = [start for start, size in windows if size == length]
        for offset in range(0, len(starts), batch_size):
            batch_starts = starts[offset:offset + batch_size]
            inputs = torch.stack([
                ids[start:start + length] for start in batch_starts
            ])
            targets = torch.stack([
                ids[start + 1:start + length + 1] for start in batch_starts
            ])
            logits = model(inputs)
            flat_logits = logits.reshape(-1, model.vocab_size)
            flat_targets = targets.reshape(-1)
            total_loss += F.cross_entropy(
                flat_logits, flat_targets, reduction="sum"
            ).item()
            total_tokens += flat_targets.numel()
    if previous_mode:
        model.train()
    if not total_tokens:
        raise ValueError("No validation targets were evaluated.")
    return total_loss / total_tokens


def _scheduled_learning_rate(
    step: int,
    base_lr: float,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = DEFAULT_MIN_LR_RATIO,
) -> float:
    """Linear warmup followed by cosine decay."""
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * step / warmup_steps
    if total_steps <= warmup_steps:
        return base_lr * min_lr_ratio
    progress = min(1.0, max(0.0, (step - warmup_steps) / (total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _write_history(path: Path, history: list[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _save_checkpoint(
    path: Path,
    model: TransformerV2,
    optimizer: torch.optim.Optimizer,
    *,
    config: dict[str, Any],
    epoch: int,
    step_in_epoch: int,
    global_step: int,
    epoch_loss_sum: float,
    epoch_loss_steps: int,
    train_loss: float | None,
    validation_loss: float | None,
    best_validation_loss: float,
    parameter_count: int,
    tokenizer_sha256: str,
    train_sha256: str,
    validation_sha256: str,
    test_sha256: str,
    epoch_finalized: bool,
    batch_generator: torch.Generator,
    base_learning_rate: float,
    warmup_steps: int,
    schedule_total_steps: int,
    steps_per_epoch: int,
) -> None:
    payload = {
        "version": 3,
        "model_type": "BamboAI-TransformerV2.1",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": config,
        **config,
        "epoch": epoch,
        "step_in_epoch": step_in_epoch,
        "global_step": global_step,
        "steps_per_epoch": steps_per_epoch,
        "epoch_loss_sum": epoch_loss_sum,
        "epoch_loss_steps": epoch_loss_steps,
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "best_validation_loss": best_validation_loss,
        "parameter_count": parameter_count,
        "tokenizer_sha256": tokenizer_sha256,
        "train_sha256": train_sha256,
        "validation_sha256": validation_sha256,
        "test_sha256": test_sha256,
        "epoch_finalized": epoch_finalized,
        "batch_generator_state": batch_generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "base_learning_rate": base_learning_rate,
        "warmup_steps": warmup_steps,
        "schedule_total_steps": schedule_total_steps,
        "data_source": "Digiato Persian pretraining pilot",
        "data_license": "CC-BY-NC-SA-4.0",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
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
    train_sha256: str,
    validation_sha256: str,
    test_sha256: str,
    batch_generator: torch.Generator,
) -> dict[str, Any]:
    """Restore a V2.1 checkpoint only when model, tokenizer and all splits match."""
    if checkpoint.get("version") != 3 or checkpoint.get("model_type") != "BamboAI-TransformerV2.1":
        raise ValueError("Checkpoint is not a supported BamboAI V2.1 run.")
    if checkpoint.get("model_config") != expected_config:
        raise ValueError("Checkpoint architecture does not match the selected profile.")
    if checkpoint.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError("Checkpoint tokenizer does not match the current tokenizer.")
    if checkpoint.get("train_sha256") != train_sha256:
        raise ValueError("Training data changed since this checkpoint was created.")
    if checkpoint.get("validation_sha256") != validation_sha256:
        raise ValueError("Validation data changed since this checkpoint was created.")
    if checkpoint.get("test_sha256") != test_sha256:
        raise ValueError("Test data changed since this checkpoint was created.")

    state = checkpoint.get("model_state_dict")
    optimizer_state = checkpoint.get("optimizer_state_dict")
    if not isinstance(state, dict) or not isinstance(optimizer_state, dict):
        raise ValueError("Checkpoint is missing model or optimizer state.")
    model.load_state_dict(state, strict=True)
    optimizer.load_state_dict(optimizer_state)

    batch_state = checkpoint.get("batch_generator_state")
    torch_state = checkpoint.get("torch_rng_state")
    if not isinstance(batch_state, torch.Tensor) or not isinstance(torch_state, torch.Tensor):
        raise ValueError("Checkpoint is missing reproducible RNG states.")
    batch_generator.set_state(batch_state)
    torch.set_rng_state(torch_state)

    epoch = checkpoint.get("epoch")
    step_in_epoch = checkpoint.get("step_in_epoch")
    global_step = checkpoint.get("global_step")
    if not all(isinstance(value, int) and value >= 0 for value in (epoch, step_in_epoch, global_step)):
        raise ValueError("Checkpoint training position is invalid.")
    if epoch < 1:
        raise ValueError("Checkpoint epoch is invalid.")
    return {
        "epoch": epoch,
        "step_in_epoch": step_in_epoch,
        "global_step": global_step,
        "epoch_loss_sum": float(checkpoint.get("epoch_loss_sum", 0.0)),
        "epoch_loss_steps": int(checkpoint.get("epoch_loss_steps", 0)),
        "best_validation_loss": float(checkpoint.get(
            "best_validation_loss",
            checkpoint.get("validation_loss", float("inf"))
        )),
        "base_learning_rate": float(checkpoint["base_learning_rate"]),
        "warmup_steps": int(checkpoint["warmup_steps"]),
        "schedule_total_steps": int(checkpoint["schedule_total_steps"]),
        "steps_per_epoch": int(checkpoint["steps_per_epoch"]),
        "epoch_finalized": bool(checkpoint.get("epoch_finalized", False)),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train the isolated, resumable BamboAI V2.1 language model."
    )
    parser.add_argument("--profile", choices=("cpu_pilot", "mid_stage", "target_100m"), default=DEFAULT_PROFILE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS,
                        help="Number of additional completed epochs when resuming.")
    parser.add_argument("--steps-per-epoch", type=int, default=DEFAULT_STEPS_PER_EPOCH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Optional LR override; omitted on resume preserves the saved schedule.")
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--schedule-total-steps", type=int, default=None)
    parser.add_argument("--bpe-merges", type=int, default=DEFAULT_BPE_MERGES)
    parser.add_argument("--bpe-max-chars", type=int, default=DEFAULT_BPE_MAX_CHARS)
    parser.add_argument("--save-steps", type=int, default=DEFAULT_SAVE_STEPS)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    if min(args.epochs, args.steps_per_epoch, args.batch_size, args.threads, args.save_steps) < 1:
        parser.error("epochs, steps-per-epoch, batch-size, threads and save-steps must be positive.")
    if args.learning_rate is not None and args.learning_rate <= 0:
        parser.error("--learning-rate must be positive.")
    if args.warmup_steps is not None and args.warmup_steps < 0:
        parser.error("--warmup-steps cannot be negative.")
    if args.schedule_total_steps is not None and args.schedule_total_steps < 1:
        parser.error("--schedule-total-steps must be positive.")
    if args.bpe_max_chars < 1 or not 0 <= args.bpe_merges <= MAX_BPE_MERGES:
        parser.error(f"BPE settings are invalid (merges must be 0..{MAX_BPE_MERGES}).")
    if args.resume and args.force:
        parser.error("--resume and --force cannot be used together.")

    required = (TRAIN_PATH, VALIDATION_PATH, TEST_PATH, SFT_TRAIN_PATH)
    if any(not path.is_file() for path in required):
        parser.error(
            "V2.1 train/validation/test files are missing. Run "
            "python -m bamboai.prepare_v2_pretraining first."
        )
    if args.resume and (not LAST_CHECKPOINT_PATH.is_file() or not TOKENIZER_PATH.is_file()):
        parser.error("--resume requires V2.1 last.pt and tokenizer.json.")
    if (LAST_CHECKPOINT_PATH.exists() or BEST_CHECKPOINT_PATH.exists()) and not (args.force or args.resume):
        parser.error(
            f"A V2.1 run already exists in {MODEL_DIR}. Use --resume to continue, "
            "or archive the folder before using --force."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    train_text = TRAIN_PATH.read_text(encoding="utf-8")
    validation_text = VALIDATION_PATH.read_text(encoding="utf-8")
    instruction_training_text = _read_sft_training_text(SFT_TRAIN_PATH)
    tokenizer = _load_or_train_v2_tokenizer(
        train_text,
        validation_text,
        TOKENIZER_PATH,
        additional_text_for_alphabet=instruction_training_text,
        merges=args.bpe_merges,
        max_train_chars=args.bpe_max_chars,
        force=args.force,
    )
    instruction_ids = tokenizer.encode(instruction_training_text)
    unknown_instruction_tokens = sum(token_id == tokenizer.unk_id for token_id in instruction_ids)
    if unknown_instruction_tokens:
        raise ValueError(
            f"SFT training text contains {unknown_instruction_tokens:,} unknown tokens; "
            "rebuild the V2.1 tokenizer with --force before training."
        )
    print(
        f"SFT tokenizer coverage: {len(instruction_ids):,} tokens, "
        f"{unknown_instruction_tokens:,} unknown"
    )
    train_ids = _load_token_ids(TRAIN_PATH, tokenizer, "train")
    validation_ids = _load_token_ids(VALIDATION_PATH, tokenizer, "validation")

    config_obj = build_config_v2(args.profile, tokenizer.vocab_size)
    config = config_obj.to_dict()
    model = TransformerV2(config_obj)
    parameter_count = model.parameter_count()
    tokenizer_sha = _sha256_file(TOKENIZER_PATH)
    train_sha = _sha256_file(TRAIN_PATH)
    validation_sha = _sha256_file(VALIDATION_PATH)
    test_sha = _sha256_file(TEST_PATH)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=DEFAULT_LEARNING_RATE, weight_decay=0.1
    )
    batch_generator = torch.Generator(device="cpu")
    batch_generator.manual_seed(SEED)
    history: list[dict[str, Any]] = []
    first_epoch = 1
    start_step = 1
    global_step = 0
    epoch_loss_sum = 0.0
    epoch_loss_steps = 0
    best_validation_loss = float("inf")
    base_lr = args.learning_rate or DEFAULT_LEARNING_RATE
    warmup_steps = args.warmup_steps if args.warmup_steps is not None else DEFAULT_WARMUP_STEPS
    schedule_total_steps = (
        args.schedule_total_steps
        if args.schedule_total_steps is not None
        else DEFAULT_SCHEDULE_TOTAL_STEPS
    )
    saved_steps_per_epoch = args.steps_per_epoch

    if args.resume:
        try:
            checkpoint = torch.load(
                LAST_CHECKPOINT_PATH, map_location="cpu", weights_only=True
            )
            restored = _restore_checkpoint(
                checkpoint, model, optimizer,
                expected_config=config,
                tokenizer_sha256=tokenizer_sha,
                train_sha256=train_sha,
                validation_sha256=validation_sha,
                test_sha256=test_sha,
                batch_generator=batch_generator,
            )
            if restored["steps_per_epoch"] != args.steps_per_epoch:
                raise ValueError(
                    "steps-per-epoch differs from the saved run; resume with the original value."
                )
            base_lr = (
                args.learning_rate
                if args.learning_rate is not None
                else restored["base_learning_rate"]
            )
            warmup_steps = (
                args.warmup_steps
                if args.warmup_steps is not None
                else restored["warmup_steps"]
            )
            schedule_total_steps = (
                args.schedule_total_steps
                if args.schedule_total_steps is not None
                else restored["schedule_total_steps"]
            )
            for group in optimizer.param_groups:
                group["lr"] = base_lr
            global_step = restored["global_step"]
            epoch_loss_sum = restored["epoch_loss_sum"]
            epoch_loss_steps = restored["epoch_loss_steps"]
            best_validation_loss = restored["best_validation_loss"]
            if restored["epoch_finalized"]:
                first_epoch = restored["epoch"] + 1
                start_step = 1
                epoch_loss_sum = 0.0
                epoch_loss_steps = 0
            else:
                first_epoch = restored["epoch"]
                start_step = restored["step_in_epoch"] + 1

            if HISTORY_PATH.is_file():
                try:
                    loaded_history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
                    if isinstance(loaded_history, list):
                        history = [item for item in loaded_history if isinstance(item, dict)]
                except (OSError, json.JSONDecodeError):
                    history = []
            print(
                f"Resume از epoch {restored['epoch']}، گام {restored['step_in_epoch']}؛ "
                f"global step={global_step:,} | LR پایه={base_lr:.7g}"
            )
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
            parser.error(f"Cannot safely resume V2.1 checkpoint: {exc}")

    end_epoch = first_epoch + args.epochs - 1
    print("BamboAI V2.1 | آموزش پیش‌آموزش قابل‌بازیابی")
    print(f"Profile: {args.profile} | vocab: {tokenizer.vocab_size:,}")
    print(f"پارامترها: {parameter_count:,} | train tokens: {train_ids.numel():,}")
    print(f"validation tokens: {validation_ids.numel():,} | context: {config_obj.block_size}")
    print(
        f"Warmup: {warmup_steps:,} | cosine horizon: {schedule_total_steps:,} "
        f"| save every {args.save_steps} steps"
    )
    print(f"مدل و داده قبلی محفوظ‌اند؛ خروجی این اجرا: {MODEL_DIR}")
    print("-" * 60)

    for epoch in range(first_epoch, end_epoch + 1):
        model.train()
        started = time.perf_counter()
        if epoch != first_epoch or start_step == 1:
            epoch_loss_sum = 0.0
            epoch_loss_steps = 0
        for step in range(start_step if epoch == first_epoch else 1, args.steps_per_epoch + 1):
            inputs, targets = _sample_batch(
                train_ids, args.batch_size, config_obj.block_size,
                generator=batch_generator,
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, tokenizer.vocab_size),
                targets.reshape(-1),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            global_step += 1
            current_lr = _scheduled_learning_rate(
                global_step, base_lr, warmup_steps, schedule_total_steps
            )
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            optimizer.step()

            epoch_loss_sum += float(loss.item())
            epoch_loss_steps += 1

            if step % LOG_INTERVAL == 0 or step == args.steps_per_epoch:
                elapsed = max(time.perf_counter() - started, 1e-9)
                seen_tokens = epoch_loss_steps * args.batch_size * config_obj.block_size
                print(
                    f"Epoch {epoch} | گام {step}/{args.steps_per_epoch} "
                    f"| loss={loss.item():.4f} | lr={current_lr:.7g} "
                    f"| سرعت میانگین={seen_tokens / elapsed:,.0f} توکن/ثانیه",
                    flush=True,
                )

            if step % args.save_steps == 0 or step == args.steps_per_epoch:
                _save_checkpoint(
                    LAST_CHECKPOINT_PATH, model, optimizer,
                    config=config, epoch=epoch, step_in_epoch=step,
                    global_step=global_step, epoch_loss_sum=epoch_loss_sum,
                    epoch_loss_steps=epoch_loss_steps, train_loss=None,
                    validation_loss=None, best_validation_loss=best_validation_loss,
                    parameter_count=parameter_count, tokenizer_sha256=tokenizer_sha,
                    train_sha256=train_sha, validation_sha256=validation_sha,
                    test_sha256=test_sha, epoch_finalized=False,
                    batch_generator=batch_generator, base_learning_rate=base_lr,
                    warmup_steps=warmup_steps, schedule_total_steps=schedule_total_steps,
                    steps_per_epoch=args.steps_per_epoch,
                )

        train_loss = epoch_loss_sum / max(1, epoch_loss_steps)
        validation_loss = _evaluate(
            model, validation_ids, batch_size=args.batch_size,
            max_tokens=VALIDATION_TOKENS,
        )
        improved = validation_loss < best_validation_loss
        if improved:
            best_validation_loss = validation_loss

        record = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": round(train_loss, 6),
            "validation_loss": round(validation_loss, 6),
            "learning_rate": current_lr,
            "seconds": round(time.perf_counter() - started, 2),
        }
        history = [item for item in history if item.get("epoch") != epoch]
        history.append(record)
        history.sort(key=lambda item: int(item.get("epoch", 0)))
        _write_history(HISTORY_PATH, history)

        # Mark the epoch complete in last.pt. Resume now starts at the next epoch.
        _save_checkpoint(
            LAST_CHECKPOINT_PATH, model, optimizer,
            config=config, epoch=epoch, step_in_epoch=args.steps_per_epoch,
            global_step=global_step, epoch_loss_sum=epoch_loss_sum,
            epoch_loss_steps=epoch_loss_steps, train_loss=train_loss,
            validation_loss=validation_loss, best_validation_loss=best_validation_loss,
            parameter_count=parameter_count, tokenizer_sha256=tokenizer_sha,
            train_sha256=train_sha, validation_sha256=validation_sha,
            test_sha256=test_sha, epoch_finalized=True,
            batch_generator=batch_generator, base_learning_rate=base_lr,
            warmup_steps=warmup_steps, schedule_total_steps=schedule_total_steps,
            steps_per_epoch=args.steps_per_epoch,
        )
        if improved:
            _save_checkpoint(
                BEST_CHECKPOINT_PATH, model, optimizer,
                config=config, epoch=epoch, step_in_epoch=args.steps_per_epoch,
                global_step=global_step, epoch_loss_sum=epoch_loss_sum,
                epoch_loss_steps=epoch_loss_steps, train_loss=train_loss,
                validation_loss=validation_loss, best_validation_loss=best_validation_loss,
                parameter_count=parameter_count, tokenizer_sha256=tokenizer_sha,
                train_sha256=train_sha, validation_sha256=validation_sha,
                test_sha256=test_sha, epoch_finalized=True,
                batch_generator=batch_generator, base_learning_rate=base_lr,
                warmup_steps=warmup_steps, schedule_total_steps=schedule_total_steps,
                steps_per_epoch=args.steps_per_epoch,
            )

        print(
            f"Epoch {epoch} | train_loss={train_loss:.4f} "
            f"| validation_loss={validation_loss:.4f} "
            f"| بهترین={best_validation_loss:.4f} "
            f"| checkpoint={'best و last' if improved else 'last'}"
        )
        start_step = 1
        epoch_loss_sum = 0.0
        epoch_loss_steps = 0

    print("-" * 60)
    print(f"بهترین validation loss: {best_validation_loss:.4f}")
    print(f"آخرین checkpoint: {LAST_CHECKPOINT_PATH}")
    print(f"بهترین checkpoint: {BEST_CHECKPOINT_PATH}")
    print(f"تاریخچه آموزش: {HISTORY_PATH}")


if __name__ == "__main__":
    main()
