"""Assistant-only supervised fine-tuning for a pretrained BamboAI V2.1 model."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from .bpe_tokenizer import BPETokenizer, SPECIAL_TOKENS
from .model_config_v2 import ModelConfigV2
from .transformer_v2 import TransformerV2


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets" / "processed_v2_1" / "fa" / "instructions"
PRETRAIN_DIR = ROOT / "models" / "fa_transformer_v2_1"
OUTPUT_DIR = ROOT / "models" / "fa_transformer_v2_1_sft"
PRETRAIN_CHECKPOINT = PRETRAIN_DIR / "best.pt"
TOKENIZER_PATH = PRETRAIN_DIR / "tokenizer.json"
TRAIN_PATH = DATA_DIR / "train.jsonl"
VALIDATION_PATH = DATA_DIR / "validation.jsonl"
TEST_PATH = DATA_DIR / "test.jsonl"
USER_ID = SPECIAL_TOKENS.index("<user>")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode_conversation(
    messages: list[dict[str, str]],
    tokenizer: BPETokenizer,
) -> tuple[list[int], list[bool]]:
    """Encode role markers; supervise assistant text and its <end> marker only."""
    required = ("<bos>", "<user>", "<assistant>", "<end>")
    missing = [marker for marker in required if marker not in tokenizer.token_to_id]
    if missing:
        raise ValueError(f"Tokenizer is missing required SFT markers: {missing}")

    ids = [tokenizer.token_to_id["<bos>"]]
    target_mask = [False]
    for message in messages:
        role = message.get("role")
        if role not in ("user", "assistant"):
            raise ValueError(f"Unsupported role: {role!r}")
        ids.append(tokenizer.token_to_id[f"<{role}>"])
        target_mask.append(False)

        content_ids = tokenizer.encode(message.get("content", ""))
        ids.extend(content_ids)
        target_mask.extend([role == "assistant"] * len(content_ids))

        ids.append(tokenizer.token_to_id["<end>"])
        target_mask.append(role == "assistant")

    return ids, target_mask


def load_examples(
    path: Path,
    tokenizer: BPETokenizer,
) -> list[tuple[list[int], list[bool]]]:
    examples: list[tuple[list[int], list[bool]]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages") if isinstance(row, dict) else None
            if not isinstance(messages, list):
                raise ValueError(f"Invalid conversation at {path}:{line_number}")
            ids, mask = encode_conversation(messages, tokenizer)
            if any(mask[1:]):
                examples.append((ids, mask))
    if not examples:
        raise ValueError(f"No assistant-target conversations found in {path}")
    return examples


def fit_example(
    ids: list[int],
    mask: list[bool],
    block_size: int,
) -> tuple[list[int], list[bool]] | None:
    """Fit a conversation into the context without ever losing the question.

    Oldest turns are dropped first. If the last turn alone is too long, the end
    of its answer is cut. None means no answer token would fit after the prompt.
    """
    limit = block_size + 1  # inputs and targets are shifted by one
    if len(ids) <= limit:
        return ids, mask
    turns = [index for index, token in enumerate(ids) if token == USER_ID]
    if not turns:
        return None
    start = next(
        (turn for turn in turns if 1 + len(ids) - turn <= limit), turns[-1]
    )
    ids = ids[:1] + ids[start:]  # keep <bos>
    mask = mask[:1] + mask[start:]
    ids, mask = ids[:limit], mask[:limit]
    return (ids, mask) if any(mask) else None


def collate_batch(
    examples: list[tuple[list[int], list[bool]]],
    *,
    block_size: int,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad a batch and mask every non-assistant target."""
    if not examples:
        raise ValueError("Cannot collate an empty batch.")

    clipped: list[tuple[list[int], list[bool]]] = []
    for ids, mask in examples:
        if len(ids) != len(mask):
            raise ValueError("Token sequence and target mask lengths differ.")
        fitted = fit_example(ids, mask, block_size)
        if fitted is None:
            raise ValueError("The prompt alone does not fit in the context.")
        ids, mask = fitted
        if len(ids) < 2:
            raise ValueError("Conversation is too short after truncation.")
        clipped.append((ids, mask))

    width = max(len(ids) - 1 for ids, _ in clipped)
    inputs: list[list[int]] = []
    targets: list[list[int]] = []
    masks: list[list[bool]] = []
    for ids, mask in clipped:
        x = ids[:-1]
        y = ids[1:]
        target_mask = mask[1:]
        padding = width - len(x)
        inputs.append(x + [pad_id] * padding)
        targets.append(y + [pad_id] * padding)
        masks.append(target_mask + [False] * padding)

    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
        torch.tensor(masks, dtype=torch.bool),
    )


def assistant_only_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Cross-entropy over assistant response tokens and assistant <end> tokens."""
    if logits.shape[:2] != targets.shape or targets.shape != loss_mask.shape:
        raise ValueError("Logits, targets and loss mask have incompatible shapes.")
    count = int(loss_mask.sum().item())
    if count == 0:
        raise ValueError("Batch contains no assistant response targets.")
    losses = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    ).view_as(targets)
    return losses.masked_select(loss_mask).mean(), count


@torch.no_grad()
def evaluate_sft(
    model: TransformerV2,
    examples: list[tuple[list[int], list[bool]]],
    *,
    batch_size: int,
    block_size: int,
    pad_id: int,
) -> tuple[float, int]:
    previous_mode = model.training
    model.eval()
    examples = [e for e in examples if fit_example(*e, block_size) is not None]
    total_loss = 0.0
    total_targets = 0
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        inputs, targets, mask = collate_batch(
            batch, block_size=block_size, pad_id=pad_id
        )
        logits = model(inputs)
        losses = F.cross_entropy(
            logits.reshape(-1, model.vocab_size),
            targets.reshape(-1),
            reduction="none",
        ).view_as(targets)
        total_loss += float(losses.masked_select(mask).sum().item())
        total_targets += int(mask.sum().item())
    if previous_mode:
        model.train()
    if total_targets == 0:
        raise ValueError("Validation set contains no assistant response targets.")
    return total_loss / total_targets, total_targets


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Assistant-only SFT from a BamboAI V2.1 pretrained checkpoint."
    )
    parser.add_argument("--pretrained", type=Path, default=PRETRAIN_CHECKPOINT)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--validation", type=Path, default=VALIDATION_PATH)
    parser.add_argument("--test", type=Path, default=TEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps-per-epoch", type=int, default=0,
                        help="Optimizer steps per epoch; 0 means one full pass.")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    if args.steps_per_epoch < 0 or args.warmup_steps < 0:
        parser.error("steps-per-epoch and warmup-steps cannot be negative.")
    if min(args.epochs, args.batch_size, args.grad_accum,
           args.patience, args.threads) < 1:
        parser.error("epochs, batch-size, grad-accum, patience and threads must be positive.")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive.")
    for path in (args.pretrained, args.tokenizer, args.train,
                 args.validation, args.test):
        if not path.is_file():
            parser.error(f"Required SFT file not found: {path}")

    last_path = args.output_dir / "last_sft.pt"
    best_path = args.output_dir / "best_sft.pt"
    if (last_path.exists() or best_path.exists()) and not args.force:
        parser.error(f"SFT output already exists: {args.output_dir}. Archive it or use --force.")

    try:
        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        pretrain = torch.load(args.pretrained, map_location="cpu", weights_only=True)
        if pretrain.get("model_type") != "BamboAI-TransformerV2.1" or pretrain.get("version") != 3:
            raise ValueError("SFT requires a V2.1 pretraining checkpoint.")
        config_data = pretrain.get("model_config")
        if not isinstance(config_data, dict):
            raise ValueError("Pretraining checkpoint is missing model_config.")
        config = ModelConfigV2(**config_data)

        tokenizer_sha = sha256_file(args.tokenizer)
        if pretrain.get("tokenizer_sha256") != tokenizer_sha:
            raise ValueError("Pretraining checkpoint and tokenizer do not match.")
        tokenizer = BPETokenizer.load(args.tokenizer)
        if tokenizer.vocab_size != config.vocab_size:
            raise ValueError("Tokenizer vocabulary and pretrained model do not match.")

        model = TransformerV2(config)
        model.load_state_dict(pretrain["model_state_dict"], strict=True)
        # Fresh AdamW optimizer: do not inherit pretraining moments.
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=0.01
        )

        train_examples = load_examples(args.train, tokenizer)
        validation_examples = load_examples(args.validation, tokenizer)
        loaded = len(train_examples)
        train_examples = [
            e for e in train_examples
            if fit_example(*e, config.block_size) is not None
        ]
        if not train_examples:
            raise ValueError("No training conversation fits in the context.")
        steps_per_epoch = args.steps_per_epoch or -(
            -len(train_examples) // (args.batch_size * args.grad_accum)
        )
        global_step = 0
        queue: list[int] = []  # shuffled indices not yet used
        train_sha = sha256_file(args.train)
        validation_sha = sha256_file(args.validation)
        test_sha = sha256_file(args.test)  # Hold-out fingerprint only; never loaded for selection.
        generator = torch.Generator(device="cpu")
        generator.manual_seed(args.seed)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        history: list[dict[str, Any]] = []
        best_loss = float("inf")
        stale_epochs = 0
        pad_id = tokenizer.token_to_id["<pad>"]

        print("BamboAI V2.1 | SFT با ماسک پاسخ دستیار")
        print(f"Train conversations: {len(train_examples):,}")
        print(f"Validation conversations: {len(validation_examples):,}")
        print(f"Skipped (prompt too long): {loaded - len(train_examples):,}")
        print(f"Optimizer steps per epoch: {steps_per_epoch:,}")
        print("Test مستقل فقط fingerprint شده و در انتخاب checkpoint استفاده نمی‌شود.")
        print(f"Learning rate تازه: {args.learning_rate:.7g}")
        print("-" * 60, flush=True)

        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            running_targets = 0
            for step in range(1, steps_per_epoch + 1):
                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                step_targets = 0
                for _ in range(args.grad_accum):
                    if not queue:
                        queue = torch.randperm(
                            len(train_examples), generator=generator
                        ).tolist()
                    indices, queue = queue[:args.batch_size], queue[args.batch_size:]
                    inputs, targets, mask = collate_batch(
                        [train_examples[index] for index in indices],
                        block_size=config.block_size, pad_id=pad_id,
                    )
                    logits = model(inputs)
                    loss, target_count = assistant_only_loss(logits, targets, mask)
                    (loss * target_count).backward()
                    step_loss += float(loss.item()) * target_count
                    step_targets += target_count
                    # Stop at the end of a full pass so no example repeats in it.
                    if not queue and not args.steps_per_epoch:
                        break
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad /= step_targets  # token-weighted mean
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                global_step += 1
                warmup = min(1.0, global_step / max(1, args.warmup_steps))
                for group in optimizer.param_groups:
                    group["lr"] = args.learning_rate * warmup
                optimizer.step()

                running_loss += step_loss
                running_targets += step_targets
                if step == 1 or step % 50 == 0 or step == steps_per_epoch:
                    print(
                        f"Epoch {epoch} | گام {step}/{steps_per_epoch} "
                        f"| assistant_loss={step_loss / step_targets:.4f}",
                        flush=True,
                    )

            validation_loss, validation_targets = evaluate_sft(
                model, validation_examples, batch_size=args.batch_size,
                block_size=config.block_size, pad_id=pad_id,
            )
            train_loss = running_loss / max(1, running_targets)
            improved = validation_loss < best_loss
            if improved:
                best_loss = validation_loss
                stale_epochs = 0
            else:
                stale_epochs += 1

            record = {
                "epoch": epoch,
                "train_assistant_loss": train_loss,
                "validation_assistant_loss": validation_loss,
                "validation_assistant_tokens": validation_targets,
                "learning_rate": args.learning_rate,
            }
            history.append(record)
            payload = {
                "version": 1,
                "model_type": "BamboAI-TransformerV2.1-SFT",
                "model_state_dict": model.state_dict(),
                "model_config": config.to_dict(),
                "parameter_count": model.parameter_count(),
                "pretrained_checkpoint_sha256": sha256_file(args.pretrained),
                "tokenizer_sha256": tokenizer_sha,
                "train_sha256": train_sha,
                "validation_sha256": validation_sha,
                "heldout_test_sha256": test_sha,
                "epoch": epoch,
                "train_assistant_loss": train_loss,
                "validation_assistant_loss": validation_loss,
                "best_validation_assistant_loss": best_loss,
                "learning_rate": args.learning_rate,
            }
            save_targets = [last_path]
            if improved:
                save_targets.append(best_path)
            for path in save_targets:
                temporary = path.with_name(path.name + ".tmp")
                torch.save(payload, temporary)
                temporary.replace(path)

            history_path = args.output_dir / "sft_history.json"
            temporary_history = history_path.with_name(history_path.name + ".tmp")
            temporary_history.write_text(
                json.dumps(history, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary_history.replace(history_path)

            print(
                f"Epoch {epoch} | train_assistant_loss={train_loss:.4f} "
                f"| validation_assistant_loss={validation_loss:.4f} "
                f"| best={best_loss:.4f}"
            )
            if stale_epochs >= args.patience:
                print(f"Early stopping: {args.patience} epoch بدون بهبود.")
                break

        print(f"Best SFT checkpoint: {best_path}")
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
