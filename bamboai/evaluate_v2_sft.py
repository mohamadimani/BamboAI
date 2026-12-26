"""Evaluate a selected BamboAI V2.1 SFT checkpoint on the held-out conversation test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from .bpe_tokenizer import BPETokenizer
from .model_config_v2 import ModelConfigV2
from .train_v2_sft import evaluate_sft, load_examples, sha256_file
from .transformer_v2 import TransformerV2


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "fa_transformer_v2_1_sft"
DATA_DIR = ROOT / "datasets" / "processed_v2_1" / "fa" / "instructions"
PRETRAIN_TOKENIZER = ROOT / "models" / "fa_transformer_v2_1" / "tokenizer.json"
DEFAULT_CHECKPOINT = MODEL_DIR / "best_sft.pt"
DEFAULT_TEST = DATA_DIR / "test.jsonl"
DEFAULT_OUTPUT = MODEL_DIR / "test_evaluation.json"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate assistant-only loss on the held-out SFT test split."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", type=Path, default=PRETRAIN_TOKENIZER)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    if min(args.batch_size, args.threads) < 1:
        parser.error("--batch-size and --threads must be positive.")
    for path in (args.checkpoint, args.tokenizer, args.test):
        if not path.is_file():
            parser.error(f"Required file not found: {path}")

    try:
        torch.set_num_threads(args.threads)
        checkpoint: dict[str, Any] = torch.load(
            args.checkpoint, map_location="cpu", weights_only=True
        )
        if (
            checkpoint.get("version") != 1
            or checkpoint.get("model_type") != "BamboAI-TransformerV2.1-SFT"
        ):
            raise ValueError("Unsupported SFT checkpoint.")
        tokenizer_sha = sha256_file(args.tokenizer)
        if checkpoint.get("tokenizer_sha256") != tokenizer_sha:
            raise ValueError("SFT checkpoint and tokenizer do not match.")
        test_sha = sha256_file(args.test)
        if checkpoint.get("heldout_test_sha256") != test_sha:
            raise ValueError("Test split changed after SFT checkpoint selection.")

        tokenizer = BPETokenizer.load(args.tokenizer)
        config_data = checkpoint.get("model_config")
        if not isinstance(config_data, dict):
            raise ValueError("SFT checkpoint is missing model configuration.")
        config = ModelConfigV2(**config_data)
        model = TransformerV2(config)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        examples = load_examples(args.test, tokenizer)
        loss, assistant_tokens = evaluate_sft(
            model, examples,
            batch_size=args.batch_size,
            block_size=config.block_size,
            pad_id=tokenizer.token_to_id["<pad>"],
        )
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    report = {
        "model_type": checkpoint["model_type"],
        "checkpoint_epoch": checkpoint.get("epoch"),
        "parameter_count": model.parameter_count(),
        "test_sha256": test_sha,
        "test_conversations": len(examples),
        "assistant_target_tokens": assistant_tokens,
        "assistant_test_loss": loss,
        "assistant_test_perplexity": float(torch.exp(torch.tensor(loss)).item()),
        "test_used_for_checkpoint_selection": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)

    print("BamboAI V2.1 | ارزیابی مستقل SFT")
    print(f"مکالمات آزمون: {len(examples):,}")
    print(f"توکن‌های پاسخ دستیار: {assistant_tokens:,}")
    print(f"Assistant Test Loss: {loss:.4f}")
    print(f"Assistant Test Perplexity: {report['assistant_test_perplexity']:.2f}")
    print(f"گزارش ذخیره شد: {args.output}")


if __name__ == "__main__":
    main()
