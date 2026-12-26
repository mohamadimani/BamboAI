"""Generate fixed Persian benchmark responses from a selected BamboAI V2.1 SFT checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from .bpe_tokenizer import BPETokenizer
from .model_config_v2 import ModelConfigV2
from .train_v2_sft import sha256_file
from .transformer_v2 import TransformerV2


ROOT = Path(__file__).resolve().parent.parent
EVALUATION_DIR = ROOT / "evaluation"
PROMPT_PATH = EVALUATION_DIR / "fa_prompts_v2.jsonl"
PRETRAIN_DIR = ROOT / "models" / "fa_transformer_v2_1"
SFT_DIR = ROOT / "models" / "fa_transformer_v2_1_sft"
DEFAULT_CHECKPOINT = SFT_DIR / "best_sft.pt"
DEFAULT_TOKENIZER = PRETRAIN_DIR / "tokenizer.json"
DEFAULT_OUTPUT = SFT_DIR / "fa_prompts_responses.jsonl"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the same 100 Persian prompts on a selected V2.1 SFT model."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--prompts", type=Path, default=PROMPT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=0,
                        help="Maximum prompts; 0 means all prompts.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    if args.limit < 0 or args.max_new_tokens < 1:
        parser.error("--limit cannot be negative and --max-new-tokens must be positive.")
    if args.temperature <= 0 or args.top_k < 1 or args.threads < 1:
        parser.error("temperature, top-k and threads must be positive.")
    for path in (args.checkpoint, args.tokenizer, args.prompts):
        if not path.is_file():
            parser.error(f"Required file not found: {path}")

    try:
        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        checkpoint: dict[str, Any] = torch.load(
            args.checkpoint, map_location="cpu", weights_only=True
        )
        if (
            checkpoint.get("version") != 1
            or checkpoint.get("model_type") != "BamboAI-TransformerV2.1-SFT"
        ):
            raise ValueError("Prompt benchmark requires a V2.1 SFT checkpoint.")
        tokenizer_sha = sha256_file(args.tokenizer)
        if checkpoint.get("tokenizer_sha256") != tokenizer_sha:
            raise ValueError("SFT checkpoint and tokenizer do not match.")

        tokenizer = BPETokenizer.load(args.tokenizer)
        required = ("<bos>", "<user>", "<assistant>", "<end>")
        missing = [marker for marker in required if marker not in tokenizer.token_to_id]
        if missing:
            raise ValueError(f"Tokenizer is missing chat markers: {missing}")

        config_data = checkpoint.get("model_config")
        if not isinstance(config_data, dict):
            raise ValueError("Checkpoint is missing model configuration.")
        config = ModelConfigV2(**config_data)
        model = TransformerV2(config)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()

        with args.prompts.open("r", encoding="utf-8") as stream:
            prompts = [json.loads(line) for line in stream if line.strip()]
        prompt_sha = sha256_file(args.prompts)
        if args.limit:
            prompts = prompts[:args.limit]
        if not prompts:
            raise ValueError("Prompt set is empty.")

        special = tokenizer.token_to_id
        blocked_ids = tuple(
            special[name]
            for name in ("<pad>", "<unk>", "<bos>", "<eos>", "<user>", "<assistant>")
            if name in special
        )
        rows: list[dict[str, Any]] = []
        for index, record in enumerate(prompts, start=1):
            prompt = record.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Invalid prompt record at position {index}.")
            ids = [
                special["<bos>"],
                special["<user>"],
                *tokenizer.encode(prompt),
                special["<end>"],
                special["<assistant>"],
            ]
            generated = model.generate(
                torch.tensor(ids, dtype=torch.long),
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                eos_id=special["<end>"],
                additional_special_ids=blocked_ids,
            )
            response_ids = generated[len(ids):].tolist()
            response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
            rows.append({
                "id": record.get("id", index),
                "category": record.get("category", "uncategorized"),
                "prompt": prompt,
                "response": response,
            })
            if index == 1 or index % 5 == 0 or index == len(prompts):
                print(
                    f"تولید پاسخ‌های ارزیابی: {index}/{len(prompts)}",
                    flush=True,
                )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(args.output)

        manifest = {
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "tokenizer_sha256": tokenizer_sha,
            "prompt_file_sha256": prompt_sha,
            "prompt_count": len(rows),
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "seed": args.seed,
            "responses_file": args.output.name,
            "human_scoring_required": True,
        }
        manifest_path = args.output.with_suffix(".manifest.json")
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    print(f"پاسخ‌های ارزیابی ذخیره شد: {args.output}")
    print(f"مشخصات اجرا ذخیره شد: {manifest_path}")


if __name__ == "__main__":
    main()
