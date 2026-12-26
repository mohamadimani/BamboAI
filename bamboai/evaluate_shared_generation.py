"""Generate matched continuation samples from the legacy V2 and V2.1 checkpoints.

Run from the repository root:
  python -m bamboai.evaluate_shared_generation
Optional sampling controls:
  --temperature 0.8 --top-k 40 --max-new-tokens 100
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from .bpe_tokenizer import BPETokenizer, SPECIAL_TOKENS
from .model_config_v2 import ModelConfigV2
from .transformer_v2 import TransformerV2


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS = (
    (
        "V2",
        ROOT / "models" / "fa_transformer_v2" / "model.pt",
        ROOT / "models" / "fa_transformer_v2" / "tokenizer.json",
        2,
        "BamboAI-TransformerV2",
    ),
    (
        "V2.1",
        ROOT / "models" / "fa_transformer_v2_1" / "best.pt",
        ROOT / "models" / "fa_transformer_v2_1" / "tokenizer.json",
        3,
        "BamboAI-TransformerV2.1",
    ),
)
DEFAULT_PROMPTS = (
    "هوش مصنوعی در سال‌های اخیر به یکی از مهم‌ترین",
    "شرکت‌های فناوری برای توسعه محصولات جدید خود",
    "دانشمندان در پژوهشی تازه اعلام کردند که",
    "گوشی‌های هوشمند جدید با قابلیت‌های",
    "یکی از مهم‌ترین چالش‌های صنعت خودرو",
    "در سال‌های گذشته، اینترنت اشیا نقش مهمی",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(
    name: str,
    checkpoint_path: Path,
    tokenizer_path: Path,
    expected_version: int,
    expected_model_type: str,
) -> tuple[TransformerV2, BPETokenizer, dict[str, Any]]:
    for path in (checkpoint_path, tokenizer_path):
        if not path.is_file():
            raise FileNotFoundError(f"{name}: required file not found: {path}")

    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    if checkpoint.get("version") != expected_version:
        raise ValueError(f"{name}: unexpected checkpoint version.")
    if checkpoint.get("model_type") != expected_model_type:
        raise ValueError(f"{name}: unexpected model type.")

    tokenizer_sha = sha256_file(tokenizer_path)
    if checkpoint.get("tokenizer_sha256") != tokenizer_sha:
        raise ValueError(f"{name}: checkpoint and tokenizer SHA-256 do not match.")

    config_data = checkpoint.get("model_config")
    if not isinstance(config_data, dict):
        raise ValueError(f"{name}: checkpoint is missing model_config.")
    config = ModelConfigV2(**config_data)

    tokenizer = BPETokenizer.load(tokenizer_path)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(f"{name}: tokenizer vocabulary does not match model config.")

    model = TransformerV2(config)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError(f"{name}: checkpoint is missing model weights.")
    model.load_state_dict(state, strict=True)
    model.eval()

    metadata = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "tokenizer": str(tokenizer_path),
        "tokenizer_sha256": tokenizer_sha,
        "epoch": checkpoint.get("epoch"),
        "global_step": checkpoint.get("global_step"),
        "parameter_count": model.parameter_count(),
        "vocab_size": tokenizer.vocab_size,
    }
    return model, tokenizer, metadata


def generate_samples(
    model: TransformerV2,
    tokenizer: BPETokenizer,
    prompts: tuple[str, ...],
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> list[str]:
    special = tokenizer.token_to_id
    eos_id = special.get("<eos>")
    blocked_ids = tuple(
        special[token]
        for token in SPECIAL_TOKENS
        if token in special and token != "<eos>"
    )

    rows: list[str] = []
    for index, prompt in enumerate(prompts, start=1):
        input_ids = tokenizer.encode(prompt)
        if not input_ids:
            raise ValueError(f"Prompt {index} produced no tokens.")

        # Reset the seed for each prompt so output is reproducible and does not
        # depend on which model was generated immediately before it.
        torch.manual_seed(seed + index)
        with torch.no_grad():
            generated = model.generate(
                torch.tensor(input_ids, dtype=torch.long),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                eos_id=eos_id,
                additional_special_ids=blocked_ids,
            )

        continuation = tokenizer.decode(
            generated[len(input_ids):].tolist(),
            skip_special_tokens=True,
        ).strip()
        rows.extend(
            [
                f"\n===== PROMPT {index} =====",
                f"شروع متن: {prompt}",
                f"ادامه مدل: {continuation}",
            ]
        )
        print(f"Generated {index}/{len(prompts)}", flush=True)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare V2 and V2.1 text continuation with matched prompts."
    )
    parser.add_argument("--v2-checkpoint", type=Path,
                        default=DEFAULT_MODELS[0][1])
    parser.add_argument("--v2-tokenizer", type=Path,
                        default=DEFAULT_MODELS[0][2])
    parser.add_argument("--v21-checkpoint", type=Path,
                        default=DEFAULT_MODELS[1][1])
    parser.add_argument("--v21-tokenizer", type=Path,
                        default=DEFAULT_MODELS[1][2])
    parser.add_argument("--prompt", action="append", dest="prompts",
                        help="A Persian continuation prompt; repeat to add more.")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "models" / "shared_generation_samples_sampled.txt",
    )
    args = parser.parse_args(argv)

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    if args.temperature <= 0:
        parser.error("--temperature must be positive.")
    if args.top_k < 1 or args.threads < 1:
        parser.error("--top-k and --threads must be positive.")

    prompts = tuple(args.prompts) if args.prompts else DEFAULT_PROMPTS
    if not prompts or any(not prompt.strip() for prompt in prompts):
        parser.error("At least one non-empty prompt is required.")

    try:
        torch.set_num_threads(args.threads)
        loaded = []
        for name, checkpoint_path, tokenizer_path, version, model_type in DEFAULT_MODELS:
            if name == "V2":
                checkpoint_path, tokenizer_path = (
                    args.v2_checkpoint, args.v2_tokenizer
                )
            else:
                checkpoint_path, tokenizer_path = (
                    args.v21_checkpoint, args.v21_tokenizer
                )
            model, tokenizer, metadata = load_model(
                name, checkpoint_path, tokenizer_path, version, model_type
            )
            loaded.append((name, model, tokenizer, metadata))

        output_lines = [
            "BamboAI | Matched continuation comparison",
            f"prompts={len(prompts)} | max_new_tokens={args.max_new_tokens} "
            f"| temperature={args.temperature} | top_k={args.top_k} "
            f"| seed={args.seed}",
        ]
        for name, model, tokenizer, _ in loaded:
            print(f"\n{name}: generating...", flush=True)
            output_lines.append(f"\n\n========== {name} ==========")
            output_lines.extend(
                generate_samples(
                    model,
                    tokenizer,
                    prompts,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    seed=args.seed,
                )
            )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(output_lines) + "\n", encoding="utf-8")

        manifest = {
            "prompts": list(prompts),
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "seed": args.seed,
            "threads": args.threads,
            "models": {name: metadata for name, _, _, metadata in loaded},
            "output": str(args.output),
        }
        manifest_path = args.output.with_suffix(".manifest.json")
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        parser.error(str(exc))

    print(f"\nSamples saved: {args.output}")
    print(f"Run manifest saved: {manifest_path}")


if __name__ == "__main__":
    main()
