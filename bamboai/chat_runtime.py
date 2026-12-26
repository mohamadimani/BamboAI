"""Select the best locally available BamboAI chat backend (V2.1 SFT, else V1)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch

from .bpe_tokenizer import BPETokenizer
from .model_config_v2 import ModelConfigV2
from .transformer_runtime import generate_continuation, load_model as load_v1_model
from .transformer_v2 import TransformerV2


ROOT = Path(__file__).resolve().parent.parent
V2_SFT_DIR = ROOT / "models" / "fa_transformer_v2_1_sft"
V2_PRETRAIN_DIR = ROOT / "models" / "fa_transformer_v2_1"
V2_SFT_CHECKPOINT = V2_SFT_DIR / "best_sft.pt"
V2_PRETRAIN_CHECKPOINT = V2_PRETRAIN_DIR / "best.pt"
V2_TOKENIZER = V2_PRETRAIN_DIR / "tokenizer.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_chat_backend() -> tuple[str, Any, BPETokenizer]:
    """Prefer a validated V2.1 SFT model; otherwise use the legacy V1 continuation model."""
    if V2_SFT_CHECKPOINT.is_file() and V2_TOKENIZER.is_file():
        checkpoint = torch.load(
            V2_SFT_CHECKPOINT, map_location="cpu", weights_only=True
        )
        if (
            checkpoint.get("version") != 1
            or checkpoint.get("model_type") != "BamboAI-TransformerV2.1-SFT"
        ):
            raise ValueError("The V2.1 SFT checkpoint has an unsupported format.")
        tokenizer_sha = sha256_file(V2_TOKENIZER)
        if checkpoint.get("tokenizer_sha256") != tokenizer_sha:
            raise ValueError("The V2.1 SFT checkpoint and tokenizer do not match.")

        tokenizer = BPETokenizer.load(V2_TOKENIZER)
        config_data = checkpoint.get("model_config")
        if not isinstance(config_data, dict):
            raise ValueError("The V2.1 SFT checkpoint is missing model configuration.")
        config = ModelConfigV2(**config_data)
        if tokenizer.vocab_size != config.vocab_size:
            raise ValueError("The V2.1 SFT tokenizer vocabulary is incompatible.")

        model = TransformerV2(config)
        state = checkpoint.get("model_state_dict")
        if not isinstance(state, dict):
            raise ValueError("The V2.1 SFT checkpoint is missing model weights.")
        model.load_state_dict(state, strict=True)
        model.eval()
        return "v2.1_sft", model, tokenizer

    model, tokenizer = load_v1_model()
    return "v1_continuation", model, tokenizer



def load_v2_pretraining_preview_backend() -> tuple[str, TransformerV2, BPETokenizer]:
    """Load the raw V2.1 pretraining checkpoint for text-continuation experiments."""
    if not V2_PRETRAIN_CHECKPOINT.is_file() or not V2_TOKENIZER.is_file():
        raise FileNotFoundError(
            "V2.1 pretraining best.pt or tokenizer.json was not found. "
            "Complete at least one pretraining epoch first."
        )

    checkpoint = torch.load(
        V2_PRETRAIN_CHECKPOINT, map_location="cpu", weights_only=True
    )
    if (
        checkpoint.get("version") != 3
        or checkpoint.get("model_type") != "BamboAI-TransformerV2.1"
    ):
        raise ValueError("The V2.1 pretraining checkpoint has an unsupported format.")

    tokenizer_sha = sha256_file(V2_TOKENIZER)
    if checkpoint.get("tokenizer_sha256") != tokenizer_sha:
        raise ValueError("The V2.1 pretraining checkpoint and tokenizer do not match.")

    tokenizer = BPETokenizer.load(V2_TOKENIZER)
    config_data = checkpoint.get("model_config")
    if not isinstance(config_data, dict):
        raise ValueError("The V2.1 checkpoint is missing model configuration.")
    config = ModelConfigV2(**config_data)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("The V2.1 tokenizer vocabulary is incompatible.")

    model = TransformerV2(config)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("The V2.1 checkpoint is missing model weights.")
    model.load_state_dict(state, strict=True)
    model.eval()
    return "v2.1_pretraining_preview", model, tokenizer


def build_v2_chat_prompt_ids(
    prompt: str,
    tokenizer: BPETokenizer,
    *,
    block_size: int,
) -> list[int]:
    """Build a bounded user/assistant prompt with atomic reserved markers."""
    required = ("<bos>", "<user>", "<assistant>", "<end>")
    missing = [marker for marker in required if marker not in tokenizer.token_to_id]
    if missing:
        raise ValueError(f"The V2.1 tokenizer is missing chat markers: {missing}")
    available = block_size - 4
    if available < 1:
        raise ValueError("V2.1 context length is too small for a chat prompt.")
    special = tokenizer.token_to_id
    content_ids = tokenizer.encode(prompt)[-available:]
    return [
        special["<bos>"],
        special["<user>"],
        *content_ids,
        special["<end>"],
        special["<assistant>"],
    ]


def generate_chat_reply(
    prompt: str,
    backend: str,
    model: Any,
    tokenizer: BPETokenizer,
    *,
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_k: int = 40,
) -> str:
    """Generate an assistant-formatted reply with V2.1 SFT or a V1 continuation."""
    if backend == "v1_continuation":
        return generate_continuation(
            prompt,
            model,
            tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=min(top_k, 12),
        )


    if backend == "v2.1_pretraining_preview":
        # This is deliberately plain text continuation, not instruction following.
        context_ids = tokenizer.encode(prompt)[-model.block_size:]
        if not context_ids:
            raise ValueError("Prompt produced no tokens for the V2.1 tokenizer.")
        special = tokenizer.token_to_id
        blocked_ids = tuple(
            special[name]
            for name in ("<pad>", "<unk>", "<bos>", "<user>", "<assistant>", "<end>")
            if name in special
        )
        generated = model.generate(
            torch.tensor(context_ids, dtype=torch.long),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_id=special.get("<eos>"),
            additional_special_ids=blocked_ids,
        )
        return tokenizer.decode(
            generated[len(context_ids):].tolist(),
            skip_special_tokens=True,
        ).strip()

    if backend != "v2.1_sft":
        raise ValueError(f"Unknown BamboAI chat backend: {backend}")

    prompt_ids = build_v2_chat_prompt_ids(
        prompt, tokenizer, block_size=model.block_size
    )
    special = tokenizer.token_to_id
    blocked_ids = tuple(
        special[name]
        for name in ("<pad>", "<unk>", "<bos>", "<eos>", "<user>", "<assistant>")
        if name in special
    )
    generated = model.generate(
        torch.tensor(prompt_ids, dtype=torch.long),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eos_id=special["<end>"],
        additional_special_ids=blocked_ids,
    )
    answer_ids = generated[len(prompt_ids):].tolist()
    return tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
