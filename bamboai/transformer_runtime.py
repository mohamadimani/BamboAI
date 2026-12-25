"""Load and run local Persian BPE Transformer inference."""

from __future__ import annotations

from pathlib import Path

import torch

from .bpe_tokenizer import BPETokenizer
from .transformer import CharacterTransformer


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "fa_transformer_bpe"


def load_model() -> tuple[CharacterTransformer, BPETokenizer]:
    """Load the local BPE Transformer checkpoint and tokenizer."""
    checkpoint_path = MODEL_DIR / "model.pt"
    tokenizer_path = MODEL_DIR / "tokenizer.json"
    if not checkpoint_path.is_file() or not tokenizer_path.is_file():
        raise FileNotFoundError(
            "مدل Transformer با BPE هنوز آموزش داده نشده است. ابتدا اجرا کن: "
            "python -m bamboai.train_transformer"
        )

    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    tokenizer = BPETokenizer.load(tokenizer_path)
    model = CharacterTransformer(
        vocab_size=int(checkpoint["vocab_size"]),
        d_model=int(checkpoint["d_model"]),
        n_heads=int(checkpoint["n_heads"]),
        n_layers=int(checkpoint["n_layers"]),
        block_size=int(checkpoint["block_size"]),
        dropout=float(checkpoint["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer


def generate_continuation(
    prompt: str,
    model: CharacterTransformer,
    tokenizer: BPETokenizer,
    *,
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_k: int = 12,
) -> str:
    """Generate a continuation. This is not instruction-following yet."""
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("متن ورودی پس از توکن‌سازی خالی است.")

    input_tensor = torch.tensor(prompt_ids, dtype=torch.long)
    generated = model.generate(
        input_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    continuation = generated.tolist()[len(prompt_ids):]
    return tokenizer.decode(continuation).strip()
