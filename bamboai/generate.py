"""Generate Persian text with the locally trained BamboAI model."""

from __future__ import annotations

from pathlib import Path

import torch

from .model import CharacterGRU
from .tokenizer import CharacterTokenizer


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "fa_char_gru"


def load_model() -> tuple[CharacterGRU, CharacterTokenizer]:
    """Load the locally saved model and tokenizer."""
    checkpoint_path = MODEL_DIR / "model.pt"
    tokenizer_path = MODEL_DIR / "tokenizer.json"

    if not checkpoint_path.is_file() or not tokenizer_path.is_file():
        raise FileNotFoundError(
            "مدل پیدا نشد. ابتدا اجرا کن: python -m bamboai.train"
        )

    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    tokenizer = CharacterTokenizer.load(tokenizer_path)
    model = CharacterGRU(
        vocab_size=int(checkpoint["vocab_size"]),
        embedding_dim=int(checkpoint["embedding_dim"]),
        hidden_size=int(checkpoint["hidden_size"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer


def generate_continuation(
    prompt: str,
    model: CharacterGRU,
    tokenizer: CharacterTokenizer,
    *,
    max_new_tokens: int = 120,
    temperature: float = 0.8,
    top_k: int = 8,
) -> str:
    """Return only the model-generated continuation of a user prompt."""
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
    continuation_ids = generated.tolist()[len(prompt_ids):]
    return tokenizer.decode(continuation_ids).strip()


def main() -> None:
    """Generate a sample continuation from the saved model."""
    try:
        model, tokenizer = load_model()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"بارگذاری مدل ناموفق بود: {exc}")
        return

    print("BamboAI | تولید متن آزمایشی فارسی")
    print("این مدل فعلاً متن را ادامه می‌دهد؛ هنوز پاسخ‌گوی معنایی نیست.")
    print("برای خروج /exit را وارد کن.")

    while True:
        try:
            prompt = input("\nشروع متن> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nپایان.")
            break

        if prompt.lower() in {"/exit", "/quit"}:
            print("پایان.")
            break

        if not prompt:
            prompt = "هوش مصنوعی"

        try:
            continuation = generate_continuation(
                prompt, model, tokenizer, max_new_tokens=160
            )
        except (ValueError, RuntimeError) as exc:
            print(f"تولید متن ناموفق بود: {exc}")
            continue

        print("\nادامه تولیدشده:")
        print(continuation or "مدل ادامه‌ای تولید نکرد.")


if __name__ == "__main__":
    main()
