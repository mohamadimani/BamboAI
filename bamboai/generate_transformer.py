"""Generate text with the locally trained Persian Transformer."""

from __future__ import annotations

import torch

from .transformer_runtime import generate_continuation, load_model


def main() -> None:
    try:
        model, tokenizer = load_model()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"بارگذاری مدل ناموفق بود: {exc}")
        return

    print("BamboAI | Transformer فارسی")
    print("این نسخه متن را ادامه می‌دهد و هنوز دستیار پرسش‌وپاسخ نیست.")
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
            result = generate_continuation(prompt, model, tokenizer)
        except (ValueError, RuntimeError) as exc:
            print(f"تولید متن ناموفق بود: {exc}")
            continue

        print("\nادامه تولیدشده:")
        print(result or "مدل ادامه‌ای تولید نکرد.")


if __name__ == "__main__":
    main()
