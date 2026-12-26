"""Compare BamboAI V2 architecture profiles without allocating model weights."""

from __future__ import annotations

import argparse

from .model_config_v2 import PROFILES, build_config_v2, count_parameters_v2


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect BamboAI V2 parameter-count profiles."
    )
    parser.add_argument("--vocab-size", type=int, default=4096)
    args = parser.parse_args()
    if args.vocab_size <= 4:
        parser.error("--vocab-size must be greater than 4.")

    print("BamboAI V2 | مقایسه اندازه معماری‌ها")
    print(f"اندازه واژگان فرض‌شده: {args.vocab_size:,}")
    for name in PROFILES:
        config = build_config_v2(name, args.vocab_size)
        params = count_parameters_v2(config)
        print(
            f"{name}: {params:,} پارامتر | "
            f"d_model={config.d_model} | layers={config.n_layers} | "
            f"heads={config.n_heads} | context={config.block_size}"
        )
    print("این محاسبه حافظه مدل را تخصیص نمی‌دهد و هیچ آموزشی اجرا نمی‌کند.")


if __name__ == "__main__":
    main()
