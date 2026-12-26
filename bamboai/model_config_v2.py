"""Independent, scalable architecture profiles for BamboAI V2."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class ModelConfigV2:
    vocab_size: int
    d_model: int
    n_heads: int
    n_layers: int
    block_size: int
    dropout: float = 0.1
    profile: str = "custom"

    def __post_init__(self) -> None:
        if self.vocab_size <= 4:
            raise ValueError("vocab_size must include more than four special tokens.")
        if self.d_model < 8 or self.n_heads < 1 or self.d_model % self.n_heads:
            raise ValueError("d_model must be >= 8 and divisible by n_heads.")
        if self.n_layers < 1 or self.block_size < 2:
            raise ValueError("n_layers must be positive and block_size >= 2.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Profile sizes are architecture targets, not claims about achievable quality.
# The local CPU pilot is intentionally smaller; the 100M profile is the next
# capacity milestone after measuring throughput and expanding token coverage.
PROFILES: dict[str, dict[str, int | float]] = {
    "cpu_pilot": {
        "d_model": 384,
        "n_heads": 6,
        "n_layers": 6,
        "block_size": 256,
        "dropout": 0.1,
    },
    "mid_stage": {
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 10,
        "block_size": 384,
        "dropout": 0.1,
    },
    "target_100m": {
        "d_model": 768,
        "n_heads": 12,
        "n_layers": 14,
        "block_size": 512,
        "dropout": 0.1,
    },
}


def build_config_v2(profile: str, vocab_size: int) -> ModelConfigV2:
    """Build a validated V2 config from one named profile."""
    if profile not in PROFILES:
        raise ValueError(
            f"Unknown V2 profile {profile!r}. Choose from: {', '.join(PROFILES)}."
        )
    return ModelConfigV2(
        vocab_size=vocab_size,
        profile=profile,
        **PROFILES[profile],
    )


def count_parameters_v2(config: ModelConfigV2) -> int:
    """Return exact trainable parameter count for the tied-embedding V2 model."""
    d = config.d_model
    vocab = config.vocab_size
    layers = config.n_layers
    # Tied token embedding/output head: one vocabulary matrix.
    token_embedding = vocab * d
    position_embedding = config.block_size * d
    # Per block: QKV and projection, 4x GELU MLP, two affine LayerNorms.
    per_block = 12 * d * d + 13 * d
    final_norm = 2 * d
    return token_embedding + position_embedding + layers * per_block + final_norm
