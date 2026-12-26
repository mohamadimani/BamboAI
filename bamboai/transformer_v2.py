"""Decoder-only Transformer architecture dedicated to BamboAI V2."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


from .model_config_v2 import ModelConfigV2, count_parameters_v2


PastKeyValue = tuple[torch.Tensor, torch.Tensor]


class CausalSelfAttentionV2(nn.Module):
    """Multi-head causal self-attention using PyTorch SDPA, with KV caching."""

    def __init__(self, config: ModelConfigV2) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.proj = nn.Linear(config.d_model, config.d_model)

    def _project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, sequence, width = x.shape
        qkv = self.qkv(x).view(
            batch, sequence, 3, self.n_heads, self.head_dim
        )
        return qkv.permute(2, 0, 3, 1, 4).unbind(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self._project(x)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            x.shape[0], x.shape[1], -1
        )
        return self.proj(attended)

    def forward_with_cache(
        self,
        x: torch.Tensor,
        past_key_value: PastKeyValue | None = None,
    ) -> tuple[torch.Tensor, PastKeyValue]:
        """Run a prefill or single-token decode and return accumulated K/V."""
        q, key, value = self._project(x)
        has_past = past_key_value is not None
        if has_past and x.shape[1] != 1:
            raise ValueError("Incremental KV-cache decoding accepts exactly one new token.")
        if has_past:
            past_key, past_value = past_key_value
            key = torch.cat((past_key, key), dim=-2)
            value = torch.cat((past_value, value), dim=-2)

        attended = F.scaled_dot_product_attention(
            q,
            key,
            value,
            # During prefill the query and key sequences align; during
            # incremental decode the single query may attend to all cached keys.
            is_causal=not has_past,
            dropout_p=0.0,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            x.shape[0], x.shape[1], -1
        )
        return self.proj(attended), (key, value)


class TransformerBlockV2(nn.Module):
    """Pre-normalized Transformer block with a GELU feed-forward network."""

    def __init__(self, config: ModelConfigV2) -> None:
        super().__init__()
        width = config.d_model
        self.norm_attention = nn.LayerNorm(width)
        self.attention = CausalSelfAttentionV2(config)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm_attention(x))
        x = x + self.mlp(self.norm_mlp(x))
        return x

    def forward_with_cache(
        self,
        x: torch.Tensor,
        past_key_value: PastKeyValue | None = None,
    ) -> tuple[torch.Tensor, PastKeyValue]:
        attention_output, present = self.attention.forward_with_cache(
            self.norm_attention(x), past_key_value
        )
        x = x + attention_output
        x = x + self.mlp(self.norm_mlp(x))
        return x, present


class TransformerV2(nn.Module):
    """GPT-style causal language model; independent of all V1 checkpoints."""

    def __init__(self, config: ModelConfigV2) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.block_size = config.block_size
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.block_size, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlockV2(config) for _ in range(config.n_layers)]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

        # Residual projections start smaller to keep deep residual streams stable.
        residual_scale = (2 * config.n_layers) ** -0.5
        with torch.no_grad():
            for block in self.blocks:
                block.attention.proj.weight.mul_(residual_scale)
                block.mlp[2].weight.mul_(residual_scale)

        actual = sum(parameter.numel() for parameter in self.parameters())
        expected = count_parameters_v2(config)
        if actual != expected:
            raise RuntimeError(
                f"V2 parameter-count mismatch: module={actual}, formula={expected}."
            )

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence).")
        batch, sequence = input_ids.shape
        if sequence < 1 or sequence > self.block_size:
            raise ValueError(
                f"Sequence length must be between 1 and {self.block_size}."
            )
        positions = torch.arange(sequence, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.embedding_dropout(x)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))

    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        past_key_values: Sequence[PastKeyValue] | None = None,
    ) -> tuple[torch.Tensor, tuple[PastKeyValue, ...]]:
        """Forward pass returning per-layer keys and values for autoregressive decode."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence).")
        if past_key_values is not None and len(past_key_values) != len(self.blocks):
            raise ValueError("The KV cache does not match the model layer count.")

        past_length = (
            0 if past_key_values is None
            else int(past_key_values[0][0].shape[-2])
        )
        sequence = input_ids.shape[1]
        if sequence < 1 or past_length + sequence > self.block_size:
            raise ValueError("Input plus KV cache exceeds the configured context length.")

        positions = torch.arange(
            past_length, past_length + sequence, device=input_ids.device
        )
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        presents: list[PastKeyValue] = []
        for index, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[index]
            x, present = block.forward_with_cache(x, past)
            presents.append(present)
        logits = self.lm_head(self.final_norm(x))
        return logits, tuple(presents)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_id: int | None = 3,
        additional_special_ids: Sequence[int] = (),
    ) -> torch.Tensor:
        """Generate with a KV cache; rebuild the cache only when context slides."""
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Generation expects one prompt.")
        if input_ids.shape[1] < 1:
            raise ValueError("Generation prompt cannot be empty.")
        if max_new_tokens < 0 or temperature <= 0 or top_k < 1:
            raise ValueError("Invalid generation settings.")

        previous_mode = self.training
        self.eval()
        device = self.token_embedding.weight.device
        generated = input_ids.to(device=device, dtype=torch.long)
        context = generated[:, -self.block_size :]
        logits, cache = self.forward_with_cache(context)
        blocked_ids = {0, 1, 2, *additional_special_ids}
        if eos_id is not None:
            blocked_ids.discard(eos_id)

        for step in range(max_new_tokens):
            next_logits = logits[:, -1, :] / temperature
            for token_id in blocked_ids:
                if 0 <= token_id < self.vocab_size:
                    next_logits[:, token_id] = float("-inf")

            valid_count = int(torch.isfinite(next_logits[0]).sum().item())
            if valid_count == 0:
                raise RuntimeError("No generation tokens remain after special-token filtering.")
            k = min(top_k, valid_count)
            threshold = torch.topk(next_logits, k, dim=-1).values[:, -1, None]
            next_logits = next_logits.masked_fill(
                next_logits < threshold, float("-inf")
            )
            probabilities = torch.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probabilities, num_samples=1)
            generated = torch.cat((generated, next_id), dim=1)

            if eos_id is not None and int(next_id.item()) == eos_id:
                break
            if step + 1 >= max_new_tokens:
                break

            if cache[0][0].shape[-2] < self.block_size:
                logits, cache = self.forward_with_cache(next_id, cache)
            else:
                context = generated[:, -self.block_size :]
                logits, cache = self.forward_with_cache(context)

        if previous_mode:
            self.train()
        return generated.squeeze(0)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
