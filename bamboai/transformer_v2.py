"""Decoder-only Transformer architecture dedicated to BamboAI V2."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .model_config_v2 import ModelConfigV2, count_parameters_v2


class CausalSelfAttentionV2(nn.Module):
    """Multi-head causal self-attention using PyTorch SDPA."""

    def __init__(self, config: ModelConfigV2) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.proj = nn.Linear(config.d_model, config.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, sequence, width = x.shape
        qkv = self.qkv(x).view(
            batch, sequence, 3, self.n_heads, self.head_dim
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch, sequence, width
        )
        return self.proj(attended)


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

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Generation expects one prompt.")
        if max_new_tokens < 0 or temperature <= 0 or top_k < 1:
            raise ValueError("Invalid generation settings.")

        previous_mode = self.training
        self.eval()
        generated = input_ids
        for _ in range(max_new_tokens):
            context = generated[:, -self.block_size :]
            logits = self(context)[:, -1, :] / temperature
            logits[:, :4] = float("-inf")
            if eos_id is not None and 0 <= eos_id < self.vocab_size:
                # EOS remains available; it is not blocked with other specials.
                logits[:, eos_id] = self(context)[:, -1, eos_id] / temperature
            k = min(top_k, self.vocab_size - 4)
            threshold = torch.topk(logits, k, dim=-1).values[:, -1, None]
            logits = logits.masked_fill(logits < threshold, float("-inf"))
            probabilities = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probabilities, num_samples=1)
            generated = torch.cat((generated, next_id), dim=1)
            if eos_id is not None and int(next_id.item()) == eos_id:
                break

        if previous_mode:
            self.train()
        return generated.squeeze(0)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
