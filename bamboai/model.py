"""Tiny character-level GRU language model for BamboAI."""

from __future__ import annotations

import torch
from torch import nn


class CharacterGRU(nn.Module):
    """Predict the next character from a sequence of character IDs."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 32,
        hidden_size: int = 64,
    ) -> None:
        super().__init__()
        if vocab_size <= 4:
            raise ValueError("vocab_size must include special tokens and characters.")
        if embedding_dim < 1 or hidden_size < 1:
            raise ValueError("Model dimensions must be positive.")

        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return next-character logits with shape (batch, sequence, vocabulary)."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence).")
        embedded = self.embedding(input_ids)
        hidden_states, _ = self.gru(embedded)
        return self.output(hidden_states)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 120,
        temperature: float = 0.8,
        top_k: int = 8,
    ) -> torch.Tensor:
        """Generate characters from a single prompt using top-k sampling."""
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Generation expects one prompt (1D or batch size 1).")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative.")
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero.")
        if top_k < 1:
            raise ValueError("top_k must be at least one.")

        was_training = self.training
        self.eval()
        generated = input_ids

        for _ in range(max_new_tokens):
            context = generated[:, -128:]
            logits = self(context)[:, -1, :] / temperature

            # Never generate the tokenizer's four structural special tokens.
            logits[:, :4] = float("-inf")
            k = min(top_k, self.vocab_size - 4)
            if k < self.vocab_size - 4:
                threshold = torch.topk(logits, k, dim=-1).values[:, -1, None]
                logits = logits.masked_fill(logits < threshold, float("-inf"))

            probabilities = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probabilities, num_samples=1)
            generated = torch.cat((generated, next_id), dim=1)

        if was_training:
            self.train()
        return generated.squeeze(0)
