"""Tests for BamboAI's small causal Transformer."""

import unittest

import torch

from bamboai.transformer import CharacterTransformer


class CharacterTransformerTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = CharacterTransformer(
            vocab_size=24,
            d_model=16,
            n_heads=4,
            n_layers=2,
            block_size=12,
            dropout=0.0,
        )
        self.model.eval()

    def test_forward_shape(self) -> None:
        tokens = torch.randint(4, 24, (2, 7))
        logits = self.model(tokens)
        self.assertEqual(tuple(logits.shape), (2, 7, 24))

    def test_causal_attention_hides_future_tokens(self) -> None:
        first = torch.tensor([[4, 5, 6, 7]])
        second = torch.tensor([[4, 5, 9, 10]])
        with torch.no_grad():
            first_logits = self.model(first)
            second_logits = self.model(second)
        torch.testing.assert_close(first_logits[:, :2], second_logits[:, :2])

    def test_generate_appends_only_normal_tokens(self) -> None:
        prompt = torch.tensor([4, 5, 6], dtype=torch.long)
        generated = self.model.generate(
            prompt, max_new_tokens=5, top_k=5
        )
        self.assertEqual(generated.numel(), 8)
        self.assertTrue(torch.equal(generated[:3], prompt))
        self.assertTrue(torch.all(generated[3:] >= 4))

    def test_rejects_sequence_longer_than_block(self) -> None:
        tokens = torch.randint(4, 24, (1, 13))
        with self.assertRaises(ValueError):
            self.model(tokens)


if __name__ == "__main__":
    unittest.main()
