"""Tests for deterministic Transformer evaluation."""

import unittest

import torch

from bamboai.evaluate_transformer import evaluate_ids
from bamboai.transformer import CharacterTransformer


class EvaluateTransformerTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(11)
        self.model = CharacterTransformer(
            vocab_size=20,
            d_model=16,
            n_heads=4,
            n_layers=1,
            block_size=8,
            dropout=0.0,
        )
        self.model.eval()

    def test_evaluates_every_next_token_target_once(self) -> None:
        ids = torch.tensor([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
        metrics = evaluate_ids(self.model, ids)
        self.assertEqual(metrics["tokens_evaluated"], 10)
        self.assertGreater(metrics["loss"], 0)
        self.assertGreaterEqual(metrics["top1_accuracy"], 0)
        self.assertLessEqual(metrics["top1_accuracy"], 1)

    def test_rejects_too_short_input(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_ids(self.model, torch.tensor([4]))

    def test_rejects_two_dimensional_input(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_ids(self.model, torch.tensor([[4, 5, 6]]))


if __name__ == "__main__":
    unittest.main()
