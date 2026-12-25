"""Tests for the BPE bigram baseline."""

import unittest

import torch

from bamboai.evaluate_bigram import evaluate_bigram


class BigramBaselineTests(unittest.TestCase):
    def test_scores_known_transition_sequence(self) -> None:
        train = torch.tensor([1, 2, 1, 2, 1, 2, 3])
        validation = torch.tensor([1, 2, 1, 2, 3])
        metrics = evaluate_bigram(train, validation, vocab_size=4)
        self.assertEqual(metrics["tokens_evaluated"], 4)
        self.assertGreater(metrics["loss"], 0)
        self.assertGreater(metrics["perplexity"], 1)
        self.assertGreaterEqual(metrics["top1_accuracy"], 0)
        self.assertLessEqual(metrics["top1_accuracy"], 1)

    def test_rejects_invalid_shapes(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_bigram(
                torch.tensor([[1, 2]]), torch.tensor([1, 2]), vocab_size=3
            )


if __name__ == "__main__":
    unittest.main()
