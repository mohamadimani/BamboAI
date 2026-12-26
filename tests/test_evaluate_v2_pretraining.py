"""Tests for deterministic BamboAI V2 pretraining evaluation."""

from __future__ import annotations

import unittest

import torch

from bamboai.evaluate_v2_pretraining import _make_windows, evaluate_ids
from bamboai.model_config_v2 import ModelConfigV2
from bamboai.transformer_v2 import TransformerV2


class EvaluateV2PretrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        config = ModelConfigV2(
            vocab_size=32,
            d_model=16,
            n_heads=4,
            n_layers=1,
            block_size=8,
            dropout=0.0,
            profile="test",
        )
        self.model = TransformerV2(config).eval()

    def test_full_windows_cover_every_next_token_once(self):
        windows = _make_windows(101, 8, 0)
        self.assertEqual(sum(length for _, length in windows), 100)
        self.assertEqual(windows[0], (0, 8))
        self.assertEqual(windows[-1], (96, 4))

    def test_sample_windows_are_deterministic_and_spread_out(self):
        first = _make_windows(10_001, 8, 32)
        second = _make_windows(10_001, 8, 32)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertGreater(first[-1][0], first[0][0] + 8)

    def test_evaluation_returns_all_metrics(self):
        ids = torch.randint(4, 32, (257,))
        char_lengths = torch.ones(self.model.vocab_size, dtype=torch.long)
        char_lengths[:4] = 0
        metrics = evaluate_ids(
            self.model, ids, max_tokens=40, batch_size=2,
            token_character_lengths=char_lengths,
        )
        self.assertEqual(metrics["tokens_evaluated"], 40)
        self.assertGreater(metrics["loss"], 0.0)
        self.assertGreater(metrics["perplexity"], 1.0)
        self.assertGreaterEqual(metrics["top1_accuracy"], 0.0)
        self.assertLessEqual(metrics["top1_accuracy"], 1.0)
        self.assertGreater(metrics["bits_per_character"], 0.0)
        self.assertTrue(metrics["bpc_is_estimated"])

    def test_full_evaluation_covers_all_targets(self):
        ids = torch.randint(4, 32, (101,))
        metrics = evaluate_ids(self.model, ids, max_tokens=0, batch_size=3)
        self.assertEqual(metrics["tokens_evaluated"], 100)
        self.assertEqual(metrics["evaluation_scope"], "full_validation_or_test")

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            _make_windows(1, 8, 0)
        with self.assertRaises(ValueError):
            evaluate_ids(self.model, torch.arange(20), max_tokens=10, batch_size=0)


if __name__ == "__main__":
    unittest.main()
