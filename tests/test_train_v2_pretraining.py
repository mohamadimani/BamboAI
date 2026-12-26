"""Tests for the independent BamboAI V2 pretraining loop helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from bamboai.train_v2_pretraining import (
    _evaluate,
    _sample_batch,
)
from bamboai.model_config_v2 import ModelConfigV2
from bamboai.transformer_v2 import TransformerV2


class TrainV2PretrainingTests(unittest.TestCase):
    def test_sample_batch_shapes_and_shift(self):
        ids = torch.arange(100, dtype=torch.long)
        inputs, targets = _sample_batch(ids, batch_size=3, block_size=12)
        self.assertEqual(tuple(inputs.shape), (3, 12))
        self.assertEqual(tuple(targets.shape), (3, 12))
        torch.testing.assert_close(inputs[:, 1:], targets[:, :-1])

    def test_sample_batch_rejects_too_short_data(self):
        with self.assertRaises(ValueError):
            _sample_batch(torch.arange(10), batch_size=2, block_size=12)

    def test_evaluate_returns_finite_loss(self):
        config = ModelConfigV2(
            vocab_size=32,
            d_model=16,
            n_heads=4,
            n_layers=1,
            block_size=8,
            dropout=0.0,
        )
        model = TransformerV2(config)
        ids = torch.randint(4, 32, (200,))
        loss = _evaluate(model, ids, batch_size=2, steps=2)
        self.assertTrue(torch.isfinite(torch.tensor(loss)).item())
        self.assertGreater(loss, 0.0)

if __name__ == "__main__":
    unittest.main()
