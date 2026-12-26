"""Tests for the independent BamboAI V2 pretraining loop helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from bamboai.train_v2_pretraining import (
    _evaluate,
    _restore_checkpoint,
    _sample_batch,
)
from bamboai.model_config_v2 import ModelConfigV2
from bamboai.transformer_v2 import TransformerV2


class TrainV2PretrainingTests(unittest.TestCase):
    def test_restore_checkpoint_loads_weights_and_epoch(self):
        config = ModelConfigV2(
            vocab_size=32,
            d_model=16,
            n_heads=4,
            n_layers=1,
            block_size=8,
            dropout=0.0,
            profile="test",
        )
        model = TransformerV2(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        original = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }
        checkpoint = {
            "version": 2,
            "model_type": "BamboAI-TransformerV2",
            "model_config": config.to_dict(),
            "model_state_dict": original,
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": 3,
            "validation_loss": 2.0,
            "best_validation_loss": 1.8,
            "tokenizer_sha256": "abc123",
        }
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(1.0)

        epoch, best = _restore_checkpoint(
            checkpoint,
            model,
            optimizer,
            expected_config=config.to_dict(),
            tokenizer_sha256="abc123",
        )
        self.assertEqual(epoch, 3)
        self.assertEqual(best, 1.8)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, original[key])

    def test_restore_checkpoint_rejects_tokenizer_mismatch(self):
        config = ModelConfigV2(
            vocab_size=32,
            d_model=16,
            n_heads=4,
            n_layers=1,
            block_size=8,
            dropout=0.0,
            profile="test",
        )
        model = TransformerV2(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        checkpoint = {
            "version": 2,
            "model_type": "BamboAI-TransformerV2",
            "model_config": config.to_dict(),
            "model_state_dict": model.state_dict(),
            "epoch": 1,
            "validation_loss": 2.0,
            "tokenizer_sha256": "old-tokenizer",
        }
        with self.assertRaises(ValueError):
            _restore_checkpoint(
                checkpoint,
                model,
                optimizer,
                expected_config=config.to_dict(),
                tokenizer_sha256="new-tokenizer",
            )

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
