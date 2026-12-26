"""Tests for reproducible and resumable BamboAI V2.1 pretraining."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from bamboai.train_v2_pretraining import (
    _evaluate,
    _read_sft_training_text,
    _restore_checkpoint,
    _sample_batch,
    _scheduled_learning_rate,
)
from bamboai.model_config_v2 import ModelConfigV2
from bamboai.transformer_v2 import TransformerV2


class TrainV2PretrainingTests(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfigV2(
            vocab_size=32, d_model=16, n_heads=4, n_layers=1,
            block_size=8, dropout=0.0, profile="test",
        )
        self.model = TransformerV2(self.config)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001)
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(123)

    def _checkpoint(self):
        return {
            "version": 3,
            "model_type": "BamboAI-TransformerV2.1",
            "model_config": self.config.to_dict(),
            "model_state_dict": {
                key: value.detach().clone()
                for key, value in self.model.state_dict().items()
            },
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epoch": 3,
            "step_in_epoch": 12,
            "global_step": 1012,
            "epoch_loss_sum": 20.0,
            "epoch_loss_steps": 12,
            "best_validation_loss": 1.8,
            "base_learning_rate": 0.0003,
            "warmup_steps": 100,
            "schedule_total_steps": 10000,
            "steps_per_epoch": 100,
            "tokenizer_sha256": "token-sha",
            "train_sha256": "train-sha",
            "validation_sha256": "validation-sha",
            "test_sha256": "test-sha",
            "epoch_finalized": False,
            "batch_generator_state": self.generator.get_state(),
            "torch_rng_state": torch.get_rng_state(),
        }

    def test_restore_checkpoint_loads_weights_position_and_rng(self):
        checkpoint = self._checkpoint()
        original = {
            key: value.clone()
            for key, value in checkpoint["model_state_dict"].items()
        }
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.add_(1.0)

        restored = _restore_checkpoint(
            checkpoint, self.model, self.optimizer,
            expected_config=self.config.to_dict(),
            tokenizer_sha256="token-sha",
            train_sha256="train-sha",
            validation_sha256="validation-sha",
            test_sha256="test-sha",
            batch_generator=self.generator,
        )
        self.assertEqual(restored["epoch"], 3)
        self.assertEqual(restored["step_in_epoch"], 12)
        self.assertEqual(restored["global_step"], 1012)
        self.assertEqual(restored["best_validation_loss"], 1.8)
        self.assertFalse(restored["epoch_finalized"])
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, original[key])

    def test_restore_rejects_tokenizer_or_data_mismatch(self):
        checkpoint = self._checkpoint()
        for kwargs in (
            {"tokenizer_sha256": "wrong", "train_sha256": "train-sha",
             "validation_sha256": "validation-sha", "test_sha256": "test-sha"},
            {"tokenizer_sha256": "token-sha", "train_sha256": "changed",
             "validation_sha256": "validation-sha", "test_sha256": "test-sha"},
            {"tokenizer_sha256": "token-sha", "train_sha256": "train-sha",
             "validation_sha256": "validation-sha", "test_sha256": "changed"},
        ):
            with self.assertRaises(ValueError):
                _restore_checkpoint(
                    checkpoint, self.model, self.optimizer,
                    expected_config=self.config.to_dict(),
                    batch_generator=self.generator,
                    **kwargs,
                )

    def test_sampling_continues_from_saved_generator_state(self):
        ids = torch.arange(100, dtype=torch.long)
        _sample_batch(ids, 2, 8, generator=self.generator)
        saved_state = self.generator.get_state()
        expected = _sample_batch(ids, 2, 8, generator=self.generator)
        resumed_generator = torch.Generator(device="cpu")
        resumed_generator.set_state(saved_state)
        actual = _sample_batch(ids, 2, 8, generator=resumed_generator)
        torch.testing.assert_close(actual[0], expected[0])
        torch.testing.assert_close(actual[1], expected[1])

    def test_reads_only_message_content_from_sft_train_jsonl(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "train.jsonl"
            path.write_text(
                json.dumps(
                    {"messages": [
                        {"role": "user", "content": "پرسش ژ"},
                        {"role": "assistant", "content": "پاسخ"},
                    ], "metadata": {"source": "not tokenizer text"}},
                    ensure_ascii=False,
                ) + "\\n",
                encoding="utf-8",
            )
            self.assertEqual(_read_sft_training_text(path), "پرسش ژ\\nپاسخ")

    def test_sample_batch_shapes_and_shift(self):
        inputs, targets = _sample_batch(
            torch.arange(100), 3, 12, generator=self.generator
        )
        self.assertEqual(tuple(inputs.shape), (3, 12))
        self.assertEqual(tuple(targets.shape), (3, 12))
        torch.testing.assert_close(inputs[:, 1:], targets[:, :-1])

    def test_sample_batch_rejects_too_short_data(self):
        with self.assertRaises(ValueError):
            _sample_batch(torch.arange(10), 2, 12)

    def test_validation_sampling_is_deterministic(self):
        ids = torch.randint(4, 32, (257,))
        first = _evaluate(self.model, ids, batch_size=2, max_tokens=40)
        second = _evaluate(self.model, ids, batch_size=2, max_tokens=40)
        self.assertAlmostEqual(first, second, places=7)

    def test_schedule_warms_up_then_decays(self):
        low = _scheduled_learning_rate(1, 0.001, 10, 100)
        peak = _scheduled_learning_rate(10, 0.001, 10, 100)
        later = _scheduled_learning_rate(55, 0.001, 10, 100)
        end = _scheduled_learning_rate(100, 0.001, 10, 100)
        self.assertLess(low, peak)
        self.assertGreater(peak, later)
        self.assertGreater(later, end)
        self.assertAlmostEqual(end, 0.0001)


if __name__ == "__main__":
    unittest.main()
