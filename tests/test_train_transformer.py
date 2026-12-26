"""Tests for safe checkpoint continuation in Transformer training."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bamboai.bpe_tokenizer import BPETokenizer
from bamboai.train_transformer import (
    _load_or_train_tokenizer,
    _model_config,
    _resume_baseline,
    _validate_resume_checkpoint,
)


class ResumeCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = BPETokenizer.train(
            "سلام دنیا سلام دنیا", num_merges=8
        )
        self.checkpoint = {
            "model_state_dict": {},
            **_model_config(self.tokenizer.vocab_size),
            "epoch": 10,
            "validation_loss": 4.1,
        }

    def test_accepts_matching_checkpoint_and_tokenizer(self) -> None:
        saved_tokenizer = BPETokenizer(
            self.tokenizer.vocabulary, self.tokenizer.merges
        )
        _validate_resume_checkpoint(
            self.checkpoint, self.tokenizer, saved_tokenizer
        )

    def test_rejects_different_saved_tokenizer(self) -> None:
        saved_tokenizer = BPETokenizer.train(
            "سلام دنیا سلام دنیا", num_merges=0
        )
        with self.assertRaises(ValueError):
            _validate_resume_checkpoint(
                self.checkpoint, self.tokenizer, saved_tokenizer
            )

    def test_rejects_incompatible_model_architecture(self) -> None:
        saved_tokenizer = BPETokenizer(
            self.tokenizer.vocabulary, self.tokenizer.merges
        )
        checkpoint = dict(self.checkpoint)
        checkpoint["d_model"] = 128
        with self.assertRaises(ValueError):
            _validate_resume_checkpoint(
                checkpoint, self.tokenizer, saved_tokenizer
            )

    def test_rejects_incomplete_checkpoint(self) -> None:
        saved_tokenizer = BPETokenizer(
            self.tokenizer.vocabulary, self.tokenizer.merges
        )
        checkpoint = dict(self.checkpoint)
        checkpoint.pop("model_state_dict")
        with self.assertRaises(ValueError):
            _validate_resume_checkpoint(
                checkpoint, self.tokenizer, saved_tokenizer
            )

    def test_resume_loads_saved_tokenizer_without_retraining(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            tokenizer_path = Path(temp_dir) / "tokenizer.json"
            self.tokenizer.save(tokenizer_path)

            with patch.object(
                BPETokenizer,
                "train",
                side_effect=AssertionError("BPE must not retrain on resume"),
            ):
                loaded = _load_or_train_tokenizer(
                    "a different training corpus",
                    "a different validation corpus",
                    tokenizer_path,
                    resume=True,
                )

            self.assertEqual(loaded.vocabulary, self.tokenizer.vocabulary)
            self.assertEqual(loaded.merges, self.tokenizer.merges)

    def test_reset_validation_baseline_clears_old_history_and_best(self) -> None:
        history = [
            {"epoch": 20, "train_loss": 3.8, "validation_loss": 3.7}
        ]
        new_history, new_best = _resume_baseline(
            history, 3.7, reset=True
        )
        self.assertEqual(new_history, [])
        self.assertEqual(new_best, float("inf"))

    def test_resume_without_reset_preserves_previous_baseline(self) -> None:
        history = [
            {"epoch": 20, "train_loss": 3.8, "validation_loss": 3.7}
        ]
        new_history, new_best = _resume_baseline(
            history, 3.7, reset=False
        )
        self.assertEqual(new_history, history)
        self.assertEqual(new_best, 3.7)

    def test_resume_fails_when_saved_tokenizer_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_path = Path(temp_dir) / "missing.json"
            with self.assertRaises(FileNotFoundError):
                _load_or_train_tokenizer(
                    "سلام دنیا",
                    "",
                    missing_path,
                    resume=True,
                )


if __name__ == "__main__":
    unittest.main()
