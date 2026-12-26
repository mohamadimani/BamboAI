"""Tests for safe checkpoint continuation in Transformer training."""

import unittest

from bamboai.bpe_tokenizer import BPETokenizer
from bamboai.train_transformer import (
    _model_config,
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


if __name__ == "__main__":
    unittest.main()
