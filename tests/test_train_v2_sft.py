"""Tests for assistant-only BamboAI V2.1 SFT masking and batching."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from bamboai.bpe_tokenizer import BPETokenizer
from bamboai.model_config_v2 import ModelConfigV2
from bamboai.train_v2_sft import (
    assistant_only_loss,
    collate_batch,
    encode_conversation,
    evaluate_sft,
)
from bamboai.transformer_v2 import TransformerV2


class TrainV2SFTTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = BPETokenizer.train(
            "سلام پاسخ پرسش دوم پاسخ دوم <user><assistant><end><eos>",
            num_merges=8,
            include_chat_tokens=True,
        )
        self.config = ModelConfigV2(
            vocab_size=self.tokenizer.vocab_size,
            d_model=16, n_heads=4, n_layers=1,
            block_size=64, dropout=0.0, profile="test",
        )
        self.model = TransformerV2(self.config).eval()
        self.conversation = [
            {"role": "user", "content": "پرسش"},
            {"role": "assistant", "content": "سلام پاسخ"},
        ]

    def test_only_assistant_content_and_end_are_supervised(self):
        ids, mask = encode_conversation(self.conversation, self.tokenizer)
        user_id = self.tokenizer.token_to_id["<user>"]
        assistant_id = self.tokenizer.token_to_id["<assistant>"]
        end_id = self.tokenizer.token_to_id["<end>"]
        self.assertIn(user_id, ids)
        self.assertIn(assistant_id, ids)
        supervised = [token for token, include in zip(ids, mask) if include]
        self.assertEqual(supervised[-1], end_id)
        self.assertNotIn(user_id, supervised)
        self.assertNotIn(assistant_id, supervised)
        self.assertGreater(len(supervised), 1)

    def test_collate_pads_and_masks_non_assistant_targets(self):
        first = encode_conversation(self.conversation, self.tokenizer)
        second = encode_conversation(
            [
                {"role": "user", "content": "این یک پرسش دوم بسیار طولانی برای آزمون padding است"},
                {"role": "assistant", "content": "پاسخ دوم طولانی"},

            ],
            self.tokenizer,
        )
        inputs, targets, masks = collate_batch(
            [first, second], block_size=64,
            pad_id=self.tokenizer.token_to_id["<pad>"],
        )
        self.assertEqual(inputs.shape, targets.shape)
        self.assertEqual(targets.shape, masks.shape)
        self.assertEqual(masks.dtype, torch.bool)
        assistant_id = self.tokenizer.token_to_id["<assistant>"]
        self.assertFalse(bool(masks[targets == assistant_id].any()))
        self.assertTrue((targets == self.tokenizer.token_to_id["<pad>"]).any())
        self.assertFalse(bool(masks[targets == self.tokenizer.token_to_id["<pad>"]].any()))

    def test_assistant_only_loss_ignores_masked_positions(self):
        logits = torch.randn(1, 4, self.tokenizer.vocab_size)
        targets = torch.tensor([[4, 5, 6, 7]])
        mask = torch.tensor([[False, True, False, True]])
        loss, count = assistant_only_loss(logits, targets, mask)
        expected = torch.nn.functional.cross_entropy(
            logits[:, [1, 3], :].reshape(-1, self.tokenizer.vocab_size),
            targets[:, [1, 3]].reshape(-1),
        )
        self.assertEqual(count, 2)
        torch.testing.assert_close(loss, expected)

    def test_sft_validation_returns_assistant_token_weighted_loss(self):
        examples = [
            encode_conversation(self.conversation, self.tokenizer),
            encode_conversation(
                [
                    {"role": "user", "content": "پرسش دوم"},
                    {"role": "assistant", "content": "پاسخ دوم"},
                ],
                self.tokenizer,
            ),
        ]
        loss, count = evaluate_sft(
            self.model, examples, batch_size=2,
            block_size=64, pad_id=self.tokenizer.token_to_id["<pad>"],
        )
        self.assertGreater(loss, 0)
        self.assertGreater(count, 0)

    def test_rejects_batch_without_assistant_targets(self):
        with self.assertRaises(ValueError):
            assistant_only_loss(
                torch.randn(1, 2, self.tokenizer.vocab_size),
                torch.tensor([[4, 5]]),
                torch.zeros((1, 2), dtype=torch.bool),
            )


if __name__ == "__main__":
    unittest.main()
