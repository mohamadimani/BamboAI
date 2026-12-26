"""Tests for local BamboAI V2.1 chat runtime prompt construction."""

from __future__ import annotations

import unittest

import torch

from bamboai.bpe_tokenizer import BPETokenizer
from bamboai.chat_runtime import build_v2_chat_prompt_ids, generate_chat_reply


class ChatRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = BPETokenizer.train(
            "سلام دنیا این یک ورودی آزمایشی است <user><assistant><end><eos>",
            num_merges=0,
            include_chat_tokens=True,
        )

    def test_builds_chat_markers_and_respects_context_limit(self):
        prompt = "سلام دنیا این یک ورودی آزمایشی است"
        block_size = 12
        ids = build_v2_chat_prompt_ids(
            prompt, self.tokenizer, block_size=block_size
        )
        special = self.tokenizer.token_to_id
        self.assertLessEqual(len(ids), block_size)
        self.assertEqual(ids[0], special["<bos>"])
        self.assertEqual(ids[1], special["<user>"])
        self.assertEqual(ids[-2], special["<end>"])
        self.assertEqual(ids[-1], special["<assistant>"])
        expected_content = self.tokenizer.encode(prompt)[-(block_size - 4):]
        self.assertEqual(ids[2:-2], expected_content)


    def test_pretraining_preview_generates_plain_text_continuation(self):
        class DummyModel:
            block_size = 64

            def generate(self, input_ids, **kwargs):
                extra = torch.tensor(
                    [self_token_id], dtype=torch.long
                )
                return torch.cat((input_ids, extra))

        self_token_id = self.tokenizer.encode("س")[0]
        reply = generate_chat_reply(
            "سلام",
            "v2.1_pretraining_preview",
            DummyModel(),
            self.tokenizer,
            max_new_tokens=1,
            temperature=0.8,
            top_k=4,
        )
        self.assertEqual(reply, self.tokenizer.decode([self_token_id]))

    def test_rejects_context_too_small_for_chat_markers(self):
        with self.assertRaises(ValueError):
            build_v2_chat_prompt_ids("سلام", self.tokenizer, block_size=4)


if __name__ == "__main__":
    unittest.main()
