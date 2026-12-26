"""Tests for shared-text evaluation and question-preserving SFT truncation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from bamboai.bpe_tokenizer import BPETokenizer
from bamboai.evaluate_shared import load_documents, remove_overlap, score_document
from bamboai.model_config_v2 import ModelConfigV2
from bamboai.train_v2_sft import USER_ID, fit_example
from bamboai.transformer_v2 import TransformerV2


class FitExampleTests(unittest.TestCase):
    def test_long_answer_keeps_question_and_start_of_answer(self):
        ids = [2, USER_ID, 10, 11, 6, 5] + list(range(20, 60)) + [6]
        mask = [False] * 6 + [True] * 41
        fitted, fitted_mask = fit_example(ids, mask, 16)
        self.assertEqual(fitted, ids[:17])
        self.assertTrue(any(fitted_mask))

    def test_old_turns_are_dropped_first(self):
        old = [USER_ID, 10, 6, 5, 11, 12, 13, 14, 6]
        new = [USER_ID, 20, 6, 5, 21, 6]
        ids = [2] + old + new
        fitted, _ = fit_example(ids, [True] * len(ids), 8)
        self.assertEqual(fitted, [2] + new)

    def test_prompt_longer_than_context_is_skipped(self):
        ids = [2, USER_ID] + [10] * 30 + [6, 5, 11, 6]
        mask = [False] * 34 + [True] * 2
        self.assertIsNone(fit_example(ids, mask, 16))


class SharedEvaluationTests(unittest.TestCase):
    def test_every_token_is_scored_once_and_unknowns_are_penalised(self):
        torch.manual_seed(0)
        tokenizer = BPETokenizer.train("سلام دنیا\nسلام دوست " * 5, num_merges=4)
        config = ModelConfigV2(
            vocab_size=tokenizer.vocab_size, d_model=16, n_heads=4,
            n_layers=1, block_size=8, dropout=0.0,
        )
        model = TransformerV2(config).eval()
        text = "سلام دنیا سلام دوست " * 4 + "Z"
        row = score_document(model, tokenizer, text.strip())
        self.assertEqual(row["tokens"], len(tokenizer.encode(text)))
        self.assertEqual(row["unknown"], 1)
        self.assertEqual(row["characters"], len(text.strip()))

    def test_overlapping_documents_are_removed(self):
        seen = " ".join(f"w{i}" for i in range(40))
        edited = "extra " + seen
        unseen = " ".join(f"n{i}" for i in range(40))
        with tempfile.TemporaryDirectory() as directory:
            train = Path(directory) / "train.txt"
            train.write_text(seen + "\n<eos>\n", encoding="utf-8")
            test = Path(directory) / "test.txt"
            test.write_text(f"{edited}\n<eos>\n{unseen}\n<eos>\n", encoding="utf-8")
            kept = remove_overlap(load_documents(test), [train])
        self.assertEqual(kept, [unseen])


if __name__ == "__main__":
    unittest.main()
