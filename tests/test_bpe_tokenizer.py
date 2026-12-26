"""Tests for BamboAI's local BPE tokenizer."""

import random
import tempfile
import unittest
from pathlib import Path

from bamboai.bpe_tokenizer import BPETokenizer, MAX_BPE_MERGES, SPECIAL_TOKENS, _merge_pair, _normalize, _pretokenize


class BPETokenizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = (
            "هوش مصنوعی هوش مصنوعی یادگیری ماشین یادگیری ماشین "
            "شبکه عصبی شبکه عصبی"
        )
        self.tokenizer = BPETokenizer.train(self.text, num_merges=30)

    def test_round_trip(self) -> None:
        encoded = self.tokenizer.encode(self.text)
        self.assertEqual(self.tokenizer.decode(encoded), self.text)

    def test_merges_reduce_token_count(self) -> None:
        plain_characters = len(self.text)
        encoded = self.tokenizer.encode(self.text)
        self.assertLess(len(encoded), plain_characters)

    def test_pre_tokenizer_attaches_spaces_and_normalizes_diacritics(self) -> None:
        tokenizer = BPETokenizer.train("سلام کتاب", num_merges=0)
        normalized = "سلام کتاب"
        self.assertEqual(tokenizer.decode(tokenizer.encode("سلام كِتاب")), normalized)
        self.assertEqual(_pretokenize(normalized), ["سلام", " کتاب"])

    def test_validation_text_does_not_train_merges_but_adds_characters(self) -> None:
        tokenizer = BPETokenizer.train(
            "سلام سلام سلام",
            validation_text="ژ",
            num_merges=10,
        )
        self.assertNotIn(tokenizer.unk_id, tokenizer.encode("ژ"))

    def test_additional_alphabet_covers_sft_characters_without_learning_merges(self) -> None:
        baseline = BPETokenizer.train("سلام سلام سلام", num_merges=12)
        extended = BPETokenizer.train(
            "سلام سلام سلام",
            additional_text_for_alphabet="ژ",
            num_merges=12,
        )
        self.assertEqual(extended.merges, baseline.merges)
        self.assertNotIn(extended.unk_id, extended.encode("ژ"))

    def test_heap_encoder_matches_sequential_merge_reference(self) -> None:
        rng = random.Random(42)
        alphabet = sorted(set(self.text.replace(" ", "")))

        for _ in range(200):
            piece = "".join(
                rng.choice(alphabet) for _ in range(rng.randint(1, 18))
            )
            symbols = list(piece)
            for pair in self.tokenizer.merges:
                symbols = _merge_pair(symbols, pair)
            expected = [
                self.tokenizer.token_to_id.get(symbol, self.tokenizer.unk_id)
                for symbol in symbols
            ]
            self.assertEqual(self.tokenizer.encode(piece), expected)

    def test_encode_reports_progress_for_normalized_text(self) -> None:
        reports: list[tuple[int, int]] = []
        text = "سلام " * 120_000
        normalized_length = len(_normalize(text))
        encoded = self.tokenizer.encode(
            text,
            progress_callback=lambda current, total: reports.append(
                (current, total)
            ),
        )
        self.assertTrue(encoded)
        self.assertTrue(reports)
        self.assertEqual(
            reports[-1], (normalized_length, normalized_length)
        )
        self.assertLess(normalized_length, len(text))

    def test_bounded_sample_keeps_full_alphabet_and_reports_progress(self) -> None:
        progress: list[tuple[int, int, int]] = []
        tokenizer = BPETokenizer.train(
            "سلام سلام ژ",
            num_merges=3,
            max_train_chars=10,
            progress_callback=lambda current, total, count: progress.append(
                (current, total, count)
            ),
        )

        self.assertEqual(tokenizer.decode(tokenizer.encode("ژ")), "ژ")
        self.assertTrue(progress)
        self.assertEqual(progress[0][0:2], (1, 3))

    def test_rejects_non_positive_bpe_sample_size(self) -> None:
        with self.assertRaises(ValueError):
            BPETokenizer.train("سلام سلام", max_train_chars=0)

    def test_save_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tokenizer.json"
            self.tokenizer.save(path)
            loaded = BPETokenizer.load(path)
            self.assertEqual(
                loaded.decode(loaded.encode(self.text)),
                self.text,
            )
            self.assertEqual(loaded.vocabulary, self.tokenizer.vocabulary)
            self.assertEqual(loaded.merges, self.tokenizer.merges)

    def test_reserved_chat_markers_are_atomic_tokens(self) -> None:
        text = "پرسش: <user>سلام<end><assistant>درود<end><eos>"
        tokenizer = BPETokenizer.train(text, num_merges=0, include_chat_tokens=True)
        encoded = tokenizer.encode(text)
        self.assertIn(tokenizer.token_to_id["<user>"], encoded)
        self.assertIn(tokenizer.token_to_id["<assistant>"], encoded)
        self.assertIn(tokenizer.token_to_id["<end>"], encoded)
        self.assertIn(tokenizer.token_to_id["<eos>"], encoded)
        self.assertEqual(tokenizer.decode(encoded), "پرسش: سلامدرود")

    def test_new_tokenizer_keeps_required_reserved_token_prefix(self) -> None:
        tokenizer = BPETokenizer.train(
            "سلام <user>درود", num_merges=0, include_chat_tokens=True
        )
        self.assertEqual(tuple(tokenizer.vocabulary[:len(SPECIAL_TOKENS)]), SPECIAL_TOKENS)

    def test_rejects_merge_count_above_supported_limit(self) -> None:
        with self.assertRaises(ValueError):
            BPETokenizer.train("سلام", num_merges=MAX_BPE_MERGES + 1)


if __name__ == "__main__":
    unittest.main()
