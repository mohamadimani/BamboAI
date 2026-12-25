"""Tests for the BamboAI character tokenizer."""

import tempfile
import unittest
from pathlib import Path

from bamboai.tokenizer import CharacterTokenizer


class CharacterTokenizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = "سلام، BamboAI!"
        self.tokenizer = CharacterTokenizer.train([self.text, "هوش مصنوعی"])

    def test_persian_round_trip(self) -> None:
        encoded = self.tokenizer.encode(self.text)
        self.assertEqual(self.tokenizer.decode(encoded), self.text)

    def test_special_tokens(self) -> None:
        encoded = self.tokenizer.encode("سلام", add_bos=True, add_eos=True)
        self.assertEqual(encoded[0], self.tokenizer.bos_id)
        self.assertEqual(encoded[-1], self.tokenizer.eos_id)

    def test_unknown_character(self) -> None:
        tokenizer = CharacterTokenizer.train(["الف"])
        self.assertEqual(tokenizer.encode("ب"), [tokenizer.unk_id])

    def test_save_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tokenizer.json"
            self.tokenizer.save(path)
            loaded = CharacterTokenizer.load(path)
            self.assertEqual(loaded.decode(loaded.encode(self.text)), self.text)
            self.assertEqual(loaded.vocabulary, self.tokenizer.vocabulary)

    def test_invalid_token_id_type(self) -> None:
        with self.assertRaises(TypeError):
            self.tokenizer.decode(["1"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
