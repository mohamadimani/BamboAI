"""Tests for the tiny BamboAI GRU language model."""

import unittest

import torch

from bamboai.model import CharacterGRU


class CharacterGRUTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = CharacterGRU(vocab_size=20, embedding_dim=8, hidden_size=12)

    def test_forward_output_shape(self) -> None:
        tokens = torch.randint(0, 20, (2, 7))
        logits = self.model(tokens)
        self.assertEqual(tuple(logits.shape), (2, 7, 20))

    def test_generate_appends_requested_number_of_tokens(self) -> None:
        prompt = torch.tensor([4, 5, 6], dtype=torch.long)
        generated = self.model.generate(prompt, max_new_tokens=4, top_k=5)
        self.assertEqual(generated.numel(), 7)
        self.assertTrue(torch.all(generated[:3] == prompt))

    def test_forward_rejects_wrong_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            self.model(torch.tensor([1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
