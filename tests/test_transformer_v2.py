"""Tests for the independent, scalable BamboAI V2 Transformer."""

from __future__ import annotations

import unittest

import torch

from bamboai.model_config_v2 import (
    ModelConfigV2,
    build_config_v2,
    count_parameters_v2,
)
from bamboai.transformer_v2 import TransformerV2


class ModelConfigV2Tests(unittest.TestCase):
    def test_profiles_are_valid_and_100m_profile_is_near_target(self):
        config = build_config_v2("target_100m", vocab_size=4096)
        count = count_parameters_v2(config)
        self.assertGreater(count, 100_000_000)
        self.assertLess(count, 110_000_000)

    def test_cpu_profile_is_smaller_than_100m_profile(self):
        cpu = build_config_v2("cpu_pilot", vocab_size=4096)
        target = build_config_v2("target_100m", vocab_size=4096)
        self.assertLess(count_parameters_v2(cpu), count_parameters_v2(target))

    def test_rejects_invalid_attention_dimensions(self):
        with self.assertRaises(ValueError):
            ModelConfigV2(
                vocab_size=100,
                d_model=30,
                n_heads=8,
                n_layers=2,
                block_size=16,
            )


class TransformerV2Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        config = ModelConfigV2(
            vocab_size=48,
            d_model=24,
            n_heads=4,
            n_layers=2,
            block_size=16,
            dropout=0.0,
        )
        self.model = TransformerV2(config).eval()

    def test_forward_shape(self):
        tokens = torch.randint(4, 48, (2, 9))
        logits = self.model(tokens)
        self.assertEqual(tuple(logits.shape), (2, 9, 48))

    def test_parameter_count_matches_formula(self):
        self.assertEqual(
            self.model.parameter_count(),
            count_parameters_v2(self.model.config),
        )

    def test_attention_is_causal(self):
        first = torch.tensor([[4, 5, 6, 7]])
        second = torch.tensor([[4, 5, 9, 10]])
        with torch.no_grad():
            first_logits = self.model(first)
            second_logits = self.model(second)
        torch.testing.assert_close(first_logits[:, :2], second_logits[:, :2])

    def test_generate_appends_tokens_with_kv_cache(self):
        prompt = torch.tensor([4, 5, 6], dtype=torch.long)
        generated = self.model.generate(
            prompt, max_new_tokens=3, top_k=5
        )
        self.assertEqual(generated.numel(), 6)
        self.assertTrue(torch.equal(generated[:3], prompt))

    def test_incremental_kv_logits_match_full_forward(self):
        prefix = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
        next_token = torch.tensor([[8]], dtype=torch.long)
        with torch.no_grad():
            _, cache = self.model.forward_with_cache(prefix)
            cached_logits, _ = self.model.forward_with_cache(next_token, cache)
            full_logits = self.model(torch.cat((prefix, next_token), dim=1))
        torch.testing.assert_close(
            cached_logits[:, -1], full_logits[:, -1], atol=1e-5, rtol=1e-4
        )

    def test_rejects_context_longer_than_block(self):
        with self.assertRaises(ValueError):
            self.model(torch.randint(4, 48, (1, 17)))


if __name__ == "__main__":
    unittest.main()
