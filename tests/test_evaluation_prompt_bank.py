"""Validate the fixed human-reviewed Persian prompt benchmark file."""

from __future__ import annotations

import json
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = ROOT / "evaluation" / "fa_prompts_v2.jsonl"


class EvaluationPromptBankTests(unittest.TestCase):
    def test_prompt_bank_has_one_hundred_unique_fixed_prompts(self):
        with PROMPT_PATH.open("r", encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        self.assertEqual(len(records), 100)
        self.assertEqual(len({record["id"] for record in records}), 100)
        self.assertTrue(all(isinstance(record.get("prompt"), str) and record["prompt"].strip()
                            for record in records))
        categories = Counter(record["category"] for record in records)
        self.assertEqual(len(categories), 10)
        self.assertTrue(all(count == 10 for count in categories.values()))


if __name__ == "__main__":
    unittest.main()
