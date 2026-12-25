"""Tests for BamboAI local memory."""

import tempfile
import unittest
from pathlib import Path

from bamboai.memory import LocalMemory


class LocalMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.memory_path = Path(self.temp_dir.name) / "nested" / "memory.jsonl"
        self.memory = LocalMemory(self.memory_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_add_and_read_unicode_messages(self) -> None:
        self.memory.add("user", "سلام BamboAI")
        records = self.memory.recent()

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["role"], "user")
        self.assertEqual(records[0]["content"], "سلام BamboAI")
        self.assertIn("timestamp", records[0])

    def test_recent_respects_limit(self) -> None:
        self.memory.add("user", "اول")
        self.memory.add("user", "دوم")
        self.memory.add("user", "سوم")

        records = self.memory.recent(limit=2)

        self.assertEqual([item["content"] for item in records], ["دوم", "سوم"])

    def test_clear_removes_records(self) -> None:
        self.memory.add("user", "این پیام باید پاک شود")
        self.memory.clear()

        self.assertEqual(self.memory.recent(), [])

    def test_empty_message_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.memory.add("user", "   ")


if __name__ == "__main__":
    unittest.main()
