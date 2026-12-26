"""Tests for the Persian ChatML V2 downloader and validator."""

from __future__ import annotations

import json
import tempfile
import unittest
from email.message import Message
from urllib.error import HTTPError
from pathlib import Path
from unittest.mock import patch

from bamboai import download_v2_instructions as chat


class DownloadV2InstructionsTests(unittest.TestCase):
    def _messages(self) -> list[dict[str, str]]:
        return [
            {
                "role": "user",
                "content": "شبکه عصبی چیست؟",
            },
            {
                "role": "assistant",
                "content": "شبکه عصبی مدلی محاسباتی است که از لایه‌هایی از واحدهای به‌هم‌پیوسته تشکیل می‌شود.",
            },
        ]

    def test_validate_accepts_persian_alternating_chat(self) -> None:
        clean, reason = chat.validate_messages(self._messages())
        self.assertIsNone(reason)
        self.assertEqual(len(clean or []), 2)
        self.assertEqual((clean or [])[0]["role"], "user")
        self.assertEqual((clean or [])[1]["role"], "assistant")

    def test_validate_rejects_bad_role_order_and_empty_content(self) -> None:
        bad_roles = [
            {"role": "user", "content": "پرسش فارسی"},
            {"role": "user", "content": "پرسش دوم فارسی"},
        ]
        clean, reason = chat.validate_messages(bad_roles)
        self.assertIsNone(clean)
        self.assertEqual(reason, "invalid_role_order")

        empty = [
            {"role": "user", "content": "پرسش فارسی"},
            {"role": "assistant", "content": "   "},
        ]
        clean, reason = chat.validate_messages(empty)
        self.assertIsNone(clean)
        self.assertEqual(reason, "empty_or_invalid_content")

    def test_validate_rejects_non_persian_conversations(self) -> None:
        messages = [
            {"role": "user", "content": "What is a neural network?"},
            {"role": "assistant", "content": "A neural network is a computational model."},
        ]
        clean, reason = chat.validate_messages(messages)
        self.assertIsNone(clean)
        self.assertEqual(reason, "insufficient_persian")

    def test_audit_counts_valid_unique_and_duplicate_conversations(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "chat.jsonl"
            row = {"messages": self._messages()}
            path.write_text(
                "\n".join(
                    json.dumps(item, ensure_ascii=False)
                    for item in (row, row, {"messages": []})
                ),
                encoding="utf-8",
            )

            report = chat.audit_conversations(path)

            self.assertEqual(report["conversations_total"], 3)
            self.assertEqual(report["conversations_valid_unique"], 1)
            self.assertEqual(report["duplicate_conversations_after_first"], 1)
            self.assertEqual(
                report["rejected_by_reason"]["invalid_message_count"],
                1,
            )

    def test_get_json_retries_rate_limit_using_retry_after(self) -> None:
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            def read(self) -> bytes:
                return b'{"ok": true}'

        headers = Message()
        headers["Retry-After"] = "3"
        rate_limit = HTTPError(
            "https://datasets-server.huggingface.co/rows",
            429,
            "Too Many Requests",
            headers,
            None,
        )

        with (
            patch.object(chat, "urlopen", side_effect=[rate_limit, rate_limit, FakeResponse()]) as mocked,
            patch.object(chat.time, "sleep") as sleep,
        ):
            result = chat._get_json("https://datasets-server.huggingface.co/rows")

        self.assertEqual(result, {"ok": True})
        self.assertEqual(mocked.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [3, 3])

    def test_download_writes_jsonl_and_provenance_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_path = root / "raw" / "chat.jsonl"
            output_dir = output_path.parent
            report_path = output_dir / "chat.audit.json"
            manifest_path = root / "manifest.json"
            rows = [
                {"row": {"messages": self._messages()}},
                {
                    "row": {
                        "messages": [
                            {"role": "user", "content": "رایانه چیست؟"},
                            {
                                "role": "assistant",
                                "content": "رایانه دستگاهی برای پردازش داده‌ها و اجرای دستورها است.",
                            },
                        ]
                    }
                },
            ]

            with (
                patch.object(chat, "OUTPUT_PATH", output_path),
                patch.object(chat, "OUTPUT_DIR", output_dir),
                patch.object(chat, "REPORT_PATH", report_path),
                patch.object(chat, "MANIFEST_PATH", manifest_path),
                patch.object(chat, "_find_train_config", return_value="default"),
                patch.object(
                    chat,
                    "_get_json",
                    return_value={"num_rows_total": 2, "rows": rows},
                ),
            ):
                result = chat.download_conversations()

            self.assertEqual(result["written_unique"], 2)
            self.assertTrue(output_path.is_file())
            self.assertTrue(report_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["sources"][0]["source_id"], "persian_gk_cleaned")
            self.assertEqual(
                result["report"]["conversations_valid_unique"],
                2,
            )


if __name__ == "__main__":
    unittest.main()
