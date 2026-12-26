"""Tests for the non-Wikipedia V2 corpus downloader and auditor."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bamboai import download_v2_corpus as v2


class DownloadV2CorpusTests(unittest.TestCase):
    def _record(
        self,
        *,
        text: str = "این یک متن فارسی معتبر درباره فناوری و رایانه است. " * 5,
        title: str = "عنوان آزمایشی",
        topic: str = "تکنولوژی",
        article_url: str = "https://digiato.com/article/example",
    ) -> dict[str, str]:
        return {
            "text": text,
            "title": title,
            "topic": topic,
            "article_url": article_url,
            "website_url": "https://digiato.com/",
            "author": "نویسنده",
        }

    def test_audit_counts_valid_persian_records_and_topics(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "pilot.jsonl"
            rows = [
                self._record(topic="تکنولوژی"),
                self._record(
                    title="مقاله دوم",
                    text="این متن فارسی دوم درباره نرم افزار و برنامه نویسی است. " * 4,
                    topic="علمی",
                    article_url="https://www.digiato.com/post/2",
                ),
            ]
            path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
                encoding="utf-8",
            )

            report = v2.audit_jsonl(path)

            self.assertEqual(report["records_total"], 2)
            self.assertEqual(report["records_valid"], 2)
            self.assertEqual(report["invalid_json_lines"], 0)
            self.assertEqual(report["unique_topics"], 2)
            self.assertGreater(report["persian_character_ratio"], 0.9)
            self.assertEqual(report["html_tag_occurrences_in_text"], 0)

    def test_audit_detects_invalid_json_schema_and_foreign_urls(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "pilot.jsonl"
            rows = [
                json.dumps(self._record(), ensure_ascii=False),
                "{invalid json",
                json.dumps({"title": "missing body"}, ensure_ascii=False),
                json.dumps(
                    self._record(article_url="https://example.com/not-digiato"),
                    ensure_ascii=False,
                ),
                json.dumps(
                    self._record(text="This article contains no Persian script."),
                    ensure_ascii=False,
                ),
            ]
            path.write_text("\n".join(rows), encoding="utf-8")

            report = v2.audit_jsonl(path)

            self.assertEqual(report["records_total"], 5)
            self.assertEqual(report["records_valid"], 1)
            self.assertEqual(report["invalid_json_lines"], 1)
            self.assertEqual(report["invalid_schema_records"], 1)
            self.assertEqual(report["non_digiato_urls"], 1)
            self.assertEqual(report["non_persian_records"], 1)

    def test_audit_detects_duplicate_and_html_content(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "pilot.jsonl"
            row = self._record(text="<p>" + "متن فارسی معتبر برای ممیزی. " * 6 + "</p>")
            path.write_text(
                "\n".join(
                    json.dumps(item, ensure_ascii=False)
                    for item in (row, dict(row, title="عنوان تکراری"))
                ),
                encoding="utf-8",
            )

            report = v2.audit_jsonl(path)

            self.assertEqual(report["records_valid"], 2)
            self.assertEqual(report["duplicate_text_records_after_first"], 1)
            # Each of the two duplicate records contains an opening and closing p tag.
            self.assertEqual(report["html_tag_occurrences_in_text"], 4)

    def test_download_file_writes_atomically_and_returns_hash(self) -> None:
        payload = b'{"text":"sample"}\n'

        class FakeResponse(io.BytesIO):
            status = 200

            def __init__(self, value: bytes) -> None:
                super().__init__(value)
                self.headers = {"Content-Length": str(len(value))}

        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "download.jsonl"
            with patch.object(v2, "urlopen", return_value=FakeResponse(payload)):
                result = v2.download_file(
                    "https://example.test/data.jsonl",
                    destination,
                )

            self.assertTrue(result["downloaded"])
            self.assertEqual(destination.read_bytes(), payload)
            self.assertEqual(result["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertFalse(destination.with_name(destination.name + ".part").exists())

    def test_existing_download_is_reused_without_force(self) -> None:
        payload = b"existing content"
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "download.jsonl"
            destination.write_bytes(payload)
            with patch.object(v2, "urlopen") as mocked:
                result = v2.download_file(
                    "https://example.test/data.jsonl",
                    destination,
                )

            mocked.assert_not_called()
            self.assertFalse(result["downloaded"])
            self.assertEqual(result["bytes"], len(payload))


if __name__ == "__main__":
    unittest.main()
