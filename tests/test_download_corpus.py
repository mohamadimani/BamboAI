"""Tests for the public corpus sampler helpers."""

import unittest

from bamboai.download_corpus import (
    _retry_wait_seconds,
    extract_documents,
    sample_offsets,
)


class CorpusDownloadTests(unittest.TestCase):
    def test_sample_offsets_spread_pages(self) -> None:
        pages = sample_offsets(total_rows=1_000, requested_rows=250)
        self.assertEqual(len(pages), 3)
        self.assertEqual(sum(length for _, length in pages), 250)
        self.assertEqual(pages[0][0], 0)
        self.assertGreater(pages[-1][0], 700)

    def test_sample_offsets_reject_invalid_count(self) -> None:
        with self.assertRaises(ValueError):
            sample_offsets(total_rows=10, requested_rows=0)

    def test_retry_wait_uses_retry_after_header(self) -> None:
        self.assertEqual(_retry_wait_seconds({"Retry-After": "45"}, 1), 45)

    def test_retry_wait_uses_ratelimit_reset_header(self) -> None:
        self.assertEqual(_retry_wait_seconds({"RateLimit": '"pages";r=0;t=120'}, 1), 120)

    def test_retry_wait_has_conservative_fallback(self) -> None:
        self.assertEqual(_retry_wait_seconds({}, 1), 300)

    def test_extract_documents_keeps_unique_persian_text(self) -> None:
        payload = {
            "rows": [
                {"row": {"title": "عنوان اول", "text": "این یک متن فارسی معتبر است. " * 8}},
                {"row": {"title": "عنوان اول", "text": "این یک متن فارسی معتبر است. " * 8}},
                {"row": {"title": 4, "text": "متن نامعتبر"}},
                {"row": {"title": "کوتاه", "text": "متن کوتاه"}},
            ]
        }
        docs = extract_documents(payload)
        self.assertEqual(len(docs), 1)
        self.assertIn("عنوان اول", docs[0])
        self.assertNotIn("\n", docs[0])

    def test_extract_documents_drops_reference_and_category_sections(self) -> None:
        body = "این یک متن فارسی معتبر درباره موضوع مقاله است. " * 8
        payload = {
            "rows": [
                {
                    "row": {
                        "title": "عنوان مقاله",
                        "text": (
                            body
                            + "\n== جستارهای وابسته ==\nفهرست مرتبط"
                            + "\n== منابع ==\nمنبع آزمایشی"
                            + "\n== پیوند به بیرون ==\nhttps://example.com"
                            + "\nرده:افراد زنده"
                        ),
                    }
                }
            ]
        }
        docs = extract_documents(payload)
        self.assertEqual(len(docs), 1)
        self.assertIn("متن فارسی معتبر", docs[0])
        self.assertNotIn("جستارهای وابسته", docs[0])
        self.assertNotIn("منبع آزمایشی", docs[0])
        self.assertNotIn("پیوند به بیرون", docs[0])
        self.assertNotIn("رده:", docs[0])


if __name__ == "__main__":
    unittest.main()
