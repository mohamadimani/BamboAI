"""Tests for the public corpus sampler helpers."""

import unittest

from bamboai.download_corpus import extract_documents, sample_offsets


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


if __name__ == "__main__":
    unittest.main()
