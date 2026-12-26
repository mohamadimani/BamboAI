"""Tests for preparing the Digiato V2 pretraining corpus."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bamboai.prepare_v2_pretraining import (
    clean_article_text,
    prepare_pretraining_corpus,
    _remove_near_duplicates,
)


def _article(index: int, *, topic: str = "فناوری", text: str | None = None):
    body = text or (
        f"این مقاله شماره {index} درباره فناوری است.\n\n"
        + (" ".join(
            f"شناسه{index}_{part} موضوع اختصاصی مقاله"
            for part in range(24)
        ) + " ") * 4
        + ("متن آموزشی مفید درباره رایانه و نرم‌افزار. " * 12)
    )
    return {
        "title": f"عنوان مقاله {index}",
        "topic": topic,
        "article_url": f"https://digiato.com/article-{index}",
        "text": body,
    }


class PrepareV2PretrainingTests(unittest.TestCase):
    def test_removes_navigation_only_lines_but_keeps_inline_phrase(self):
        text = (
            "پاراگراف اول درباره مطالب مرتبط با فناوری است.\n"
            "بیشتر بخوانید: خبر دیگر دیجیاتو\n"
            "پاراگراف دوم همچنان درباره فناوری است."
        )
        cleaned = clean_article_text(text)
        self.assertIn("مطالب مرتبط با فناوری", cleaned)
        self.assertNotIn("خبر دیگر دیجیاتو", cleaned)
        self.assertIn("پاراگراف دوم", cleaned)

    def test_prepare_splits_documents_and_preserves_raw_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw = root / "raw.jsonl"
            out = root / "processed"
            rows = [
                _article(i, topic=("فناوری" if i % 2 else "علمی"))
                for i in range(12)
            ]
            raw_text = "\n".join(
                json.dumps(row, ensure_ascii=False) for row in rows
            ) + "\n"
            raw.write_text(raw_text, encoding="utf-8")

            report = prepare_pretraining_corpus(raw, out, seed=3)

            self.assertEqual(raw.read_text(encoding="utf-8"), raw_text)
            self.assertEqual(report["records_total"], 12)
            self.assertEqual(report["records_usable"], 12)
            self.assertEqual(
                report["train_documents"] + report["validation_documents"]
                + report["test_documents"], 12
            )
            self.assertIn("<eos>", (out / "train.txt").read_text(encoding="utf-8"))
            self.assertTrue((out / "test.txt").is_file())
            self.assertTrue((out / "test.jsonl").is_file())
            self.assertTrue((out / "train.txt").is_file())
            self.assertTrue((out / "validation.txt").is_file())
            self.assertTrue((out / "train.jsonl").is_file())
            self.assertTrue((out / "validation.jsonl").is_file())
            self.assertTrue((out / "stats.json").is_file())

    def test_duplicate_articles_are_removed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw = root / "raw.jsonl"
            row_a = _article(1, text="متن تکراری درباره فناوری. " * 12)
            row_b = dict(row_a, title="عنوان دیگر", article_url="https://digiato.com/other")
            raw.write_text(
                "\n".join(
                    json.dumps(row, ensure_ascii=False) for row in (row_a, row_b)
                ) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                prepare_pretraining_corpus(raw, root / "out")


    def test_near_duplicate_filter_removes_a_rewritten_copy(self):
        base = " ".join(
            f"واژه تخصصی شماره {index} برای بررسی فناوری و رایانه"
            for index in range(120)
        )
        rewritten = base.replace("بررسی فناوری", "مطالعه فناوری", 2)
        records = [
            {"title": "اصل", "text": base, "topic": "فناوری", "article_url": "a"},
            {"title": "بازنویسی", "text": rewritten, "topic": "فناوری", "article_url": "b"},
        ]
        kept, removed = _remove_near_duplicates(records)
        self.assertEqual(len(kept), 1)
        self.assertEqual(removed, 1)

    def test_short_articles_are_skipped(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw = root / "raw.jsonl"
            rows = [
                _article(1, text="کوتاه"),
                _article(2),
                _article(3),
                _article(4),
            ]
            raw.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                encoding="utf-8",
            )
            report = prepare_pretraining_corpus(raw, root / "out")
            self.assertEqual(report["articles_under_minimum_length"], 1)
            self.assertEqual(report["records_usable"], 3)

    def test_refuses_to_overwrite_without_force(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw = root / "raw.jsonl"
            rows = [_article(i) for i in range(4)]
            raw.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                encoding="utf-8",
            )
            out = root / "out"
            prepare_pretraining_corpus(raw, out)
            with self.assertRaises(FileExistsError):
                prepare_pretraining_corpus(raw, out)


if __name__ == "__main__":
    unittest.main()
