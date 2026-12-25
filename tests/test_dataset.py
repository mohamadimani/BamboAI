"""Tests for Persian dataset preparation."""

import tempfile
import unittest
from pathlib import Path

from bamboai.dataset import clean_wikipedia_text, normalize_persian, prepare_corpus


class DatasetTests(unittest.TestCase):
    def test_normalize_arabic_variants_and_whitespace(self) -> None:
        text = "  سلام   كِتاب  \n\n\n دنيا  "
        self.assertEqual(normalize_persian(text), "سلام کتاب\n\nدنیا")

    def test_clean_wikipedia_markup(self) -> None:
        raw = (
            "== عنوان ==\n"
            "متن [[پیوند|فارسی]] و {{جعبه|اطلاعات}} "
            "<ref>منبع</ref>\n"
            "{| class='wikitable'\n|-\n| داده جدول\n|}\n"
            "[[رده:آزمایش]]"
        )
        cleaned = clean_wikipedia_text(raw)
        self.assertIn("عنوان", cleaned)
        self.assertIn("فارسی", cleaned)
        self.assertNotIn("جعبه", cleaned)
        self.assertNotIn("منبع", cleaned)
        self.assertNotIn("داده جدول", cleaned)
        self.assertNotIn("رده", cleaned)

    def test_prepare_corpus_creates_splits_and_stats(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            seed = root / "seed.txt"
            extra = root / "raw"
            output = root / "processed"
            extra.mkdir()
            seed.write_text("پاراگراف اول.\n\nپاراگراف دوم.", encoding="utf-8")
            (extra / "more.txt").write_text(
                "پاراگراف سوم.\n\nپاراگراف چهارم.", encoding="utf-8"
            )
            stats = prepare_corpus(seed, extra, output, validation_ratio=0.25)

            self.assertEqual(stats["source_files"], 2)
            self.assertEqual(stats["paragraphs"], 4)
            self.assertEqual(stats["split_seed"], 42)
            self.assertTrue((output / "train.txt").is_file())
            self.assertTrue((output / "validation.txt").is_file())
            self.assertTrue((output / "stats.json").is_file())
            train = (output / "train.txt").read_text(encoding="utf-8")
            validation = (output / "validation.txt").read_text(encoding="utf-8")
            self.assertTrue(train.strip())
            self.assertTrue(validation.strip())
            self.assertNotEqual(train, validation)

    def test_split_is_reproducible_and_keeps_every_paragraph(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            seed = root / "seed.txt"
            extra = root / "raw"
            output = root / "processed"
            extra.mkdir()

            paragraphs = [f"مقاله شماره {index} با متن آزمایشی." for index in range(12)]
            seed.write_text("\n\n".join(paragraphs[:4]), encoding="utf-8")
            (extra / "articles.txt").write_text(
                "\n\n".join(paragraphs[4:]), encoding="utf-8"
            )

            stats = prepare_corpus(seed, extra, output, 0.25, split_seed=123)
            first_train = (output / "train.txt").read_text(encoding="utf-8")
            first_validation = (output / "validation.txt").read_text(encoding="utf-8")

            prepare_corpus(seed, extra, output, 0.25, split_seed=123)
            second_train = (output / "train.txt").read_text(encoding="utf-8")
            second_validation = (output / "validation.txt").read_text(encoding="utf-8")

            self.assertEqual(first_train, second_train)
            self.assertEqual(first_validation, second_validation)
            self.assertEqual(stats["split_seed"], 123)

            resulting_paragraphs = set(
                (first_train.strip() + "\n\n" + first_validation.strip()).split("\n\n")
            )
            self.assertEqual(resulting_paragraphs, set(paragraphs))

    def test_requires_two_paragraphs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            seed = root / "seed.txt"
            seed.write_text("فقط یک پاراگراف", encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_corpus(seed, root / "missing", root / "out")

    def test_invalid_validation_ratio(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            seed = root / "seed.txt"
            seed.write_text("اول\n\nدوم", encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_corpus(seed, root / "raw", root / "out", 0.01)


if __name__ == "__main__":
    unittest.main()
