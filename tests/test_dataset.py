"""Tests for Persian dataset preparation."""

import tempfile
import unittest
from pathlib import Path

from bamboai.dataset import (
    clean_flattened_wikipedia_article,
    clean_local_wikipedia_corpus,
    clean_wikipedia_text,
    normalize_persian,
    prepare_corpus,
)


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

    def test_clean_wikipedia_text_drops_reference_tail_sections(self) -> None:
        raw = (
            "== عنوان ==\n"
            "متن اصلی مقاله درباره موضوع مورد بحث.\n"
            "== جستارهای وابسته ==\n"
            "فهرست مطالب مرتبط\n"
            "== منابع ==\n"
            "منبع شماره یک\n"
            "== پیوند به بیرون ==\n"
            "https://example.com\n"
            "رده:آزمایش"
        )
        cleaned = clean_wikipedia_text(raw)
        self.assertIn("متن اصلی مقاله", cleaned)
        self.assertNotIn("فهرست مطالب", cleaned)
        self.assertNotIn("منبع شماره", cleaned)
        self.assertNotIn("پیوند به بیرون", cleaned)
        self.assertNotIn("رده:", cleaned)

    def test_clean_flattened_article_removes_trailing_metadata(self) -> None:
        article_body = "این مقاله متن اصلی و معتبر فارسی درباره یک موضوع است. " * 10
        raw = (
            article_body
            + "جستارهای وابسته فهرست شهرها منابع منبع شماره یک "
            + "پیوند به بیرون https://example.com "
            + "رده:افراد زنده رده:زادگان"
        )
        cleaned = clean_flattened_wikipedia_article(raw)
        self.assertTrue(cleaned.startswith("این مقاله متن اصلی"))
        self.assertNotIn("جستارهای وابسته", cleaned)
        self.assertNotIn("منبع شماره", cleaned)
        self.assertNotIn("پیوند به بیرون", cleaned)
        self.assertNotIn("رده:", cleaned)

    def test_flattened_cleaner_preserves_sarde_and_plain_resources(self) -> None:
        text = (
            "این مقاله درباره زنبور است و نام علمی آن سرده: Exeirus lateritius است. "
            "همچنین منابع غذایی زنبور شامل شهد و گرده گل است."
        )
        cleaned = clean_flattened_wikipedia_article(text)
        self.assertIn("سرده:", cleaned)
        self.assertIn("منابع غذایی", cleaned)

    def test_flattened_cleaner_removes_navigation_from_short_articles(self) -> None:
        article = "کی هورست شناگر اهل استرالیا است. "
        text = article + "جستارهای وابسته فهرست شناگران رکورددار المپیک منابع"
        cleaned = clean_flattened_wikipedia_article(text)
        self.assertIn("کی هورست", cleaned)
        self.assertNotIn("جستارهای وابسته", cleaned)
        self.assertNotIn("فهرست شناگران", cleaned)

    def test_flattened_cleaner_preserves_plain_resource_phrases(self) -> None:
        text = (
            "این مقاله درباره منابع غذایی و منابع طبیعی منطقه است. "
            "اطلاعات منابع انسانی نیز در متن آمده است."
        )
        cleaned = clean_flattened_wikipedia_article(text)
        self.assertIn("منابع غذایی", cleaned)
        self.assertIn("منابع طبیعی", cleaned)
        self.assertIn("منابع انسانی", cleaned)

    def test_flattened_cleaner_removes_navigation_and_wikipedia_attribution(self) -> None:
        article = "این مقاله متن اصلی و معتبر فارسی درباره یک موضوع است. " * 8
        text = (
            article
            + "جستارهای وابسته موضوع مرتبط پانویس منابع Wikipedia contributors, "
            + '"Example article," Wikipedia, The Free Encyclopedia.'
        )
        cleaned = clean_flattened_wikipedia_article(text)
        self.assertNotIn("جستارهای وابسته", cleaned)
        self.assertNotIn("پانویس", cleaned)
        self.assertNotIn("Wikipedia contributors", cleaned)

    def test_clean_flattened_article_removes_late_references_without_hard_marker(self) -> None:
        article_body = "این مقاله متن اصلی و معتبر فارسی درباره یک موضوع است. " * 10
        raw = article_body + "منابع و مآخذ فهرست منابع و اطلاعات تکمیلی"
        cleaned = clean_flattened_wikipedia_article(raw)
        self.assertTrue(cleaned.startswith("این مقاله متن اصلی"))
        self.assertNotIn("منابع و مآخذ", cleaned)
        self.assertNotIn("فهرست منابع", cleaned)

    def test_clean_local_corpus_preserves_source_and_writes_new_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "wiki_general_10k.txt"
            output = root / "wiki_general_10k_clean.txt"
            article = "متن اصلی مقاله فارسی و مفید است. " * 8
            source.write_text(
                article + "رده:افراد زنده\n\n"
                + article + "رده:افراد زنده",
                encoding="utf-8",
            )

            stats = clean_local_wikipedia_corpus(source, output)

            self.assertEqual(stats["source_documents"], 2)
            self.assertEqual(stats["cleaned_documents"], 1)
            self.assertEqual(stats["removed_documents"], 1)
            self.assertEqual(stats["source_category_markers"], 2)
            self.assertEqual(stats["cleaned_category_markers"], 0)
            self.assertIn("رده:", source.read_text(encoding="utf-8"))
            self.assertNotIn("رده:", output.read_text(encoding="utf-8"))

    def test_prepare_corpus_prefers_clean_wikipedia_sample(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            seed = root / "seed.txt"
            extra = root / "raw"
            output = root / "processed"
            extra.mkdir()
            seed.write_text("متن بذر اول\n\nمتن بذر دوم", encoding="utf-8")
            (extra / "wiki_general_10k.txt").write_text(
                "متن خام آلوده\n\nمتن خام دیگر", encoding="utf-8"
            )
            (extra / "wiki_general_10k_clean.txt").write_text(
                "متن پاک اول\n\nمتن پاک دوم", encoding="utf-8"
            )
            (extra / "wiki_general_100k.txt").write_text(
                "نمونه قدیمی\n\nنمونه قدیمی دیگر", encoding="utf-8"
            )
            (extra / "wiki_general_sample.txt").write_text(
                "نمونه آلوده قدیمی\n\nنمونه آلوده دیگر", encoding="utf-8"
            )

            stats = prepare_corpus(seed, extra, output, 0.25)
            train = (output / "train.txt").read_text(encoding="utf-8")
            validation = (output / "validation.txt").read_text(encoding="utf-8")
            combined = train + validation

            self.assertEqual(stats["source_files"], 2)
            self.assertIn("متن پاک", combined)
            self.assertNotIn("متن خام", combined)
            self.assertNotIn("نمونه قدیمی", combined)
            self.assertNotIn("نمونه آلوده", combined)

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
