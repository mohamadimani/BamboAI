"""Tests for the conservative BamboAI V2 SFT preparation pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bamboai.prepare_v2_sft import (
    _split_by_conversation,
    classify_conversation,
    prepare_sft_dataset,
)


def conversation(user: str, assistant: str, *, turns: int = 2):
    messages = []
    for index in range(turns // 2):
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": assistant})
    return messages


class PrepareV2SFTTests(unittest.TestCase):
    def test_normal_conversation_is_not_quarantined(self):
        hard, review = classify_conversation(
            conversation(
                "Node.js چیست؟",
                "Node.js محیط اجرای جاوااسکریپت در سمت سرور است.",
            )
        )
        self.assertEqual(hard, [])
        self.assertEqual(review, [])

    def test_phone_number_is_quarantined(self):
        hard, _ = classify_conversation(
            conversation(
                "چطور تماس بگیرم؟",
                "برای تماس با شماره 9099075305 اقدام کنید.",
            )
        )
        self.assertIn("personal_or_contact_information", hard)

    def test_email_is_quarantined(self):
        hard, _ = classify_conversation(
            conversation(
                "راه تماس چیست؟",
                "از طریق help@example.com پیام بدهید.",
            )
        )
        self.assertIn("personal_or_contact_information", hard)

    def test_explicit_group_control_conspiracy_is_quarantined(self):
        hard, _ = classify_conversation(
            conversation(
                "چرا هالیوود این فیلم‌ها را می‌سازد؟",
                "هالیوود در دست صهیونیست‌هاست و اهدافی را دنبال می‌کند.",
            )
        )
        self.assertIn("targeted_group_control_conspiracy", hard)

    def test_ordinary_mention_of_jewish_history_is_not_quarantined(self):
        hard, _ = classify_conversation(
            conversation(
                "موضوع این کتاب چیست؟",
                "این کتاب درباره تاریخ یهودیان در اروپا است.",
            )
        )
        self.assertEqual(hard, [])

    def test_time_sensitive_answer_is_kept_but_flagged(self):
        hard, review = classify_conversation(
            conversation(
                "فصل بعدی چه زمانی می‌آید؟",
                "طبق اعلام نویسنده، فصل جدید جمعه منتشر می‌شود.",
            )
        )
        self.assertEqual(hard, [])
        self.assertIn("time_sensitive_claim_needs_date_context", review)

    def test_split_is_deterministic_and_keeps_records_separate(self):
        records = [
            {"messages": conversation(f"پرسش {i}", f"پاسخ {i}", turns=4)}
            for i in range(20)
        ]
        train_a, validation_a, test_a = _split_by_conversation(records, 0.1, 42)
        train_b, validation_b, test_b = _split_by_conversation(records, 0.1, 42)
        self.assertEqual(train_a, train_b)
        self.assertEqual(validation_a, validation_b)
        self.assertEqual(test_a, test_b)
        self.assertEqual(len(train_a) + len(validation_a) + len(test_a), len(records))
        self.assertFalse(set(map(id, train_a)) & set(map(id, validation_a)))
        self.assertFalse(set(map(id, train_a)) & set(map(id, test_a)))
        self.assertFalse(set(map(id, validation_a)) & set(map(id, test_a)))

    def test_repeated_first_user_prompts_never_cross_splits(self):
        records = [
            {"messages": conversation(f"پرسش مستقل {i}", f"پاسخ {i}")}
            for i in range(18)
        ]
        repeated_a = {"messages": conversation("سؤال تکراری", "پاسخ اول")}
        repeated_b = {"messages": conversation("سؤال تکراری", "پاسخ دوم")}
        records.extend([repeated_a, repeated_b])
        train, validation, test = _split_by_conversation(records, 0.1, 42)
        memberships = [
            split_name
            for split_name, split in (
                ("train", train), ("validation", validation), ("test", test)
            )
            if repeated_a in split or repeated_b in split
        ]
        self.assertEqual(len(memberships), 1)
        selected = {
            "train": train, "validation": validation, "test": test
        }[memberships[0]]
        self.assertIn(repeated_a, selected)
        self.assertIn(repeated_b, selected)

    def test_prepare_keeps_raw_and_writes_train_validation_quarantine(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw = root / "raw.jsonl"
            out = root / "processed"
            rows = [
                {"messages": conversation("رایانه چیست؟", "رایانه وسیله‌ای برای پردازش داده است.")},
                {"messages": conversation("راه تماس چیست؟", "با شماره 9099075305 تماس بگیرید.")},
                {"messages": conversation("چه زمانی می‌آید؟", "فردا منتشر می‌شود.")},
            ]
            raw_text = "\n".join(
                json.dumps(row, ensure_ascii=False) for row in rows
            ) + "\n"
            raw.write_text(raw_text, encoding="utf-8")

            report = prepare_sft_dataset(raw, out, seed=7)

            self.assertEqual(raw.read_text(encoding="utf-8"), raw_text)
            self.assertEqual(report["input_records"], 3)
            self.assertEqual(report["accepted_records"], 2)
            self.assertEqual(report["quarantined_records"], 1)
            self.assertEqual(
                report["train_records"] + report["validation_records"]
                + report["test_records"], 2
            )
            self.assertTrue((out / "train.jsonl").is_file())
            self.assertTrue((out / "validation.jsonl").is_file())
            self.assertTrue((out / "test.jsonl").is_file())
            self.assertTrue((out / "quarantine.jsonl").is_file())
            self.assertTrue((out / "quality_report.json").is_file())

    def test_refuses_to_overwrite_without_force(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw = root / "raw.jsonl"
            raw.write_text(
                json.dumps(
                    {"messages": conversation("سلام؟", "سلام، چطور می‌توانم کمک کنم؟")},
                    ensure_ascii=False,
                ) + "\n",
                encoding="utf-8",
            )
            out = root / "out"
            prepare_sft_dataset(raw, out)
            with self.assertRaises(FileExistsError):
                prepare_sft_dataset(raw, out)


if __name__ == "__main__":
    unittest.main()
