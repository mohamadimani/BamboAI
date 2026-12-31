"""End-to-end test: train tiny, extend the data, resume from the same weights."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from bamboai import extend_v2_pretraining as extend
from bamboai import train_v2_extended as extended
from bamboai import train_v2_pretraining as trainer


def article(seed: int) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice("سلام دنیا کتاب خانه آب نان".split()) + str(rng.randrange(99))
                    for _ in range(120))


class ExtendPretrainingTests(unittest.TestCase):
    def test_new_data_continues_from_old_weights(self):
        saved = {name: getattr(trainer, name) for name in dir(trainer) if name.isupper()}
        self.addCleanup(lambda: [setattr(trainer, k, v) for k, v in saved.items()])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, new = root / "old", root / "new"
            old.mkdir()
            for name, seeds in (("train", (1, 2)), ("validation", (3,)), ("test", (4,))):
                (old / f"{name}.txt").write_text(
                    "".join(f"{article(s)}\n\n<eos>\n\n" for s in seeds), encoding="utf-8")
            sft = root / "sft.jsonl"
            sft.write_text(json.dumps({"messages": [
                {"role": "user", "content": "سلام"},
                {"role": "assistant", "content": "دنیا"}]}, ensure_ascii=False) + "\n",
                encoding="utf-8")
            trainer.SFT_TRAIN_PATH = sft
            arguments = ["--epochs", "1", "--steps-per-epoch", "1",
                         "--batch-size", "1", "--bpe-merges", "8", "--threads", "1"]
            extended.use_folders(old, root / "model_old")
            trainer.main(arguments)

            raw = root / "part.jsonl"
            raw.write_text("".join(
                json.dumps({"title": "t", "text": text}, ensure_ascii=False) + "\n"
                for text in (article(5) + ". در ادامه با دیجیاتو همراه باشید.",
                             article(3), article(1))), encoding="utf-8")
            stats = extend.build_data([raw], old, new)
            self.assertEqual((stats["added"], stats["duplicates"]), (1, 2))
            self.assertNotIn("همراه باشید", (new / "train.txt").read_text(encoding="utf-8"))

            extend.carry_over_model(root / "model_old", root / "model_new", new / "train.txt")
            extended.use_folders(new, root / "model_new")
            trainer.main(arguments + ["--resume"])
            resumed = torch.load(root / "model_new" / "last.pt", weights_only=True)
            self.assertEqual(resumed["global_step"], 2)
            self.assertEqual(resumed["epoch"], 2)
            untouched = torch.load(root / "model_old" / "last.pt", weights_only=True)
            self.assertEqual(untouched["global_step"], 1)


if __name__ == "__main__":
    unittest.main()
