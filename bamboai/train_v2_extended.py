"""Run the V2.1 trainer on the extended data, in its own model folder."""

from __future__ import annotations

from . import train_v2_pretraining as trainer
from .extend_v2_pretraining import NEW_DATA, NEW_MODEL


def use_folders(data=NEW_DATA, model=NEW_MODEL) -> None:
    trainer.DATA_DIR = data
    trainer.TRAIN_PATH = data / "train.txt"
    trainer.VALIDATION_PATH = data / "validation.txt"
    trainer.TEST_PATH = data / "test.txt"
    trainer.MODEL_DIR = model
    trainer.CACHE_DIR = model / "token_cache"
    trainer.TOKENIZER_PATH = model / "tokenizer.json"
    trainer.LAST_CHECKPOINT_PATH = model / "last.pt"
    trainer.BEST_CHECKPOINT_PATH = model / "best.pt"
    trainer.HISTORY_PATH = model / "training_history.json"


def main(argv: list[str] | None = None) -> None:
    use_folders()
    trainer.main(argv)


if __name__ == "__main__":
    main()
