"""A tiny Unicode character-level tokenizer for BamboAI.

This first tokenizer is intentionally simple and dependency-free. It gives the
first locally trained language model a stable vocabulary to build upon.
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable


SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")
TOKENIZER_VERSION = 1


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text)


class CharacterTokenizer:
    """Map Unicode characters to integer IDs."""

    def __init__(self, vocabulary: Iterable[str]) -> None:
        vocab = list(vocabulary)
        if len(vocab) != len(set(vocab)):
            raise ValueError("Vocabulary contains duplicate tokens.")
        if tuple(vocab[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ValueError("Vocabulary must start with the required special tokens.")
        self.vocabulary = vocab
        self.token_to_id = {token: index for index, token in enumerate(vocab)}

    @classmethod
    def train(cls, texts: Iterable[str]) -> "CharacterTokenizer":
        """Build a vocabulary from the characters present in the supplied text."""
        counts: Counter[str] = Counter()
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("All training texts must be strings.")
            counts.update(_normalize(text))

        # Stable ordering makes tokenizer files reproducible.
        characters = sorted(counts, key=lambda char: (char, -counts[char]))
        return cls((*SPECIAL_TOKENS, *characters))

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Convert text into token IDs."""
        normalized = _normalize(text)
        token_ids = [self.token_to_id.get(char, self.unk_id) for char in normalized]
        if add_bos:
            token_ids.insert(0, self.bos_id)
        if add_eos:
            token_ids.append(self.eos_id)
        return token_ids

    def decode(self, token_ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        """Convert token IDs back into text."""
        output: list[str] = []
        special = set(SPECIAL_TOKENS)
        for token_id in token_ids:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError("Token IDs must be integers.")
            if token_id < 0 or token_id >= self.vocab_size:
                token = "<unk>"
            else:
                token = self.vocabulary[token_id]
            if skip_special_tokens and token in special:
                continue
            output.append(token)
        return "".join(output)

    def save(self, path: str | Path) -> None:
        """Save the vocabulary as UTF-8 JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": TOKENIZER_VERSION,
            "type": "character",
            "vocabulary": self.vocabulary,
        }
        destination.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharacterTokenizer":
        """Load and validate a tokenizer JSON file."""
        source = Path(path)
        payload = json.loads(source.read_text(encoding="utf-8"))
        if payload.get("version") != TOKENIZER_VERSION:
            raise ValueError("Unsupported tokenizer file version.")
        if payload.get("type") != "character":
            raise ValueError("Unsupported tokenizer type.")
        vocabulary = payload.get("vocabulary")
        if not isinstance(vocabulary, list) or not all(
            isinstance(token, str) for token in vocabulary
        ):
            raise ValueError("Tokenizer vocabulary is invalid.")
        return cls(vocabulary)
