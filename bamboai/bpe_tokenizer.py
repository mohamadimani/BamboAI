"""A compact byte-free BPE tokenizer for Persian text.

The encoder uses ranked adjacent-pair merging and memoizes repeated pretokens
within each encode call. This keeps local corpus tokenization practical.
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

from .dataset import normalize_persian


BASE_SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")
SPECIAL_TOKENS = BASE_SPECIAL_TOKENS + ("<user>", "<assistant>", "<end>")
TOKENIZER_VERSION = 2
MAX_BPE_MERGES = 16_384
_PRETOKEN_PATTERN = re.compile(r" ?[^\s]+|\s+")


def _normalize(text: str) -> str:
    """Use the exact same Persian normalization as dataset preparation."""
    return normalize_persian(text)


def _pretokenize(text: str) -> list[str]:
    return _PRETOKEN_PATTERN.findall(_normalize(text))


def _sample_training_text(text: str, max_chars: int | None) -> str:
    """Select deterministic, evenly spaced text windows for BPE learning."""
    if max_chars is None or len(text) <= max_chars:
        return text
    if max_chars < 1:
        raise ValueError("max_train_chars must be positive.")

    segment_count = min(100, max(1, max_chars // 20_000))
    segment_size = max(
        1, (max_chars - 2 * (segment_count - 1)) // segment_count
    )
    last_start = max(0, len(text) - segment_size)
    samples: list[str] = []

    for index in range(segment_count):
        fraction = index / max(1, segment_count - 1)
        start = round(fraction * last_start)

        # Align the beginning to a whitespace boundary so words are not cut.
        if start > 0:
            while start < len(text) and not text[start].isspace():
                start += 1

        end = min(start + segment_size, len(text))
        # Align the end too, preserving complete words in each sample.
        if end < len(text) and not text[end].isspace():
            while end > start and not text[end - 1].isspace():
                end -= 1

        if end > start:
            samples.append(text[start:end])

    return "\n\n".join(samples)


def _merge_pair(symbols: list[str], pair: tuple[str, str]) -> list[str]:
    merged: list[str] = []
    index = 0
    while index < len(symbols):
        if (
            index + 1 < len(symbols)
            and symbols[index] == pair[0]
            and symbols[index + 1] == pair[1]
        ):
            merged.append(pair[0] + pair[1])
            index += 2
        else:
            merged.append(symbols[index])
            index += 1
    return merged


class BPETokenizer:
    """Learn frequent adjacent character merges and map text to token IDs."""

    def __init__(
        self,
        vocabulary: Iterable[str],
        merges: Iterable[tuple[str, str]],
    ) -> None:
        self.vocabulary = list(vocabulary)
        if len(self.vocabulary) != len(set(self.vocabulary)):
            raise ValueError("Vocabulary contains duplicate tokens.")
        if tuple(self.vocabulary[: len(BASE_SPECIAL_TOKENS)]) != BASE_SPECIAL_TOKENS:
            raise ValueError("Vocabulary must start with the base special tokens.")
        self.merges = [tuple(pair) for pair in merges]
        if any(
            len(pair) != 2 or not all(isinstance(part, str) for part in pair)
            for pair in self.merges
        ):
            raise ValueError("Merge rules must contain pairs of strings.")
        self.token_to_id = {
            token: index for index, token in enumerate(self.vocabulary)
        }
        # The first occurrence is the effective rank, matching BPE training order.
        self._merge_ranks: dict[tuple[str, str], int] = {}
        for rank, pair in enumerate(self.merges):
            self._merge_ranks.setdefault(pair, rank)

    @classmethod
    def train(
        cls,
        train_text: str,
        *,
        validation_text: str = "",
        additional_text_for_alphabet: str = "",
        num_merges: int = 256,
        max_train_chars: int | None = None,
        include_chat_tokens: bool = False,
        progress_callback: Callable[[int, int, int], None] | None = None,
    ) -> "BPETokenizer":
        """Train BPE merges; optional sampling limits work without shrinking the alphabet."""
        if not isinstance(train_text, str) or not train_text.strip():
            raise ValueError("Training text cannot be empty.")
        if not 0 <= num_merges <= MAX_BPE_MERGES:
            raise ValueError(f"num_merges must be between 0 and {MAX_BPE_MERGES}.")
        if max_train_chars is not None and (
            not isinstance(max_train_chars, int)
            or isinstance(max_train_chars, bool)
            or max_train_chars < 1
        ):
            raise ValueError("max_train_chars must be a positive integer.")

        normalized_train = _normalize(train_text)
        normalized_validation = _normalize(validation_text)
        normalized_additional = _normalize(additional_text_for_alphabet)
        bpe_training_text = _sample_training_text(
            normalized_train, max_train_chars
        )
        train_pretokens = _pretokenize(bpe_training_text)
        frequencies = Counter(train_pretokens)
        sequences = {
            piece: list(piece)
            for piece in frequencies
        }

        # Keep every character from both full splits, even when BPE merges
        # are learned from a bounded sample of the training split.
        alphabet = set(normalized_train)
        alphabet.update(normalized_validation)
        alphabet.update(normalized_additional)
        characters = sorted(alphabet)

        learned_merges: list[tuple[str, str]] = []
        for _ in range(num_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for piece, symbols in sequences.items():
                frequency = frequencies[piece]
                for left, right in zip(symbols, symbols[1:]):
                    pair_counts[(left, right)] += frequency

            if not pair_counts:
                break

            best_count = max(pair_counts.values())
            if best_count < 2:
                break
            best_pair = min(
                pair for pair, count in pair_counts.items()
                if count == best_count
            )
            learned_merges.append(best_pair)

            for piece, symbols in sequences.items():
                if len(symbols) > 1:
                    sequences[piece] = _merge_pair(symbols, best_pair)

            if progress_callback is not None:
                progress_callback(len(learned_merges), num_merges, best_count)

        vocabulary = list(SPECIAL_TOKENS if include_chat_tokens else BASE_SPECIAL_TOKENS)
        for token in characters:
            if token not in vocabulary:
                vocabulary.append(token)
        for left, right in learned_merges:
            merged = left + right
            if merged not in vocabulary:
                vocabulary.append(merged)

        return cls(vocabulary, learned_merges)

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        """Apply the lowest-ranked available merges using a linked-list heap."""
        symbols = list(piece)
        size = len(symbols)
        if size == 0:
            return ()
        if size == 1:
            return (self.token_to_id.get(symbols[0], self.unk_id),)

        previous = [index - 1 for index in range(size)]
        following = [index + 1 for index in range(size)]
        following[-1] = -1
        active = [True] * size
        candidates: list[tuple[int, int, int]] = []

        def push_pair(left: int, right: int) -> None:
            if (
                left >= 0
                and right >= 0
                and active[left]
                and active[right]
                and following[left] == right
            ):
                rank = self._merge_ranks.get((symbols[left], symbols[right]))
                if rank is not None:
                    heapq.heappush(candidates, (rank, left, right))

        for index in range(size - 1):
            push_pair(index, index + 1)

        while candidates:
            rank, left, right = heapq.heappop(candidates)
            if (
                not active[left]
                or not active[right]
                or following[left] != right
                or self._merge_ranks.get((symbols[left], symbols[right])) != rank
            ):
                continue

            symbols[left] += symbols[right]
            active[right] = False
            successor = following[right]
            following[left] = successor
            if successor != -1:
                previous[successor] = left

            push_pair(previous[left], left)
            push_pair(left, successor)

        encoded: list[int] = []
        index = 0
        while index != -1:
            if active[index]:
                encoded.append(self.token_to_id.get(symbols[index], self.unk_id))
            index = following[index]
        return tuple(encoded)

    def encode(
        self,
        text: str,
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[int]:
        """Encode text quickly, memoizing repeated pretokens in this call."""
        normalized = _normalize(text)
        total_chars = len(normalized)
        encoded: list[int] = []
        piece_cache: dict[str, tuple[int, ...]] = {}
        last_reported = 0

        # Reserved markers are encoded atomically when they exist in this
        # tokenizer. Legacy V1/V2 tokenizers without these markers remain loadable.
        markers = sorted(
            (
                marker for marker in SPECIAL_TOKENS
                if marker in self.token_to_id
            ),
            key=len,
            reverse=True,
        )
        # One pass over the text finds all markers; searching again for every
        # marker after each segment is quadratic on large corpora.
        found = (
            re.finditer("|".join(map(re.escape, markers)), normalized)
            if markers else iter(())
        )
        cursor = 0
        while cursor < total_chars:
            match_ = next(found, None)
            next_match = (match_.start(), match_.group(0)) if match_ else None

            segment_end = next_match[0] if next_match else total_chars
            plain = normalized[cursor:segment_end]
            for match in _PRETOKEN_PATTERN.finditer(plain):
                piece = match.group(0)
                piece_ids = piece_cache.get(piece)
                if piece_ids is None:
                    piece_ids = self._encode_piece(piece)
                    piece_cache[piece] = piece_ids
                encoded.extend(piece_ids)

            if next_match is None:
                cursor = total_chars
            else:
                position, marker = next_match
                encoded.append(self.token_to_id[marker])
                cursor = position + len(marker)

            if progress_callback is not None and (
                cursor - last_reported >= 500_000 or cursor == total_chars
            ):
                progress_callback(cursor, total_chars)
                last_reported = cursor

        if progress_callback is not None and total_chars == 0:
            progress_callback(0, 0)
        return encoded

    def decode(self, token_ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to normalized text."""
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
        """Save tokenizer vocabulary and merge rules as UTF-8 JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        has_chat_markers = tuple(
            self.vocabulary[: len(SPECIAL_TOKENS)]
        ) == SPECIAL_TOKENS
        payload = {
            "version": TOKENIZER_VERSION if has_chat_markers else 1,
            "type": "bpe",
            "vocabulary": self.vocabulary,
            "merges": [list(pair) for pair in self.merges],
        }
        destination.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        """Load and validate a BPE tokenizer."""
        source = Path(path)
        payload = json.loads(source.read_text(encoding="utf-8"))
        version = payload.get("version")
        if version not in (1, TOKENIZER_VERSION):
            raise ValueError("Unsupported tokenizer file version.")
        if payload.get("type") != "bpe":
            raise ValueError("Unsupported tokenizer type.")
        vocabulary = payload.get("vocabulary")
        merges = payload.get("merges")
        if not isinstance(vocabulary, list) or not all(
            isinstance(token, str) for token in vocabulary
        ):
            raise ValueError("Tokenizer vocabulary is invalid.")
        if not isinstance(merges, list):
            raise ValueError("Tokenizer merge rules are invalid.")
        if version == TOKENIZER_VERSION and tuple(vocabulary[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ValueError("Version 2 tokenizer is missing reserved chat markers.")
        return cls(vocabulary, merges)
