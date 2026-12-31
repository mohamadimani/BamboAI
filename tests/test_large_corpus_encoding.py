"""Chunked corpus encoding must match one-pass encoding exactly."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bamboai import token_cache
from bamboai.bpe_tokenizer import BPETokenizer


class ChunkedEncodingTests(unittest.TestCase):
    def test_small_chunks_give_identical_tokens(self):
        text = "".join(
            f"سلام دنیا {i}\n\nکتاب و  خانه‌ها\n\n<eos>\n\n" for i in range(50)
        )
        tokenizer = BPETokenizer.train(text, num_merges=30)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "train.txt"
            source.write_text(text, encoding="utf-8")
            with mock.patch.object(token_cache, "CHUNK_CHARS", 100):
                ids, _ = token_cache.load_or_encode_token_ids(
                    source, tokenizer, "train", cache_dir=Path(directory) / "cache"
                )
        self.assertEqual(ids.tolist(), tokenizer.encode(text))


if __name__ == "__main__":
    unittest.main()
