"""Byte-level BPE tokenizer with fixed special-token IDs.

Layout: PAD=0, BOS=1, EOS=2, byte tokens 3..258, merge tokens 259..vocab_size-1.
Training uses the `tokenizers` library (Rust BPE, deterministic). Text is
pre-tokenized with the GPT-2 regex and every byte is encodable, so unknown
input is impossible and decode(encode(x)) == x for all valid text.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>"]
PAD_ID, BOS_ID, EOS_ID = 0, 1, 2
BYTE_OFFSET = 3
TOKENIZER_FILE = "tokenizer.json"
VOCAB_FILE = "vocab.json"


class NeuralisTokenizer:
    def __init__(self, tok: Tokenizer):
        self._tok = tok
        self._tok.no_padding()
        self._tok.no_truncation()

    @classmethod
    def train(
        cls,
        texts: list[str],
        vocab_size: int = 4096,
        seed: int = 1337,
    ) -> "NeuralisTokenizer":
        """Train a BPE tokenizer from raw texts (must be training-split only)."""
        if vocab_size <= 258 or vocab_size > 65536:
            raise ValueError("vocab_size must be in (258, 65536]")
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        # Shuffle deterministically so a bounded sample still covers the corpus.
        order = list(range(len(texts)))
        random.Random(seed).shuffle(order)
        tok.train_from_iterator((texts[i] for i in order), trainer=trainer)
        obj = cls(tok)
        obj._check_layout(vocab_size)
        return obj

    def _check_layout(self, vocab_size: int) -> None:
        vocab = self._tok.get_vocab()
        if len(vocab) != vocab_size:
            raise ValueError(f"expected vocab {vocab_size}, got {len(vocab)}")
        for s, i in zip(SPECIAL_TOKENS, (PAD_ID, BOS_ID, EOS_ID)):
            if vocab.get(s) != i:
                raise ValueError(f"special token {s} has id {vocab.get(s)}, expected {i}")
        # Byte token b must sit at BYTE_OFFSET + b.
        b = bytes([65])  # 'A'
        byte_ids = [vocab.get(chr(x)) for x in range(256)]
        if any(i is None for i in byte_ids):
            # ByteLevel tokenizer stores bytes as unicode chars via byte_to_unicode.
            from tokenizers.pre_tokenizers import ByteLevel as _BL

            alphabet = {ch: k for k, ch in enumerate(_BL.alphabet())}
            ids = sorted(vocab.get(ch) for ch in alphabet)
            if ids != list(range(BYTE_OFFSET, BYTE_OFFSET + 256)):
                raise ValueError("byte token IDs are not 3..258")
        del b

    def encode(
        self, text: str, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        ids = self._tok.encode(text).ids
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(
            [int(i) for i in ids], skip_special_tokens=skip_special_tokens
        )

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def save(self, out_dir: str | Path) -> dict[str, str]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(out / TOKENIZER_FILE))
        vocab = self._tok.get_vocab()
        ordered = {t: i for t, i in sorted(vocab.items(), key=lambda kv: kv[1])}
        (out / VOCAB_FILE).write_text(
            json.dumps(ordered, ensure_ascii=False, indent=0), encoding="utf-8"
        )
        return {"tokenizer_sha256": self.sha256(out)}

    @staticmethod
    def sha256(tok_dir: str | Path) -> str:
        data = (Path(tok_dir) / TOKENIZER_FILE).read_bytes()
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def load(cls, tok_dir: str | Path) -> "NeuralisTokenizer":
        tok_dir = Path(tok_dir)
        if not (tok_dir / TOKENIZER_FILE).is_file():
            raise FileNotFoundError(f"no {TOKENIZER_FILE} in {tok_dir}")
        return cls(Tokenizer.from_file(str(tok_dir / TOKENIZER_FILE)))
