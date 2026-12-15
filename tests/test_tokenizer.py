import json

import pytest

from neuralis.tokenizer import (
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    PAD_ID,
    SPECIAL_TOKENS,
    NeuralisTokenizer,
)


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    texts = [
        "Once upon a time there was a little girl named Lily.",
        "She loved to play in the park with her dog. The dog ran fast!",
        "One day, a boy found a shiny red ball. He was very happy.",
        "The little robot wanted to help the cat and the bird.",
        "Le caf\u00e9 was tr\u00e8s bon. \u4f60\u597d\u4e16\u754c \U0001f600",
        "Numbers 0123456789 and punctuation: !?.,;:'\"()[]{}",
    ] * 30
    t = NeuralisTokenizer.train(texts, vocab_size=320, seed=1337)
    t.save(tmp_path_factory.mktemp("tok"))
    return t, tmp_path_factory.mktemp("tok2")


def test_vocab_and_special_ids(tok):
    t, _ = tok
    vocab = t._tok.get_vocab()
    assert t.vocab_size == 320
    assert vocab["<pad>"] == PAD_ID == 0
    assert vocab["<bos>"] == BOS_ID == 1
    assert vocab["<eos>"] == EOS_ID == 2
    assert all(SPECIAL_TOKENS[i] == name for i, name in enumerate(SPECIAL_TOKENS))
    byte_ids = [i for name, i in vocab.items() if name not in SPECIAL_TOKENS]
    assert min(byte_ids) == BYTE_OFFSET
    assert len([i for i in byte_ids if i < BYTE_OFFSET + 256]) == 256


def test_roundtrip_unicode_and_unknown_bytes(tok):
    t, _ = tok
    for s in [
        "Once upon a time there was a little girl.",
        "Le caf\u00e9 \u4f60\u597d \U0001f600",
        "unseen zebra quantum xylophone",
        "a",
        "  multiple   spaces\n\tand newlines ",
        "",
    ]:
        ids = t.encode(s)
        assert t.decode(ids) == s
        assert all(0 <= i < t.vocab_size for i in ids)


def test_bos_eos_helpers(tok):
    t, _ = tok
    ids = t.encode("hello world", add_bos=True, add_eos=True)
    assert ids[0] == BOS_ID and ids[-1] == EOS_ID
    assert t.decode(ids) == "hello world"


def test_save_load_and_deterministic_training(tok, tmp_path):
    t, _ = tok
    out = tmp_path / "saved"
    hashes = t.save(out)
    assert (out / "tokenizer.json").is_file()
    vocab = json.loads((out / "vocab.json").read_text(encoding="utf-8"))
    assert len(vocab) == t.vocab_size
    loaded = NeuralisTokenizer.load(out)
    assert loaded.encode("Once upon a time") == t.encode("Once upon a time")
    assert loaded.sha256(out) == hashes["tokenizer_sha256"]

    texts = [
        "Once upon a time there was a little girl named Lily. She loved the park.",
        "The dog ran fast and the cat slept on the warm mat by the fire.",
        "A robot wanted to help a boy find his shiny red ball in the tall grass.",
        "One day a bird sang a happy song for the little frog near the pond.",
    ] * 8
    a = NeuralisTokenizer.train(texts, vocab_size=300, seed=1337)
    b = NeuralisTokenizer.train(texts, vocab_size=300, seed=1337)
    assert a.vocab_size == b.vocab_size
    assert a.encode("Once upon a time") == b.encode("Once upon a time")


def test_invalid_vocab_size():
    with pytest.raises(ValueError):
        NeuralisTokenizer.train(["abc"], vocab_size=100)
