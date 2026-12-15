import hashlib
import json
import secrets

import numpy as np

from neuralis.checkpoint import _sha256, atomic_save, load_checkpoint, verify_sha
from neuralis.data import build_dataset, fixed_windows, get_batch, normalize, tokenize_splits
from neuralis.tokenizer import NeuralisTokenizer


def test_atomic_save_hash_and_verify(tmp_path):
    p = tmp_path / "ckpt.pt"
    obj = {"model": {"w": [1, 2, 3]}, "step": 5}
    sha = atomic_save(obj, p)
    assert p.is_file() and not (tmp_path / "ckpt.pt.tmp").exists()
    assert verify_sha(p)
    assert p.with_name("ckpt.pt.sha256").read_text().strip() == sha
    loaded = load_checkpoint(p)
    assert loaded["step"] == 5
    # corruption detection
    p.write_bytes(p.read_bytes() + b"x")
    try:
        load_checkpoint(p)
    except ValueError:
        pass
    else:
        raise AssertionError("corrupted checkpoint was not rejected")


def test_normalize_is_deterministic():
    assert normalize("  a  \r\n\r\n b \n") == "a\nb"
    assert normalize("   \n\n") == ""


def test_dataset_dedup_and_split_isolation(tmp_path):
    # Build tiny synthetic raw files with DOC_SEP
    docs = [
        "Once upon a time there was a cat.",
        "Once upon a time there was a cat.",  # exact duplicate
        "   ",  # empty
        "The dog ran in the park.",
        "A little bird sang a song.",
        "The robot helped the boy.",
    ]
    train_raw = tmp_path / "train.txt"
    train_raw.write_text(
        "<|endoftext|>\n".join(docs * 5) + "<|endoftext|>\n", encoding="utf-8"
    )
    valid_raw = tmp_path / "valid.txt"
    valid_raw.write_text(
        "<|endoftext|>\n".join(
            ["Once upon a time there was a cat.", "A brand new story about a frog."]
        )
        + "<|endoftext|>\n",
        encoding="utf-8",
    )
    out = tmp_path / "processed"
    manifest = build_dataset(train_raw, valid_raw, out, max_train_docs=50, test_percent=25, near_dup_sample=10)
    stats = manifest["stats"]
    assert stats["exact_duplicates_removed"] > 0
    assert stats["empty_docs_removed"] > 0
    assert stats["valid_cross_split_duplicates_removed"] == 1
    assert stats["train_docs"] + stats["test_docs"] == 4
    assert stats["valid_docs"] == 1
    splits = {}
    for name in ("train", "val", "test"):
        splits[name] = [
            json.loads(l)["text"] for l in (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
    assert not (set(splits["train"]) & set(splits["test"]))
    assert not (set(splits["train"]) & set(splits["val"]))
    assert not (set(splits["test"]) & set(splits["val"]))


def test_tokenize_and_batch_shapes(tmp_path):
    raw_train = tmp_path / "t.txt"
    raw_train.write_text(
        "The cat sat on the mat. The dog ran. A bird sang.\n" * 50
        + "<|endoftext|>\nThe cat sat on the mat.\n<|endoftext|>\n",
        encoding="utf-8",
    )
    raw_valid = tmp_path / "v.txt"
    raw_valid.write_text("A fish swam in the pond.\n<|endoftext|>\n", encoding="utf-8")
    out = tmp_path / "p"
    build_dataset(raw_train, raw_valid, out, max_train_docs=100, test_percent=10, near_dup_sample=0)
    tok = NeuralisTokenizer.train(
        [
            "The cat sat on the mat. The dog ran. A bird sang.",
            "A fish swam in the pond while the frog jumped over the log.",
            "Lily had a red ball and a blue hat. She played in the park.",
            "The little robot helped the boy find his toy in the garden.",
        ]
        * 10,
        vocab_size=280,
    )
    tok_dir = tmp_path / "tok"
    tok.save(tok_dir)
    manifest = tokenize_splits(out, tok_dir, tok)
    for split in ("train", "val", "test"):
        info = manifest["tokens"]["splits"][split]
        arr = np.memmap(out / f"{split}.bin", dtype=np.uint16, mode="r")
        assert len(arr) == info["tokens"]
        assert arr[0] == 1 and arr[-1] == 2  # BOS ... EOS
        assert arr.max() < 280
    arr = np.memmap(out / "train.bin", dtype=np.uint16, mode="r")
    rng = np.random.Generator(np.random.PCG64(0))
    x, y = get_batch(arr, batch_size=4, context_length=8, rng=rng)
    assert x.shape == (4, 8) and y.shape == (4, 8)
    assert (x[:, 1:] == y[:, :-1]).all()
