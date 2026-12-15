"""Dataset preparation, leakage audit, tokenization, and batch sampling.

Dataset: TinyStories V2 (GPT-4) by Eldan & Li, https://huggingface.co/datasets/roneneldan/TinyStories
License: CDLA-Sharing-1.0 (https://cdla.dev/sharing-1-0/). See context/data-provenance.md.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

DOC_SEP = "<|endoftext|>"
SPLITS = ("train", "val", "test")


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def iter_raw_docs(path: str | Path, limit: int | None = None):
    """Stream documents separated by DOC_SEP without loading the file into RAM."""
    buf = ""
    n = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(DOC_SEP)
            buf = parts.pop()
            for p in parts:
                yield p
                n += 1
                if limit is not None and n >= limit:
                    return
        if buf and (limit is None or n < limit):
            yield buf


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _minhash_words(text: str, shingle: int = 5, perms: int = 64) -> np.ndarray:
    words = re.findall(r"\w+", text.lower())
    hs = set()
    for i in range(max(1, len(words) - shingle + 1)):
        sh = " ".join(words[i : i + shingle]) if len(words) >= shingle else " ".join(words)
        hs.add(int.from_bytes(hashlib.blake2b(sh.encode(), digest_size=8).digest(), "little"))
    if not hs:
        hs = {0}
    arr = np.fromiter(hs, dtype=np.uint64, count=len(hs))
    mask = np.uint64(0xFFFFFFFFFFFFFFFF)
    out = np.empty(perms, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(perms):
            a = np.uint64(2 * k + 1)
            b = np.uint64((0x9E3779B97F4A7C15 * (k + 1)) & 0xFFFFFFFFFFFFFFFF)
            out[k] = ((a * arr + b) & mask).min()
    return out


def near_duplicate_audit(
    splits: dict[str, list[str]], sample: int = 1000, threshold: float = 0.8
) -> dict:
    """Estimate cross-split near-duplicate rate using MinHash on word 5-shingles."""
    sigs: dict[str, np.ndarray] = {}
    for name, docs in splits.items():
        step = max(1, len(docs) // sample)
        sample_docs = docs[::step][:sample]
        sigs[name] = (
            np.stack([_minhash_words(d) for d in sample_docs])
            if sample_docs
            else np.zeros((0, 64), dtype=np.uint64)
        )
    report = {"sample_per_split": sample, "threshold": threshold, "pairs": {}}
    for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
        A, B = sigs[a], sigs[b]
        pairs = 0
        max_j = 0.0
        if len(A) and len(B):
            for i in range(len(A)):
                est = (A[i] == B).mean(axis=1)
                j = float(est.max())
                max_j = max(max_j, j)
                pairs += int((est >= threshold).sum())
        report["pairs"][f"{a}-{b}"] = {
            "near_duplicate_pairs": pairs,
            "max_estimated_jaccard": round(max_j, 3),
        }
    return report


def build_dataset(
    raw_train: str | Path,
    raw_valid: str | Path,
    out_dir: str | Path,
    max_train_docs: int = 120_000,
    test_percent: int = 2,
    near_dup_sample: int = 1000,
) -> dict:
    """Deterministic cleaning, dedupe, split isolation, and manifest creation."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_train, raw_valid = Path(raw_train), Path(raw_valid)

    seen: set[str] = set()
    train_docs: list[str] = []
    test_docs: list[str] = []
    stats = {
        "raw_docs_read": 0,
        "empty_docs_removed": 0,
        "exact_duplicates_removed": 0,
        "train_docs": 0,
        "test_docs": 0,
        "valid_raw_docs": 0,
        "valid_empty_removed": 0,
        "valid_exact_duplicates_removed": 0,
        "valid_cross_split_duplicates_removed": 0,
        "valid_docs": 0,
    }

    for raw in iter_raw_docs(raw_train, limit=max_train_docs):
        stats["raw_docs_read"] += 1
        doc = normalize(raw)
        if not doc:
            stats["empty_docs_removed"] += 1
            continue
        h = _sha(doc)
        if h in seen:
            stats["exact_duplicates_removed"] += 1
            continue
        seen.add(h)
        bucket = int.from_bytes(bytes.fromhex(h[:16]), "big") % 100
        (test_docs if bucket < test_percent else train_docs).append(doc)

    val_seen: set[str] = set()
    val_docs: list[str] = []
    for raw in iter_raw_docs(raw_valid):
        stats["valid_raw_docs"] += 1
        doc = normalize(raw)
        if not doc:
            stats["valid_empty_removed"] += 1
            continue
        h = _sha(doc)
        if h in seen:
            stats["valid_cross_split_duplicates_removed"] += 1
            continue
        if h in val_seen:
            stats["valid_exact_duplicates_removed"] += 1
            continue
        val_seen.add(h)
        val_docs.append(doc)

    stats["train_docs"] = len(train_docs)
    stats["test_docs"] = len(test_docs)
    stats["valid_docs"] = len(val_docs)

    splits = {"train": train_docs, "val": val_docs, "test": test_docs}
    file_hashes = {}
    for name, docs in splits.items():
        path = out / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
        file_hashes[name] = _sha_file(path)

    near = near_duplicate_audit(splits, sample=near_dup_sample) if near_dup_sample else None

    manifest = {
        "dataset": "roneneldan/TinyStories (TinyStoriesV2-GPT4)",
        "source_url": "https://huggingface.co/datasets/roneneldan/TinyStories",
        "license": "CDLA-Sharing-1.0",
        "license_url": "https://cdla.dev/sharing-1-0/",
        "raw_files": {
            "train": {"name": raw_train.name, "sha256": _sha_file(raw_train)},
            "valid": {"name": raw_valid.name, "sha256": _sha_file(raw_valid)},
        },
        "params": {
            "max_train_docs": max_train_docs,
            "test_percent": test_percent,
            "normalize": "CRLF->LF, strip lines, drop empty lines, strip doc",
            "split_rule": "test = sha256(doc) mod 100 < test_percent; train = rest; val = official valid minus dupes",
        },
        "stats": stats,
        "files": {name: {"path": f"{name}.jsonl", "sha256": h} for name, h in file_hashes.items()},
        "near_duplicate_audit": near,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _sha_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenize_splits(
    processed_dir: str | Path,
    tok_dir: str | Path,
    tok,
    max_train_chars: int | None = None,
) -> dict:
    """Tokenize processed JSONL splits to uint16 .bin files.

    Each document becomes [BOS] + tokens + [EOS].
    """
    processed_dir = Path(processed_dir)
    manifest_path = processed_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tok_sha = tok.sha256(tok_dir)
    token_stats = {}
    for name in SPLITS:
        texts = []
        with open(processed_dir / f"{name}.jsonl", encoding="utf-8") as f:
            for line in f:
                texts.append(json.loads(line)["text"])
        if name == "train" and max_train_chars is not None:
            kept, total = [], 0
            for t in texts:
                if total + len(t) > max_train_chars:
                    break
                kept.append(t)
                total += len(t)
            texts = kept
        ids: list[int] = []
        from .tokenizer import BOS_ID, EOS_ID

        for t in texts:
            ids.append(BOS_ID)
            ids.extend(tok.encode(t))
            ids.append(EOS_ID)
        arr = np.asarray(ids, dtype=np.uint16)
        bin_path = processed_dir / f"{name}.bin"
        arr.tofile(bin_path)
        token_stats[name] = {
            "docs": len(texts),
            "tokens": int(arr.size),
            "path": f"{name}.bin",
            "sha256": _sha_file(bin_path),
        }
    manifest["tokens"] = {"tokenizer_sha256": tok_sha, "splits": token_stats}
    manifest["tokenize_params"] = {"max_train_chars": max_train_chars, "format": "uint16, BOS+tokens+EOS per doc"}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_split_tokens(processed_dir: str | Path, split: str) -> np.memmap:
    return np.memmap(Path(processed_dir) / f"{split}.bin", dtype=np.uint16, mode="r")


def get_batch(
    arr: np.ndarray,
    batch_size: int,
    context_length: int,
    rng: np.random.Generator,
):
    """Sample random contiguous (input, target) windows; target is input shifted by 1."""
    n = len(arr) - context_length - 1
    if n <= 0:
        raise ValueError("token array shorter than context_length + 2")
    ix = rng.integers(0, n, size=batch_size)
    x = np.stack([arr[i : i + context_length] for i in ix]).astype(np.int64)
    y = np.stack([arr[i + 1 : i + 1 + context_length] for i in ix]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def fixed_windows(arr: np.ndarray, context_length: int, max_windows: int | None = None):
    """Deterministic non-overlapping windows for held-out evaluation."""
    windows = []
    for start in range(0, len(arr) - context_length - 1, context_length):
        windows.append((arr[start : start + context_length], arr[start + 1 : start + 1 + context_length]))
        if max_windows is not None and len(windows) >= max_windows:
            break
    return windows
