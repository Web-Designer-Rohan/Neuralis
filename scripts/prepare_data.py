"""Build processed splits and train the tokenizer on the training split only."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from neuralis.data import build_dataset, tokenize_splits
from neuralis.tokenizer import NeuralisTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-train", default="data/raw/TinyStoriesV2-GPT4-train.txt")
    ap.add_argument("--raw-valid", default="data/raw/TinyStoriesV2-GPT4-valid.txt")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--max-train-docs", type=int, default=120_000)
    ap.add_argument("--test-percent", type=int, default=2)
    ap.add_argument("--tok-dir", default="data/processed/tokenizer")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--tok-sample-docs", type=int, default=20_000)
    ap.add_argument("--max-train-chars", type=int, default=None)
    ap.add_argument("--skip-splits", action="store_true")
    ap.add_argument("--skip-tokenizer", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    t0 = time.perf_counter()
    if not args.skip_splits:
        manifest = build_dataset(
            args.raw_train,
            args.raw_valid,
            out_dir,
            max_train_docs=args.max_train_docs,
            test_percent=args.test_percent,
        )
        print("splits:", json.dumps(manifest["stats"], indent=2))
        print("near-dup:", json.dumps(manifest["near_duplicate_audit"], indent=2))

    if not args.skip_tokenizer:
        docs = []
        with open(out_dir / "train.jsonl", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= args.tok_sample_docs:
                    break
                docs.append(json.loads(line)["text"])
        tok = NeuralisTokenizer.train(docs, vocab_size=args.vocab_size, seed=1337)
        info = tok.save(args.tok_dir)
        info.update({"vocab_size": tok.vocab_size, "sample_docs": len(docs)})
        (Path(args.tok_dir) / "tokenizer_meta.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print("tokenizer:", info)

    tok = NeuralisTokenizer.load(args.tok_dir)
    manifest = tokenize_splits(out_dir, args.tok_dir, tok, max_train_chars=args.max_train_chars)
    print("tokens:", json.dumps(manifest["tokens"], indent=2))
    print(f"done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
