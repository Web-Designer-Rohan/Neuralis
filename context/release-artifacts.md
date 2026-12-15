# Release Artifacts (v0.1.0)

Release URL: https://github.com/Web-Designer-Rohan/Neuralis/releases/tag/v0.1.0

## Assets and SHA256 (verified after download on 2026-12-15)

| Asset | Size | SHA256 |
|---|---|---|
| `neuralis-v0.1.0-ckpt-0004000.pt` | 53.6 MB | `97141199a9745999ba271e8b118ddecb3e8d0ee2095e1e471a084fdd9a8200ce` |
| `tokenizer.json` | 260 KB | `5e5d1befd442b6aa7894869f5e7c6fc178aa8e0f11e3bbc3f5038fdee9a4d27c` |
| `vocab.json` | 62 KB | `f32c1bb9bea52864df397eb5cc2c5bc3e34a1a1275c7925637e0420168bf8d93` |
| `tokenizer_meta.json` | 138 B | `7fab7238be716acd1d4d6ea40b224acb44d18cba1e9d00f4b65a23f9e7312ad8` |
| `final-eval.json` | 23 KB | `486413ead723367c4b4254700ebfa48ddec87f2a85a022de0699ad0258b06892` |
| `baseline-eval.json` | 23 KB | `69dcb2fa24f63cfd55c82647485633cb9d5b9968ba63c7fd2f7d6e2d00fd4123` |
| `resume-test.json` | 746 B | `e2572bc92c0427e9a42eed0ae569136de4cbe74381de580f890ca0be886ab588` |
| `SHA256SUMS` | 592 B | lists the hashes above |

The checkpoint `.sha256` sidecar is also attached and matches the checkpoint.

## Retrieval and recovery checks performed

1. `gh release download v0.1.0` into a fresh temporary directory.
2. `sha256sum -c SHA256SUMS` -> all files `OK`.
3. Downloaded checkpoint loaded in a fresh Python process:
   - SHA256 matched `SHA256SUMS` (`97141199...a8200ce`).
   - Step 4000, 4,458,752 parameters in state dict.
   - Downloaded `tokenizer.json` hash matched the checkpoint's
     `tokenizer_sha256`.
   - Greedy generation from the downloaded checkpoint and tokenizer produced
     coherent text ("Once upon a time, there was a little girl named Lily.
     She loved to play with her toys and eat her favorite ...").
4. Fresh `git clone --depth 1` of the public repository:
   - Required files present (`scripts/restore_from_remote.sh`).
   - `pytest` from the fresh clone: 21 passed.

## Not stored remotely

- Raw dataset files (2.1 GB + 22 MB): re-download with
  `scripts/download_data.sh`; hashes are in `context/data-provenance.md`.
- Intermediate checkpoints (every 500 steps), processed `.bin`/`.jsonl`
  splits, and logs: rebuilt by the documented commands. Only the final
  checkpoint is attached to the release.
- No independent second backup host exists. GitHub is the only remote.
