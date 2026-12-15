# Execution State

Updated: 2026-12-15 (UTC)

## Status: complete (v0.1.0)

## Completed

- Skills installed and verified: `~/.agents/skills/ponytail/SKILL.md`,
  `~/.agents/skills/task-decomposition/SKILL.md`.
- Recovery: no prior Neuralis code, data, or GitHub repo found
  (`context/RECOVERY_REPORT.md`).
- GitHub repo: https://github.com/Web-Designer-Rohan/Neuralis (public, `main`).
- Dataset: TinyStories V2 (GPT-4), CDLA-Sharing-1.0, raw hashes verified.
  Processed: 117,509 train / 27,630 val / 2,486 test docs; 23,976,756 /
  5,602,160 / 518,950 tokens. Exact/cross-split duplicates: 0. Near-dup
  sample audit: 0 pairs at Jaccard >= 0.8.
- Tokenizer: byte-level BPE 4096, sha
  `5e5d1befd442b6aa7894869f5e7c6fc178aa8e0f11e3bbc3f5038fdee9a4d27c`.
- Model: 4 layers, 256 hidden, 4 heads, SwiGLU 768, RoPE, RMSNorm, tied
  embeddings, ctx 256, 4,458,752 params.
- Unit tests: 21 passed.
- Resume equivalence: bit-exact (12 steps vs 6 + resume), `context/resume-test.json`.
- Baseline run: 300 steps, 292.1 s, test ppl 35.36 (bigram 35.40).
- Final run: 4,000 steps, 16.38M tokens, 4,028.5 s, val loss 1.8661
  (ppl 6.46, 1M-token prefix), test loss 1.8732 (ppl 6.51, full test).
- Benchmark: ~4,320 tok/s steady-state training; 121.8 tok/s generation;
  peak RSS ~1,952 MB (training), 1,994 MB (eval); checkpoint 53.6 MB.
- Checkpoint resumed from released file in a fresh process to step 4002: OK.
- Docs: README, provenance, architecture, experiments, benchmarks, review.

## Published artifacts

- Source and docs: GitHub `main`.
- Release `v0.1.0` (https://github.com/Web-Designer-Rohan/Neuralis/releases/tag/v0.1.0)
  with checkpoint, tokenizer, eval JSONs, resume test, and SHA256SUMS.
- Remote restore test: `scripts/restore_from_remote.sh` passed (fresh clone);
  pytest in fresh clone: 21 passed. Release assets downloaded and verified
  (all checksums OK; checkpoint loaded and generated text). Details in
  `context/release-artifacts.md`.

## Remaining limitations

- Small model trained on 16.4M tokens; repetition/high-temperature
  degeneracy; single synthetic domain.
- No architecture ablations; no independent reviewer (self-review only).
- Single remote backup (GitHub); large raw data and intermediate checkpoints
  are rebuilt from documented commands, not stored remotely.
- Val loss uses 1M-token prefix; train loss uses 500k-token prefix.
