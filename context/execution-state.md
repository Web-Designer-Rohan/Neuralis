# Execution State

Updated: 2026-12-15 (UTC)

## Completed

- Skills installed and verified: `~/.agents/skills/ponytail/SKILL.md`,
  `~/.agents/skills/task-decomposition/SKILL.md`.
- Environment inspected: Ubuntu, 4 vCPU, 15 GiB RAM, no GPU, Python 3.14.4.
- Recovery: no prior Neuralis code, data, or GitHub repo found; see
  `context/RECOVERY_REPORT.md`.
- GitHub repo created and pushed: https://github.com/Web-Designer-Rohan/Neuralis
- Dataset: TinyStories V2 (GPT-4), CDLA-Sharing-1.0, verified and downloaded
  with SHA256 hashes (`context/data-provenance.md`).
- Data build: 117,509 train / 27,630 val / 2,486 test docs; 23,976,756 /
  5,602,160 / 518,950 tokens. Exact duplicates 0, cross-split duplicates 0,
  near-duplicate sample audit 0 pairs at Jaccard >= 0.8.
- Tokenizer: byte-level BPE, vocab 4096, SHA256
  `5e5d1befd442b6aa7894869f5e7c6fc178aa8e0f11e3bbc3f5038fdee9a4d27c`.
- Implementation: tokenizer, model (4.46M params), data, checkpointing,
  training, evaluation, generation.
- Unit tests: 18 passed (tokenizer, model, checkpoint/data).
- Smoke test: 10 training steps OK.
- Thread benchmark: 2 threads = 4.3k tok/s vs 4 threads = 3.6k tok/s.

## In progress

- Baseline experiment (300 steps, `configs/baseline.yaml`, tag `baseline`).

## Next actions

1. Finish baseline run and record metrics.
2. Run `scripts/verify_resume.py` (checkpoint/resume equivalence).
3. Train final model (`configs/final.yaml`, 4000 steps, tag `final`).
4. Evaluate held-out metrics + baselines + generation + benchmarks.
5. Independent review, fix issues, docs, release.

## Known limitations / notes

- No pretrained weights or external LLM services are used.
- Only a single GitHub remote exists (no independent second backup host).
- Large artifacts (raw data, checkpoints) are not in Git; small model
  checkpoint is attached to a GitHub release.
