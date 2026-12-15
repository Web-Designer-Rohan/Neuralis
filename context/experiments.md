# Experiments

All numbers below come from actual runs. Configs and seeds are in `configs/`,
logs in `runs/<tag>/` on the training VM (not committed; reproducible from the
commands in README).

## Shared setup

- Dataset: TinyStories V2 (GPT-4), CDLA-Sharing-1.0.
- Raw hashes: train `6418d412...90443`, valid `6874bae9...80585d`.
- Processed splits: train 117,509 docs / 23,976,756 tokens (sha `6b73d25f...`);
  val 27,630 docs / 5,602,160 tokens (sha `445ae128...`); test 2,486 docs /
  518,950 tokens (sha `1e506cea...`).
- Tokenizer: byte-level BPE, vocab 4096, sha
  `5e5d1befd442b6aa7894869f5e7c6fc178aa8e0f11e3bbc3f5038fdee9a4d27c`.
- Model: 4 layers, d_model 256, 4 heads, SwiGLU 768, RoPE, RMSNorm, tied
  embeddings, context 256, 4,458,752 parameters.
- Hardware: 4 vCPU, 15 GiB RAM, no GPU. Torch 2.9.1 CPU, Python 3.14.4,
  torch threads 2.

## Data preparation (2026-12-15)

Command:
`.venv/bin/python scripts/prepare_data.py --vocab-size 4096 --max-train-docs 120000 --test-percent 2 --tok-sample-docs 20000`

- Candidate pool: first 120,000 raw train docs. Empty docs removed: 5.
  Exact duplicates removed: 0.
- Deterministic hash split: test = 2,486 docs, train = 117,509 docs.
- Official valid: 27,631 raw docs; empty removed: 1; exact duplicates: 0;
  cross-split duplicates removed: 0; kept: 27,630 docs.
- Near-duplicate audit (MinHash 64 perms, word 5-shingles, 1,000 sampled docs
  per split, threshold Jaccard 0.8): train-test 0 pairs (max est. 0.156),
  train-val 0 pairs (max 0.156), val-test 0 pairs (max 0.141).
- Tokenizer trained on 20,000 train docs only (seed 1337).
- Tokenization: 23,976,756 / 5,602,160 / 518,950 tokens in 53.6 s total.

## Thread benchmark (model fwd+bwd+AdamW, batch 16 x 256)

| Threads | Step median | Tokens/s |
|---|---|---|
| 1 | 1.770 s | 2,314 |
| 2 | 0.943-0.951 s | 4,306-4,341 |
| 3 | 1.016 s | 4,031 |
| 4 | 1.134-1.155 s | 3,547-3,611 |

Decision: use 2 threads. `torch.compile` is not supported on Python 3.14 in
torch 2.9.1, so it was not used. Batch sizes 8/16/32/64 gave 3,506/3,427/
3,349/3,350 tok/s at 4 threads; batch 16 was kept.

## EXP-001 — Smoke test (10 steps)

- Config: baseline.yaml with `--max-steps 10`, tag `smoke` (deleted after).
- Result: loss 7.3218, val 7.2174, 3,169 tok/s, 12.9 s.
- Conclusion: pipeline runs end to end; loss finite and decreasing.

## EXP-002 — Baseline (300 steps, 1.23M tokens)

- Config: `configs/baseline.yaml`, git `d70a70d`, seed 1337, tag `baseline`.
- Training: 300 steps, 1,228,800 tokens, 292.1 s, 4 active threads -> 2.
- Loss: train log step 300 = 3.6958; train 500k prefix eval = 3.5540
  (ppl 34.95); train-window val (64 windows) = 3.5568.
- Val 1M prefix: loss 3.5493, ppl 34.79.
- Test (all 518,912 target tokens): loss 3.5655, ppl **35.36**.
- Baselines on test: unigram ppl 362.19, bigram ppl 35.40, uniform 4,096,
  untrained random-init model ppl 4,525.02.
- Checkpoint: `checkpoints/baseline/ckpt_0000300.pt` (53.6 MB).
- Conclusion: at 300 steps the model only just beats the bigram baseline
  (35.36 vs 35.40). More training is needed. Test set was not used for tuning.

## EXP-003 — Final model (4,000 steps, 16.38M tokens)

- Config: `configs/final.yaml`, seed 1337, tag `final`.
- Training started from commit `d70a70d` (code changes committed later during
  the run only touched evaluation/resume logging and a tokenizer ID layout
  check; tokenizer file hash and data are unchanged).
- Run: 4,000 steps, 16,384,000 tokens, 4,028.5 s (~67.1 min) loop time
  (4,030.2 s reported in summary). Steady-state ~4,320 tok/s; first 300 steps
  were slower (~2,400 tok/s) because a baseline evaluation ran at the same
  time.
- LR: 200-step warmup to 0.003, cosine decay to 0.0003.
- Validation loss curve (64-window val monitor): step 500 = 2.817,
  1000 = 2.472, 1500 = 2.283, 2000 = 2.155, 2500 = 2.067, 3000 = 1.975,
  3500 = 1.914, 4000 = 1.883.
- Final metrics (evaluation run after training):
  - Train loss, first 500,000 tokens: 1.8461, ppl 6.33.
  - Val loss, first 1,000,000 tokens: 1.8661, ppl 6.46.
  - **Test loss (all 518,912 target tokens): 1.8732, ppl 6.51.**
  - Improvement over bigram baseline: 35.40 / 6.51 = 5.4x lower perplexity.
  - Improvement over baseline model (300 steps): test ppl 35.36 -> 6.51.
- Generation (24 samples: 6 prompts x 4 settings, seeds 1234+):
  greedy outputs are mostly grammatical 3-6 sentence stories with occasional
  loops; temperature 0.7 top-k 40 is mostly coherent; temperature 1.0 top-k 50
  has name drift; temperature 1.2 no top-k degenerates into invented words.
  All samples including failures are in `runs/final/eval.json` (release asset
  `final-eval.json`).
- Memorization check: 24 samples checked against first 5,000 train docs in
  60-char chunks: 1 sample matched, 2 of 629 chunks matched. This is an
  approximate check, not a proof of absence of memorization.
- Checkpoint: `checkpoints/final/ckpt_0004000.pt`, SHA256 recorded in
  `.sha256` sidecar and release.

## EXP-004 — Checkpoint and resume verification

- Command: `.venv/bin/python scripts/verify_resume.py --report runs/resume_test.json`
- Result file: `context/resume-test.json`.
- A: 12 uninterrupted steps. B: 6 steps, save, fresh process load and resume
  to step 12.
- Model parameters: exact equal (max abs diff 0.0, 30 tensors).
- Optimizer state: exact equal. Step, LR, data RNG state, torch/numpy/python
  RNG state: equal. Checkpoint SHA256 sidecars verified for all checkpoints.
- Additional test: resuming the released final checkpoint
  `checkpoints/final/ckpt_0004000.pt` in a fresh process and training to step
  4002 worked (val loss 1.8830, checkpoint saved and verified).
- No numeric differences were observed on CPU (deterministic execution).

## Not done / limits

- No architecture ablations (GELU vs SwiGLU, RMSNorm vs LayerNorm, RoPE vs
  learned positions) were run: time on 4 vCPU was used for the training run.
  Choices follow the spec's suggested baseline and are documented as
  un-ablated.
- No further tuning on the test set (by design). The test split was scored
  once for the baseline and once for the final model.
