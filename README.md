# Neuralis

Neuralis is a compact decoder-only Transformer language model trained **from
random initialization** on CPU. It has **4,458,752 parameters**, uses a
byte-level BPE tokenizer (vocabulary 4,096), and was trained on
**TinyStories V2 (GPT-4)** (license: CDLA-Sharing-1.0).

- Repository: https://github.com/Web-Designer-Rohan/Neuralis
- Release: https://github.com/Web-Designer-Rohan/Neuralis/releases/tag/v0.1.0
  (checkpoint, tokenizer, evaluation JSONs, SHA256SUMS)
- Model version: v0.1.0
- Training hardware: 4 vCPU (AMD EPYC), 15 GiB RAM, **no GPU**
- Total training time: **67 minutes** (4,000 steps, 16.38M tokens)

## Results (final checkpoint, step 4000)

| Metric | Value |
|---|---|
| Parameters | 4,458,752 (3,410,176 non-embedding) |
| Test loss / perplexity (all 518,950 tokens) | **1.8732 / 6.51** |
| Val loss / perplexity (first 1,000,000 val tokens) | 1.8661 / 6.46 |
| Train loss (first 500,000 train tokens, eval mode) | 1.8461 / 6.33 |
| Bigram baseline, test perplexity (add-0.1) | 35.40 (loss 3.568) |
| Unigram baseline, test perplexity (add-1) | 362.19 (loss 5.892) |
| Untrained random-init model, test perplexity | 4,525.02 (loss 8.417) |
| Uniform random, expected perplexity | 4,096 (loss 8.318) |
| Training throughput (steady state) | ~4,300 tokens/s (avg 4,067 incl. eval) |
| Training step time (batch 16 x 256) | 0.973 s median |
| Generation speed | 121.8 tokens/s (128 tokens in 1.05 s, greedy) |
| Forward pass, batch 1, 128 tokens | 12.0 ms |
| Peak memory, training | ~1,952 MB RSS |
| Checkpoint size | 53.6 MB |

**Greedy sample** (`Once upon a time`, seed 1234):

> Once upon a time, there was a little girl named Lily. She loved to play with
> her toys and eat her favorite food. One day, she found a big, red ball in her
> room. She was very happy and wanted to play with it. Lily took the ball
> outside and started to play with it. She threw the ball and it went far
> away. But then, something unexpected happened. The ball started to move! It
> was not a ball, but a big, friendly dog! The dog was very friendly and
> wanted to play with Lily. Lily and the dog played with the ball all day.
> They had so much fun. But then, something unexpected happened. The ball
> turned into a big, friendly dog! ...

**Failure examples** (included on purpose; see `runs/final/eval.json` in the
release for all 24 samples):

- Greedy `Sarah and her mom went to the` loops: "...You can't swing on the
  swing. It is too high and too high. You can't swing on the swing. You can
  swing on the swing and swing on the swing..."
- Temperature 1.2, top-k off, degrades into invented words: "The little cat
  ... Gella met a kind here ... different music and play loudies ...".

All generation samples, settings, and seeds are stored in the release asset
`final-eval.json`.

## Architecture

| Component | Value |
|---|---|
| Layers | 4 |
| Hidden size | 256 |
| Heads | 4 (head dim 64) |
| Feed-forward | SwiGLU, width 768 |
| Norm | RMSNorm, pre-norm, eps 1e-6 |
| Position | RoPE (theta 10000) |
| Attention | Causal self-attention (`is_causal=True`) |
| Embeddings | Tied input/output |
| Context length | 256 |
| Dropout | 0.0 |
| Vocabulary | 4,096 |

Parameter count: `4 * (4*256*256 + 3*256*768 + 2*256) + 4096*256 + 256 =
4,458,752`. More detail in `context/architecture.md`.

## Dataset and license

- Dataset: [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
  (`TinyStoriesV2-GPT4-train.txt`, `TinyStoriesV2-GPT4-valid.txt`).
- Publisher: Ronen Eldan and Yuanzhi Li (paper: https://arxiv.org/abs/2305.07759).
- License: **CDLA-Sharing-1.0** (https://cdla.dev/sharing-1-0/), verified from
  the dataset card and Hugging Face API.
- Raw file SHA256:
  - train: `6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443`
  - valid: `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d`
- Splits: 117,509 train / 27,630 val / 2,486 test documents
  (23,976,756 / 5,602,160 / 518,950 tokens).
- Leakage: 0 exact duplicates, 0 cross-split duplicates, 0 near-duplicate
  pairs at estimated Jaccard >= 0.8 (MinHash sample of 1,000 docs per split).
- Tokenizer trained only on 20,000 train-split documents.
- Full evidence and processing rules: `context/data-provenance.md`.

The dataset itself is not committed to this repository.

## Quick start (reproduce)

Tested on Ubuntu 26.04, Python 3.14.4, CPU only.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock
.venv/bin/pip install -e .

# 1. Download raw data and verify hashes
bash scripts/download_data.sh

# 2. Build splits, train tokenizer, tokenize (deterministic, ~1 min)
.venv/bin/python scripts/prepare_data.py --vocab-size 4096 \
  --max-train-docs 120000 --test-percent 2 --tok-sample-docs 20000

# 3. Unit tests (21 tests)
.venv/bin/python -m pytest -q

# 4. Train the final model (4000 steps, ~67 min on 4 vCPU with 2 threads)
.venv/bin/python -m neuralis.train --config configs/final.yaml --tag final

# 5. Resume from a checkpoint (tested; bit-exact continuation)
.venv/bin/python -m neuralis.train --config configs/final.yaml --tag final \
  --resume checkpoints/final/last.pt --max-steps 4002

# 6. Resume equivalence test: 12 steps uninterrupted vs 6 + resume (2 fresh processes)
.venv/bin/python scripts/verify_resume.py --report runs/resume_test.json

# 7. Evaluate on held-out val/test, baselines, generation, benchmarks (~5 min)
.venv/bin/python -m neuralis.evaluate --config configs/final.yaml \
  --checkpoint checkpoints/final/ckpt_0004000.pt --out runs/final/eval.json

# 8. Generate text
.venv/bin/python -m neuralis.generate \
  --checkpoint checkpoints/final/ckpt_0004000.pt \
  --tokenizer data/processed/tokenizer \
  --prompt "Once upon a time" --max-new-tokens 150 \
  --temperature 0.8 --top-k 40 --seed 1337
```

### Expected hashes after step 2

| Artifact | SHA256 |
|---|---|
| `data/processed/tokenizer/tokenizer.json` | `5e5d1befd442b6aa7894869f5e7c6fc178aa8e0f11e3bbc3f5038fdee9a4d27c` |
| `data/processed/train.bin` | `6b73d25f8b5c1d52d6524ae4cd2b48a05f2a99940958fea070dd3f4289fafb20` |
| `data/processed/val.bin` | `445ae128bb204f8850e8bbfafaab84908d9329e7ff2df6aaa2150bb44fc5f096` |
| `data/processed/test.bin` | `1e506cea927bbe17299ceea494a072db762e8e52a922f70d6db4a12428a1632c` |

Checkpoints record the tokenizer hash, data split hashes, model config,
training config, seed, optimizer and scheduler state, global step, Python /
NumPy / PyTorch RNG states, data generator state, extra training config, and
environment versions. Loads reject hash or config mismatches.

## Configurations

| Run | Config | Steps | Tokens | Time | Final train loss | Val loss |
|---|---|---|---|---|---|---|
| Baseline | `configs/baseline.yaml` | 300 | 1.23M | 292 s | 3.696 | 3.549 (1M val prefix) |
| Final | `configs/final.yaml` | 4,000 | 16.38M | 4,028 s | 1.820 | 1.866 (1M val prefix) |

Both runs: seed 1337, AdamW (beta 0.9/0.95, weight decay 0.1), gradient clip
1.0, linear warmup + cosine decay (peak LR 0.003, floor 0.0003, warmup 200
steps for final), batch size 16, context 256, 2 torch threads.

## Repository layout

```text
configs/          baseline.yaml, final.yaml
src/neuralis/     tokenizer.py, model.py, data.py, train.py, checkpoint.py,
                  evaluate.py, generate.py
scripts/          download_data.sh, prepare_data.py, verify_resume.py,
                  restore_from_remote.sh
tests/            unit tests (tokenizer, model, checkpoint/data, pipeline)
context/          master spec, recovery report, provenance, architecture,
                  experiments, benchmark results, execution state, review
requirements.lock exact installed versions
```

## Artifacts and recovery

- Source and docs: GitHub `main` branch (restore test in
  `scripts/restore_from_remote.sh`).
- Model artifact (53.6 MB checkpoint): attached to the GitHub release
  `v0.1.0` with SHA256. The file `context/resume-test.json` records the
  checkpoint/resume equivalence test.
- Large raw data and intermediate checkpoints are **not** stored on GitHub.
  They can be rebuilt from the download and commands above. Asset hashes and
  retrieval checks are in `context/release-artifacts.md`.

## Known limitations

- Trained on only 16.4M tokens (one sixth of an epoch over the 24M-token
  train split). The model writes simple English stories but shows repetition,
  name drift, and invented words at high temperature.
- Domain is limited to TinyStories' synthetic, simple-vocabulary stories.
  It is **not** a general assistant and knows no facts beyond that domain.
- Validation loss is measured on the first 1,000,000 validation tokens (full
  validation is too slow to score repeatedly on CPU); test loss uses the
  whole test split. Training-split loss uses the first 500,000 tokens.
- The near-duplicate audit is a sampled MinHash estimate (1,000 docs/split),
  not an exhaustive pairwise check. The memorization check is approximate
  (60-character chunks against the first 5,000 train docs; 1 of 24 samples
  and 2 of 629 chunks matched).
- Generation has no KV cache; it recomputes the context window each token.
- Only one remote (GitHub) exists, so there is no independent second backup
  host. Checkpoints are reproducible from the seed and data pipeline.
- Independent reviewer: no separate reviewer, human or agent, was available
  in the unattended environment. A documented self-review pass was done
  instead; see `context/review.md`.
- `torch.load` checkpoints can run arbitrary code; only load checkpoints
  from this repository/release that you trust.

## License

Code and documentation: MIT (`LICENSE`). Dataset: CDLA-Sharing-1.0, credited
to Ronen Eldan and Yuanzhi Li. Model weights are trained from random
initialization by this repository and are released under MIT.
