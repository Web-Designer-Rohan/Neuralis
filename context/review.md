# Review Pass

Date: 2026-12-15 (UTC)

The master specification asks for an independent reviewer where available.
No separate reviewer (human or agent) was available in the unattended
environment. This document records a separate self-review pass over code,
data handling, training, and evaluation. It is **not** an independent review.

## Checklist and findings

### Architecture correctness
- Causal masking: unit test changes future tokens and confirms earlier logits
  are unchanged; SDPA uses `is_causal=True`. Passed.
- RoPE broadcasting bug found during development (cos/sin head-dim broadcast)
  and fixed; norm preservation and position-0 identity tested.
- Bug found: `evaluate.benchmark` was wrapped in `torch.no_grad()`, so the
  training-step timing raised "tensor does not require grad". Fixed by
  removing the decorator and wrapping only inference/generation in
  `no_grad`. Re-ran evaluation successfully.
- Loss ignores PAD targets (`ignore_index=0`); tested against manual
  cross-entropy. PAD (0) never occurs in tokenized data.
- Parameter count matches the formula and test (4,458,752; target <= 5M).

### Data and leakage
- Tokenizer trained only on 20,000 train-split documents. Checked.
- Exact duplicates and cross-split duplicates removed; counts recorded
  (0 duplicates in the sampled 120k train pool and 0 valid overlaps).
- Test split is hash-derived and isolated from train; validation is the
  official valid file minus duplicates.
- Tokenizer hash and data hashes are stored in checkpoints and checked on
  resume and evaluation; mismatches raise errors.
- Near-duplicate audit is a sampled MinHash estimate (1,000 docs/split,
  threshold 0.8), so rare near-duplicates could be missed. Documented.
- Memorization check is approximate (60-char chunks vs. first 5,000 train
  docs); result 1/24 samples, 2/629 chunks matched. Documented.

### Training stability and reproducibility
- Loss finite and decreasing throughout; val loss decreased monotonically
  from 3.24 (step 250) to 1.88 (step 4000).
- Deterministic seeds, LR schedule pure function of step, fixed eval windows.
- Resume equivalence tested in separate processes: parameters, optimizer
  state, step, LR, and all RNG states bit-exact (max diff 0.0).
- Issue found: `--tag` was ignored for the run directory when the config
  contained `paths.run_dir`, so a quick manual resume test wrote into
  `runs/final/` and appended metrics. The stray lines were removed and
  `runs/final/run_config.json` / `train_summary.json` restored to the final
  run values captured when training finished. Fix applied: `--tag` now always
  selects `runs/<tag>`. Re-tested with a 2-step run.
- Training used 2 threads (measured faster than 4).

### Evaluation quality
- Test set scored with the full test split (518,912 target tokens). The
  final test evaluation was run once; the baseline once. No test-set tuning.
- Hyperparameters were chosen from the spec baseline and validated only on
  validation loss.
- Baselines (unigram with add-1, bigram with add-0.1, uniform, untrained
  random-init model) use the same tokenizer and test tokens.
- Generation samples include failures in the release asset; settings and
  seeds recorded.
- Val loss reported on a 1,000,000-token validation prefix, not full
  validation; documented in README and experiments.

### Security / repository hygiene
- `.gitignore` excludes `.venv/`, `data/raw/`, `data/processed/`,
  `checkpoints/`, `runs/`, logs, and checkpoints.
- No tokens, credentials, or keys are written to tracked files.
- Checkpoint loading uses SHA256 verification when the sidecar exists;
  README warns that `torch.load` on untrusted files can execute code.
- Only one remote (GitHub); no independent second backup. Documented.

## Remaining risks
- Small model, 16.4M training tokens, single domain: repetition and
  incoherence at high sampling temperature are expected and shown.
- No architecture ablations were run.
- No independent reviewer was available.
