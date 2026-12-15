# Benchmark Results

Measured on the training VM: 4 vCPU (AMD EPYC 7763), 15 GiB RAM, no GPU,
Ubuntu 26.04, Python 3.14.4, torch 2.9.1 (CPU execution), numpy 2.5.5.
Torch threads = 2 (fastest measured; see table).

## Model and workload

- Model: 4 layers, d_model 256, 4 heads, SwiGLU 768, context 256,
  vocab 4096, 4,458,752 parameters (fp32).
- Training step: batch 16 x 256 tokens = 4,096 tokens, forward + backward +
  AdamW step.
- Inference: greedy generation of 128 tokens from a 4-token prompt, no KV
  cache; single forward pass on batch 1 x 128 tokens.

## Throughput vs thread count

Batch 16 x 256, forward+backward+AdamW, random batch (model benchmark):

| Threads | Step median | Tokens/s |
|---|---|---|
| 1 | 1.770 s | 2,314 |
| 2 | 0.943-0.951 s | 4,306-4,341 |
| 3 | 1.016 s | 4,031 |
| 4 | 1.134-1.155 s | 3,547-3,611 |

Batch size at 4 threads (same model): 8 -> 3,506 tok/s, 16 -> 3,427 tok/s,
32 -> 3,349 tok/s, 64 -> 3,350 tok/s. 2 threads with batch 16 was kept.

## Final model benchmarks (evaluation process, `runs/final/eval.json`)

| Measurement | Value |
|---|---|
| Train step median (batch 16 x 256) | 0.9726 s |
| Train throughput (benchmark median) | 4,211 tokens/s |
| Train throughput (actual run, steady state logs) | ~4,320 tokens/s |
| Train throughput (actual run, average incl. startup + eval) | 16,384,000 / 4,028.5 = 4,067 tokens/s |
| Training time (4,000 steps) | 4,028.5 s = 67.1 min |
| Generation, 128 tokens greedy | 1.051 s median = 121.8 tok/s |
| Single forward pass, batch 1 x 128 tokens | 11.96 ms median |
| Peak RSS, evaluation process | 1,994 MB |
| Peak RSS, short training process (5 steps, `/usr/bin/time -v`) | 1,952 MB |
| Checkpoint file size | 53.6 MB (params + AdamW state, fp32) |

Peak RSS values are measured, not estimates. Full training memory was not
sampled beyond the 5-step training process (same batch/shape path).

## Baseline model (300 steps)

- 300 steps, 1,228,800 tokens, 292.1 s -> 4,208 tokens/s average
  (log 4,238-4,309 tok/s).
- Same evaluation benchmark code; see `runs/baseline/eval.json`.

## Notes

- `torch.compile` is not supported on Python 3.14 in torch 2.9.1
  (`RuntimeError: torch.compile is not supported on Python 3.14+`), so it was
  not used.
- CPU BF16 / quantization were not used (no benchmarked benefit verified).
- Evaluation slowness: the first baseline evaluation attempt took >15 min
  because full-validation scoring (5.6M tokens) and batch size 64 forward
  passes were slow on CPU. Evaluation now uses batch 16 and scores a
  1,000,000-token validation prefix plus the complete test split (~4.5 min).
