# Architecture

## Summary

Neuralis is a decoder-only Transformer language model trained from random
initialization on CPU. No pretrained weights are used.

| Component | Choice |
|---|---|
| Layers | 4 |
| Hidden dimension | 256 |
| Attention heads | 4 (head dim 64) |
| Feed-forward | SwiGLU, width 768 |
| Normalization | RMSNorm (pre-norm), eps 1e-6 |
| Position encoding | RoPE (theta 10000) on queries and keys |
| Attention | Causal self-attention via `F.scaled_dot_product_attention(is_causal=True)` |
| Embeddings | Tied input/output embeddings |
| Context length | 256 tokens |
| Vocabulary | 4,096 (byte-level BPE) |
| Dropout | 0.0 |
| Output bias / linear biases | None |
| Parameters | **4,458,752** (3,410,176 non-embedding + 1,048,576 embedding) |
| Checkpoint size | ~54 MB (fp32 params + AdamW state) |

### Parameter count breakdown

- Attention per layer: `4 * 256 * 256 = 262,144`
- SwiGLU per layer: `3 * 256 * 768 = 589,824`
- RMSNorm per layer: `2 * 256 = 512`
- Per layer total: `852,480`; x4 layers = `3,409,920`
- Token embedding (tied): `4096 * 256 = 1,048,576`
- Final RMSNorm: `256`
- Total: `4,458,752`

## Why this architecture

- Fits the 2-5M parameter target and trains on 4 vCPUs without GPU code.
- RMSNorm, RoPE, SwiGLU are simple, standard, and need no external library.
- Tied embeddings cut ~1M parameters that a 24M-token corpus cannot train well.
- CPU BF16/quantization/compile were not used: `torch.compile` is unsupported
  on Python 3.14 in torch 2.9.1, and numeric optimizations were not needed.
- Thread count was benchmarked: 2 threads (4.3k tok/s) beat 4 threads
  (3.6k tok/s) on this VM, so training uses 2 threads.

## Tokenizer

- Byte-level BPE via the `tokenizers` library (Rust implementation,
  deterministic trainer).
- Pre-tokenizer: ByteLevel with GPT-2 regex; decoder: ByteLevel.
- Token IDs: `0=<pad>`, `1=<bos>`, `2=<eos>`, bytes `3..258`, merges `259..4095`.
- Trained only on 20,000 documents from the train split (seed 1337).
- Any byte sequence is encodable; no UNK token is needed.
- Artifacts: `data/processed/tokenizer/tokenizer.json` (SHA256 recorded in
  manifest and checkpoints), `vocab.json`, `tokenizer_meta.json`.

## Attention / masking

- `is_causal=True` for sequences of length > 1; a dedicated unit test checks
  that changing future tokens does not change earlier logits.
- Targets equal to PAD (0) are ignored in the loss (`ignore_index=0`).

## Generation

- No KV cache: each new token recomputes the context window (at most 256
  tokens). Simple and adequate for a 4.5M CPU model.
- Supports greedy, temperature sampling, and top-k filtering.
