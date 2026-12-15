"""Held-out evaluation, n-gram baselines, generation samples, and CPU benchmarks."""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .checkpoint import load_checkpoint
from .data import fixed_windows, load_split_tokens
from .model import ModelConfig, NeuralisLM
from .tokenizer import EOS_ID, NeuralisTokenizer

VAL_EVAL_TOKENS = 1_000_000
TRAIN_PREFIX_TOKENS = 500_000

PROMPTS = [
    "Once upon a time",
    "Lily the little cat",
    "One day, a boy named Tom found a",
    "The little robot wanted to",
    "In the forest, there was a",
    "Sarah and her mom went to the",
]

GEN_SETTINGS = [
    {"name": "greedy", "temperature": 0.0, "top_k": None, "do_sample": False},
    {"name": "sample_t0.7_k40", "temperature": 0.7, "top_k": 40, "do_sample": True},
    {"name": "sample_t1.0_k50", "temperature": 1.0, "top_k": 50, "do_sample": True},
    {"name": "sample_t1.2_k0", "temperature": 1.2, "top_k": None, "do_sample": True},
]


@torch.no_grad()
def nll_on_tokens(model: NeuralisLM, arr: np.ndarray, ctx: int, batch_size: int = 16) -> dict:
    """Token-weighted NLL and perplexity over non-overlapping windows."""
    model.eval()
    windows = fixed_windows(arr, ctx)
    total_loss, total_tokens = 0.0, 0
    for i in range(0, len(windows), batch_size):
        chunk = windows[i : i + batch_size]
        x = torch.from_numpy(np.stack([w[0] for w in chunk]).astype(np.int64))
        y = torch.from_numpy(np.stack([w[1] for w in chunk]).astype(np.int64))
        _, loss = model(x, y)
        n = y.numel()
        total_loss += float(loss.detach()) * n
        total_tokens += n
    loss = total_loss / max(1, total_tokens)
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": total_tokens, "windows": len(windows)}


def baseline_unigram(train_arr: np.ndarray, eval_arr: np.ndarray, vocab: int, alpha: float = 1.0) -> dict:
    counts = np.bincount(train_arr.astype(np.int64), minlength=vocab).astype(np.float64)
    n = counts.sum()
    target = eval_arr[1:].astype(np.int64)
    c = counts[target]
    nll = -np.log((c + alpha) / (n + alpha * vocab))
    loss = float(nll.mean())
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": int(target.size), "alpha": alpha}


def baseline_bigram(train_arr: np.ndarray, eval_arr: np.ndarray, vocab: int, alpha: float = 0.1) -> dict:
    u = train_arr[:-1].astype(np.int64)
    v = train_arr[1:].astype(np.int64)
    counts = np.bincount(u * vocab + v, minlength=vocab * vocab).reshape(vocab, vocab).astype(np.float64)
    row = counts.sum(axis=1, keepdims=True)
    eu = eval_arr[:-1].astype(np.int64)
    ev = eval_arr[1:].astype(np.int64)
    p = (counts[eu, ev] + alpha) / (row[eu, 0] + alpha * vocab)
    loss = float(-np.log(p).mean())
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": int(ev.size), "alpha": alpha}


def generate_samples(model: NeuralisLM, tok: NeuralisTokenizer, seed: int = 1234, max_new_tokens: int = 150) -> list[dict]:
    out = []
    for pi, prompt in enumerate(PROMPTS):
        ids = tok.encode(prompt, add_bos=True)
        x = torch.tensor([ids], dtype=torch.long)
        for si, s in enumerate(GEN_SETTINGS):
            gen = torch.Generator().manual_seed(seed + pi * 100 + si)
            t0 = time.perf_counter()
            y = model.generate(
                x,
                max_new_tokens=max_new_tokens,
                temperature=s["temperature"] if s["temperature"] > 0 else 1.0,
                top_k=s["top_k"],
                do_sample=s["do_sample"],
                generator=gen,
                eos_id=EOS_ID,
            )
            dt = time.perf_counter() - t0
            text = tok.decode(y[0].tolist())
            out.append(
                {
                    "prompt": prompt,
                    "setting": s,
                    "seed": seed + pi * 100 + si,
                    "new_tokens": int(y.size(1) - x.size(1)),
                    "seconds": round(dt, 3),
                    "text": text,
                }
            )
    return out


def memorization_check(samples: list[dict], train_jsonl: Path, ref_docs: int = 5000, chunk: int = 60) -> dict:
    """Check whether 60-char chunks of generated continuations appear verbatim in a train reference."""
    ref = []
    with open(train_jsonl, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= ref_docs:
                break
            ref.append(json.loads(line)["text"])
    corpus = "\n".join(ref)
    matched_samples, total_samples, total_chunks, matched_chunks = 0, 0, 0, 0
    for s in samples:
        cont = s["text"][len(s["prompt"]) :].strip()
        if len(cont) < chunk:
            continue
        total_samples += 1
        hit = False
        for i in range(0, len(cont) - chunk + 1, 20):
            total_chunks += 1
            if cont[i : i + chunk] in corpus:
                matched_chunks += 1
                hit = True
        matched_samples += int(hit)
    return {
        "reference_docs": ref_docs,
        "chunk_chars": chunk,
        "samples_checked": total_samples,
        "samples_with_match": matched_samples,
        "chunks_checked": total_chunks,
        "chunks_with_match": matched_chunks,
        "note": "Approximate: matches against first N train docs; common phrases may match by chance.",
    }


def benchmark(model: NeuralisLM, tcfg: dict, ctx: int, seed: int = 7) -> dict:
    torch.manual_seed(seed)
    bs = int(tcfg["batch_size"])
    x = torch.randint(3, model.cfg.vocab_size, (bs, ctx))
    y = torch.randint(3, model.cfg.vocab_size, (bs, ctx))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        opt.step()
    times = []
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        _, loss = model(x, y)
        loss.backward()
        opt.step()
        times.append(time.perf_counter() - t0)
    step_t = float(np.median(times))
    train_tok_s = bs * ctx / step_t
    model.eval()
    with torch.no_grad():
        gen_prompt = torch.tensor([[1, 100, 101, 102]], dtype=torch.long)
        gen_times = []
        for _ in range(3):
            t0 = time.perf_counter()
            model.generate(gen_prompt, max_new_tokens=128, do_sample=False)
            gen_times.append(time.perf_counter() - t0)
        gen_t = float(np.median(gen_times))
        xb = torch.randint(3, model.cfg.vocab_size, (1, 128))
        inf_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            model(xb)
            inf_times.append(time.perf_counter() - t0)
        inf_t = float(np.median(inf_times))
    return {
        "threads": torch.get_num_threads(),
        "train_step_seconds_median": round(step_t, 4),
        "train_tokens_per_second": round(train_tok_s, 1),
        "train_batch_size": bs,
        "train_sequence_length": ctx,
        "generate_128_tokens_seconds_median": round(gen_t, 4),
        "generate_128_tokens_per_second": round(128 / gen_t, 2),
        "forward_batch1_128_tokens_ms_median": round(inf_t * 1000, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "note": "Peak RSS is for this evaluation process only and is a lower bound for training memory.",
    }


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Evaluate a Neuralis checkpoint on held-out data")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-generation", action="store_true")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    threads = int(cfg["training"].get("threads", 4))
    torch.set_num_threads(threads)
    data_dir = Path(cfg["data"]["dir"])
    tok_dir = Path(cfg["data"]["tokenizer_dir"])
    tok = NeuralisTokenizer.load(tok_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))

    ckpt = load_checkpoint(args.checkpoint)
    mcfg = ModelConfig.from_dict(ckpt["model_config"])
    model = NeuralisLM(mcfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    if ckpt.get("tokenizer_sha256") != tok.sha256(tok_dir):
        raise ValueError("tokenizer hash mismatch with checkpoint")
    for s in ("val", "test"):
        if ckpt.get("data_hashes", {}).get(s) != manifest["tokens"]["splits"][s]["sha256"]:
            raise ValueError(f"{s} data hash mismatch with checkpoint")

    ctx = mcfg.context_length
    train_arr = load_split_tokens(data_dir, "train")
    val_arr = load_split_tokens(data_dir, "val")
    test_arr = load_split_tokens(data_dir, "test")

    t0 = time.perf_counter()
    # Val: deterministic 1M-token prefix of the validation split (full val is
    # too slow to score on CPU). Test: all tokens of the held-out test split.
    val_prefix = val_arr[: min(len(val_arr), VAL_EVAL_TOKENS)]
    val_metrics = nll_on_tokens(model, val_prefix, ctx)
    val_metrics["subset"] = f"first {len(val_prefix)} of {len(val_arr)} tokens"
    test_metrics = nll_on_tokens(model, test_arr, ctx)
    test_metrics["subset"] = f"all {len(test_arr)} tokens"
    # training-split loss on a bounded deterministic prefix for reference
    train_prefix = train_arr[: min(len(train_arr), TRAIN_PREFIX_TOKENS)]
    train_metrics = nll_on_tokens(model, train_prefix, ctx)
    train_metrics["subset"] = f"first {len(train_prefix)} of {len(train_arr)} tokens"

    baselines = {
        "unigram": baseline_unigram(train_arr, test_arr, mcfg.vocab_size),
        "bigram": baseline_bigram(train_arr, test_arr, mcfg.vocab_size),
        "uniform_random_expected": {"loss": math.log(mcfg.vocab_size), "perplexity": mcfg.vocab_size},
    }
    # untrained random-init model baseline on the same test windows
    torch.manual_seed(int(cfg.get("seed", 1337)))
    random_model = NeuralisLM(mcfg)
    baselines["untrained_random_init"] = nll_on_tokens(random_model, test_arr, ctx)

    result = {
        "checkpoint": str(args.checkpoint),
        "step": ckpt.get("step"),
        "parameter_count": model.num_parameters(),
        "parameter_count_non_embedding": model.num_parameters(non_embedding=True),
        "model_config": mcfg.to_dict(),
        "train_loss_prefix": train_metrics,
        "val_loss": val_metrics,
        "test_loss": test_metrics,
        "baselines_on_test": baselines,
        "eval_seconds": round(time.perf_counter() - t0, 2),
    }

    if not args.skip_generation:
        result["generation"] = generate_samples(model, tok)
        train_jsonl = data_dir / "train.jsonl"
        if train_jsonl.is_file():
            result["memorization_check"] = memorization_check(result["generation"], train_jsonl)

    result["benchmark"] = benchmark(model, cfg["training"], ctx)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("generation",)}, indent=2))
    return result


if __name__ == "__main__":
    main()
