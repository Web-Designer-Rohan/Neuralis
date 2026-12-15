"""Deterministic, resumable CPU training loop."""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import __version__
from .checkpoint import atomic_save, env_info, load_checkpoint, restore_rng_state, rng_state
from .data import fixed_windows, get_batch, load_split_tokens
from .model import ModelConfig, NeuralisLM
from .tokenizer import NeuralisTokenizer


def lr_at(step: int, cfg: dict) -> float:
    """Pure function of step: linear warmup then cosine decay to min_lr."""
    lr = float(cfg["lr"])
    min_lr = float(cfg["min_lr"])
    warmup = int(cfg["warmup_steps"])
    total = int(cfg["max_steps"])
    if warmup > 0 and step < warmup:
        return lr * (step + 1) / warmup
    if total <= warmup:
        return lr
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2])
        return out.decode().strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def evaluate_windows(model: NeuralisLM, windows: list, batch_size: int = 16) -> float:
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i in range(0, len(windows), batch_size):
        chunk = windows[i : i + batch_size]
        x = torch.from_numpy(np.stack([w[0] for w in chunk]).astype(np.int64))
        y = torch.from_numpy(np.stack([w[1] for w in chunk]).astype(np.int64))
        _, loss = model(x, y)
        n = y.numel()
        total_loss += float(loss.detach()) * n
        total_tokens += n
    model.train()
    return total_loss / max(1, total_tokens)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Train Neuralis from random initialization")
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="checkpoint path to resume from")
    ap.add_argument("--max-steps", type=int, default=None, help="override training.max_steps")
    ap.add_argument("--tag", default=None, help="run directory name under runs/")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tcfg = dict(cfg["training"])
    if args.max_steps is not None:
        tcfg["max_steps"] = args.max_steps
    seed = int(cfg.get("seed", 1337))
    threads = int(tcfg.get("threads", 4))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    paths = cfg.get("paths", {})
    data_dir = Path(cfg["data"]["dir"])
    tok_dir = Path(cfg["data"]["tokenizer_dir"])
    tok = NeuralisTokenizer.load(tok_dir)
    tok_sha = tok.sha256(tok_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    data_shas = {s: manifest["tokens"]["splits"][s]["sha256"] for s in ("train", "val", "test")}

    run_dir = Path(paths.get("run_dir", f"runs/{args.tag or 'run'}"))
    ckpt_dir = Path(paths.get("checkpoints", "checkpoints")) / (args.tag or run_dir.name)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    mcfg = ModelConfig(**cfg["model"])
    if mcfg.vocab_size != tok.vocab_size:
        raise ValueError(f"model vocab {mcfg.vocab_size} != tokenizer vocab {tok.vocab_size}")
    model = NeuralisLM(mcfg)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": float(tcfg["weight_decay"])},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(tcfg["lr"]),
        betas=(0.9, 0.95),
    )

    train_arr = load_split_tokens(data_dir, "train")
    val_arr = load_split_tokens(data_dir, "val")
    test_arr = load_split_tokens(data_dir, "test")
    ctx = int(cfg["model"]["context_length"])
    eval_windows = fixed_windows(val_arr, ctx, max_windows=int(tcfg["eval_windows"]))

    start_step = 0
    rng = np.random.Generator(np.random.PCG64(seed + 1))
    if args.resume:
        ckpt = load_checkpoint(args.resume)
        if ckpt.get("tokenizer_sha256") != tok_sha:
            raise ValueError("tokenizer hash mismatch with checkpoint")
        if ckpt.get("data_hashes", {}).get("train") != data_shas["train"]:
            raise ValueError("training data hash mismatch with checkpoint")
        if ckpt["model_config"] != mcfg.to_dict():
            raise ValueError("model config mismatch with checkpoint")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        restore_rng_state(ckpt["rng"])
        rng.bit_generator.state = ckpt["data_rng_state"]
        print(f"Resumed from {args.resume} at step {start_step}", flush=True)

    run_config = {
        "neuralis_version": __version__,
        "git_commit": _git_sha(),
        "config": {"model": mcfg.to_dict(), "training": tcfg, "seed": seed, "data": cfg["data"]},
        "tokenizer_sha256": tok_sha,
        "data_hashes": data_shas,
        "parameter_count": model.num_parameters(),
        "env": env_info(),
        "config_file": str(args.config),
        "resumed_from": args.resume,
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    metrics_path = run_dir / "metrics.jsonl"
    batch_size = int(tcfg["batch_size"])
    grad_accum = int(tcfg.get("grad_accum", 1))
    max_steps = int(tcfg["max_steps"])
    checkpoint_every = int(tcfg.get("checkpoint_every", 500))
    eval_every = int(tcfg.get("eval_every", 200))
    log_every = int(tcfg.get("log_every", 20))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    tokens_per_step = batch_size * grad_accum * ctx

    model.train()
    step = start_step
    t_start = time.perf_counter()
    tokens_seen = 0
    last_log_t = t_start
    last_log_tokens = 0
    elapsed_before = 0.0
    if args.resume and metrics_path.is_file():
        lines = metrics_path.read_text(encoding="utf-8").splitlines()
        for ln in reversed(lines):
            rec = json.loads(ln)
            if rec.get("step") == start_step:
                elapsed_before = float(rec.get("elapsed_s", 0.0))
                break

    def save_ckpt(tag: str) -> Path:
        obj = {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": {"type": "warmup_cosine", "step": step, "lr": lr_at(step, tcfg)},
            "model_config": mcfg.to_dict(),
            "training_config": tcfg,
            "seed": seed,
            "rng": rng_state(),
            "data_rng_state": rng.bit_generator.state,
            "tokenizer_sha256": tok_sha,
            "data_hashes": data_shas,
            "env": env_info(),
            "elapsed_s": elapsed_before + (time.perf_counter() - t_start),
        }
        p = ckpt_dir / f"{tag}.pt"
        atomic_save(obj, p)
        atomic_save(obj, ckpt_dir / "last.pt")
        return p

    val_loss = None
    while step < max_steps:
        lr = lr_at(step, tcfg)
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            x, y = get_batch(train_arr, batch_size, ctx, rng)
            _, loss = model(x, y)
            (loss / grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        step += 1
        tokens_seen += tokens_per_step
        loss_val = float(loss.detach())

        if step % log_every == 0 or step == max_steps:
            now = time.perf_counter()
            dt = now - last_log_t
            tps = (tokens_seen - last_log_tokens) / dt if dt > 0 else 0.0
            rec = {
                "step": step,
                "train_loss": round(loss_val, 6),
                "lr": lr,
                "tok_per_s": round(tps, 1),
                "elapsed_s": round(elapsed_before + (now - t_start), 3),
                "tokens_seen": tokens_seen,
            }
            if step % eval_every == 0 or step == max_steps:
                val_loss = evaluate_windows(model, eval_windows, int(tcfg.get("eval_batch_size", 16)))
                rec["val_loss"] = round(val_loss, 6)
                rec["val_ppl"] = round(math.exp(val_loss), 4)
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"step {step}/{max_steps} loss {loss_val:.4f} "
                + (f"val {rec['val_loss']:.4f}" if "val_loss" in rec else "")
                + f" lr {lr:.2e} {tps:.0f} tok/s elapsed {rec['elapsed_s']:.1f}s",
                flush=True,
            )
            last_log_t, last_log_tokens = now, tokens_seen

        if step % checkpoint_every == 0 and step < max_steps:
            p = save_ckpt(f"ckpt_{step:07d}")
            print(f"saved {p}", flush=True)

    if start_step < max_steps:
        final_path = save_ckpt(f"ckpt_{step:07d}")
        print(f"saved final {final_path}", flush=True)

    summary = {
        "step": step,
        "train_loss": loss_val,
        "val_loss": val_loss,
        "elapsed_s": round(elapsed_before + (time.perf_counter() - t_start), 3),
        "tokens_seen": tokens_seen,
        "parameter_count": model.num_parameters(),
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
