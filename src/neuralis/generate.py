"""Generate text from a trained Neuralis checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .model import ModelConfig, NeuralisLM
from .tokenizer import EOS_ID, NeuralisTokenizer


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description="Generate text with Neuralis")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True, help="tokenizer directory")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--max-new-tokens", type=int, default=150)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    tok = NeuralisTokenizer.load(args.tokenizer)
    ckpt = load_checkpoint(args.checkpoint)
    if ckpt.get("tokenizer_sha256") and ckpt["tokenizer_sha256"] != tok.sha256(args.tokenizer):
        raise ValueError("tokenizer does not match checkpoint")
    model = NeuralisLM(ModelConfig.from_dict(ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()

    ids = tok.encode(args.prompt, add_bos=True)
    x = torch.tensor([ids], dtype=torch.long)
    gen = torch.Generator().manual_seed(args.seed)
    y = model.generate(
        x,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        do_sample=not args.greedy,
        generator=gen,
        eos_id=EOS_ID,
    )
    text = tok.decode(y[0].tolist())
    print(text)
    return text


if __name__ == "__main__":
    main()
