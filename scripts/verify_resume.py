"""Verify checkpoint save/load/resume equivalence in fresh processes.

Runs:
  A) 12 training steps uninterrupted -> checkpoint at step 12
  B) 6 steps -> checkpoint -> fresh process resumes to step 12
Compares parameters, optimizer state, step, LR, and RNG states.
Saves a JSON report to the path given by --report.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import yaml

from neuralis.checkpoint import load_checkpoint, verify_sha

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run_train(cfg_path: Path, tag: str, resume: str | None = None, max_steps: int | None = None) -> None:
    cmd = [PY, "-m", "neuralis.train", "--config", str(cfg_path), "--tag", tag]
    if resume:
        cmd += ["--resume", resume]
    if max_steps is not None:
        cmd += ["--max-steps", str(max_steps)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"training failed: {r.stdout}\n{r.stderr}")


def compare(a: dict, b: dict) -> dict:
    keys = set(a["model"]) & set(b["model"])
    max_abs = 0.0
    exact = True
    for k in keys:
        d = (a["model"][k].float() - b["model"][k].float()).abs().max().item()
        max_abs = max(max_abs, d)
        exact = exact and torch.equal(a["model"][k], b["model"][k])
    # optimizer state tensors
    opt_exact = True
    opt_max = 0.0
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    same_keys = set(sa) == set(sb)
    if same_keys:
        for k in sa:
            for sk, va in sa[k].items():
                vb = sb[k][sk]
                if torch.is_tensor(va):
                    opt_exact = opt_exact and torch.equal(va, vb)
                    opt_max = max(opt_max, (va.float() - vb.float()).abs().max().item())
                else:
                    opt_exact = opt_exact and va == vb
    return {
        "model_tensors": len(keys),
        "model_exact_equal": exact,
        "model_max_abs_diff": max_abs,
        "optimizer_state_exact_equal": opt_exact and same_keys,
        "optimizer_max_abs_diff": opt_max,
        "step_equal": a["step"] == b["step"],
        "lr_equal": a["scheduler"]["lr"] == b["scheduler"]["lr"],
        "data_rng_state_equal": a["data_rng_state"] == b["data_rng_state"],
        "torch_rng_equal": torch.equal(a["rng"]["torch"], b["rng"]["torch"]),
        "numpy_rng_equal": all(
            (x == y).all() if hasattr(x, "all") else x == y
            for x, y in zip(a["rng"]["numpy_global"], b["rng"]["numpy_global"])
        ),
        "python_rng_equal": a["rng"]["python"] == b["rng"]["python"],
        "tokenizer_sha_equal": a["tokenizer_sha256"] == b["tokenizer_sha256"],
        "data_hashes_equal": a["data_hashes"] == b["data_hashes"],
        "required_fields_present": all(
            f in b for f in (
                "model", "optimizer", "scheduler", "step", "rng", "data_rng_state",
                "model_config", "training_config", "tokenizer_sha256", "data_hashes",
                "seed", "env",
            )
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="runs/resume_test.json")
    ap.add_argument("--base-config", default="configs/final.yaml")
    args = ap.parse_args()

    base = yaml.safe_load((ROOT / args.base_config).read_text(encoding="utf-8"))
    base["training"]["eval_windows"] = 4
    base["training"]["eval_every"] = 100
    base["training"]["checkpoint_every"] = 100
    base["training"]["log_every"] = 100

    tmp = Path(tempfile.mkdtemp(prefix="neuralis_resume_"))
    try:
        cfg = dict(base)
        cfg["paths"] = {
            "runs_root": str(tmp / "runs"),
            "checkpoints": str(tmp / "checkpoints"),
        }
        cfg_path = tmp / "resume.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

        # A: uninterrupted 12 steps
        run_train(cfg_path, "A", max_steps=12)
        ckpt_a_path = tmp / "checkpoints" / "A" / "ckpt_0000012.pt"
        # B: 6 steps, then resume in a fresh process to step 12
        run_train(cfg_path, "B", max_steps=6)
        ckpt_b_step6 = tmp / "checkpoints" / "B" / "ckpt_0000006.pt"
        run_train(cfg_path, "B", max_steps=12, resume=str(ckpt_b_step6))
        ckpt_b_path = tmp / "checkpoints" / "B" / "ckpt_0000012.pt"

        a = load_checkpoint(ckpt_a_path)
        b = load_checkpoint(ckpt_b_path)
        report = {
            "description": "12 steps uninterrupted (A) vs 6 + save/load + 6 (B), separate processes",
            "checkpoint_a_verified": verify_sha(ckpt_a_path),
            "checkpoint_b_step6_verified": verify_sha(ckpt_b_step6),
            "checkpoint_b_final_verified": verify_sha(ckpt_b_path),
            "checkpoint_sizes_mb": {
                "A": round(ckpt_a_path.stat().st_size / 1e6, 2),
                "B_step6": round(ckpt_b_step6.stat().st_size / 1e6, 2),
            },
            "comparison": compare(a, b),
            "passed": bool(
                compare(a, b)["model_exact_equal"]
                and compare(a, b)["optimizer_state_exact_equal"]
                and compare(a, b)["step_equal"]
                and compare(a, b)["data_rng_state_equal"]
            ),
        }
        out = ROOT / args.report
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
