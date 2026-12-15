import math

import numpy as np
import torch

from neuralis.checkpoint import load_checkpoint
from neuralis.evaluate import baseline_bigram, baseline_unigram, nll_on_tokens
from neuralis.model import ModelConfig, NeuralisLM
from neuralis.train import lr_at


def test_lr_schedule_warmup_peak_and_floor():
    cfg = {"lr": 3e-3, "min_lr": 3e-4, "warmup_steps": 10, "max_steps": 110}
    assert lr_at(0, cfg) < lr_at(5, cfg) <= cfg["lr"]
    assert math.isclose(lr_at(9, cfg), cfg["lr"])
    assert math.isclose(lr_at(10, cfg), cfg["lr"], rel_tol=1e-9)
    assert lr_at(60, cfg) < lr_at(30, cfg)
    assert math.isclose(lr_at(110, cfg), cfg["min_lr"], rel_tol=1e-6)
    # pure function of step: same step always gives same value
    assert lr_at(37, cfg) == lr_at(37, cfg)


def test_baseline_ngrams_are_finite_and_react_to_data():
    # Alternating sequence: bigram model should beat unigram model strongly.
    train = np.array([3, 4] * 5000, dtype=np.uint16)
    test = np.array([3, 4] * 200, dtype=np.uint16)
    uni = baseline_unigram(train, test, vocab=8)
    bi = baseline_bigram(train, test, vocab=8)
    assert bi["perplexity"] < uni["perplexity"]
    assert math.isfinite(uni["loss"]) and math.isfinite(bi["loss"])
    assert uni["tokens"] == len(test) - 1


def test_saved_checkpoint_can_be_loaded_for_eval(tmp_path):
    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=1, n_heads=2, ffn_dim=64, context_length=16)
    torch.manual_seed(0)
    model = NeuralisLM(cfg)
    w_before = model.wte.weight.detach().clone()
    x = torch.randint(3, 64, (2, 16))
    _, loss = model(x, x)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    # without optimizer the weights are unchanged; storing and loading preserves them exactly
    torch.save({"model": model.state_dict()}, tmp_path / "m.pt")
    loaded = torch.load(tmp_path / "m.pt", weights_only=False)
    m2 = NeuralisLM(cfg)
    m2.load_state_dict(loaded["model"])
    assert torch.equal(m2.wte.weight, w_before)

    arr = np.random.default_rng(0).integers(3, 64, size=200).astype(np.uint16)
    from neuralis.data import fixed_windows

    assert len(fixed_windows(arr, 16)) == (200 - 1) // 16
    m = nll_on_tokens(m2, arr[:64], 16)
    assert math.isfinite(m["loss"]) and m["tokens"] > 0
