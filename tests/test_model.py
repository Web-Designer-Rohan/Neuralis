import torch

from neuralis.model import ModelConfig, NeuralisLM, apply_rope, rope_cache


def tiny_cfg(**kw):
    base = dict(vocab_size=64, d_model=32, n_layers=2, n_heads=4, ffn_dim=64, context_length=32)
    base.update(kw)
    return ModelConfig(**base)


def test_random_initialization_and_param_count():
    torch.manual_seed(0)
    a = NeuralisLM(tiny_cfg()).state_dict()
    torch.manual_seed(1)
    b = NeuralisLM(tiny_cfg()).state_dict()
    assert any(not torch.equal(a[k], b[k]) for k in a)  # random init, not constant
    model = NeuralisLM(tiny_cfg())
    assert model.num_parameters() > 0
    assert model.num_parameters(non_embedding=True) == model.num_parameters() - 64 * 32


def test_forward_shapes_and_finite_logits():
    torch.manual_seed(0)
    model = NeuralisLM(tiny_cfg())
    for b, t in [(1, 1), (2, 5), (3, 32)]:
        x = torch.randint(0, 64, (b, t))
        logits, loss = model(x)
        assert logits.shape == (b, t, 64)
        assert torch.isfinite(logits).all()
        assert loss is None


def test_causal_masking_no_future_leakage():
    torch.manual_seed(0)
    model = NeuralisLM(tiny_cfg()).eval()
    x = torch.randint(0, 64, (1, 12))
    x2 = x.clone()
    x2[0, 7:] = torch.randint(0, 64, (5,))
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x2)
    # positions 0..6 must be identical regardless of tokens at 7..11
    assert torch.allclose(a[:, :7], b[:, :7], atol=1e-6)
    # position 7 can depend on token 7 (sanity: outputs actually differ somewhere)
    assert not torch.allclose(a[:, 7:], b[:, 7:])


def test_rope_preserves_norm_and_position_zero_identity():
    cos, sin = rope_cache(8, 8, 10000.0)
    x = torch.randn(1, 8, 2, 8)
    y = apply_rope(x, cos, sin)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)
    assert torch.allclose(y[:, 0], x[:, 0], atol=1e-6)


def test_loss_ignore_index_masking():
    torch.manual_seed(0)
    model = NeuralisLM(tiny_cfg())
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(1, 64, (2, 8))
    y[0, 4:] = 0  # pad targets
    logits, loss = model(x, y)
    assert torch.isfinite(loss)
    # manual reference: only non-pad targets count
    flat_logits = logits.reshape(-1, 64)
    flat_y = y.reshape(-1)
    mask = flat_y != 0
    ref = torch.nn.functional.cross_entropy(flat_logits[mask], flat_y[mask])
    assert torch.allclose(loss, ref, atol=1e-5)


def test_backward_finite_gradients_and_loss_decreases():
    torch.manual_seed(0)
    model = NeuralisLM(tiny_cfg())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 64, (4, 16))
    y = torch.randint(0, 64, (4, 16))
    losses = []
    for _ in range(40):
        opt.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        for p in model.parameters():
            assert p.grad is None or torch.isfinite(p.grad).all()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < losses[0] * 0.7


def test_context_length_guard():
    model = NeuralisLM(tiny_cfg(context_length=8))
    try:
        model(torch.randint(0, 64, (1, 9)))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for sequence longer than context")


def test_generate_shapes_and_greedy_deterministic():
    torch.manual_seed(0)
    model = NeuralisLM(tiny_cfg()).eval()
    x = torch.randint(0, 64, (2, 4))
    g1 = model.generate(x, max_new_tokens=10, do_sample=False)
    g2 = model.generate(x, max_new_tokens=10, do_sample=False)
    assert g1.shape == (2, 14)
    assert torch.equal(g1, g2)
    assert torch.equal(g1[:, :4], x)
    gen = torch.Generator().manual_seed(5)
    s1 = model.generate(x, max_new_tokens=6, generator=gen)
    gen = torch.Generator().manual_seed(5)
    s2 = model.generate(x, max_new_tokens=6, generator=gen)
    assert torch.equal(s1, s2)


def test_target_model_parameter_count_under_5m():
    cfg = ModelConfig()  # release architecture
    model = NeuralisLM(cfg)
    n = model.num_parameters()
    assert 2_000_000 <= n <= 5_000_000, n
    assert n == 4_458_752, n
