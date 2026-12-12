"""Independent FP32 references for packed attention and the two-output norm."""
from contextlib import nullcontext

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import litetorch as lt
from clownpiece.autograd.flash import flash_attention
from clownpiece.autograd.fused import linear_cross_entropy, residual_layer_norm
from litetorch.gpt import GPT, GPTConfig


pytestmark = pytest.mark.skipif(not lt.cuda.is_available(), reason="CUDA required")
HALF = [lt.float16, lt.bfloat16]


def inputs(rng, shape, dtype):
    x = lt.from_numpy(rng.standard_normal(shape, dtype=np.float32), device="cuda").to(dtype=dtype)
    x = lt.Tensor(x, requires_grad=True)
    return x, torch.tensor(host(x), requires_grad=True)


def host(x):
    with lt.no_grad():
        return x.to(dtype=lt.float32).numpy()


def check(actual, expected, tol):
    a, b = host(actual), expected.detach().numpy()
    assert np.isfinite(a).all()
    assert np.linalg.norm(a - b) <= tol * max(1.0, np.linalg.norm(b))
    np.testing.assert_allclose(a, b, atol=tol * 3, rtol=tol * 3)


@pytest.mark.parametrize("dtype,dim", [(dt, d) for dt in HALF for d in (64, 128)] + [(lt.float32, 64)])
@pytest.mark.parametrize("length", [1, 17, 64, 129, 511])
def test_flash_values_and_all_gradients(dtype, dim, length):
    rng = np.random.default_rng(length)
    x, ref = inputs(rng, (2, length, 3, 2, dim), dtype)
    out = flash_attention(x)
    q, k, v = (z.transpose(1, 2) for z in ref.unbind(2))
    mask = torch.ones(length, length, dtype=torch.bool).triu(1)
    scores = (q @ k.transpose(-2, -1)) * (dim ** -0.5)
    expected = (scores.masked_fill(mask, -torch.inf).softmax(-1) @ v).transpose(1, 2)
    grad, g = inputs(rng, (2, 2, length, dim), dtype)
    out.backward(grad.transpose(1, 2), retain_graph=False)
    expected.backward(g.transpose(1, 2))
    tol = {lt.float32: 5e-6, lt.float16: 0.002, lt.bfloat16: 0.015}[dtype]
    check(out, expected, tol)
    for i in range(3):
        check(x.grad[:, :, i], ref.grad[:, :, i], tol)


@pytest.mark.parametrize("dtype", [lt.float32, *HALF])
def test_flash_odd_storage_offset_and_causality(dtype):
    rng = np.random.default_rng(116)
    shape = [1, 73, 3, 2, 64]
    x, _ = inputs(rng, (1 + int(np.prod(shape)),), dtype)
    packed = x[1:].view(shape)
    with lt.no_grad():
        prefix = flash_attention(packed[:, :37])
    y = flash_attention(packed)
    np.testing.assert_array_equal(host(prefix), host(y[:, :37]))
    y[:, :37].to(dtype=lt.float32).sum().backward(retain_graph=False)
    np.testing.assert_array_equal(host(x.grad)[1:].reshape(shape)[:, 37:], 0)


@pytest.mark.parametrize("dtype", [lt.float32, *HALF])
@pytest.mark.parametrize("width,used", [(17, "sum"), (128, "norm"), (385, "both"),
                                         (768, "both"), (1024, "both")])
def test_residual_layer_norm(dtype, width, used):
    rng = np.random.default_rng(width)
    shape = (3, 17, width)
    r, residual = inputs(rng, shape, lt.float32)
    x, branch = inputs(rng, shape, dtype)
    w, weight = inputs(rng, (width,), lt.float32)
    b, bias = inputs(rng, (width,), lt.float32)
    total, y = residual_layer_norm(r, x, w, b)
    expected_sum = residual + branch
    expected_y = F.layer_norm(expected_sum, (width,), weight, bias)
    tol = {lt.float32: 5e-6, lt.float16: 0.001, lt.bfloat16: 0.006}[dtype]
    assert total.dtype == lt.float32 and y.dtype == dtype
    check(total, expected_sum, 1e-7)
    check(y, expected_y, tol)
    a, da = inputs(rng, shape, lt.float32)
    c, dc = inputs(rng, shape, dtype)
    if used == "sum":
        total.backward(a)
        expected_sum.backward(da)
    elif used == "norm":
        y.backward(c)
        expected_y.backward(dc)
    else:
        ((total * a).sum() + (y.to(dtype=lt.float32) * c.to(dtype=lt.float32)).sum()).backward()
        torch.autograd.backward([expected_sum, expected_y], [da, dc])
    check(r.grad, residual.grad, 8e-6)
    check(x.grad, branch.grad, tol)
    for param, ref in ((w, weight), (b, bias)):
        check(param.grad, ref.grad if used != "sum" else torch.zeros_like(ref), 1e-5)


def test_gpt_flash_replay_and_fallback(monkeypatch):
    config = GPTConfig(vocab_size=67, block_size=129, n_layer=2, n_head=2, n_embd=128)
    model = GPT(config, device="cuda")
    tokens = lt.from_numpy(np.arange(65, dtype=np.int32)[None], device="cuda")
    run = lt.compile(model)
    monkeypatch.setenv("LT_FLASH", "1")
    monkeypatch.setenv("LT_FUSED_NORM", "1")
    with lt.autocast("bfloat16"):
        a = run(tokens)
        assert model._mask_cache is None and run.plan
        kinds = [node.op for node in run.plan.nodes]
        assert kinds.count("flash_attention") == 2 and kinds.count("residual_layer_norm") == 3
        b = run(tokens)
        assert run.cache_info().hits == 1
        np.testing.assert_array_equal(host(a), host(b))
        monkeypatch.setenv("LT_FLASH", "0")
        c = run(tokens)
        assert model._mask_cache is not None
        np.testing.assert_allclose(host(a), host(c), atol=0.006, rtol=0.02)
    b.to(dtype=lt.float32).sum().backward(retain_graph=False)
    assert all(np.isfinite(host(param.grad)).all() for param in model.parameters())


@pytest.mark.parametrize("dtype", [lt.float32, *HALF])
@pytest.mark.parametrize("vocab", [37, 128, 50257])
def test_private_vocab_workspace(dtype, vocab):
    rng = np.random.default_rng(vocab)
    x, ref = inputs(rng, (2, 7, 64), dtype)
    table, weight = inputs(rng, (vocab, 64), lt.float32)
    ids = rng.integers(vocab, size=(2, 7), dtype=np.int64)
    ids[0, :2] = [0, vocab - 1]
    target = lt.from_numpy(ids, device="cuda")
    with pytest.raises(ValueError, match="invalid class"):
        bad = lt.from_numpy(np.full_like(ids, vocab), device="cuda")
        linear_cross_entropy(x, table, bad)
    loss = linear_cross_entropy(x, table, target)
    target.copy_(lt.zeros_like(target))
    # Round both operands and logits as AMP does, keeping FP32 accumulators.
    low = getattr(torch, dtype)
    scores = (ref @ weight.to(low).float().T).to(low).float()
    expected = F.cross_entropy(scores.flatten(0, 1), torch.from_numpy(ids.flatten()))
    check(loss, expected, 2e-5)
    for scale in (16., -0.75):
        x.grad = table.grad = ref.grad = weight.grad = None
        (loss * scale).backward(retain_graph=True)
        (expected * scale).backward(retain_graph=True)
        tol = {lt.float32: 1e-5, lt.float16: 0.003, lt.bfloat16: 0.02}[dtype]
        check(x.grad, ref.grad, tol)
        check(table.grad, weight.grad, tol)


@pytest.mark.parametrize("dtype", [lt.float32, *HALF])
def test_tied_vocab_loss_matches_logits_and_keeps_embedding_gradient(dtype):
    config = GPTConfig(vocab_size=1037, block_size=128, n_layer=1, n_head=2, n_embd=128)
    model = GPT(config, device="cuda", seed=15)
    rng = np.random.default_rng(18)
    tokens = lt.from_numpy(rng.integers(4, size=(1, 97)), device="cuda")
    targets = lt.from_numpy(rng.integers(config.vocab_size, size=(1, 97)), device="cuda")
    with (lt.autocast(dtype) if dtype in HALF else nullcontext()):
        expected = lt.nn.CrossEntropyLoss()(model(tokens), targets)
    expected.backward(retain_graph=False)
    grads = [host(p.grad) for p in model.parameters()]
    for p in model.parameters():
        p.grad = None
    with (lt.autocast(dtype) if dtype in HALF else nullcontext()):
        actual = model(tokens, targets=targets)
    with (lt.autograd.profile() if lt.autograd.engine.native_enabled else nullcontext()) as profiles:
        actual.backward(retain_graph=False)
    if lt.autograd.engine.native_enabled:
        assert profiles[0]["indexed_accumulations"] == 1
    np.testing.assert_allclose(host(actual), host(expected), atol=1e-5)
    for p, grad in zip(model.parameters(), grads):
        np.testing.assert_allclose(host(p.grad), grad, atol=1e-5, rtol=0.003)


def test_constant_residual_and_saved_version():
    x = lt.ones([3, 768], device="cuda", requires_grad=True)
    r = lt.ones_like(x) * 0.3
    w = lt.ones([768], device="cuda")
    total, y = residual_layer_norm(r, x * 0, w, lt.zeros_like(w))
    np.testing.assert_array_equal(host(y), 0)
    with lt.no_grad():
        total.copy_(lt.ones_like(total))
    with pytest.raises(RuntimeError, match="modified"):
        y.sum().backward()


def test_bf16_head_writes_rounded_fp32_gradient():
    # Full K and output tiles, padded vocabulary, arbitrary incoming scale.
    # Trace forces the unfused dW + cast path without changing the inputs.
    rng = np.random.default_rng(908)
    x, _ = inputs(rng, (2, 32, 128), lt.bfloat16)
    table, _ = inputs(rng, (1037, 128), lt.float32)
    ids = lt.from_numpy(rng.integers(1037, size=(2, 32)), device="cuda")

    def evaluate():
        table.grad = x.grad = None
        loss = linear_cross_entropy(x, table, ids)
        (loss * 2.375).backward(retain_graph=False)
        assert table.grad.dtype == lt.float32
        return loss.item(), host(x.grad), host(table.grad)

    fast = evaluate()
    with lt.cuda.gemm_trace() as calls:
        ordinary = evaluate()
    assert len(calls) == 3
    for a, b in zip(fast, ordinary):
        np.testing.assert_array_equal(a, b)
