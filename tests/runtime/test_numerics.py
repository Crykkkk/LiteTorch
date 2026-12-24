"""CPU numerical contracts against PyTorch eager, including gradient accumulation."""
import numpy as np
import pytest
import torch

import litetorch as lt
from benchmarks.workloads import PROFILES, TrainingPair, check, pair


@pytest.fixture(scope="module", autouse=True)
def reference_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("seed", range(12))
def test_strides_broadcast_and_shared_gradient(seed):
    rng = np.random.default_rng(seed)
    shape = rng.integers(2, 9, size=rng.integers(2, 6)).tolist()
    perm = rng.permutation(len(shape)).tolist()
    bias_shape = [shape[i] if rng.integers(2) else 1 for i in perm]
    x = pair(rng.normal(size=shape), True)
    y = pair(rng.normal(size=bias_shape), True)
    results = []
    for a, b in zip(x, y):
        v = a.permute(perm)
        results.append(((v + v) * b + (v - b).tanh()).sum(-1))
    check(*results)
    grads = pair(rng.normal(size=results[0].shape))
    for result, grad in zip(results, grads):
        result.backward(grad)
    check(x[0].grad, x[1].grad)
    check(y[0].grad, y[1].grad, atol=1e-4)


@pytest.mark.parametrize("a_shape,b_shape", [
    ((17,), (17,)), ((7,), (2, 7, 13)), ((2, 4, 7), (7,)),
    ((2, 1, 5, 17), (1, 4, 17, 9)), ((3, 1, 65), (65, 71)),
    ((73, 131), (131, 67)), ((4, 65, 127), (127, 93)),
    ((2, 3, 0), (0, 7)), ((2, 0, 7), (7, 8)), ((0, 9, 11), (11, 3)),
])
def test_matmul_shapes(a_shape, b_shape):
    rng = np.random.default_rng(271)
    a = pair(rng.normal(size=a_shape), True) if all(a_shape) else (
        lt.zeros(a_shape, requires_grad=True), torch.zeros(a_shape, requires_grad=True))
    b = pair(rng.normal(size=b_shape), True) if all(b_shape) else (
        lt.zeros(b_shape, requires_grad=True), torch.zeros(b_shape, requires_grad=True))
    out = [x @ y for x, y in zip(a, b)]
    check(*out, atol=1e-4)
    for result in out:
        result.sum().backward()
    check(a[0].grad, a[1].grad, atol=1e-4)
    check(b[0].grad, b[1].grad, atol=1e-4)


@pytest.mark.parametrize("x_grad,w_grad", [(True, True), (False, True), (True, False)])
def test_linear_offset_and_permuted_input(x_grad, w_grad):
    rng = np.random.default_rng(4)
    x = pair(rng.normal(size=(12, 4, 71)), x_grad)
    w = pair(rng.normal(size=(69, 71)), w_grad)
    dy = pair(rng.normal(size=(4, 10, 67)))
    a, b = [u.narrow(0, 1, 10).transpose(0, 1) @ v.narrow(0, 2, 67).transpose(0, 1)
            for u, v in zip(x, w)]
    check(a, b, atol=1e-4)
    a.backward(dy[0])
    b.backward(dy[1])
    for p, q in (x, w):
        if p.requires_grad:
            check(p.grad, q.grad, atol=1e-4)
        else:
            assert p.grad is q.grad is None


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_reductions(dim):
    rng = np.random.default_rng(57)
    x = pair(rng.normal(size=(3, 67, 5)) * 20, True)
    a, b = [v.transpose(0, 2) for v in x]
    check(a.sum(dim, True), b.sum(dim, True), atol=1e-4)
    check(a.sum([0, -1]), b.sum([0, -1]), atol=1e-4)
    va, ia = a.max(dim)
    vb, ib = b.max(dim)
    check(va, vb)
    check(ia, ib)
    ga, gb = pair(rng.normal(size=a.shape))
    sa, sb = a.softmax(dim), b.softmax(dim)
    check(sa, sb)
    (va.sum() + (sa * ga).sum()).backward()
    (vb.sum() + (sb * gb).sum()).backward()
    check(x[0].grad, x[1].grad)


def test_empty_broadcast():
    a = lt.empty([3, 0, 7]) + lt.ones([1, 7])
    assert list(a.shape) == [3, 0, 7]
    check(a.sum(1), torch.zeros(3, 7))
    check(a.softmax(1), torch.empty(3, 0, 7))
    with pytest.raises(RuntimeError):
        a.max(1)


def test_repeated_training():
    model = TrainingPair(PROFILES["smoke"], np.random.default_rng(17))
    errors = [model.verify_step() for _ in range(8)]
    assert errors[-1]["loss"] < errors[0]["loss"]


@pytest.mark.parametrize("width", [16, 31, 32, 65, 768, 1025])
def test_vector_math(width):
    rng = np.random.default_rng(width)
    values = rng.uniform(-110, 110, size=(32, width))
    values[0] = np.linspace(-0.07, 0.07, width)
    values[1] = 10000 + rng.normal(size=width)
    values[2] = rng.uniform(-5, 5, width)
    x, y = pair(values)
    check(x.tanh(), y.tanh(), atol=1.5e-7, rtol=2e-7)
    check(x.softmax(-1), y.softmax(-1), atol=2e-7, rtol=2e-6)
    check(x.softmax(-1).sum(-1), torch.ones(32), atol=1e-6, rtol=0)


def test_nonfinite_activation_inputs():
    x, y = pair([[-np.inf, -0., 0., np.inf, np.nan] * 5])
    np.testing.assert_allclose(x.tanh().tolist(), y.tanh().tolist(), equal_nan=True)
    assert np.isnan(x.softmax(-1).tolist()).all()


@pytest.mark.parametrize("m,n,k", [(16, 16, 16), (17, 31, 32), (32, 35, 64),
                                    (64, 64, 32), (128, 96, 192), (73, 65, 37)])
def test_projection_edges_and_batched_grad(m, n, k):
    rng = np.random.default_rng(m)
    x = pair(rng.normal(size=(2, m, k)), True)
    w = pair(rng.normal(size=(n, k)), True)
    grad = pair(rng.normal(size=(2, m, n)))
    a, b = [v @ u.transpose(-1, -2) for v, u in zip(x, w)]
    check(a, b, atol=1e-4)
    for out, g in zip((a, b), grad):
        out.backward(g)
    check(w[0].grad, w[1].grad, atol=1e-4)
    check(x[0].grad, x[1].grad, atol=1e-4)
    assert w[0].grad.is_contiguous()


def test_stepped_slice_gradient_and_matmul():
    rng = np.random.default_rng(2026)
    x = pair(rng.normal(size=(3, 71, 99)), True)
    w = pair(rng.normal(size=(50, 48)), True)
    results = []
    for a, b in zip(x, w):
        v = a[-1, 1::2, ::2]
        results.append(v @ b)
        results[-1].sum().backward()
    assert x[0][-1, 1::2, ::2].stride() == (198, 2)
    check(*results)
    check(x[0].grad, x[1].grad)
    check(w[0].grad, w[1].grad)


def test_strided_singleton_batch():
    x = pair(np.arange(32*64).reshape(32, 64))
    w = pair(np.eye(64))
    check(*[a[:, :].unsqueeze(1) @ b for a, b in zip(x, w)])


def test_weight_gradient_does_not_materialize_per_batch():
    # The old algorithm would create a [64,128,256] tensor (8 MiB).
    # The direct reduction only needs the result and panel scratch space.
    x = lt.ones([64, 2, 128])
    w = lt.ones([256, 128], requires_grad=True)
    y = x @ w.transpose(0, 1)
    dy = lt.ones(y.shape)
    lt.reset_peak_memory_stats()
    base = lt.memory_stats()["active_bytes"]
    y.backward(dy)
    growth = lt.memory_stats()["peak_bytes"] - base
    assert growth < 2 * 1024 * 1024
    assert w.grad[0, 0].item() == 128 and w.grad.is_contiguous()
