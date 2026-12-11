"""Backward topology, lifetime and storage contracts shared by training workloads."""
from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
import pytest
import torch

import litetorch as lt

native = pytest.mark.skipif(not lt.autograd.engine.native_enabled, reason="native engine only")


class Pair(lt.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * x, x + x

    @staticmethod
    def backward(ctx, dsquare, ddouble):
        x, = ctx.get_saved_tensors()
        return 2 * (x * dsquare + ddouble)


def test_shared_ancestors_duplicate_roots_and_output_slots():
    x = lt.Tensor([1., 2., 3.], requires_grad=True)
    hidden = x + x
    a, b = Pair().apply(hidden)
    seed = lt.ones_like(x)
    lt.backward([a, b, a, hidden], [seed, seed, seed, seed])
    np.testing.assert_array_equal(x.grad.numpy(), 16 * x.numpy() + 6)
    np.testing.assert_array_equal(seed.numpy(), 1)
    x.grad = None
    b.sum().backward(retain_graph=False)
    np.testing.assert_array_equal(x.grad.numpy(), 4)
    with pytest.raises(RuntimeError, match="released"):
        a.backward()


@pytest.mark.parametrize("index", [0, 1, 2])
def test_unused_chunk_outputs_get_zero_gradients(index):
    x = lt.ones([2, 9], requires_grad=True)
    x.chunk(3, 1)[index].sum().backward()
    expected = np.zeros((2, 9))
    expected[:, 3 * index:3 * index + 3] = 1
    np.testing.assert_array_equal(x.grad.numpy(), expected)


@pytest.mark.parametrize("fn", [lambda x: x * x, lambda x: Pair().apply(x)[0]])
@pytest.mark.parametrize("mutation", ["setitem", "copy", "add"])
def test_saved_version_is_shared_by_views(fn, mutation):
    x = lt.ones([3, 5], requires_grad=True)
    with lt.no_grad():
        alias = x.transpose(0, 1).narrow(0, 1, 2)
    loss = fn(x).sum()
    with lt.no_grad():
        if mutation == "setitem":
            alias[0, 0] = 7
        elif mutation == "copy":
            alias.copy_(lt.zeros_like(alias))
        else:
            alias.add_(lt.ones_like(alias))
    with pytest.raises(RuntimeError, match="modified in-place"):
        loss.backward()
    assert x.grad is None


def test_saved_output_modified_and_shape_only_rule_unaffected():
    x = lt.ones([4], requires_grad=True)
    y = x.tanh()
    z = x + x
    with lt.no_grad():
        y[1] = 0
        x[2] = 4
    with pytest.raises(RuntimeError, match="modified in-place"):
        y.backward()
    z.backward()
    np.testing.assert_array_equal(x.grad.numpy(), 2)


@native
def test_consuming_graph_releases_saved_storage_while_loss_is_live():
    x = lt.ones([256, 128], requires_grad=True)
    loss = x.tanh().exp().tanh().sum()
    before = lt.memory_stats()["active_bytes"]
    loss.backward(retain_graph=False)
    assert lt.memory_stats()["active_bytes"] <= before - 2 * x.nbytes
    assert loss.grad_fn.released
    with pytest.raises(RuntimeError, match="released"):
        loss.backward()


@native
def test_exception_does_not_commit_any_leaf_and_releases_leases():
    class Fail(lt.autograd.Function):
        @staticmethod
        def forward(ctx, a):
            return a.clone()

        @staticmethod
        def backward(ctx, g):
            raise ArithmeticError("deliberate failure")

    x = lt.ones([4], requires_grad=True)
    y = lt.ones_like(x).requires_grad_(True)
    x.grad = lt.ones_like(x)
    z = Fail().apply(y * y)
    for _ in range(2):
        with pytest.raises(ArithmeticError, match="deliberate"):
            lt.backward((x, z))
        np.testing.assert_array_equal(x.grad.numpy(), 1)
        assert y.grad is None


def test_invalid_seeds_and_callback_arity():
    x = lt.ones([4], requires_grad=True)
    with pytest.raises(ValueError, match="shape"):
        x.backward(lt.ones([1]))
    with pytest.raises(ValueError, match="one gradient"):
        lt.backward((x, x), (lt.ones_like(x),))

    class Missing(lt.autograd.Function):
        @staticmethod
        def forward(ctx, a, b):
            return a + b

        @staticmethod
        def backward(ctx, g):
            return g

    with pytest.raises(ValueError, match="expected 2"):
        Missing().apply(x, x).backward()


@native
def test_concurrent_backward_has_private_slots_and_exclusive_consumption():
    entered, resume = threading.Event(), threading.Event()

    class Gate(lt.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, g):
            entered.set()
            assert resume.wait(5)
            return g

    x = lt.ones([64], requires_grad=True)
    y = Gate().apply(x * x)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(y.backward)
        try:
            assert entered.wait(5)
            with pytest.raises(RuntimeError, match="during another backward"):
                y.backward(retain_graph=False)
            second = pool.submit(y.backward)
        finally:
            resume.set()
        first.result()
        second.result()
    np.testing.assert_array_equal(x.grad.numpy(), 4)
    y.backward(retain_graph=False)
    np.testing.assert_array_equal(x.grad.numpy(), 6)


@native
def test_profile_links_leaves_saved_bytes_and_per_invocation_statistics():
    x = lt.ones([3, 4], requires_grad=True)
    hidden = x.tanh()
    loss = (hidden * hidden).sum()
    with lt.autograd.profile() as traces:
        loss.backward()
        loss.backward(retain_graph=False)
    assert len(traces) == 2
    for row in traces:
        assert row["nodes"] == 4 and row["additions"] == 1
        assert len(row["leaves"]) == 1
        assert row["total_us"] >= row["setup_us"] >= 0
        assert set(row["memory"]["cpu"]) == {"active_bytes", "allocations", "reuses"}
        ids = {event["id"] for event in row["events"]} | set(row["leaves"])
        assert all(set(event["next"]) <= ids for event in row["events"])
        tail = row["events"][-1]
        assert tail["op"] == "Tanh" and tail["shape"] == [3, 4]
        assert tail["saved_bytes"] == x.nbytes and tail["next"] == row["leaves"]


@pytest.mark.parametrize("affine,dx", [(True, True), (True, False), (False, True)])
def test_noncontiguous_layernorm_gelu_matches_pytorch(affine, dx):
    rng = np.random.default_rng(2026)
    values = rng.standard_normal((2, 17, 5), dtype=np.float32)
    seed = rng.standard_normal((2, 5, 17), dtype=np.float32)
    x = lt.from_numpy(values, requires_grad=dx)
    ref = torch.tensor(values, requires_grad=dx)
    norm, other = lt.nn.LayerNorm(17, affine=affine), torch.nn.LayerNorm(17, elementwise_affine=affine)
    y = lt.nn.GELU()(norm(x.transpose(1, 2)))
    z = torch.nn.functional.gelu(other(ref.transpose(1, 2)), approximate="tanh")
    y.backward(lt.from_numpy(seed), retain_graph=False)
    z.backward(torch.from_numpy(seed))
    np.testing.assert_allclose(y.numpy(), z.detach().numpy(), atol=2e-6)
    if dx:
        np.testing.assert_allclose(x.grad.numpy(), ref.grad.numpy(), atol=2e-6)
    else:
        assert x.grad is None
    if affine:
        for p, q in zip(norm.parameters(), other.parameters(), strict=True):
            np.testing.assert_allclose(p.grad.numpy(), q.grad.numpy(), atol=3e-6)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32, np.int64])
def test_numpy_round_trip_owns_storage_and_respects_strides(dtype):
    array = np.arange(91, dtype=dtype).reshape(7, 13)[::-2, 1::3]
    snapshot = array.copy()
    x = lt.from_numpy(array)
    array.fill(0)
    exported = x.transpose(0, 1).numpy()
    assert exported.dtype == dtype
    np.testing.assert_array_equal(exported, snapshot.T)
    exported.fill(0)
    np.testing.assert_array_equal(x.numpy(), snapshot)
    assert lt.from_numpy(np.empty((2, 0), dtype=dtype)).numpy().shape == (2, 0)


@pytest.mark.parametrize("m,k,n", [(17, 2049, 19), (33, 50257, 31), (2081, 37, 49), (513, 2079, 35)])
def test_deep_and_tall_projection_panels(m, k, n):
    rng = np.random.default_rng(107)
    x = rng.standard_normal((m, k), dtype=np.float32) / np.float32(np.sqrt(k))
    w = rng.standard_normal((n, k), dtype=np.float32)
    actual = lt.from_numpy(x) @ lt.from_numpy(w).transpose(0, 1)
    expected = np.matmul(x.astype(np.float64), w.T.astype(np.float64))
    np.testing.assert_allclose(actual.numpy(), expected, rtol=5e-5, atol=3e-5)


@native
def test_deep_retained_chain_destruction_is_iterative():
    x = lt.ones([1], requires_grad=True)
    constant = lt.ones([1])
    y = x
    for _ in range(30_000):
        y = y + constant
    y.backward()
    assert x.grad.item() == 1
    del y


@pytest.mark.parametrize("broadcast", [False, True])
def test_strided_multihead_attention_matches_torch(broadcast):
    rng = np.random.default_rng(221)
    arrays = [rng.standard_normal(shape, dtype=np.float32)
              for shape in ((2, 67, 3, 32), (1 if broadcast else 2, 59, 3, 32))]
    x, y = [lt.from_numpy(a, requires_grad=True) for a in arrays]
    tx, ty = [torch.tensor(a, requires_grad=True) for a in arrays]

    def attention(q, k):
        return ((q.transpose(1, 2) @ k.transpose(1, 2).transpose(-2, -1)) * 0.125).softmax(-1)

    pred, ref = attention(x, y), attention(tx, ty)
    seed = rng.standard_normal(pred.shape, dtype=np.float32)
    pred.backward(lt.from_numpy(seed), retain_graph=False)
    ref.backward(torch.from_numpy(seed))
    for a, b in [(pred, ref), (x.grad, tx.grad), (y.grad, ty.grad)]:
        np.testing.assert_allclose(a.numpy(), b.detach().numpy(), atol=3e-6, rtol=1e-5)
