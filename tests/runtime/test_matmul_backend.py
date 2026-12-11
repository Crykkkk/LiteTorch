from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import litetorch as lt


pytestmark = pytest.mark.skipif(not lt.cuda.is_available(), reason="CUDA required")


def backend_in_thread():
    x = lt.ones([4, 4], device="cuda")
    with lt.cuda.gemm_trace() as rows:
        x @ x
    return rows[0][5]


def test_matmul_backend_scopes():
    with pytest.raises(ValueError):
        with lt.cuda.matmul_backend("other"):
            pass
    with lt.cuda.matmul_backend("cublas"):
        assert backend_in_thread() == 1
        with ThreadPoolExecutor(1) as executor:
            assert executor.submit(backend_in_thread).result() == 0
        with pytest.raises(RuntimeError):
            with lt.cuda.matmul_backend("native"):
                assert backend_in_thread() == 0
                raise RuntimeError("restore")
        assert backend_in_thread() == 1
    assert backend_in_thread() == 0


@pytest.mark.parametrize("precision", [lt.float32, lt.float16, lt.bfloat16])
def test_linear_backend_parity(precision):
    layer = lt.nn.Linear(37, 53).cuda()
    x = lt.randn([2, 11, 37], device="cuda", requires_grad=True)
    results = []
    for backend in ("native", "native-split", "cublas"):
        for tensor in (x, layer.weight, layer.bias):
            tensor.grad = None
        with lt.cuda.matmul_backend(backend), lt.cuda.gemm_trace() as rows:
            with lt.autocast(precision if precision != lt.float32 else lt.float16,
                             enabled=precision != lt.float32):
                y = layer(x)
            y.to(dtype=lt.float32).sum().backward(retain_graph=False)
        assert len(rows) == 3 and sum(r[4] for r in rows) == 1
        assert all(bool(r[5]) == (backend == "cublas") for r in rows)
        results.append([t.to(dtype=lt.float32).numpy() for t in (y, x.grad, layer.weight.grad, layer.bias.grad)])
    tol = {lt.float32: 1e-5, lt.float16: 0.003, lt.bfloat16: 0.025}[precision]
    for other in results[1:]:
        for a, b in zip(results[0], other):
            np.testing.assert_allclose(a, b, rtol=tol, atol=tol)


def test_hybrid_switches_only_misaligned_half_contractions():
    with lt.cuda.matmul_backend("hybrid"), lt.cuda.gemm_trace() as rows:
        for dtype in (lt.float16, lt.bfloat16, lt.float32):
            for k in (32, 33):
                lt.ones([16, k], device="cuda", dtype=dtype) @ lt.ones([k, 16], device="cuda", dtype=dtype)
    assert [r[5] for r in rows] == [1, 0, 1, 0, 1, 1]


@pytest.fixture
def empty_plans():
    lt.cuda.clear_gemm_cache()
    yield
    lt.cuda.clear_gemm_cache()


@pytest.mark.parametrize("transpose_a,transpose_b", [(False, False), (False, True), (True, False), (True, True)])
def test_tiled_fp32_and_explicit_tf32(empty_plans, transpose_a, transpose_b):
    rng = np.random.default_rng(919)

    def operand(rows, cols, transpose):
        data = rng.standard_normal((cols, rows) if transpose else (rows, cols), dtype=np.float32)
        x = lt.from_numpy(data, device="cuda")
        return (x.transpose(0, 1), data.T) if transpose else (x, data)

    a, u = operand(128, 4096, transpose_a)
    b, v = operand(4096, 128, transpose_b)
    ref = u.astype(np.float64) @ v
    results = []
    plans = lt.cuda.autotune_gemm(lambda: results.append(a @ b), workspace_mib=1)
    assert len(results) == 2 and len(plans) == 1
    assert plans[0]["shape"] == (128, 128, 4096)
    for y in results:
        assert np.linalg.norm(y.numpy() - ref) / np.linalg.norm(ref) < 3e-6
    with lt.cuda.matmul_backend("tf32"):
        y = (a @ b).numpy()
        err = np.linalg.norm(y - ref) / np.linalg.norm(ref)
        assert 1e-4 < err < 5e-4
    np.testing.assert_array_equal((a @ b).numpy(), results[-1].numpy())


@pytest.mark.parametrize("dtype", [lt.float32, lt.float16, lt.bfloat16])
def test_plans_key_layout_and_filter_ineligible(empty_plans, dtype):
    x = lt.randn([128, 128], device="cuda", dtype=dtype)
    shifted = lt.ones([128 * 128 + 1], device="cuda", dtype=dtype)[1:].view([128, 128])

    def step():
        x @ x
        x @ x.transpose(0, 1)
        shifted @ shifted
        x[:127] @ x
    assert len(lt.cuda.autotune_gemm(step, top_k=1)) == 1
    plans = lt.cuda.autotune_gemm(step, workspace_mib=0)
    assert len(plans) == len({p["strides"] for p in plans}) == 2
    assert all(p["dtype"] == dtype and p["split_k"] == 1 for p in plans)
    with ThreadPoolExecutor(1) as executor:
        assert executor.submit(lt.cuda.gemm_plans).result() == []
    np.testing.assert_array_equal((shifted @ shifted).to(dtype=lt.float32).numpy(), 128)


def test_tuning_rollback_and_bias(empty_plans):
    x = lt.randn([128, 4096], device="cuda")
    layer = lt.nn.Linear(4096, 128).cuda()
    calls = []

    def fail():
        calls.append(layer(x))
        if len(calls) == 2:
            raise RuntimeError("abort")
    with pytest.raises(RuntimeError, match="abort"):
        lt.cuda.autotune_gemm(fail)
    assert len(calls) == 2 and lt.cuda.gemm_plans() == []
    with lt.cuda.matmul_backend("cublas"):
        expected = layer(x).numpy()
        with pytest.raises(RuntimeError):
            lt.cuda.autotune_gemm(fail)
    plans = lt.cuda.autotune_gemm(lambda: layer(x), workspace_mib=0)
    assert plans[0]["bias"] and plans[0]["split_k"] == 1
    for y in (*calls, layer(x)):
        np.testing.assert_allclose(y.numpy(), expected, atol=1e-5, rtol=1e-5)


def test_tf32_falls_back_on_unaligned_input(empty_plans):
    x = lt.randn([128 * 128 + 1], device="cuda")[1:].view([128, 128])
    expected = (x @ x).numpy()
    with lt.cuda.matmul_backend("tf32"):
        np.testing.assert_array_equal((x @ x).numpy(), expected)
    with pytest.raises(ValueError):
        lt.cuda.autotune_gemm(lambda: None, workspace_mib=-1)
    assert lt.cuda.gemm_plans() == []
