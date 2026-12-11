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
