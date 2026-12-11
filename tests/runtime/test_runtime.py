import gc
import pickle

import pytest
import torch

import clownpiece
import litetorch as lt
from benchmarks.workloads import check


def test_public_api_and_errors():
    assert lt.Tensor is clownpiece.Tensor
    assert lt.nn.Linear is clownpiece.nn.Linear
    a = lt.ones([3, 4])
    assert a.device == "cpu" and a.dtype == lt.float32
    assert a.cpu() is a and a.to(dtype=lt.float32) is a
    assert a.nbytes == 48
    if not lt.build_info()["cuda"]:
        assert lt.cuda.device_count() == 0
        with pytest.raises(RuntimeError, match="CUDA"):
            a.cuda()
        with pytest.raises(RuntimeError, match="CUDA"):
            lt.empty([0], device="cuda:0")
    with pytest.raises(ValueError):
        a.to(dtype="imaginary")
    with pytest.raises(OverflowError):
        lt.empty([65536, 65536])
    with pytest.raises((ValueError, RuntimeError)):
        lt.empty([-1])


def test_view_runs_and_offset():
    x = lt.zeros([5, 6, 8])
    y = x.narrow(1, 1, 3).view([5, 6, 4])
    assert y.stride() == (48, 4, 1) and y.storage_offset() == 8
    y.copy_(lt.ones(y.shape))
    assert x.sum().item() == 120
    with pytest.raises(RuntimeError):
        y.view([-1])
    z = y.reshape([-1])
    z.copy_(lt.zeros(z.shape))
    assert x.sum().item() == 120
    assert x.transpose(0, 1).view([6, 5, 2, 4]).stride() == (8, 48, 4, 1)


def test_copy_overlap():
    t = lt.Tensor([[1, 2], [3, 4]], requires_grad=False)
    t.copy_(t.transpose(0, 1))
    assert t.tolist() == [[1, 3], [2, 4]]
    x = lt.Tensor([0, 1, 2, 3], requires_grad=False)
    x.narrow(0, 1, 3).copy_(x.narrow(0, 0, 3))
    assert x.tolist() == [0, 0, 1, 2]


@pytest.mark.parametrize("dtype", [lt.float32, lt.float16, lt.bfloat16, lt.int32, lt.int64])
def test_pickle_views(dtype):
    x = lt.Tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], requires_grad=False, dtype=dtype)
    assert "7" in repr(x)
    for t in (x.narrow(0, 1, 2), x.transpose(0, 1), x.narrow(1, 0, 0)):
        restored = pickle.loads(pickle.dumps(t))
        assert restored.dtype == dtype and restored.shape == t.shape
        assert restored.tolist() == t.tolist()
        assert lt.ones_like(restored).dtype == dtype


@pytest.mark.parametrize("dtype", [lt.float16, lt.bfloat16])
def test_float_cast_and_grad(dtype):
    values = [[-0.125, 1.023, 0.00007], [2.123, -3.54, 0.75]]
    x = lt.Tensor(values, requires_grad=True)
    y = x.to(dtype)
    ref = torch.tensor(values).to(getattr(torch, dtype))
    assert y.nbytes == 12
    check(y, ref.float(), atol=0, rtol=0)
    check(y @ y.transpose(0, 1), (ref.float() @ ref.float().T).to(ref.dtype).float())
    (y * y).sum().backward()
    assert x.grad.dtype == lt.float32
    check(x.grad, (ref * 2).float())
    layer = lt.nn.Linear(3, 2)
    param = next(layer.parameters())
    layer.to(dtype=dtype)
    assert next(layer.parameters()) is param and param.dtype == dtype
    assert layer(y).dtype == dtype


def test_exact_integer_storage_and_scatter():
    ids = lt.Tensor([2**61+3, -2**61], dtype=lt.int64)
    assert not ids.requires_grad and ids.clone().tolist() == [2**61+3, -2**61]
    assert ids.nbytes == 16 and ids.narrow(0, 0, 1).item() == 2**61+3
    output = lt.zeros([3], dtype=lt.int64)
    output.scatter_(0, lt.Tensor([1, 2], dtype=lt.int32), ids)
    assert output.tolist() == [0, 2**61+3, -2**61]
    with pytest.raises(TypeError):
        ids.requires_grad_(True)
    with pytest.raises(OverflowError):
        ids.to(lt.int32)
    with pytest.raises(ValueError):
        ids + ids


def test_allocator_view_lifetime_and_reuse():
    gc.collect()
    lt.empty_cache()
    lt.reset_peak_memory_stats()
    before = lt.memory_stats()
    base = lt.empty([513])
    view = base.narrow(0, 512, 1)
    del base
    current = lt.memory_stats()
    assert current["active_bytes"] - before["active_bytes"] == 4096
    assert current["peak_bytes"] == current["active_bytes"]
    del view
    assert lt.memory_stats()["cached_bytes"] == 4096
    again = lt.empty([1000])
    assert lt.memory_stats()["reuses"] == before["reuses"] + 1
    del again
    lt.empty_cache()
    assert lt.memory_stats()["cached_bytes"] == 0
    assert lt.memory_stats()["active_bytes"] == before["active_bytes"]


def test_add_in_place_and_overlap():
    x = lt.Tensor([1, 2, 3, 4], requires_grad=True)
    with pytest.raises(RuntimeError):
        x.add_(x)
    with lt.no_grad():
        x.narrow(0, 1, 3).add_(x.narrow(0, 0, 3), alpha=-2)
        assert x.tolist() == [1, 0, -1, -2]
        with pytest.raises(ValueError):
            x.broadcast_to([3, 4]).add_(lt.ones([3, 4]))
        x.add_(x, alpha=0.5)
        assert x.tolist() == [1.5, 0, -1.5, -3]


def test_index_bounds_and_integer_write():
    a = lt.zeros([2, 3], dtype=lt.int64)
    a[-1, -1] = 2**57+1
    assert a[1, 2].item() == 2**57+1
    with pytest.raises(IndexError):
        a[0, 3]
    with pytest.raises(IndexError):
        a[0, 1, 1]
    with pytest.raises(ValueError):
        a[::-1]


def test_shared_graph_accumulation():
    x = lt.Tensor([1., 2., 3.], requires_grad=True)
    y = x * x
    (y + y).sum().backward()
    assert x.grad.tolist() == [4, 8, 12]
    assert not x.grad.requires_grad
    (y * 3).sum().backward()
    assert x.grad.tolist() == [10, 20, 30]
