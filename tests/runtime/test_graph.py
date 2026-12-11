import numpy as np
import pytest

import litetorch as lt
from clownpiece.autograd import engine
from litetorch.graph import compile


def _tensor(data, *, requires_grad=True, device="cpu"):
    return lt.Tensor(data, requires_grad=requires_grad, device=device)


def _close(actual, expected, *, atol=1e-6, rtol=1e-6):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.device == expected.device
    np.testing.assert_allclose(actual.tolist(), expected.tolist(), atol=atol, rtol=rtol)


def test_graph_replays_shared_values_and_nested_outputs_with_gradients():
    def forward(inputs, *, dims):
        x, y = inputs
        shared = x * y
        left = shared + x
        right = shared.tanh()
        total = (left + right).sum(dim=dims)
        return {"total": total, "tensors": [shared, (x, shared)]}

    compiled = lt.compile(forward)
    x = _tensor([[1.0, -0.5, 0.2], [0.1, -0.2, 0.8]])
    y = _tensor([[0.3, 0.4, 0.7], [0.2, -0.4, -0.1]])
    first = compiled((x, y), dims=[0, 1])
    plan = compiled.plan
    assert plan is not None
    shared_id, = plan.nodes[0].outputs
    assert shared_id in plan.nodes[1].inputs and shared_id in plan.nodes[2].inputs
    shared_range = next(r for r in plan.live_ranges if r.value_id == shared_id)
    assert (shared_range.start, shared_range.last_use) == (0, len(plan.nodes))

    a, b = _tensor(x.tolist()), _tensor(y.tolist())
    result = compiled((a, b), dims=[0, 1])
    _close(result["total"], first["total"])
    assert result["tensors"][0] is result["tensors"][1][1]
    assert result["tensors"][1][0] is a
    assert compiled.plan is plan and compiled.cache_info().hits == 1
    first["total"].backward()
    result["total"].backward()
    _close(a.grad, x.grad)
    _close(b.grad, y.grad)


def test_graph_captures_multi_output_ops_and_casts():
    def forward(x):
        values, indices = x.to(dtype=lt.float32).max(dim=-1)
        return values.to(dtype=lt.float16), indices

    compiled = compile(forward)
    x = _tensor([[1.0, 3.0], [5.0, 2.0]])
    first = compiled(x)
    assert [node.op for node in compiled.plan.nodes] == ["max", "to"]
    y = _tensor(x.tolist())
    result = compiled(y)
    for actual, expected in zip(result, first):
        _close(actual, expected)
    first[0].sum().backward()
    result[0].sum().backward()
    _close(y.grad, x.grad)


def test_graph_releases_temporaries_after_their_last_use():
    def forward(x):
        first = x + 1
        second = first + 1
        third = second + 1
        return third + 1

    x = lt.zeros([65536])
    compiled = compile(forward)
    compiled(x)
    plan = compiled.plan
    assert plan.peak_live_values == 2
    assert [span.last_use for span in plan.live_ranges] == [0, 1, 2, 3, 4]
    lt.reset_peak_memory_stats()
    eager = forward(x)
    eager_peak = lt.memory_stats()["peak_bytes"]
    del eager
    lt.reset_peak_memory_stats()
    result = compiled(x)
    assert lt.memory_stats()["peak_bytes"] <= eager_peak - x.nbytes
    assert result.sum().item() == 4 * len(x)


def test_graph_cache_guards_and_eviction():
    def forward(x, y, scale=1):
        if x is y:
            return x + scale
        return (x + y) * scale

    compiled = compile(forward, cache_size=2)
    x = lt.ones([2, 2])
    _close(compiled(x, x), forward(x, x))
    aliased = compiled.plan
    y = lt.ones([2, 2])
    _close(compiled(x, y), forward(x, y))
    distinct = compiled.plan
    assert distinct is not aliased
    _close(compiled(y, y), forward(y, y))
    assert compiled.plan is aliased
    _close(compiled(x, y, 2), forward(x, y, 2))
    assert compiled.cache_info().size == 2
    compiled(x, y)
    assert compiled.plan is not distinct
    assert compiled.cache_info().misses == 4
    compiled.clear_cache()
    assert compiled.plan is None and compiled.cache_info().size == compiled.cache_info().misses == 0

    compiled = compile(lambda x: x + x)
    for x in (lt.ones([2, 2]), lt.ones([2, 3]), lt.ones([2, 2], dtype=lt.float16),
              lt.ones([2, 2]).transpose(0, 1), lt.ones([2, 2], requires_grad=True)):
        _close(compiled(x), x + x)
    assert compiled.cache_info().misses == 5
    with lt.no_grad():
        assert not compiled(x).requires_grad
    assert compiled.cache_info().misses == 6


def test_data_reads_and_in_place_ops_fall_back_once_per_call():
    def branch(value):
        return value + 1 if value.item() > 0 else value - 1

    data_dependent = compile(branch)
    assert data_dependent(_tensor([2.0])).item() == 3.0
    assert data_dependent(_tensor([-2.0])).item() == -3.0
    assert data_dependent.plan is None and data_dependent.cache_info().fallbacks == 2

    class Stateful(lt.nn.Module):
        def __init__(self):
            super().__init__()
            self.count = lt.nn.Buffer(lt.zeros([1]))
            self.one = lt.nn.Buffer(lt.ones([1]))

        def forward(self, value):
            self.count.add_(self.one)
            return value + self.count

    model = Stateful()
    compiled = compile(model)
    assert compiled(_tensor([2.0])).item() == 3.0
    assert compiled(_tensor([-2.0])).item() == 0.0
    assert model.count.item() == 2.0
    assert compiled.plan is None
    assert compiled.cache_info().fallbacks == 2
    assert compiled.cache_info().hits == 1


def _projection(x, weight, bias):
    return x @ weight.transpose(-1, -2) + bias


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    lt.cuda.device_count() == 0, reason="requires CUDA"))])
def test_projection_fusion_replays_and_preserves_gradients(device):
    x = _tensor([[[0.25, 0.75, -0.5], [-1.25, 0.2, 0.4]],
                 [[-0.2, 0.3, 0.4], [1.1, -0.5, 0.7]]], device=device)
    weight = _tensor([[0.5, -0.3, 2.0], [0.1, 0.3, -0.3]], device=device)
    bias = _tensor([0.2, -0.7], device=device)
    compiled = compile(_projection)
    compiled(x, weight, bias)
    has_fusion = device != "cpu" or engine.native_enabled
    assert compiled.plan.fusion_count == int(has_fusion)
    expected_ops = ["linear"] if has_fusion else ["transpose", "matmul", "__add__"]
    assert [node.op for node in compiled.plan.nodes] == expected_ops
    unfused = compile(_projection, fuse=False)
    expected = unfused(x, weight, bias)
    assert unfused.plan.fusion_count == 0 and len(unfused.plan.nodes) == 3

    a, w, b = (_tensor(value.tolist(), device=device) for value in (x, weight, bias))
    actual = compiled(a, w, b)
    _close(actual, expected)
    assert compiled.cache_info().hits == 1
    expected.pow(2).sum().backward()
    actual.pow(2).sum().backward()
    for reference, fused in zip((x, weight, bias), (a, w, b)):
        _close(fused.grad, reference.grad, atol=1e-5, rtol=1e-5)

    with lt.no_grad():
        expected = compiled(x, weight, bias)
        assert compiled.plan.fusion_count == 1
        _close(compiled(x, weight, bias), expected)

    if device != "cpu":
        gpu_plan = compiled.plan
        cpu_inputs = tuple(tensor.cpu() for tensor in (x, weight, bias))
        _close(compiled(*cpu_inputs), _projection(*cpu_inputs))
        assert compiled.plan is not gpu_plan


def test_shared_projection_and_reduced_precision_keep_original_operations():
    def shared_projection(x, weight, bias):
        product = x @ weight.transpose(1, 0)
        return product + bias, product

    x, w, b = lt.ones([3, 4]), lt.ones([2, 4]), lt.ones([2])
    shared = compile(shared_projection)
    shared(x, w, b)
    assert shared.plan.fusion_count == 0
    assert [node.op for node in shared.plan.nodes] == ["transpose", "matmul", "__add__"]
    actual, product = shared(x, w, b)
    _close(actual, product + b)

    compiled = compile(_projection)
    x, w, b = (tensor.to(lt.float16) for tensor in (x, w, b))
    expected = compiled(x, w, b)
    assert compiled.plan.fusion_count == 0
    _close(compiled(x, w, b), expected)


class _ResidualMLP(lt.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = lt.nn.Linear(3, 4)
        self.down = lt.nn.Linear(4, 3)

    def forward(self, x):
        hidden = _projection(x, self.up.weight, self.up.bias).tanh()
        output = _projection(hidden, self.down.weight, self.down.bias)
        return x + output if self.training else output


def test_residual_module_reads_live_weights_replays_training_and_guards_state():
    model = _ResidualMLP()
    reference = _ResidualMLP()
    reference.load_state_dict(model.state_dict())
    compiled = compile(model)
    x = _tensor([[0.1, 0.2, 0.4], [-0.3, 0.5, 0.7]], requires_grad=False)
    models = [(compiled, model), (reference, reference)]

    def step(forward, module):
        loss = forward(x).pow(2).sum()
        loss.backward()
        with lt.no_grad():
            for parameter in module.parameters():
                parameter.add_(parameter.grad, alpha=-0.03)
                parameter.grad = None
        return loss

    for _ in range(4):
        _close(step(*models[0]), step(*models[1]), atol=1e-5, rtol=1e-5)
        for actual, expected in zip(model.parameters(), reference.parameters()):
            _close(actual, expected, atol=1e-5, rtol=1e-5)
    training = compiled.plan
    assert training.fusion_count == (2 if engine.native_enabled else 0)
    assert compiled.cache_info().hits == 3
    model.eval()
    _close(compiled(x), model(x))
    assert compiled.plan is not training
    model.train()
    _close(compiled(x), model(x))
    assert compiled.plan is training
    model.up.weight = lt.nn.Parameter(lt.ones([4, 3]))
    _close(compiled(x), model(x))
    assert compiled.plan is not training
