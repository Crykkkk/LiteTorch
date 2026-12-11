"""Differential coverage for training paths that bypass composite tensor operations."""
import numpy as np
import pytest
import torch
from torch.nn import functional as F

import litetorch as lt
from clownpiece import tensor_impl as cp
from clownpiece.autograd.cuda import attention_softmax
from litetorch.gpt import GPTConfig
from litetorch.training import TokenDataset, TrainConfig, Trainer


pytestmark = pytest.mark.skipif(not lt.cuda.is_available(), reason="requires a CUDA build and device")
DTYPES = [lt.float32, lt.float16, lt.bfloat16]


def on_gpu(data, dtype=lt.float32, grad=False):
    x = lt.from_numpy(np.asarray(data, dtype=np.float32), device="cuda").to(dtype=dtype)
    return lt.Tensor(x, requires_grad=grad)


def host(x):
    with lt.no_grad():
        return x.to(dtype=lt.float32).numpy()


def compare(x, expected, dtype):
    tol = {lt.float32: 3e-6, lt.float16: 1e-3, lt.bfloat16: 8e-3}[dtype]
    np.testing.assert_allclose(host(x), expected.detach().float().numpy(), atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", [29, 1025, 50257])
def test_cross_entropy_strided_logits_saved_indices_and_pitched_backward(dtype, width):
    rng = np.random.default_rng(width)
    x = on_gpu(rng.normal(size=(width, 3)) * 4 + 256, dtype, True)
    indexes = np.array([width - 1, 0, width // 2], dtype=np.int64)
    ids = lt.from_numpy(indexes, device="cuda")
    loss = lt.nn.CrossEntropyLoss("none")(x.transpose(0, 1), ids)
    assert loss.dtype == lt.float32
    ids.copy_(lt.zeros_like(ids))
    upstream = np.array([0.7, -0.5, 0.123], dtype=np.float32)
    loss.backward(lt.from_numpy(upstream, device="cuda"))
    ref = torch.tensor(host(x), requires_grad=True)
    target = F.cross_entropy(ref.T, torch.from_numpy(indexes), reduction="none")
    target.backward(torch.from_numpy(upstream))
    compare(loss, target, lt.float32)
    compare(x.grad, ref.grad, dtype)


@pytest.mark.parametrize("bad", [-1, 3, 1.5, np.nan])
def test_invalid_cuda_class_id_raises_before_access(bad):
    with pytest.raises(ValueError, match="invalid class index"):
        lt.nn.CrossEntropyLoss()(on_gpu([[1, 2, 3]]), on_gpu([bad]))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("length", [1, 33, 257, 1024])
def test_attention_softmax_noncontiguous_mask_and_backward(dtype, length):
    rng = np.random.default_rng(17)
    x = on_gpu(rng.normal(size=(1, 2, length, length)), dtype, True)
    mask = on_gpu(np.triu(np.full((length, length + 3), -np.inf), k=1))[:, :length]
    y = attention_softmax(x, mask, 0.125)
    grad = on_gpu(rng.normal(size=x.shape), dtype).transpose(-2, -1)
    y.backward(grad)
    ref = torch.tensor(host(x), requires_grad=True)
    expected = (ref * 0.125 + torch.tensor(host(mask))).softmax(-1)
    expected.backward(torch.tensor(host(grad)))
    compare(y, expected, dtype)
    compare(x.grad, ref.grad, dtype)
    assert not np.triu(host(y), 1).any()


@pytest.mark.parametrize("dtype", DTYPES)
def test_gelu_transposed_and_broadcast_gradient(dtype):
    x = on_gpu(np.linspace(-7, 7, 105).reshape(7, 15), dtype, True)
    y = lt.nn.GELU()(x.transpose(0, 1))
    y.to(dtype=lt.float32).sum().backward()
    ref = torch.tensor(host(x), requires_grad=True)
    expected = F.gelu(ref.T, approximate="tanh")
    expected.sum().backward()
    compare(y, expected, dtype)
    compare(x.grad, ref.grad, dtype)


def test_scaled_adamw_matches_torch_moments_and_group_decay():
    rng = np.random.default_rng(22)
    params = [lt.nn.Parameter(on_gpu(rng.normal(size=shape))) for shape in [(35, 9), (9,)]]
    refs = [torch.nn.Parameter(torch.tensor(host(x))) for x in params]
    options = dict(lr=0.004, betas=(0.82, 0.951), eps=1e-7)

    def groups(tensors):
        return [dict(params=[x], weight_decay=wd) for x, wd in zip(tensors, [0.2, 0.0])]

    optimizer = lt.optim.AdamW(groups(params), **options)
    reference = torch.optim.AdamW(groups(refs), **options)
    for step in range(1, 8):
        scale = 1 / (step + 3)
        for p, ref in zip(params, refs):
            p.grad = on_gpu(rng.normal(size=p.shape))
            ref.grad = torch.tensor(host(p.grad)) * scale
        norm = cp.cuda_squared_norm([p.grad._impl for p in params], scale)
        expected = sum(torch.sum(ref.grad.square()) for ref in refs)
        compare(lt.Tensor(norm, requires_grad=False), expected, lt.float32)
        optimizer.step(grad_scale=scale)
        reference.step()
        for p, ref in zip(params, refs):
            compare(p, ref, lt.float32)
            state = optimizer.state[p.param_id]
            assert state["step"] == step
            for key in ("exp_avg", "exp_avg_sq"):
                compare(state[key], reference.state[ref][key], lt.float32)


def test_fused_overflow_skips_update_and_preserves_moments(monkeypatch):
    model = GPTConfig.preset("tiny", vocab_size=31, n_layer=1, block_size=9, n_embd=32)
    config = TrainConfig(dtype=lt.float16, initial_loss_scale=16, grad_accum=2)
    trainer = Trainer(model, config, TokenDataset.synthetic(model), device="cuda")
    assert trainer.train_step().updated
    p = trainer.model.token_embedding.weight
    slot = trainer._optimizer.state[p.param_id]
    snapshot = [host(x) for x in (p, slot["exp_avg"], slot["exp_avg_sq"])]
    loss = trainer._batch_loss
    monkeypatch.setattr(trainer, "_batch_loss", lambda split: loss(split) * float("inf"))
    assert not trainer.train_step().updated
    assert trainer._loss_scale == 8 and slot["step"] == 1
    for x, expected in zip((p, slot["exp_avg"], slot["exp_avg_sq"]), snapshot):
        np.testing.assert_array_equal(host(x), expected)


@pytest.mark.skipif(not lt.autograd.engine.native_enabled, reason="native engine only")
@pytest.mark.parametrize("dtype", [lt.float16, lt.bfloat16])
@pytest.mark.parametrize("tokens", [[[3]], [[2, 3, 2, 2, 0, 6]]])
def test_autocast_tied_head_reuses_projection_grad(dtype, tokens):
    from benchmarks.gpt import TrainingPair

    config = GPTConfig.preset("tiny", vocab_size=1031, block_size=8, n_layer=1, n_embd=32)
    pair = TrainingPair(config, device="cuda:0", precision=dtype, seed=42, lr=3e-4,
                        batch_size=1, sequence_length=len(tokens[0]))
    ids = np.array(tokens, dtype=np.int64)
    pair.candidate_inputs = lt.from_numpy(ids, device="cuda"), pair.candidate_inputs[1]
    pair.reference_inputs = torch.from_numpy(ids).cuda(), pair.reference_inputs[1]
    pair.forward = lt.compile(pair.model)
    with lt.autograd.profile() as traces:
        pair.verify_step()
        pair.verify_step()
    assert pair.forward.cache_info().hits == 1
    assert [row["indexed_accumulations"] for row in traces] == [1, 1]
    grad = pair.model.token_embedding.weight.grad
    assert grad.is_contiguous() and grad.dtype == lt.float32
