"""Decoder parity, causal masking and deterministic dropout."""

import json

import numpy as np
import pytest
import torch

import litetorch as lt
from benchmarks.gpt import TrainingPair
from litetorch.gpt import GPT, GPTConfig


@pytest.fixture(scope="module", autouse=True)
def reference_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_gpt_presets_and_parameter_count():
    expected = {"tiny": (2, 128, 4), "mini": (6, 384, 6), "gpt2": (12, 768, 12)}
    for name, dimensions in expected.items():
        config = GPTConfig.preset(name)
        assert (config.n_layer, config.n_embd, config.n_head) == dimensions
    largest = GPTConfig.preset("gpt2")
    assert (largest.vocab_size, largest.block_size) == (50257, 1024)

    config = GPTConfig.preset("tiny", vocab_size=41, block_size=17)
    model = GPT(config, seed=37)
    width = config.n_embd
    expected_count = (config.vocab_size + config.block_size + 2) * width
    expected_count += config.n_layer * (12 * width * width + 13 * width)
    parameters = dict(model.named_parameters())
    assert sum(len(parameter) for parameter in parameters.values()) == expected_count
    assert sum(parameter is model.token_embedding.weight for parameter in model.parameters()) == 1


@pytest.mark.parametrize("config", [
    {"n_embd": 11, "n_head": 3}, {"vocab_size": 0}, {"n_layer": True},
    {"block_size": 0}, {"dropout": -0.1}, {"dropout": 1.0}, {"dropout": float("nan")},
])
def test_gpt_rejects_invalid_config(config):
    with pytest.raises(ValueError):
        GPTConfig(**config)


def test_gpt_matches_torch_through_updates():
    config = GPTConfig(vocab_size=29, block_size=11, n_layer=2, n_head=3, n_embd=24)
    pair = TrainingPair(config, device="cpu", precision="float32", seed=31, lr=0.02,
                        batch_size=3, sequence_length=7)
    errors = [pair.verify_step() for _ in range(6)]
    assert errors[-1]["loss"] < errors[0]["loss"] - 0.1
    assert max(row["gradient_max_abs"] for row in errors) < 2e-5
    assert max(row["parameter_max_abs"] for row in errors) < 2e-6


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_gpt_is_causal(dtype):
    config = GPTConfig(vocab_size=31, block_size=6, n_layer=2, n_head=2, n_embd=16)
    model = GPT(config, seed=11).eval()
    sequences = np.array([[2, 3, 5, 7, 11, 13], [2, 3, 5, 17, 19, 23]], dtype=dtype)
    with lt.no_grad():
        full, traces = model(lt.from_numpy(sequences), return_hidden=True)
        prefix = model(lt.from_numpy(sequences[:1, :3].copy()))
    for tensor in (full, *traces):
        values = tensor.numpy()
        np.testing.assert_array_equal(values[0, :3], values[1, :3])
    np.testing.assert_allclose(full.numpy()[0, :3], prefix.numpy()[0], atol=3e-7)
    assert np.max(np.abs(full.numpy()[0, 3:] - full.numpy()[1, 3:])) > 0.1

    # A loss on the prefix cannot update positions that occur only in the suffix.
    model(lt.from_numpy(sequences[:1]))[:, :3, :].sum().backward(retain_graph=False)
    gradients = model.position_embedding.weight.grad.numpy()
    assert np.any(gradients[:3] != 0)
    np.testing.assert_array_equal(gradients[3:], 0)


def test_gpt_dropout_is_checkpointable_and_eval_preserves_rng():
    config = GPTConfig(vocab_size=17, block_size=7, n_layer=2, n_head=2, n_embd=16, dropout=0.4)
    model = GPT(config, seed=9)
    tokens = lt.from_numpy(np.array([[1, 2, 2, 3], [3, 2, 4, 5]], dtype=np.int64))
    initial = model.get_rng_state()
    with lt.no_grad():
        first = model(tokens).numpy()
        assert model.get_rng_state() != initial
        checkpoint = json.loads(json.dumps(model.get_rng_state()))
        second = model(tokens).numpy()
        assert not np.array_equal(first, second)

        model.eval()
        before_eval = model.get_rng_state()
        np.testing.assert_array_equal(model(tokens).numpy(), model(tokens).numpy())
        assert model.get_rng_state() == before_eval

        restored = GPT(config, seed=99)
        restored.load_state_dict(model.state_dict())
        restored.set_rng_state(checkpoint)
        np.testing.assert_array_equal(restored(tokens).numpy(), second)
        model.train().set_rng_state(initial)
        np.testing.assert_array_equal(model(tokens).numpy(), first)


def test_gpt_input_validation():
    model = GPT(GPTConfig(vocab_size=7, block_size=4, n_layer=1, n_head=2, n_embd=8))
    with pytest.raises(TypeError, match="int32 or int64"):
        model(lt.zeros([1, 3]))
    for shape in ([4], [1, 0], [0, 2], [1, 2, 2]):
        with pytest.raises(ValueError, match="shape"):
            model(lt.zeros(shape, dtype=lt.int64))
    with pytest.raises(ValueError, match="block_size"):
        model(lt.zeros([1, 5], dtype=lt.int64))
    with pytest.raises((IndexError, ValueError), match="[Ii]ndex"):
        model(lt.from_numpy(np.array([[7]], dtype=np.int64)))


@pytest.mark.parametrize("precision", ["float32", "float16", "bfloat16"])
def test_gpt_cuda_matches_torch(precision):
    if not lt.cuda.is_available() or not torch.cuda.is_available():
        pytest.skip("The test requires CUDA in both runtimes")
    if precision == "bfloat16" and not torch.cuda.is_bf16_supported():
        pytest.skip("The CUDA device does not support BF16")
    config = GPTConfig(vocab_size=37, block_size=9, n_layer=2, n_head=2, n_embd=32)
    matmul = torch.backends.cuda.matmul
    modes = ("allow_tf32", "allow_fp16_reduced_precision_reduction",
             "allow_bf16_reduced_precision_reduction")
    previous = {mode: getattr(matmul, mode) for mode in modes}
    try:
        for mode in modes:
            setattr(matmul, mode, False)
        pair = TrainingPair(config, device="cuda:0", precision=precision, seed=17, lr=0.01,
                            batch_size=2, sequence_length=7)
        first, second = pair.verify_step(), pair.verify_step()
    finally:
        for mode in modes:
            setattr(matmul, mode, previous[mode])
    assert second["loss"] < first["loss"]


def test_replay_gpt_uses_fresh_tokens_and_shared_parameter_gradients():
    config = GPTConfig.preset("tiny", vocab_size=41, block_size=13, n_layer=1, n_embd=16)
    pair = TrainingPair(config, device="cpu", precision="float32", seed=54, lr=0.02,
                        batch_size=2, sequence_length=7)
    pair.forward = lt.compile(pair.model)
    pair.verify_step()
    plan = pair.forward.plan
    assert plan and sum(op.op == "embedding" for op in plan.nodes) == 2
    for i in range(2):
        tokens = np.random.default_rng(i).integers(41, size=(2, 7), dtype=np.int64)
        pair.candidate_inputs = lt.from_numpy(tokens), pair.candidate_inputs[1]
        pair.reference_inputs = torch.from_numpy(tokens), pair.reference_inputs[1]
        pair.verify_step()
        assert pair.forward.plan is plan
    assert pair.forward.cache_info().hits == 2


def test_gpt_replay_respects_dropout_and_eval_mode():
    config = GPTConfig.preset("tiny", dropout=0.25, vocab_size=17, n_layer=1, n_embd=16)
    model = GPT(config, seed=253)
    tokens = lt.ones([2, 9], dtype=lt.int32)
    forward = lt.compile(model)
    a, b = forward(tokens), forward(tokens)
    assert forward.plan is None and not np.array_equal(a.numpy(), b.numpy())
    model.eval()
    a, b = forward(tokens), forward(tokens)
    assert forward.plan and forward.cache_info().hits == 1
    np.testing.assert_array_equal(a.numpy(), b.numpy())


@pytest.mark.skipif(not lt.autograd.engine.native_enabled, reason="native engine only")
@pytest.mark.parametrize("tokens", [[[5]], [[2, 5, 2, 2, 1, 0]]])
def test_tied_embedding_joins_existing_dense_gradient(tokens):
    model = GPT(GPTConfig.preset("tiny", vocab_size=7, block_size=8, n_layer=1, n_embd=16))
    inputs = lt.from_numpy(np.array(tokens, dtype=np.int32))
    with lt.autograd.profile() as traces:
        model(inputs).sum().backward(retain_graph=False)
    assert traces[0]["indexed_accumulations"] == 1
    assert np.isfinite(model.token_embedding.weight.grad.numpy()).all()
