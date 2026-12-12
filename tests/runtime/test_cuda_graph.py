"""Replay must read new batches, update once, and preserve the eager gradient contract."""
import gc

import numpy as np
import pytest

import litetorch as lt
from litetorch.gpt import GPT, GPTConfig
from litetorch.training import TokenDataset, TrainConfig, Trainer

pytestmark = pytest.mark.skipif(not lt.cuda.is_available(), reason="CUDA required")


def config(heads=2, dropout=0.0):
    return GPTConfig(vocab_size=257, block_size=96, n_layer=2, n_head=heads, n_embd=128, dropout=dropout)


def batch(seed, length=64):
    # Non-contiguous views, including a nonzero target offset and repeated IDs.
    dtype = np.int32 if seed % 2 else np.int64
    ids = np.random.default_rng(seed).integers(19, size=(2, length + 1), dtype=dtype)
    z = lt.from_numpy(ids, device="cuda")
    return z[:, :-1], z[:, 1:]


def eager(model, x, y, dtype, lr):
    opt = lt.optim.SGD(model.parameters(), lr=lr)
    opt.zero_grad()
    with lt.autocast(dtype if dtype != lt.float32 else lt.float16, enabled=dtype != lt.float32):
        loss = model(x, targets=y)
    loss.backward(retain_graph=False)
    opt.step()
    return loss.item()


@pytest.mark.parametrize("dtype,heads,fuse", [
    (lt.float32, 2, True), (lt.float16, 2, True), (lt.bfloat16, 2, True),
    (lt.bfloat16, 2, False), (lt.float32, 4, False)])
def test_steps_match_eager(dtype, heads, fuse):
    a, b = (GPT(config(heads), device="cuda", seed=7) for _ in range(2))
    step = lt.cuda.GPTStep(a, precision=dtype, lr=0.002, fuse_sgd=fuse)
    losses, expected = [], []
    for i, length in enumerate((64, 64, 83, 64)):
        x, y = batch(i, length)
        if not i:
            y = x
        expected.append(eager(b, x, y, dtype, 0.002))
        versions = [p._impl.version for p in a.parameters()]
        losses.append(step(x, y))
        for p, q, version in zip(a.parameters(), b.parameters(), versions):
            assert p._impl.version == version + 1
            np.testing.assert_allclose(p.numpy(), q.numpy(), atol=1e-6, rtol=1e-5)
            np.testing.assert_allclose(p.grad.numpy(), q.grad.numpy(), atol=2e-5, rtol=1e-4)
        lt.cuda.empty_cache()
    np.testing.assert_allclose([l.item() for l in losses], expected, atol=2e-6)
    stats = step.stats()
    assert (stats["captures"], stats["replays"], stats["fallbacks"]) == (1, 3, 1)
    assert stats["nodes"] > 0 and stats["blocks"] < stats["allocation_requests"]
    assert bool(stats["fused_updates"]) == (fuse and dtype != lt.float32 and lt.autograd.engine.native_enabled)


@pytest.mark.parametrize("which", [0, 1])
def test_bad_batch_is_atomic_and_reusable(which):
    m = GPT(config(), device="cuda")
    step = lt.cuda.GPTStep(m, lr=0.001)
    x, y = batch(2)
    step(x, y)
    before = [p.numpy() for p in m.parameters()]
    args = [x, y]
    args[which] = lt.from_numpy(np.full(x.shape, -1 if which else 2**32, dtype=np.int64), device="cuda")
    with pytest.raises(IndexError):
        step(*args)
    for p, old in zip(m.parameters(), before):
        np.testing.assert_array_equal(p.numpy(), old)
    step(x, y)
    assert step.stats()["replays"] == 2


def test_fallback_and_release(monkeypatch):
    model = GPT(config(), device="cuda")
    x, y = batch(3)
    step = lt.cuda.GPTStep(model, lr=1e-4)
    step(x, y)
    with lt.cuda.matmul_backend("cublas"), lt.cuda.gemm_trace() as records:
        step(x, y)
    assert records and all(row[5] for row in records)
    monkeypatch.setenv("LT_FLASH", "0")
    step(x, y)
    assert step.stats()["fallbacks"] == 2
    step.clear()
    assert step.stats()["nodes"] == 0
    gc.collect()
    base = lt.cuda.memory_stats()["active_bytes"]
    step(x, y)
    assert step.stats()["captures"] == 2
    step.clear()
    for p in model.parameters():
        p.grad = None
    gc.collect()
    assert lt.cuda.memory_stats()["active_bytes"] <= base


def test_capture_abort_recovers(monkeypatch):
    m = GPT(config(), device="cuda")
    step = lt.cuda.GPTStep(m, lr=0.01)
    x, y = batch(1)
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise RuntimeError("capture interrupted")
        patch.setattr(m.blocks[0].attn, "forward", fail)
        with pytest.raises(RuntimeError, match="capture interrupted"):
            step(x, y)
    assert np.isfinite(step(x, y).item())
    assert step.stats()["captures"] == 1


def test_dropout_does_not_freeze_rng():
    m = GPT(config(dropout=0.2), device="cuda")
    step = lt.cuda.GPTStep(m)
    x, y = batch(1)
    assert step(x, y).item() != step(x, y).item()
    assert step.stats()["fallbacks"] == 2 and not step.stats()["captures"]


def test_adamw_replay_and_checkpoint(tmp_path):
    cfg = config()
    data = TokenDataset.synthetic(cfg)
    train = TrainConfig(dtype=lt.bfloat16, batch_size=1, grad_clip=0.03, seed=71)
    a, b = (Trainer(cfg, train, data, device="cuda", cuda_graph=v) for v in (True, False))
    for _ in range(3):
        ra, rb = a.train_step(), b.train_step()
        np.testing.assert_allclose([ra.loss, ra.grad_norm], [rb.loss, rb.grad_norm], rtol=5e-5)
    path = tmp_path / "step.zip"
    a.save_checkpoint(path)
    expected = a.train_step()
    a.load_checkpoint(path)
    assert a.train_step().loss == pytest.approx(expected.loss, rel=1e-5)
    assert a.graph_step.stats()["replays"] == 5


def test_replaced_parameter_never_updates_old_storage():
    m = GPT(config(), device="cuda")
    step = lt.cuda.GPTStep(m, lr=0.002)
    x, y = batch(2)
    step(x, y)
    old = m.ln_f.weight
    saved = old.numpy()
    m.ln_f.weight = lt.nn.Parameter(old.clone())
    step(x, y)
    assert step.stats()["fallbacks"] == 1
    np.testing.assert_array_equal(old.numpy(), saved)
    assert np.any(m.ln_f.weight.numpy() != saved)


@pytest.mark.parametrize("count", [33, 257, 1024, 2048, 2049])
def test_repeated_embedding_indices(count):
    rng = np.random.default_rng(count)
    ids = rng.integers(9, size=count, dtype=np.int64)
    grad = rng.normal(size=(count, 67)).astype(np.float32)
    table = lt.nn.Embedding(9, 67).cuda()
    y = table(lt.from_numpy(ids, device="cuda"))
    y.backward(lt.from_numpy(grad, device="cuda"), retain_graph=False)
    ref = np.zeros((9, 67), dtype=np.float32)
    np.add.at(ref, ids, grad)
    if count <= 2048:
        np.testing.assert_array_equal(table.weight.grad.numpy(), ref)
    else:
        np.testing.assert_allclose(table.weight.grad.numpy(), ref, atol=5e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype,clip", [(lt.bfloat16, 0.03), (lt.float32, 0.)])
def test_full_adamw_replay(dtype, clip, tmp_path):
    cfg = config()
    data = TokenDataset.synthetic(cfg)
    train = TrainConfig(dtype=dtype, sequence_length=57, batch_size=2, grad_clip=clip,
                        beta1=0.86, beta2=0.98, weight_decay=0.2, seed=71)
    a, b = (Trainer(cfg, train, data, device="cuda", cuda_graph=True, graph_optimizer=v)
            for v in (True, False))
    path = tmp_path / "resume.zip"
    for i in range(6):
        if i == 3:
            a.save_checkpoint(path)
            a.train_step()
            a.load_checkpoint(path)
        if i == 4:
            with lt.cuda.matmul_backend("cublas"):
                ra, rb = a.train_step(), b.train_step()
        else:
            ra, rb = a.train_step(), b.train_step()
        assert ra.step == rb.step == i + 1 and ra.tokens == 114
        np.testing.assert_allclose([ra.loss, ra.grad_norm], [rb.loss, rb.grad_norm], rtol=1e-5)
        for p, q in zip(a.model.parameters(), b.model.parameters()):
            np.testing.assert_allclose(p.numpy(), q.numpy(), atol=2e-7, rtol=1e-5)
            m, n = a._optimizer.state[p.param_id], b._optimizer.state[q.param_id]
            assert m["step"] == n["step"] == ra.step
            for key in ("exp_avg", "exp_avg_sq"):
                np.testing.assert_allclose(m[key].numpy(), n[key].numpy(), atol=1e-7, rtol=1e-5)
    stats = a.graph_step.stats()
    assert (stats["replays"], stats["captures"], stats["fallbacks"]) == (6, 2, 1)


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
@pytest.mark.parametrize("dtype", [lt.float32, lt.bfloat16])
def test_full_optimizer_nonfinite_is_atomic(optimizer, dtype):
    cfg = config()
    a = Trainer(cfg, TrainConfig(batch_size=1, optimizer=optimizer, dtype=dtype), TokenDataset.synthetic(cfg),
                device="cuda", graph_optimizer=True)
    a.train_step()
    p = a.model.ln_f.weight
    clean = p.numpy().copy()
    with lt.no_grad():
        p.copy_(lt.from_numpy(np.full_like(clean, np.nan), device="cuda"))
    observed = list(a.model.parameters())
    for m in a._optimizer.state.values():
        observed.extend(t for key, t in m.items() if key != "step")
    before = [(t.numpy().copy(), t._impl.version) for t in observed]
    with pytest.raises(FloatingPointError):
        a.train_step()
    for t, (values, version) in zip(observed, before):
        np.testing.assert_array_equal(t.numpy(), values)
        assert t._impl.version == version
    assert all(m["step"] == 1 for m in a._optimizer.state.values())
    with lt.no_grad():
        p.copy_(lt.from_numpy(clean, device="cuda"))
    assert a.train_step().step == 2


def test_recycled_projections_survive_edits_and_failed_updates(monkeypatch):
    # Cross a descriptor batch boundary. The last batch includes both
    # compact BF16 biases and FP32 LayerNorm parameters.
    model = GPTConfig(vocab_size=257, block_size=64, n_layer=9, n_head=2, n_embd=128)
    cfg = TrainConfig(batch_size=1, dtype=lt.bfloat16, grad_clip=.03)
    data = TokenDataset.synthetic(model)
    fast, plain = (Trainer(model, cfg, data, device="cuda", graph_optimizer=True) for _ in range(2))
    for key in ("LT_GROUP_VECTORS", "LT_RECYCLE_WEIGHTS"):
        monkeypatch.setenv(key, "1")
    a = fast.train_step()
    with monkeypatch.context() as env:
        for key in ("LT_GROUP_VECTORS", "LT_RECYCLE_WEIGHTS"):
            env.setenv(key, "0")
        b = plain.train_step()
    assert (a.loss, a.grad_norm) == (b.loss, b.grad_norm)
    stats = fast.graph_step.stats()
    assert stats["grouped_vectors"] == 74
    if lt.autograd.engine.native_enabled:
        assert stats["recycled_weights"] == 36
        assert plain.graph_step.stats()["nodes"] - stats["nodes"] == 36 + 2 * (74 - 2)
    for runner in (fast, plain):
        with lt.no_grad():
            p = runner.model.blocks[1].fc.weight
            p.add_(lt.ones_like(p), alpha=0.001)
    a, b = fast.train_step(), plain.train_step()
    assert (a.loss, a.grad_norm) == (b.loss, b.grad_norm)
    for runner in (fast, plain):
        with lt.no_grad():
            ln = runner.model.ln_f.weight
            old = ln.clone()
            ln.copy_(lt.from_numpy(np.full(ln.shape, np.nan, np.float32), device="cuda"))
        with pytest.raises(FloatingPointError):
            runner.train_step()
        with lt.no_grad():
            ln.copy_(old)
    for _ in range(3):
        a, b = fast.train_step(), plain.train_step()
        assert (a.loss, a.grad_norm) == (b.loss, b.grad_norm)
    assert fast.graph_step.stats()["captures"] == 1
    for p, q in zip(fast.model.parameters(), plain.model.parameters()):
        np.testing.assert_array_equal(p.numpy(), q.numpy())
        for key in ("exp_avg", "exp_avg_sq"):
            np.testing.assert_array_equal(fast._optimizer.state[p.param_id][key].numpy(),
                                          plain._optimizer.state[q.param_id][key].numpy())


def test_muon_matrix_direction_and_resume(tmp_path):
    import torch

    cfg = config()
    data = TokenDataset.synthetic(cfg)
    train = TrainConfig(optimizer="muon", dtype=lt.bfloat16, batch_size=1, grad_clip=.05)
    trainer = Trainer(cfg, train, data, device="cuda")
    # The FP32 velocity retained on step one equals (1-beta)*g_clipped.
    # Reconstruct its Nesterov update independently, including BF16 GEMM rounding.
    projections = [p for name, p in trainer.model.named_parameters()
                   if name.startswith("blocks.") and p.dim() == 2]
    assert len(projections) == 4 * cfg.n_layer
    before = [p.numpy().copy() for p in projections]
    from dataclasses import replace
    adam = Trainer(cfg, replace(train, optimizer="adamw"), data, device="cuda", graph_optimizer=True)
    adam.train_step()
    trainer.train_step()
    ref = [adam._optimizer.state[p.param_id]["exp_avg"].numpy()
           for name, p in adam.model.named_parameters() if name.startswith("blocks.") and p.dim() == 2]
    for p, old, first in zip(projections, before, ref):
        state = trainer._optimizer.state[p.param_id]
        assert set(state) == {"momentum", "step"}
        v = state["momentum"].numpy()
        np.testing.assert_allclose(v / (1 - train.muon_momentum), first / (1 - train.beta1),
                                   rtol=2e-6, atol=1e-10)
        x = (torch.from_numpy(v) * (1 + train.muon_momentum)).bfloat16().float()
        x = (x / (x.norm() + 1e-7)).bfloat16().float()
        tall = x.shape[0] > x.shape[1]
        if tall:
            x = x.T
        for _ in range(5):
            gram = (x @ x.T).bfloat16().float()
            poly = (2.0315 * (gram @ gram).bfloat16().float() - 4.775 * gram).bfloat16().float()
            x = (3.4445 * x + (poly @ x).bfloat16().float()).bfloat16().float()
        direction = (x.T if tall else x).numpy() * max(1, old.shape[0] / old.shape[1]) ** .5
        observed = (old * (1 - train.muon_lr * train.weight_decay) - p.numpy()) / train.muon_lr
        assert np.linalg.norm(observed - direction) < .045 * np.linalg.norm(direction)
    path = tmp_path / "muon.zip"
    trainer.save_checkpoint(path)
    expected = trainer.train_step()
    weights = [p.numpy().copy() for p in projections]
    trainer.load_checkpoint(path)
    assert trainer.train_step().loss == expected.loss
    for p, w in zip(projections, weights):
        np.testing.assert_array_equal(p.numpy(), w)
