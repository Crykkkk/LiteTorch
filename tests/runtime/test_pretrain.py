"""Fast CPU checks for the dataset, matched update, and Phase 7 accounting."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.pretrain import run
from benchmarks.pretrain_report import check_group, check_run, first_hit, useful_flops
from litetorch.gpt import GPTConfig
from litetorch.training import TokenDataset, TrainConfig, Trainer


def test_matched_runs_and_rejection(tmp_path):
    data = tmp_path / "text"
    data.write_bytes(np.random.default_rng(5).integers(256, size=12000, dtype=np.uint8).tobytes())
    args = dict(device="cpu", profile="tiny", data=data, seed=2026, length=23, batch=2,
                steps=5, interval=3, windows=2, warmup=1)
    native, torch = [run(SimpleNamespace(backend=b, **args)) for b in ("lt", "eager")]
    check_group([native, torch])
    for field in ("train", "val"):
        np.testing.assert_allclose(np.asarray(native[field])[:, :2], np.asarray(torch[field])[:, :2],
                                   rtol=5e-4, atol=2e-5)
    assert [v[0] for v in native["val"]] == [0, 3, 5]
    bad = deepcopy(torch)
    bad["metadata"]["windows_sha256"]["train"] = "wrong"
    with pytest.raises(ValueError, match="Mismatched"):
        check_group([native, bad])
    bad = deepcopy(torch)
    bad["train"][1][2] += 4.0
    with pytest.raises(ValueError, match="Summary"):
        check_run(bad)
    bad["train"].pop()
    with pytest.raises(ValueError, match="Missing"):
        check_run(bad)


def test_threshold_uses_first_observation_and_includes_eval():
    rows = [[0, 6, .25, .25], [5, 2.5, 4, .2], [10, 2.6, 7, .2], [15, 2.4, 9, .2]]
    assert first_hit(rows, 2.5) == [5, 4]
    assert first_hit(rows, 2.49) == [15, 9]
    assert first_hit(rows, 2.3) is None
    assert useful_flops(dict(n_layer=1, n_embd=2, vocab_size=8), 3) == 6 * (48 + 16 + 8)


def test_short_context_resume_and_fallback(tmp_path):
    model = GPTConfig.preset("tiny")
    dataset = TokenDataset.synthetic(model)
    cfg = TrainConfig(sequence_length=22, batch_size=2, grad_accum=2, eval_batches=3)
    trainer = Trainer(model, cfg, dataset, graph_optimizer=True)
    assert trainer.graph_step is None
    assert trainer.train_step().tokens == 88
    assert trainer.evaluate().tokens == 132
    path = tmp_path / "state.zip"
    trainer.save_checkpoint(path)
    expected = trainer.train_step()
    trainer.load_checkpoint(path)
    assert trainer.train_step().loss == pytest.approx(expected.loss, abs=1e-6)
    assert trainer.model.position_embedding.weight.shape[0] == model.block_size
    with pytest.raises(ValueError, match="sequence_length"):
        Trainer(model, TrainConfig(sequence_length=129), dataset)
    with pytest.raises(ValueError, match="sequence_length"):
        TrainConfig(sequence_length=-1)


def test_gpt2_tokens_and_medium():
    from benchmarks.pretrain import Corpus

    ids = np.array([0, 1, 256, 500, 999, 50256, 50, 51, 52, 53] * 8, dtype="<u2")
    corpus = Corpus(ids.tobytes(), "gpt2")
    np.testing.assert_array_equal(corpus._splits["train"], ids[:72])
    np.testing.assert_array_equal(corpus._splits["val"], ids[72:])
    medium = GPTConfig.preset("gpt2-medium")
    assert (medium.n_layer, medium.n_embd, medium.n_head, medium.vocab_size) == (24, 1024, 16, 50257)


def test_torch_whole_step_guard():
    import torch
    from benchmarks.pretrain import Corpus, GraphReference, Reference

    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA build of PyTorch")
    tiny = GPTConfig.preset("tiny")
    cfg = TrainConfig(batch_size=1, dtype="bfloat16", sequence_length=64, seed=73, grad_clip=0.1)
    def corpus():
        return Corpus(np.arange(12000, dtype=np.uint8).tobytes())
    graph = GraphReference(tiny, cfg, corpus(), "cuda", compile_model=False)
    eager = Reference(tiny, cfg, corpus(), "cuda", compile_model=False)
    for _ in range(6):
        np.testing.assert_allclose(graph.train(), eager.train(), rtol=.015, atol=.002)
    assert graph.stats()["replays"] == 3
    for p, q in zip(graph.params, eager.params):
        torch.testing.assert_close(p, q, atol=2e-4, rtol=1e-3)
    with torch.no_grad():
        graph.params[0].fill_(float("nan"))
    tracked = graph.params + [t for state in graph.optimizer.state.values() for t in state.values()]
    before = [t.detach().clone() for t in tracked]
    torch.cuda.synchronize()
    with pytest.raises(FloatingPointError):
        graph.train()
    for old, actual in zip(before, tracked):
        torch.testing.assert_close(old, actual, atol=0, rtol=0, equal_nan=True)
