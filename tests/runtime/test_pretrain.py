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
