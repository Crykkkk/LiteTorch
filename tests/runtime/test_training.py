from dataclasses import asdict, replace
import json
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

import litetorch as lt
from litetorch.gpt import GPTConfig
from litetorch import training
from litetorch.training import TokenDataset, TrainConfig, Trainer


def configuration(**overrides):
    return GPTConfig.preset("tiny", **(
        dict(vocab_size=17, block_size=6, n_layer=1, n_head=2, n_embd=8) | overrides
    ))


def moments(trainer):
    return {
        name: trainer._optimizer.state[param.param_id]
        for name, param in trainer.model.named_parameters()
    }


def comparable(row):
    fields = asdict(row)
    del fields["seconds"]
    return fields


def test_memmap_samples_shifted_windows_and_rejects_bad_inputs(tmp_path):
    train = np.arange(41, dtype="<u2")
    val = np.arange(100, 141, dtype="<u2")
    train.tofile(tmp_path / "train.bin")
    val.tofile(tmp_path / "val.bin")
    dataset = TokenDataset.from_directory(tmp_path)
    assert isinstance(dataset._splits["train"].base, np.memmap)

    starts = np.random.default_rng(13).integers(35, size=4)
    for split, stream in (("train", train), ("val", val)):
        x, y = dataset.sample(split, np.random.default_rng(13), 4, 6, 150)
        expected = stream[starts[:, None] + np.arange(7)]
        np.testing.assert_array_equal(x.numpy(), expected[:, :-1])
        np.testing.assert_array_equal(y.numpy(), expected[:, 1:])
        assert x.dtype == y.dtype == lt.int32

    with pytest.raises(ValueError, match="outside"):
        dataset.sample("val", np.random.default_rng(13), 4, 6, 100)
    with pytest.raises(ValueError, match="at least 42 tokens"):
        dataset.validate_length(41)
    (tmp_path / "val.bin").write_bytes(b"abc")
    with pytest.raises(ValueError, match="whole number"):
        TokenDataset.from_directory(tmp_path)


def test_resume_reproduces_next_training_and_validation_steps(tmp_path):
    model_config = configuration(dropout=0.2)
    config = TrainConfig(seed=151, lr=0.01, grad_accum=2, eval_batches=2)
    random = np.random.default_rng(19)
    dataset = TokenDataset(*(random.integers(17, size=128, dtype=np.int32) for _ in range(2)))
    uninterrupted = Trainer(model_config, config, dataset)

    for _ in range(2):
        uninterrupted.train_step()
        uninterrupted.evaluate()
    path = tmp_path / "train.zip"
    uninterrupted.save_checkpoint(path)
    restored = Trainer(model_config, config, dataset)
    restored.train_step()
    parameter_refs = dict(restored.model.named_parameters())
    restored.load_checkpoint(path)
    assert restored.train_history == uninterrupted.train_history
    assert restored.eval_history == uninterrupted.eval_history
    assert restored.step == 2
    assert all(param is parameter_refs[name] for name, param in restored.model.named_parameters())

    for _ in range(3):
        left, right = restored.train_step(), uninterrupted.train_step()
        assert comparable(left) == comparable(right)
        assert comparable(restored.evaluate()) == comparable(uninterrupted.evaluate())
        for name, param in restored.model.named_parameters():
            np.testing.assert_array_equal(param.numpy(), uninterrupted._parameters[name].numpy())
            assert param.grad is None
        for name, slot in moments(restored).items():
            reference = moments(uninterrupted)[name]
            assert slot["step"] == reference["step"]
            for field in ("exp_avg", "exp_avg_sq"):
                np.testing.assert_array_equal(slot[field].numpy(), reference[field].numpy())
    assert restored.model.get_rng_state() == uninterrupted.model.get_rng_state()


def test_gradient_accumulation_matches_one_effective_batch_with_norm_clipping():
    model_config = configuration()
    dataset = TokenDataset.synthetic(model_config)
    config = TrainConfig(seed=49, lr=0.003, grad_clip=0.05)
    fused = Trainer(model_config, replace(config, batch_size=4), dataset)
    accumulated = Trainer(model_config, replace(config, batch_size=2, grad_accum=2), dataset)
    direct, microbatches = fused.train_step(), accumulated.train_step()

    assert direct.tokens == microbatches.tokens == 24
    assert direct.loss == pytest.approx(microbatches.loss, abs=1e-6)
    assert direct.grad_norm == pytest.approx(microbatches.grad_norm, abs=1e-6)
    assert direct.grad_norm > config.grad_clip
    state = moments(accumulated)
    clipped_norm = np.sqrt(sum(np.sum(slot["exp_avg"].numpy() ** 2) for slot in state.values()))
    assert clipped_norm / (1 - config.beta1) == pytest.approx(config.grad_clip, abs=1e-7)
    for name, param in accumulated.model.named_parameters():
        np.testing.assert_allclose(param.numpy(), fused._parameters[name].numpy(), atol=2e-6, rtol=1e-5)


def test_eval_preserves_model_mode_and_training_randomness():
    model_config = configuration(dropout=0.25)
    dataset = TokenDataset.synthetic(model_config)
    config = TrainConfig(seed=39, eval_batches=1)
    evaluated, control = (Trainer(model_config, config, dataset) for _ in range(2))
    evaluated.model.eval()
    evaluated.evaluate()
    assert not evaluated.model.training
    assert evaluated.model.get_rng_state() == control.model.get_rng_state()
    assert comparable(evaluated.train_step()) == comparable(control.train_step())
    assert evaluated.model.training


def test_invalid_checkpoint_leaves_live_state_untouched(tmp_path):
    model_config = configuration()
    config = TrainConfig(seed=9)
    dataset = TokenDataset.synthetic(model_config)
    trainer = Trainer(model_config, config, dataset)
    trainer.train_step()
    path = tmp_path / "valid.zip"
    trainer.save_checkpoint(path)

    malformed = tmp_path / "malformed.zip"
    with ZipFile(path) as source, ZipFile(malformed, "w") as target:
        last = source.namelist()[-1]
        for name in source.namelist():
            target.writestr(name, b"invalid" if name == last else source.read(name))

    trainer.train_step()
    parameters = {name: p.numpy() for name, p in trainer.model.named_parameters()}
    with pytest.raises(ValueError, match="Invalid size"):
        trainer.load_checkpoint(malformed)
    assert trainer.step == 2
    for name, parameter in trainer.model.named_parameters():
        np.testing.assert_array_equal(parameter.numpy(), parameters[name])

    # Missing moment entries and the matching metadata must not silently
    # restart Adam for just one parameter of an otherwise complete model.
    with ZipFile(path) as source, ZipFile(malformed, "w") as target:
        meta = json.loads(source.read("metadata.json"))
        name = next(iter(meta["adam_steps"]))
        del meta["adam_steps"][name]
        target.writestr("metadata.json", json.dumps(meta))
        for entry in source.namelist():
            if entry not in ("metadata.json", f"adam/exp_avg/{name}", f"adam/exp_avg_sq/{name}"):
                target.writestr(entry, source.read(entry))
    with pytest.raises(ValueError, match="AdamW steps"):
        trainer.load_checkpoint(malformed)
    assert trainer.step == 2

    different = TokenDataset(np.zeros(100, dtype=np.int32), np.ones(100, dtype=np.int32))
    with pytest.raises(ValueError, match="token data"):
        Trainer(model_config, config, different).load_checkpoint(path)


def test_checkpoint_write_failure_preserves_previous_file(tmp_path, monkeypatch):
    model_config = configuration()
    trainer = Trainer(model_config, TrainConfig(), TokenDataset.synthetic(model_config))
    path = tmp_path / "checkpoint.zip"
    trainer.save_checkpoint(path)
    original = path.read_bytes()

    def fail_write(*args):
        raise OSError("checkpoint write failed")

    monkeypatch.setattr(training, "_write_tensor", fail_write)
    with pytest.raises(OSError, match="checkpoint write failed"):
        trainer.save_checkpoint(path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_nonfinite_fp16_step_skips_all_parameter_updates_and_backs_off(monkeypatch):
    model_config = configuration()
    dataset = TokenDataset.synthetic(model_config)
    config = TrainConfig(seed=59, initial_loss_scale=64.0, loss_scale_growth_interval=1)
    trainer = Trainer(model_config, config, dataset)
    # Inject the scaler policy on CPU. CUDA autocast itself is covered by the GPU path.
    trainer.config = replace(config, dtype=lt.float16)
    trainer._loss_scale = config.initial_loss_scale
    batch_loss = trainer._batch_loss
    trainer.train_step()
    assert trainer._loss_scale == 128
    values = {name: param.numpy() for name, param in trainer.model.named_parameters()}
    saved_slots = {
        name: (slot["step"], slot["exp_avg"].numpy(), slot["exp_avg_sq"].numpy())
        for name, slot in moments(trainer).items()
    }

    monkeypatch.setattr(trainer, "_batch_loss", lambda split: batch_loss(split) * float("inf"))
    result = trainer.train_step()
    assert result.step == 2 and not result.updated
    assert result.loss is None and result.grad_norm is None and result.loss_scale == 128
    assert trainer._loss_scale == 64
    for name, parameter in trainer.model.named_parameters():
        assert parameter.grad is None
        np.testing.assert_array_equal(parameter.numpy(), values[name])
    for name, slot in moments(trainer).items():
        step, exp_avg, exp_avg_sq = saved_slots[name]
        assert slot["step"] == step
        np.testing.assert_array_equal(slot["exp_avg"].numpy(), exp_avg)
        np.testing.assert_array_equal(slot["exp_avg_sq"].numpy(), exp_avg_sq)


@pytest.mark.skipif(not lt.cuda.is_available(), reason="CUDA runtime unavailable")
@pytest.mark.parametrize("dtype", [lt.float16, lt.bfloat16])
def test_cuda_amp_checkpoint_restores_fp32_model_and_optimizer(dtype, tmp_path):
    model_config = configuration(n_embd=16)
    dataset = TokenDataset.synthetic(model_config)
    config = TrainConfig(seed=59, dtype=dtype, initial_loss_scale=32.0, loss_scale_growth_interval=2)
    original = Trainer(model_config, config, dataset, device="cuda")
    first = original.train_step()
    assert first.updated
    assert first.loss_scale == (32 if dtype == lt.float16 else 1)
    assert np.isfinite(original.evaluate().loss)
    path = tmp_path / "amp.zip"
    original.save_checkpoint(path)

    restored = Trainer(model_config, config, dataset, device="cuda")
    restored.load_checkpoint(path)
    assert restored._loss_scale == original._loss_scale
    assert restored._finite_steps == original._finite_steps
    for name, parameter in restored.model.named_parameters():
        assert parameter.dtype == lt.float32 and parameter.is_cuda
        np.testing.assert_array_equal(parameter.numpy(), original._parameters[name].numpy())
    assert all(slot["exp_avg"].is_cuda for slot in moments(restored).values())
    assert restored.train_step().updated
    assert restored._loss_scale == (64 if dtype == lt.float16 else 1)


def test_training_command_runs_and_resumes(tmp_path):
    path = tmp_path / "checkpoint.zip"
    history = tmp_path / "history.json"
    entry = [sys.executable, "-m", "litetorch.training"]
    start = subprocess.run(
        [*entry, "--steps", "2", "--batch-size", "1", "--block-size", "6", "--vocab-size", "17",
         "--n-layer", "1", "--n-head", "2", "--n-embd", "8", "--eval-every", "2",
         "--eval-batches", "1", "--checkpoint", str(path)], capture_output=True, text=True,
    )
    assert start.returncode == 0, start.stderr
    assert "train loss" in start.stdout and "val loss" in start.stdout
    resume = subprocess.run(
        [*entry, "--steps", "4", "--resume", str(path), "--history", str(history)],
        capture_output=True, text=True,
    )
    assert resume.returncode == 0, resume.stderr
    rows = json.loads(history.read_text())
    assert [row["step"] for row in rows["train"]] == [1, 2, 3, 4]
    assert [row["step"] for row in rows["val"]] == [2, 4]
