"""Compare Tiny GPT AdamW trajectories on two disjoint, reproducible byte streams."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

import litetorch as lt
from litetorch.gpt import GPTConfig
from litetorch.training import TokenDataset, TrainConfig, Trainer
from . import source_version
from .gpt import TorchGPT, match_parameters


_SOURCES = {"train": "clownpiece/tensor.py", "val": "clownpiece/nn/layers.py"}


def course_data(directory):
    # Use git blobs so checkout line-ending settings cannot change the corpus.
    root = Path(__file__).resolve().parents[1]
    for split, source in _SOURCES.items():
        blob = subprocess.check_output(["git", "show", "course-final:" + source], cwd=root)
        np.frombuffer(blob, dtype=np.uint8).astype("<u2").tofile(directory / f"{split}.bin")
    return TokenDataset.from_directory(directory)


def compare_training(dataset, config, model, steps, checkpoint):
    trainer = Trainer(model, config, dataset)
    reference = TorchGPT(model)
    match_parameters(trainer.model, reference)
    groups = [
        dict(params=[p for p in reference.parameters() if (p.ndim >= 2) == decay],
             weight_decay=config.weight_decay if decay else 0.0)
        for decay in (True, False)
    ]
    optimizer = torch.optim.AdamW(groups, lr=config.lr, betas=(config.beta1, config.beta2),
                                  foreach=False)
    # Sample independently from the same seed. A mismatch in slicing, reduction,
    # update count or restored sampler state will show up in the next losses.
    train_rng, val_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(config.seed).spawn(2))

    def reference_loss(split, rng):
        data = dataset._splits[split]
        starts = rng.integers(len(data) - model.block_size, size=config.batch_size)
        tokens = torch.tensor(data[starts[:, None] + np.arange(model.block_size + 1)], dtype=torch.long)
        logits = reference(tokens[:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1))

    rows = []
    for step in range(steps + 1):
        row = dict(step=step)
        if step:
            observed = trainer.train_step()
            reference.train()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for _ in range(config.grad_accum):
                loss = reference_loss("train", train_rng)
                losses.append(loss.item())
                (loss / config.grad_accum).backward()
            norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), config.grad_clip).item()
            optimizer.step()
            row.update(train_loss=observed.loss, reference_train_loss=float(np.mean(losses)),
                       grad_norm=observed.grad_norm, reference_grad_norm=norm)
            np.testing.assert_allclose(observed.loss, row["reference_train_loss"], rtol=2e-4, atol=2e-5)
            np.testing.assert_allclose(observed.grad_norm, norm, rtol=1e-3, atol=1e-4)
        if step % config.eval_every == 0 or step == steps:
            reference.eval()
            with torch.no_grad():
                values = [reference_loss("val", val_rng).item() for _ in range(config.eval_batches)]
            row.update(val_loss=trainer.evaluate().loss, reference_val_loss=float(np.mean(values)))
            np.testing.assert_allclose(row["val_loss"], row["reference_val_loss"], rtol=2e-4, atol=2e-5)
        rows.append(row)
        if step == steps // 2:
            trainer.save_checkpoint(checkpoint)
            trainer = Trainer(model, config, dataset)
            trainer.load_checkpoint(checkpoint)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--data-dir", type=Path, help="optional train.bin and val.bin containing uint16 byte IDs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("Expected at least two steps to exercise checkpoint restore")
    torch.set_num_threads(lt.build_info()["threads"])
    model = GPTConfig.preset("tiny", block_size=64)
    config = TrainConfig(seed=2026, grad_accum=2, eval_every=5, eval_batches=8)
    revision, dirty = source_version()
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        dataset = TokenDataset.from_directory(args.data_dir) if args.data_dir else course_data(path)
        metadata = dict(revision=revision, dirty=dirty, torch=str(torch.__version__),
                        build=lt.build_info(), native_autograd=lt.autograd.engine.native_enabled,
                        model=asdict(model), config=asdict(config), device="cpu", optimizer="adamw",
                        resume_after=args.steps // 2, sources=None if args.data_dir else _SOURCES,
                        data=dataset._fingerprint())
        rows = compare_training(dataset, config, model, args.steps, path / "state.zip")
    errors = {key: max(abs(r[key] - r["reference_" + key]) for r in rows if key in r)
              for key in ("train_loss", "grad_norm", "val_loss")}
    print(json.dumps(dict(initial=rows[0], final=rows[-1], max_abs=errors), allow_nan=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(metadata=metadata, steps=rows, max_abs=errors),
                                          indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
