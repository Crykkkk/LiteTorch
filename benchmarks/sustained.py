"""Sustained GPT-2 Small training, with a disjoint fixed-window byte validation set."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import litetorch as lt
from litetorch.gpt import GPTConfig
from litetorch.training import TokenDataset, TrainConfig, Trainer
from . import source_version


def run(path, steps, interval, batches, seed, cuda_graph=False):
    data = path.read_bytes()
    split = len(data) * 9 // 10
    tokens = np.frombuffer(data, dtype=np.uint8)
    dataset = TokenDataset(tokens[:split], tokens[split:])
    model = GPTConfig.preset("gpt2")
    config = TrainConfig(batch_size=1, lr=1e-4, dtype=lt.bfloat16, seed=seed,
                         eval_every=interval, eval_batches=batches)
    trainer = Trainer(model, config, dataset, device="cuda", cuda_graph=cuda_graph)
    revision, dirty = source_version()
    metadata = dict(timestamp=datetime.now(timezone.utc).isoformat(), revision=revision, dirty=dirty,
                    build=lt.build_info(), device=lt.cuda.get_device_name(), model=asdict(model),
                    params=sum(len(p) for p in trainer.model.parameters()), train=asdict(config),
                    train_bytes=split, val_bytes=len(data) - split,
                    sha256=hashlib.sha256(data).hexdigest(), tokenization="raw bytes")
    print(json.dumps(metadata), flush=True)

    def validate():
        # Repeat exactly the same held-out windows without changing the training sampler.
        trainer._rngs["val"] = np.random.default_rng(seed + 1)
        validation = trainer.evaluate()
        print(f"step {trainer.step:5d}  val {validation.loss:.6f}", flush=True)

    lt.cuda.reset_peak_memory_stats()
    start = perf_counter()
    validate()
    for i in range(1, steps + 1):
        row = trainer.train_step()
        if not row.updated:
            raise RuntimeError(f"Skipped a BF16 update at step {i}")
        if i % interval == 0 or i == steps:
            print(f"step {i:5d}  train {row.loss:.6f}  {row.seconds * 1e3:.2f} ms", flush=True)
            validate()

    elapsed = perf_counter() - start
    history = trainer.train_history
    times = np.array([row.seconds for row in history])
    count = sum(row.tokens for row in history)
    result = dict(tokens=count, updates=len(history), elapsed_s=elapsed,
                  tokens_per_s=count / elapsed, train_only_tokens_per_s=count / times.sum(),
                  p50_ms=np.median(times) * 1000, p90_ms=np.percentile(times, 90) * 1000,
                  memory=lt.cuda.memory_stats())
    if trainer.graph_step:
        result["graph"] = trainer.graph_step.stats()
        if result["graph"]["replays"] != steps:
            raise AssertionError("Expected one graph launch per update")
    print(json.dumps(result), flush=True)
    return dict(metadata=metadata, summary=result,
                train=[asdict(row) for row in history], val=[asdict(row) for row in trainer.eval_history])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Raw text file split 90/10 by byte offset")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cuda-graph", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.eval_every, args.eval_batches) < 1 or args.seed < 0:
        parser.error("Expected positive step and batch counts and a nonnegative seed")
    if args.data.resolve() == args.output.resolve():
        parser.error("Choose a separate output path")
    payload = run(args.data, args.steps, args.eval_every, args.eval_batches, args.seed, args.cuda_graph)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
