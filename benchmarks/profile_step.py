"""Attribute GPU kernel time during actual CUDA Graph replays. Never time training with this profiler."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import torch
from litetorch.gpt import GPTConfig
from litetorch.training import TrainConfig, Trainer
from .pretrain import Corpus


def profile(data, steps, batch=1, model="gpt2"):
    cfg = TrainConfig(dtype="bfloat16", sequence_length=1024, seed=2026, lr=1e-4, batch_size=batch)
    trainer = Trainer(GPTConfig.preset(model), cfg, Corpus(data.read_bytes()),
                      device="cuda", graph_optimizer=True)
    for _ in range(10):
        trainer.train_step()
    before = trainer.graph_step.stats()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as trace:
        for _ in range(steps):
            trainer.train_step()
    after = trainer.graph_step.stats()
    if after["replays"] - before["replays"] != steps or after["fallbacks"] or after["captures"] != 1:
        raise RuntimeError("Profiling changed graph coverage")
    groups = defaultdict(lambda: [0, 0.])
    for e in trace.events():
        if e.device_type != torch.autograd.DeviceType.CUDA:
            continue
        key = re.sub(r"^.*::", "", e.name.split("<")[0]).split()[-1]
        groups[key][0] += 1
        groups[key][1] += e.time_range.elapsed_us()
    if sum(n for n, _ in groups.values()) < .9 * steps * after["nodes"]:
        raise RuntimeError("Incomplete CUDA graph kernel trace")
    return dict(graph=after, steps=steps, kernels={k: [n / steps, round(us / steps, 3)]
                for k, (n, us) in sorted(groups.items(), key=lambda kv: -kv[1][1])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    result = profile(args.data, args.steps, args.batch)
    args.output.write_text(json.dumps(result, indent=2))
    for k, (n, us) in list(result["kernels"].items())[:18]:
        print(f"{k:20s} {n:4.0f} {us:8.1f} us")
