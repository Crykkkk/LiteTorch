"""One fresh-process GPT AdamW run. See docs/PHASE7.md for the comparison protocol."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

import litetorch as lt
from litetorch.gpt import GPT, GPTConfig
from litetorch.training import TokenDataset, TrainConfig, Trainer
from . import source_version
from .gpt import TorchGPT, match_parameters


class Corpus(TokenDataset):
    """Audit the actual host windows, including next-token targets, on both paths."""
    def __init__(self, raw, encoding="bytes"):
        tokens = np.frombuffer(raw, dtype={"bytes": "u1", "gpt2": "<u2"}[encoding])
        split = len(tokens) * 9 // 10
        super().__init__(tokens[:split], tokens[split:])
        self.hashes = {k: hashlib.sha256() for k in self._splits}

    def windows(self, split, *args):
        rows = super().windows(split, *args)
        self.hashes[split].update(rows)
        return rows


def fingerprint(model):
    digest = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        digest.update(name.encode())
        digest.update(p.detach().cpu().numpy() if torch.is_tensor(p) else p.numpy())
    return digest.hexdigest()


class Reference:
    def __init__(self, model, cfg, dataset, device, compile_model, *, capture=False):
        self.cfg, self.dataset, self.device = cfg, dataset, device
        self.model = TorchGPT(model).to(device)
        for block in self.model.blocks:
            block.attn.use_sdpa = True
        match_parameters(GPT(model, seed=cfg.seed), self.model)
        self.params = list(self.model.parameters())
        groups = [dict(params=[p for p in self.params if (p.ndim >= 2) == decay],
                       weight_decay=cfg.weight_decay if decay else 0.0) for decay in (True, False)]
        self.optimizer = torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
                                            fused=device == "cuda", capturable=capture)
        self.train_rng = np.random.default_rng(np.random.SeedSequence(cfg.seed).spawn(1)[0])
        self.vocab = model.vocab_size
        # With an outer graph, avoid capturing a second graph inside Inductor.
        options = ({"options": {"triton.cudagraphs": False}} if capture else {"mode": "reduce-overhead"})
        self.objective = (torch.compile(self.loss, fullgraph=True, dynamic=False, **options)
                          if compile_model else self.loss)

    def loss(self, x, y):
        return F.cross_entropy(self.model(x).flatten(0, 1).float(), y.flatten())

    def batch(self, split, rng):
        rows = self.dataset.windows(split, rng, self.cfg.batch_size, self.cfg.sequence_length, self.vocab)
        return tuple(torch.from_numpy(np.ascontiguousarray(view, dtype=np.int64)).to(
            self.device, non_blocking=True) for view in (rows[:, :-1], rows[:, 1:]))

    def amp(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda" else nullcontext()

    def train(self):
        self.optimizer.zero_grad(set_to_none=True)
        with self.amp():
            loss = self.objective(*self.batch("train", self.train_rng))
        loss.backward()
        # Match Trainer's exact min(1, clip/norm), with no epsilon in the clip.
        grads = [p.grad for p in self.params]
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
        torch._foreach_mul_(grads, (self.cfg.grad_clip / norm).clamp(max=1.0))
        values = torch.stack((loss.detach(), norm)).tolist()
        if not all(map(math.isfinite, values)):
            raise FloatingPointError("Non-finite loss or gradient norm")
        self.optimizer.step()
        return values

    @torch.no_grad()
    def validate(self, rng):
        self.model.eval()
        try:
            with self.amp():
                losses = [self.loss(*self.batch("val", rng)) for _ in range(self.cfg.eval_batches)]
                return torch.stack(losses).mean().item()
        finally:
            self.model.train()


class GraphReference(Reference):
    """Warm up on real updates, then replay one compiled forward/backward and fused AdamW."""
    warmup = 3

    def __init__(self, model, cfg, dataset, device, compile_model=True):
        super().__init__(model, cfg, dataset, device, compile_model, capture=True)
        self.inputs = tuple(torch.empty((cfg.batch_size, cfg.sequence_length), dtype=torch.long, device=device)
                            for _ in range(2))
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.graph = None
        self.steps = self.replays = 0

    def _step(self):
        self.optimizer.zero_grad(set_to_none=True)
        with self.amp():
            loss = self.objective(*self.inputs)
        loss.backward()
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in self.params])))
        metrics = torch.stack((loss.detach(), norm))
        # Use the fused optimizer's AMP hooks. A nonfinite step leaves moments,
        # weights and device step counters unchanged. No CPU branch mid-graph.
        self.optimizer.found_inf = (~torch.isfinite(metrics).all()).float()
        if self.cfg.grad_clip:
            self.optimizer.grad_scale = (norm / self.cfg.grad_clip).clamp_min(1.)
        self.optimizer.step()
        return metrics

    def train(self):
        with torch.cuda.stream(self.stream):
            for dst, src in zip(self.inputs, self.batch("train", self.train_rng)):
                dst.copy_(src)
            if self.steps < self.warmup:
                metrics = self._step()
            else:
                if self.graph is None:
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph, stream=self.stream):
                        self.metrics = self._step()
                self.graph.replay()
                self.replays += 1
                metrics = self.metrics
            values = metrics.tolist()
        if not all(map(math.isfinite, values)):
            raise FloatingPointError("Non-finite loss or gradient norm")
        self.steps += 1
        return values

    def stats(self):
        counters = torch.stack([self.optimizer.state[p]["step"] for p in self.params])
        if (self.graph is None or self.replays != self.steps - self.warmup
                or not (counters == self.steps).all().item()):
            raise AssertionError("Incomplete PyTorch graph or skipped optimizer updates")
        return dict(captures=1, warmup_updates=self.warmup, replays=self.replays, fallbacks=0)


def run(args):
    cuda = args.device == "cuda"
    native = args.backend.startswith("lt")
    if not cuda and args.backend not in ("lt", "eager"):
        raise ValueError("CPU smoke runs support lt and eager")
    torch.set_num_threads(1)
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = GPTConfig.preset(args.profile)
    length = args.length or model.block_size
    if length > model.block_size:
        raise ValueError("sequence length exceeds the position table")
    optimizer = getattr(args, "optimizer", "adamw")
    if optimizer == "muon" and (not cuda or args.backend != "lt-full"):
        raise ValueError("Muon benchmark requires the lt-full CUDA backend")
    cfg = TrainConfig(optimizer=optimizer, muon_lr=getattr(args, "muon_lr", 0.006), batch_size=args.batch, sequence_length=length, seed=args.seed, lr=getattr(args, "lr", 1e-4),
                      dtype=lt.bfloat16 if cuda else lt.float32, eval_every=args.interval,
                      eval_batches=args.windows)
    raw = args.data.read_bytes()
    encoding = getattr(args, "encoding", "bytes")
    dataset = Corpus(raw, encoding)
    dataset.validate_length(length)
    sync = (lt.cuda.synchronize if native else torch.cuda.synchronize) if cuda else lambda: None
    if native:
        runner = Trainer(model, cfg, dataset, device=args.device, cuda_graph=args.backend != "lt",
                         graph_optimizer=args.backend == "lt-full")

        def train():
            row = runner.train_step()
            if not row.updated:
                raise AssertionError("Skipped optimizer update")
            return row.loss, row.grad_norm

        def validate(rng):
            runner._rngs["val"] = rng
            return runner.evaluate().loss
    else:
        if args.backend == "torch-graph":
            if args.warmup <= GraphReference.warmup:
                raise ValueError("Warmup must include graph capture")
            runner = GraphReference(model, cfg, dataset, args.device)
        else:
            runner = Reference(model, cfg, dataset, args.device, args.backend == "compile")
        train, validate = runner.train, runner.validate
    revision, dirty = source_version()
    meta = dict(revision=revision, dirty=dirty, device=args.device, torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name() if cuda else None,
                model=asdict(model), params=sum(math.prod(p.shape) for p in runner.model.parameters()),
                config=asdict(cfg), encoding=encoding, data_sha256=hashlib.sha256(raw).hexdigest(),
                init_sha256=fingerprint(runner.model), steps=args.steps, warmup=args.warmup,
                val_seed=2027)
    if cuda:
        sync()
        (lt.cuda.reset_peak_memory_stats if native else torch.cuda.reset_peak_memory_stats)()
    train_rows, val_rows = [], []
    start = perf_counter()
    for i in range(args.steps + 1):
        if i:
            before = perf_counter()
            loss, norm = train()
            sync()
            train_rows.append([loss, norm, (perf_counter() - before) * 1000])
        if i % args.interval == 0 or i == args.steps:
            before = perf_counter()
            val = validate(np.random.default_rng(meta["val_seed"]))
            sync()
            now = perf_counter()
            val_rows.append([i, val, now - start, now - before])
    elapsed = val_rows[-1][2]
    meta["windows_sha256"] = {key: h.hexdigest() for key, h in dataset.hashes.items()}
    times = np.array([r[2] for r in train_rows])
    steady = times[args.warmup:]
    n = cfg.batch_size * length
    stats = dict(elapsed_s=elapsed, overall_tps=args.steps * n / elapsed,
                 first_ms=times[0], steady_tps=1000 * n / steady.mean(),
                 p50_ms=np.median(steady), p90_ms=np.percentile(steady, 90))
    if cuda:
        peak = lt.cuda.memory_stats()["peak_bytes"] if native else torch.cuda.max_memory_allocated()
        stats["allocator_peak_mib"] = peak / 2**20
    if native and runner.graph_step:
        stats["graph"] = runner.graph_step.stats()
        if stats["graph"]["replays"] != args.steps or stats["graph"]["fallbacks"]:
            raise AssertionError("Incomplete graph coverage")
    if args.backend == "torch-graph":
        stats["graph"] = runner.stats()
    return dict(backend=args.backend, metadata=meta, summary=stats, train=train_rows, val=val_rows,
                train_columns=["loss", "grad_norm", "ms"],
                val_columns=["step", "loss", "elapsed_s", "eval_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoding", choices=["bytes", "gpt2"], default="bytes",
                        help="gpt2 reads pre-tokenized little-endian uint16 IDs")
    parser.add_argument("--backend", choices=["lt", "lt-graph", "lt-full", "eager", "compile", "torch-graph"], required=True)
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate (also used for Muon auxiliary parameters)")
    parser.add_argument("--muon-lr", type=float, default=0.006)
    parser.add_argument("--profile", choices=["tiny", "mini", "gpt2", "gpt2-medium"], default="gpt2")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--length", type=int)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--interval", type=int, default=100)
    parser.add_argument("--windows", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if min(args.batch, args.steps, args.interval, args.windows) < 1 or (args.length is not None and args.length < 1):
        parser.error("Counts must be positive")
    if args.seed < 0 or not 1 <= args.warmup < args.steps or args.output.resolve() == args.data.resolve():
        parser.error("Invalid seed, warmup or output path")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    fresh = bool(args.backend in ("compile", "torch-graph") and cache and
                 (not Path(cache).exists() or not any(Path(cache).iterdir())))
    monitor = None
    log = args.output.with_suffix(".gpu.csv")
    if log.resolve() in (args.output.resolve(), args.data.resolve()):
        parser.error("Conflicting telemetry path")
    if args.device == "cuda":
        # Sample the whole card outside the Python timing loop, including private graph pools.
        with log.open("w") as out:
            monitor = subprocess.Popen(["nvidia-smi", "--id=0", "--query-gpu=memory.used,clocks.sm",
                                        "--format=csv,noheader,nounits", "-lms", "100"], stdout=out)
    try:
        result = run(args)
    finally:
        if monitor:
            monitor.terminate()
            monitor.wait()
    if monitor:
        samples = np.loadtxt(log, delimiter=",", ndmin=2)
        result["summary"]["card_peak_mib"] = int(samples[:, 0].max())
        result["summary"]["max_clock_mhz"] = int(samples[:, 1].max())
    result["fresh_cache"] = fresh
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
    s = result["summary"]
    print(args.backend, round(s["steady_tps"]), round(s["p50_ms"], 3),
          round(result["val"][-1][1], 5), s.get("card_peak_mib"))


if __name__ == "__main__":
    main()
