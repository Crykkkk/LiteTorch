"""Run a matched GPT training benchmark with python -m benchmarks.gpt."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import litetorch as lt
from litetorch.gpt import GPT, GPTConfig
from . import source_version
from .cpu import cpu_name


_TOLERANCES = {"float32": (2e-5, 3e-4), "float16": (5e-3, 1e-2),
               "bfloat16": (5e-2, 5e-2)}
_GRADIENT_REL_L2_LIMITS = {"float32": 1e-3, "float16": 3e-2, "bfloat16": 2e-1}


class _TorchAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.use_sdpa = False
        self.heads = config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)

    def forward(self, x, future):
        batch, sequence, width = x.shape
        head_width = width // self.heads
        q, k, v = (a.view(batch, sequence, self.heads, head_width).transpose(1, 2)
                   for a in self.qkv(x).split(width, dim=-1))
        if self.use_sdpa:
            attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.proj(attention.transpose(1, 2).reshape(batch, sequence, width))
        scores = torch.matmul(q, k.transpose(-1, -2)).float() / head_width ** 0.5
        weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
        attention = torch.matmul(weights.to(v.dtype), v).transpose(1, 2)
        return self.proj(attention.reshape(batch, sequence, width))


class _TorchBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.n_embd
        self.ln_1 = nn.LayerNorm(width)
        self.attn = _TorchAttention(config)
        self.ln_2 = nn.LayerNorm(width)
        self.fc = nn.Linear(width, 4 * width)
        self.proj = nn.Linear(4 * width, width)

    def forward(self, x, future):
        x = x + self.attn(self.ln_1(x), future)
        return x + self.proj(F.gelu(self.fc(self.ln_2(x)), approximate="tanh"))


class TorchGPT(nn.Module):
    """Independent eager reference for the decoder with dropout disabled."""

    def __init__(self, config):
        super().__init__()
        if config.dropout:
            raise ValueError("The paired reference requires dropout=0")
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList(_TorchBlock(config) for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.register_buffer("positions", torch.arange(config.block_size))
        self.register_buffer("future", torch.ones(config.block_size, config.block_size,
                                                 dtype=torch.bool).triu(diagonal=1))

    def forward(self, tokens, *, return_hidden=False):
        length = tokens.size(1)
        x = self.token_embedding(tokens) + self.position_embedding(self.positions[:length])
        states = [x] if return_hidden else None
        for block in self.blocks:
            x = block(x, self.future[:length, :length])
            if return_hidden:
                states.append(x)
        x = self.ln_f(x)
        logits = F.linear(x, self.token_embedding.weight)
        if return_hidden:
            return logits, (*states, x)
        return logits


def match_parameters(model, reference):
    source = dict(model.named_parameters())
    target = dict(reference.named_parameters())
    if source.keys() != target.keys():
        raise AssertionError("Parameter names differ")
    with torch.no_grad():
        for name, parameter in source.items():
            target[name].copy_(torch.from_numpy(parameter.numpy()))
    return [(name, parameter, target[name]) for name, parameter in source.items()]


def compare(actual, expected, *, atol, rtol, name, gradient=False):
    if actual is None or expected is None:
        raise AssertionError(f"{name} is missing from one or both runtimes")
    with lt.no_grad():
        a = actual.to(dtype=lt.float32).numpy()
    b = expected.detach().float().cpu().numpy()
    if a.shape != b.shape:
        raise AssertionError(f"Expected shape {b.shape} for {name}, got {a.shape}")
    # Bound the temporary storage for comparisons of vocabulary matrices.
    a, b = a.reshape(-1), b.reshape(-1)
    maximum = 0.0
    error_sq = reference_sq = 0.0
    for start in range(0, a.size, 1 << 20):
        stop = start + (1 << 20)
        left, right = a[start:stop], b[start:stop]
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise AssertionError(f"{name} contains nonfinite values")
        np.testing.assert_allclose(left, right, atol=atol, rtol=rtol, err_msg=name)
        delta = left - right
        maximum = max(maximum, float(np.abs(delta).max()))
        if gradient:
            error_sq += float(np.square(delta, dtype=np.float64).sum())
            reference_sq += float(np.square(right, dtype=np.float64).sum())
    return maximum, error_sq, reference_sq


class TrainingPair:
    def __init__(self, config, *, device, precision, seed, lr, batch_size, sequence_length,
                 torch_attention="explicit", torch_sgd="single"):
        rng = np.random.default_rng(seed)
        data = rng.integers(config.vocab_size, size=(batch_size, sequence_length + 1))
        x, y = (np.ascontiguousarray(window, dtype=np.int64)
                for window in (data[:, :-1], data[:, 1:]))
        self.candidate_inputs = (lt.from_numpy(x, device=device), lt.from_numpy(y, device=device))
        self.reference_inputs = (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))
        self.model = GPT(config, seed=seed, device=device)
        self.forward = self.model
        self.graph_step = None
        self.reference = TorchGPT(config).to(device)
        for block in self.reference.blocks:
            block.attn.use_sdpa = torch_attention == "sdpa"
        self.parameters = match_parameters(self.model, self.reference)
        self.candidate_optimizer = lt.optim.SGD(self.model.parameters(), lr=lr)
        self.reference_optimizer = torch.optim.SGD(
            self.reference.parameters(), lr=lr, foreach=False, fused=torch_sgd == "fused")
        self.candidate_loss = lt.nn.CrossEntropyLoss()
        self.precision = precision

    def candidate_step(self, *, capture=False):
        self.candidate_optimizer.zero_grad()
        tokens, targets = self.candidate_inputs
        amp = lt.autocast(self.precision) if self.precision != "float32" else nullcontext()
        with amp:
            if tokens.is_cuda:
                # Exercise exactly the private loss path used in the timed step.
                # A separate untimed forward exposes its deterministic inputs.
                if capture:
                    with lt.no_grad():
                        logits, states = self.model(tokens, return_hidden=True)
                if self.graph_step is not None:
                    loss = self.graph_step(tokens, targets)
                    return (loss, logits, states) if capture else None
                loss = self.forward(tokens, targets=targets)
            else:
                logits = self.forward(tokens, return_hidden=capture)
                if capture:
                    logits, states = logits
                loss = self.candidate_loss(logits, targets)
        loss.backward(retain_graph=False)
        self.candidate_optimizer.step()
        if capture:
            return loss, logits, states

    def reference_step(self, *, capture=False):
        self.reference_optimizer.zero_grad(set_to_none=True)
        tokens, targets = self.reference_inputs
        amp = (torch.autocast("cuda", dtype=getattr(torch, self.precision), cache_enabled=False)
               if self.precision != "float32" else nullcontext())
        with amp:
            logits = self.reference(tokens, return_hidden=capture)
            if capture:
                logits, states = logits
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.flatten())
        loss.backward()
        self.reference_optimizer.step()
        if capture:
            return loss, logits, states

    def verify_step(self):
        a_loss, a_logits, a_states = self.candidate_step(capture=True)
        b_loss, b_logits, b_states = self.reference_step(capture=True)
        if a_logits.dtype != self.precision or b_logits.dtype != getattr(torch, self.precision):
            raise AssertionError(f"Expected {self.precision} logits from both runtimes")
        atol, rtol = _TOLERANCES[self.precision]

        def check(a, b, name):
            return compare(a, b, atol=atol, rtol=rtol, name=name)[0]

        errors = [check(a, b, f"hidden state {i}")
                  for i, (a, b) in enumerate(zip(a_states, b_states, strict=True))]
        gradients = [
            compare(a.grad, b.grad, atol=atol, rtol=rtol, name=name + " gradient", gradient=True)
            for name, a, b in self.parameters
        ]
        gradient_max, error_sq, reference_sq = zip(*gradients, strict=True)
        total_reference_sq = sum(reference_sq)
        relative_l2 = math.sqrt(sum(error_sq) / total_reference_sq) if total_reference_sq else None
        limit = _GRADIENT_REL_L2_LIMITS[self.precision]
        if relative_l2 is not None and relative_l2 > limit:
            raise AssertionError(f"Gradient relative L2 error {relative_l2:.5g} exceeds {limit:.5g}")
        return dict(
            loss=a_loss.item(), reference_loss=b_loss.item(),
            loss_max_abs=check(a_loss, b_loss, "loss"),
            logits_max_abs=check(a_logits, b_logits, "logits"),
            hidden_max_abs=max(errors),
            gradient_max_abs=max(gradient_max), gradient_relative_l2=relative_l2,
            parameter_max_abs=max(check(a, b, name) for name, a, b in self.parameters),
        )


def measure(pair, device, warmup, repeats, tokens):
    cuda = device.startswith("cuda:")
    steps = (pair.candidate_step, pair.reference_step)
    sync = ((lambda: lt.cuda.synchronize(device), lambda: torch.cuda.synchronize(device))
            if cuda else None)
    baseline = [None, None]
    samples = [[], []]
    for trial in range(warmup + repeats):
        order = (0, 1) if trial % 2 == 0 else (1, 0)
        for index in order:
            if sync:
                sync[index]()
            if trial == warmup and index == 0:
                lt.reset_peak_memory_stats(device)
                baseline[0] = lt.memory_stats(device)["active_bytes"]
            elif trial == warmup and cuda:
                torch.cuda.reset_peak_memory_stats(device)
                baseline[1] = torch.cuda.memory_allocated(device)

            start = time.perf_counter_ns()
            steps[index]()
            if sync:
                sync[index]()
            elapsed = (time.perf_counter_ns() - start) * 1e-9
            if trial >= warmup:
                samples[index].append(elapsed)

    parameter_bytes = sum(a.nbytes for _, a, _ in pair.parameters)
    results = {}
    for index, name in enumerate(("litetorch", "pytorch")):
        seconds = float(np.median(samples[index]))
        memory = None
        before = baseline[index]
        if before is not None:
            peak = (lt.memory_stats(device)["peak_bytes"] if index == 0
                    else torch.cuda.max_memory_allocated(device))
            memory = dict(before_bytes=before, peak_bytes=peak, peak_delta_bytes=peak - before)
            if cuda:
                memory["peak_reserved_bytes"] = (lt.memory_stats(device)["peak_reserved_bytes"]
                                                 if index == 0 else torch.cuda.max_memory_reserved(device))
        results[name] = dict(median_ms=seconds * 1000,
                             p90_ms=float(np.percentile(samples[index], 90)) * 1000,
                             samples_ms=[sample * 1000 for sample in samples[index]],
                             tokens_per_second=tokens / seconds,
                             parameter_bytes=parameter_bytes,
                             allocator=memory)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("tiny", "mini", "gpt2"), default="tiny")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    parser.add_argument("--precision", choices=_TOLERANCES, default="float32")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--vocab-size", type=int)
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--torch-attention", choices=("explicit", "sdpa"), default="explicit",
                        help="Use explicit PyTorch attention or its scaled_dot_product_attention dispatcher")
    parser.add_argument("--torch-sgd", choices=("single", "fused"), default="single")
    parser.add_argument("--tune", action="store_true", help="Spend two warmup steps tuning CUDA GEMMs")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true", help="Capture and replay the full SGD step")
    parser.add_argument("--replay", action="store_true", help="capture and replay the LiteTorch forward")
    parser.add_argument("--trace", type=Path, help="write a separate native backward trace for the first step")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trace and not lt.autograd.engine.native_enabled:
        parser.error("--trace requires the native backward engine")
    if args.trace and args.output and args.trace.resolve() == args.output.resolve():
        parser.error("--output and --trace must be different files")
    if args.batch_size < 1 or args.sequence_length < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("Batch size, sequence length and repeats must be positive, with warmup >= 0")
    if not np.isfinite(args.lr) or args.lr <= 0 or args.seed < 0:
        parser.error("Learning rate must be positive and finite, with seed >= 0")
    try:
        overrides = {key: getattr(args, key) for key in ("vocab_size", "block_size")
                     if getattr(args, key) is not None}
        config = GPTConfig.preset(args.profile, **overrides)
        device_info = torch.device(args.device)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    if device_info.type not in ("cpu", "cuda") or (device_info.type == "cpu" and device_info.index is not None):
        parser.error("Expected cpu, cuda or cuda:N")
    if args.sequence_length > config.block_size:
        parser.error("Sequence length must not exceed block_size")
    cuda = device_info.type == "cuda"
    device = f"cuda:{device_info.index or 0}" if cuda else "cpu"
    if args.cuda_graph and (not cuda or args.replay or args.trace):
        parser.error("--cuda-graph needs CUDA and cannot be combined with --replay or --trace")
    if args.tune and (not cuda or args.warmup < 2 + args.cuda_graph or args.check_only):
        parser.error("--tune requires two warmups plus one for CUDA graph capture when enabled")
    if not cuda and args.precision != "float32":
        parser.error("Mixed precision requires a CUDA device")
    if cuda:
        index = device_info.index or 0
        if index >= min(lt.cuda.device_count(), torch.cuda.device_count()):
            parser.error("The selected CUDA device is unavailable in one or both runtimes")
        torch.cuda.set_device(device)
        # Match LiteTorch's FP32 accumulation in every precision mode.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    build = lt.build_info()
    torch.set_num_threads(build["threads"])
    revision, dirty = source_version()
    metadata = dict(timestamp=datetime.now(timezone.utc).isoformat(), revision=revision, dirty=dirty,
                    profile=args.profile, model=asdict(config), device=device, precision=args.precision,
                    device_name=lt.cuda.get_device_name(device) if cuda else cpu_name(),
                    platform=platform.platform(), python=platform.python_version(),
                    torch=str(torch.__version__), build=build, seed=args.seed, lr=args.lr,
                    batch_size=args.batch_size, sequence_length=args.sequence_length,
                    warmup=args.warmup, repeats=args.repeats, optimizer="sgd",
                    torch_attention=args.torch_attention, torch_sgd=args.torch_sgd,
                    torch_threads=torch.get_num_threads(),
                    native_autograd=lt.autograd.engine.native_enabled, replay=args.replay)
    pair = TrainingPair(config, device=device, precision=args.precision, seed=args.seed, lr=args.lr,
                        batch_size=args.batch_size, sequence_length=args.sequence_length,
                        torch_attention=args.torch_attention, torch_sgd=args.torch_sgd)
    print(json.dumps(metadata), flush=True)
    if args.replay:
        pair.forward = lt.compile(pair.model)
        # Keep capture out of steady-state samples even for zero warmups.
        # CUDA uses the same loss-only signature for verification and timing.
        if cuda:
            lt.cuda.synchronize(device)
        start = time.perf_counter_ns()
        with (lt.autocast(args.precision) if args.precision != "float32" else nullcontext()):
            signatures = ([dict(targets=pair.candidate_inputs[1])] if cuda
                          else [dict(return_hidden=True), dict(return_hidden=False)])
            for kwargs in signatures:
                pair.forward(pair.candidate_inputs[0], **kwargs)
                if pair.forward.plan is None:
                    raise RuntimeError("GPT capture fell back to eager execution")
        if cuda:
            lt.cuda.synchronize(device)
        metadata["capture_ms"] = (time.perf_counter_ns() - start) * 1e-6
        metadata["forward_ops"] = len(pair.forward.plan.nodes)
    if args.cuda_graph:
        pair.graph_step = lt.cuda.GPTStep(pair.model, precision=args.precision, lr=args.lr)
    with (lt.autograd.profile() if args.trace else nullcontext()) as traces:
        verification = {"first_step": pair.verify_step()}
    if args.trace:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        args.trace.write_text(json.dumps(dict(metadata=metadata, backward=traces[0]),
                                        indent=2, allow_nan=False) + "\n")
    results = {}
    if not args.check_only:
        if args.tune:
            if pair.graph_step:
                pair.graph_step.clear()
            metadata["gemm_plans"] = lt.cuda.autotune_gemm(pair.candidate_step)
            for _ in range(2):
                pair.reference_step()
        results = measure(pair, device, args.warmup - 2 * args.tune, args.repeats,
                          args.batch_size * args.sequence_length)
        verification["after_timing"] = pair.verify_step()
        for name, stats in results.items():
            line = (f"{name:<10} {stats['median_ms']:9.3f} ms  "
                    f"{stats['tokens_per_second']:10.1f} tokens/s")
            if stats["allocator"] is not None:
                line += f"  {stats['allocator']['peak_bytes'] / (1 << 20):.2f} MiB peak allocated"
            print(line)
    if args.cuda_graph:
        metadata["cuda_graph"] = pair.graph_step.stats()
        expected = 1 if args.check_only else args.warmup + args.repeats + 2 - 2 * args.tune
        if metadata["cuda_graph"]["replays"] != expected:
            raise AssertionError("Missing CUDA graph replay")
    if args.replay:
        info = pair.forward.cache_info()
        if info.fallbacks or info.hits != (1 if args.check_only else args.warmup + args.repeats + 2):
            raise AssertionError(f"Replay did not reuse the captured programs: {info}")
        metadata["replay_hits"] = info.hits
    print(json.dumps(verification, allow_nan=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(metadata=metadata, verification=verification, benchmarks=results)
        args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
