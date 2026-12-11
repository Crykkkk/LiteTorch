"""Run one isolated GPT-2 training configuration. See docs/GEMM_ABLATION.md."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

import litetorch as lt
from clownpiece.autograd.flash import use_flash
from . import source_version
from .gpt import GPT, GPTConfig, TorchGPT, match_parameters


def workload(backend, precision, mode, seed, cuda_graph=False, fuse_sgd=True):
    config = GPTConfig.preset("gpt2")
    ids = np.random.default_rng(seed).integers(config.vocab_size, size=(1, 1025))
    x, y = (np.ascontiguousarray(s) for s in (ids[:, :-1], ids[:, 1:]))
    mixed = precision != "float32"
    if backend == "torch":
        model = TorchGPT(config).cuda()
        for block in model.blocks:
            block.attn.use_sdpa = True
        match_parameters(GPT(config, seed=seed), model)
        opt = torch.optim.SGD(model.parameters(), lr=3e-4, fused=True)
        x, y = torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda()

        def objective(x, y):
            scores = model(x)
            return F.cross_entropy(scores.flatten(0, 1).float(), y.flatten())

        fn = (objective if mode == "eager" else
              torch.compile(objective, mode=mode, dynamic=False, fullgraph=True))

        def step(mark):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=getattr(torch, precision), enabled=mixed):
                loss = fn(x, y)
            if mark:
                mark()
            loss.backward()
            if mark:
                mark()
            opt.step()
            return loss
    else:
        model = GPT(config, seed=seed, device="cuda")
        opt = lt.optim.SGD(model.parameters(), lr=3e-4)
        x, y = lt.from_numpy(x, device="cuda"), lt.from_numpy(y, device="cuda")

        replay = lt.cuda.GPTStep(model, precision=precision, lr=3e-4, fuse_sgd=fuse_sgd) if cuda_graph else None

        def step(mark):
            if replay:
                return replay(x, y)
            opt.zero_grad()
            with lt.autocast(precision if mixed else "float16", enabled=mixed):
                loss = model(x, targets=y)
            if mark:
                mark()
            loss.backward(retain_graph=False)
            if mark:
                mark()
            opt.step()
            return loss

        step.graph = replay
    return model, step


def snapshot(model, loss):
    # Keep diagnostic transfers out of the synchronized timing loop.
    sample = []
    for p in model.parameters():
        for x in (p.grad, p):
            if isinstance(x, torch.Tensor):
                arr = x.detach().flatten()
                values = arr[::max(1, arr.numel() // 256)][:256].cpu().numpy()
            else:
                arr = x.numpy().reshape(-1)
                values = arr[::max(1, arr.size // 256)][:256].copy()
            sample.append(values)
    data = np.concatenate(sample)
    if not np.isfinite(data).all() or not np.isfinite(loss.item()):
        raise ValueError("Nonfinite training values")
    return loss.item(), data


def run(args):
    pytorch = args.backend == "torch"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = args.relaxed and args.precision == "float32"
    if not args.relaxed:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    sync = torch.cuda.synchronize if pytorch else lt.cuda.synchronize
    context = nullcontext() if pytorch else lt.cuda.matmul_backend(args.backend)
    with context:
        model, step = workload(args.backend, args.precision, args.mode, args.seed,
                               args.cuda_graph, not args.no_fuse_sgd)
        sync()
        start = perf_counter()
        loss = step(None)
        sync()
        first_ms = 1000 * (perf_counter() - start)
        print("first step ms", first_ms, flush=True)
        first_loss, first = snapshot(model, loss)
        del loss
        plans, tuning_ms = [], 0.0
        if args.tune:
            if args.cuda_graph:
                step.graph.clear()
            start = perf_counter()
            plans = lt.cuda.autotune_gemm(lambda: step(None))
            sync()
            tuning_ms = 1000 * (perf_counter() - start)
        for _ in range(args.warmup - 2 * args.tune):
            step(None)
        sync()
        (torch.cuda.reset_peak_memory_stats if pytorch else lt.cuda.reset_peak_memory_stats)()
        times, submitted = [], []
        before = None if pytorch else lt.cuda.memory_stats()
        for _ in range(args.repeats):
            start = perf_counter()
            loss = step(None)
            submitted.append((perf_counter() - start) * 1000)
            sync()
            times.append((perf_counter() - start) * 1000)
            del loss
        after = None if pytorch else lt.cuda.memory_stats()
        peak = (torch.cuda.max_memory_allocated() if pytorch else lt.cuda.memory_stats()["peak_bytes"])
        loss = step(None)
        sync()
        last_loss, last = snapshot(model, loss)
        del loss
        np.savez(args.output.with_suffix(".npz"), first=first, last=last)
        # A separate pass avoids perturbing the end-to-end measurements.
        events = [(torch.cuda.Event(enable_timing=True) if pytorch else lt.cuda.Event())
                  for _ in range(4)]
        stages = []
        for _ in range(0 if args.cuda_graph else 12):
            it = iter(events)
            def mark():
                next(it).record()
            mark()
            step(mark)
            mark()
            sync()
            stages.append([a.elapsed_time(b) for a, b in zip(events, events[1:])])
        gemms = []
        graph = None
        if args.cuda_graph:
            graph = step.graph.stats()
            if graph["replays"] != args.warmup + args.repeats + 2 - 2 * args.tune:
                raise AssertionError("Expected a CUDA graph launch for each untuned step")
        elif not pytorch:
            for _ in range(6):
                with lt.cuda.gemm_trace() as rows:
                    step(None)
                def expect_blas(row):
                    return args.backend == "cublas" or (args.backend == "hybrid" and
                        (args.precision == "float32" or all(dim % 8 == 0 for dim in row[:3])))
                if not rows or any(bool(row[5]) != expect_blas(row) for row in rows):
                    raise AssertionError("Incorrect GEMM backend in trace")
                gemms.append(rows)
        else:
            # Dispatch evidence for the reference, outside all timing intervals.
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                step(None)
                sync()
            attention = [op.key for op in prof.key_averages() if "attention" in op.key]
    execution = None if pytorch else dict(
        flash=use_flash(args.precision, 64, 0),
        fused_norm=os.getenv("LT_FUSED_NORM") != "0",
        vocab_loss=os.getenv("LT_VOCAB_LOSS") != "0")
    report = dict(execution=execution, tf32=args.backend == "tf32" or torch.backends.cuda.matmul.allow_tf32,
                  graph=graph, submit_ms=submitted, allocator_before=before, allocator_after=after,
                  gemm_plans=plans, tuning_warmup_ms=tuning_ms,
                  fp16_reduction=str(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
                  bf16_reduction=str(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
                  gemm_traces=gemms, attention=attention if pytorch else None, revision=source_version()[0], torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), config=vars(args) | {"output": str(args.output)},
                  first_ms=first_ms, first_loss=first_loss, last_loss=last_loss,
                  peak_bytes=peak, samples_ms=times, p50_ms=float(np.median(times)),
                  p90_ms=float(np.percentile(times, 90)), stages_ms=stages,
                  stage_names=["zero_forward_loss", "backward", "update"])
    print("p50, p90, stages", report["p50_ms"], report["p90_ms"], np.median(stages, axis=0) if stages else graph)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["torch", "native", "tf32", "native-split", "cublas", "hybrid"], required=True)
    parser.add_argument("--precision", choices=["float32", "float16", "bfloat16"], required=True)
    parser.add_argument("--mode", choices=["eager", "default", "reduce-overhead",
                                         "max-autotune-no-cudagraphs"], default="eager")
    parser.add_argument("--relaxed", action="store_true", help="Allow TF32 for FP32, or keep default low precision reductions")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cuda-graph", action="store_true", help="Replay the entire SGD step")
    parser.add_argument("--no-fuse-sgd", action="store_true", help="Separate gradient casts from SGD")
    parser.add_argument("--tune", action="store_true", help="Use two warmup steps for native GEMM search")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.backend != "torch" and (args.mode != "eager" or args.relaxed):
        parser.error("Compilation and default-precision reductions apply only to PyTorch")
    if args.cuda_graph and (args.backend != "native" or (args.tune and args.warmup < 3)):
        parser.error("CUDA Graph needs native and one post-tuning warmup")
    if args.no_fuse_sgd and not args.cuda_graph:
        parser.error("--no-fuse-sgd requires --cuda-graph")
    if args.tune and (args.backend != "native" or args.warmup < 2):
        parser.error("--tune requires native with at least two warmup steps")
    if args.backend == "tf32" and args.precision != "float32":
        parser.error("--backend tf32 requires float32")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("Invalid timing counts")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args)
