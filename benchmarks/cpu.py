"""Run from the checkout with python -m benchmarks.cpu."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch
import litetorch as lt
from . import source_version
from .workloads import PROFILES, TrainingPair, check, pair


def cases(profile, seed, validation):
    rng = np.random.default_rng(seed)
    b, t, h = profile.batch, profile.sequence, profile.hidden
    x = pair(rng.standard_normal((b, t, h)))
    y = pair(rng.standard_normal((b, t, h)))
    bias = pair(rng.standard_normal(h))
    weight = pair(rng.standard_normal((4*h, h)) / np.sqrt(h))
    grad = pair(rng.standard_normal((b, t, 4*h)))
    for name, op in [
        ("add", lambda i: x[i] + y[i]),
        ("add_bias", lambda i: x[i] + bias[i]),
        ("add_transposed", lambda i: x[i].transpose(1, 2) + y[i].transpose(1, 2)),
        ("sum_last", lambda i: x[i].sum(-1)),
        ("tanh", lambda i: x[i].tanh()),
        ("softmax", lambda i: x[i].softmax(-1)),
        ("gemm_nt", lambda i: x[i] @ weight[i].transpose(0, 1)),
        ("gemm_dx", lambda i: grad[i] @ weight[i]),
        ("gemm_dw", lambda i: grad[i].reshape([b*t, 4*h]).transpose(0, 1) @ x[i].reshape([b*t, h])),
    ]:
        atol = 2e-4 if name.startswith("gemm_") else 1e-4 if name == "sum_last" else 2e-6
        validation[name] = dict(max_abs=check(op(0), op(1), atol=atol))
        yield name, lambda index, op=op: lambda: op(index)

    inputs = pair(rng.standard_normal((b, t, h)), True)
    weights = pair(rng.standard_normal((4*h, h)) / np.sqrt(h), True)

    def layer(i):
        def run():
            inputs[i].grad = weights[i].grad = None
            out = inputs[i] @ weights[i].transpose(0, 1)
            out.backward(grad[i])
        return run

    for i in range(2):
        layer(i)()
    validation["linear_fwd_bwd"] = dict(
        dx_max_abs=check(inputs[0].grad, inputs[1].grad, atol=1e-4),
        dw_max_abs=check(weights[0].grad, weights[1].grad, atol=2e-4))
    yield "linear_fwd_bwd", layer

    def chain(i):
        data = lt if i == 0 else torch
        a = data.ones([64], requires_grad=True)
        g = data.ones([64])
        result = a
        for _ in range(32):
            result = result + g
        def run():
            result.backward(g, retain_graph=True)
            return a.grad
        return run

    validation["backward_32_add"] = dict(max_abs=check(chain(0)(), chain(1)()))
    yield "backward_32_add", chain
    # Keep construction out of the measured region. Eight nonlinear branches
    # depend on one activation and one shared weight. Vary their upstream seeds.
    vector = pair(rng.normal(size=64), True)
    shared = pair(rng.normal(size=64), True)
    seeds = [pair(rng.normal(size=64)) for _ in range(8)]

    def fanout(i):
        a, w = vector[i], shared[i]
        a.grad = w.grad = None
        hidden = a.tanh()
        roots = tuple((hidden * w).tanh() for _ in seeds)
        gradients = tuple(s[i] for s in seeds)
        run_backward = lt.backward if i == 0 else torch.autograd.backward
        return lambda: run_backward(roots, gradients, retain_graph=True)

    for i in range(2):
        fanout(i)()
    validation["backward_shared_8"] = dict(
        dx_max_abs=check(vector[0].grad, vector[1].grad),
        dw_max_abs=check(shared[0].grad, shared[1].grad))
    yield "backward_shared_8", fanout

    train = TrainingPair(profile, rng)
    validation["first_step"] = train.verify_step()
    yield "mlp_sgd_step", lambda i: lambda: train.step(i)
    validation["after_timing"] = train.verify_step()


def benchmark(prepare, warmup, repeats):
    samples = [[], []]
    for trial in range(warmup + repeats):
        for i in ([0, 1] if trial % 2 == 0 else [1, 0]):
            fn = prepare(i)
            measure_memory = i == 0 and trial == warmup
            if measure_memory:
                lt.reset_peak_memory_stats()
                before = lt.memory_stats()
            start = time.perf_counter_ns()
            result = fn()
            elapsed = time.perf_counter_ns() - start
            if measure_memory:
                after = lt.memory_stats()
                memory = dict(peak_delta_bytes=after["peak_bytes"] - before["active_bytes"],
                              allocations=after["allocations"] - before["allocations"],
                              reuses=after["reuses"] - before["reuses"])
            del result, fn
            if trial >= warmup:
                samples[i].append(elapsed / 1000)
    results = {name: {"median_us": float(np.median(row)), "p90_us": float(np.percentile(row, 90)),
                   "samples_us": row}
            for name, row in zip(("litetorch", "pytorch"), samples)}

    results["litetorch"]["allocator"] = memory
    return results


def cpu_name():
    if platform.system() == "Darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def add_rates(name, result, profile):
    tokens = profile.batch * profile.sequence
    for row in result.values():
        seconds = row["median_us"] * 1e-6
        if name.startswith("gemm_") or name == "linear_fwd_bwd":
            flops = 2 * tokens * profile.hidden * (4 * profile.hidden)
            row["gflops"] = (3 if name == "linear_fwd_bwd" else 1) * flops / seconds / 1e9
        elif name == "mlp_sgd_step":
            row["tokens_per_second"] = tokens / seconds
        elif name in ("add", "add_transposed"):
            row["logical_gb_per_second"] = 3 * tokens * profile.hidden * 4 / seconds / 1e9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="small")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("Expected warmup >= 0 and repeats >= 1")
    build = lt.build_info()
    torch.set_num_threads(build["threads"])
    profile = PROFILES[args.profile]
    revision, dirty = source_version()
    metadata = dict(timestamp=datetime.now(timezone.utc).isoformat(), profile=args.profile, **vars(profile), device="cpu", dtype="float32",
                    python=platform.python_version(), platform=platform.platform(),
                    cpu=cpu_name(), logical_cpus=os.cpu_count(), torch=str(torch.__version__),
                    build=build, revision=revision, dirty=dirty, seed=args.seed,
                    torch_threads=torch.get_num_threads(), numpy=np.__version__,
                    native_autograd=lt.autograd.engine.native_enabled,
                    autograd_parallel=os.getenv("CT_AUTOGRAD_PARALLEL") == "1",
                    warmup=args.warmup, repeats=args.repeats)
    print(json.dumps(metadata))
    rows, validation = {}, {}
    print(f"{'workload':<21}{'LiteTorch (us)':>16}{'PyTorch (us)':>16}")
    for name, prepare in cases(profile, args.seed, validation):
        result = benchmark(prepare, args.warmup, args.repeats)
        add_rates(name, result, profile)
        rows[name] = result
        print(f"{name:<21}{result['litetorch']['median_us']:16.2f}{result['pytorch']['median_us']:16.2f}")
    print("Final training check", json.dumps(validation["after_timing"]))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(metadata=metadata, validation=validation, benchmarks=rows)
        args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
