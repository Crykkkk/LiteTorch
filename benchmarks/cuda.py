"""Batch CUDA parity checks and same-device timings. Run as python -m benchmarks.cuda."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch

import litetorch as lt
from clownpiece import tensor_impl
from .workloads import PROFILES, Profile, TrainingPair, pair


CUDA_PROFILES = {**PROFILES, "projection": Profile(4, 256, 768)}
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
# Absolute floor and relative tolerance for unit-scale inputs. Record raw
# errors as well so a loose tolerance cannot masquerade as exact agreement.
TOLERANCES = {"float32": (3e-5, 3e-4), "float16": (2e-3, 5e-3), "bfloat16": (1.6e-2, 4e-2)}


def compare(actual, expected, precision, *, scale=1.0):
    if tuple(actual.shape) != tuple(expected.shape) or not actual.is_cuda or not expected.is_cuda:
        raise AssertionError(f"Expected matching CUDA shapes, got {actual.shape} and {expected.shape}")
    if actual.device != str(expected.device) or getattr(torch, actual.dtype) != expected.dtype:
        raise AssertionError(f"Device or dtype mismatch for {actual.device}, {actual.dtype}")
    with lt.no_grad():
        a = np.asarray(actual.cpu().tolist(), dtype=np.float32).reshape(actual.shape)
    b = expected.detach().float().cpu().numpy()
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise AssertionError("Non-finite result")
    atol, rtol = TOLERANCES[precision]
    delta = np.abs(a.astype(np.float64) - b)
    reference_norm = float(np.sqrt(np.sum(np.square(b, dtype=np.float64))))
    error_norm = float(np.sqrt(np.sum(delta * delta)))
    np.testing.assert_allclose(a, b, atol=atol * scale, rtol=rtol, equal_nan=False)
    # Elementwise absolute floors alone can accept all-zero model gradients.
    if reference_norm and error_norm > max(1e-7, 3 * rtol * reference_norm):
        raise AssertionError(f"Relative L2 error {error_norm / reference_norm:.5g} exceeds {3 * rtol:.5g}")
    return dict(max_abs=float(delta.max(initial=0)), l2_abs=error_norm,
                relative_l2=error_norm / reference_norm if reference_norm else None,
                atol=atol * scale, rtol=rtol, relative_l2_limit=3 * rtol)


def inputs(data, device, dtype, grad=False):
    host, ref = pair(data)
    a = host.to(device, dtype=dtype, non_blocking=True).requires_grad_(grad)
    b = ref.to(device=device, dtype=DTYPES[dtype]).requires_grad_(grad)
    return a, b


def transfer_checks(device, dtype):
    before = lt.cuda.memory_stats(device)["active_bytes"]
    host = lt.Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)
    x = host.transpose(0, 1).to(device, dtype=dtype, non_blocking=True)
    with lt.no_grad():
        host[0, 0] = 9.0
    if x.tolist() != [[1, 4], [2, 5], [3, 6]]:
        raise AssertionError("H2D did not preserve the staged view")
    x.sum().backward()
    if host.grad.device != "cpu" or host.grad.tolist() != [[1.0] * 3] * 2:
        raise AssertionError("Gradient did not return to the CPU source")
    view = x[1:, :].transpose(0, 1)
    del x
    lt.cuda.empty_cache(device)
    if view.tolist() != [[2, 3], [5, 6]]:
        raise AssertionError("Live view lost its backing storage")
    del view, host
    gc.collect()
    lt.cuda.synchronize(device)
    after = lt.cuda.memory_stats(device)["active_bytes"]
    if before != after:
        raise AssertionError(f"Live allocator bytes changed from {before} to {after}")
    return dict(active_before=before, active_after=after)


def summarize(samples):
    return dict(p50_us=float(np.median(samples)), p90_us=float(np.percentile(samples, 90)),
                samples_us=samples)


def measure(functions, args, *, flops=0, logical_bytes=0, tokens=0):
    if args.check_only:
        return {}
    names = list(functions)
    times = {name: ([], []) for name in names}
    memory = {}
    events = {}
    for name in names:
        factory = (lambda: torch.cuda.Event(enable_timing=True)) if name == "pytorch" else (
            lambda: lt.cuda.Event(args.device))
        start, end = factory(), factory()
        start.record()
        end.record()
        end.synchronize()
        events[name] = start, end

    for trial in range(args.warmup + args.repeats):
        rotation = trial % len(names)
        for name in names[rotation:] + names[:rotation]:
            fn = functions[name]
            pytorch = name == "pytorch"
            start, end = events[name]
            if trial == args.warmup:
                if pytorch:
                    torch.cuda.reset_peak_memory_stats(args.device)
                    before = torch.cuda.memory_allocated(args.device)
                else:
                    lt.cuda.reset_peak_memory_stats(args.device)
                    before = lt.cuda.memory_stats(args.device)
            t0 = time.perf_counter_ns()
            start.record()
            for _ in range(args.inner):
                fn()
            end.record()
            end.synchronize()
            wall = (time.perf_counter_ns() - t0) / (1000 * args.inner)
            if trial >= args.warmup:
                times[name][0].append(start.elapsed_time(end) * 1000 / args.inner)
                times[name][1].append(wall)
            if trial == args.warmup:
                if pytorch:
                    peak = torch.cuda.max_memory_allocated(args.device)
                    memory[name] = dict(peak_bytes=peak, peak_delta_bytes=peak - before)
                else:
                    after = lt.cuda.memory_stats(args.device)
                    memory[name] = dict(peak_bytes=after["peak_bytes"],
                                        peak_delta_bytes=after["peak_bytes"] - before["active_bytes"],
                                        allocations=after["allocations"] - before["allocations"],
                                        reuses=after["reuses"] - before["reuses"])
    results = {}
    for name, (event, wall) in times.items():
        row = dict(event=summarize(event), synchronized_wall=summarize(wall), allocator=memory[name])
        elapsed = row["event"]["p50_us"]
        if flops and elapsed > 0:
            row["tflops"] = flops / (elapsed * 1e6)
        if logical_bytes and elapsed > 0:
            row["logical_gb_per_second"] = logical_bytes / (elapsed * 1000)
        if tokens:
            row["mlp_tokens_per_second"] = tokens * 1e6 / row["synchronized_wall"]["p50_us"]
        results[name] = row
    return results


def index_pair(data, device):
    return (lt.Tensor(data.tolist(), dtype="int64", device=device),
            torch.as_tensor(data, dtype=torch.int64, device=device))


def operator_cases(profile, rng, device, dtype):
    rows, hidden = profile.batch * profile.sequence, profile.hidden
    x = inputs(rng.standard_normal((rows, hidden)), device, dtype)
    y = inputs(rng.standard_normal((rows, hidden)), device, dtype)
    bias = inputs(rng.standard_normal(hidden), device, dtype)
    size = x[0].nbytes
    for name, op, volume in (
        ("add", lambda i: x[i] + y[i], 3 * size),
        ("add_bias", lambda i: x[i] + bias[i], 2 * size + bias[0].nbytes),
        ("strided_add", lambda i: x[i][:, 1::2] + y[i][:, 1::2], 3 * size // 2),
        ("transpose_copy", lambda i: x[i].transpose(0, 1).contiguous(), 2 * size),
        ("tanh", lambda i: x[i].tanh(), 2 * size),
        ("sum_last", lambda i: x[i].sum(-1), size + size // hidden),
        ("sum_columns", lambda i: x[i].sum(0), size + size // rows),
        ("softmax", lambda i: x[i].softmax(-1), 2 * size),
    ):
        fns = {"litetorch": lambda op=op: op(0), "pytorch": lambda op=op: op(1)}
        scale = np.sqrt(hidden if name == "sum_last" else rows) if name.startswith("sum_") else 1
        yield name, fns, dict(logical_bytes=volume), float(scale), None

    # Time the checked public paths, including compacting device indices.
    ids = index_pair(rng.integers(rows, size=(profile.batch, profile.sequence)), device)
    columns = index_pair(rng.integers(hidden, size=(rows, 1)), device)
    embeddings = (lt.nn.Embedding(rows, hidden).to(device, dtype=dtype),
                  torch.nn.Embedding.from_pretrained(x[1], freeze=True))
    with lt.no_grad():
        embeddings[0].weight.copy_(x[0])
        embeddings[0].weight.requires_grad_(False)
    for name, op in (
        ("embedding", lambda i, layers=embeddings, tokens=ids: layers[i](tokens[i])),
        ("gather_last", lambda i, idx=columns: x[i].gather(-1, idx[i])),
    ):
        yield name, {"litetorch": lambda op=op: op(0), "pytorch": lambda op=op: op(1)}, {}, 1.0, None
    del embeddings, ids, columns

    weights = inputs(rng.standard_normal((4 * hidden, hidden)) / np.sqrt(hidden), device, dtype)
    grad = inputs(rng.standard_normal((rows, 4 * hidden)) / np.sqrt(rows), device, dtype)
    tail_a = inputs(rng.standard_normal((3, 37, 79)), device, dtype)
    tail_b = inputs(rng.standard_normal((1, 113, 79)) / np.sqrt(79), device, dtype)
    for name, a, b in (
        ("gemm_nt", x, tuple(t.transpose(0, 1) for t in weights)),
        ("gemm_dx", grad, weights),
        ("gemm_dw", tuple(t.transpose(0, 1) for t in grad), x),
        ("gemm_tail_broadcast", tail_a, tuple(t.transpose(1, 2) for t in tail_b)),
    ):
        flops = 2 * int(np.prod(a[0].shape)) * b[0].shape[-1]
        fns = {"litetorch": lambda a=a, b=b: a[0] @ b[0],
               "cublas": lambda a=a, b=b: lt.cuda.cublas_matmul(a[0], b[0]),
               "pytorch": lambda a=a, b=b: a[1] @ b[1]}
        yield name, fns, dict(flops=flops), 1.0, (a[0], b[0])


def preallocated_gemm(a, b, args, flops):
    inner = max(args.inner, 10)
    values = tensor_impl.cuda_time_gemm(a._impl, b._impl, args.warmup, args.repeats, inner)
    results = {}
    for name, samples in zip(("litetorch", "cublas"), values):
        row = summarize(samples)
        if row["p50_us"] > 0:
            row["tflops"] = flops / (row["p50_us"] * 1e6)
        row["inner"] = inner
        results[name] = row
    return results


def layout_checks(rng, device, dtype):
    results = {}
    for name, left, right in (
        ("dot", (131,), (131,)),
        ("gemv", (7, 77), (77,)),
        ("vector_matrix", (71,), (2, 71, 91)),
        ("batch_broadcast", (2, 1, 13, 43), (1, 3, 43, 27)),
    ):
        x = inputs(rng.standard_normal(left), device, dtype, grad=True)
        w = inputs(rng.standard_normal(right) / np.sqrt(right[-2] if len(right) > 1 else right[0]),
                   device, dtype, grad=True)
        y = x[0] @ w[0], x[1] @ w[1]
        grad = inputs(rng.standard_normal(y[0].shape), device, dtype)
        for value, g in zip(y, grad):
            value.backward(g)
        results[name] = dict(output=compare(*y, dtype), dx=compare(x[0].grad, x[1].grad, dtype),
                             dw=compare(w[0].grad, w[1].grad, dtype, scale=4.0))
    a = lt.empty([3, 0], device=device, dtype=dtype)
    b = lt.empty([0, 5], device=device, dtype=dtype)
    if (a @ b).tolist() != [[0.0] * 5] * 3:
        raise AssertionError("GEMM with K=0 must clear its output")
    base = lt.Tensor([[1, 2], [3, 4]], device=device, dtype=dtype, requires_grad=False)
    base.copy_(base.transpose(0, 1))
    if base.tolist() != [[1, 3], [2, 4]]:
        raise AssertionError("Aliased transpose copy lost the source values")
    idx = lt.Tensor([[0, 0], [1, 1]], device=device, dtype="int64")
    dst = lt.zeros_like(base)
    dst.scatter_(1, idx, base)
    if dst.tolist() != [[3, 0], [0, 4]]:
        raise AssertionError("Scatter did not preserve last-write ordering")
    # Exercise stride-zero expansion, an offset through a transposed view,
    # and the CPU path under the same mathematical expression.
    host = lt.Tensor(rng.standard_normal((37, 45)).tolist(), requires_grad=False)
    def expression(x):
        y = x[1:36:2, 2:44:3].transpose(0, 1)
        return ((y + y[:1]) * 0.25).tanh().sum(-1)
    actual = expression(host.to(device, dtype=dtype))
    reference = expression(host.to(dtype=dtype))
    atol, rtol = TOLERANCES[dtype]
    np.testing.assert_allclose(actual.tolist(), reference.tolist(), atol=atol * 4, rtol=rtol)
    results["cpu_view_max_abs"] = float(np.max(np.abs(np.array(actual.tolist()) - reference.tolist())))
    return results


def indexing_checks(rng, device, dtype):
    results = {}
    tokens = np.array([[3, 2, 3, 0], [0, 3, 1, 2]], dtype=np.int64)
    ids = index_pair(tokens, device)
    host_ids = lt.Tensor(tokens.tolist(), dtype="int64")
    for width in (37, 128):
        table, ref = inputs(rng.standard_normal((7, width)), device, dtype, grad=True)
        layer = lt.nn.Embedding(7, width).to(device, dtype=dtype)
        with lt.no_grad():
            layer.weight.copy_(table)
        actual = layer(ids[0])
        expected = torch.nn.functional.embedding(ids[1], ref)
        if width == 37:
            grad = inputs(rng.standard_normal(actual.shape), device, dtype)
            actual.backward(grad[0])
            expected.backward(grad[1])
        else:
            actual.sum().backward()
            expected.sum().backward()
        results[f"embedding_{width}"] = dict(
            output=compare(actual, expected, dtype),
            host_index=compare(layer(host_ids), expected, dtype),
            weight_grad=compare(layer.weight.grad, ref.grad, dtype))

    # Smaller non-gather axes, a transposed source and noncontiguous IDs.
    src = inputs(rng.standard_normal((3, 5, 9)), device, dtype, grad=True)
    indices = index_pair(rng.integers(3, size=(2, 3, 4)), device)
    values = [x.transpose(1, 2).gather(-2, idx.transpose(1, 2))
              for x, idx in zip(src, indices)]
    indices[0][0, 0, 0] = 8
    grad = inputs(rng.standard_normal(values[0].shape), device, dtype)
    for y, g in zip(values, grad):
        y.backward(g)
    results["gather"] = dict(output=compare(*values, dtype),
                             dx=compare(src[0].grad, src[1].grad, dtype, scale=2.0))

    logits = inputs(rng.standard_normal((8, 13)), device, dtype, grad=True)
    losses = (lt.nn.CrossEntropyLoss()(logits[0], ids[0].reshape([8])),
              torch.nn.functional.cross_entropy(logits[1].float(), ids[1].reshape(8)))
    for loss in losses:
        loss.backward()
    results["cross_entropy"] = dict(loss=compare(*losses, "float32"),
                                    dx=compare(logits[0].grad, logits[1].grad, dtype))
    return results


def backward_checks(rng, device, dtype):
    results = {}
    for name, fn in (
        ("softmax_strided", lambda x: x.transpose(0, 1).softmax(0)),
        ("max", lambda x: x.max(1)[0]),
        ("variance", lambda x: x.var(1, unbiased=False)),
        ("layer_norm", None),
    ):
        data = inputs(rng.standard_normal((17, 137)), device, dtype, grad=True)
        if name == "layer_norm":
            layers = (lt.nn.LayerNorm(137).to(device, dtype=dtype),
                      torch.nn.LayerNorm(137).to(device=device, dtype=DTYPES[dtype]))
            outputs = [layer(x) for layer, x in zip(layers, data)]
        else:
            outputs = [fn(x) for x in data]
        grad = inputs(rng.standard_normal(outputs[0].shape), device, dtype)
        for y, g in zip(outputs, grad):
            y.backward(g)
        result = dict(output=compare(*outputs, dtype), dx=compare(data[0].grad, data[1].grad, dtype))
        if name == "layer_norm":
            for key, a, b in zip(("dw", "db"), layers[0].parameters(), layers[1].parameters(), strict=True):
                result[key] = compare(a.grad, b.grad, dtype, scale=np.sqrt(17).item())
        results[name] = result
    return results


def train_case(profile, rng, args, dtype):
    train = TrainingPair(profile, rng)
    device = args.device
    train.inputs = tuple(t.to(device) for t in train.inputs)
    train.targets = tuple(t.to(device) for t in train.targets)
    for i, model in enumerate(train.models):
        model.to(device)
        train.params[i] = list(model.parameters())
    train.optimizers = (lt.optim.SGD(train.params[0], lr=0.01),
                        torch.optim.SGD(train.params[1], lr=0.01))

    def step(i):
        opt = train.optimizers[i]
        opt.zero_grad()
        context = nullcontext()
        if dtype != "float32":
            context = lt.autocast(dtype) if i == 0 else torch.autocast("cuda", dtype=DTYPES[dtype])
        with context:
            x = train.inputs[i]
            loss = train.losses[i](train.models[i](x) + x, train.targets[i])
        loss.backward()
        opt.step()
        return loss

    def verify():
        a, b = step(0), step(1)
        metrics = dict(loss=compare(a, b, dtype), loss_value=a.item(), reference_loss=b.item(), parameters=[])
        for p, q in zip(*train.params, strict=True):
            metrics["parameters"].append(dict(shape=list(p.shape), grad=compare(p.grad, q.grad, dtype),
                                              value=compare(p, q, dtype)))
        return metrics

    first = verify()
    timings = measure({"litetorch": lambda: step(0), "pytorch": lambda: step(1)}, args,
                      tokens=profile.batch * profile.sequence)
    return dict(first=first, after_timing=verify()), timings


def run(args, dtype):
    rng = np.random.default_rng(args.seed)
    profile = CUDA_PROFILES[args.profile]
    checks = {"transfer": transfer_checks(args.device, dtype)}
    checks["layouts"] = layout_checks(rng, args.device, dtype)
    timings = {}
    kernels = {}
    for name, fns, rates, scale, operands in operator_cases(profile, rng, args.device, dtype):
        reference = fns["pytorch"]()
        checks[name] = {k: compare(fn(), reference, dtype, scale=scale)
                        for k, fn in fns.items() if k != "pytorch"}
        del reference
        timings[name] = measure(fns, args, **rates)
        if operands is not None:
            checks[name]["layouts"] = [dict(shape=x.shape, stride=x.stride()) for x in operands]
            if not args.check_only and operands[0].dim() == 2:
                kernels[name] = preallocated_gemm(*operands, args, rates["flops"])
        print(dtype, name, {k: round(v["event"]["p50_us"], 3) for k, v in timings[name].items()})
    del fns, operands
    checks["indexing"] = indexing_checks(rng, args.device, dtype)
    checks["backward"] = backward_checks(rng, args.device, dtype)
    checks["mlp_sgd_step"], timings["mlp_sgd_step"] = train_case(profile, rng, args, dtype)
    print(dtype, "mlp_sgd_step", {k: round(v["synchronized_wall"]["p50_us"], 3)
                                 for k, v in timings["mlp_sgd_step"].items()})
    return dict(validation=checks, benchmarks=timings, preallocated_gemm=kernels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--profile", choices=CUDA_PROFILES, default="smoke")
    parser.add_argument("--dtype", choices=[*DTYPES, "all"], default="float32")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--inner", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.device < 0 or args.warmup < 0 or min(args.repeats, args.inner) <= 0:
        parser.error("Expected nonnegative device and warmup, positive repeats and inner")
    if not lt.cuda.is_available() or not torch.cuda.is_available():
        parser.error("A CUDA build of LiteTorch and PyTorch with a visible GPU is required")
    torch.cuda.set_device(args.device)
    args.device = f"cuda:{args.device}"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        root = Path(__file__).resolve().parents[1]
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root))
    except (OSError, subprocess.CalledProcessError):
        revision = dirty = None
    metadata = dict(timestamp=datetime.now(timezone.utc).isoformat(), revision=revision, dirty=dirty,
                    build=lt.build_info(), python=platform.python_version(), torch=str(torch.__version__),
                    torch_cuda=torch.version.cuda, device=args.device, gpu=lt.cuda.get_device_name(args.device),
                    capability=torch.cuda.get_device_capability(args.device), profile=args.profile,
                    shape=vars(CUDA_PROFILES[args.profile]), seed=args.seed, tf32=False,
                    reduced_precision_reduction=False, warmup=args.warmup, repeats=args.repeats,
                    inner=args.inner, check_only=args.check_only)
    print(json.dumps(metadata))
    report = dict(metadata=metadata, results={})
    for dtype in DTYPES if args.dtype == "all" else [args.dtype]:
        report["results"][dtype] = run(args, dtype)
        gc.collect()
        lt.cuda.empty_cache(args.device)
        torch.cuda.empty_cache()
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.output.with_name(args.output.name + ".tmp")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            tmp.replace(args.output)


if __name__ == "__main__":
    main()
