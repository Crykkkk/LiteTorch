"""GPT projection GEMMs and packed causal attention against cuBLAS and PyTorch."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import litetorch as lt
from clownpiece import tensor_impl as cp
from clownpiece.autograd.flash import flash_attention
from . import source_version


def projections(dtype, repeats, tune=False):
    opts = dict(device="cuda", dtype=dtype)
    for hidden, out in [(768, 2304), (768, 768), (768, 3072), (3072, 768),
                        (768, 50257), (768, 50304)]:
        x = lt.randn([1024, hidden], **opts)
        w = lt.randn([out, hidden], **opts)
        dy = lt.randn([1024, (out + 63) // 64 * 64], **opts)[:, :out]
        for label, a, b in (("nt", x, w.transpose(0, 1)), ("dx", dy, w),
                            ("dw", dy.transpose(0, 1), x)):
            if tune:
                lt.cuda.autotune_gemm(lambda: a @ b)
            native, blas = cp.cuda_time_gemm(a._impl, b._impl, 5, repeats, 3 if out > 4096 else 10)
            yield f"{hidden}x{out}-{label}", dict(native=native, cublas=blas)


def attention(dtype, length, dim, repeats):
    rng = np.random.default_rng(2026)
    inputs = rng.standard_normal((1, length, 3, 768 // dim, dim), dtype=np.float32)
    dy = rng.standard_normal((1, length, 768 // dim, dim), dtype=np.float32)
    x = lt.from_numpy(inputs, device="cuda").to(dtype=dtype)
    x = lt.Tensor(x, requires_grad=True)
    grad = lt.from_numpy(dy, device="cuda").to(dtype=dtype)
    y = torch.tensor(inputs, device="cuda", dtype=getattr(torch, dtype), requires_grad=True)
    g = torch.tensor(dy, device="cuda", dtype=y.dtype)

    def native():
        x.grad = None
        return flash_attention(x)

    def sdpa():
        y.grad = None
        q, k, v = y.transpose(1, 3).unbind(2)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()

    def measure(fn, upstream, event):
        samples = []
        for i in range(8 + repeats):
            begin, middle, end = event(), event(), event()
            begin.record()
            out = fn()
            middle.record()
            out.backward(upstream, retain_graph=False)
            end.record()
            end.synchronize()
            if i >= 8:
                samples.append([1000 * e.elapsed_time(f) for e, f in
                                ((begin, middle), (middle, end), (begin, end))])
        return samples, out

    a, out = measure(native, grad, lt.cuda.Event)
    b, ref = measure(sdpa, g, lambda: torch.cuda.Event(enable_timing=True))
    errors = []
    with lt.no_grad():
        for actual, expected in ((out, ref), (x.grad, y.grad)):
            ours = actual.to(dtype=lt.float32).numpy()
            theirs = expected.detach().float().cpu().numpy()
            rel = float(np.linalg.norm(ours - theirs) / np.linalg.norm(theirs))
            if not rel < {lt.float32: 1e-5, lt.float16: 0.004, lt.bfloat16: 0.026}[dtype]:
                raise ValueError(f"SDPA relative L2 mismatch: {rel}")
            errors.append(rel)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        sdpa().backward(g)
    ops = [entry.key for entry in prof.key_averages() if "attention" in entry.key]
    return dict(native=a, sdpa=b, sdpa_ops=ops, relative_l2=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--repeats", type=int, default=31)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    lt.cuda.manual_seed(2026)
    results = {}
    for dtype in (lt.float32, lt.float16, lt.bfloat16):
        with lt.no_grad():
            gemm = dict(projections(dtype, args.repeats, args.tune))
        attn = {f"{length}x{dim}": attention(dtype, length, dim, args.repeats)
                for length, dim in [(257, 64), (1024, 64), (2048, 64), (1024, 128)]
                if dtype != lt.float32 or dim == 64}
        results[dtype] = dict(gemm=gemm, attention=attn)
        for shape, row in attn.items():
            print(dtype, shape, *(np.round(np.median(row[k], axis=0), 2) for k in ("native", "sdpa")))
    report = dict(gemm_plans=lt.cuda.gemm_plans(), revision=source_version()[0], device=lt.cuda.get_device_name(), torch=str(torch.__version__),
                  unit="us", attention_columns=["forward", "backward", "total"], results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
