"""Isolate the vocabulary dimension in the LM-head input gradient."""
import json
import numpy as np

import litetorch as lt
from clownpiece import tensor_impl as cp


def run():
    measurements = {}
    lt.cuda.manual_seed(2026)
    for dtype in (lt.float16, lt.bfloat16, lt.float32):
        # Use identical data and leading dimensions. Zero padding makes
        # both contractions mathematically equal. Packing time is excluded.
        opts = dict(device="cuda", dtype=dtype)
        grad = lt.zeros([1024, 50304], **opts)
        table = lt.zeros([50304, 768], **opts)
        grad[:, :50257].copy_(lt.randn([1024, 50257], **opts))
        table[:50257, :].copy_(lt.randn([50257, 768], **opts))
        for k in (50257, 50304):
            left, right = grad[:, :k], table[:k, :]
            native, blas = cp.cuda_time_gemm(left._impl, right._impl, 5, 21, 3)
            measurements[f"{dtype}-{k}"] = dict(native_us=native, cublas_us=blas)
            print(dtype, k, round(np.median(native)), round(np.median(blas)), flush=True)
    return measurements


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    with lt.no_grad():
        parser.parse_args().output.write_text(json.dumps(run(), allow_nan=False) + "\n")
