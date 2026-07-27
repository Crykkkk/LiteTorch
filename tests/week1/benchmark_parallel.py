import argparse
import csv
import os
import platform
import statistics
import sys
import time
from pathlib import Path

self_path = Path(__file__).resolve().parent
repo_root = self_path.parents[1]
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(self_path))

import tensor_impl as cp

cp.Tensor = cp.TensorBaseImpl


def timed(fn, repeats, warmup):
    for _ in range(warmup):
        fn()

    samples = []
    checksum = 0.0
    for _ in range(repeats):
        start = time.perf_counter()
        checksum = fn()
        samples.append(time.perf_counter() - start)

    return samples, checksum


def bench_elementwise(size, repeats, warmup):
    x = cp.ones((size,))

    def run():
        y = x * 2.0 + 3.0
        return y[0].item() + y[size - 1].item()

    return timed(run, repeats, warmup)


def bench_matmul(size, repeats, warmup):
    a = cp.ones((size, size))
    b = cp.ones((size, size))

    def run():
        c = a @ b
        return c[0, 0].item() + c[size - 1, size - 1].item()

    return timed(run, repeats, warmup)


def write_rows(path, rows, append):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append and path.exists() else "w"
    with path.open(mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if mode == "w":
            writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True)
    parser.add_argument("--output", default="docs/week1/parallel_results.csv")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--element-sizes", default="10000,100000,1000000,3000000")
    parser.add_argument("--matmul-sizes", default="32,64,96,128")
    args = parser.parse_args()

    rows = []
    threads = os.getenv("CT_NUM_THREADS", "")
    build_backend = os.getenv("CT_PARALLEL_BACKEND", "seq")
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    for size in [int(x) for x in args.element_sizes.split(",") if x]:
        samples, checksum = bench_elementwise(size, args.repeats, args.warmup)
        rows.append({
            "timestamp": timestamp,
            "backend": args.backend,
            "build_backend": build_backend,
            "threads": threads,
            "workload": "elementwise",
            "size": size,
            "repeat_count": args.repeats,
            "median_seconds": f"{statistics.median(samples):.9f}",
            "min_seconds": f"{min(samples):.9f}",
            "max_seconds": f"{max(samples):.9f}",
            "checksum": f"{checksum:.6f}",
            "python": platform.python_version(),
            "machine": platform.machine(),
        })

    for size in [int(x) for x in args.matmul_sizes.split(",") if x]:
        samples, checksum = bench_matmul(size, args.repeats, args.warmup)
        rows.append({
            "timestamp": timestamp,
            "backend": args.backend,
            "build_backend": build_backend,
            "threads": threads,
            "workload": "matmul",
            "size": size,
            "repeat_count": args.repeats,
            "median_seconds": f"{statistics.median(samples):.9f}",
            "min_seconds": f"{min(samples):.9f}",
            "max_seconds": f"{max(samples):.9f}",
            "checksum": f"{checksum:.6f}",
            "python": platform.python_version(),
            "machine": platform.machine(),
        })

    write_rows(Path(args.output), rows, args.append)
    for row in rows:
        print(
            f"{row['backend']:>6} {row['workload']:>11} size={row['size']:<8} "
            f"median={row['median_seconds']} checksum={row['checksum']}"
        )


if __name__ == "__main__":
    main()
