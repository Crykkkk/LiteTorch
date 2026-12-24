"""Combine independent CPU runs with the same metadata into a Markdown table."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np


def report(runs):
    def config(run):
        return {k: v for k, v in run["metadata"].items() if k != "timestamp"}

    first = runs[0]
    if any(config(r) != config(first) or r["benchmarks"].keys() != first["benchmarks"].keys()
           for r in runs):
        raise ValueError("Only combine runs with matching metadata and cases")
    meta = first["metadata"]
    print(f'{meta["cpu"]} · {meta["profile"]} · {meta["dtype"]} · '
          f'{len(runs)} × {meta["repeats"]} samples · PyTorch {meta["torch"]}')
    print()
    print("| Workload | LiteTorch p50 / p90 (µs) | PyTorch p50 / p90 (µs) | Relative throughput |")
    print("|---|---:|---:|---:|")
    for name in first["benchmarks"]:
        rows = []
        for library in ("litetorch", "pytorch"):
            samples = [x for run in runs for x in run["benchmarks"][name][library]["samples_us"]]
            if len(samples) != meta["repeats"] * len(runs) or not all(x > 0 for x in samples):
                raise ValueError(f"Invalid timing samples for {name}")
            rows.append((median(samples), np.percentile(samples, 90)))
        (a, ap), (b, bp) = rows
        print(f"| {name} | {a:.2f} / {ap:.2f} | {b:.2f} / {bp:.2f} | {b/a:.1%} |")
    print()
    for key in ("loss_max_abs", "gradient_max_abs", "parameter_max_abs"):
        worst = max(r["validation"]["after_timing"][key] for r in runs)
        print(f"- {key} = {worst:.4g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    report([json.loads(path.read_text()) for path in parser.parse_args().inputs])
