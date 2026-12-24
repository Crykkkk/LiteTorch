"""Recompute the published tables from the checked-in, rounded measurements."""
import json
from pathlib import Path
from statistics import median

import numpy as np


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text())


def summarize_steps(revision):
    data = read(f"{revision}.json")
    print(revision, "p50 / p90 (ms), tokens/s from p50, tokens/s over all steps")
    tokens = data["batch"] * data["sequence"]
    for scenario in data["reference"]:
        rows = [row for row in data["samples"] if row["run"].startswith(scenario)]
        assert len(rows) == (3 if scenario.startswith("bf-") else 1)
        throughputs = []
        for engine in ("litetorch", "pytorch"):
            times = [t for row in rows for t in row[engine + "_us"]]
            assert len(times) == data["repeats"] * len(rows) and min(times) > 0
            p50, p90 = np.percentile(times, [50, 90])
            rate = tokens * 1e6 / p50
            print(f"{scenario:9} {engine:10} {p50/1000:.3f} {p90/1000:.3f} "
                  f"{rate:.0f} {tokens * 1e6 * len(times) / sum(times):.0f}")
            throughputs.append(rate)
        ratios = [median(row["pytorch_us"]) / median(row["litetorch_us"]) for row in rows]
        print(f"  p50 ratio {throughputs[0] / throughputs[1]:.3f}, "
              f"range across processes {min(ratios):.3f}–{max(ratios):.3f}")


def summarize_gemm():
    data = read("projection.json")
    m, k, n = data["shape"]
    flops = 2 * m * n * k
    print("Projection TFLOP/s before / after / cuBLAS, after as a fraction of cuBLAS")
    for row in data["cases"]:
        old, new = row["before_p50_p90"], row["after_p50_p90"]
        times = old["native"][0], new["native"][0], new["cublas"][0]
        rates = " ".join(f"{flops / (ns * 1000):.2f}" for ns in times)
        print(row["dtype"], row["op"], rates, f"{times[2]/times[1]:.1%}")


if __name__ == "__main__":
    for revision in ("d0defad", "aea6092"):
        summarize_steps(revision)
        train = read(f"sustained-{revision}.json")
        s = train["summary"]
        assert s["updates"] * train["batch"] * train["sequence"] == s["tokens"]
        assert np.isclose(s["tokens"] / s["elapsed_s"], s["tokens_per_s"])
        print("Training including validation", round(s["tokens_per_s"]), "tokens/s")
        print("Validation", train["validation"][0], train["validation"][-1])
    summarize_gemm()
