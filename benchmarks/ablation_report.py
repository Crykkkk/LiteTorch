"""Aggregate isolated GPT ablations, including matched first/last-step probes."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(folder):
    results = {}
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text())
        if "samples_ms" not in row or "config" not in row:
            continue
        cfg = row["config"]
        precision = cfg["precision"]
        base = folder / f"eager-{precision}"
        ref = json.loads(base.with_suffix(".json").read_text())
        if any(cfg[k] != ref["config"][k] for k in ("warmup", "repeats", "seed", "precision")):
            raise ValueError(f"Unmatched configuration for {path}")
        if len(row["samples_ms"]) != cfg["repeats"]:
            raise ValueError(f"Incomplete sample for {path}")
        result = dict(p50_ms=row["p50_ms"], p90_ms=row["p90_ms"],
                      tokens_per_second=1024000 / row["p50_ms"], first_ms=row["first_ms"],
                      peak_mib=row["peak_bytes"] / 2**20,
                      stages_ms=np.median(row["stages_ms"], axis=0).tolist() if row["stages_ms"] else [])
        if row.get("submit_ms"):
            result["submit_ms"] = float(np.median(row["submit_ms"]))
        if row.get("graph"):
            result["graph"] = row["graph"]
        if row.get("gemm_plans"):
            result.update(gemm_plans=row["gemm_plans"], tuning_warmup_ms=row["tuning_warmup_ms"])
        # Every GPT-2 Small parameter has at least 256 elements. The runner
        # takes 256 values each from its gradient and updated weight.
        with np.load(base.with_suffix(".npz")) as expected, np.load(path.with_suffix(".npz")) as actual:
            for name in ("first", "last"):
                left = actual[name].reshape(-1, 2, 256).astype(np.float64)
                right = expected[name].reshape(-1, 2, 256).astype(np.float64)
                delta = left - right
                result[name] = dict(loss=row[name + "_loss"],
                                    loss_error=abs(row[name + "_loss"] - ref[name + "_loss"]),
                                    grad_rel=float(np.linalg.norm(delta[:, 0]) / np.linalg.norm(right[:, 0])),
                                    param_max=float(abs(delta[:, 1]).max()))
        if row.get("gemm_traces"):
            totals = []
            for trace in row["gemm_traces"][1:]:
                flash = (row.get("execution") or {}).get("flash", False)
                if len(trace) != (147 if flash else 219) or sum(r[4] for r in trace) != 48:
                    raise ValueError(f"Unexpected GPT-2 GEMM count for {path}")
                totals.append([sum(t for m, n, k, b, _, _, t in trace
                                   if ("head" if max(m, n, k) in (50257, 50304) else
                                       "attention" if b > 1 else "projections") == group)
                               for group in ("projections", "attention", "head")])
            result["gemm_ms"] = np.median(totals, axis=0).tolist()
        results[path.stem] = result
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.folder), indent=2, allow_nan=False))
