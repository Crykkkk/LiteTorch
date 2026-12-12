"""Validate the Phase 7 runs and emit a compact, reproducible result table."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

BACKENDS = ("lt-full", "eager", "compile")
SEEDS = (2026, 2027, 2028)
TARGETS = (2.5, 2.4, 2.25, 2.0)
COLUMNS = ("first_ms", "p50_ms", "p90_ms", "steady_tps", "overall_tps", "elapsed_s",
           "card_peak_mib", "allocator_peak_mib", "last_val", "mfu_pct")


def first_hit(rows, target):
    """Use only observed validation checkpoints. Missing targets stay missing."""
    for step, loss, elapsed, _ in rows:
        if loss <= target:
            return [step, round(elapsed, 3)]
    return None


def useful_flops(model, length):
    # Three passes over linear weights and the tied head. QK and PV together
    # use 4*d per causal pair forward and twice that in the backward pass.
    layers, d, vocab = (model[k] for k in ("n_layer", "n_embd", "vocab_size"))
    return 6 * (12 * layers * d * d + vocab * d + layers * d * (length + 1))


def check_run(row, *, cold=True):
    m, s = row["metadata"], row["summary"]
    cfg, n = m["config"], m["steps"]
    samples = np.asarray(row["train"], dtype=float)
    val = np.asarray(row["val"], dtype=float)
    expected = list(range(0, n, cfg["eval_every"])) + [n]
    if (samples.shape != (n, 3) or val.shape != (len(expected), 4)
            or not np.isfinite(samples).all() or not np.isfinite(val).all()
            or list(val[:, 0]) != expected or not np.all(np.diff(val[:, 2]) > 0)
            or (samples[:, 2] <= 0).any() or (val[:, 3] <= 0).any()):
        raise ValueError("Missing, nonfinite or invalid training samples")
    if (samples[:, 1] < 0).any() or (val[:, 2] < val[:, 3]).any():
        raise ValueError("Invalid norm or validation interval")
    if not 0 < m["warmup"] < n:
        raise ValueError("Invalid warmup")
    tokens = cfg["batch_size"] * cfg["sequence_length"]
    ms = samples[m["warmup"]:, 2]
    calculated = [samples[0, 2], *np.percentile(ms, [50, 90]), 1000 * tokens / ms.mean(),
                  n * tokens / val[-1, 2], val[-1, 2]]
    if not np.allclose(calculated, [s[k] for k in COLUMNS[:6]], rtol=1e-9, atol=1e-9):
        raise ValueError("Summary does not match raw samples")
    if val[-1, 2] + 1e-6 < samples[:, 2].sum() / 1000 + val[:, 3].sum():
        raise ValueError("Inconsistent elapsed time")
    if row["backend"] in ("lt-full", "lt-graph", "torch-graph"):
        g = s["graph"]
        pre = 3 if row["backend"] == "torch-graph" else 0
        if (g["captures"] != 1 or g["replays"] != n - pre or g["fallbacks"]
                or g.get("warmup_updates", 0) != pre or pre >= m["warmup"]):
            raise ValueError("Incomplete replay")
    if row["backend"] == "compile" and row["fresh_cache"] != cold:
        raise ValueError("Unexpected Inductor cache state")


def check_group(rows, *, cold=True):
    for r in rows:
        check_run(r, cold=cold)
    ref = rows[0]
    for other in rows[1:]:
        if other["metadata"] != ref["metadata"]:
            raise ValueError("Mismatched model, weights, corpus, windows, runtime or schedule")
        for a, b in ((ref["val"][0][1], other["val"][0][1]),
                     (ref["train"][0][0], other["train"][0][0])):
            if abs(a - b) > 0.01:
                raise ValueError("Initial losses disagree")
        if other["backend"].startswith("lt") and ref["backend"].startswith("lt"):
            for field in ("val", "train"):
                if not np.array_equal(np.asarray(ref[field])[:, :2], np.asarray(other[field])[:, :2]):
                    raise ValueError("LiteTorch update trajectories diverged")


def metrics(row):
    m, s = row["metadata"], row["summary"]
    t = m["config"]["sequence_length"]
    mfu = 100 * s["steady_tps"] * useful_flops(m["model"], t) / 165.2e12
    return [round(s["first_ms"], 2), round(s["p50_ms"], 3), round(s["p90_ms"], 3),
            round(s["steady_tps"]), round(s["overall_tps"]), round(s["elapsed_s"], 3),
            int(s["card_peak_mib"]), round(s["allocator_peak_mib"], 1),
            round(row["val"][-1][1], 6), round(mfu, 2)]


def summarize(folder):
    groups = {}
    for seed in SEEDS:
        groups[str(seed)] = BACKENDS
    groups["ablate"] = ("lt", "lt-graph", "lt-full")
    groups["shape-2"] = groups["shape-4"] = BACKENDS
    runs = {}
    for name, order in groups.items():
        rows = [json.loads((folder / f"{name}-{b}.json").read_text()) for b in order]
        if [r["backend"] for r in rows] != list(order):
            raise ValueError("Backend name mismatch")
        check_group(rows)
        runs[name] = rows
    ref = runs[str(SEEDS[0])][0]["metadata"]
    if (ref["gpu"] != "NVIDIA GeForce RTX 4090" or ref["params"] != 124439808
            or ref["config"]["lr"] != 1e-4 or ref["config"]["grad_clip"] != 1.0
            or ref["config"]["weight_decay"] != 0.1 or ref["val_seed"] != 2027
            or (ref["config"]["beta1"], ref["config"]["beta2"]) != (0.9, 0.95)
            or ref["config"]["dtype"] != "bfloat16" or ref["config"]["eval_batches"] != 16
            or ref["config"]["grad_accum"] != 1 or ref["warmup"] != 20 or not ref["revision"]):
        raise ValueError("This summary is specific to the RTX 4090 GPT-2 Small protocol")
    for name, rows in runs.items():
        m = rows[0]["metadata"]
        batch = int(name[-1]) if name.startswith("shape") else 1
        seed = int(name) if name.isdigit() else SEEDS[0]
        steps = 3000 if name.isdigit() else (500 if name == "ablate" else 150)
        config = dict(ref["config"], seed=seed, batch_size=batch, sequence_length=1024 // batch,
                      eval_every=min(steps, 100) if batch == 1 else steps)
        variable = {"config", "init_sha256", "windows_sha256", "steps"}
        if m["steps"] != steps or m["config"] != config or any(
                m[k] != ref[k] for k in ref.keys() - variable):
            raise ValueError("Run deviates from the declared protocol")
    primary = [runs[str(seed)] for seed in SEEDS]
    if any(runs[key][0]["metadata"]["init_sha256"] != ref["init_sha256"]
           for key in ("ablate", "shape-2", "shape-4")):
        raise ValueError("Initial weights differ from the 2026 control")
    if any(group[0]["metadata"]["windows_sha256"]["val"] != ref["windows_sha256"]["val"]
           for group in primary):
        raise ValueError("Validation windows vary across seeds")
    if len({g[0]["metadata"]["init_sha256"] for g in primary}) != len(SEEDS):
        raise ValueError("Repeated seed initialization")
    warm = json.loads((folder / "warm-compile.json").read_text())
    if warm["backend"] != "compile":
        raise ValueError("Expected a warm compile control")
    check_group([primary[0][0], warm], cold=False)
    runs["warm"] = [warm]
    evidence = hashlib.sha256()
    for rows in runs.values():
        for r in rows:
            evidence.update(json.dumps(r, sort_keys=True, allow_nan=False).encode())
    curves = []
    for i, (step, *_) in enumerate(primary[0][0]["val"]):
        point = [step]
        for b in range(len(BACKENDS)):
            point += [round(median(g[b]["val"][i][k] for g in primary), decimals)
                      for k, decimals in ((2, 2), (1, 4))]
        curves.append(point)
    hits = {str(seed): [[first_hit(r["val"], target) for target in TARGETS] for r in runs[str(seed)]]
            for seed in SEEDS}
    hits["warm"] = [[first_hit(warm["val"], target) for target in TARGETS]]
    return dict(revision=ref["revision"], gpu=ref["gpu"], torch=ref["torch"],
                data_sha256=ref["data_sha256"], evidence_sha256=evidence.hexdigest(),
                backends=BACKENDS, ablate_backends=groups["ablate"], columns=COLUMNS,
                metrics={k: [metrics(r) for r in rows] for k, rows in runs.items()},
                targets=TARGETS, first_hit_step_s=hits, median_curve_step_s_loss=curves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.directory)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(summary, separators=(",", ":"), allow_nan=False) + "\n")
    for key, rows in summary["metrics"].items():
        print(key, *(r[3] for r in rows))


if __name__ == "__main__":
    main()
