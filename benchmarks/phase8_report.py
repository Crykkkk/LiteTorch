"""Audit the matched whole-step runs, recomputing timings from individual steps."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from .pretrain_report import COLUMNS, SEEDS, check_group, first_hit, metrics

BACKENDS = ("lt-full", "torch-graph")
VARIANTS = ("off", "recycle", "group", "both")


def summarize(folder):
    evidence = hashlib.sha256()
    groups = {}
    for key in (*map(str, SEEDS), "bpe-1", "bpe-2", "bpe-4", "medium", "ab"):
        order = VARIANTS if key == "ab" else BACKENDS
        rows = []
        for name in order:
            raw = (folder / f"{key}-{name}.json").read_bytes()
            evidence.update(raw)
            row = json.loads(raw)
            if row["backend"] != ("lt-full" if key == "ab" else name):
                raise ValueError("Wrong backend")
            rows.append(row)
        check_group(rows)
        groups[key] = rows

    reference = groups["2026"][0]["metadata"]
    if (not reference["revision"] or reference["dirty"] or reference["warmup"] != 20
            or reference["config"]["dtype"] != "bfloat16" or reference["config"]["optimizer"] != "adamw"
            or reference["config"]["sequence_length"] != 1024 or reference["config"]["grad_clip"] != 1
            or reference["config"]["lr"] != 1e-4 or reference["config"]["grad_accum"] != 1
            or reference["gpu"] != "NVIDIA GeForce RTX 4090"):
        raise ValueError("Expected the Phase 8 RTX 4090 protocol")
    fixed = ("revision", "dirty", "gpu", "device", "torch", "warmup", "val_seed")
    hashes = {}
    for key, group in groups.items():
        meta = group[0]["metadata"]
        bpe = key.startswith("bpe") or key == "medium"
        batch = int(key[-1]) if key.startswith("bpe") else 1
        seed = int(key) if key.isnumeric() else 2026
        config = dict(reference["config"], seed=seed, batch_size=batch, eval_every=200 if bpe else 100,
                      eval_batches=4 if bpe else 16)
        model = dict(vocab_size=50257, block_size=1024, n_layer=12, n_head=12, n_embd=768, dropout=0.)
        if key == "medium":
            model.update(n_layer=24, n_head=16, n_embd=1024)
        encoding = "gpt2" if bpe else "bytes"
        if (any(meta[k] != reference[k] for k in fixed) or meta["config"] != config
                or meta["model"] != model or meta["encoding"] != encoding
                or meta["data_sha256"] != hashes.setdefault(encoding, meta["data_sha256"])
                or meta["steps"] != (200 if bpe else 500 if key == "ab" else 3000)
                or meta["params"] != (354823168 if key == "medium" else 124439808)):
            raise ValueError(f"{key} deviated from the declared workload")
        if key != "medium" and seed == 2026 and meta["init_sha256"] != reference["init_sha256"]:
            raise ValueError("Inconsistent initial weights")
        for i, row in enumerate(group if key == "ab" else group[:1]):
            graph = row["summary"]["graph"]
            layers = model["n_layer"]
            recycle = key != "ab" or VARIANTS[i] in ("recycle", "both")
            grouped = key != "ab" or VARIANTS[i] in ("group", "both")
            if (graph["recycled_weights"] != (4 * layers if recycle else 0)
                    or graph["grouped_vectors"] != (8 * layers + 2 if grouped else 0)):
                raise ValueError(f"Missed optimizer paths in {key}")
    main = [groups[str(s)] for s in SEEDS]
    if (len({g[0]["metadata"]["init_sha256"] for g in main}) != len(SEEDS)
            or len({g[0]["metadata"]["windows_sha256"]["val"] for g in main}) != 1):
        raise ValueError("Expected distinct initializations and common validation data")
    rows = {k: [metrics(r) for r in g] for k, g in groups.items()}
    primary = [[median(x) for x in zip(*(rows[str(seed)][i] for seed in SEEDS))]
               for i in range(len(BACKENDS))]
    hits = {s: [first_hit(r["val"], 2.40) for r in groups[str(s)]] for s in SEEDS}
    return dict(revision=reference["revision"], gpu=reference["gpu"], torch=reference["torch"],
                data_sha256=hashes, runs_sha256=evidence.hexdigest(), backends=BACKENDS,
                ablations=VARIANTS, columns=COLUMNS, metrics=rows, median=primary, first_hit_240=hits,
                graph_nodes=[r["summary"]["graph"]["nodes"] for r in groups["ab"]],
                profile=json.loads((folder / "profile.json").read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.folder)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, row in zip(BACKENDS, report["median"]):
        print(name, row)
