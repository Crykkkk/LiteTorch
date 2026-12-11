"""Check paired runs and summarize first observed validation crossings."""
import argparse
import hashlib
import json
from pathlib import Path

from .pretrain_report import check_run, first_hit

RATES = ("0.002", "0.006", "0.020")
ADAM_RATES = ("0.0001", "0.0003", "0.0010")
SEEDS = (2026, 2027, 2028)


def load(folder, name, optimizer, seed, steps, rate, adam_lr=1e-4):
    raw = (folder / f"{name}.json").read_bytes()
    row = json.loads(raw)
    check_run(row)
    meta = row["metadata"]
    cfg = meta["config"]
    if (row["backend"] != "lt-full" or meta["gpu"] != "NVIDIA GeForce RTX 4090"
            or meta["steps"] != steps or meta["params"] != 124439808 or meta["val_seed"] != 2027
            or cfg["optimizer"] != optimizer or cfg["seed"] != seed or cfg["muon_lr"] != float(rate)
            or cfg["lr"] != float(adam_lr) or cfg["dtype"] != "bfloat16" or cfg["sequence_length"] != 1024
            or cfg["batch_size"] != 1 or cfg["eval_every"] != 100 or cfg["eval_batches"] != 16):
        raise ValueError(f"Unexpected configuration in {name}")
    return row, hashlib.sha256(raw).hexdigest()


def matched(a, b):
    for key in ("gpu", "device", "torch", "model", "params", "init_sha256", "data_sha256",
                "windows_sha256", "val_seed", "steps", "warmup"):
        if a["metadata"][key] != b["metadata"][key]:
            raise ValueError(f"Unmatched {key}")
    ac, bc = (dict(r["metadata"]["config"]) for r in (a, b))
    for config in (ac, bc):
        config.pop("optimizer")
        config.pop("muon_lr")
        config.pop("lr")
    if ac != bc or a["val"][0][1] != b["val"][0][1] or a["train"][0][:2] != b["train"][0][:2]:
        raise ValueError("Unmatched training configuration or initial losses/gradient norm")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--select", action="store_true")
    p.add_argument("--select-adam", action="store_true")
    args = p.parse_args()
    pilots = {r: load(args.folder, f"pilot-{r}", "muon", 2025, 800, r)[0] for r in RATES}
    for row in pilots.values():
        matched(pilots[RATES[0]], row)
    losses = {r: row["val"][-1][1] for r, row in pilots.items()}
    rate = min(RATES, key=losses.get)
    if args.select:
        print(rate)
        return
    adam_pilots = {r: load(args.folder, f"pilot-adam-{r}", "adamw", 2025, 800, rate, r)[0]
                   for r in ADAM_RATES}
    for row in adam_pilots.values():
        matched(pilots[rate], row)
    adam_losses = {r: row["val"][-1][1] for r, row in adam_pilots.items()}
    adam_rate = min(ADAM_RATES, key=adam_losses.get)
    if args.select_adam:
        print(adam_rate)
        return
    result = dict(pilot_loss_at_800=dict(muon=losses, adamw=adam_losses),
                  selected_muon_lr=float(rate), selected_adam_lr=float(adam_rate),
                  data_sha256=pilots[rate]["metadata"]["data_sha256"], seeds={})
    for seed in SEEDS:
        pair = {}
        for opt in ("adamw", "muon", "tuned-adamw"):
            is_tuned = opt == "tuned-adamw"
            row, digest = load(args.folder, f"{seed}-{opt}", "adamw" if is_tuned else opt,
                               seed, 3000, rate, adam_rate if is_tuned else 1e-4)
            pair[opt] = row
            hits = {str(t): first_hit(row["val"], t) for t in (2.5, 2.4, 2.25)}
            result["seeds"].setdefault(seed, {})[opt] = dict(
                first_hit_step_s=hits, last_val=row["val"][-1][1], raw_sha256=digest,
                **{k: row["summary"][k] for k in ("steady_tps", "p50_ms", "card_peak_mib")})
        matched(pair["adamw"], pair["muon"])
        matched(pair["adamw"], pair["tuned-adamw"])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
