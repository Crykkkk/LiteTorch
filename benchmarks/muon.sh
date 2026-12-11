#!/usr/bin/env bash
# Calibrate on seed 2025 and compare first crossings on three other seeds.
set -euo pipefail
data=${1:?expected Tiny Shakespeare raw text}
out=${2:-build/muon}
mkdir -p "$out"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
run() {
    local name=$1
    shift
    if [[ ! -e "$out/$name.json" ]]; then
        python -m benchmarks.pretrain --backend lt-full --data "$data" --output "$out/$name.json" \
            "$@" >"$out/$name.log" 2>&1 || { tail -25 "$out/$name.log"; return 1; }
    fi
    tail -1 "$out/$name.log"
}
for rate in 0.002 0.006 0.020; do
    run "pilot-$rate" --optimizer muon --muon-lr "$rate" --seed 2025 --steps 800
done
rate=$(python -m benchmarks.muon_report "$out" --select)
for seed in 2026 2027 2028; do
    order="adamw muon"
    if [[ "$seed" == 2027 ]]; then order="muon adamw"; fi
    for opt in $order; do
        run "$seed-$opt" --optimizer "$opt" --seed "$seed" --muon-lr "$rate"
    done
done
for lr in 0.0001 0.0003 0.0010; do
    run "pilot-adam-$lr" --optimizer adamw --lr "$lr" --muon-lr "$rate" --seed 2025 --steps 800
done
adam_rate=$(python -m benchmarks.muon_report "$out" --select-adam)
for seed in 2026 2027 2028; do
    run "$seed-tuned-adamw" --optimizer adamw --lr "$adam_rate" --muon-lr "$rate" --seed "$seed"
done
python -m benchmarks.muon_report "$out" >"$out/summary.json"
