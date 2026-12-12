#!/usr/bin/env bash
# Run each backend in a fresh process, on one otherwise idle GPU.
set -euo pipefail
raw=${1:?path to the raw Tiny Shakespeare corpus}
bpe=${2:?path to its GPT-2 BPE tokens as little-endian uint16}
out=${3:-build/phase8}
mkdir -p "$out"
out=$(cd "$out" && pwd)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=3
export TORCHINDUCTOR_CACHE_DIR="$out/cache" TRITON_CACHE_DIR="$out/cache/triton"
export LT_GROUP_VECTORS=1 LT_RECYCLE_WEIGHTS=1 LT_FLASH=1 LT_VOCAB_LOSS=1 LT_FUSED_NORM=1

run_phase8() {
    local name=$1 backend=$2 data=$3
    shift 3
    if [[ -s "$out/$name.json" ]]; then
        echo "Checking existing $name in final report"
        return
    fi
    echo "Running $name"
    python -m benchmarks.pretrain --data "$data" --backend "$backend" --output "$out/$name.json" "$@" \
        >"$out/$name.log" 2>&1 || { tail -n 20 "$out/$name.log"; return 1; }
    tail -n 1 "$out/$name.log"
}

for seed in 2026 2027 2028; do
    order="lt-full torch-graph"
    if [[ $seed == 2027 ]]; then order="torch-graph lt-full"; fi
    for backend in $order; do
        run_phase8 "$seed-$backend" "$backend" "$raw" --seed "$seed"
    done
done
for batch in 1 2 4; do
    for backend in lt-full torch-graph; do
        run_phase8 "bpe-$batch-$backend" "$backend" "$bpe" --encoding gpt2 --batch "$batch" \
            --steps 200 --interval 200 --windows 4
    done
done
for backend in torch-graph lt-full; do
    run_phase8 "medium-$backend" "$backend" "$bpe" --encoding gpt2 --profile gpt2-medium \
        --steps 200 --interval 200 --windows 4
done
for variant in off recycle group both; do
    export LT_GROUP_VECTORS=0 LT_RECYCLE_WEIGHTS=0
    if [[ $variant == group || $variant == both ]]; then export LT_GROUP_VECTORS=1; fi
    if [[ $variant == recycle || $variant == both ]]; then export LT_RECYCLE_WEIGHTS=1; fi
    run_phase8 "ab-$variant" lt-full "$raw" --steps 500
done
python -m benchmarks.profile_step "$raw" "$out/profile.json" >"$out/profile.log"
python -m benchmarks.phase8_report "$out" --output "$out/summary.json"
