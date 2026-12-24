#!/usr/bin/env bash
# Run sequentially on one idle GPU. One fresh Inductor cache per measured cold start.
set -euo pipefail
data=${1:?expected a raw text file}
out=${2:-build/phase7}
mkdir -p "$out"
out=$(cd "$out" && pwd)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=4

run_training() {
    local name=$1 backend=$2
    shift 2
    if [[ -e "$out/$name.json" ]]; then
        echo "Keeping completed run $name"
        return
    fi
    echo "Running $name"
    local cache
    if [[ "$name" == warm-compile ]]; then
        cache="$out/$(cat "$out/cache-2026.txt")"
        test -d "$cache"
    else
        cache=$(mktemp -d "$out/cache.XXXXXXXX")
        if [[ "$name" == 2026-compile ]]; then
            basename "$cache" >"$out/cache-2026.txt"
        fi
    fi
    TORCHINDUCTOR_CACHE_DIR="$cache" TRITON_CACHE_DIR="$cache/triton" \
        python -m benchmarks.pretrain --data "$data" --backend "$backend" "$@" \
        --output "$out/$name.json" >"$out/$name.log" 2>&1 || { tail -25 "$out/$name.log"; return 1; }
    tail -1 "$out/$name.log"
}

# Rotate the order to limit the effect of thermal drift.
for seed in 2026 2027 2028; do
    case "$seed" in
        2026) order="lt-full eager compile" ;;
        2027) order="compile lt-full eager" ;;
        2028) order="eager compile lt-full" ;;
    esac
    for backend in $order; do
        run_training "$seed-$backend" "$backend" --seed "$seed"
    done
done
for backend in lt lt-graph lt-full; do
    run_training "ablate-$backend" "$backend" --steps 500
done
for batch in 2 4; do
    for backend in lt-full eager compile; do
        run_training "shape-$batch-$backend" "$backend" --batch "$batch" --length "$((1024/batch))" \
            --steps 150 --interval 150
    done
done

# New process, identical 2026 run, reuse only its compiler disk cache.
run_training warm-compile compile --seed 2026

python -m benchmarks.pretrain_report "$out" --output "$out/summary.json"
