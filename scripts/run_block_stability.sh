#!/usr/bin/env bash
# Three independent batches, with block order reversed in round 2.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

result_base="results/cuda/block_stability"
mkdir -p "$result_base"
result_dir="$result_base/$(TZ=Asia/Taipei date +%Y%m%d_%H%M%S)"
# Fail on a name collision, keeping any previous experiment directory intact.
mkdir "$result_dir"
make -B cuda-blocks | tee "$result_dir/build_commands.txt"
nvidia-smi > "$result_dir/gpu_before.txt"
nvcc --version > "$result_dir/cuda_compiler_info.txt"
git rev-parse HEAD > "$result_dir/git_commit.txt"
sha256sum src/convolution_cuda.cu src/main_cuda.cpp src/convolution.cpp \
    include/convolution.hpp include/cuda_benchmark.hpp Makefile \
    > "$result_dir/source_sha256.txt"

count=0
for round in 1 2 3; do
    mkdir "$result_dir/r${round}"
    if [[ "$round" -eq 2 ]]; then
        shapes=(32x8 16x16)
    else
        shapes=(16x16 32x8)
    fi

    for kernel_size in 7 31; do
        for mode in basic shared; do
            for shape in "${shapes[@]}"; do
                binary="./build/convolution_cuda"
                if [[ "$shape" == "32x8" ]]; then
                    binary="./build/convolution_cuda_32x8"
                fi
                prefix="$result_dir/r${round}/${mode}_2048_k${kernel_size}_b${shape}"
                printf '\nRound %s: %s, kernel=%s, block=%s\n' \
                    "$round" "$mode" "$kernel_size" "$shape"
                "$binary" "$mode" 2048 2048 "$kernel_size" 30 \
                    --samples "${prefix}_samples.csv" | tee "${prefix}.csv"
                count=$((count + 1))
            done
        done
    done
done

nvidia-smi > "$result_dir/gpu_after.txt"
printf '\nCompleted %s configurations. Results: %s\n' "$count" "$result_dir"
