#!/usr/bin/env bash
# Repeat the original transfer benchmark; keep every sample and old dataset.
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

export RUNS="${RUNS:-100}" ROUNDS="${ROUNDS:-4}"
export TRANSFER_SIZE="${TRANSFER_SIZE:-2048}" TRANSFER_KERNEL="${TRANSFER_KERNEL:-7}"
python_command="${PYTHON:-python3}"
"$python_command" - <<'PY'
import os
for name in ('RUNS', 'ROUNDS', 'TRANSFER_SIZE', 'TRANSFER_KERNEL'):
    value = os.environ[name]
    if not value.isdecimal() or int(value) <= 0:
        raise SystemExit(f'{name} must be a positive integer')
if int(os.environ['TRANSFER_KERNEL']) % 2 == 0:
    raise SystemExit('TRANSFER_KERNEL must be odd')
import matplotlib  # Check before starting; plotting needs the existing dependency.
PY

nvcc_command="${NVCC:-nvcc}"
if ! command -v "$nvcc_command" >/dev/null 2>&1; then
    if [[ -z "${NVCC:-}" && -x /usr/local/cuda/bin/nvcc ]]; then
        nvcc_command=/usr/local/cuda/bin/nvcc
    else
        printf 'Set NVCC=/absolute/path/to/nvcc before running.\n' >&2
        exit 1
    fi
fi
command -v nvidia-smi >/dev/null
export TRANSFER_NVCC="$nvcc_command"
result_base="${TRANSFER_RESULTS_ROOT:-results/cuda/transfer_recheck}"
mkdir -p "$result_base"
result_dir="$result_base/$(TZ=Asia/Taipei date +%Y%m%d_%H%M%S)"
mkdir "$result_dir"
mkdir "$result_dir/environment" "$result_dir/source"
export TRANSFER_RESULT_DIR="$result_dir"
trap 'printf "\nStopped. Partial data kept at: %s\n" "$result_dir" >&2' ERR

"$python_command" - <<'PY'
import datetime, json, os
from pathlib import Path
config = {k: int(os.environ[k]) for k in ('RUNS', 'ROUNDS', 'TRANSFER_SIZE', 'TRANSFER_KERNEL')}
config.update(block_x=16, block_y=16, segment_size=10, nvcc_command=os.environ['TRANSFER_NVCC'],
    protocol='Original benchmark, unchanged code and warmups; fresh process per mode; alternating AB/BA batches.',
    warmup={'full_pipeline_before_scopes': 3, 'additional_h2d': 3, 'd2h': 3, 'full_pipeline_before_end_to_end': 3},
    timing_scope='Original four separate phases: h2d, kernel, d2h, end_to_end.',
    created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
Path(os.environ['TRANSFER_RESULT_DIR'], 'config.json').write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
PY

sources=(Makefile include/convolution.hpp include/cuda_benchmark.hpp src/convolution.cpp
         src/main_cuda.cpp src/convolution_cuda.cu scripts/run_transfer_recheck.sh scripts/check_transfer_recheck.py)
sha256sum "${sources[@]}" > "$result_dir/source_sha256.txt"
cp --parents "${sources[@]}" "$result_dir/source/"
git rev-parse HEAD > "$result_dir/git_commit.txt"
git status --short > "$result_dir/git_status.txt"
git diff --no-ext-diff HEAD -- Makefile src include scripts > "$result_dir/working_tree.patch"
uname -a > "$result_dir/environment/kernel.txt"
lscpu > "$result_dir/environment/cpu.txt"
g++ --version > "$result_dir/environment/host_compiler.txt"
"$nvcc_command" --version > "$result_dir/environment/nvcc.txt"
nvidia-smi > "$result_dir/environment/gpu_before.txt"
printf '\nResults: %s\n' "$result_dir"
make -B cuda "NVCC=$nvcc_command" 2>&1 | tee "$result_dir/build_commands.txt"
sha256sum build/convolution_cuda > "$result_dir/binary_sha256.txt"
printf '%s\n' 'round,order,mode,width,height,kernel,runs,summary_file,samples_file' > "$result_dir/manifest.csv"

for ((round=1; round<=ROUNDS; round++)); do
    mkdir "$result_dir/r${round}"
    modes=(basic shared)
    if (( round % 2 == 0 )); then modes=(shared basic); fi
    order=0
    for mode in "${modes[@]}"; do
        order=$((order + 1))
        prefix="r${round}/${mode}_${TRANSFER_SIZE}_k${TRANSFER_KERNEL}"
        printf '\nBatch %s, order %s: %s, %sx%s, k=%s, runs=%s\n' \
            "$round" "$order" "$mode" "$TRANSFER_SIZE" "$TRANSFER_SIZE" "$TRANSFER_KERNEL" "$RUNS"
        # Snapshot tools run outside the timed process.
        nvidia-smi -q -d UTILIZATION,CLOCK,TEMPERATURE,POWER > "$result_dir/${prefix}_gpu_before.txt"
        uptime > "$result_dir/${prefix}_load_before.txt"
        ./build/convolution_cuda "$mode" "$TRANSFER_SIZE" "$TRANSFER_SIZE" "$TRANSFER_KERNEL" "$RUNS" \
            --samples "$result_dir/${prefix}_samples.csv" | tee "$result_dir/${prefix}.csv"
        nvidia-smi -q -d UTILIZATION,CLOCK,TEMPERATURE,POWER > "$result_dir/${prefix}_gpu_after.txt"
        uptime > "$result_dir/${prefix}_load_after.txt"
        printf '%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$round" "$order" "$mode" \
            "$TRANSFER_SIZE" "$TRANSFER_SIZE" "$TRANSFER_KERNEL" "$RUNS" "${prefix}.csv" "${prefix}_samples.csv" \
            >> "$result_dir/manifest.csv"
    done
done
nvidia-smi > "$result_dir/environment/gpu_after.txt"
"$python_command" scripts/check_transfer_recheck.py "$result_dir" --plot | tee "$result_dir/audit.txt"
TZ=Asia/Taipei date --iso-8601=seconds > "$result_dir/COMPLETED.txt"
printf '\nCompleted. Results and plots: %s/derived\n' "$result_dir"
