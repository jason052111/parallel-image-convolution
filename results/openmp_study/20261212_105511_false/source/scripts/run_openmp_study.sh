#!/usr/bin/env bash
# Run sequentially; keep the original static implementation and old data intact.
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

export ROUNDS="${ROUNDS:-3}" RUNS="${RUNS:-30}" PROFILE_RUNS="${PROFILE_RUNS:-30}"
export STUDY_IMAGE="${STUDY_IMAGE:-2048}" STUDY_KERNEL="${STUDY_KERNEL:-7}"
export STUDY_SIZES="${STUDY_SIZES:-256 512 1024 2048 4096}"
export WITH_CUDA="${WITH_CUDA:-0}"
export OMP_DYNAMIC=FALSE OMP_NUM_THREADS=16
export OMP_PROC_BIND="${STUDY_PROC_BIND:-false}"
export OMP_PLACES="${STUDY_PLACES:-threads}"
python_command="${PYTHON:-python3}"

"$python_command" - <<'PY'
import os
for name in ('ROUNDS', 'RUNS', 'PROFILE_RUNS', 'STUDY_IMAGE', 'STUDY_KERNEL'):
    value = os.environ[name]
    if not value.isdecimal() or int(value) < 1:
        raise SystemExit(f'{name} must be a positive integer')
if int(os.environ['STUDY_KERNEL']) % 2 == 0:
    raise SystemExit('STUDY_KERNEL must be odd')
sizes = os.environ['STUDY_SIZES'].split()
if not sizes or any(not s.isdecimal() or int(s) < 1 for s in sizes):
    raise SystemExit('STUDY_SIZES must contain positive integers')
if len(sizes) != len(set(map(int, sizes))):
    raise SystemExit('STUDY_SIZES must not contain duplicates')
if os.environ['WITH_CUDA'] not in ('0', '1'):
    raise SystemExit('WITH_CUDA must be 0 or 1')
if os.environ['OMP_PROC_BIND'].lower() not in ('false', 'close', 'spread'):
    raise SystemExit('STUDY_PROC_BIND must be false, close, or spread')
PY

nvcc_command="${NVCC:-nvcc}"
if [[ "$WITH_CUDA" == 1 ]]; then
    if ! command -v "$nvcc_command" >/dev/null 2>&1; then
        # Non-interactive WSL may not read the PATH setup from ~/.bashrc.
        if [[ -z "${NVCC:-}" && -x /usr/local/cuda/bin/nvcc ]]; then
            nvcc_command=/usr/local/cuda/bin/nvcc
        else
            printf 'CUDA compiler not found. Set NVCC=/absolute/path/to/nvcc, or use WITH_CUDA=0.\n' >&2
            exit 1
        fi
    fi
    command -v nvidia-smi >/dev/null
fi
export STUDY_NVCC="$nvcc_command"

result_base="${STUDY_RESULTS_ROOT:-results/openmp_study}"
mkdir -p "$result_base"
result_dir="$result_base/$(TZ=Asia/Taipei date +%Y%m%d_%H%M%S)_${OMP_PROC_BIND,,}"
# Never overwrite an earlier run, including an incomplete run.
mkdir "$result_dir"
mkdir "$result_dir/environment" "$result_dir/source"
export STUDY_RESULT_DIR="$result_dir"
trap 'printf "\nStopped before completion. Partial data kept at: %s\n" "$result_dir" >&2' ERR

"$python_command" - <<'PY'
import datetime, json, os, pathlib
config = {name: int(os.environ[name]) for name in
          ('ROUNDS', 'RUNS', 'PROFILE_RUNS', 'STUDY_IMAGE', 'STUDY_KERNEL', 'WITH_CUDA')}
config['sizes'] = list(map(int, os.environ['STUDY_SIZES'].split()))
config['static_threads'] = [1, 2, 4, 6, 8, 12, 16]
config['schedule_threads'] = [4, 6, 8, 12, 16]
config['schedules'] = ['static', 'dynamic,1', 'dynamic,16', 'guided']
config['OMP_PROC_BIND'] = os.environ['OMP_PROC_BIND']
config['OMP_PLACES'] = os.environ['OMP_PLACES']
config['nvcc_command'] = os.environ['STUDY_NVCC'] if config['WITH_CUDA'] else None
config['warmup'] = 3
config['created_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
pathlib.Path(os.environ['STUDY_RESULT_DIR'], 'config.json').write_text(
    json.dumps(config, indent=2) + '\n', encoding='utf-8')
PY

git rev-parse HEAD > "$result_dir/git_commit.txt"
git status --short > "$result_dir/git_status.txt"
git diff --no-ext-diff HEAD -- Makefile src include scripts > "$result_dir/working_tree.patch"
sources=(Makefile include/convolution.hpp src/convolution.cpp src/benchmark_openmp.cpp
         scripts/run_openmp_study.sh scripts/check_openmp_study.py docs/openmp_study.txt)
if [[ "$WITH_CUDA" == 1 ]]; then
    sources+=(src/convolution_cuda.cu src/main_cuda.cpp include/cuda_benchmark.hpp)
fi
sha256sum "${sources[@]}" > "$result_dir/source_sha256.txt"
cp --parents "${sources[@]}" "$result_dir/source/"
g++ --version > "$result_dir/environment/compiler.txt"
uname -a > "$result_dir/environment/kernel.txt"
lscpu > "$result_dir/environment/lscpu.txt"
lscpu -e > "$result_dir/environment/guest_cpu_layout.txt"
# Use grep if rg is not installed in WSL (both are read-only filters).
if command -v rg >/dev/null 2>&1; then
    env | LC_ALL=C sort | rg '^(OMP_|GOMP_|KMP_)' > "$result_dir/environment/openmp_env.txt"
else
    env | LC_ALL=C sort | grep -E '^(OMP_|GOMP_|KMP_)' > "$result_dir/environment/openmp_env.txt"
fi
printf '\nResults directory: %s\nBuilding and checking correctness...\n' "$result_dir"
make -B openmp-study 2>&1 | tee "$result_dir/build_commands.txt"
./build/openmp_study self-test 2>&1 | tee "$result_dir/validation.txt"
OMP_DISPLAY_ENV=VERBOSE ./build/openmp_study info > "$result_dir/environment/runtime.txt" 2>&1
ldd build/openmp_study > "$result_dir/environment/linked_libraries.txt"
sha256sum build/openmp_study > "$result_dir/binary_sha256.txt"
if [[ "$WITH_CUDA" == 1 ]]; then
    make -B cuda "NVCC=$nvcc_command" 2>&1 | tee -a "$result_dir/build_commands.txt"
    nvidia-smi > "$result_dir/environment/gpu_before.txt"
    "$nvcc_command" --version > "$result_dir/environment/nvcc.txt"
    sha256sum build/convolution_cuda >> "$result_dir/binary_sha256.txt"
fi

printf '%s\n' 'round,suite,mode,width,height,kernel,threads,schedule,chunk,summary_file,samples_file,profile_file' > "$result_dir/manifest.csv"

run_cpu() {
    local suite="$1" mode="$2" width="$3" threads="$4" schedule="$5" token="$6"
    local folder="r${round}/$suite" chunk=0 kind="${schedule%%,*}"
    [[ "$kind" == dynamic ]] && chunk="${schedule##*,}"
    [[ "$kind" == guided ]] && chunk=1
    local prefix="$folder/${mode}_${token}_t${threads}_${width}_k${STUDY_KERNEL}"
    printf '\nBatch %s / %s: %s, %s x %s, threads=%s, %s\n' \
        "$round" "$suite" "$mode" "$width" "$width" "$threads" "$schedule"
    ./build/openmp_study "$mode" "$width" "$width" "$STUDY_KERNEL" "$RUNS" "$threads" "$schedule" \
        --samples "$result_dir/${prefix}_samples.csv" | tee "$result_dir/${prefix}.csv"
    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,\n' \
        "$round" "$suite" "$mode" "$width" "$width" "$STUDY_KERNEL" "$threads" "$kind" "$chunk" \
        "${prefix}.csv" "${prefix}_samples.csv" >> "$result_dir/manifest.csv"
}

run_profile() {
    local threads="$1" schedule="$2" token="$3" chunk=0 kind="${2%%,*}"
    [[ "$kind" == dynamic ]] && chunk="${schedule##*,}"
    [[ "$kind" == guided ]] && chunk=1
    local file="r${round}/thread_profiles/${token}_t${threads}.csv"
    printf '  Saving per-thread diagnostics: %s\n' "$file"
    ./build/openmp_study profile "$STUDY_IMAGE" "$STUDY_IMAGE" "$STUDY_KERNEL" \
        "$PROFILE_RUNS" "$threads" "$schedule" > "$result_dir/$file"
    printf '%s,thread_profiles,profile,%s,%s,%s,%s,%s,%s,,,%s\n' \
        "$round" "$STUDY_IMAGE" "$STUDY_IMAGE" "$STUDY_KERNEL" "$threads" "$kind" "$chunk" "$file" \
        >> "$result_dir/manifest.csv"
}

read -r -a image_sizes <<< "$STUDY_SIZES"
for ((round=1; round<=ROUNDS; round++)); do
    mkdir -p "$result_dir/r${round}/"{static_scaling,scheduling,thread_profiles,image_scaling,cuda}
    thread_counts=(1 2 4 6 8 12 16)
    schedule_threads=(4 6 8 12 16)
    schedules=(static dynamic,1 dynamic,16 guided)
    sizes=("${image_sizes[@]}")
    if (( round % 2 == 0 )); then
        thread_counts=(16 12 8 6 4 2 1)
        schedule_threads=(16 12 8 6 4)
        schedules=(guided dynamic,16 dynamic,1 static)
        mapfile -t sizes < <(printf '%s\n' "${image_sizes[@]}" | tac)
    elif (( round > 1 )); then
        schedules=(dynamic,16 guided static dynamic,1)
    fi
    # Baseline measured in each batch; never normalize a new CPU run by old data.
    run_cpu static_scaling serial "$STUDY_IMAGE" 1 static static
    for threads in "${thread_counts[@]}"; do
        run_cpu static_scaling original "$STUDY_IMAGE" "$threads" static static
    done
    # Primary timings first, without any per-thread probes.
    for threads in "${schedule_threads[@]}"; do
        for schedule in "${schedules[@]}"; do
            run_cpu scheduling runtime "$STUDY_IMAGE" "$threads" "$schedule" "${schedule//,/_}"
        done
    done
    # Diagnostic passes separately: do not use these as the speedup timings.
    for threads in "${schedule_threads[@]}"; do
        for schedule in "${schedules[@]}"; do
            run_profile "$threads" "$schedule" "${schedule//,/_}"
        done
    done
    for width in "${sizes[@]}"; do
        modes=(serial original original)
        counts=(1 4 16)
        if (( round % 2 == 0 )); then modes=(original original serial); counts=(16 4 1); fi
        for index in 0 1 2; do
            run_cpu image_scaling "${modes[index]}" "$width" "${counts[index]}" static static
        done
        if [[ "$WITH_CUDA" == 1 ]]; then
            gpu_modes=(basic shared)
            if (( round % 2 == 0 )); then gpu_modes=(shared basic); fi
            for mode in "${gpu_modes[@]}"; do
                prefix="r${round}/cuda/${mode}_${width}_k${STUDY_KERNEL}"
                printf '\nBatch %s / CUDA: %s, %s x %s\n' "$round" "$mode" "$width" "$width"
                ./build/convolution_cuda "$mode" "$width" "$width" "$STUDY_KERNEL" "$RUNS" \
                    --samples "$result_dir/${prefix}_samples.csv" | tee "$result_dir/${prefix}.csv"
                printf '%s,cuda,%s,%s,%s,%s,0,none,0,%s,%s,\n' \
                    "$round" "$mode" "$width" "$width" "$STUDY_KERNEL" "${prefix}.csv" \
                    "${prefix}_samples.csv" >> "$result_dir/manifest.csv"
            done
        fi
    done
done

if [[ "$WITH_CUDA" == 1 ]]; then nvidia-smi > "$result_dir/environment/gpu_after.txt"; fi
"$python_command" scripts/check_openmp_study.py "$result_dir" | tee "$result_dir/audit.txt"
TZ=Asia/Taipei date --iso-8601=seconds > "$result_dir/COMPLETED.txt"
printf '\nCompleted. Data and summaries: %s\n' "$result_dir"
