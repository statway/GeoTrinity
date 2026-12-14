#!/usr/bin/env bash
# Run each Rat baseline in its own Pixi environment under baselines/pixi.toml.
set -euo pipefail

mode=full
output_root="${RAT_OUTPUT_ROOT:-}"
device=auto
runner_args=()

while (($#)); do
    case "$1" in
        -h|--help)
            printf '%s\n' \
                'Usage: bash baselines/rat/run_all.sh [common Rat options]' \
                'Defaults: full mode, four animals, seeds 123/456/789, GPUs 0,1.' \
                'Options: --mode full|eval|export-hidden --rats achilles buddy cicero gatsby' \
                '         --seed N | --seeds 123 456 789 --device auto|cpu|cuda' \
                '         --data-root PATH --output-root PATH --skip-complete' \
                'Environment: RAT_GPU_IDS=0,1 RAT_OUTPUT_ROOT=PATH' \
                'T-PHATE runs last on CPU in full mode; eval/export-hidden skip T-PHATE.'
            exit 0
            ;;
        --mode)
            if (($# < 2)) || [[ -z "$2" || "$2" == --* ]]; then
                printf 'Expected full, eval, or export-hidden after --mode\n' >&2; exit 2
            fi
            mode="$2"; shift 2 ;;
        --mode=*)
            mode="${1#*=}"; shift ;;
        --output-root|--device)
            if (($# < 2)) || [[ -z "$2" || "$2" == --* ]]; then
                printf 'Missing value after %s\n' "$1" >&2; exit 2
            fi
            if [[ "$1" == --output-root ]]; then output_root="$2"; else device="$2"; fi
            shift 2 ;;
        --output-root=*)
            output_root="${1#*=}"; shift ;;
        --device=*)
            device="${1#*=}"; shift ;;
        --epochs|--epochs=*|--max-iterations|--max-iterations=*|--patience|--patience=*|--balance|--balance=*)
            printf '%s is algorithm-specific; pass it to baselines/rat/run_<method>.py.\n' "$1" >&2
            exit 2 ;;
        *)
            runner_args+=("$1"); shift ;;
    esac
done

if [[ "$mode" != full && "$mode" != eval && "$mode" != export-hidden ]]; then
    printf 'Unsupported mode: %s; select full, eval, or export-hidden\n' "$mode" >&2
    exit 2
fi
if [[ "$device" != auto && "$device" != cpu && "$device" != cuda ]]; then
    printf 'Unsupported device: %s; select auto, cpu, or cuda\n' "$device" >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
baselines_dir="$(cd -- "$script_dir/.." && pwd)"
project_root="$(cd -- "$baselines_dir/.." && pwd)"
gpu_selection="${RAT_GPU_IDS:-${RAT_GPU_ID:-0,1}}"
if [[ ! "$gpu_selection" =~ ^[0-9]+(,[0-9]+)?$ ]]; then
    printf 'Select one or two GPU indices, e.g. RAT_GPU_IDS=0,1\n' >&2
    exit 2
fi
IFS=',' read -r -a gpu_ids <<< "$gpu_selection"
if ((${#gpu_ids[@]} == 2)) && [[ "${gpu_ids[0]}" == "${gpu_ids[1]}" ]]; then
    printf 'GPU indices must be distinct\n' >&2
    exit 2
fi
output_root="${output_root:-$project_root/results/rat}"
mkdir -p -- "$output_root"
output_root="$(cd -- "$output_root" && pwd)"
log_dir="$output_root/logs/$mode"
mkdir -p -- "$log_dir"
exec 9> "$log_dir/run_all_rat.lock"
if ! flock -n 9; then
    printf 'Another Rat batch (%s) is using this output directory: %s\n' "$mode" "$output_root" >&2
    exit 1
fi

set -m
cleanup() {
    local worker
    trap '' INT TERM
    for worker in $(jobs -pr); do
        kill -TERM -- "-$worker" 2>/dev/null || true
    done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

methods=(cebra marble bcne)
if [[ "$mode" == full ]]; then methods+=(tphate); fi
for method in "${methods[@]}"; do
    rm -f -- "$log_dir/$method.exitcode"
done
printf 'Output: %s\nMode: %s\nGPUs: %s (T-PHATE uses CPU)\n' "$output_root" "$mode" "$gpu_selection"

run_method() {
    local method="$1" gpu_id="$2" status=0 method_device="$device"
    shift 2
    if [[ "$method" == tphate ]]; then method_device=cpu; fi
    printf '\nRunning %s (%s) in Pixi env %s, CUDA_VISIBLE_DEVICES=%s\n' "$method" "$mode" "$method" "$gpu_id"
    if [[ "$method" == bcne ]]; then
        if ! pixi run --manifest-path "$baselines_dir/pixi.toml" -e bcne \
            bcne-install > "$log_dir/bcne-install.log" 2>&1; then
            status=$?
            printf '%s\n' "$status" > "$log_dir/$method.exitcode"
            printf 'BCNE source download failed; see %s/bcne-install.log\n' "$log_dir" >&2
            return 0
        fi
    fi
    if [[ "$mode" == export-hidden ]]; then
        if pixi run --manifest-path "$baselines_dir/pixi.toml" -e "$method" \
            env CUDA_VISIBLE_DEVICES="$gpu_id" PYTHONUNBUFFERED=1 \
            python "$script_dir/common.py" "$method" \
            --output-root "$output_root" "$@" 2>&1 | tee "$log_dir/$method.log"; then
            printf '%s hidden export completed\n' "$method"
        else
            status=$?
            printf '%s hidden export failed; see %s/%s.log\n' "$method" "$log_dir" "$method" >&2
        fi
    else
        if pixi run --manifest-path "$baselines_dir/pixi.toml" -e "$method" \
            env CUDA_VISIBLE_DEVICES="$gpu_id" PYTHONUNBUFFERED=1 \
            python "$script_dir/run_${method}.py" \
            --mode "$mode" --output-root "$output_root" --device "$method_device" "$@" 2>&1 | tee "$log_dir/$method.log"; then
            printf '%s completed\n' "$method"
        else
            status=$?
            printf '%s failed; see %s/%s.log\n' "$method" "$log_dir" "$method" >&2
        fi
    fi
    printf '%s\n' "$status" > "$log_dir/$method.exitcode"
}

gpu_methods=(cebra marble bcne)
workers=()
for slot in "${!gpu_ids[@]}"; do
    (
        set +m
        for ((index=slot; index<${#gpu_methods[@]}; index+=${#gpu_ids[@]})); do
            run_method "${gpu_methods[index]}" "${gpu_ids[slot]}" "${runner_args[@]}"
        done
    ) &
    workers+=("$!")
done
worker_failed=0
for worker in "${workers[@]}"; do
    if ! wait "$worker"; then worker_failed=1; fi
done
if [[ "$mode" == full ]]; then
    (
        set +m
        run_method tphate -1 "${runner_args[@]}"
    ) &
    if ! wait "$!"; then worker_failed=1; fi
else
    printf '\nSkipping T-PHATE in mode=%s (only full mode is supported).\n' "$mode"
fi

failed=()
for method in "${methods[@]}"; do
    if [[ ! -f "$log_dir/$method.exitcode" ]] || [[ "$(cat "$log_dir/$method.exitcode")" != 0 ]]; then
        failed+=("$method")
    fi
done
if ((worker_failed)); then
    printf '\nA worker exited unexpectedly; check %s\n' "$log_dir" >&2
    exit 1
fi
if ((${#failed[@]})); then
    printf '\nFailed methods: %s\n' "${failed[*]}" >&2
    exit 1
fi
printf '\nAll %d Rat methods completed (mode=%s): %s\n' "${#methods[@]}" "$mode" "$output_root"
