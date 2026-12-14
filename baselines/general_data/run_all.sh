#!/usr/bin/env bash
# Run general-data baselines in their isolated Pixi environments (`dr` and `ww`).
# Usage:
#   bash baselines/general_data/run_all.sh [options]
set -euo pipefail

baselines_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
project_root="$(cd -- "$baselines_dir/.." && pwd)"
output_root="${GENERAL_DATA_OUTPUT_ROOT:-$project_root/results/general_data}"
seeds=(123 456 789)
manifold_seeds=(123)
tasks=(manifold transformer_ae wormhole agnews)
device="auto"
skip_complete=0

while (($#)); do
    case "$1" in
        -h|--help)
            printf '%s\n' \
                'Usage: bash baselines/general_data/run_all.sh [options]' \
                'Tasks: manifold (dr), transformer_ae (dr), wormhole (ww), agnews (dr)' \
                'Options:' \
                '  --output PATH             Output root (default: results/general_data)' \
                '  --tasks TASK...           Subset of: manifold transformer_ae wormhole agnews' \
                '  --seeds N...              Seeds for wormhole/transformer_ae/agnews (default: 123 456 789)' \
                '  --manifold-seeds N...     Seeds for 60k MNIST manifold baselines (default: 123)' \
                '  --device auto|cpu|cuda    Device for transformer_ae (default: auto)' \
                '  --skip-complete           Skip completed runs where supported'
            exit 0
            ;;
        --output)
            output_root="$2"; shift 2 ;;
        --device)
            device="$2"; shift 2 ;;
        --skip-complete)
            skip_complete=1; shift ;;
        --tasks)
            shift; tasks=()
            while (($#)) && [[ "$1" != -* ]]; do
                case "$1" in
                    manifold|transformer_ae|wormhole|agnews) tasks+=("$1") ;;
                    *) printf 'Unknown task: %s\n' "$1" >&2; exit 2 ;;
                esac
                shift
            done ;;
        --seeds)
            shift; seeds=()
            while (($#)) && [[ "$1" != -* ]]; do seeds+=("$1"); shift; done ;;
        --manifold-seeds)
            shift; manifold_seeds=()
            while (($#)) && [[ "$1" != -* ]]; do manifold_seeds+=("$1"); shift; done ;;
        *)
            printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done

for task in "${tasks[@]}"; do
    case "$task" in
        manifold)
            printf '\n>>> [dr] Running MNIST 60k manifold baselines (diffusion_maps, phate, dtne, umap)\n'
            pixi run --manifest-path "$baselines_dir/pixi.toml" -e dr \
                python "$baselines_dir/general_data/run_mnist_manifold.py" \
                --output "$output_root" --seeds "${manifold_seeds[@]}"
            ;;
        transformer_ae)
            printf '\n>>> [dr] Running MNIST Transformer AE baseline\n'
            extra=()
            if ((skip_complete)); then extra+=(--skip-complete); fi
            pixi run --manifest-path "$baselines_dir/pixi.toml" -e dr \
                python "$baselines_dir/general_data/run_mnist_transformer_ae.py" \
                --output "$output_root" --seeds "${seeds[@]}" --device "$device" "${extra[@]}"
            ;;
        wormhole)
            printf '\n>>> [ww] Running MNIST Wasserstein Wormhole baseline\n'
            pixi run --manifest-path "$baselines_dir/pixi.toml" -e ww \
                python "$baselines_dir/general_data/run_mnist_wormhole.py" \
                --output "$output_root" --seeds "${seeds[@]}"
            ;;
        agnews)
            printf '\n>>> [dr] Running MNIST / AG News appendix 2D baselines (diffusion_maps, phate, dtne, tsne, umap)\n'
            pixi run --manifest-path "$baselines_dir/pixi.toml" -e dr \
                python "$baselines_dir/general_data/run_agnews_dr.py" \
                --output "$output_root" --seeds "${seeds[@]}"
            ;;
    esac
done

printf '\nAll requested general-data baselines completed: %s\n' "$output_root"
