#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

models=(BASE_PRETRAINED)
plot_args=("$OUTPUT_DIR")
if [[ ${1:-} == --all ]]; then
    models+=(BASE_FINETUNED)
    plot_args+=(--all)
    shift
fi

check_models "${models[@]}"
for model in "${models[@]}"; do
    for preference in argmax sampling heuristic_random heuristic_gnn; do
        run_eval "$model" "$preference" true "$@"
    done
done

uv run scripts/plot_benchmark.py "${plot_args[@]}"
