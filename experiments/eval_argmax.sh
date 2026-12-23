#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

models=(BASE_PRETRAINED)
if [[ ${1:-} == --all ]]; then
    models+=(BASE_FINETUNED)
    shift
fi

check_models "${models[@]}"
for model in "${models[@]}"; do
    for preference in argmax sampling heuristic_random heuristic_gnn; do
        run_eval "$model" "$preference" true "$@"
    done
done

printf 'Results saved in %s\n' "$OUTPUT_DIR"
