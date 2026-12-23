#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

models=(BASE_PRETRAINED BASE_FINETUNED)
check_models "${models[@]}"
for model in "${models[@]}"; do
    for argmax in true false; do
        run_eval "$model" "$argmax" true "$@"
    done
done
