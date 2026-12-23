#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

models=(
    BASE_PRETRAINED BASE_FINETUNED
    GRU_PRETRAINED GRU_FINETUNED
    STACKING2_PRETRAINED STACKING2_FINETUNED
    STACKING3_PRETRAINED STACKING3_FINETUNED
)
check_models "${models[@]}"
for model in "${models[@]}"; do
    for cs_pibt in false true; do
        run_eval "$model" argmax "$cs_pibt" "$@"
    done
done
