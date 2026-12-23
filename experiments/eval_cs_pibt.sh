#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

models=(BASE_PRETRAINED STACKING2_PRETRAINED GRU_PRETRAINED)
if [[ ${1:-} == --all ]]; then
    models+=(STACKING3_PRETRAINED BASE_FINETUNED STACKING2_FINETUNED
             STACKING3_FINETUNED GRU_FINETUNED)
    shift
fi

check_models "${models[@]}"
for model in "${models[@]}"; do
    run_eval "$model" sampling false "$@"
    run_eval "$model" sampling true "$@"
done
