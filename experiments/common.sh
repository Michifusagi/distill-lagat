#!/usr/bin/env bash
# Run from the repository root so Hydra resolves the benchmark data paths.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

REPO_ROOT=${REPO_ROOT:-"$HOME/dev"}
experiment=${0##*/}
OUTPUT_DIR=${OUTPUT_DIR:-"outputs/experiments/$(date +%Y-%m-%d_%H-%M-%S)_${experiment%.sh}"}

BASE_PRETRAINED=${BASE_PRETRAINED:-"$REPO_ROOT/distill-lagat/outputs/train/30k-p2-p6-p7-300ep-efficient/loss_best.pt"}
BASE_FINETUNED=${BASE_FINETUNED:-"$REPO_ROOT/distill-lagat/outputs/train/base-dense-maze-1500-finetune/loss_best.pt"}
GRU_PRETRAINED=${GRU_PRETRAINED:-"$REPO_ROOT/distill-lagat-gru/outputs/train/30k-p2-p6-p7-300ep-from-yoiyami/loss_best.pt"}
GRU_FINETUNED=${GRU_FINETUNED:-"$REPO_ROOT/distill-lagat-gru/outputs/train/gru-dense-maze-1500-finetune/loss_best.pt"}
STACKING2_PRETRAINED=${STACKING2_PRETRAINED:-"$REPO_ROOT/distill-lagat-stacking/outputs/train/30k-p2-p6-p7-300ep/loss_best.pt"}
STACKING2_FINETUNED=${STACKING2_FINETUNED:-"$REPO_ROOT/distill-lagat-stacking/outputs/train/stacking-dense-maze-1500-finetune/loss_best.pt"}
STACKING3_PRETRAINED=${STACKING3_PRETRAINED:-"$REPO_ROOT/distill-lagat-stacking/outputs/train/30k-p2-p6-p7-stack3-300ep/loss_best.pt"}
STACKING3_FINETUNED=${STACKING3_FINETUNED:-"$REPO_ROOT/distill-lagat-stacking/outputs/train/stacking3-dense-maze-1500-finetune/loss_best.pt"}

check_models() {
    local key file
    for key in "$@"; do
        for file in "${!key}" "${!key}_hypra.yaml"; do
            if [[ ! -f "$file" ]]; then
                printf 'Missing file for %s: %s\n' "$key" "$file" >&2
                return 1
            fi
        done
    done
}

run_eval() {
    local key=$1 selection=$2 cs_pibt=$3
    shift 3
    local label variant argmax=false collision=naive
    label=$(printf '%s' "$key" | tr '[:upper:]' '[:lower:]')
    variant=${label%%_*}
    # The checkpoint metadata supplies stack_size for both stacking variants.
    if [[ $variant == stacking* ]]; then variant=stacking; fi
    if [[ $selection == argmax ]]; then argmax=true; fi
    if [[ $cs_pibt == true ]]; then collision=cs_pibt; fi
    local output="$OUTPUT_DIR/$label/${selection}_${collision}"

    # Leave defaults to eval_benchmark.yaml and forward optional Hydra overrides.
    if [[ -n ${DEVICE:-} ]]; then set -- "device=$DEVICE" "$@"; fi
    if [[ -n ${SEED:-} ]]; then set -- "seed=$SEED" "$@"; fi
    if [[ -n ${TEMPERATURE:-} ]]; then set -- "run_model.sampling_temperature=$TEMPERATURE" "$@"; fi
    printf 'Evaluating %s -> %s\n' "${!key}" "$output"
    uv run scripts/eval_benchmark.py "$@" \
        "model.variant=$variant" \
        "model.fpath='${!key}'" \
        "run_model.preference=$selection" \
        "run_model.argmax=$argmax" \
        "run_model.cs_pibt=$cs_pibt" \
        "hydra.run.dir='$output'"
}
