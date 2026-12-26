#!/usr/bin/env bash
# Usage: bash tests/scripts/train_sample.sh sft /local/checkpoint [extra trainer flags]
set -euo pipefail
cd "$(dirname "$0")/../.."
TASK=${1:?Choose sft, cls, dpo or grpo}
MODEL_ID=${2:?Provide a local model directory or model ID}
shift 2
case "$TASK" in
    sft|dpo|cls|grpo) ;;
    *) echo "Unknown task $TASK" >&2; exit 2 ;;
esac
export PYTHONPATH="src:${PYTHONPATH:-}" TOKENIZERS_PARALLELISM=false
mkdir -p tests/.runs
RUN_DIR=$(mktemp -d "tests/.runs/${TASK}.XXXXXXXX")
echo "Run directory $RUN_DIR"

fixture_args=(--output-dir "$RUN_DIR/inputs")
options=()
if [[ "${VIDEO:-0}" == 1 ]]; then
    fixture_args+=(--video)
    options+=(--nframes 4 --video_min_pixels 3136 --video_max_pixels 8192)
fi
python tests/fixtures.py "${fixture_args[@]}"
DATA_PATH="$RUN_DIR/inputs/$TASK.json"
if [[ "$TASK" == grpo ]]; then
    options+=(--num_generations 2 --max_completion_length 16 --beta 0.0)
fi
if [[ "${ZERO_STAGE:-}" == 2 || "${ZERO_STAGE:-}" == 3 ]]; then
    launcher=(deepspeed --num_gpus "${NUM_GPUS:-2}")
    options+=(--deepspeed "scripts/zero${ZERO_STAGE}.json" --bf16 True)
else
    launcher=(python)
    options+=(--use_cpu True --bf16 False)
fi
"${launcher[@]}" "src/train/train_${TASK}.py" \
    --model_id "$MODEL_ID" --data_path "$DATA_PATH" --eval_path "$DATA_PATH" \
    --output_dir "$RUN_DIR/output" --remove_unused_columns False \
    --lora_enable True --vision_lora True --lora_namespan_exclude "['lm_head','embed_tokens']" \
    --lora_rank 4 --lora_alpha 8 --freeze_vision_tower True --freeze_llm True --freeze_merger True \
    --disable_flash_attn2 True --activation_checkpointing True --use_liger_kernel False \
    --per_device_train_batch_size 2 --per_device_eval_batch_size 2 --max_steps 2 \
    --eval_strategy steps --eval_steps 1 --save_steps 1 --logging_steps 1 --report_to none \
    "${options[@]}" "$@"
