#!/usr/bin/env bash
# Review the official processor code before opting in to --trust_remote_code.
# Usage: bash scripts/finetune_qwen4.sh train.json /path/to/media [extra Trainer options]
set -euo pipefail

DATA_PATH=${1:?Provide a training JSON file}
IMAGE_FOLDER=${2:?Provide a media directory}
shift 2
export PYTHONPATH="src:${PYTHONPATH:-}"

deepspeed src/train/train_sft.py \
    --model_id Qwen/Qwen4-35B-A3B \
    --trust_remote_code True \
    --deepspeed scripts/zero3_offload.json \
    --data_path "$DATA_PATH" --image_folder "$IMAGE_FOLDER" \
    --output_dir output/qwen4_lora \
    --remove_unused_columns False \
    --lora_enable True --vision_lora True \
    --freeze_llm True --freeze_vision_tower True --freeze_merger True \
    --lora_namespan_exclude "['lm_head', 'embed_tokens']" \
    --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 \
    --bf16 True --disable_flash_attn2 True --use_liger_kernel False \
    --activation_checkpointing True --assistant_only_logits True \
    --image_min_pixels $((128 * 32 * 32)) --image_max_pixels $((768 * 32 * 32)) \
    --max_seq_length 4096 --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 --num_train_epochs 1 \
    --learning_rate 1e-4 --warmup_steps 0.03 --lr_scheduler_type cosine \
    --logging_steps 1 --save_steps 200 --save_total_limit 2 \
    --report_to tensorboard "$@"
