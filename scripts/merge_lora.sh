#!/bin/bash

MODEL_NAME="Qwen/Qwen2-VL-7B-Instruct"
# MODEL_NAME="Qwen/Qwen2-VL-2B-Instruct"

export PYTHONPATH=src:$PYTHONPATH

python src/merge_lora_weights.py \
    --model-path /path/to/your/adapter \
    --model-base $MODEL_NAME  \
    --save-model-path /path/to/your/merged/model \
    --safe-serialization
