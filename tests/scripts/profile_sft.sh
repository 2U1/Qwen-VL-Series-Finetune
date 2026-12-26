#!/usr/bin/env bash
# Compare native and assistant-only logits in fresh two-rank jobs. No checkpoints are written.
set -euo pipefail
cd "$(dirname "$0")/../.."
model=${1:?Supply a Qwen2-VL or Qwen2.5-VL checkpoint}
shift
export PYTHONPATH="src:${PYTHONPATH:-}" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p tests/.runs
root=$(mktemp -d tests/.runs/profile.XXXXXXXX)
echo "Run directory $root"
ds=${DEEPSPEED_CONFIG:-scripts/zero3.json}
if [[ -n ${LF_PYTHON:-} && $# != 0 ]]; then
    echo "Extra trainer flags only apply to this repository. Omit them when comparing frameworks." >&2
    exit 2
fi
if [[ -n ${LF_PYTHON:-} || ${OCR:-0} == 1 ]]; then
    python tests/fixtures.py --output-dir "$root" --ocr
else
    python tests/fixtures.py --output-dir "$root"
fi
for sparse in ${MODES:-False True}; do
    python -m torch.distributed.run --standalone --nproc-per-node 2 tests/profile_sft.py \
        --model_id "$model" --data_path "$root/sft.json" --output_dir "$root/output-$sparse" \
        --deepspeed "$ds" --bf16 True --remove_unused_columns False \
        --disable_flash_attn2 True --activation_checkpointing True --use_liger_kernel False \
        --image_min_pixels 401408 --image_max_pixels 1003520 --max_seq_length 8192 \
        --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --learning_rate 1e-5 \
        --max_steps 10 --logging_steps 1 --disable_tqdm True --report_to none --save_strategy no \
        --assistant_only_logits "$sparse" "$@" 2>&1 | tee "$root/run-$sparse.log"
done
if [[ -n ${LF_PYTHON:-} ]]; then
    "$LF_PYTHON" -m torch.distributed.run --standalone --nproc-per-node 2 tests/profile_sft.py \
        llamafactory "$model" "$root" "$ds" 2>&1 | tee "$root/llamafactory.log"
fi
