#!/usr/bin/env bash
# Two ranks, two independent jobs. Use TINY=1 for a local processor without weights.
set -euo pipefail
cd "$(dirname "$0")/../.."
task=${1:?Choose sft, dpo, grpo or cls}
model=${2:?Supply a local model path or model ID}
shift 2
case "$task" in
    sft|dpo|grpo|cls) ;;
    *) echo "Unknown task $task" >&2; exit 2 ;;
esac
export PYTHONPATH="src:${PYTHONPATH:-}" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
launch=(--standalone)
case "${ZERO_STAGE:-3}" in
    2|3) runtime=(--deepspeed "scripts/zero${ZERO_STAGE:-3}.json" --bf16 True) ;;
    ddp) runtime=(--bf16 True --ddp_find_unused_parameters False) ;;
    cpu) runtime=(--use_cpu True --bf16 False)
         if [[ $(uname -s) == Darwin ]]; then
             export GLOO_SOCKET_IFNAME=lo0
             # macOS may reverse-resolve the standalone rendezvous address to an unusable hostname.
             port=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
             launch=(--master-addr 127.0.0.1 --master-port "$port")
         fi ;;
    *) echo 'Use ZERO_STAGE=cpu, ddp, 2 or 3' >&2; exit 2 ;;
esac
mkdir -p tests/.runs
root=$(mktemp -d "tests/.runs/issues-$task.XXXXXXXX")
echo "Run directory $root"
python tests/issue_smoke.py prepare "$root" "$model"
if [[ "${TINY:-0}" == 1 ]]; then model="$root/model"; fi
batch=1
if [[ "$task" == grpo ]]; then
    batch=2
    runtime+=(--num_generations 2 --max_completion_length 8 --beta 0.04)
fi
steps=(1 2)
if [[ "${NO_SAVE:-0}" == 1 ]]; then
    steps=(2)
    runtime+=(--save_strategy no --eval_strategy no)
fi
for step in "${steps[@]}"; do
    python -m torch.distributed.run "${launch[@]}" --nproc-per-node 2 tests/issue_smoke.py "$task" \
        --model_id "$model" --trust_remote_code "${TRUST_REMOTE_CODE:-False}" \
        --data_path "$root/$task.json" --eval_path "$root/$task.json" --output_dir "$root/output" \
        --remove_unused_columns False --lora_enable True --vision_lora True \
        --freeze_llm True --freeze_vision_tower True --freeze_merger False \
        --lora_rank 4 --lora_alpha 8 --lora_namespan_exclude "['lm_head','embed_tokens']" \
        --activation_checkpointing True --disable_flash_attn2 True --use_liger_kernel False \
        --per_device_train_batch_size "$batch" --per_device_eval_batch_size "$batch" \
        --eval_strategy steps --eval_steps 1 --save_steps 1 --logging_steps 1 --max_steps "$step" \
        --lr_scheduler_type constant --learning_rate 0.0001 --report_to none --disable_tqdm True \
        --nframes 4 --video_min_pixels 3136 --video_max_pixels 8192 --ddp_timeout 180 \
        "${runtime[@]}" "$@" 2>&1 | tee "$root/step-$step.log"
done
