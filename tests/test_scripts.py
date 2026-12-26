"""Parse the actual shell defaults without launching DeepSpeed or loading weights."""
import subprocess
from pathlib import Path

import pytest
from transformers import HfArgumentParser

from params import CLSArguments, DPOArguments, DataArguments, GRPOArguments, ModelArguments, TrainingArguments


@pytest.mark.parametrize("script", sorted(Path("scripts").glob("finetune*.sh")))
def test_training_script_arguments(script):
    # Capture expanded arguments, including bash arithmetic and quoted LoRA exclusions.
    command = r'''deepspeed() { printf '%s\0' "$@"; }
source "$1" example.json images'''
    argv = subprocess.check_output(["bash", "-c", command, "test", str(script)]).decode().split("\0")[:-1]
    task = Path(argv[0]).stem.removeprefix("train_")
    cls = {"sft": TrainingArguments, "cls": CLSArguments, "dpo": DPOArguments, "grpo": GRPOArguments}[task]
    parser = HfArgumentParser((ModelArguments, DataArguments, cls))
    # argparse validates the fields and types. Dataclass post-init would start the distributed runtime.
    args = parser.parse_args(argv[1:])
    assert Path(args.deepspeed).exists()
    assert args.gradient_accumulation_steps >= 1
    if task == "grpo":
        steps = args.steps_per_generation or args.gradient_accumulation_steps
        assert (args.per_device_train_batch_size * steps) % args.num_generations == 0
    if args.vision_lora:
        assert args.lora_enable and args.freeze_llm and args.freeze_vision_tower
    if "Qwen4-" in args.model_id:
        assert args.trust_remote_code and args.disable_flash_attn2 and not args.use_liger_kernel


def test_legacy_cli_aliases():
    from params import parse_training_args

    _, data, args = parse_training_args(TrainingArguments, [
        "--use_cpu", "True", "--report_to", "none", "--warmup_ratio=0.03",
        "--use_liger", "False", "--preserve_thinking", "False", "--fps", "1.5",
    ])
    assert args.warmup_steps == 0.03 and args.use_liger_kernel is False
    assert data.preserve_thinking is False and data.fps == 1.5
