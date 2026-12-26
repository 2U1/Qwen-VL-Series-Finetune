"""Run the four training CLIs on small random models and real local processor files."""

import argparse
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForImageTextToText

from conftest import tiny_config
from fixtures import prepare_examples
from model.load_model import load_qwen_processor


def prepare_model(source, destination, trust_remote_code):
    ref = AutoConfig.from_pretrained(source)
    proc = load_qwen_processor(source, trust_remote_code=trust_remote_code)
    cfg = tiny_config(ref.model_type, ref.text_config.vocab_size)
    cfg.text_config.eos_token_id = ref.text_config.eos_token_id
    for attr in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
        setattr(cfg, attr, getattr(ref, attr))
    cfg.vision_config.patch_size = proc.image_processor.patch_size
    if ref.model_type == "qwen2_5_vl":
        cfg.vision_config.window_size = 112
    model = AutoModelForImageTextToText.from_config(cfg)
    model.generation_config.eos_token_id = proc.tokenizer.eos_token_id
    model.save_pretrained(destination)
    proc.save_pretrained(destination)


def test_reward(completions, **kwargs):
    # Give random completions distinct rewards to exercise the policy gradient.
    return [float(i % 2) for i in range(len(completions))]


def run_task(task, root, lora, trust_remote_code):
    module = importlib.import_module("train.train_" + task)
    data = str(root / (task + ".json"))
    with TemporaryDirectory(dir=root) as destination:
        argv = [
            task, "--model_id", str(root / "model"), "--trust_remote_code", str(trust_remote_code),
            "--data_path", data, "--eval_path", data, "--output_dir", destination,
            "--max_steps", "1", "--use_cpu", "True", "--report_to", "none", "--bf16", "False",
            "--disable_flash_attn2", "True", "--use_liger_kernel", "False", "--logging_steps", "1",
            "--eval_strategy", "steps", "--eval_steps", "1", "--save_steps", "1", "--disable_tqdm", "True",
            "--per_device_train_batch_size", "2", "--per_device_eval_batch_size", "2",
            "--activation_checkpointing", "True", "--remove_unused_columns", "False",
            "--dataloader_pin_memory", "False", "--nframes", "4", "--video_min_pixels", "3136",
            "--video_max_pixels", "8192",
        ]
        if task == "grpo":
            argv.extend(["--num_generations", "2", "--max_completion_length", "4", "--beta", "0.04"])
        if lora:
            argv.extend([
                "--lora_enable", "True", "--lora_rank", "2", "--lora_namespan_exclude", "['lm_head','embed_tokens']",
                "--freeze_llm", "True", "--freeze_vision_tower", "True", "--freeze_merger", "False",
                "--vision_lora", "True", "--activation_checkpointing_kwargs", '{"use_reentrant": true}',
            ])
        with patch.object(sys, "argv", argv), patch.object(module, "load_reward_funcs", return_value=[test_reward], create=True):
            module.train()
        checkpoint = Path(destination) / "checkpoint-1"
        assert (checkpoint / "trainer_state.json").is_file()
        if lora:
            adapter = load_file(Path(destination) / "adapter_model.safetensors")
            key = next(k for k in adapter if "visual.blocks.0.attn.qkv.lora_B" in k)
            assert torch.isfinite(adapter[key]).all() and adapter[key].abs().sum() > 0, key
            assert torch.equal(load_file(checkpoint / "adapter_model.safetensors")[key], adapter[key])
            assert torch.load(checkpoint / "non_lora_state_dict.bin", weights_only=True)
        print(task, "LoRA" if lora else "full", "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("processor", type=Path, help="Local directory with config, tokenizer and processor files")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--lora-only", action="store_true")
    options = parser.parse_args()
    torch.manual_seed(123)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepare_model(options.processor, root / "model", options.trust_remote_code)
        prepare_examples(root, options.video)
        for lora in ([True] if options.lora_only else [False, True]):
            for mode in ("sft", "cls", "dpo", "grpo"):
                run_task(mode, root, lora, options.trust_remote_code)
