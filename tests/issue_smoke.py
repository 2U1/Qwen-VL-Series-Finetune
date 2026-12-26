"""Two-rank training regression checks. Launch with tests/scripts/run_issues.sh."""

import importlib
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.distributed as dist
from safetensors import safe_open
from transformers import TrainerCallback

from fixtures import prepare_examples


def prepare(root, model):
    prepare_examples(root, video=False)
    prepare_examples(root / "video", video=True)
    # #243: only one rank has media. #193: image and video preference pairs.
    sft = root / "sft.json"
    image = json.loads(sft.read_text())[0]
    text = {"conversations": [{"from": "human", "value": "Say green."}, {"from": "gpt", "value": "green"}]}
    sft.write_text(json.dumps([image, text]))
    dpo = root / "dpo.json"
    video = json.loads((root / "video/dpo.json").read_text())[0]
    dpo.write_text(json.dumps([json.loads(dpo.read_text())[0], video]))
    if os.getenv("TINY") == "1":
        from processor_smoke import prepare_model

        torch.manual_seed(42)
        prepare_model(model, root / "model", os.getenv("TRUST_REMOTE_CODE", "").lower() in ("1", "true"))


def visual_weight(directory, target):
    pattern = "model*.safetensors" if target.endswith(".weight") else "adapter_model.safetensors"
    for path in directory.glob(pattern):
        with safe_open(path, framework="pt") as weights:
            for key in weights.keys():
                if target in key and ("lora_B" in key or target.endswith(".weight")):
                    return weights.get_tensor(key)
    raise AssertionError(f"Missing {target} in {directory}")


def check_checkpoint(directory, step, target, freeze_merger):
    checkpoint = directory / f"checkpoint-{step}"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    assert state["global_step"] == step
    losses = [row["eval_loss"] for row in state["log_history"] if "eval_loss" in row]
    assert len(losses) == step and all(map(math.isfinite, losses)), losses
    weight = visual_weight(checkpoint, target)
    assert torch.isfinite(weight).all() and weight.abs().sum() > 0
    assert torch.equal(weight, visual_weight(directory, target))
    if step > 1:
        assert not torch.equal(weight, visual_weight(directory / f"checkpoint-{step - 1}", target))
    if "lora_B" not in target:
        return
    if freeze_merger:
        # The public vision LoRA example uses adapters on the merger too.
        merger = visual_weight(checkpoint, "visual.merger.")
        assert torch.isfinite(merger).all() and merger.abs().sum() > 0
        return
    # #219 and #132: a complete full-weight merger must be saved once per checkpoint.
    extras = torch.load(checkpoint / "non_lora_state_dict.bin", map_location="cpu", weights_only=True)
    merger = [p for name, p in extras.items() if "visual.merger." in name]
    assert merger and all(p.numel() and torch.isfinite(p).all() for p in merger)


class CheckResume(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        assert state.global_step == args.max_steps - 1, (state.global_step, args.max_steps)


def use_input_pairs(trainer):
    # #193 used a custom DPO dataset. Hold text and grids fixed and change
    # only the normalized pixels of the rejected example in each pair.
    concatenate = trainer.concatenated_inputs

    def pair_inputs(batch, padding_value):
        batch = {**batch, "rejected_input_ids": batch["chosen_input_ids"],
                 "rejected_attention_mask": batch["chosen_attention_mask"]}
        pair = concatenate(batch, padding_value)
        for key in ("pixel_values", "pixel_values_videos"):
            if key in pair:
                pair[key] = torch.cat([batch[key], -batch[key]], dim=0)
        return pair

    trainer.concatenated_inputs = pair_inputs


def checked_train(trainer):
    from train.train_utils import train_and_save

    assert dist.is_initialized() and dist.get_world_size() == 2
    no_save = os.getenv("NO_SAVE") == "1"
    if not no_save:
        trainer.add_callback(CheckResume())
    if os.getenv("INPUT_PAIRS") == "1":
        use_input_pairs(trainer)
    # Observe the local gradient before DeepSpeed reduces and clears .grad.
    target = "visual.blocks.0.attn.qkv." + ("lora_B" if trainer.args.lora_enable else "weight")
    param = next(p for name, p in trainer.model.named_parameters() if target in name)
    assert param.requires_grad
    norms = []
    handle = param.register_hook(lambda grad: norms.append(grad.detach().float().norm()))
    try:
        if no_save:
            # Exercise repeated generation and recomputation without exporting a large model.
            trainer.train()
            assert trainer.state.global_step == 2 and len(norms) >= 2
            if trainer.args.activation_checkpointing:
                assert trainer.model.is_activation_checkpointing
        else:
            train_and_save(trainer)
    finally:
        handle.remove()
    device = trainer.accelerator.device
    norm = torch.stack(norms).sum() if norms else torch.zeros((), device=device)
    print(f"rank={dist.get_rank()} step={trainer.state.global_step} {target}_grad_norm={norm.item():.6g}"
          + (f" peak_MiB={torch.cuda.max_memory_allocated(device) / 2**20:.1f}" if device.type == "cuda" else ""),
          flush=True)
    # Each DPO rank has real media. One SFT rank deliberately has none.
    dist.all_reduce(norm, op=dist.ReduceOp.MIN if hasattr(trainer, "concatenated_inputs") else dist.ReduceOp.SUM)
    assert torch.isfinite(norm) and norm > 0, norm
    if no_save:
        print(f"PASS backward rank={dist.get_rank()} norms={[n.item() for n in norms]}", flush=True)
    elif dist.get_rank() == 0:
        check_checkpoint(Path(trainer.args.output_dir), trainer.state.global_step, target, trainer.args.freeze_merger)
        print(f"PASS checkpoint-{trainer.state.global_step}", flush=True)
    dist.barrier()


if __name__ == "__main__":
    task = sys.argv.pop(1)
    if task == "prepare":
        prepare(Path(sys.argv[1]), sys.argv[2])
    else:
        module = importlib.import_module("train.train_" + task)
        # #257 and #217: ensure the two local GRPO generations receive different rewards.
        from processor_smoke import test_reward

        with patch.object(module, "train_and_save", checked_train), patch.object(
            module, "load_reward_funcs", return_value=[test_reward], create=True
        ):
            module.train()
        dist.destroy_process_group()
