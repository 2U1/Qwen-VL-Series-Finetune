"""Measure full SFT with real weights. Use tests/scripts/profile_sft.sh on CUDA."""

import hashlib
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist
from transformers import TrainerCallback


class Profile(TrainerCallback):
    def on_train_begin(self, args, state, control, model, **kwargs):
        assert state.global_step == 0 and state.max_steps > 2
        self.times = []

        def show_batch(module, positional, inputs):
            ids, labels = inputs["input_ids"], inputs["labels"]
            digest = hashlib.sha256()
            for key in ("input_ids", "labels", "image_grid_thw", "pixel_values"):
                digest.update(inputs[key].detach().cpu().contiguous().view(torch.uint8).numpy())
            print(f"batch rank={dist.get_rank()} tokens={ids.numel()} targets={labels.ne(-100).sum().item()} "
                  f"patches={inputs['pixel_values'].shape[0]} digest={digest.hexdigest()[:12]}", flush=True)
            handle.remove()

        handle = model.register_forward_pre_hook(show_batch, with_kwargs=True)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step < 2:
            return
        torch.cuda.synchronize()
        now = perf_counter()
        if state.global_step == 2:
            torch.cuda.reset_peak_memory_stats()
        else:
            self.times.append(now - self.start)
        self.start = now
        if state.global_step == state.max_steps:
            print(f"profile rank={dist.get_rank()} steps={len(self.times)} "
                  f"median_ms={median(self.times) * 1000:.1f} mean_ms={sum(self.times) * 1000 / len(self.times):.1f} "
                  f"allocated_MiB={torch.cuda.max_memory_allocated() / 2**20:.1f} "
                  f"reserved_MiB={torch.cuda.max_memory_reserved() / 2**20:.1f}", flush=True)


def measure(trainer):
    trainer.add_callback(Profile())
    trainer.train()


def measure_llamafactory(model, directory, config):
    # Optional, separate environment with llamafactory==0.9.5.
    from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer
    from llamafactory.train.tuner import run_exp

    args = dict(
        model_name_or_path=model, stage="sft", do_train=True, finetuning_type="full",
        freeze_vision_tower=False, freeze_multi_modal_projector=False, freeze_language_model=False,
        flash_attn="sdpa", image_min_pixels=401408, image_max_pixels=1003520, dataset_dir=directory,
        dataset="bench", template="qwen2_vl", cutoff_len=8192, disable_gradient_checkpointing=False,
        use_reentrant_gc=True, output_dir=directory + "/lf-output", max_steps=10, save_strategy="no",
        logging_steps=1, report_to="none", disable_tqdm=True, bf16=True, per_device_train_batch_size=1,
        optim="adamw_torch", gradient_accumulation_steps=1, learning_rate=1e-5, deepspeed=config,
    )
    with patch.object(CustomSeq2SeqTrainer, "save_model", lambda *a, **kw: None):
        run_exp(args, callbacks=[Profile()])


if __name__ == "__main__":
    if sys.argv[1] == "llamafactory":
        measure_llamafactory(*sys.argv[2:])
    else:
        from train import train_sft

        # Keep the normal training loop. Skip the final export.
        with patch.object(train_sft, "train_and_save", measure):
            train_sft.train()
        dist.destroy_process_group()
