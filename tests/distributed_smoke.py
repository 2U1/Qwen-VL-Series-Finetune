"""Two ranks use different modalities. Run directly for CPU or via torchrun for ZeRO-3."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from conftest import MODEL_TYPES, image_batch
from model.load_model import apply_qwen_vl_monkey_patches
from test_vision_lora import vision_lora_model


def step(rank, model_type, zero3):
    torch.manual_seed(43)
    apply_qwen_vl_monkey_patches(model_type)
    model = vision_lora_model(model_type, True)
    if zero3:
        import deepspeed
        from deepspeed.utils import safe_get_full_grad
        from train.setup_model import _register_zero3_external_parameters

        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        model = model.to(device)
        _register_zero3_external_parameters(model)
        config = {
            "train_micro_batch_size_per_gpu": 1, "gradient_accumulation_steps": 1,
            # Tiny LoRA embeddings and conv1d weights would otherwise stay unsharded.
            "zero_optimization": {"stage": 3, "stage3_param_persistence_threshold": 0},
            "bf16": {"enabled": True}, "zero_allow_untested_optimizer": True,
        }
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        engine, *_ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
        # GRPO with ds3_gather_for_generation=False calls generate on the unwrapped model.
        prompt = {k: v.to(device) for k, v in image_batch().items()}
        tokens = model.eval().generate(**prompt, min_new_tokens=2, max_new_tokens=2, use_cache=True, synced_gpus=True)
        assert tokens.size(1) == prompt["input_ids"].size(1) + 2
        model.train()
    else:
        device = torch.device("cpu")
        engine = DistributedDataParallel(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for iteration in range(2):
        if rank == iteration:
            batch = image_batch()
        else:
            batch = {"input_ids": torch.tensor([[1, 2, 3, 4, 12, 13, 14, 15]])}
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        labels[:, :5] = -100
        loss = engine(**batch, labels=labels).loss
        if zero3:
            engine.backward(loss)
        else:
            loss.backward()
        param = next(p for n, p in model.named_parameters() if "visual.blocks.0.attn.qkv.lora_B" in n)
        grad = safe_get_full_grad(param) if zero3 else param.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
        if zero3:
            engine.step()
        else:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    if rank == 0:
        print(f"{model_type} passed", flush=True)


def run(rank, init_method, zero3, families):
    if zero3:
        import deepspeed

        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        deepspeed.init_distributed(dist_backend="nccl")
    else:
        dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2)
    try:
        assert dist.get_world_size() == 2
        for family in families:
            step(rank, family, zero3)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zero3", action="store_true")
    parser.add_argument("--models", nargs="+", choices=MODEL_TYPES, default=MODEL_TYPES)
    args = parser.parse_args()
    if args.zero3:
        run(int(os.environ["RANK"]), None, True, args.models)
    else:
        with TemporaryDirectory() as temp:
            torch.multiprocessing.spawn(
                run, args=(Path(temp, "init").as_uri(), False, args.models), nprocs=2
            )
