from types import SimpleNamespace

import pytest
import torch
from transformers import AutoModelForImageTextToText

from conftest import MODEL_TYPES, image_batch, tiny_config
from train.setup_model import _configure_backbone, add_adapters, configure_checkpointing


def vision_lora_model(model_type, checkpointing, *, freeze_merger=True):
    model = AutoModelForImageTextToText.from_config(tiny_config(model_type))
    args = SimpleNamespace(
        activation_checkpointing=checkpointing is not None,
        activation_checkpointing_kwargs={"use_reentrant": checkpointing} if checkpointing is not None else {},
        freeze_llm=True, freeze_vision_tower=True, freeze_merger=freeze_merger,
        unfreeze_topk_vision=0, unfreeze_topk_llm=0, vision_lora=True,
        lora_namespan_exclude="['lm_head', 'embed_tokens']", num_lora_modules=-1,
        lora_rank=2, lora_alpha=4, lora_dropout=0, lora_bias="none", use_dora=False,
    )
    _configure_backbone(model, args)
    configure_checkpointing(model, args)
    model = add_adapters(model, args)
    if args.activation_checkpointing:
        model.activation_checkpointing_enable(activation_checkpointing_kwargs=args.activation_checkpointing_kwargs)
    return model.train()


@pytest.mark.parametrize("model_type", MODEL_TYPES)
@pytest.mark.parametrize("checkpointing", [None, False, True], ids=["off", "nonreentrant", "reentrant"])
def test_vision_lora_gradients(model_type, checkpointing):
    torch.manual_seed(123)
    model = vision_lora_model(model_type, checkpointing)
    batch = image_batch()
    labels = batch["input_ids"].clone()
    labels[:, :5] = -100
    model(**batch, labels=labels).loss.backward()
    visual = dict(model.get_base_model().model.visual.named_parameters())
    grads = {name: param.grad for name, param in visual.items() if "blocks." in name and "lora_" in name}
    assert grads
    assert all(g is not None and torch.isfinite(g).all() for g in grads.values())
    # LoRA A can have zero gradient at initialization because B starts at zero.
    assert any("attn.qkv.lora_B" in name and g.abs().sum() > 0 for name, g in grads.items())
    assert all(p.grad is None for name, p in visual.items() if "lora_" not in name)


def test_zero3_checkpointing_and_liger_defaults(monkeypatch):
    from train import setup_model as setup

    monkeypatch.setattr(setup, "is_deepspeed_zero3_enabled", lambda: True)
    model = AutoModelForImageTextToText.from_config(tiny_config("qwen3_5"))
    args = SimpleNamespace(
        activation_checkpointing=True, activation_checkpointing_kwargs=None, vision_lora=True,
        unfreeze_topk_vision=0, use_liger_kernel=True, bits=16, liger_kernel_config=None,
    )
    setup.configure_checkpointing(model, args)
    assert args.gradient_checkpointing_kwargs == args.activation_checkpointing_kwargs == {"use_reentrant": True}
    setup._configure_liger(args, "qwen3_5", "grpo")
    assert not args.use_liger_kernel
    args.use_liger_kernel = True
    setup._configure_liger(args, "qwen3_5", "sft")
    assert args.use_liger_kernel
    assert args.liger_kernel_config["fused_linear_cross_entropy"] is False
    setup._configure_liger(args, "qwen4_moe", "sft")
    assert not args.use_liger_kernel


def test_full_weight_merger_and_discrete_indexer_exclusions():
    model = vision_lora_model("qwen4_moe", True, freeze_merger=False)
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert not any("indexer" in name or "ngram_embedding" in name for name in trainable)
    merger = [n for n in trainable if "visual.merger" in n]
    assert merger and all("lora_" not in n for n in merger)


def test_grpo_liger_video_forward_and_backward():
    """Exercise TRL's real loss routing with a CPU stand-in for the GPU kernel."""
    from trainer import QwenGRPOTrainer
    from trl.models.utils import _ForwardRedirection

    torch.manual_seed(123)
    model = vision_lora_model("qwen3_5", False)
    trainer = object.__new__(QwenGRPOTrainer)
    trainer.model = model
    trainer.args = SimpleNamespace(report_to=[])
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m: m, gather=lambda t: t)
    trainer.use_liger_kernel = True
    trainer._forward_redirection = _ForwardRedirection()
    trainer.beta = 0.0
    trainer.current_gradient_accumulation_steps = 1
    trainer._metrics = {"train": {"clip_ratio": []}}

    def loss_stub(_input, lin_weight, selected_token_ids, **kwargs):
        assert _input.shape[:2] == selected_token_ids.shape
        return (_input @ lin_weight.T).mean(), [torch.zeros(())]

    trainer.liger_grpo_loss = loss_stub
    ids = torch.tensor([[1, 122, 121, 123, 12, 13, 14, 15]])
    inputs = {
        "prompt_ids": ids[:, :5], "completion_ids": ids[:, 5:],
        "prompt_mask": torch.ones_like(ids[:, :5]), "completion_mask": torch.ones_like(ids[:, 5:]),
        "mm_token_type_ids": 2 * ids.eq(121).long(), "advantages": torch.ones(1),
        "pixel_values_videos": torch.randn(4, 96), "video_grid_thw": torch.tensor([[1, 2, 2]]),
        "num_videos": [1],
    }
    trainer.compute_loss(model, inputs).backward()
    grad = next(p.grad for name, p in model.named_parameters() if "visual.blocks.0.attn.qkv.lora_B" in name)
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert not hasattr(trainer, "_scoring_media")
