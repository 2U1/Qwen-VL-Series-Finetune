import pytest
import torch
from transformers import AutoModelForImageTextToText

from conftest import MODEL_TYPES, image_batch, tiny_config
from model.load_model import (
    apply_qwen_vl_monkey_patches,
    load_qwen_vl_generation_model,
    load_qwen_vl_sequence_classification_model,
)


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_generation_and_classification(model_type, tmp_path):
    apply_qwen_vl_monkey_patches(model_type)
    model = AutoModelForImageTextToText.from_config(tiny_config(model_type))
    batch = image_batch()
    labels = batch["input_ids"].clone()
    labels[:, :5] = -100
    output = model(**batch, labels=labels)
    assert torch.isfinite(output.loss)
    output.loss.backward()
    assert model.model.visual.patch_embed.proj.weight.grad is not None
    model.save_pretrained(tmp_path)
    loaded = load_qwen_vl_generation_model(tmp_path, attn_implementation="sdpa")
    torch.testing.assert_close(loaded(**batch).logits, output.logits)
    classifier = load_qwen_vl_sequence_classification_model(tmp_path, attn_implementation="sdpa")
    cls_output = classifier(**batch, labels=torch.tensor([1]))
    assert cls_output.logits.shape == (1, 2)
    cls_output.loss.backward()
    assert classifier.score.weight.grad is not None


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_assistant_logits_match_full_loss_and_gradients(model_type):
    from trainer.sft_trainer import assistant_logits_inputs

    model = AutoModelForImageTextToText.from_config(tiny_config(model_type))
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 0], [1, 2, 3, 4, 5, 6, 7, 8]])
    inputs = dict(
        input_ids=ids, attention_mask=ids.ne(0),
        labels=torch.tensor([[-100, -100, 3, 4, -100, -100, 7, -100], [-100] * 6 + [7, 8]]),
    )
    full = model(**inputs)
    full.loss.backward()
    gradients = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    sparse = model(**assistant_logits_inputs(inputs))
    assert sparse.logits.shape == (5, 128)
    torch.testing.assert_close(sparse.loss, full.loss)
    sparse.loss.backward()
    for name, param in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(param.grad, gradients[name], atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_distributed_mixed_media_matches_native(model_type, monkeypatch):
    from train import monkey_patch_forward as patch

    apply_qwen_vl_monkey_patches(model_type)
    model = AutoModelForImageTextToText.from_config(tiny_config(model_type)).train()
    batch = image_batch()
    batch["input_ids"][0, 4:7] = torch.tensor([122, 121, 123])
    batch["mm_token_type_ids"][0, 5] = 2
    batch.update(pixel_values_videos=torch.randn(4, 96), video_grid_thw=torch.tensor([[1, 2, 2]]))
    native = model(**batch).logits.detach()
    text = torch.tensor([[1, 2, 3, 4]])
    expected = model(input_ids=text).logits.detach()

    # Emulate the two ranks' modality combinations without requiring GPUs.
    monkeypatch.setattr(patch.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(patch.dist, "get_world_size", lambda: 2)
    calls = []
    model.model.visual.register_forward_hook(lambda *args: calls.append(1))
    torch.testing.assert_close(native, model(**batch).logits)
    assert len(calls) == 1
    actual = model(input_ids=text).logits
    torch.testing.assert_close(expected, actual)
    assert len(calls) == 2
    actual.sum().backward()
    grad = model.model.visual.patch_embed.proj.weight.grad
    assert grad is not None and not grad.any()
    model.eval()
    with torch.no_grad():
        model(input_ids=text)
    assert len(calls) == 2


def test_merge_skips_converted_experts_and_ple(tmp_path):
    from safetensors.torch import save_file
    from merge_lora_weights import collect_base_only_tensors

    model = AutoModelForImageTextToText.from_config(tiny_config("qwen4_moe"))
    model.save_pretrained(tmp_path)
    assert collect_base_only_tensors(tmp_path, model) == {}
    save_file({"mtp.layer.weight": torch.ones(1)}, tmp_path / "model-mtp.safetensors")
    assert list(collect_base_only_tensors(tmp_path, model)) == ["mtp.layer.weight"]


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_cached_generation_calls_vision_once(model_type, monkeypatch):
    from train import monkey_patch_forward as patch

    apply_qwen_vl_monkey_patches(model_type)
    model = AutoModelForImageTextToText.from_config(tiny_config(model_type)).eval()
    monkeypatch.setattr(patch.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(patch.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(patch, "is_deepspeed_zero3_enabled", lambda: True)
    calls = []
    model.model.visual.register_forward_hook(lambda *args: calls.append(1))
    model.generate(**image_batch(), max_new_tokens=3, min_new_tokens=3, use_cache=True, synced_gpus=False)
    assert len(calls) == 1
