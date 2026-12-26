from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import TokenizersBackend

from dataset.chat import chat_pairs, validate_reasoning
from dataset.data_utils import limit_sequence, padding_mask, validate_conversations, video_processor_inputs
from dataset.dpo_dataset import DataCollatorForDPODataset
from params import DataArguments
from trainer.grpo_media import media_slices, merge_videos, prepare_prompts, split_videos


def template_processor(default):
    # A small local Jinja template exercises both defaults without downloading a tokenizer.
    template = (
        "{% for m in messages %}<|im_start|>{{m.role}}\n"
        "{% if m.role == 'assistant' and (loop.last or preserve_thinking|default(DEFAULT)) %}"
        "<think>\n{{m.reasoning_content}}\n</think>\n\n{% endif %}"
        "{{m.content}}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    ).replace("DEFAULT", str(default).lower())
    tokenizer = TokenizersBackend(tokenizer_object=Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>")))
    return SimpleNamespace(chat_template=template, tokenizer=tokenizer)


@pytest.mark.parametrize("default", [False, True])
@pytest.mark.parametrize("preserve", [None, False, True])
def test_history_uses_template_default_or_override(default, preserve):
    proc = template_processor(default)
    args = DataArguments(enable_reasoning=True, preserve_thinking=preserve)
    validate_reasoning(proc, "qwen3_5", args)
    turns = [
        {"from": "human", "value": "Question 1"},
        {"from": "gpt", "value": "One", "reasoning": "First trace"},
        {"from": "human", "value": "Question 2"},
        {"from": "gpt", "value": "Two", "reasoning_content": "Second trace"},
    ]
    pairs = chat_pairs(proc, "qwen3_5", args, turns, False)
    assert ("First trace" in pairs[0][1]) == (default if preserve is None else preserve)
    assert "One" in pairs[0][1] and pairs[-1][1].startswith("Second trace")
    assert pairs[-1][0].endswith("<think>\n")
    turns[-1].pop("reasoning_content")
    last = chat_pairs(proc, "qwen3_5", args, turns, False)[-1]
    assert last[0].endswith("<think>\n\n</think>\n\n")
    assert last[1] == "Two<|im_end|>\n"


def test_legacy_reasoning_controls():
    proc = SimpleNamespace(chat_template="", tokenizer=SimpleNamespace())
    with pytest.raises(ValueError, match="reasoning-capable"):
        validate_reasoning(proc, "qwen2_vl", DataArguments(enable_reasoning=True))
    with pytest.raises(ValueError, match="preserve_thinking"):
        validate_reasoning(proc, "qwen2_vl", DataArguments(preserve_thinking=True))
    with pytest.raises(ValueError, match="reasoning_effort"):
        validate_reasoning(proc, "qwen4_moe", DataArguments(enable_reasoning=True, reasoning_effort="medium"))


def test_reject_incomplete_conversations_and_unmatched_images():
    example = {"image": ["a.jpg", "b.jpg"], "conversations": [{"from": "human", "value": "<image>"}]}
    with pytest.raises(ValueError, match="Sample 5"):
        validate_conversations(example, 5)
    example["conversations"].append({"from": "gpt", "value": "answer"})
    with pytest.raises(ValueError, match="placeholders"):
        validate_conversations(example, 5)


def test_sequence_budget():
    sample = dict(input_ids=torch.tensor([1, 120, 123, 2, 3, 4]), mm_token_type_ids=torch.tensor([0, 1, 0, 0, 0, 0]),
                  labels=torch.tensor([-100, -100, -100, -100, 3, 4]), attention_mask=torch.ones(6))
    proc = SimpleNamespace(tokenizer=SimpleNamespace(vision_end_token_id=123))
    for limit in (1, 2):
        with pytest.raises(ValueError, match="media tokens"):
            limit_sequence(sample.copy(), limit, proc, 0, supervised=True)
    with pytest.raises(ValueError, match="no supervised"):
        limit_sequence(sample.copy(), 4, proc, 0, supervised=True)
    trimmed = limit_sequence(sample.copy(), 5, proc, 0, supervised=True)
    assert all(t.shape == (5,) for t in trimmed.values())


def test_left_padded_preferences_keep_real_pad_id_and_reference_scores():
    rows = [
        dict(prompt_input_ids=torch.tensor(ids), prompt_mm_token_type_ids=torch.zeros(len(ids), dtype=torch.long),
             chosen_input_ids=torch.tensor([0]), rejected_input_ids=torch.tensor([3]),
             ref_chosen_logps=torch.tensor(-i), ref_rejected_logps=torch.tensor(-2 * i))
        for i, ids in enumerate([[1, 0], [2]])
    ]
    result = DataCollatorForDPODataset(0)(rows)
    assert result["prompt_attention_mask"].tolist() == [[1, 1], [0, 1]]
    assert result["chosen_attention_mask"].all()
    assert result["ref_rejected_logps"].tolist() == [0, -2]
    assert padding_mask([row["prompt_input_ids"] for row in rows]).tolist() == [[True, True], [True, False]]


def test_grpo_media_survives_mixed_rows_and_shuffle():
    grids = torch.tensor([[1, 2, 2], [2, 2, 2], [1, 2, 4]])
    pixels = torch.arange(20).view(-1, 1)
    times = torch.tensor([1.0, 0.5, 0.2])
    counts = [0, 2, 1]
    select = media_slices(pixels, grids, counts, "pixels", "grids", times)
    assert select(0, 1) == {}
    assert torch.equal(select(1, 2)["pixels"], pixels[:12])
    assert torch.equal(select(2, 3)["second_per_grid_ts"], times[-1:])
    rows = split_videos(dict(video_grid_thw=grids, pixel_values_videos=pixels,
                             num_videos=counts, second_per_grid_ts=times))
    shuffled = merge_videos({key: [value[i] for i in [2, 0, 1]] for key, value in rows.items()})
    assert torch.equal(shuffled["pixel_values_videos"], torch.cat([pixels[12:], pixels[:12]]))
    assert torch.equal(shuffled["second_per_grid_ts"], times[[2, 0, 1]])
    assert video_processor_inputs([("a", {"fps": 1}), ("b", {"fps": 3})])["video_metadata"][1]["fps"] == 3


def test_grpo_uses_qwen4_ids_even_with_text_first():
    def processor(**kwargs):
        assert "text" not in kwargs and kwargs["images"] == ["a", "b"]
        return {"input_ids": torch.tensor(kwargs["input_ids"])}

    examples = [{"prompt_token_ids": [1, 2]}, {"prompt_token_ids": [1, 3], "images": ["a", "b"]}]
    _, images, videos = prepare_prompts(processor, examples, "qwen4_moe", 2)
    assert images == [0, 2] and videos == [0, 0]
    with pytest.raises(ValueError, match="max_prompt_length"):
        prepare_prompts(processor, examples, "qwen4_moe", 1)


def test_sample_generator_and_label_map(tmp_path, monkeypatch):
    import json
    import sys

    from datasets import ClassLabel
    from PIL import Image
    import prepare_sample_data as samples
    from dataset import cls_dataset

    class Stream(list):
        features = {"label": ClassLabel(names=["red", "blue", "green"])}

        def shuffle(self, **kwargs):
            return self

    items = Stream([
        dict(image=Image.new("RGB", (16, 16), color), label=i, question="Color?", answers=[color])
        for i, color in enumerate(["red", "blue", "green"])
    ])
    monkeypatch.setattr(samples, "load_dataset", lambda *args, **kwargs: items)
    for task in ("classification", "sft"):
        monkeypatch.setattr(sys, "argv", [
            "prepare_sample_data.py", "--task", task, "--num_samples", "3", "--output_dir", str(tmp_path / task),
        ])
        samples.main()
    row = json.loads((tmp_path / "sft/train.json").read_text())[0]
    assert row["conversations"][1]["value"] == "red"
    assert (tmp_path / "sft/images" / row["image"]).is_file()
    monkeypatch.setattr(cls_dataset, "get_qwen_multimodal_settings", lambda _: ("qwen2_vl", 14))
    args = DataArguments(
        data_path=str(tmp_path / "classification/train_cls.json"),
        label_map_path=str(tmp_path / "classification/label_map.json"),
    )
    args.compute_dtype = torch.float32
    module = cls_dataset.make_classification_data_module(
        "local", SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0)), args,
    )
    assert module["samples_per_class"] == [1, 1, 1]
    assert module["train_dataset"].label_map["blue"] == 1
    assert cls_dataset.CLASS_2_ID == {"A": 0, "B": 1}


def test_generation_metrics_ignore_repeated_tail(tmp_path):
    from torch.utils.data import DataLoader
    from transformers import AutoModelForImageTextToText

    from conftest import tiny_config
    from dataset.sft_dataset import DataCollatorForSupervisedDataset
    from params import TrainingArguments
    from trainer import QwenSFTTrainer

    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(128)}, unk_token="3")),
        pad_token="0", eos_token="2",
    )
    rows = [
        dict(input_ids=torch.tensor([1, 4, i]), labels=torch.tensor([-100, -100, i]),
             mm_token_type_ids=torch.zeros(3, dtype=torch.long))
        for i in (7, 8, 9)
    ]
    args = TrainingArguments(
        output_dir=str(tmp_path), use_cpu=True, use_liger_kernel=False, report_to="none",
        prediction_loss_only=False, generation_max_new_tokens=1,
    )
    trainer = QwenSFTTrainer(
        model=AutoModelForImageTextToText.from_config(tiny_config("qwen3_vl")),
        args=args, processing_class=SimpleNamespace(tokenizer=tokenizer),
        compute_metrics=lambda pred: {"count": len(pred.predictions)},
    )

    def evaluate(indices):
        loader = DataLoader(rows, sampler=indices, batch_size=4, collate_fn=DataCollatorForSupervisedDataset(0))
        return trainer.evaluation_loop(trainer.accelerator.prepare(loader), "Evaluation")

    reference = evaluate([0, 1, 2])
    # Reproduce the last global batch of two ranks with two examples each.
    padded = evaluate([0, 1, 2, 0])
    assert padded.num_samples == padded.metrics["eval_count"] == 3
    assert padded.label_ids == ["7", "8", "9"]
    assert padded.predictions == reference.predictions
    assert padded.metrics["eval_loss"] == pytest.approx(reference.metrics["eval_loss"], abs=1e-6)
