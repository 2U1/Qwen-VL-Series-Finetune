"""Check training prompts against a reviewed checkpoint's real chat template."""

import argparse
from pathlib import Path

from transformers import AutoConfig

from conftest import MODEL_TYPES
from dataset import make_grpo_data_module, make_supervised_data_module
from dataset.data_utils import chat_template_uses_reasoning_prefill
from model.load_model import load_qwen_processor
from params import DataArguments


def check_history(source, trust_remote_code=False):
    model_type = AutoConfig.from_pretrained(source).model_type
    assert model_type in MODEL_TYPES
    processor = load_qwen_processor(source, trust_remote_code=trust_remote_code)
    tokenizer = processor.tokenizer
    if not chat_template_uses_reasoning_prefill(processor, model_type):
        print("No structured reasoning template")
        return
    turns = [
        {"from": "human", "value": "Q1"},
        {"from": "gpt", "value": "A1", "reasoning": "TRACE_ONE"},
        {"from": "human", "value": "Q2"},
        {"from": "gpt", "value": "A2", "reasoning": "TRACE_TWO"},
    ]
    messages = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1", "reasoning_content": "TRACE_ONE"},
        {"role": "user", "content": "Q2"},
    ]
    template = processor.chat_template or ""
    can_preserve = model_type == "qwen4_moe" or "preserve_thinking" in template
    for flag in ([None, True, False] if can_preserve else [None]):
        args = DataArguments(data_path=[{"conversations": turns}], enable_reasoning=True, preserve_thinking=flag)
        sft = make_supervised_data_module(source, processor, args)["train_dataset"][0]
        grpo = make_grpo_data_module(source, processor, args)["train_dataset"][0]
        options = {} if flag is None else {"preserve_thinking": flag}
        expected = processor.apply_chat_template(
            messages, tokenize=True, return_dict=False, add_generation_prompt=True,
            enable_thinking=True, **options,
        )
        if expected and isinstance(expected[0], list):
            expected = expected[0]
        rollout = grpo.get("prompt_token_ids")
        if rollout is None:
            rollout = tokenizer.encode(grpo["prompt"], add_special_tokens=False)
        assert rollout == expected, "GRPO has a different prompt than inference"
        assert sft["input_ids"].tolist()[:len(expected)] == expected, "SFT has a different prompt than inference"
        targets = tokenizer.decode(sft["labels"][sft["labels"] != -100].tolist())
        retained = "TRACE_ONE" in tokenizer.decode(expected)
        assert "TRACE_TWO" in targets and ("TRACE_ONE" in targets) == retained
        if flag is not None:
            assert retained == flag
        print(f"preserve_thinking={flag} prior trace retained={retained}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    check_history(args.source, args.trust_remote_code)
