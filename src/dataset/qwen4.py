"""Qwen4 renders control tokens and user content in separate tokenization segments."""

import re
from importlib import import_module

import torch

from constants import IGNORE_INDEX, DEFAULT_IM_START_TOKEN
from .data_utils import video_processor_inputs
from .chat import thinking_options


def _user_content(text, preserve_whitespace):
    pattern = r"(<image>|<video>)" if preserve_whitespace else r"\n*(<image>|<video>)\n*"
    parts = []
    for part in re.split(pattern, text):
        if part in ("<image>", "<video>"):
            parts.append({"type": part[1:-1]})
        elif part:
            parts.append({"type": "text", "text": part})
    return parts


def _encode(processor, conversations, args):
    # Both the original and save_pretrained copies import their own encoder.
    module = import_module(type(processor.tokenizer).__module__)
    encoder = module.Qwen4ChatEncoder(processor.tokenizer)
    messages = []
    for turn in conversations:
        role = {"human": "user", "gpt": "assistant"}.get(turn["from"], turn["from"])
        content = turn["value"]
        if role == "user":
            content = _user_content(content, args.preserve_media_token_whitespace)
        msg = {"role": role, "content": content}
        trace = turn.get("reasoning", turn.get("reasoning_content"))
        if args.enable_reasoning and role == "assistant" and trace:
            msg["reasoning_content"] = trace
        messages.append(msg)
    thinking = bool(str(messages[-1].get("reasoning_content", "")).strip())
    return encoder.render_tokens_and_labels(messages, tools=None, **thinking_options(args, thinking))


def _process(processor, ids, images, videos):
    kwargs = video_processor_inputs(videos) if videos else {}
    result = processor(input_ids=ids, images=images, do_resize=False, return_tensors="pt", **kwargs)
    result.pop("video_metadata", None)
    return dict(result)


def _expand_labels(processor, ids, labels, expanded):
    """Media expansion changes only user turns. Align by real role control IDs."""
    start_id = processor.tokenizer.convert_tokens_to_ids(DEFAULT_IM_START_TOKEN)
    starts = [i for i, token in enumerate(ids) if token == start_id]
    expanded_starts = (expanded == start_id).nonzero(as_tuple=True)[0].tolist()
    target = torch.full_like(expanded, IGNORE_INDEX)
    for start, end, offset in zip(starts, starts[1:] + [len(ids)], expanded_starts, strict=True):
        if any(label != IGNORE_INDEX for label in labels[start:end]):
            span = slice(offset, offset + end - start)
            if expanded[span].tolist() != ids[start:end]:
                raise ValueError("Qwen4 media expansion changed a supervised assistant turn.")
            target[span] = torch.tensor(labels[start:end])
    return target


def sft_sample(processor, sample, args, images, videos):
    ids, labels = _encode(processor, sample["conversations"], args)
    result = _process(processor, ids, images, videos)
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        result[key] = result[key].squeeze(0)
    result["labels"] = _expand_labels(processor, ids, labels, result["input_ids"])
    return result


def _split_completion(processor, turns, args):
    ids, labels = _encode(processor, turns, args)
    start_id = processor.tokenizer.convert_tokens_to_ids(DEFAULT_IM_START_TOKEN)
    last = max(i for i, token in enumerate(ids) if token == start_id)
    supervised = [i for i in range(last, len(ids)) if labels[i] != IGNORE_INDEX]
    if not supervised:
        raise ValueError("Qwen4 requires an assistant response.")
    return ids[:supervised[0]], ids[supervised[0]:supervised[-1] + 1]


def dpo_sample(processor, sample, args, images, videos):
    responses = {}
    prompt = None
    for key in ("chosen", "rejected"):
        turns = [
            {"from": "human", "value": sample["prompt"]},
            {"from": "gpt", "value": sample[key], "reasoning": sample.get(key + "_reasoning")},
        ]
        prefix, response = _split_completion(processor, turns, args)
        if prompt is not None and prompt != prefix:
            raise ValueError("DPO chosen and rejected responses must use the same reasoning mode.")
        prompt = prefix
        responses[key + "_input_ids"] = torch.tensor(response)
    inputs = _process(processor, prompt, images, videos)
    inputs.pop("attention_mask")
    return dict(
        prompt_input_ids=inputs.pop("input_ids").squeeze(0),
        prompt_mm_token_type_ids=inputs.pop("mm_token_type_ids").squeeze(0),
        **inputs, **responses,
    )


def grpo_sample(processor, sample, args):
    prompt_ids, _ = _split_completion(processor, sample["conversations"], args)
    return dict(prompt=processor.tokenizer.decode(prompt_ids), prompt_token_ids=prompt_ids,
                assistant=sample["conversations"][-1]["value"])
