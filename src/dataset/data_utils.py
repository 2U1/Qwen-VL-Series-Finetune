import os
import re
import torch
from functools import lru_cache

from transformers import AutoConfig

from qwen_vl_utils import process_vision_info

from constants import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_VIDEO_TOKEN,
    LLAVA_IMAGE_TOKEN,
    LLAVA_VIDEO_TOKEN,
    VISION_START_TOKEN,
    VISION_END_TOKEN,
)


def replace_image_tokens(input_string, is_video=False, preserve_whitespace=False):
    if is_video:
        token = LLAVA_VIDEO_TOKEN
        replacement = VISION_START_TOKEN + DEFAULT_VIDEO_TOKEN + VISION_END_TOKEN
    else:
        token = LLAVA_IMAGE_TOKEN
        replacement = VISION_START_TOKEN + DEFAULT_IMAGE_TOKEN + VISION_END_TOKEN

    # Default: also swallow the newlines around the token, which matches how the official
    # Qwen chat template renders a content list and keeps the classic LLaVA
    # "<image>\nQuestion" datasets rendering exactly as they always have.
    #
    # With preserve_whitespace the author's layout is kept verbatim. This matters for
    # structured multi-image prompts -- "Image 1: <image>\nImage 2: <image>\n\nTask: ..."
    # otherwise collapses to "Image 1: <...>Image 2: <...>Task: ..." with no warning, and
    # the training-time prompt stops matching whatever the same string renders to at
    # inference time.
    if preserve_whitespace:
        return input_string.replace(token, replacement)

    return re.sub(r'\n*' + re.escape(token) + r'\n*', replacement, input_string)

def llava_to_openai(conversations, is_video=False, preserve_whitespace=False):
    role_mapping = {"human": "user", "gpt": "assistant"}

    transformed_data = []
    for conversation in conversations:
        transformed_content = replace_image_tokens(
            conversation["value"], is_video=is_video, preserve_whitespace=preserve_whitespace
        )
        transformed_entry = {
            "role": role_mapping.get(conversation["from"], conversation["from"]),
            "content": transformed_content,
        }
        if "reasoning" in conversation or "reasoning_content" in conversation:
            transformed_entry["reasoning"] = conversation.get("reasoning", conversation.get("reasoning_content"))
        transformed_data.append(transformed_entry)

    return transformed_data


def pad_sequence(sequences, padding_side='right', padding_value=0):
    """
    Pad a list of sequences to the same length.
    sequences: list of tensors in [seq_len, *] shape
    """
    assert padding_side in ['right', 'left']
    max_size = sequences[0].size()
    trailing_dims = max_size[1:]
    max_len = max(len(seq) for seq in sequences)
    batch_size = len(sequences)
    output = sequences[0].new_full((batch_size, max_len) + trailing_dims, padding_value)
    for i, seq in enumerate(sequences):
        length = seq.size(0)
        if padding_side == 'right':
            output.data[i, :length] = seq
        else:
            output.data[i, -length:] = seq
    return output


def padding_mask(sequences, padding_side="right"):
    # Some tokenizers share a padding ID with a valid in-sequence token.
    lengths = torch.tensor([len(seq) for seq in sequences])
    positions = torch.arange(max(map(len, sequences)))
    if padding_side == "left":
        positions = positions.flip(0)
    return positions < lengths[:, None]


def get_mm_token_type_ids(inputs, input_ids):
    mm_token_type_ids = inputs.get("mm_token_type_ids")
    if mm_token_type_ids is None:
        return torch.zeros_like(input_ids, dtype=torch.long)
    return mm_token_type_ids.to(dtype=torch.long)


@lru_cache(maxsize=32)
def get_qwen_multimodal_settings(model_id_or_path):
    config = AutoConfig.from_pretrained(model_id_or_path)
    return config.model_type, config.vision_config.patch_size


def use_default_system_message(model_type):
    return model_type in {"qwen2_vl", "qwen2_5_vl"}


def chat_template_uses_reasoning_prefill(processor, model_type=None):
    if model_type == "qwen4_moe":
        return True
    template = getattr(processor, "chat_template", None)
    if not template and hasattr(processor, "tokenizer"):
        template = getattr(processor.tokenizer, "chat_template", None)
    template = template or ""
    supported_model_types = {"qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe"}
    if model_type not in supported_model_types:
        return False
    return (
        "reasoning_content" in template
        and "<think>" in template
        and "add_generation_prompt" in template
        and "<|im_start|>assistant" in template
    )


def load_media(sample, args, patch_size):
    """Resolve files once and let qwen-vl-utils resize and sample frames."""
    if not sample.get("image") and not sample.get("video"):
        return None, None
    kind = "image" if sample.get("image") else "video"
    files = sample[kind]
    width = getattr(args, f"{kind}_resized_width")
    height = getattr(args, f"{kind}_resized_height")
    content = []
    for path in ([files] if isinstance(files, str) else files):
        if args.image_folder and not path.startswith("http") and not os.path.exists(path):
            path = os.path.join(args.image_folder, path)
        item = {
            "type": kind, kind: path,
            "min_pixels": getattr(args, f"{kind}_min_pixels"),
            "max_pixels": getattr(args, f"{kind}_max_pixels"),
        }
        if kind == "video":
            if args.nframes is not None:
                item["nframes"] = args.nframes
            elif args.fps is not None:
                item["fps"] = args.fps
        if width is not None and height is not None:
            item.update(resized_width=width, resized_height=height)
        content.append(item)
    return process_vision_info(
        [{"role": "user", "content": content}],
        image_patch_size=patch_size, return_video_metadata=True,
    )


def video_processor_inputs(videos):
    # Transformers 5.26 expects a scalar `fps`. It derives each video's
    # sampled FPS from metadata, including Qwen2.5's second_per_grid_ts.
    frames, metadata = zip(*videos)
    return dict(videos=list(frames), video_metadata=list(metadata), do_sample_frames=False)


def samples_per_class_from_ids(label_ids, num_classes):
    
    counts = torch.bincount(
        torch.as_tensor(label_ids, dtype=torch.long),
        minlength=num_classes
    )
    
    return counts.tolist()


def limit_sequence(sample, max_length, processor, row, *, supervised=False):
    """Trim trailing text only, without orphaning visual features or every target."""
    ids = sample["input_ids"]
    limit = max_length if max_length is not None else ids.shape[-1]
    if limit <= 0:
        raise ValueError("max_seq_length must be positive.")
    if ids.shape[-1] > limit:
        tail = ids[..., limit:]
        media = sample["mm_token_type_ids"][..., limit:].ne(0)
        for name in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
            token_id = getattr(processor, name, None)
            if token_id is None:
                token_id = getattr(processor.tokenizer, name, None)
            if token_id is not None:
                media |= tail.eq(token_id)
        if media.any():
            raise ValueError(
                f"Sample {row}: max_seq_length={limit} would remove media tokens. "
                "Reduce the visual budget or raise max_seq_length."
            )
        keys = ["input_ids", "attention_mask", "mm_token_type_ids"]
        if supervised:
            keys.append("labels")
        for key in keys:
            sample[key] = sample[key][..., :limit]
    if supervised and not sample["labels"][..., 1:].ne(-100).any():
        raise ValueError(f"Sample {row}: no supervised tokens remain at max_seq_length={limit}.")
    return sample


def validate_conversations(sample, row):
    turns = sample["conversations"]
    if not turns or len(turns) % 2:
        raise ValueError(f"Sample {row}: expected complete human/assistant turn pairs.")
    for i, turn in enumerate(turns):
        if turn["from"] not in (("gpt", "assistant") if i % 2 else ("human", "user")):
            raise ValueError(f"Sample {row}: unexpected role at turn {i}.")
    validate_media(sample, row, [turn["value"] for turn in turns[::2]])


def validate_media(sample, row, prompts):
    for kind, token in (("image", LLAVA_IMAGE_TOKEN), ("video", LLAVA_VIDEO_TOKEN)):
        files = sample.get(kind) or []
        count = 1 if isinstance(files, str) else len(files)
        placeholders = sum(text.count(token) for text in prompts)
        if placeholders != count:
            raise ValueError(f"Sample {row}: found {placeholders} {token} placeholders for {count} files.")
    if sample.get("image") and sample.get("video"):
        raise ValueError(f"Sample {row}: use separate examples for images and videos.")
