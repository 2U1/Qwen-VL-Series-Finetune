"""Align flat Qwen media tensors with TRL's per-example shuffling and scoring."""

from itertools import accumulate

import torch

from dataset.data_utils import video_processor_inputs


def media_lists(examples, kind):
    return [
        example.get(kind + "s") or ([example[kind]] if example.get(kind) is not None else [])
        for example in examples
    ]


def prepare_prompts(processor, examples, model_type, max_length):
    """Process once. Reuse exactly the same media for generation and scoring."""
    images = media_lists(examples, "image")
    videos = media_lists(examples, "video")
    kwargs = dict(return_tensors="pt", padding=True, do_resize=False)
    if model_type == "qwen4_moe":
        kwargs["input_ids"] = [example["prompt_token_ids"] for example in examples]
    else:
        kwargs.update(text=[example["prompt"] for example in examples], add_special_tokens=False)
    if any(images):
        kwargs["images"] = [img for group in images for img in group]
    if any(videos):
        items = [video for group in videos for video in group]
        kwargs.update(video_processor_inputs(items))
    batch = processor(**kwargs)
    batch.pop("video_metadata", None)
    if max_length is not None and batch["input_ids"].size(1) > max_length:
        if any(images) or any(videos):
            raise ValueError(
                f"Expanded multimodal prompt exceeds max_prompt_length={max_length}. "
                "Reduce the visual budget or raise max_prompt_length."
            )
        for key in ("input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"):
            if key in batch:
                batch[key] = batch[key][:, -max_length:]
    return batch, list(map(len, images)), list(map(len, videos))


def media_slices(pixels, grid, counts, key, grid_key, times=None):
    """Return row boundaries once per forward instead of synchronizing each chunk."""
    if grid is None or pixels is None:
        return None
    bounds = [0, *accumulate(counts)]
    rows = [0, *accumulate(grid.prod(-1).tolist())]
    if bounds[-1] != len(grid) or rows[-1] != pixels.shape[0]:
        raise ValueError(f"{key} rows, media counts and {grid_key} do not agree.")

    def select(start, end):
        first, last = bounds[start], bounds[end]
        if first == last:
            return {}
        result = {key: pixels[rows[first]:rows[last]], grid_key: grid[first:last]}
        if times is not None:
            result["second_per_grid_ts"] = times[first:last]
        return result

    return select


def split_videos(batch):
    # TRL 0.26 handles images only. Keep all patches of each video in one row
    # through shuffle_sequence_dict and split_tensor_dict.
    if "video_grid_thw" not in batch:
        return batch
    counts = batch["num_videos"]
    grids = batch["video_grid_thw"].split(counts)
    sizes = [int(grid.sum()) for grid in batch["video_grid_thw"].prod(-1).cpu().split(counts)]
    batch["pixel_values_videos"] = list(batch["pixel_values_videos"].split(sizes))
    batch["video_grid_thw"] = list(grids)
    if "second_per_grid_ts" in batch:
        times = batch["second_per_grid_ts"]
        bounds = [0, *accumulate(counts)]
        batch["second_per_grid_ts"] = [times[i:j] for i, j in zip(bounds, bounds[1:])]
    return batch


def merge_videos(batch):
    if isinstance(batch.get("video_grid_thw"), list):
        batch = dict(batch)
        for key in ("video_grid_thw", "pixel_values_videos"):
            batch[key] = torch.cat(batch[key])
        if "second_per_grid_ts" in batch:
            times = batch["second_per_grid_ts"]
            batch["second_per_grid_ts"] = torch.cat(times) if torch.is_tensor(times[0]) else sum(times, [])
    for grid, pixels in (("video_grid_thw", "pixel_values_videos"), ("image_grid_thw", "pixel_values")):
        if grid in batch and len(batch[grid]) == 0:
            batch.pop(grid)
            batch.pop(pixels)
            if grid == "video_grid_thw":
                batch.pop("second_per_grid_ts", None)
    return batch
