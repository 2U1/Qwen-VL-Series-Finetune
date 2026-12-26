"""Keep vision collectives aligned in distributed mixed-modality training.

Transformers 5.26 handles window attention, per-frame RoPE and PLE itself.
Use its precomputed-feature interface instead of replacing the model forward.
"""

from functools import wraps

import torch
import torch.distributed as dist
from transformers.integrations import is_deepspeed_zero3_enabled


def _feature_slice(outputs, selection, *, empty=False):
    def select(features):
        if empty:
            # Retain the autograd edge to every merger, including DeepStack.
            return (features[0][:0],)
        return features[selection]

    kwargs = {"pooler_output": select(outputs.pooler_output)}
    if getattr(outputs, "deepstack_features", None) is not None:
        kwargs["deepstack_features"] = [select(layer) for layer in outputs.deepstack_features]
    return type(outputs)(**kwargs)


def _encode_one_vision_batch(model, kwargs, device=None):
    """Run the same number of vision forwards before the text tower on every rank."""
    images = kwargs.pop("pixel_values", None)
    videos = kwargs.pop("pixel_values_videos", None)
    if images is None and videos is None:
        cfg = model.config.vision_config
        side = cfg.spatial_merge_size
        width = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size**2
        grid = torch.tensor([[1, side, side]], device=device or model.visual.device)
        pixels = torch.zeros((side**2, width), device=grid.device, dtype=model.visual.dtype)
        features = model.get_image_features(pixels, grid, return_dict=True)
        return {"image": _feature_slice(features, slice(None), empty=True)}

    if videos is None:
        return {"image": model.get_image_features(images, kwargs["image_grid_thw"], return_dict=True)}
    if images is None:
        return {"video": model.get_video_features(videos, kwargs["video_grid_thw"], return_dict=True)}

    # All supported families share the same tower and patch layout for images and videos.
    num_images = len(kwargs["image_grid_thw"])
    grid = torch.cat((kwargs["image_grid_thw"], kwargs["video_grid_thw"]))
    features = model.get_image_features(torch.cat((images, videos)), grid, return_dict=True)
    return {
        "image": _feature_slice(features, slice(num_images)),
        "video": _feature_slice(features, slice(num_images, None)),
    }


def patch_mixed_modality_forward(backbone_cls):
    forward = backbone_cls.forward
    if getattr(forward, "_qwen_mixed_modality", False):
        return

    @wraps(forward)
    def distributed_forward(self, *args, **kwargs):
        # Native generation passes a cache on decode. Never run the tower per token.
        cache = kwargs.get("cache", kwargs.get("past_key_values"))
        if (
            dist.is_initialized() and dist.get_world_size() > 1
            and ((self.training and torch.is_grad_enabled()) or is_deepspeed_zero3_enabled())
            and (cache is None or cache.get_seq_length() == 0)
            and kwargs.get("mm_encoder_outputs") is None and len(args) <= 1
        ):
            inputs = args[0] if args else kwargs.get("input_ids")
            kwargs["mm_encoder_outputs"] = _encode_one_vision_batch(self, kwargs, getattr(inputs, "device", None))
        return forward(self, *args, **kwargs)

    distributed_forward._qwen_mixed_modality = True
    backbone_cls.forward = distributed_forward
