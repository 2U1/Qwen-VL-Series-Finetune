import sys
from pathlib import Path

import torch
from transformers import AutoConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

MODEL_TYPES = (
    "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe",
    "qwen3_5", "qwen3_5_moe", "qwen4_moe",
)


def tiny_config(model_type, vocab_size=128):
    text = dict(
        vocab_size=vocab_size, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, use_cache=False, eos_token_id=2, bos_token_id=1,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]},
    )
    vision = dict(depth=1, hidden_size=32, num_heads=2, patch_size=4, spatial_merge_size=2)
    if model_type == "qwen2_vl":
        vision.update(embed_dim=32)
    else:
        vision.update(out_hidden_size=32, intermediate_size=64)
    if model_type == "qwen2_5_vl":
        vision.update(fullatt_block_indexes=[0], window_size=16)
    if not model_type.startswith("qwen2"):
        text.update(head_dim=16)
        vision.update(num_position_embeddings=16)
    if model_type.startswith("qwen3_vl"):
        vision.update(deepstack_visual_indexes=[0])
    if model_type.endswith("_moe"):
        text.update(num_experts=2, num_experts_per_tok=1, moe_intermediate_size=16)
    if model_type.startswith(("qwen3_5", "qwen4")):
        text.update(
            linear_key_head_dim=8, linear_value_head_dim=8,
            linear_num_key_heads=1, linear_num_value_heads=2,
            layer_types=["linear_attention", "full_attention"],
        )
        text["rope_parameters"]["partial_rotary_factor"] = 1.0
        if model_type.endswith("_moe"):
            text.update(shared_expert_intermediate_size=16)
    if model_type == "qwen4_moe":
        text.update(
            hc_count=2, hc_lowrank=8, ple_layer_ids=[1], ngram_vocab_size_base=64,
            heads_per_ngram=2, make_ngram_vocab_size_divisible_by=4, split_ngram_parts=2,
            indexer_n_heads=2, indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=2,
        )
    elif model_type != "qwen3_5_moe":
        text.update(intermediate_size=64)
    cfg = AutoConfig.for_model(
        model_type, text_config=text, vision_config=vision, image_token_id=120, video_token_id=121,
        vision_start_token_id=122, vision_end_token_id=123, pad_token_id=0,
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def image_batch():
    ids = torch.tensor([[1, 122, 120, 123, 12, 13, 14, 15]])
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids), mm_token_type_ids=ids.eq(120).long(),
                pixel_values=torch.randn(4, 96), image_grid_thw=torch.tensor([[1, 2, 2]]))
